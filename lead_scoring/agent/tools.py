"""The agent's tools: a JSON schema for each one, and dispatch() to run them.

Lookup tools and classify_text record their facts directly, so the agent can't misreport what a
lookup returned. Only facts read off a web page come back through submit_facts.
There is no score or route tool: scoring runs once, after the agent has finished.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, get_args

from pydantic import ValidationError

from lead_scoring.agent import prompts
from lead_scoring.agent.llm import LLM, ToolCall
from lead_scoring.config import ScoringConfig
from lead_scoring.enrichment import mocks, skyvern
from lead_scoring.models import Fact, Signup, ToolOutput, UseCaseSegment, WhyNowStage, clamp_confidence

# Facts the agent may submit itself: the ones that come from reading a web page.
# Everything else is recorded by the tool that found it, so the agent can't overwrite it.
SUBMITTABLE_FACTS = ["industry", "employee_range", "websites_estimate", "company_description", "company_name"]

# Tools that read fixtures instead of calling a real service. Their trace events are marked [mock].
MOCK_TOOLS = ["resolve_person", "find_company_website", "get_benchmarks", "get_product_usage", "find_similar_signups"]

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "resolve_person",
        "description": "Find the person behind an email address: employer, job title and company website. "
        "Use for personal emails (gmail.com and similar).",
        "input_schema": {
            "type": "object",
            "properties": {"email": {"type": "string"}, "full_name": {"type": "string"}},
            "required": ["email"],
        },
    },
    {
        "name": "find_company_website",
        "description": "Turn a company name, or a bare domain like acme.com, into the company's website URL.",
        "input_schema": {
            "type": "object",
            "properties": {"name_or_domain": {"type": "string"}},
            "required": ["name_or_domain"],
        },
    },
    {
        "name": "browse_company_site",
        "description": "Visit a company website in a real browser and extract what the company does, its "
        "industry, team size, and the portals, payers, carriers or suppliers it mentions. Slow and costly. "
        'Returns {"status": "unavailable"} if the site can\'t be read.',
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string"},
                "questions": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["url"],
        },
    },
    {
        "name": "classify_text",
        "description": "Classify free text from the form into a fixed category: use_case_text into "
        "use_case_segment, or why_now_text into why_now_stage. Cheap; use before browsing.",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string"},
                "field": {"type": "string", "enum": ["use_case_segment", "why_now_stage"]},
            },
            "required": ["text", "field"],
        },
    },
    {
        "name": "get_benchmarks",
        "description": "Average monthly spend of existing customers in the same industry and/or segment.",
        "input_schema": {
            "type": "object",
            "properties": {
                "industry": {"type": "string"},
                "segment": {"type": "string", "enum": list(get_args(UseCaseSegment))},
            },
        },
    },
    {
        "name": "get_product_usage",
        "description": "Product events for this signup: first successful run, saved credentials, run trend.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "find_similar_signups",
        "description": "Check recent signups for a likely duplicate of this one.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "submit_facts",
        "description": "Submit the facts you interpreted from web pages, and finish. Each fact needs "
        "evidence and a confidence from 0 to 1.",
        "input_schema": {
            "type": "object",
            "properties": {
                "facts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "enum": SUBMITTABLE_FACTS},
                            "value": {"type": ["string", "integer", "number", "boolean", "null"]},
                            "evidence": {"type": "string"},
                            "source_url": {"type": "string"},
                            "confidence": {"type": "number"},
                        },
                        "required": ["name", "value", "evidence", "confidence"],
                    },
                },
                "notes": {"type": "string"},
            },
            "required": ["facts"],
        },
    },
]


@dataclass
class ToolContext:
    """What every tool can see: the lead being researched, the config, and shared resources."""

    signup: Signup
    cfg: ScoringConfig
    llm: LLM
    mock_skyvern: bool
    fixtures: dict[str, Any]
    deadline: float  # time.monotonic() when the agent's time runs out


def is_mock_tool(name: str, mock_skyvern: bool) -> bool:
    """True if this tool reads fixtures rather than calling a real service."""
    if name == "browse_company_site":
        return mock_skyvern
    return name in MOCK_TOOLS


def dispatch(call: ToolCall, ctx: ToolContext) -> ToolOutput:
    """Run one tool call.

    Never raises: a failing tool returns an error the agent can read and move past.
    """
    try:
        return run_tool(call, ctx)
    except Exception as error:  # noqa: BLE001 -- a broken tool must not end the run
        return ToolOutput(content={"status": "error", "reason": f"{type(error).__name__}: {error}"})


def run_tool(call: ToolCall, ctx: ToolContext) -> ToolOutput:
    """Send a tool call to its implementation."""
    args = call.args

    if call.name == "resolve_person":
        return mocks.resolve_person(ctx.fixtures, args["email"], args.get("full_name"))
    if call.name == "find_company_website":
        return mocks.find_company_website(ctx.fixtures, args["name_or_domain"])
    if call.name == "browse_company_site":
        return browse_company_site(args["url"], args.get("questions", []), ctx)
    if call.name == "classify_text":
        return classify_text(args["text"], args["field"], ctx)
    if call.name == "get_benchmarks":
        return mocks.get_benchmarks(ctx.fixtures, args.get("industry"), args.get("segment"))

    # These two always look at the lead being researched, so the agent can't query other leads.
    if call.name == "get_product_usage":
        return mocks.get_product_usage(ctx.fixtures, ctx.signup.id)
    if call.name == "find_similar_signups":
        return mocks.find_similar_signups(ctx.fixtures, ctx.signup, ctx.cfg.personal_email_domains)

    return ToolOutput(content={"status": "error", "reason": f"unknown tool {call.name!r}"})


def browse_company_site(url: str, questions: list[str], ctx: ToolContext) -> ToolOutput:
    """Visit the company's website with Skyvern, or replay a fixture with --mock-skyvern.

    Records no facts: the agent reads what came back and submits what it concludes.
    """
    if ctx.mock_skyvern:
        return mocks.browse_company_site(ctx.fixtures, url)

    # Never wait longer than the agent has left, so its time limit really holds.
    seconds_left = ctx.deadline - time.monotonic()
    timeout_seconds = min(ctx.cfg.agent.skyvern_task_timeout_seconds, seconds_left)
    if timeout_seconds <= 0:
        return ToolOutput(content={"status": "unavailable", "reason": "the agent's time limit has been reached"})
    return ToolOutput(content=skyvern.browse(url, questions, ctx.cfg, timeout_seconds))


def classify_text(text: str, field: str, ctx: ToolContext) -> ToolOutput:
    """Classify a free-text answer into a fixed category, with one structured LLM call.

    The category always comes from a fixed list, so scoring can map it to a number from config.
    """
    categories = categories_for(field)
    schema = {
        "type": "object",
        "properties": {
            "value": {"type": "string", "enum": categories},
            "reason": {"type": "string"},
            "confidence": {"type": "number"},
        },
        "required": ["value", "reason", "confidence"],
        "additionalProperties": False,
    }
    answer = ctx.llm.structured(prompts.classify_prompt(field), f"Field: {field}\nText: {text}", schema)

    # Structured outputs already guarantee a valid category. This check stops any other LLM
    # (or a test fake) from slipping an unknown one into the facts.
    value = answer["value"]
    if value not in categories:
        return ToolOutput(content={"status": "error", "reason": f"{value!r} is not a valid {field}"})

    confidence = clamp_confidence(answer["confidence"])
    fact = Fact(name=field, value=value, evidence=answer["reason"], source="classify_text", confidence=confidence)
    content = {"status": "ok", "value": value, "reason": answer["reason"], "confidence": confidence}
    return ToolOutput(content=content, facts=[fact])


def categories_for(field: str) -> list[str]:
    """The allowed categories for a field classify_text can fill."""
    if field == "use_case_segment":
        return list(get_args(UseCaseSegment))
    if field == "why_now_stage":
        return list(get_args(WhyNowStage))
    raise ValueError(f"classify_text can't classify {field!r}")


def validate_submission(args: dict[str, Any], mock: bool) -> tuple[list[Fact], str | None]:
    """Check the facts the agent submitted. Returns the facts, or an error message it can act on.

    Only web-page facts may be submitted, so the agent can't invent a signal or overwrite a lookup.
    Facts are marked mock=True when the website visit itself was a fixture (--mock-skyvern).
    """
    raw_facts = args.get("facts")
    if not isinstance(raw_facts, list):
        return [], "facts must be a list"

    facts = []
    problems = []
    for index, raw in enumerate(raw_facts):
        if not isinstance(raw, dict):
            problems.append(f"fact {index} must be an object")
            continue

        name = raw.get("name")
        if name not in SUBMITTABLE_FACTS:
            problems.append(f"fact {index}: {name!r} can't be submitted (allowed: {', '.join(SUBMITTABLE_FACTS)})")
            continue

        # Models sometimes send a count as text ("29"). Store it as a number so scoring can use it.
        value = raw.get("value")
        if name == "websites_estimate" and isinstance(value, str) and value.strip().isdigit():
            raw = {**raw, "value": int(value)}

        try:
            facts.append(Fact.model_validate({**raw, "source": "agent", "mock": mock}))
        except ValidationError as error:
            problems.append(f"fact {index} ({name}): {error.errors()[0]['msg']}")

    if problems:
        return [], "; ".join(problems)
    return facts, None
