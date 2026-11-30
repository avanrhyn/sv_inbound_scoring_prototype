"""Agent tests: a scripted FakeLLM plus the mock tools. Offline: no API keys, no network."""

from __future__ import annotations

import json
from typing import Any

import pytest

from lead_scoring.agent import runner
from lead_scoring.agent.llm import LLMResponse, ToolCall
from lead_scoring.agent.prompts import CATEGORY_DEFINITIONS
from lead_scoring.agent.tools import categories_for, validate_submission
from lead_scoring.config import ScoringConfig
from lead_scoring.enrichment import mocks, skyvern
from lead_scoring.models import EnrichmentResult, Signup
from lead_scoring.pipeline import score_signup

# --- Test doubles ------------------------------------------------------------------------------


class FakeLLM:
    """Replays scripted model turns in order, repeating the last one if the script runs out."""

    def __init__(self, turns: list[LLMResponse], structured_reply: dict[str, Any] | None = None) -> None:
        self.turns = turns
        self.structured_reply = structured_reply
        self.chat_calls = 0
        self.last_messages: list[dict[str, Any]] = []

    def chat(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        self.last_messages = list(messages)
        turn = self.turns[min(self.chat_calls, len(self.turns) - 1)]
        self.chat_calls += 1
        return turn

    def structured(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        assert self.structured_reply is not None, "this test didn't script a structured reply (classify_text or the verdict)"
        return self.structured_reply


class BrokenLLM:
    """An LLM whose every call fails, like an outage or a bad API key."""

    def chat(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        raise RuntimeError("LLM is down")

    def structured(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("LLM is down")


def turn(*calls: tuple[str, dict[str, Any]]) -> LLMResponse:
    """A scripted model turn that calls the given tools."""
    tool_calls = []
    for number, (name, args) in enumerate(calls):
        tool_calls.append(ToolCall(id=f"call_{name}_{number}", name=name, args=args))
    return LLMResponse(text="", tool_calls=tool_calls, stop_reason="tool_use", raw_content=[])


# A mock lookup that records facts: the fixtures have a person behind this email.
LOOKUP = ("resolve_person", {"email": "demo.lead2.ops@gmail.com"})
SUBMIT_INDUSTRY = (
    "submit_facts",
    {"facts": [{"name": "industry", "value": "Hospitals and Health Care", "evidence": "home page",
                "source_url": "https://www.agshealth.com/", "confidence": 0.9}]},
)
SUBMIT_BAD_NAME = (
    "submit_facts",
    {"facts": [{"name": "lead_score", "value": 3, "evidence": "looks great", "confidence": 0.9}]},
)


# --- Fixtures and helpers ----------------------------------------------------------------------


@pytest.fixture
def lead(make_signup) -> Signup:
    """A work-email lead; the scripted tool calls decide what the agent finds."""
    return make_signup(id="lead_1")


def with_limits(cfg: ScoringConfig, max_tool_calls: int, max_llm_turns: int) -> ScoringConfig:
    """A copy of the config with different agent limits."""
    agent = cfg.agent.model_copy(update={"max_tool_calls": max_tool_calls, "max_llm_turns": max_llm_turns})
    return cfg.model_copy(update={"agent": agent})


def run_agent(lead: Signup, cfg: ScoringConfig, llm: Any) -> EnrichmentResult:
    """Run the agent on fixtures only."""
    return runner.enrich(lead, ["industry_match"], cfg, llm=llm, mock_skyvern=True)


def fact_names(result: EnrichmentResult) -> list[str]:
    names = []
    for fact in result.facts:
        names.append(fact.name)
    return names


def tool_results(result: EnrichmentResult, tool: str) -> list[Any]:
    """The trace events for one tool's results."""
    events = []
    for event in result.trace:
        if event.kind == "tool_result" and event.tool == tool:
            events.append(event)
    return events


# --- Tests -------------------------------------------------------------------------------------


def test_happy_path_keeps_tool_facts_and_submitted_facts(cfg, lead):
    llm = FakeLLM([turn(LOOKUP), turn(SUBMIT_INDUSTRY)])
    result = run_agent(lead, cfg, llm)

    assert result.status == "live"
    assert "employer" in fact_names(result)  # recorded by the lookup tool
    assert "industry" in fact_names(result)  # submitted by the agent


def test_budget_stops_tools_and_keeps_partial_facts(cfg, lead):
    # The agent never submits; it just keeps calling a tool.
    small_cfg = with_limits(cfg, max_tool_calls=2, max_llm_turns=10)
    result = run_agent(lead, small_cfg, FakeLLM([turn(LOOKUP)]))

    assert result.status == "partial"
    assert len(tool_results(result, "resolve_person")) == 2
    assert "employer" in fact_names(result)


def test_grace_rule_ends_the_run_when_the_budget_is_ignored(cfg, lead):
    small_cfg = with_limits(cfg, max_tool_calls=2, max_llm_turns=10)
    llm = FakeLLM([turn(LOOKUP)])
    result = run_agent(lead, small_cfg, llm)

    # 2 tool turns, 1 turn told the budget is spent, 1 grace turn that doesn't submit: stop.
    assert llm.chat_calls == 4
    assert result.status == "partial"


def test_submit_in_the_grace_turn_is_accepted(cfg, lead):
    small_cfg = with_limits(cfg, max_tool_calls=2, max_llm_turns=10)
    llm = FakeLLM([turn(LOOKUP), turn(LOOKUP), turn(LOOKUP), turn(SUBMIT_INDUSTRY)])
    result = run_agent(lead, small_cfg, llm)

    assert result.status == "live"


def test_turn_cap_stops_a_runaway_loop(cfg, lead):
    roomy_cfg = with_limits(cfg, max_tool_calls=100, max_llm_turns=3)
    llm = FakeLLM([turn(LOOKUP)])
    result = run_agent(lead, roomy_cfg, llm)

    assert llm.chat_calls == 3
    assert result.status == "partial"


def test_tool_error_goes_back_to_the_agent_and_the_loop_continues(cfg, lead, monkeypatch):
    def broken_lookup(fixtures: dict[str, Any], email: str, full_name: str | None) -> Any:
        raise RuntimeError("enrichment vendor down")

    monkeypatch.setattr(mocks, "resolve_person", broken_lookup)
    llm = FakeLLM([turn(LOOKUP), turn(SUBMIT_INDUSTRY)])
    result = run_agent(lead, cfg, llm)

    # The model saw the error as a tool result, then carried on and submitted.
    tool_result_message = llm.last_messages[-1]
    first_result = json.loads(tool_result_message["content"][0]["content"])
    assert first_result["status"] == "error"
    assert result.status == "live"


def test_invalid_submission_gets_one_correction_then_partial(cfg, lead):
    llm = FakeLLM([turn(SUBMIT_BAD_NAME)])
    result = run_agent(lead, cfg, llm)

    assert llm.chat_calls == 2
    assert result.status == "partial"
    assert "industry" not in fact_names(result)


def test_unknown_or_lookup_fact_names_are_rejected():
    for name in ["lead_score", "first_run_within_2d"]:
        facts, error = validate_submission(
            {"facts": [{"name": name, "value": True, "evidence": "x", "confidence": 0.9}]}, mock=False
        )
        assert facts == []
        assert error is not None and name in error


def test_websites_estimate_sent_as_text_is_stored_as_a_number():
    facts, error = validate_submission(
        {"facts": [{"name": "websites_estimate", "value": "29", "evidence": "brands page", "confidence": 0.8}]},
        mock=False,
    )
    assert error is None
    assert facts[0].value == 29


def test_every_category_has_a_definition():
    for field in ["use_case_segment", "why_now_stage"]:
        assert sorted(CATEGORY_DEFINITIONS[field]) == sorted(categories_for(field))


def test_classify_text_records_a_fact_with_clamped_confidence(cfg, lead):
    classify = ("classify_text", {"text": "pull invoices from supplier portals", "field": "use_case_segment"})
    llm = FakeLLM(
        [turn(classify), turn(SUBMIT_INDUSTRY)],
        structured_reply={"value": "documents", "reason": "downloading invoices", "confidence": 1.4},
    )
    result = run_agent(lead, cfg, llm)

    segment_fact = next(fact for fact in result.facts if fact.name == "use_case_segment")
    assert segment_fact.value == "documents"
    assert segment_fact.confidence == 1.0
    assert segment_fact.mock is False  # classify_text is a live LLM call


def test_agent_exception_falls_back_to_a_form_only_score(cfg, lead):
    result = score_signup(lead, cfg, llm=BrokenLLM(), mock_skyvern=True)
    form_only = score_signup(lead, cfg, use_agent=False)

    assert result.enrichment == "failed"
    assert "enrichment_failed" in result.flags
    assert result.total == form_only.total
    assert result.route == form_only.route


def test_knocked_out_lead_never_calls_the_llm(cfg, make_signup):
    llm = FakeLLM([turn(LOOKUP)])
    result = score_signup(make_signup(who_its_for="School"), cfg, llm=llm, mock_skyvern=True)

    assert llm.chat_calls == 0
    assert result.knocked_out
    assert result.enrichment == "none"


def test_cache_hit_makes_no_llm_calls(cfg, lead):
    first = run_agent(lead, cfg, FakeLLM([turn(LOOKUP), turn(SUBMIT_INDUSTRY)]))

    second_llm = FakeLLM([turn(LOOKUP)])
    second = run_agent(lead, cfg, second_llm)

    assert second.status == "cached"
    assert second_llm.chat_calls == 0
    assert second.facts == first.facts


def test_mock_tools_are_labelled_in_the_trace(cfg, lead):
    result = run_agent(lead, cfg, FakeLLM([turn(LOOKUP), turn(SUBMIT_INDUSTRY)]))

    for event in result.trace:
        if event.tool == "resolve_person":
            assert event.mock
    for fact in result.facts:
        if fact.source == "resolve_person":
            assert fact.mock


def test_skyvern_wait_never_exceeds_the_agent_time_left(cfg, lead, monkeypatch):
    waits = []

    def fake_browse(url: str, questions: list[str], cfg: ScoringConfig, timeout_seconds: float) -> dict[str, Any]:
        waits.append(timeout_seconds)
        return {"status": "completed", "industry": "Wholesale", "recording_url": None}

    monkeypatch.setattr(skyvern, "browse", fake_browse)
    # The whole agent gets 60 seconds: less than one Skyvern task is normally allowed.
    agent = cfg.agent.model_copy(update={"timeout_seconds": 60})
    short_cfg = cfg.model_copy(update={"agent": agent})
    browse = ("browse_company_site", {"url": "https://feesers.com"})

    runner.enrich(lead, ["industry_match"], short_cfg, llm=FakeLLM([turn(browse), turn(SUBMIT_INDUSTRY)]))

    assert 0 < waits[0] <= 60


def test_unavailable_site_is_flagged(cfg, make_signup):
    # The fixtures have no Skyvern page for this domain, like a site that blocks automation.
    lead = make_signup(id="lead_5", email="maria@harborline-logistics.invalid")
    browse = ("browse_company_site", {"url": "https://harborline-logistics.invalid"})
    llm = FakeLLM([turn(browse), turn(("submit_facts", {"facts": []}))])

    result = score_signup(lead, cfg, llm=llm, mock_skyvern=True)

    assert "site_unavailable" in result.flags
