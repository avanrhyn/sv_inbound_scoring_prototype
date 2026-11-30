"""The enrichment agent loop: bounded and traced. It returns facts, never scores.

Three limits from config keep cost and latency known up front:
  max_tool_calls   how many actions the agent can take
  max_llm_turns    how many round trips to the model (the hard stop for a runaway loop)
  timeout_seconds  wall clock for the whole run
"""

from __future__ import annotations

import time
from typing import Any, Literal

from lead_scoring.agent import cache, prompts
from lead_scoring.agent.llm import LLM, LLMResponse, ToolCall, assistant_message, tool_results_message, user_message
from lead_scoring.agent.tools import TOOL_SCHEMAS, ToolContext, dispatch, is_mock_tool, validate_submission
from lead_scoring.config import ScoringConfig
from lead_scoring.enrichment import mocks
from lead_scoring.models import (
    EnrichmentResult,
    EnrichmentStatus,
    Fact,
    OnEvent,
    Signup,
    ToolOutput,
    TraceEvent,
    TraceKind,
)

# Longest line we print for one trace event.
TRACE_SUMMARY_LENGTH = 160

# The agent gets one chance to fix an invalid submit_facts. The second invalid one ends the run.
MAX_INVALID_SUBMISSIONS = 2

BUDGET_EXHAUSTED_RESULT = {"status": "budget_exhausted", "instruction": "Call submit_facts now with what you have."}

# How one turn of the loop ended: keep going, the agent handed in its facts, or stop early.
TurnOutcome = Literal["continue", "submitted", "stop"]


def enrich(
    signup: Signup,
    gaps: list[str],
    cfg: ScoringConfig,
    *,
    llm: LLM,
    mock_skyvern: bool = False,
    refresh: bool = False,
    on_event: OnEvent | None = None,
) -> EnrichmentResult:
    """Run the enrichment agent for one lead and return the facts it found.

    Checks the disk cache first, so a rerun (for example after a config change) is instant and free.
    """
    path = cache.cache_path(signup, cfg, mock_skyvern)

    if not refresh:
        cached = cache.load(path)
        if cached is not None:
            event = TraceEvent(kind="cache", summary=f"cache hit: {path.name}")
            if on_event is not None:
                on_event(event)
            return cached.model_copy(update={"status": "cached", "trace": [event] + cached.trace})

    result = AgentRun(signup, gaps, cfg, llm, mock_skyvern, on_event).run()

    # Only complete runs are cached; a partial run should get a fresh try next time.
    if result.status == "live":
        cache.save(path, result)
    return result


class AgentRun:
    """One enrichment run for one lead: the conversation, the facts so far, and the budget used."""

    def __init__(
        self,
        signup: Signup,
        gaps: list[str],
        cfg: ScoringConfig,
        llm: LLM,
        mock_skyvern: bool,
        on_event: OnEvent | None,
    ) -> None:
        self.cfg = cfg
        self.llm = llm
        self.trace = TraceRecorder(on_event)
        # When the whole run must stop. Skyvern waits are capped by it too, so the limit really holds.
        self.deadline = time.monotonic() + cfg.agent.timeout_seconds
        self.tool_context = ToolContext(
            signup=signup,
            cfg=cfg,
            llm=llm,
            mock_skyvern=mock_skyvern,
            fixtures=mocks.load_fixtures(),
            deadline=self.deadline,
        )
        self.system = prompts.system_prompt(gaps)
        self.messages = [user_message(prompts.first_message(signup, gaps, cfg))]

        self.facts: list[Fact] = []
        self.tool_calls_used = 0
        self.skyvern_tasks_used = 0
        self.budget_exhausted = False  # set once the tool budget runs out
        self.nudged = False  # we've already asked it once to submit
        self.invalid_submissions = 0
        self.site_unavailable = False  # set if the company's website couldn't be read

    def run(self) -> EnrichmentResult:
        """Take turns until the agent submits, a limit is hit, or it stops cooperating.

        max_llm_turns is the hard stop: even a model that ignores every instruction can't loop forever.
        """
        for turn_number in range(1, self.cfg.agent.max_llm_turns + 1):
            # The time limit is checked before each turn, so a slow run ends cleanly.
            if time.monotonic() >= self.deadline:
                self.trace.add("budget", "time limit reached, ending as partial")
                return self.finish("partial")

            outcome = self.take_turn(turn_number)
            if outcome == "submitted":
                return self.finish("live")
            if outcome == "stop":
                return self.finish("partial")

        self.trace.add("budget", "max_llm_turns reached, ending as partial")
        return self.finish("partial")

    def take_turn(self, turn_number: int) -> TurnOutcome:
        """One round trip: ask the model, run the tools it called, send the results back.

        Returns "submitted" when the agent handed in valid facts, "stop" when the run should end
        early, and "continue" otherwise.
        """
        started = time.monotonic()
        response = self.llm.chat(self.system, self.messages, TOOL_SCHEMAS)
        self.trace.add("llm", llm_summary(turn_number, response), ms=ms_since(started))
        self.messages.append(assistant_message(response))

        # No tool call: remind it once to submit, then stop.
        if not response.tool_calls:
            if self.nudged:
                self.trace.add("budget", "agent stopped without submitting, ending as partial")
                return "stop"
            self.nudged = True
            self.messages.append(user_message("Call submit_facts now."))
            return "continue"

        # Grace rule: once the tool budget is spent, the agent gets one more turn and may only submit.
        if self.budget_exhausted and not calls_tool(response.tool_calls, "submit_facts"):
            self.trace.add("budget", "agent ignored the budget, ending as partial")
            return "stop"

        results = []
        for call in response.tool_calls:
            if call.name == "submit_facts":
                accepted, content = self.handle_submit(call)
                if accepted:
                    return "submitted"
                if self.invalid_submissions >= MAX_INVALID_SUBMISSIONS:
                    self.trace.add("budget", "second invalid submission, ending as partial")
                    return "stop"
            else:
                content = self.handle_tool(call)
            results.append((call.id, self.with_budget(content)))

        self.messages.append(tool_results_message(results))
        return "continue"

    def handle_tool(self, call: ToolCall) -> dict[str, Any]:
        """Run one lookup or browse tool, unless the budget says no."""
        limits = self.cfg.agent
        over_tool_budget = self.tool_calls_used >= limits.max_tool_calls
        over_skyvern_budget = call.name == "browse_company_site" and self.skyvern_tasks_used >= limits.max_skyvern_tasks

        if over_tool_budget or over_skyvern_budget:
            if over_tool_budget:
                self.budget_exhausted = True
            self.trace.add("budget", f"budget spent, refused {call.name}", tool=call.name)
            return dict(BUDGET_EXHAUSTED_RESULT)

        # Fixture-backed tools are labelled [mock] in the trace, so fixture data is never mistaken for real.
        mock = is_mock_tool(call.name, self.tool_context.mock_skyvern)
        self.trace.add("tool_call", f"{call.name}({format_args(call.args)})", tool=call.name, mock=mock, data=call.args)

        started = time.monotonic()
        output = dispatch(call, self.tool_context)
        self.tool_calls_used += 1
        if call.name == "browse_company_site":
            self.skyvern_tasks_used += 1

        # Facts from tools are recorded as they are. The agent never gets to edit them.
        self.facts.extend(output.facts)

        # Remember if the company's website couldn't be read, so the result can flag it.
        if call.name == "browse_company_site" and output.content.get("status") == "unavailable":
            self.site_unavailable = True

        self.trace.add(
            "tool_result", result_summary(output), tool=call.name, mock=mock,
            ms=ms_since(started), data=output.content,
        )
        return output.content

    def handle_submit(self, call: ToolCall) -> tuple[bool, dict[str, Any]]:
        """Check the agent's submitted facts. Returns whether they were accepted, and the reply for the agent.

        An invalid submission gets the error back, so the agent can fix it.
        """
        facts, error = validate_submission(call.args, mock=self.tool_context.mock_skyvern)
        if error is None:
            self.facts.extend(facts)
            self.trace.add("facts", f"agent submitted {len(facts)} fact(s): {fact_list(facts)}", data=call.args)
            return True, {"status": "accepted"}

        self.invalid_submissions += 1
        self.trace.add("error", f"invalid submit_facts: {error}")
        reply = {"status": "invalid", "error": error, "instruction": "Fix these problems and call submit_facts again."}
        return False, reply

    def with_budget(self, content: dict[str, Any]) -> dict[str, Any]:
        """Add the number of tool calls left to a result, so the agent always knows its budget."""
        calls_left = max(0, self.cfg.agent.max_tool_calls - self.tool_calls_used)
        return {**content, "_budget": {"calls_left": calls_left}}

    def finish(self, status: EnrichmentStatus) -> EnrichmentResult:
        """Package up the facts and trace. Tool facts are kept even if the agent never submitted."""
        return EnrichmentResult(
            facts=self.facts, trace=self.trace.events, status=status, site_unavailable=self.site_unavailable
        )


class TraceRecorder:
    """Collects trace events and streams each one as it happens, so --trace shows the run live."""

    def __init__(self, on_event: OnEvent | None) -> None:
        self.events: list[TraceEvent] = []
        self.on_event = on_event

    def add(
        self,
        kind: TraceKind,
        summary: str,
        *,
        tool: str | None = None,
        mock: bool = False,
        ms: int | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        """Record one event and pass it on to whoever is watching."""
        event = TraceEvent(kind=kind, summary=shorten(summary), tool=tool, mock=mock, ms=ms, data=data)
        self.events.append(event)
        if self.on_event is not None:
            self.on_event(event)


# --- Small helpers -----------------------------------------------------------------------------


def calls_tool(calls: list[ToolCall], name: str) -> bool:
    """True if any of the calls is to the named tool."""
    for call in calls:
        if call.name == name:
            return True
    return False


def ms_since(started: float) -> int:
    """Milliseconds since a time.monotonic() reading."""
    return int((time.monotonic() - started) * 1000)


def shorten(text: str) -> str:
    """Cut a long line down to size for the trace."""
    if len(text) <= TRACE_SUMMARY_LENGTH:
        return text
    return text[: TRACE_SUMMARY_LENGTH - 1] + "…"


def format_args(args: dict[str, Any]) -> str:
    """Tool arguments as name=value pairs, for the trace."""
    parts = []
    for name, value in args.items():
        parts.append(f"{name}={value!r}")
    return ", ".join(parts)


def fact_list(facts: list[Fact]) -> str:
    """Facts as name=value pairs, for the trace."""
    parts = []
    for fact in facts:
        parts.append(f"{fact.name}={fact.value}")
    return ", ".join(parts)


def llm_summary(turn_number: int, response: LLMResponse) -> str:
    """One line about a model turn: which tools it chose to call."""
    if not response.tool_calls:
        return f"turn {turn_number}: no tool calls"
    names = []
    for call in response.tool_calls:
        names.append(call.name)
    return f"turn {turn_number}: calls {', '.join(names)}"


def result_summary(output: ToolOutput) -> str:
    """One readable line about what a tool returned."""
    if output.facts:
        return fact_list(output.facts)

    content = output.content
    status = str(content.get("status", "ok"))
    if content.get("reason"):
        return f"{status}: {content['reason']}"
    if content.get("company_name"):
        return f"{status}: {content['company_name']} ({content.get('industry')})"
    return status
