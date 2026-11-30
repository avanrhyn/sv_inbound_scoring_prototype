"""score_signup(): the one function everyone calls (the CLI today, a webhook worker in production).

    usage facts → knockout → enrichment agent (facts) → score → route → shadow verdict → brief

The agent step is wrapped so any failure falls back to a form-only score with a flag.
A lead is never dropped or delayed because enrichment broke.
"""

from __future__ import annotations

from lead_scoring import brief, scoring
from lead_scoring.agent import cache, runner
from lead_scoring.agent.llm import LLM, AnthropicLLM
from lead_scoring.config import ScoringConfig
from lead_scoring.enrichment import mocks
from lead_scoring.models import AgentVerdict, EnrichmentResult, Fact, OnEvent, ScoreResult, Signup, TraceEvent
from lead_scoring.verdict import agent_verdict


def score_signup(
    signup: Signup,
    cfg: ScoringConfig,
    *,
    use_agent: bool = True,
    refresh: bool = False,
    mock_skyvern: bool = False,
    on_event: OnEvent | None = None,
    llm: LLM | None = None,
    replay: bool = False,
) -> ScoreResult:
    """Score one signup end to end: knockout, enrichment, scoring, routing, shadow verdict, brief.

    It's the single entry point, so the CLI, the tests and a production webhook all run the same code.
    `llm` is only passed by tests (a scripted fake); normally the real Claude client is created when needed.
    `replay` uses a recorded agent run from examples/replay/ instead of a live one (no keys, no live calls).
    """
    # Usage is our own first-party data, read fresh from the fact store on every run (never from the
    # agent cache). So a new usage event rescores the lead without calling the agent.
    usage_facts = mocks.load_usage_facts(signup.id)
    usage_event = usage_trace_event(usage_facts)
    if on_event is not None:
        on_event(usage_event)

    # Knocked-out leads go straight to self-serve. Skip the agent and the verdict so we don't spend money on them.
    if scoring.knockout(signup, cfg) is not None:
        return scoring.score(signup, usage_facts, cfg)

    # Form-only scoring (--no-agent): no agent and no shadow verdict, but usage still counts (it's free).
    if not use_agent:
        return with_brief(scoring.score(signup, usage_facts, cfg), signup)

    # Replay (--replay): show a recorded agent run, for visitors without API keys. Never calls Claude or Skyvern.
    if replay:
        return score_from_replay(signup, usage_facts, usage_event, cfg, on_event)

    # The agent works only on the signals the form left unknown. There are always some, because
    # industry and spend can only come from the agent.
    gaps = scoring.gaps(scoring.form_signals(signup, cfg))
    enrichment = run_agent_safely(
        signup, gaps, cfg, llm=llm, refresh=refresh, mock_skyvern=mock_skyvern, on_event=on_event
    )

    # Agent facts (cached or live) plus usage facts. Usage goes last, so the freshest data wins.
    facts = enrichment.facts + usage_facts
    result = scoring.score(signup, facts, cfg)
    result = result.model_copy(
        update={
            "enrichment": enrichment.status,
            "trace": [usage_event] + enrichment.trace,
            "flags": result.flags + enrichment_flags(enrichment),
        }
    )

    # Shadow verdict: Claude's own routing call, recorded next to the rules' route but never used to route.
    verdict = shadow_verdict_safely(signup, enrichment, facts, cfg, llm=llm, mock_skyvern=mock_skyvern)
    result = with_verdict(result, verdict)

    return with_brief(result, signup)


def usage_trace_event(usage_facts: list[Fact]) -> TraceEvent:
    """One trace line listing the lead's usage facts, shown before the agent starts."""
    if not usage_facts:
        summary = "usage facts: none yet"
    else:
        parts = []
        for fact in usage_facts:
            parts.append(f"{fact.name}={fact.value}")
        summary = "usage facts: " + ", ".join(parts)
    # In the demo the fact store is a fixture file, so the line is labelled as mock data.
    return TraceEvent(kind="usage", summary=summary, mock=True)


def score_from_replay(
    signup: Signup,
    usage_facts: list[Fact],
    usage_event: TraceEvent,
    cfg: ScoringConfig,
    on_event: OnEvent | None,
) -> ScoreResult:
    """Score a lead from a recorded agent run, so anyone can see the agent's work without API keys.

    Never calls Claude or Skyvern. A lead with no recording is scored on the form (plus usage) and flagged.
    """
    recording = load_replay_safely(signup)
    if recording is None:
        result = scoring.score(signup, usage_facts, cfg)
        result = result.model_copy(update={"flags": result.flags + ["no_replay"]})
        return with_brief(result, signup)

    # Show the recorded steps one by one, under a header that makes clear none of them are live.
    header = TraceEvent(kind="replay", summary="Replaying a recorded run (no live calls)")
    if on_event is not None:
        on_event(header)
        for event in recording.trace:
            on_event(event)

    # Recorded agent facts plus today's usage facts, scored with today's config.
    facts = recording.facts + usage_facts
    result = scoring.score(signup, facts, cfg)
    result = result.model_copy(
        update={
            "enrichment": "replay",
            "trace": [usage_event, header] + recording.trace,
            "flags": result.flags + enrichment_flags(recording),
        }
    )

    # The recorded shadow verdict, if there is one. Nothing is asked for live.
    if recording.agent_verdict is not None:
        result = with_verdict(result, recording.agent_verdict)
    return with_brief(result, signup)


def load_replay_safely(signup: Signup) -> EnrichmentResult | None:
    """The lead's recorded agent run, or None if there isn't one or it can't be read."""
    try:
        return cache.load_replay(signup.id)
    except Exception:  # noqa: BLE001 -- a broken recording falls back to form-only, never crashes
        return None


def run_agent_safely(
    signup: Signup,
    gaps: list[str],
    cfg: ScoringConfig,
    *,
    llm: LLM | None,
    refresh: bool,
    mock_skyvern: bool,
    on_event: OnEvent | None,
) -> EnrichmentResult:
    """Run the enrichment agent, turning any failure into an empty "failed" result.

    This is the fail-safe: the agent can break, but scoring always carries on with the form alone.
    """
    try:
        # Created inside the try, so a missing key or SDK problem also falls back safely.
        if llm is None:
            llm = AnthropicLLM(cfg)
        return runner.enrich(
            signup, gaps, cfg, llm=llm, refresh=refresh, mock_skyvern=mock_skyvern, on_event=on_event
        )
    except Exception as error:  # noqa: BLE001 -- any agent failure must fall back, never crash
        event = TraceEvent(kind="error", summary=f"enrichment failed: {type(error).__name__}: {error}")
        if on_event is not None:
            on_event(event)
        return EnrichmentResult(facts=[], trace=[event], status="failed")


def enrichment_flags(enrichment: EnrichmentResult) -> list[str]:
    """Flags that make enrichment problems visible in the output, instead of hiding them."""
    flags = []
    if enrichment.status == "failed":
        flags.append("enrichment_failed")
    if enrichment.status == "partial":
        flags.append("enrichment_partial")

    # The company's website timed out, blocked automation or didn't exist. This is how a run that
    # finished cleanly can still show a failure (demo lead 5).
    if enrichment.site_unavailable:
        flags.append("site_unavailable")

    return flags


def shadow_verdict_safely(
    signup: Signup,
    enrichment: EnrichmentResult,
    facts: list[Fact],
    cfg: ScoringConfig,
    *,
    llm: LLM | None,
    mock_skyvern: bool,
) -> AgentVerdict | None:
    """Claude's own routing call, reused from the cache when there is one.

    A new verdict sees all the facts (agent and usage) and is saved next to the lead's agent facts
    (when the agent run was cached), so reruns, config changes and usage-only rescores cost nothing.
    Returns None if anything goes wrong: the verdict must never break scoring.
    """
    # A cached agent run carries its verdict. A fresh run (or --refresh) has none yet, so ask for one.
    if enrichment.agent_verdict is not None:
        return enrichment.agent_verdict

    try:
        if llm is None:
            llm = AnthropicLLM(cfg)
        verdict = agent_verdict(signup, facts, cfg, llm)
        cache.save_verdict(signup, cfg, mock_skyvern, verdict)
        return verdict
    except Exception:  # noqa: BLE001 -- a failed verdict is shown as a flag, never raised
        return None


def with_verdict(result: ScoreResult, verdict: AgentVerdict | None) -> ScoreResult:
    """Record the shadow verdict on the result.

    Only the verdict fields (or a failure flag) change. The route, scores and minimums never do.
    """
    if verdict is None:
        return result.model_copy(update={"flags": result.flags + ["verdict_failed"]})
    return result.model_copy(update={"agent_verdict": verdict, "verdict_agrees": verdict.route == result.route})


def with_brief(result: ScoreResult, signup: Signup) -> ScoreResult:
    """Add the AE brief to leads routed to an AE.

    The brief is written after the route is decided, so it can't influence it.
    """
    if result.route != "ae":
        return result
    return result.model_copy(update={"ae_brief": brief.render(result, signup)})
