"""Shadow verdict tests: a scripted FakeLLM, offline. The verdict must never change how a lead is routed."""

from __future__ import annotations

from typing import Any

import pytest

from lead_scoring.agent.llm import LLMResponse, ToolCall
from lead_scoring.models import Signup
from lead_scoring.pipeline import score_signup
from lead_scoring.verdict import agent_verdict

AE_VERDICT = {"route": "ae", "confidence": 0.8, "reasoning": "Strong fit.", "key_factors": ["healthcare portals"]}
SELF_SERVE_VERDICT = {"route": "self_serve", "confidence": 0.9, "reasoning": "Not convinced.", "key_factors": ["no budget"]}


class FakeLLM:
    """Ends the agent loop straight away and returns a scripted verdict. Records what it was asked."""

    def __init__(self, verdict: dict[str, Any] | None = None, fail: bool = False) -> None:
        self.verdict = verdict or AE_VERDICT
        self.fail = fail
        self.structured_calls = 0
        self.last_structured_input = ""

    def chat(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        # The agent hands in no web facts and finishes, so these tests are only about the verdict.
        submit = ToolCall(id="call_submit", name="submit_facts", args={"facts": []})
        return LLMResponse(text="", tool_calls=[submit], stop_reason="tool_use", raw_content=[])

    def structured(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        self.structured_calls += 1
        self.last_structured_input = user
        if self.fail:
            raise RuntimeError("LLM is down")
        return self.verdict


@pytest.fixture
def ae_lead(make_signup) -> Signup:
    """A lead the rules send to an AE: strong form answers plus a demo request."""
    return make_signup(id="lead_1", demo_requested=True)


def test_disagreeing_verdict_does_not_change_route_or_scores(cfg, ae_lead):
    with_verdict = score_signup(ae_lead, cfg, mock_skyvern=True, llm=FakeLLM(verdict=SELF_SERVE_VERDICT))
    rules_only = score_signup(ae_lead, cfg, use_agent=False)

    assert with_verdict.agent_verdict is not None
    assert with_verdict.agent_verdict.route == "self_serve"
    assert with_verdict.verdict_agrees is False
    # The rules still decide: same route, same scores, same minimums.
    assert with_verdict.route == rules_only.route == "ae"
    assert with_verdict.total == rules_only.total
    assert (with_verdict.fit, with_verdict.need, with_verdict.readiness) == (
        rules_only.fit, rules_only.need, rules_only.readiness,
    )
    assert with_verdict.minimums == rules_only.minimums


def test_verdict_input_has_no_scores_minimums_or_route(cfg, make_signup, make_fact):
    llm = FakeLLM()
    agent_verdict(make_signup(), [make_fact("industry", "Insurance")], cfg, llm)
    sent = llm.last_structured_input.lower()

    assert "insurance" in sent  # the facts are there...
    for forbidden in ["score", "minimum", "signal", "route", "readiness", "total", "top_drivers"]:
        assert forbidden not in sent  # ...but nothing the rules worked out


def test_llm_error_gives_no_verdict_and_a_flag(cfg, ae_lead):
    result = score_signup(ae_lead, cfg, mock_skyvern=True, llm=FakeLLM(fail=True))
    rules_only = score_signup(ae_lead, cfg, use_agent=False)

    assert result.agent_verdict is None
    assert result.verdict_agrees is None
    assert "verdict_failed" in result.flags
    assert result.route == rules_only.route
    assert result.total == rules_only.total


def test_no_agent_and_knocked_out_leads_get_no_verdict(cfg, make_signup):
    llm = FakeLLM()
    no_agent = score_signup(make_signup(), cfg, use_agent=False, llm=llm)
    knocked_out = score_signup(make_signup(who_its_for="School"), cfg, mock_skyvern=True, llm=llm)

    assert llm.structured_calls == 0
    assert no_agent.agent_verdict is None
    assert knocked_out.agent_verdict is None


def test_cached_verdict_is_reused_unless_refresh(cfg, ae_lead):
    first = score_signup(ae_lead, cfg, mock_skyvern=True, llm=FakeLLM(verdict=AE_VERDICT))

    # A rerun reuses the cached verdict, even though this LLM would answer differently.
    second_llm = FakeLLM(verdict=SELF_SERVE_VERDICT)
    second = score_signup(ae_lead, cfg, mock_skyvern=True, llm=second_llm)
    assert second_llm.structured_calls == 0
    assert second.agent_verdict == first.agent_verdict

    # --refresh asks again.
    third_llm = FakeLLM(verdict=SELF_SERVE_VERDICT)
    third = score_signup(ae_lead, cfg, mock_skyvern=True, refresh=True, llm=third_llm)
    assert third_llm.structured_calls == 1
    assert third.agent_verdict is not None
    assert third.agent_verdict.route == "self_serve"


def test_confidence_is_clamped_and_reply_trimmed(cfg, make_signup):
    too_sure = {"route": "ae", "confidence": 1.7, "reasoning": "One. Two. Three.", "key_factors": ["a", "b", "c", "d"]}
    verdict = agent_verdict(make_signup(), [], cfg, FakeLLM(verdict=too_sure))
    assert verdict.confidence == 1.0
    assert verdict.reasoning == "One. Two."
    assert verdict.key_factors == ["a", "b", "c"]

    below_zero = {"route": "self_serve", "confidence": -0.3, "reasoning": "No.", "key_factors": []}
    assert agent_verdict(make_signup(), [], cfg, FakeLLM(verdict=below_zero)).confidence == 0.0
