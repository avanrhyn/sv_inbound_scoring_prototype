"""Usage facts come from our own fact store, never from the agent. Offline, with a scripted FakeLLM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from lead_scoring.agent import cache
from lead_scoring.agent.llm import LLMResponse, ToolCall
from lead_scoring.agent.tools import TOOL_SCHEMAS
from lead_scoring.enrichment import mocks
from lead_scoring.pipeline import score_signup
from lead_scoring.scoring import USAGE_SIGNALS, form_signals, gaps, score


class FakeLLM:
    """Ends the agent loop straight away and returns a fixed verdict. Counts every call."""

    def __init__(self) -> None:
        self.chat_calls = 0
        self.structured_calls = 0

    def chat(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        self.chat_calls += 1
        submit = ToolCall(id="call_submit", name="submit_facts", args={"facts": []})
        return LLMResponse(text="", tool_calls=[submit], stop_reason="tool_use", raw_content=[])

    def structured(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        self.structured_calls += 1
        return {"route": "ae", "confidence": 0.8, "reasoning": "Fine.", "key_factors": []}


@pytest.fixture
def fixtures_file(tmp_path, monkeypatch) -> Path:
    """A private copy of data/fixtures.json that a test can edit, like new events reaching the fact store."""
    path = tmp_path / "fixtures.json"
    path.write_text(mocks.FIXTURES_PATH.read_text())
    monkeypatch.setattr(mocks, "FIXTURES_PATH", path)
    return path


def set_usage(path: Path, signup_id: str, usage: dict[str, Any]) -> None:
    """Write usage for one lead into the fixtures copy."""
    fixtures = json.loads(path.read_text())
    fixtures["usage"][signup_id] = usage
    path.write_text(json.dumps(fixtures))


def test_agent_has_no_usage_tool():
    tool_names = [tool["name"] for tool in TOOL_SCHEMAS]
    assert "get_product_usage" not in tool_names


def test_no_agent_runs_still_include_usage(cfg, make_signup):
    # lead_1 has usage in the fixtures: its first run succeeded within 2 days.
    result = score_signup(make_signup(id="lead_1"), cfg, use_agent=False)
    first_run = next(signal for signal in result.signals if signal.name == "first_run_within_2d")

    assert first_run.score == cfg.readiness.first_run_within_2d[True]
    assert first_run.source == "usage"


def test_gaps_never_include_usage_signals(cfg, make_signup):
    signup = make_signup(id="lead_without_usage")
    signals = form_signals(signup, cfg)
    for name in USAGE_SIGNALS:
        assert name not in gaps(signals)

    # They're still listed as missing, so the AE brief can ask about them.
    assert "first_run_within_2d" in score(signup, [], cfg).missing


def test_new_usage_rescores_without_calling_the_agent(cfg, make_signup, fixtures_file):
    # Strong fit and need, but nothing yet that shows readiness: self-serve.
    signup = make_signup(id="lead_new")
    first = score_signup(signup, cfg, mock_skyvern=True, llm=FakeLLM())
    assert first.route == "self_serve"

    # A usage event arrives: the first run succeeded within 2 days.
    set_usage(fixtures_file, "lead_new", {"first_run_within_2d": True, "saved_credentials": None, "run_volume_trend": None})
    llm = FakeLLM()
    second = score_signup(signup, cfg, mock_skyvern=True, llm=llm)

    assert second.route == "ae"
    assert second.readiness > first.readiness
    # No agent run and no verdict call: the agent facts and the verdict came from the cache.
    assert llm.chat_calls == 0
    assert llm.structured_calls == 0
    assert second.enrichment == "cached"


def test_usage_facts_are_not_written_to_the_agent_cache(cfg, make_signup):
    signup = make_signup(id="lead_1")  # has usage in the fixtures
    result = score_signup(signup, cfg, mock_skyvern=True, llm=FakeLLM())
    assert "first_run_within_2d" in [fact.name for fact in result.facts]  # usage counts in the score...

    cached = cache.load(cache.cache_path(signup, cfg, mock_skyvern=True))
    assert cached is not None
    for fact in cached.facts:
        assert fact.name not in USAGE_SIGNALS  # ...but is never stored with the agent's facts
