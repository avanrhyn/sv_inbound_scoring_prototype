"""Replay mode: anyone can see the agent's work from a recorded run, with no API keys and no live calls."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import cli
from lead_scoring import pipeline
from lead_scoring.agent import cache
from lead_scoring.enrichment import skyvern
from lead_scoring.models import AgentVerdict, EnrichmentResult, Fact, TraceEvent
from lead_scoring.pipeline import score_signup
from scripts.export_replay import assert_no_secrets, clean


@pytest.fixture
def replay_dir(tmp_path, monkeypatch) -> Path:
    """An empty replay folder, so tests never read the real examples/replay/."""
    folder = tmp_path / "replay"
    folder.mkdir()
    monkeypatch.setattr(cache, "REPLAY_DIR", folder)
    return folder


@pytest.fixture
def live_attempts(monkeypatch) -> list[str]:
    """Record any attempt to build the Claude client or call Skyvern. Replay must make neither."""
    attempts: list[str] = []

    class RecordingLLM:
        def __init__(self, cfg: Any) -> None:
            attempts.append("built the Claude client")

    def recording_browse(*args: Any, **kwargs: Any) -> dict[str, Any]:
        attempts.append("called Skyvern")
        return {"status": "unavailable"}

    monkeypatch.setattr(pipeline, "AnthropicLLM", RecordingLLM)
    monkeypatch.setattr(skyvern, "browse", recording_browse)
    return attempts


def write_recording(folder: Path, lead_id: str) -> None:
    """A small recorded run: one fact the agent found, its trace, and a shadow verdict.

    The file name carries a cache-style hash, which replay must ignore.
    """
    recording = EnrichmentResult(
        facts=[Fact(name="industry", value="Hospitals and Health Care", evidence="home page", source="agent", confidence=0.9)],
        trace=[TraceEvent(kind="facts", summary="agent submitted 1 fact(s): industry=Hospitals and Health Care")],
        status="live",
        agent_verdict=AgentVerdict(route="ae", confidence=0.8, reasoning="Strong fit.", key_factors=["payer portals"]),
    )
    (folder / f"{lead_id}-0123456789ab.json").write_text(recording.model_dump_json())


def do_not_load_dotenv() -> None:
    """Stand-in for load_dotenv, so the test can't pick up keys from a local .env file."""


def test_replay_runs_without_keys_or_live_calls(monkeypatch, tmp_path, replay_dir, live_attempts):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("SKYVERN_API_KEY", raising=False)
    monkeypatch.setattr(cli, "load_dotenv", do_not_load_dotenv)
    monkeypatch.setattr(cli, "RESULTS_PATH", tmp_path / "results.json")
    write_recording(replay_dir, "lead_1")

    outcome = CliRunner().invoke(cli.app, ["run", str(cli.DEFAULT_LEADS_PATH), "--replay"])

    assert outcome.exit_code == 0, outcome.output
    assert live_attempts == []
    results = json.loads((tmp_path / "results.json").read_text())
    lead_1 = next(result for result in results if result["signup_id"] == "lead_1")
    assert lead_1["enrichment"] == "replay"
    assert lead_1["agent_verdict"]["route"] == "ae"


def test_lead_without_recording_is_scored_form_only_and_flagged(cfg, make_signup, replay_dir, live_attempts):
    signup = make_signup(id="lead_without_recording")
    replayed = score_signup(signup, cfg, replay=True)
    form_only = score_signup(signup, cfg, use_agent=False)

    assert "no_replay" in replayed.flags
    assert replayed.total == form_only.total
    assert replayed.route == form_only.route
    assert live_attempts == []


def test_export_strips_private_skyvern_links():
    removed: list[str] = []
    recording = {
        "trace": [
            {
                "data": {
                    "recording_url": "https://api.skyvern.com/v1/artifacts/a_1/content",
                    "run_id": "tsk_1",
                    "evidence_urls": ["https://www.feesers.com/"],
                }
            }
        ]
    }
    data = clean(recording, removed)["trace"][0]["data"]

    assert data["recording_url"] is None
    assert data["run_id"] is None
    assert data["evidence_urls"] == ["https://www.feesers.com/"]  # the company's public site is kept
    assert len(removed) == 2


def test_export_refuses_to_publish_a_key():
    with pytest.raises(SystemExit):
        assert_no_secrets('{"note": "sk-ant-not-a-real-key"}', "lead_1.json")
