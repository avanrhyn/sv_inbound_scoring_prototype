"""Save and load the agent's facts (and shadow verdict) for a lead.

DEMO: One JSON file per lead in .cache/agent/ on this machine. Lets the demo
      re-rank instantly after a config change, and gives a backup if a
      live Skyvern run is slow.
PRODUCTION: A shared fact store (one row per fact, with source and
      fetched_at). Facts expire by type, company facts are keyed by domain
      so colleagues share them, and rescoring always reads from here.
REPLAY: examples/replay/ holds a published, cleaned copy of one recorded run
      per lead (see scripts/export_replay.py). --replay reads it by lead id.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from lead_scoring.config import ScoringConfig
from lead_scoring.models import AgentVerdict, EnrichmentResult, Signup

PROJECT_DIR = Path(__file__).resolve().parents[2]
CACHE_DIR = PROJECT_DIR / ".cache" / "agent"
REPLAY_DIR = PROJECT_DIR / "examples" / "replay"
CACHE_KEY_LENGTH = 12


def cache_path(signup: Signup, cfg: ScoringConfig, mock_skyvern: bool) -> Path:
    """Where a lead's cached agent result lives.

    The file name has a short hash of the lead, the prompt version and the Skyvern mode. Editing
    the lead or the prompt changes it, so stale facts are never reused. The scoring config isn't
    part of it: facts don't depend on weights, so retuning is free. Mock-Skyvern runs get their
    own file, so fixture data is never replayed as if it were a live run.
    """
    skyvern_mode = "mock-skyvern" if mock_skyvern else "live-skyvern"
    text = signup.model_dump_json() + cfg.agent.prompt_version + skyvern_mode
    key = hashlib.sha1(text.encode()).hexdigest()[:CACHE_KEY_LENGTH]
    return CACHE_DIR / f"{signup.id}-{key}.json"


def load(path: Path) -> EnrichmentResult | None:
    """A cached agent result, or None if there isn't one."""
    if not path.exists():
        return None
    return EnrichmentResult.model_validate_json(path.read_text())


def save(path: Path, result: EnrichmentResult) -> None:
    """Store an agent result for next time."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result.model_dump_json(indent=2))


def load_replay(signup_id: str) -> EnrichmentResult | None:
    """A recorded agent run for a lead from examples/replay/, or None if there isn't one.

    Looked up by lead id only, ignoring any hash in the file name, so a recording made once keeps
    working after the prompt version changes.
    """
    exact = REPLAY_DIR / f"{signup_id}.json"
    if exact.exists():
        return EnrichmentResult.model_validate_json(exact.read_text())

    # A file copied straight from the cache is named like "lead_2-1a2b3c4d5e6f.json".
    for path in sorted(REPLAY_DIR.glob(f"{signup_id}-*.json")):
        return EnrichmentResult.model_validate_json(path.read_text())
    return None


def save_verdict(signup: Signup, cfg: ScoringConfig, mock_skyvern: bool, verdict: AgentVerdict) -> None:
    """Add the shadow verdict to the lead's cache file, next to the facts it was based on.

    Only complete agent runs are cached. If there's no file there's nothing to add it to, and the
    verdict is simply asked for again next time.
    """
    path = cache_path(signup, cfg, mock_skyvern)
    cached = load(path)
    if cached is None:
        return
    save(path, cached.model_copy(update={"agent_verdict": verdict}))
