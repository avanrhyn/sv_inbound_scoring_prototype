"""Publish a recorded agent run for --replay, without leaking private links or keys.

Why this exists: --replay lets anyone see the agent's work without API keys, using recorded runs
in examples/replay/. Those recordings come from this machine's agent cache (.cache/agent/), which
holds links into a private Skyvern account. This script copies each demo lead's latest live run
into examples/replay/ and cleans it on the way:

  - Skyvern session recordings and run ids are removed (set to null).
  - Any other value pointing at skyvern.com is removed.
  - If anything that looks like a key or token is left, it stops before writing that file.

Evidence URLs on the companies' own public websites are kept.

Run it after a live run of every lead:  python scripts/export_replay.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from lead_scoring.agent import cache
from lead_scoring.config import load
from lead_scoring.models import Signup

PROJECT_DIR = Path(__file__).resolve().parents[1]
LEADS_PATH = PROJECT_DIR / "data" / "demo_leads.json"

# Fields that point into a private Skyvern account: the browser session recording and the run id.
PRIVATE_FIELDS = ["recording_url", "run_id"]

# Text that must never appear in a published file (checked in lower case). Any of it stops the export.
SECRET_MARKERS = ["sk-ant", "api_key", "bearer"]


def main() -> None:
    """Export each demo lead's latest live agent run, cleaned, and say what was written and removed."""
    cfg = load()
    cache.REPLAY_DIR.mkdir(parents=True, exist_ok=True)

    for row in json.loads(LEADS_PATH.read_text()):
        signup = Signup.model_validate(row)

        # Only the current live run for each lead. Older cache files may hold outdated leads or prompts.
        source = cache.cache_path(signup, cfg, mock_skyvern=False)
        if not source.exists():
            print(f"{signup.id}: skipped, no live run cached (knocked out, or not run live yet)")
            continue

        removed: list[str] = []
        cleaned = clean(json.loads(source.read_text()), removed)
        text = json.dumps(cleaned, indent=2)
        assert_no_secrets(text, source.name)

        target = cache.REPLAY_DIR / f"{signup.id}.json"
        target.write_text(text + "\n")
        print(f"{signup.id}: wrote {target.relative_to(PROJECT_DIR)}")
        for location in removed:
            print(f"    removed {location}")


def clean(value: Any, removed: list[str], location: str = "") -> Any:
    """A copy of a JSON value with private Skyvern links and run ids set to null.

    Walks the whole recording (facts, trace, verdict). Each removal is added to `removed`,
    so the script can say exactly what it took out.
    """
    # An object: null out the private fields, clean everything else.
    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            where = f"{location}.{key}" if location else key
            if key in PRIVATE_FIELDS and item is not None:
                removed.append(where)
                cleaned[key] = None
            else:
                cleaned[key] = clean(item, removed, where)
        return cleaned

    # A list: clean each item.
    if isinstance(value, list):
        items = []
        for index, item in enumerate(value):
            items.append(clean(item, removed, f"{location}[{index}]"))
        return items

    # Any other link into Skyvern itself, wherever it appears.
    if isinstance(value, str) and "skyvern.com" in value:
        removed.append(location)
        return None

    return value


def assert_no_secrets(text: str, name: str) -> None:
    """Stop the export if anything that looks like a key or token would be published."""
    lowered = text.lower()
    for marker in SECRET_MARKERS:
        if marker in lowered:
            raise SystemExit(f"Refusing to publish {name}: it contains '{marker}'. Remove it and try again.")


if __name__ == "__main__":
    main()
