"""Live Skyvern: visit a company's website in a real browser and extract what the company does.

This is one of only two live calls in the system (the other is the LLM). Whatever happens here,
the agent gets a plain dict back: the extracted data, or {"status": "unavailable"} with a reason.
A slow or blocked site never breaks the run.
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any

from skyvern import Skyvern

from lead_scoring.config import ScoringConfig

PROMPT = (
    "Read this company's website (home page, and About/Products pages if needed). "
    "Do not log in, fill forms, or submit anything. Extract the fields in the schema. "
    "If a field isn't stated on the site, return null for it."
)

COMPANY_SCHEMA = {
    "type": "object",
    "properties": {
        "company_name": {"type": "string", "description": "Legal or brand name of the company"},
        "what_they_do": {"type": "string", "description": "One sentence: what the company sells and to whom"},
        "industry": {
            "type": "string",
            "description": "Best-fit LinkedIn-style industry, e.g. 'Hospitals and Health Care', 'Financial Services'",
        },
        "employee_range_hint": {
            "type": ["string", "null"],
            "description": "Any stated team size or employee count, verbatim",
        },
        "portals_or_vendors_mentioned": {
            "type": "array",
            "items": {"type": "string"},
            "description": "External portals, payers, carriers, suppliers or government systems they mention working with",
        },
        "answers_to_questions": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Short answers to the extra questions in the task, in the same order",
        },
        "evidence_urls": {"type": "array", "items": {"type": "string"}, "description": "Pages the facts came from"},
    },
}

# Skyvern statuses that mean the task has stopped, one way or another.
FINISHED_STATUSES = ["completed", "failed", "terminated", "timed_out", "canceled"]


def browse(url: str, questions: list[str], cfg: ScoringConfig, timeout_seconds: float) -> dict[str, Any]:
    """Run one Skyvern extraction task against a company website and return what it found.

    Never raises: a timeout, a blocked site or any other problem comes back as "unavailable",
    so the agent can note it and move on.
    """
    try:
        return asyncio.run(run_task(url, questions, cfg, timeout_seconds))
    except Exception as error:  # noqa: BLE001 -- the agent gets "unavailable", never an exception
        return {"status": "unavailable", "reason": f"{type(error).__name__}: {error}"}


async def run_task(url: str, questions: list[str], cfg: ScoringConfig, timeout_seconds: float) -> dict[str, Any]:
    """Start a Skyvern task and check on it until it finishes or time runs out.

    If time runs out the task is cancelled, because a task nobody is waiting for would keep
    running and keep costing money.
    """
    client = Skyvern(api_key=os.environ["SKYVERN_API_KEY"])
    run = await client.run_task(
        prompt=task_prompt(questions),
        url=url,
        data_extraction_schema=COMPANY_SCHEMA,
        max_steps=cfg.agent.skyvern_max_steps,
    )

    deadline = time.monotonic() + timeout_seconds
    while run.status not in FINISHED_STATUSES:
        if time.monotonic() >= deadline:
            await client.cancel_run(run.run_id)
            return {
                "status": "unavailable",
                "reason": f"no result after {timeout_seconds:.0f}s, so the task was cancelled",
                "run_id": run.run_id,
                "recording_url": run.recording_url,
            }
        await asyncio.sleep(cfg.agent.skyvern_poll_seconds)
        run = await client.get_run(run.run_id)

    return result_from_run(run)


def result_from_run(run: Any) -> dict[str, Any]:
    """Turn a finished Skyvern run into what the agent sees. Keeps the recording link either way."""
    if run.status != "completed":
        reason = run.failure_reason or f"Skyvern task {run.status}"
        return {"status": "unavailable", "reason": reason, "run_id": run.run_id, "recording_url": run.recording_url}

    return {
        "status": "completed",
        **extracted_fields(run.output),
        "run_id": run.run_id,
        "recording_url": run.recording_url,
    }


def task_prompt(questions: list[str]) -> str:
    """The task instructions, plus any questions the agent wants answered about this company."""
    if not questions:
        return PROMPT
    return PROMPT + " Also answer these questions in answers_to_questions: " + " ".join(questions)


def extracted_fields(output: Any) -> dict[str, Any]:
    """The extracted data as a dict. Skyvern can return a dict, a list or a string, so normalise it."""
    if output is None:
        return {}
    if isinstance(output, dict):
        return output
    return {"raw_output": output}
