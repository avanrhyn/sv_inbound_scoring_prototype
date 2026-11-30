"""Shadow verdict: Claude's own routing call for a lead, made without seeing the rules' answer.

It's recorded and shown next to the rules' route, but it never changes the route. Logging both
side by side is what lets us measure, later, whether agent judgment beats the rules.
"""

from __future__ import annotations

import json
import re
from typing import Any

from lead_scoring import scoring
from lead_scoring.agent import prompts
from lead_scoring.agent.llm import LLM
from lead_scoring.config import ScoringConfig
from lead_scoring.models import AgentVerdict, Fact, Signup, clamp_confidence

MAX_REASONING_SENTENCES = 2
MAX_KEY_FACTORS = 3

# The reply must match this shape exactly, so it can sit in a table next to the rules' route.
VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "route": {"type": "string", "enum": ["ae", "self_serve"]},
        "confidence": {"type": "number"},
        "reasoning": {"type": "string"},
        "key_factors": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["route", "confidence", "reasoning", "key_factors"],
    "additionalProperties": False,
}


def agent_verdict(signup: Signup, facts: list[Fact], cfg: ScoringConfig, llm: LLM) -> AgentVerdict:
    """Ask Claude for its own routing call, independent of the rules.

    Shadow mode: recorded and shown next to the rules' route, never used to route.
    PRODUCTION: logged for every lead, compared against outcomes (call booked,
    pilot, contract) and the backtest. Promoted to routing only if it beats the rules.
    """
    reply = llm.structured(prompts.VERDICT_PROMPT, verdict_input(signup, facts, cfg), VERDICT_SCHEMA)

    # Keep the reply inside the agreed shape, whatever the model sent back.
    return AgentVerdict(
        route=reply["route"],
        confidence=clamp_confidence(reply["confidence"]),
        reasoning=first_sentences(reply["reasoning"], MAX_REASONING_SENTENCES),
        key_factors=reply["key_factors"][:MAX_KEY_FACTORS],
    )


def verdict_input(signup: Signup, facts: list[Fact], cfg: ScoringConfig) -> str:
    """What the model sees: the signup and the usable facts. Deliberately no signals, scores, minimums or route.

    If it saw the rules' answer it would tend to agree with it, and the comparison would be worthless.
    """
    lines = ["Signup:", json.dumps(signup.model_dump(exclude_none=True), indent=2), "", "What we found out:"]

    # Same confidence filter as scoring, so both verdicts work from the same evidence.
    usable = scoring.usable_facts(facts, cfg)
    if not usable:
        lines.append("- nothing beyond the form")
    for fact in usable.values():
        lines.append(f"- {fact.name}: {fact.value} ({fact.evidence})")

    return "\n".join(lines)


def first_sentences(text: str, count: int) -> str:
    """The first few sentences of a text, so the reasoning stays short enough to read at a glance."""
    # Split wherever a ".", "!" or "?" is followed by whitespace.
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(sentences[:count])
