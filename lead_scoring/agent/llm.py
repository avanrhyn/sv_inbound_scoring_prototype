"""Thin wrapper around the Anthropic Messages API.

The agent loop uses chat() and the three message helpers at the bottom; classify_text and the
shadow verdict use structured(). Swapping LLM providers would mean changing this file and nothing else.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol

import anthropic

from lead_scoring.config import ScoringConfig

# Room for the model's reasoning plus its reply on each request.
MAX_OUTPUT_TOKENS = 16000


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str
    raw_content: Any = None  # the provider's own content blocks, sent back unchanged next turn


class LLM(Protocol):
    """What the agent loop needs from a language model. Tests use a fake with the same two methods."""

    def chat(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        """One turn of the agent loop: send the conversation and tools, get text and tool calls back."""

    def structured(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        """One request whose reply must match a JSON schema."""


class AnthropicLLM:
    """The real model, through the Anthropic SDK. Reads ANTHROPIC_API_KEY from the environment."""

    def __init__(self, cfg: ScoringConfig) -> None:
        self.model = cfg.agent.model
        # Every request has its own timeout, so one slow call can't eat the agent's whole time budget.
        self.client = anthropic.Anthropic(timeout=cfg.agent.llm_timeout_seconds)

    def chat(self, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        """One turn of the agent loop: send the conversation and the tools, get text and tool calls back."""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=MAX_OUTPUT_TOKENS,
            system=system,
            messages=messages,
            tools=tools,
        )

        text = ""
        tool_calls = []
        for block in response.content:
            if block.type == "text":
                text += block.text
            elif block.type == "tool_use":
                tool_calls.append(ToolCall(id=block.id, name=block.name, args=dict(block.input)))

        return LLMResponse(
            text=text,
            tool_calls=tool_calls,
            stop_reason=response.stop_reason or "",
            raw_content=response.content,
        )

    def structured(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        """One request whose reply must match a JSON schema. Used by classify_text and the shadow verdict.

        The API guarantees the reply matches the schema, so the category is always from the allowed list.
        """
        response = self.client.messages.create(
            model=self.model,
            max_tokens=MAX_OUTPUT_TOKENS,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        for block in response.content:
            if block.type == "text":
                return json.loads(block.text)
        raise ValueError(f"no structured reply (stop_reason={response.stop_reason})")


# --- Message helpers: the only place that knows the provider's message format ------------------


def user_message(text: str) -> dict[str, Any]:
    """A plain user message."""
    return {"role": "user", "content": text}


def assistant_message(response: LLMResponse) -> dict[str, Any]:
    """The model's turn, sent back unchanged so the conversation stays valid."""
    return {"role": "assistant", "content": response.raw_content}


def tool_results_message(results: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    """Every tool result from one turn, in a single message (the API expects them together).

    Each result is a (tool call id, content) pair.
    """
    blocks = []
    for call_id, content in results:
        blocks.append({"type": "tool_result", "tool_use_id": call_id, "content": json.dumps(content, default=str)})
    return {"role": "user", "content": blocks}
