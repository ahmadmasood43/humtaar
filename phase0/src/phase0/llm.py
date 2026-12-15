"""A thin model interface so extraction and pack building can be tested offline.

Only the Anthropic implementation exists in Phase 0. The interface keeps the
rest of the code provider-neutral (ADR-007).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

DEFAULT_MODEL = "claude-opus-5-5"

# USD per million tokens (input, output), standard API rates as of November 2026.
# Used only for estimates; check current pricing before relying on them.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}

# Models that accept the server-side refusal fallback. Haiku 5.5 does not.
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}


class LLMError(RuntimeError):
    pass


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def __iadd__(self, other: "Usage") -> "Usage":
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        return self


def cost(model: str, usage: Usage) -> float | None:
    price = PRICES.get(model)
    if not price:
        return None
    return (usage.input_tokens * price[0] + usage.output_tokens * price[1]) / 1_000_000


class LLM(Protocol):
    model: str

    def complete(
        self,
        system: str,
        prompt: str,
        *,
        max_tokens: int,
        effort: str,
        schema: dict | None = None,
    ) -> tuple[str, Usage]:
        """Return the reply text (JSON text when a schema is given) and token usage."""
        ...


class AnthropicLLM:
    def __init__(self, model: str = DEFAULT_MODEL, *, fallback: bool = True):
        import anthropic  # imported here so tests never need credentials

        self.model = model
        self.fallback = fallback and model in _FALLBACK_MODELS
        self._client = anthropic.Anthropic()

    def complete(self, system, prompt, *, max_tokens, effort, schema=None):
        output_config: dict = {"effort": effort}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        kwargs = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config=output_config,
        )
        if self.fallback:
            # On a safety decline, the API re-runs the request on a fallback model.
            resp = self._client.beta.messages.create(
                **kwargs, betas=["server-side-fallback-2026-07-01"], fallbacks="default"
            )
        else:
            resp = self._client.messages.create(**kwargs)

        if resp.stop_reason == "refusal":
            raise LLMError(f"Model declined the request (request id {resp._request_id})")
        if resp.stop_reason == "max_tokens":
            raise LLMError(f"Reply hit max_tokens={max_tokens} (request id {resp._request_id})")
        text = "".join(b.text for b in resp.content if b.type == "text")
        return text, Usage(resp.usage.input_tokens, resp.usage.output_tokens)
