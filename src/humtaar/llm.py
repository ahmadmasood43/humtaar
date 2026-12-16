"""Calls to Claude, with your own key. Nothing else in Humtaar talks to a model.

One request shape serves both immediate calls and the Batch API (half price,
results usually within an hour), so a first big import can go through a batch
and later updates run at once.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterator, Protocol

from . import keys

# USD per million tokens (input, output) at standard rates, November 2026; the
# Batch API is half. Estimates only. Haiku 5.5 rates apply to prompts up to 100K tokens.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}
# Models that accept the server-side fallback when a request is declined.
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}


NO_CREDENTIALS = ("No Anthropic credentials found. Sign in with `ant auth login`, "
                  "or store an API key with `humtaar key set`.")


class ModelError(RuntimeError):
    pass


class NoCredentials(ModelError):
    pass


@dataclass
class Request:
    custom_id: str
    model: str
    system: str
    prompt: str
    schema: dict
    max_tokens: int
    effort: str

    def params(self) -> dict:
        return {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": self.system,
            "messages": [{"role": "user", "content": self.prompt}],
            "output_config": {"effort": self.effort,
                              "format": {"type": "json_schema", "schema": self.schema}},
        }


@dataclass
class Result:
    custom_id: str
    data: dict | None
    input_tokens: int = 0
    output_tokens: int = 0
    error: str | None = None


def cost(model: str, input_tokens: int, output_tokens: int, *, batch: bool = False) -> float | None:
    price = PRICES.get(model)
    if price is None:
        return None
    usd = (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000
    return usd / 2 if batch else usd


class ModelClient(Protocol):
    def complete(self, request: Request) -> Result: ...
    def submit_batch(self, requests: list[Request]) -> str: ...
    def batch_ended(self, batch_id: str) -> bool: ...
    def batch_results(self, batch_id: str) -> Iterator[Result]: ...


def _parse(custom_id: str, message) -> Result:
    usage = message.usage
    base = dict(custom_id=custom_id, input_tokens=usage.input_tokens, output_tokens=usage.output_tokens)
    if message.stop_reason == "refusal":
        return Result(data=None, error="the model declined this request", **base)
    if message.stop_reason == "max_tokens":
        return Result(data=None, error="the reply was cut off (max_tokens)", **base)
    text = "".join(b.text for b in message.content if b.type == "text")
    try:
        return Result(data=json.loads(text), **base)
    except json.JSONDecodeError as exc:
        return Result(data=None, error=f"the reply was not valid JSON ({exc})", **base)


class AnthropicClient:
    def __init__(self):
        import anthropic

        key = keys.get_key("anthropic")
        try:
            # With no key stored, the SDK uses ANTHROPIC_API_KEY or an `ant auth login` profile.
            self._client = anthropic.Anthropic(api_key=key) if key else anthropic.Anthropic()
        except anthropic.AnthropicError as exc:
            raise NoCredentials(NO_CREDENTIALS) from exc
        self._anthropic = anthropic

    def _call(self, fn, *args, **kwargs):
        """Run one SDK call, turning credential problems into a short message."""
        try:
            return fn(*args, **kwargs)
        except self._anthropic.AuthenticationError as exc:
            raise NoCredentials("Your Anthropic key was rejected. Run `humtaar key set`.") from exc
        except TypeError as exc:  # raised while building a request that has no credentials
            if "authentication" in str(exc):
                raise NoCredentials(NO_CREDENTIALS) from exc
            raise

    def complete(self, request: Request) -> Result:
        try:
            if request.model in _FALLBACK_MODELS:
                message = self._call(
                    self._client.beta.messages.create,
                    **request.params(), betas=["server-side-fallback-2026-07-01"], fallbacks="default"
                )
            else:
                message = self._call(self._client.messages.create, **request.params())
        except self._anthropic.APIError as exc:
            return Result(request.custom_id, None, error=f"{type(exc).__name__}: {exc}")
        return _parse(request.custom_id, message)

    def submit_batch(self, requests: list[Request]) -> str:
        batch = self._call(
            self._client.messages.batches.create, requests=[{"custom_id": r.custom_id, "params": r.params()} for r in requests]
        )
        return batch.id

    def batch_ended(self, batch_id: str) -> bool:
        return self._call(self._client.messages.batches.retrieve, batch_id).processing_status == "ended"

    def batch_results(self, batch_id: str) -> Iterator[Result]:
        for entry in self._call(self._client.messages.batches.results, batch_id):
            if entry.result.type == "succeeded":
                yield _parse(entry.custom_id, entry.result.message)
            elif entry.result.type == "errored":
                yield Result(entry.custom_id, None, error=str(entry.result.error))
            else:  # canceled or expired: the item stays pending and is tried again
                yield Result(entry.custom_id, None, error=entry.result.type)
