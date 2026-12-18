"""Calls to a model: Claude with your own key, or a model served on this computer.
Nothing else in Humtaar talks to a model.

Which model does a job is the User's choice (config.ModelsConfig), one of:
- a Claude model id such as "claude-haiku-5-5": the Anthropic API, with your key;
- "local:NAME": an OpenAI-compatible server on this computer (Ollama, LM Studio,
  llama.cpp); nothing leaves the machine;
- "assistant": no call from here. A connected Assistant (for example Claude with
  a subscription) does the job through the MCP tools.

One request shape serves both immediate calls and the Batch API (half price,
results usually within an hour), so a first big import can go through a batch
and later updates run at once.
"""

from __future__ import annotations

import ipaddress
import json
import re
import urllib.error
import urllib.parse
import urllib.request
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


ASSISTANT = "assistant"
LOCAL_PREFIX = "local:"


def provider(model: str) -> str:
    """'anthropic', 'local' or 'assistant'. Raises ValueError for anything else."""
    model = model.strip()
    if model == ASSISTANT:
        return "assistant"
    if model.startswith(LOCAL_PREFIX) and model[len(LOCAL_PREFIX):].strip():
        return "local"
    if re.fullmatch(r"claude-[a-z0-9.\-]+", model):
        return "anthropic"
    raise ValueError(f'Unknown model "{model}". Use a Claude model id such as {DEFAULT_MODELS[0]}, '
                     f'"local:NAME" for a model on this computer, or "assistant" for your connected assistant.')


DEFAULT_MODELS = list(PRICES)


class AssistantOnly(ModelError):
    """The User chose to have their connected assistant do this job."""


def client_for(model: str, local_url: str = "http://127.0.0.1:11434/v1") -> "ModelClient":
    kind = provider(model)
    if kind == "anthropic":
        return AnthropicClient()
    if kind == "local":
        return LocalClient(local_url)
    raise AssistantOnly("This job is set to your connected assistant (subscription), so Humtaar does not "
                        "call a model itself. Ask the assistant, or choose a model with `humtaar models set`.")


def choices(local_url: str) -> list[tuple[str, str]]:
    """(model, description) pairs to offer: Claude models, local models found, and the assistant."""
    out = [(m, f"Anthropic API, ${p[0]:g} / ${p[1]:g} per million tokens in / out") for m, p in PRICES.items()]
    try:
        names = LocalClient(local_url).models()
    except ModelError:
        names = []
    out += [(LOCAL_PREFIX + n, "on this computer, free") for n in names if "embed" not in n]
    out.append((ASSISTANT, "your Claude subscription: Claude does it when you ask, through MCP"))
    return out


def cost(model: str, input_tokens: int, output_tokens: int, *, batch: bool = False) -> float | None:
    if model.startswith(LOCAL_PREFIX) or model == ASSISTANT:
        return 0.0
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


# ---------------------------------------------------------------- a model on this computer

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)


def _is_loopback(url: str) -> bool:
    host = urllib.parse.urlsplit(url).hostname or ""
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class LocalClient:
    """An OpenAI-compatible chat server on this computer, such as Ollama, LM Studio or llama.cpp.

    Only loopback addresses are accepted, so "local" always means your text stays on this machine.
    """

    TIMEOUT = 900  # seconds: small local models can be slow, especially while the GPU is busy

    def __init__(self, base_url: str):
        if urllib.parse.urlsplit(base_url).scheme not in ("http", "https") or not _is_loopback(base_url):
            raise ModelError(f"local_url must point at this computer (localhost or 127.0.0.1), not {base_url}")
        self.base_url = base_url.rstrip("/")

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(self.base_url + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=self.TIMEOUT) as resp:  # noqa: S310 (loopback only)
            return json.loads(resp.read())

    def models(self) -> list[str]:
        """Model names the server offers."""
        req = urllib.request.Request(self.base_url + "/models")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:  # noqa: S310
                return sorted(m["id"] for m in json.loads(resp.read()).get("data", []))
        except (OSError, ValueError, KeyError):
            return []

    def complete(self, request: Request) -> Result:
        name = request.model.removeprefix(LOCAL_PREFIX)
        body = {
            "model": name,
            "messages": [{"role": "system", "content": request.system},
                         {"role": "user", "content": request.prompt}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "reply", "strict": True, "schema": request.schema}},
            # Thinking models spend part of the budget before answering.
            "max_tokens": request.max_tokens * 2,
            "stream": False,
        }
        try:
            data = self._post("/chat/completions", body)
        except urllib.error.HTTPError as exc:
            return Result(request.custom_id, None, error=f"the local server answered {exc.code}: "
                                                         f"{exc.read()[:200].decode(errors='replace')}")
        except (OSError, ValueError) as exc:
            return Result(request.custom_id, None,
                          error=f"could not reach the local model server at {self.base_url} ({exc}). "
                                "Is it running? For Ollama: `ollama serve`, then `ollama pull " + name + "`.")
        usage = data.get("usage") or {}
        base = dict(custom_id=request.custom_id, input_tokens=usage.get("prompt_tokens", 0),
                    output_tokens=usage.get("completion_tokens", 0))
        try:
            choice = data["choices"][0]
            text = _THINK.sub("", choice["message"].get("content") or "").strip()
        except (KeyError, IndexError, TypeError):
            return Result(data=None, error="the local server sent an unexpected reply", **base)
        if choice.get("finish_reason") == "length":
            return Result(data=None, error="the reply was cut off (max_tokens)", **base)
        text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            return Result(data=json.loads(text), **base)
        except json.JSONDecodeError as exc:
            return Result(data=None, error=f"the reply was not valid JSON ({exc})", **base)

    def submit_batch(self, requests: list[Request]) -> str:
        raise ModelError("Local models process requests one at a time; there is no batch.")

    def batch_ended(self, batch_id: str) -> bool:
        raise ModelError("Local models have no batches.")

    def batch_results(self, batch_id: str) -> Iterator[Result]:
        raise ModelError("Local models have no batches.")
