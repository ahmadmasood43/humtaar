"""Normalised conversation model shared by every importer."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class Message:
    role: str  # "user" or "assistant"
    text: str
    ts: str | None = None  # ISO 8601, UTC


@dataclass
class Conversation:
    source: str  # "chatgpt" or "claude"
    external_id: str
    title: str
    created_at: str | None
    updated_at: str | None
    messages: list[Message] = field(default_factory=list)

    @property
    def id(self) -> str:
        return f"{self.source}:{self.external_id}"

    def content_hash(self) -> str:
        payload = json.dumps(
            [self.title, [(m.role, m.text) for m in self.messages]],
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def epoch_to_iso(value: float | int | None) -> str | None:
    if value is None:
        return None
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def normalise_iso(value: str | None) -> str | None:
    """Parse an ISO timestamp from an export and return it in UTC."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()
