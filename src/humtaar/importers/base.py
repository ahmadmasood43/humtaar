from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone


@dataclass
class ImportedMessage:
    role: str  # "user" or "assistant"
    text: str
    ts: str | None = None


@dataclass
class ImportedItem:
    """One Item as read from a Source, before it is stored."""

    external_id: str
    kind: str  # conversation | note | file | link | capture
    title: str
    created_at: str | None = None
    updated_at: str | None = None
    messages: list[ImportedMessage] = field(default_factory=list)
    body: str | None = None
    uri: str | None = None
    metadata: dict = field(default_factory=dict)

    def content_hash(self) -> str:
        """Changes whenever the content a Citation could quote changes."""
        payload = json.dumps(
            [self.title, self.body, self.uri, [(m.role, m.text) for m in self.messages]],
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def epoch_to_iso(value) -> str | None:
    if value is None:
        return None
    try:
        return datetime.fromtimestamp(float(value), tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def normalise_iso(value: str | None) -> str | None:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()
