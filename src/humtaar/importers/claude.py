"""Claude data export (conversations.json)."""

from __future__ import annotations

from typing import Any, Iterable, Iterator

from .base import ImportedItem, ImportedMessage, normalise_iso

ATTACHMENT_CHAR_LIMIT = 4000


def recognises(data: Any) -> bool:
    return isinstance(data, list) and bool(data) and isinstance(data[0], dict) and "chat_messages" in data[0]


def _text(msg: dict) -> str:
    blocks = msg.get("content")
    if isinstance(blocks, list) and blocks:
        # Keep what was said; skip thinking, tool calls and tool results.
        text = "\n".join(
            b["text"] for b in blocks
            if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)
        )
    else:
        text = msg.get("text") if isinstance(msg.get("text"), str) else ""
    for att in msg.get("attachments") or []:
        body = att.get("extracted_content") if isinstance(att, dict) else None
        if isinstance(body, str) and body.strip():
            more = " [truncated]" if len(body) > ATTACHMENT_CHAR_LIMIT else ""
            name = att.get("file_name") or "attachment"
            text += f"\n\n[Attachment: {name}]\n{body[:ATTACHMENT_CHAR_LIMIT]}{more}"
    return text.strip()


def parse(data: Iterable[dict]) -> Iterator[ImportedItem]:
    for conv in data:
        if not isinstance(conv, dict) or not conv.get("uuid"):
            continue
        messages = []
        for msg in conv.get("chat_messages") or []:
            if not isinstance(msg, dict):
                continue
            role = {"human": "user", "assistant": "assistant"}.get(msg.get("sender"))
            text = _text(msg)
            if role and text:
                messages.append(ImportedMessage(role, text, normalise_iso(msg.get("created_at"))))
        if messages:
            yield ImportedItem(
                external_id=str(conv["uuid"]),
                kind="conversation",
                title=(conv.get("name") or "(untitled)").strip(),
                created_at=normalise_iso(conv.get("created_at")),
                updated_at=normalise_iso(conv.get("updated_at")),
                messages=messages,
            )
