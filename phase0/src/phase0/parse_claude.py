"""Parser for Claude data exports (conversations.json)."""

from __future__ import annotations

from typing import Any, Iterable, Iterator

from .models import Conversation, Message, normalise_iso

# Attachment text can be whole documents; keep enough to give context.
ATTACHMENT_CHAR_LIMIT = 4000


def looks_like_claude(data: Any) -> bool:
    return (
        isinstance(data, list)
        and bool(data)
        and isinstance(data[0], dict)
        and "chat_messages" in data[0]
    )


def _text(msg: dict) -> str:
    blocks = msg.get("content")
    if isinstance(blocks, list) and blocks:
        # Keep what was said; skip thinking, tool calls and tool results.
        parts = [
            b.get("text", "")
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        text = "\n".join(p for p in parts if isinstance(p, str))
    else:
        text = msg.get("text") if isinstance(msg.get("text"), str) else ""

    for att in msg.get("attachments") or []:
        if not isinstance(att, dict):
            continue
        name = att.get("file_name") or "attachment"
        body = att.get("extracted_content") or ""
        if isinstance(body, str) and body.strip():
            clipped = body[:ATTACHMENT_CHAR_LIMIT]
            more = " [truncated]" if len(body) > ATTACHMENT_CHAR_LIMIT else ""
            text += f"\n\n[Attachment: {name}]\n{clipped}{more}"
    return text.strip()


def parse(data: Iterable[dict]) -> Iterator[Conversation]:
    for conv in data:
        if not isinstance(conv, dict) or not conv.get("uuid"):
            continue
        messages: list[Message] = []
        for msg in conv.get("chat_messages") or []:
            if not isinstance(msg, dict):
                continue
            role = {"human": "user", "assistant": "assistant"}.get(msg.get("sender"))
            text = _text(msg)
            if role and text:
                messages.append(
                    Message(role=role, text=text, ts=normalise_iso(msg.get("created_at")))
                )
        if not messages:
            continue
        yield Conversation(
            source="claude",
            external_id=str(conv["uuid"]),
            title=(conv.get("name") or "(untitled)").strip(),
            created_at=normalise_iso(conv.get("created_at")),
            updated_at=normalise_iso(conv.get("updated_at")),
            messages=messages,
        )
