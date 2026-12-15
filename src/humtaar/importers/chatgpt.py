"""ChatGPT data export (conversations.json).

Messages form a tree because edits and regenerations create branches. We keep
only the branch the User last saw: from `current_node` back to the root.
"""

from __future__ import annotations

from typing import Any, Iterable, Iterator

from .base import ImportedItem, ImportedMessage, epoch_to_iso

_SKIP_TYPES = {
    "thoughts", "reasoning_recap", "tether_browsing_display", "tether_quote",
    "execution_output", "system_error", "user_editable_context",
}


def recognises(data: Any) -> bool:
    return isinstance(data, list) and bool(data) and isinstance(data[0], dict) and "mapping" in data[0]


def _text(content: Any) -> str:
    if not isinstance(content, dict) or content.get("content_type") in _SKIP_TYPES:
        return ""
    if content.get("content_type") == "code":
        return content.get("text") if isinstance(content.get("text"), str) else ""
    parts = content.get("parts")
    if isinstance(parts, list):
        return "\n".join(p for p in parts if isinstance(p, str))
    text = content.get("text")
    return text if isinstance(text, str) else ""


def _branch(conv: dict) -> list[dict]:
    mapping: dict = conv.get("mapping") or {}
    node_id, chain, seen = conv.get("current_node"), [], set()
    while node_id and node_id in mapping and node_id not in seen:
        seen.add(node_id)
        chain.append(mapping[node_id])
        node_id = mapping[node_id].get("parent")
    if chain:
        return chain[::-1]
    nodes = [n for n in mapping.values() if isinstance(n, dict) and n.get("message")]
    return sorted(nodes, key=lambda n: n["message"].get("create_time") or 0)


def _message(node: dict) -> ImportedMessage | None:
    msg = node.get("message")
    if not isinstance(msg, dict):
        return None
    role = (msg.get("author") or {}).get("role")
    if role not in ("user", "assistant"):
        return None
    if (msg.get("metadata") or {}).get("is_visually_hidden_from_conversation"):
        return None
    if role == "assistant" and msg.get("recipient") not in (None, "all"):
        return None  # a tool call, not a reply to the User
    text = _text(msg.get("content")).strip()
    return ImportedMessage(role, text, epoch_to_iso(msg.get("create_time"))) if text else None


def parse(data: Iterable[dict]) -> Iterator[ImportedItem]:
    for conv in data:
        if not isinstance(conv, dict):
            continue
        external_id = conv.get("conversation_id") or conv.get("id")
        messages = [m for m in map(_message, _branch(conv)) if m]
        if not external_id or not messages:
            continue
        yield ImportedItem(
            external_id=str(external_id),
            kind="conversation",
            title=(conv.get("title") or "(untitled)").strip(),
            created_at=epoch_to_iso(conv.get("create_time")),
            updated_at=epoch_to_iso(conv.get("update_time")),
            messages=messages,
        )
