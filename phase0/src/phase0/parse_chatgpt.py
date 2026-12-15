"""Parser for ChatGPT data exports (conversations.json).

Each conversation stores its messages as a tree in `mapping`, because editing a
message or regenerating a reply creates a branch. The branch the user last saw
ends at `current_node`, so we walk parent links from there back to the root.
"""

from __future__ import annotations

from typing import Any, Iterable, Iterator

from .models import Conversation, Message, epoch_to_iso

# Content types that carry text the user or assistant actually wrote.
_TEXT_TYPES = {"text", "multimodal_text"}
# Model reasoning, tool output and browsing traces are not the user's context.
_SKIP_TYPES = {
    "thoughts",
    "reasoning_recap",
    "tether_browsing_display",
    "tether_quote",
    "execution_output",
    "system_error",
    "user_editable_context",
}


def looks_like_chatgpt(data: Any) -> bool:
    return (
        isinstance(data, list)
        and bool(data)
        and isinstance(data[0], dict)
        and "mapping" in data[0]
    )


def _content_text(content: dict | None) -> str:
    if not isinstance(content, dict):
        return ""
    ctype = content.get("content_type")
    if ctype in _SKIP_TYPES:
        return ""
    if ctype == "code":
        text = content.get("text")
        return text if isinstance(text, str) else ""
    parts = content.get("parts")
    if isinstance(parts, list):
        # Non-string parts are images, audio or file pointers.
        return "\n".join(p for p in parts if isinstance(p, str))
    if ctype not in _TEXT_TYPES:
        text = content.get("text")
        return text if isinstance(text, str) else ""
    return ""


def _branch(conv: dict) -> list[dict]:
    """Nodes on the branch ending at current_node, root first."""
    mapping: dict = conv.get("mapping") or {}
    node_id = conv.get("current_node")
    chain: list[dict] = []
    seen: set[str] = set()
    while node_id and node_id in mapping and node_id not in seen:
        seen.add(node_id)
        node = mapping[node_id]
        chain.append(node)
        node_id = node.get("parent")
    if chain:
        chain.reverse()
        return chain
    # No usable current_node: fall back to every message in time order.
    nodes = [n for n in mapping.values() if isinstance(n, dict) and n.get("message")]
    return sorted(nodes, key=lambda n: (n["message"].get("create_time") or 0))


def _message(node: dict) -> Message | None:
    msg = node.get("message")
    if not isinstance(msg, dict):
        return None
    role = (msg.get("author") or {}).get("role")
    if role not in ("user", "assistant"):
        return None  # system and tool messages
    metadata = msg.get("metadata") or {}
    if metadata.get("is_visually_hidden_from_conversation"):
        return None
    recipient = msg.get("recipient")
    if role == "assistant" and recipient not in (None, "all"):
        return None  # the assistant calling a tool, not talking to the user
    text = _content_text(msg.get("content")).strip()
    if not text:
        return None
    return Message(role=role, text=text, ts=epoch_to_iso(msg.get("create_time")))


def parse(data: Iterable[dict]) -> Iterator[Conversation]:
    for conv in data:
        if not isinstance(conv, dict):
            continue
        external_id = conv.get("conversation_id") or conv.get("id")
        if not external_id:
            continue
        messages = [m for m in (_message(n) for n in _branch(conv)) if m]
        if not messages:
            continue
        yield Conversation(
            source="chatgpt",
            external_id=str(external_id),
            title=(conv.get("title") or "(untitled)").strip(),
            created_at=epoch_to_iso(conv.get("create_time")),
            updated_at=epoch_to_iso(conv.get("update_time")),
            messages=messages,
        )
