"""Claude Code sessions, read from the files Claude Code keeps on this computer.

Each session is a .jsonl file under ~/.claude/projects/<project>/. Most of a
session is machinery: tool calls and their output, hidden reasoning, system
reminders, command output, summaries written when a long session is compacted.
We keep only what the User typed and what Claude wrote back, so that a Claim
can never cite the harness as if it were the User. Subagent sessions are skipped.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator

from .base import ImportedItem, ImportedMessage, normalise_iso

# Text the harness adds into "user" turns. Removed wherever it appears.
_HARNESS_TAGS = re.compile(
    r"<(system-reminder|command-name|command-message|command-args|local-command-stdout|"
    r"local-command-stderr|local-command-caveat|task-notification|side-sessions-event|"
    r"ci-monitor-event|user-prompt-submit-hook|bash-stdout|bash-stderr)\b[^>]*>.*?</\1>",
    re.DOTALL,
)
_SKIP_WHOLE = ("[Request interrupted", "Caveat: The messages below were generated")


def _user_text(record: dict) -> str:
    if record.get("isMeta") or record.get("isCompactSummary") or record.get("isVisibleInTranscriptOnly"):
        return ""
    content = (record.get("message") or {}).get("content")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):  # tool results arrive as "user" turns: not the User's words
        text = "\n".join(b.get("text", "") for b in content
                         if isinstance(b, dict) and b.get("type") == "text")
    else:
        return ""
    text = _HARNESS_TAGS.sub("", text).strip()
    return "" if text.startswith(_SKIP_WHOLE) else text


def _assistant_text(record: dict) -> str:
    if record.get("isApiErrorMessage"):
        return ""
    content = (record.get("message") or {}).get("content")
    if not isinstance(content, list):
        return ""
    return "\n".join(b.get("text", "") for b in content
                     if isinstance(b, dict) and b.get("type") == "text").strip()


def parse_session(path: Path) -> ImportedItem | None:
    messages: list[ImportedMessage] = []
    session_id = path.stem
    title = ai_title = cwd = None
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # a line still being written
            if not isinstance(r, dict) or r.get("isSidechain"):
                continue
            kind = r.get("type")
            if kind == "custom-title" and r.get("customTitle"):
                title = r["customTitle"]
            elif kind == "ai-title" and r.get("aiTitle"):
                ai_title = r["aiTitle"]
            if kind not in ("user", "assistant"):
                continue
            cwd = cwd or r.get("cwd")
            text = _user_text(r) if kind == "user" else _assistant_text(r)
            if not text:
                continue
            ts = normalise_iso(r.get("timestamp"))
            if messages and messages[-1].role == kind:
                # Claude Code writes one record per content block: join a turn back together.
                messages[-1].text += "\n\n" + text
            else:
                messages.append(ImportedMessage(kind, text, ts))
    if not any(m.role == "user" for m in messages):
        return None
    first_line = next(m.text for m in messages if m.role == "user").splitlines()[0][:80]
    return ImportedItem(
        external_id=session_id,
        kind="conversation",
        title=(title or ai_title or first_line).strip(),
        created_at=messages[0].ts,
        updated_at=messages[-1].ts,
        messages=messages,
        metadata={"project_folder": cwd} if cwd else {},
    )


def session_files(root: Path) -> Iterator[Path]:
    """Main session files only: subagent sessions live in deeper folders."""
    root = root.expanduser()
    if root.is_dir():
        yield from sorted(root.glob("*/*.jsonl"))
