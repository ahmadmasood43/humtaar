"""A folder of Markdown notes, such as an Obsidian vault."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from .base import ImportedItem

SUFFIXES = {".md", ".markdown"}
_HEADING = re.compile(r"^#\s+(.+?)\s*#*\s*$", re.MULTILINE)
_FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)


def _skipped(rel: Path) -> bool:
    # Hidden folders hold app settings (.obsidian), version control (.git) or trash (.trash).
    return any(part.startswith(".") for part in rel.parts)


def _title(text: str, path: Path) -> str:
    match = _HEADING.search(_FRONT_MATTER.sub("", text, count=1))
    return match.group(1).strip() if match else path.stem


def scan(folder: Path) -> Iterator[ImportedItem]:
    folder = folder.expanduser().resolve()
    for path in sorted(folder.rglob("*")):
        rel = path.relative_to(folder)
        if not path.is_file() or path.suffix.lower() not in SUFFIXES or _skipped(rel):
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        stat = path.stat()
        mtime = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
        yield ImportedItem(
            external_id=rel.as_posix(),
            kind="note",
            title=_title(text, path),
            created_at=mtime,
            updated_at=mtime,
            body=text,
            uri=path.as_uri(),
        )
