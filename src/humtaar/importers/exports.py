"""Read an AI chat export (zip, folder or JSON file) and detect which kind it is."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any, Iterator

from . import chatgpt, claude
from .base import ImportedItem

PARSERS = {"chatgpt": chatgpt, "claude": claude}


class UnknownExport(ValueError):
    pass


def _members(path: Path) -> Iterator[tuple[str, Any]]:
    """(name, parsed JSON) for each conversations*.json.

    Zip members are read in memory, never extracted, so a hostile archive cannot
    write files anywhere.
    """
    def wanted(name: str) -> bool:
        base = name.rsplit("/", 1)[-1]
        return base.startswith("conversations") and base.endswith(".json")

    if path.is_file() and path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                if not info.is_dir() and wanted(info.filename):
                    with zf.open(info) as fh:
                        yield info.filename, json.load(fh)
    elif path.is_dir():
        for child in sorted(path.rglob("conversations*.json")):
            with child.open(encoding="utf-8") as fh:
                yield str(child), json.load(fh)
    elif path.is_file() and path.suffix.lower() == ".json":
        with path.open(encoding="utf-8") as fh:
            yield str(path), json.load(fh)
    else:
        raise UnknownExport(f"Not a zip, folder or .json export: {path}")


def read(path: Path) -> tuple[str, list[ImportedItem]]:
    """Return (kind, items) where kind is 'chatgpt' or 'claude'."""
    kind: str | None = None
    items: list[ImportedItem] = []
    found = False
    for name, data in _members(path):
        found = True
        if isinstance(data, list) and not data:
            continue
        this = next((k for k, p in PARSERS.items() if p.recognises(data)), None)
        if this is None:
            raise UnknownExport(f"Not a ChatGPT or Claude export: {name}")
        if kind and this != kind:
            raise UnknownExport("This export mixes ChatGPT and Claude files; import them separately.")
        kind = this
        items.extend(PARSERS[this].parse(data))
    if not found:
        raise UnknownExport(f"No conversations*.json found in {path}")
    if kind is None:
        raise UnknownExport(f"The export at {path} contains no conversations")
    return kind, items
