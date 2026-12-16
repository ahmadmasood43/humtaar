"""Units: the numbered pieces of a Version that a model reads and refers to.

A Conversation's units are its Messages. A note's or file's units are its
sections (split at Markdown headings, long sections split further). Every unit
knows exactly where its text sits in the raw layer, so anything a model says
about a unit can be traced back to the original words.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from .passages import split

SECTION_MAX = 4000
_HEADING = re.compile(r"^#{1,6}\s", re.MULTILINE)


@dataclass(frozen=True)
class Unit:
    index: int
    part: int  # message seq, or -1 for the body
    start: int  # offset of text within that part
    text: str
    label: str  # USER, ASSISTANT or NOTE
    ts: str | None = None

    @property
    def end(self) -> int:
        return self.start + len(self.text)


def _sections(body: str) -> list[tuple[int, str]]:
    starts = sorted({0, *(m.start() for m in _HEADING.finditer(body))})
    out: list[tuple[int, str]] = []
    for a, b in zip(starts, starts[1:] + [len(body)]):
        for offset, piece in split(body[a:b], SECTION_MAX):
            out.append((a + offset, piece))
    return out


def for_version(conn: sqlite3.Connection, version_id: int) -> list[Unit]:
    units: list[Unit] = []
    for m in conn.execute(
        "SELECT seq, role, text, ts FROM messages WHERE version_id = ? ORDER BY seq", (version_id,)
    ):
        units.append(Unit(len(units), m["seq"], 0, m["text"], m["role"].upper(), m["ts"]))
    body = conn.execute("SELECT body FROM versions WHERE id = ?", (version_id,)).fetchone()["body"]
    if body:
        for offset, piece in _sections(body):
            units.append(Unit(len(units), -1, offset, piece, "NOTE"))
    return units


def containing(units: list[Unit], part: int, start: int) -> Unit | None:
    for u in units:
        if u.part == part and u.start <= start < u.end:
            return u
    return None
