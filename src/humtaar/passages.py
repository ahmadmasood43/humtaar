"""Passages: the pieces of each Item's current Version that search works on.

A Passage is a message, or part of a long message, note or file. Each keeps
its exact offset in the original text, so a match can always be traced back to
the words it came from. Only the current Version of an Item has Passages.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3

# The embedding model reads about 128 tokens; ~600 characters of English fits.
MAX_CHARS = 600
_PARAGRAPH = re.compile(r"\n\s*\n")
_SENTENCE = re.compile(r"[.!?؟۔](?=\s)|\n")  # includes the Urdu question mark and full stop
_SPACE = re.compile(r"\s")


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _last_match(pattern: re.Pattern, text: str, lo: int, hi: int) -> int | None:
    """End offset of the last match of pattern inside text[lo:hi]."""
    end = None
    for m in pattern.finditer(text, lo, hi):
        end = m.end()
    return end


def split(text: str, max_chars: int = MAX_CHARS) -> list[tuple[int, str]]:
    """Split text into (offset, piece) with piece == text[offset:offset+len(piece)].

    Cuts at a paragraph break if there is one in the second half of the window,
    else at a sentence end, else at a space, else mid-word.
    """
    pieces: list[tuple[int, str]] = []
    start, n = 0, len(text)
    while start < n:
        while start < n and text[start].isspace():
            start += 1
        if start >= n:
            break
        if n - start <= max_chars:
            end = n
        else:
            lo, hi = start + max_chars // 2, start + max_chars
            end = (_last_match(_PARAGRAPH, text, lo, hi) or _last_match(_SENTENCE, text, lo, hi)
                   or _last_match(_SPACE, text, lo, hi) or hi)
        piece = text[start:end].rstrip()
        if piece:
            pieces.append((start, piece))
        start = end
    return pieces


def rebuild(conn: sqlite3.Connection, item_id: int) -> int:
    """Replace an Item's Passages with ones from its current Version."""
    conn.execute("DELETE FROM passages WHERE item_id = ?", (item_id,))
    row = conn.execute(
        """SELECT i.kind, v.id AS version_id, v.body, v.uri FROM items i
           JOIN versions v ON v.id = i.current_version_id WHERE i.id = ?""",
        (item_id,),
    ).fetchone()
    if row is None:
        return 0
    parts: list[tuple[int, str]] = [
        (m["seq"], m["text"]) for m in conn.execute(
            "SELECT seq, text FROM messages WHERE version_id = ? ORDER BY seq", (row["version_id"],))
    ]
    if row["body"]:
        parts.append((-1, row["body"]))
    if row["kind"] == "link" and row["uri"]:
        parts.append((-2, row["uri"]))

    rows = [(item_id, row["version_id"], part, offset, piece, text_hash(piece))
            for part, text in parts for offset, piece in split(text)]
    if not rows:  # still findable by its title
        rows.append((item_id, row["version_id"], -1, 0, "", text_hash("")))
    conn.executemany(
        "INSERT INTO passages (item_id, version_id, part, start, text, text_hash) VALUES (?, ?, ?, ?, ?, ?)",
        rows,
    )
    return len(rows)
