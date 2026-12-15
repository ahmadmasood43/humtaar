"""Keyword search over imported conversations, used to pick a project's chats."""

from __future__ import annotations

import re
import sqlite3

_TOKEN = re.compile(r"\w[\w'\-.]*", re.UNICODE)


def fts_query(text: str) -> str:
    """Turn free text into a safe FTS5 query: every word quoted, joined with OR.

    Quoting stops punctuation in the user's text from being read as FTS5 syntax.
    BM25 ranking still favours chats that contain more of the words.
    """
    tokens = _TOKEN.findall(text)
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in tokens)


def find(
    conn: sqlite3.Connection,
    query: str,
    *,
    since: str | None = None,
    source: str | None = None,
    limit: int = 20,
    raw: bool = False,
) -> list[dict]:
    """Return matching conversations, best first, with one snippet each."""
    match = query if raw else fts_query(query)
    if not match:
        return []
    rows = conn.execute(
        """SELECT conv_id, seq,
                  bm25(messages_fts, 5.0, 1.0) AS score,
                  snippet(messages_fts, 1, '[', ']', ' … ', 14) AS snip
           FROM messages_fts
           WHERE messages_fts MATCH ?
           ORDER BY score
           LIMIT 5000""",
        (match,),
    ).fetchall()

    best: dict[str, dict] = {}
    for row in rows:  # rows arrive best first, so the first row per chat wins
        hit = best.get(row["conv_id"])
        if hit is None:
            best[row["conv_id"]] = {
                "conv_id": row["conv_id"],
                "score": row["score"],
                "hits": 1,
                "snippet": row["snip"].replace("\n", " "),
            }
        else:
            hit["hits"] += 1

    results = []
    for hit in best.values():
        conv = conn.execute(
            "SELECT source, title, created_at, updated_at, n_messages, n_chars "
            "FROM conversations WHERE id = ?",
            (hit["conv_id"],),
        ).fetchone()
        if conv is None:
            continue
        when = conv["updated_at"] or conv["created_at"] or ""
        if since and when < since:
            continue
        if source and conv["source"] != source:
            continue
        results.append({**hit, **dict(conv)})
    results.sort(key=lambda r: (r["score"], -r["hits"]))
    return results[:limit]
