"""Keyword search over the current Version of every Item."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

_TOKEN = re.compile(r"\w[\w'\-.]*", re.UNICODE)


@dataclass
class Hit:
    item_id: int
    title: str
    kind: str
    source_label: str
    date: str
    part: int  # message number, or -1 for a body, -2 for a link
    snippet: str
    score: float
    hits: int
    status: str


def fts_query(text: str) -> str:
    """Free text to a safe FTS5 query: each word quoted, joined with OR."""
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in _TOKEN.findall(text))


def search(
    conn: sqlite3.Connection,
    query: str,
    *,
    source_kind: str | None = None,
    since: str | None = None,
    limit: int = 20,
    include_missing: bool = False,
) -> list[Hit]:
    match = fts_query(query)
    if not match:
        return []
    rows = conn.execute(
        """SELECT item_id, part, bm25(search_index, 5.0, 1.0) AS score,
                  snippet(search_index, 1, '[', ']', ' … ', 16) AS snip
           FROM search_index WHERE search_index MATCH ?
           ORDER BY score LIMIT 5000""",
        (match,),
    ).fetchall()

    best: dict[int, dict] = {}
    for row in rows:  # best rows first, so the first row per item wins
        entry = best.setdefault(row["item_id"], {"row": row, "hits": 0})
        entry["hits"] += 1

    hits: list[Hit] = []
    for item_id, entry in best.items():
        meta = conn.execute(
            """SELECT i.kind, i.status, i.created_at, v.title, v.source_updated_at,
                      s.kind AS source_kind, s.label
               FROM items i JOIN versions v ON v.id = i.current_version_id
               JOIN sources s ON s.id = i.source_id WHERE i.id = ?""",
            (item_id,),
        ).fetchone()
        if meta is None:
            continue
        if meta["status"] == "missing" and not include_missing:
            continue
        if source_kind and meta["source_kind"] != source_kind:
            continue
        date = (meta["source_updated_at"] or meta["created_at"] or "")[:10]
        if since and date and date < since:
            continue
        row = entry["row"]
        hits.append(Hit(
            item_id=item_id, title=meta["title"], kind=meta["kind"], source_label=meta["label"],
            date=date, part=row["part"], snippet=(row["snip"] or "").replace("\n", " "),
            score=row["score"], hits=entry["hits"], status=meta["status"],
        ))
    hits.sort(key=lambda h: (h.score, -h.hits))
    return hits[:limit]
