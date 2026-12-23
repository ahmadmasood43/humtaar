"""Search over the current Version of every Item, by keyword and by meaning.

Each method ranks Passages on its own; reciprocal rank fusion (RRF) merges the
two rankings without having to compare BM25 scores with cosine distances. An
Item is ranked by its best Passage.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

from .embeddings import Embedder, has_vectors

_TOKEN = re.compile(r"\w[\w'\-.]*", re.UNICODE)
# Words too common to help keyword search (English and Roman Urdu). Dropped only
# when the query has other words, so searching for "the" still works.
STOPWORDS = frozenset("""
a an and are as at be but by did do does for from had has have how i if in is it its me my of on or
our so that the their them then there these they this to was we were what when where which who why
will with you your
aur bhi hai hain ho hoga hogi ka kab kahan kaise ke ki kya ko main mein mera meri mere ne se tha
the thi wo woh ye yeh
""".split())
RRF_K = 60
CANDIDATES = 300  # passages taken from each method before merging


# Around matched words in Hit.marked. Control characters, so they can't be confused with the text.
MARK_START, MARK_END = "\x02", "\x03"


@dataclass
class Hit:
    item_id: int
    title: str
    kind: str
    source_label: str
    date: str
    part: int  # message number, or -1 for a body, -2 for a link
    snippet: str  # matched words in [brackets]
    marked: str  # the same, between MARK_START and MARK_END
    score: float  # higher is better
    hits: int  # matching passages in this item
    status: str
    matched: str  # "keyword", "meaning" or "both"


def fts_query(text: str) -> str:
    """Free text to a safe FTS5 query: each word quoted, joined with OR."""
    words = _TOKEN.findall(text)
    useful = [w for w in words if w.lower() not in STOPWORDS]
    return " OR ".join('"' + w.replace('"', '""') + '"' for w in (useful or words))


def _filters(source_kind: str | None, since: str | None, include_missing: bool) -> tuple[str, list]:
    sql, args = [], []
    if not include_missing:
        sql.append("i.status = 'active'")
    if source_kind:
        sql.append("s.kind = ?")
        args.append(source_kind)
    if since:
        sql.append("substr(coalesce(v.source_updated_at, i.created_at, ''), 1, 10) >= ?")
        args.append(since)
    return "".join(f" AND {s}" for s in sql), args


_JOINS = """JOIN passages p ON p.id = {pid}
            JOIN items i ON i.id = p.item_id
            JOIN versions v ON v.id = i.current_version_id
            JOIN sources s ON s.id = i.source_id"""


def _keyword(conn, query: str, where: str, args: list) -> list[dict]:
    match = fts_query(query)
    if not match:
        return []
    rows = conn.execute(
        f"""SELECT p.id, bm25(passages_fts, 5.0, 1.0) AS rank_value,
                   snippet(passages_fts, 1, '{MARK_START}', '{MARK_END}', ' … ', 16) AS snip
            FROM passages_fts {_JOINS.format(pid='passages_fts.rowid')}
            WHERE passages_fts MATCH ? {where}
            ORDER BY rank_value LIMIT {CANDIDATES}""",
        [match, *args],
    ).fetchall()
    return [dict(r) for r in rows]


def _meaning(conn, embedder: Embedder, query: str, max_distance: float, where: str, args: list) -> list[dict]:
    if not query.strip() or not has_vectors(conn, embedder.name):
        return []
    q = embedder.embed([query])[0]
    rows = conn.execute(
        f"""SELECT p.id, vec_distance_cosine(x.embedding, ?) AS rank_value
            FROM vectors x {_JOINS.format(pid='p.id')}
            WHERE x.model = ? AND x.text_hash = p.text_hash {where}
            ORDER BY rank_value LIMIT {CANDIDATES}""",
        [q, embedder.name, *args],
    ).fetchall()
    # Past max_distance the text is unrelated, not a weak match: leave it out.
    return [dict(r) for r in rows if r["rank_value"] <= max_distance]


def _fuse(conn, query: str, embedder, max_distance: float, where: str, args: list) -> dict[int, dict]:
    """Passage id -> {score, methods, snip, distance}, merging both rankings by RRF."""
    keyword = _keyword(conn, query, where, args)
    meaning = _meaning(conn, embedder, query, max_distance, where, args) if embedder else []
    fused: dict[int, dict] = {}
    for method, ranked in (("keyword", keyword), ("meaning", meaning)):
        for rank, row in enumerate(ranked):
            entry = fused.setdefault(row["id"], {"score": 0.0, "methods": set(), "snip": None, "distance": None})
            entry["score"] += 1.0 / (RRF_K + rank + 1)
            entry["methods"].add(method)
            if row.get("snip"):
                entry["snip"] = row["snip"]
            if method == "meaning":
                entry["distance"] = row["rank_value"]
    return fused


@dataclass
class Passage:
    id: int
    item_id: int
    part: int
    text: str
    title: str
    kind: str
    date: str
    score: float
    matched: str
    distance: float | None  # cosine distance to the query, when meaning search found it


def passages(conn: sqlite3.Connection, query: str, *, embedder: Embedder | None = None,
             max_meaning_distance: float = 0.8, item_ids: set[int] | None = None,
             limit: int = 8) -> list[Passage]:
    """The best-matching passages themselves (not items), for answering questions."""
    where, args = _filters(None, None, False)
    if item_ids is not None:
        if not item_ids:
            return []
        where += f" AND i.id IN ({','.join('?' * len(item_ids))})"
        args = [*args, *sorted(item_ids)]
    fused = _fuse(conn, query, embedder, max_meaning_distance, where, args)
    best = sorted(fused.items(), key=lambda kv: -kv[1]["score"])[:limit]
    if not best:
        return []
    marks = ",".join("?" * len(best))
    info = {r["id"]: r for r in conn.execute(
        f"""SELECT p.id, p.item_id, p.part, p.text, i.created_at, v.title, v.source_updated_at, s.kind
            FROM passages p JOIN items i ON i.id = p.item_id
            JOIN versions v ON v.id = i.current_version_id
            JOIN sources s ON s.id = i.source_id WHERE p.id IN ({marks})""", [pid for pid, _ in best])}
    return [Passage(id=pid, item_id=info[pid]["item_id"], part=info[pid]["part"], text=info[pid]["text"],
                    title=info[pid]["title"], kind=info[pid]["kind"],
                    date=(info[pid]["source_updated_at"] or info[pid]["created_at"] or "")[:10],
                    score=e["score"], matched="both" if len(e["methods"]) == 2 else next(iter(e["methods"])),
                    distance=e["distance"])
            for pid, e in best]


def search(
    conn: sqlite3.Connection,
    query: str,
    *,
    embedder: Embedder | None = None,
    max_meaning_distance: float = 0.8,
    source_kind: str | None = None,
    since: str | None = None,
    limit: int = 20,
    include_missing: bool = False,
) -> list[Hit]:
    where, args = _filters(source_kind, since, include_missing)
    fused = _fuse(conn, query, embedder, max_meaning_distance, where, args)
    if not fused:
        return []

    marks = ",".join("?" * len(fused))
    info = {r["id"]: r for r in conn.execute(
        f"""SELECT p.id, p.item_id, p.part, p.text, i.kind, i.status, i.created_at,
                   v.title, v.source_updated_at, s.label
            FROM passages p JOIN items i ON i.id = p.item_id
            JOIN versions v ON v.id = i.current_version_id
            JOIN sources s ON s.id = i.source_id WHERE p.id IN ({marks})""",
        list(fused),
    )}

    items: dict[int, Hit] = {}
    for pid, entry in sorted(fused.items(), key=lambda kv: -kv[1]["score"]):
        row = info[pid]
        methods = entry["methods"]
        hit = items.get(row["item_id"])
        if hit is not None:
            hit.hits += 1
            if hit.matched != "both" and hit.matched not in methods:
                hit.matched = "both"
            continue
        marked = (entry["snip"] or row["text"][:200]).replace("\n", " ")
        items[row["item_id"]] = Hit(
            item_id=row["item_id"], title=row["title"], kind=row["kind"], source_label=row["label"],
            date=(row["source_updated_at"] or row["created_at"] or "")[:10], part=row["part"],
            marked=marked, snippet=marked.replace(MARK_START, "[").replace(MARK_END, "]"), score=entry["score"], hits=1, status=row["status"],
            matched="both" if len(methods) == 2 else next(iter(methods)),
        )
    ranked = sorted(items.values(), key=lambda h: (-h.score, -h.hits))
    return ranked[:limit]
