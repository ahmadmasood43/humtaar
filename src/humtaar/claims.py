"""Claims: reading, reviewing, keeping Citations pinned, and the Review inbox."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from .db import now
from .projects import ACTIVE

# A Claim is stale when none of its Citations still holds in its Item's current Version.
# No longer standing on its own: the User rejected it, or another Claim now stands for it.
RETIRED = "('rejected', 'merged', 'superseded')"

_IS_STALE = "NOT EXISTS (SELECT 1 FROM citations c WHERE c.claim_id = k.id AND c.stale = 0)"


def _project_names(conn, claim_id: int) -> list[str]:
    return [r["name"] for r in conn.execute(
        f"""SELECT p.name FROM claims k JOIN segment_projects sp ON sp.segment_id = k.segment_id
            JOIN projects p ON p.id = sp.project_id
            WHERE k.id = ? AND k.scope = 'project' AND sp.status IN {ACTIVE} ORDER BY p.name""",
        (claim_id,))]


def get(conn: sqlite3.Connection, claim_id: int) -> dict:
    claim = conn.execute(f"SELECT k.*, {_IS_STALE} AS is_stale FROM claims k WHERE k.id = ?",
                         (claim_id,)).fetchone()
    if claim is None:
        raise KeyError(f"No claim c{claim_id}")
    cites = conn.execute(
        """SELECT c.*, v.number AS version_number, v.title, i.current_version_id = c.version_id AS is_current
           FROM citations c JOIN versions v ON v.id = c.version_id JOIN items i ON i.id = c.item_id
           WHERE c.claim_id = ? ORDER BY c.id""", (claim_id,)).fetchall()
    return {"claim": dict(claim), "citations": [dict(c) for c in cites],
            "projects": _project_names(conn, claim_id)}


def listing(conn: sqlite3.Connection, *, project: str | None = None, personal: bool = False,
            types: list[str] | None = None, include_rejected: bool = False, limit: int = 50) -> list[dict]:
    sql = [f"SELECT k.*, {_IS_STALE} AS is_stale FROM claims k"]
    where, args = [], []
    if project:
        sql.append(f"""JOIN segment_projects sp ON sp.segment_id = k.segment_id AND sp.status IN {ACTIVE}
                       JOIN projects p ON p.id = sp.project_id""")
        where += ["p.name = ? COLLATE NOCASE", "k.scope = 'project'"]
        args.append(project)
    if personal:
        where.append("k.scope = 'personal'")
    if types:
        where.append(f"k.type IN ({','.join('?' * len(types))})")
        args += types
    if not include_rejected:
        where.append(f"k.status NOT IN {RETIRED}")
    if where:
        sql.append("WHERE " + " AND ".join(where))
    sql.append("ORDER BY coalesce(k.valid_at, k.recorded_at) DESC, k.id DESC LIMIT ?")
    args.append(limit)
    return [dict(r) for r in conn.execute(" ".join(sql), args)]


def review_note(row) -> str:
    """How far a Claim has been checked, in words; empty once the User reviewed it."""
    if row["status"] == "unreviewed":
        return "unreviewed"
    return "checked by an assistant" if row["reviewed_by"] == "assistant" else ""


def review(conn: sqlite3.Connection, claim_id: int, action: str, text: str | None = None, *,
           claim_type: str | None = None, by: str = "user") -> None:
    """confirm, reject, edit (new text, a new type, or both) or reset a Claim to unreviewed.

    `by` records who looked: "user", or "assistant" when the User asked one to check.

    A merged or superseded Claim that is reviewed stands on its own again, and the link
    that retired it goes back to the Review inbox.
    """
    before = get(conn, claim_id)["claim"]
    if before["status"] in ("merged", "superseded"):
        conn.execute("UPDATE claims SET replaced_by = NULL WHERE id = ?", (claim_id,))
        conn.execute(
            """UPDATE claim_links SET status = 'suggested', decided_at = NULL
               WHERE status = 'accepted' AND (older_id = ? OR newer_id = ?)""", (claim_id, claim_id))
    if action == "edit":
        text = (text or "").strip()
        if not text and not claim_type:
            raise ValueError("Give the corrected text")
        conn.execute("""UPDATE claims SET text = ?, type = ?, status = 'edited', reviewed_at = ?, reviewed_by = ?
                        WHERE id = ?""",
                     (text or before["text"], claim_type or before["type"], now(), by, claim_id))
        return
    status = {"confirm": "confirmed", "reject": "rejected", "reset": "unreviewed"}.get(action)
    if status is None:
        raise ValueError(f"Unknown action {action}")
    reset = status == "unreviewed"
    conn.execute("UPDATE claims SET status = ?, reviewed_at = ?, reviewed_by = ? WHERE id = ?",
                 (status, None if reset else now(), None if reset else by, claim_id))


def keep_despite_change(conn: sqlite3.Connection, claim_id: int) -> None:
    """The User says a stale Claim still holds: keep it, citing what it quoted then."""
    get(conn, claim_id)
    conn.execute("UPDATE citations SET stale = 0 WHERE claim_id = ?", (claim_id,))
    conn.execute("UPDATE claims SET status = 'confirmed', reviewed_at = ?, reviewed_by = 'user' WHERE id = ?",
                 (now(), claim_id))


# ---------------------------------------------------------------- re-pinning


def _version_texts(conn, version_id: int) -> list[tuple[int, str]]:
    texts = [(m["seq"], m["text"]) for m in conn.execute(
        "SELECT seq, text FROM messages WHERE version_id = ? ORDER BY seq", (version_id,))]
    body = conn.execute("SELECT body FROM versions WHERE id = ?", (version_id,)).fetchone()["body"]
    if body:
        texts.append((-1, body))
    return texts


def repin(conn: sqlite3.Connection, item_id: int, version_id: int) -> tuple[int, int]:
    """Move Citations to a new Version where their exact text still appears (ADR 0003).

    Returns (moved, now stale). A Citation whose text is gone stays pointing at the
    old Version, which is kept, so the User can still see what it quoted.
    """
    texts = _version_texts(conn, version_id)
    moved = stale = 0
    for c in conn.execute("SELECT * FROM citations WHERE item_id = ? AND version_id != ? AND stale = 0",
                          (item_id, version_id)).fetchall():
        best = None
        for part, text in sorted(texts, key=lambda pt: pt[0] != c["part"]):  # same part first
            pos = text.find(c["quote"])
            while pos >= 0:
                distance = (part != c["part"], abs(pos - c["start"]))
                if best is None or distance < best[0]:
                    best = (distance, part, pos)
                pos = text.find(c["quote"], pos + 1)
            if best and best[1] == c["part"]:
                break
        if best:
            _, part, pos = best
            conn.execute("UPDATE citations SET version_id = ?, part = ?, start = ?, end = ? WHERE id = ?",
                         (version_id, part, pos, pos + len(c["quote"]), c["id"]))
            moved += 1
        else:
            conn.execute("UPDATE citations SET stale = 1 WHERE id = ?", (c["id"],))
            stale += 1
    return moved, stale


# ---------------------------------------------------------------- review inbox


@dataclass
class Entry:
    kind: str  # stale, claim, segment
    ref: str  # c12 or s5
    reason: str
    text: str
    detail: str = ""


def inbox(conn: sqlite3.Connection, limit: int = 30) -> tuple[list[Entry], int]:
    """What needs the User's judgement, most important first. Returns (entries, total)."""
    entries: list[Entry] = []
    seen: set[int] = set()

    def add_claims(rows, kind: str, reason) -> None:
        for r in rows:
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            entries.append(Entry(kind, f"c{r['id']}", reason(r) if callable(reason) else reason,
                                 r["text"], f"{r['type'].replace('_', ' ')}, {r['confidence']} confidence"))

    add_claims(conn.execute(
        f"SELECT k.* FROM claims k WHERE k.status NOT IN {RETIRED} AND {_IS_STALE} ORDER BY k.id"),
        "stale", "its quoted text changed in the source")
    for r in conn.execute(
        f"""SELECT l.id, l.relation, l.reason, o.text AS o_text, n.text AS n_text
            FROM claim_links l JOIN claims o ON o.id = l.older_id JOIN claims n ON n.id = l.newer_id
            WHERE l.status = 'suggested' AND o.status NOT IN {RETIRED} AND n.status NOT IN {RETIRED}
            ORDER BY l.relation = 'settles' DESC, l.distance"""):
        reason = ("a newer claim may settle this one" if r["relation"] == "settles"
                  else "these two may say the same thing")
        entries.append(Entry("link", f"l{r['id']}", reason, r["o_text"], r["n_text"]))
    add_claims(conn.execute(
        f"""SELECT DISTINCT k.*, p.name AS project FROM claims k
            JOIN segment_projects sp ON sp.segment_id = k.segment_id AND sp.status IN {ACTIVE}
            JOIN projects p ON p.id = sp.project_id AND p.status = 'active'
            WHERE k.status = 'unreviewed' AND k.type IN ('decision', 'commitment') AND k.scope = 'project'
            ORDER BY coalesce(k.valid_at, k.recorded_at) DESC"""),
        "claim", lambda r: f"new {r['type']} in {r['project']}")
    for r in conn.execute(
        """SELECT s.id, s.topic, s.summary, p.name, v.title FROM segment_projects sp
           JOIN segments s ON s.id = sp.segment_id JOIN projects p ON p.id = sp.project_id
           JOIN items i ON i.id = s.item_id JOIN versions v ON v.id = i.current_version_id
           WHERE sp.status = 'suggested' AND p.status = 'active' ORDER BY s.id"""):
        entries.append(Entry("segment", f"s{r['id']}", f"belongs to {r['name']}?",
                             r["topic"] or r["summary"], f'from "{r["title"]}"'))
    add_claims(conn.execute(
        """SELECT k.* FROM claims k WHERE k.status = 'unreviewed' AND k.origin = 'assistant_proposal'
           ORDER BY k.id"""),
        "claim", "proposed by an assistant")
    add_claims(conn.execute(
        """SELECT k.* FROM claims k WHERE k.status = 'unreviewed' AND k.confidence != 'high'
           ORDER BY k.confidence = 'low' DESC, k.id"""),
        "claim", lambda r: f"{r['confidence']} confidence")
    return entries[:limit], len(entries)
