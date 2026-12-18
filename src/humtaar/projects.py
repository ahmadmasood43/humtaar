"""Projects, Candidate projects, and which Segments belong to which Project.

A Segment's link to a Project has a status:
- auto: the model was sure; applied, shown, and undoable.
- suggested: the model thought so; waits in the Review inbox.
- accepted / rejected: the User decided. Never changed by a model.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from .db import now

ACTIVE = ("auto", "accepted")


def work_key(name: str) -> str:
    return " ".join(name.lower().split())


def active(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM projects WHERE status = 'active' ORDER BY name COLLATE NOCASE").fetchall()


def get(conn: sqlite3.Connection, name: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM projects WHERE name = ? COLLATE NOCASE", (name.strip(),)).fetchone()
    if row is None:
        raise KeyError(f'No project named "{name}". See: humtaar projects')
    return row


def create(conn: sqlite3.Connection, name: str, description: str = "") -> int:
    name = " ".join(name.split())
    if not name:
        raise ValueError("A project needs a name")
    if conn.execute("SELECT 1 FROM projects WHERE name = ? COLLATE NOCASE", (name,)).fetchone():
        raise ValueError(f'A project named "{name}" already exists')
    return conn.execute(
        "INSERT INTO projects (name, description, created_at) VALUES (?, ?, ?)",
        (name, description.strip(), now()),
    ).lastrowid


def rename(conn: sqlite3.Connection, old: str, new: str) -> None:
    project = get(conn, old)
    new = " ".join(new.split())
    clash = conn.execute("SELECT id FROM projects WHERE name = ? COLLATE NOCASE", (new,)).fetchone()
    if clash and clash["id"] != project["id"]:
        raise ValueError(f'A project named "{new}" already exists')
    conn.execute("UPDATE projects SET name = ? WHERE id = ?", (new, project["id"]))


def set_status(conn: sqlite3.Connection, name: str, status: str) -> None:
    conn.execute("UPDATE projects SET status = ? WHERE id = ?", (status, get(conn, name)["id"]))


def delete(conn: sqlite3.Connection, name: str) -> None:
    """Delete a Project. Its Segments and Claims stay, unassigned."""
    conn.execute("DELETE FROM projects WHERE id = ?", (get(conn, name)["id"],))


# ---------------------------------------------------------------- assignments


def set_assignment(conn: sqlite3.Connection, segment_id: int, project_id: int, status: str) -> None:
    conn.execute(
        """INSERT INTO segment_projects (segment_id, project_id, status, decided_at) VALUES (?, ?, ?, ?)
           ON CONFLICT(segment_id, project_id) DO UPDATE SET status = excluded.status,
               decided_at = excluded.decided_at""",
        (segment_id, project_id, status, now()),
    )


def assign_from_model(conn: sqlite3.Connection, segment_id: int, project_name: str, confidence: str) -> None:
    if not project_name.strip() or confidence == "low":
        return
    row = conn.execute("SELECT id FROM projects WHERE name = ? COLLATE NOCASE AND status = 'active'",
                       (project_name.strip(),)).fetchone()
    if row:  # a name the model made up matches nothing and is ignored
        set_assignment(conn, segment_id, row["id"], "auto" if confidence == "high" else "suggested")


def move_segment(conn: sqlite3.Connection, segment_id: int, project_name: str | None) -> None:
    """Put a Segment in one Project (or none). The User's choice; models never undo it."""
    if conn.execute("SELECT 1 FROM segments WHERE id = ?", (segment_id,)).fetchone() is None:
        raise KeyError(f"No segment s{segment_id}")
    target = get(conn, project_name)["id"] if project_name else None
    for r in conn.execute("SELECT project_id FROM segment_projects WHERE segment_id = ?", (segment_id,)).fetchall():
        if r["project_id"] != target:
            set_assignment(conn, segment_id, r["project_id"], "rejected")
    if target is not None:
        set_assignment(conn, segment_id, target, "accepted")


def decide(conn: sqlite3.Connection, segment_id: int, project_name: str, accept: bool) -> None:
    """Accept or reject one suggested link, leaving the Segment's other links alone."""
    project = get(conn, project_name)
    set_assignment(conn, segment_id, project["id"], "accepted" if accept else "rejected")


# ---------------------------------------------------------------- candidates


@dataclass
class Candidate:
    key: str
    name: str
    items: int
    segments: int
    claims: int


def candidates(conn: sqlite3.Connection, *, min_items: int = 2) -> list[Candidate]:
    """Recurring work, by the name the model gave it, not yet in any Project."""
    rows = conn.execute(
        f"""SELECT s.id, s.item_id, s.work_name FROM segments s
            WHERE s.work_name != ''
              AND NOT EXISTS (SELECT 1 FROM segment_projects sp WHERE sp.segment_id = s.id
                              AND sp.status IN {ACTIVE})"""
    ).fetchall()
    dismissed = {r["work_key"] for r in conn.execute("SELECT work_key FROM candidate_dismissals")}
    groups: dict[str, dict] = {}
    for r in rows:
        key = work_key(r["work_name"])
        if key in dismissed:
            continue
        g = groups.setdefault(key, {"names": {}, "items": set(), "segments": []})
        g["names"][r["work_name"]] = g["names"].get(r["work_name"], 0) + 1
        g["items"].add(r["item_id"])
        g["segments"].append(r["id"])
    out = []
    for key, g in groups.items():
        if len(g["items"]) < min_items:
            continue
        marks = ",".join("?" * len(g["segments"]))
        n_claims = conn.execute(f"SELECT count(*) FROM claims WHERE segment_id IN ({marks}) AND status NOT IN ('rejected', 'merged', 'superseded')",
                                g["segments"]).fetchone()[0]
        name = max(g["names"], key=g["names"].get)
        out.append(Candidate(key, name, len(g["items"]), len(g["segments"]), n_claims))
    return sorted(out, key=lambda c: (-c.items, -c.claims, c.key))


def _candidate_segments(conn, key: str) -> list[int]:
    return [r["id"] for r in conn.execute(
        f"""SELECT id, work_name FROM segments s WHERE work_name != ''
            AND NOT EXISTS (SELECT 1 FROM segment_projects sp WHERE sp.segment_id = s.id
                            AND sp.status IN {ACTIVE})""") if work_key(r["work_name"]) == key]


def accept_candidate(conn: sqlite3.Connection, name: str, *, as_name: str | None = None,
                     into: str | None = None, description: str = "") -> tuple[str, int]:
    """Turn a Candidate project into a Project, or merge it into an existing one.

    Returns (project name, segments assigned).
    """
    key = work_key(name)
    segment_ids = _candidate_segments(conn, key)
    if not segment_ids:
        raise KeyError(f'No candidate project "{name}". See: humtaar projects candidates')
    if into:
        project = get(conn, into)
    else:
        target = as_name or next(c.name for c in candidates(conn, min_items=1) if c.key == key)
        project = conn.execute("SELECT * FROM projects WHERE name = ? COLLATE NOCASE", (target,)).fetchone()
        if project is None:
            new_id = create(conn, target, description)
            project = conn.execute("SELECT * FROM projects WHERE id = ?", (new_id,)).fetchone()
    for seg in segment_ids:
        set_assignment(conn, seg, project["id"], "accepted")
    return project["name"], len(segment_ids)


def dismiss_candidate(conn: sqlite3.Connection, name: str) -> None:
    key = work_key(name)
    if not _candidate_segments(conn, key):
        raise KeyError(f'No candidate project "{name}"')
    conn.execute("INSERT OR REPLACE INTO candidate_dismissals (work_key, dismissed_at) VALUES (?, ?)", (key, now()))


def summary(conn: sqlite3.Connection) -> list[dict]:
    return [dict(r) for r in conn.execute(
        f"""SELECT p.name, p.status, p.description,
                   count(DISTINCT s.item_id) AS items,
                   count(DISTINCT k.id) AS claims
            FROM projects p
            LEFT JOIN segment_projects sp ON sp.project_id = p.id AND sp.status IN {ACTIVE}
            LEFT JOIN segments s ON s.id = sp.segment_id
            LEFT JOIN claims k ON k.segment_id = s.id AND k.scope = 'project'
                                AND k.status NOT IN ('rejected', 'merged', 'superseded')
            GROUP BY p.id ORDER BY p.status, p.name COLLATE NOCASE""")]
