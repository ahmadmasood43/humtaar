"""'Where did I leave off?': a short brief on one Project, for picking it up again.

Built from dated Segments and Claims without a model call, so it is free, instant
and says nothing the library does not. It shows:
- the last few sessions on the project, newest first;
- the latest decisions;
- open threads: open questions and commitments that still stand;
- where things stand: the latest progress;
- what was recently settled (older claims a newer one superseded).

Unlike a context pack (written for an Assistant, reviewed or confident claims only),
the brief is for the User, so it includes unreviewed claims, marked as such.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field

from . import projects
from .claims import _IS_STALE, review_note
from .projects import ACTIVE


@dataclass
class Brief:
    project: str
    description: str
    last_active: str | None
    sessions: list[dict] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)
    open_questions: list[dict] = field(default_factory=list)
    commitments: list[dict] = field(default_factory=list)
    progress: list[dict] = field(default_factory=list)
    settled: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return dict(self.__dict__)


_IN_PROJECT = f"""k.scope = 'project' AND EXISTS (SELECT 1 FROM segment_projects sp
                  WHERE sp.segment_id = k.segment_id AND sp.project_id = ? AND sp.status IN {ACTIVE})"""

_CLAIM_COLS = """k.id, k.type, k.text, k.status, k.reviewed_by, k.confidence,
                 substr(coalesce(k.valid_at, k.recorded_at), 1, 10) AS day,
                 (SELECT c.item_id FROM citations c WHERE c.claim_id = k.id ORDER BY c.id LIMIT 1) AS item_id,
                 (SELECT c.part FROM citations c WHERE c.claim_id = k.id ORDER BY c.id LIMIT 1) AS part"""


def _claims(conn, project_id: int, claim_type: str, limit: int) -> list[dict]:
    rows = conn.execute(
        f"""SELECT {_CLAIM_COLS} FROM claims k
            WHERE {_IN_PROJECT} AND k.type = ?
              AND k.status IN ('unreviewed', 'confirmed', 'edited') AND k.confidence != 'low'
              AND NOT {_IS_STALE}
            ORDER BY coalesce(k.valid_at, k.recorded_at) DESC, k.id DESC LIMIT ?""",
        (project_id, claim_type, limit)).fetchall()
    return [dict(r) for r in rows]


def build(conn: sqlite3.Connection, project_name: str, *, sessions: int = 4, per_section: int = 6) -> Brief:
    project = projects.get(conn, project_name)
    pid = project["id"]
    recent = conn.execute(
        f"""SELECT s.id, s.item_id, s.first_unit, s.topic, s.summary, v.title,
                   substr(coalesce(m.ts, v.source_updated_at, i.created_at, ''), 1, 10) AS day
            FROM segments s JOIN segment_projects sp ON sp.segment_id = s.id
                 AND sp.project_id = ? AND sp.status IN {ACTIVE}
            JOIN items i ON i.id = s.item_id JOIN versions v ON v.id = i.current_version_id
            LEFT JOIN messages m ON m.version_id = s.version_id AND m.seq = s.last_unit
            ORDER BY day DESC, s.last_unit DESC, s.id DESC LIMIT ?""", (pid, sessions)).fetchall()
    settled = conn.execute(
        f"""SELECT o.id AS old_id, o.text AS old_text, o.type AS old_type, o.status,
                   n.id AS new_id, n.text AS new_text,
                   substr(coalesce(n.valid_at, n.recorded_at), 1, 10) AS day
            FROM claims o JOIN claims n ON n.id = o.replaced_by
            WHERE o.status = 'superseded' AND {_IN_PROJECT.replace('k.', 'o.')}
            ORDER BY o.reviewed_at DESC LIMIT ?""", (pid, per_section)).fetchall()
    return Brief(
        project=project["name"], description=project["description"],
        last_active=recent[0]["day"] if recent else None,
        sessions=[dict(r) for r in recent],
        decisions=_claims(conn, pid, "decision", per_section),
        open_questions=_claims(conn, pid, "open_question", per_section),
        commitments=_claims(conn, pid, "commitment", per_section),
        progress=_claims(conn, pid, "progress", 3),
        settled=[dict(r) for r in settled],
    )


def _line(k: dict) -> str:
    note = review_note(k)
    mark = f" ({note})" if note else ""
    return f"- {k['day'] or 'undated'} · {k['text']}{mark} [c{k['id']}]"


def markdown(brief: Brief) -> str:
    out = [f"# Where you left off: {brief.project}"]
    if brief.description:
        out.append(brief.description)
    if brief.last_active is None:
        out.append("Nothing in this project yet: no conversations or notes have been assigned to it.")
        return "\n\n".join(out) + "\n"
    out.append(f"Last active {brief.last_active}.")
    out.append("## Last sessions\n\n" + "\n".join(
        f"- {s['day'] or 'undated'} · {s['title']}: {s['summary'] or s['topic']} [#{s['item_id']}]"
        for s in brief.sessions))
    for title, rows in (("Where things stand", brief.progress), ("Latest decisions", brief.decisions),
                        ("Open questions", brief.open_questions), ("Commitments", brief.commitments)):
        if rows:
            out.append(f"## {title}\n\n" + "\n".join(_line(k) for k in rows))
    if brief.settled:
        out.append("## Recently settled\n\n" + "\n".join(
            f"- {s['old_text']} [c{s['old_id']}]\n  → {s['day']}: {s['new_text']} [c{s['new_id']}]"
            for s in brief.settled))
    if not any((brief.progress, brief.decisions, brief.open_questions, brief.commitments)):
        out.append("_No claims yet. Run `humtaar extract` (or ask your assistant to process the "
                   "extraction queue) to find decisions and open questions._")
    return "\n\n".join(out) + "\n"
