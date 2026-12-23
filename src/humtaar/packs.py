"""Context packs: a cited briefing on one Project, written to hand to an Assistant.

Built from Claims, without a model call, so it costs nothing and says only what
the Claims say. What goes in:
- Claims the User confirmed or edited;
- high-confidence Claims the User stated, marked "unreviewed" or "checked by an assistant";
- high-confidence results, open questions and facts only an Assistant reported, marked "reported by an AI";
never decisions, rules or ideas only an Assistant stated, lower-confidence Claims, or stale ones.
When over budget, what an AI reported is left out first, then the least important material.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import date

from . import projects
from .claims import _IS_STALE, review_note
from .projects import ACTIVE

CHARS_PER_TOKEN = 4
DEFAULT_BUDGET = 4000

# (type, heading), most important first: this is also the order things are dropped in reverse.
SECTIONS = [
    ("decision", "Decisions"),
    ("constraint", "Constraints"),
    ("commitment", "Commitments"),
    ("open_question", "Open questions"),
    ("progress", "Where things stand"),
    ("fact", "Background"),
    ("idea", "Ideas not yet decided"),
]
AI_PRIORITY = 100  # after everything of the User's own, and Recent activity
PERSONAL = [("preference", "How I like to work"), ("fact", "About me")]
SOURCE_NAMES = {"chatgpt": "ChatGPT chat", "claude": "Claude chat", "claude_code": "Claude Code session", "notes_folder": "note", "capture": "capture"}

AI_REPORTED = "reported by an AI"
_VOUCHED = "(k.status IN ('confirmed', 'edited') AND k.reviewed_by IS NOT 'assistant')"
# What happened, not what to do: an Assistant's decisions, rules and ideas wait for the User, and so
# does anything a connected Assistant proposed itself.
_AI_REPORTED = f"""(NOT {_VOUCHED} AND k.status IN ('unreviewed', 'confirmed', 'edited') AND k.confidence = 'high'
                    AND k.asserted_by = 'assistant_unconfirmed' AND k.scope = 'project'
                    AND k.type IN ('progress', 'open_question', 'fact') AND k.origin IS NOT 'assistant_proposal')"""
_INCLUDED = f"""({_VOUCHED}
                OR (k.status IN ('unreviewed', 'confirmed', 'edited') AND k.confidence = 'high' AND k.asserted_by = 'user')
                OR {_AI_REPORTED})"""


@dataclass
class Line:
    priority: int
    section: str
    text: str
    citation: dict | None
    note: str  # why the User has not vouched for it; empty if they have


def _rows(conn, project_id: int | None) -> list[sqlite3.Row]:
    scope = ("k.scope = 'personal'" if project_id is None else
             f"""k.scope = 'project' AND EXISTS (SELECT 1 FROM segment_projects sp
                 WHERE sp.segment_id = k.segment_id AND sp.project_id = ? AND sp.status IN {ACTIVE})""")
    return conn.execute(
        f"""SELECT k.*, {_AI_REPORTED} AS by_ai,
                   (SELECT json_object('quote', c.quote, 'title', v.title, 'kind', s.kind,
                                       'date', substr(coalesce(k.valid_at, i.created_at, ''), 1, 10),
                                       'item_id', c.item_id)
                    FROM citations c JOIN items i ON i.id = c.item_id
                    JOIN versions v ON v.id = c.version_id JOIN sources s ON s.id = i.source_id
                    WHERE c.claim_id = k.id AND c.stale = 0 ORDER BY c.id LIMIT 1) AS cite
            FROM claims k
            WHERE {scope} AND {_INCLUDED} AND NOT {_IS_STALE}
            ORDER BY coalesce(k.valid_at, k.recorded_at) DESC, k.id DESC""",
        () if project_id is None else (project_id,),
    ).fetchall()


def _recent(conn, project_id: int, n: int = 5) -> list[sqlite3.Row]:
    return conn.execute(
        f"""SELECT s.summary, v.title, src.kind,
                   substr(coalesce(v.source_updated_at, i.created_at, ''), 1, 10) AS day
            FROM segments s JOIN segment_projects sp ON sp.segment_id = s.id
                 AND sp.project_id = ? AND sp.status IN {ACTIVE}
            JOIN items i ON i.id = s.item_id JOIN versions v ON v.id = i.current_version_id
            JOIN sources src ON src.id = i.source_id
            WHERE s.summary != '' ORDER BY day DESC, s.id DESC LIMIT ?""",
        (project_id, n),
    ).fetchall()


def build(conn: sqlite3.Connection, project_name: str, *, max_tokens: int = DEFAULT_BUDGET,
          include_unreviewed: bool = True) -> str:
    project = projects.get(conn, project_name)
    lines: list[Line] = []
    for rows, sections, first in ((_rows(conn, project["id"]), SECTIONS, 0),
                                  (_rows(conn, None), PERSONAL, len(SECTIONS))):
        for offset, (claim_type, heading) in enumerate(sections):
            for r in rows:
                if r["type"] == claim_type:
                    lines.append(Line(first + offset + (AI_PRIORITY if r["by_ai"] else 0), heading, r["text"],
                                      json.loads(r["cite"]) if r["cite"] else None,
                                      AI_REPORTED if r["by_ai"] else review_note(r)))
    if not include_unreviewed:
        lines = [l for l in lines if not l.note]
    recent = [Line(99, "Recent activity",
                   f"{r['day']} · {r['title']} ({SOURCE_NAMES.get(r['kind'], r['kind'])}): {r['summary']}",
                   None, "") for r in _recent(conn, project["id"])]

    header = [f"# {project['name']}: context"]
    if project["description"]:
        header.append(project["description"])
    header.append(f"_Prepared by Humtaar on {date.today().isoformat()} from my own chats and notes. "
                  "Numbers in brackets point to the sources at the end._")

    # Keep the most important lines that fit the budget, in priority order then newest first.
    budget = max_tokens * CHARS_PER_TOKEN - len("\n\n".join(header))
    kept: list[Line] = []
    used = 0
    for line in sorted(lines + recent, key=lambda l: l.priority):
        cost = len(line.text) + 20 + (len(line.citation["quote"]) + len(line.citation["title"]) + 40
                                      if line.citation else 0)
        if used + cost > budget:
            break  # never let less important lines in ahead of one that did not fit
        kept.append(line)
        used += cost

    out = header[:]
    if any(l.note == "unreviewed" for l in kept):
        out[-1] = out[-1][:-1] + " Items marked (unreviewed) were extracted automatically; I have not checked them._"
    if any(l.note == "checked by an assistant" for l in kept):
        out[-1] = out[-1][:-1] + (" Items marked (checked by an assistant) were compared with their source "
                                  "by an AI assistant, not by me._")
    if any(l.note == AI_REPORTED for l in kept):
        out[-1] = out[-1][:-1] + (f" Items marked ({AI_REPORTED}) are what an AI told me in a chat; "
                                  "I have not confirmed them._")
    sources: list[dict] = []
    for heading in [h for _, h in SECTIONS] + [h for _, h in PERSONAL] + ["Recent activity"]:
        group = [l for l in kept if l.section == heading]
        if not group:
            continue
        if heading == PERSONAL[0][1]:
            out.append("---\nThe following is about me in general, not only this project.")
        out.append(f"## {heading}")
        bullets = []
        for l in group:
            mark = f" ({l.note})" if l.note else ""
            ref = ""
            if l.citation:
                sources.append(l.citation)
                ref = f" [{len(sources)}]"
            bullets.append(f"- {l.text}{mark}{ref}")
        out.append("\n".join(bullets))
    if not any(l.section != "Recent activity" for l in kept):
        out.append("_No reviewed or high-confidence claims for this project yet._")
    if len(kept) < len(lines) + len(recent):
        out.append(f"_{len(lines) + len(recent) - len(kept)} less important items were left out to keep this short._")
    if sources:
        out.append("## Sources\n\n" + "\n".join(
            f'[{n}] "{c["quote"]}" ({SOURCE_NAMES.get(c["kind"], c["kind"])} "{c["title"]}", '
            f'{c["date"] or "date unknown"}, item #{c["item_id"]})'
            for n, c in enumerate(sources, start=1)))
    return "\n\n".join(out) + "\n"
