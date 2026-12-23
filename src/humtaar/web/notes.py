"""Claims as the web interface shows them: notes, each with its source and what can be done about it."""

from __future__ import annotations

import json
import sqlite3

from .. import claims, links
from ..claims import RETIRED, _IS_STALE
from ..packs import _AI_REPORTED, _INCLUDED
from ..projects import ACTIVE

_COLS = f"""k.*, {_IS_STALE} AS is_stale, {_INCLUDED} AS vouched, {_AI_REPORTED} AS by_ai,
    (SELECT json_group_array(json_object('quote', c.quote, 'title', v.title, 'item_id', c.item_id, 'part', c.part,
                                         'version', v.number, 'current', i.current_version_id = c.version_id))
     FROM citations c JOIN versions v ON v.id = c.version_id JOIN items i ON i.id = c.item_id
     WHERE c.claim_id = k.id) AS sources_json"""


def _note(conn, row) -> dict:
    n = dict(row)
    n["sources"] = json.loads(n.pop("sources_json"))
    n["retired"] = n["status"] in ("rejected", "merged", "superseded")
    n["shared"] = bool(n["vouched"]) and not n["is_stale"] and not n["retired"]
    n["why_not"] = "" if n["shared"] or n["retired"] else (
        "The text this came from has changed since." if n["is_stale"] else
        "Only the AI said this." if n["asserted_by"] == "assistant_unconfirmed" else
        "This one is less certain.")
    # What Undo restores: who had vouched for it, if anyone.
    n["was"] = (n["reviewed_by"] or "user") if n["status"] in ("confirmed", "edited") else ""
    n["newer"] = None if n["retired"] else conn.execute(
        f"""SELECT l.id AS link_id, k.text FROM claim_links l JOIN claims k ON k.id = l.newer_id
            WHERE l.older_id = ? AND l.status = 'suggested' AND k.status NOT IN {RETIRED}
            ORDER BY l.distance LIMIT 1""", (n["id"],)).fetchone()
    return n


def one(conn: sqlite3.Connection, claim_id: int) -> dict:
    row = conn.execute(f"SELECT {_COLS} FROM claims k WHERE k.id = ?", (claim_id,)).fetchone()
    if row is None:
        raise KeyError("That note no longer exists.")
    return _note(conn, row)


def of_project(conn: sqlite3.Connection, project_id: int) -> list[dict]:
    return [_note(conn, r) for r in conn.execute(
        f"""SELECT {_COLS} FROM claims k
            WHERE k.scope = 'project' AND k.status NOT IN {RETIRED}
              AND EXISTS (SELECT 1 FROM segment_projects sp WHERE sp.segment_id = k.segment_id
                          AND sp.project_id = ? AND sp.status IN {ACTIVE})
            ORDER BY coalesce(k.valid_at, k.recorded_at) DESC, k.id DESC""", (project_id,)).fetchall()]


def about_you(conn: sqlite3.Connection) -> list[dict]:
    return [_note(conn, r) for r in conn.execute(
        f"""SELECT {_COLS} FROM claims k WHERE k.scope = 'personal' AND k.status NOT IN {RETIRED}
            ORDER BY k.type = 'preference' DESC, coalesce(k.valid_at, k.recorded_at) DESC, k.id DESC""").fetchall()]


def act(conn: sqlite3.Connection, claim_id: int, action: str, *, text: str = "", was: str = "",
        link_id: int = 0) -> None:
    """What the User can do to a note. Everything but edit's old wording can be undone."""
    note = one(conn, claim_id)
    if action == "edit":
        claims.review(conn, claim_id, "edit", text)
    elif action == "remove":
        claims.review(conn, claim_id, "reject")
    elif action == "include":  # the User vouches for it
        if note["is_stale"]:
            claims.keep_despite_change(conn, claim_id)
        else:
            claims.review(conn, claim_id, "confirm")
    elif action == "undo":
        if was in ("user", "assistant"):
            claims.review(conn, claim_id, "confirm", by=was)
        else:
            claims.review(conn, claim_id, "reset")
    elif action in ("replace", "keep_both"):
        link = links.get(conn, link_id)
        if link["older_id"] != claim_id:
            raise ValueError("Those two notes don't belong together")
        if action == "keep_both":
            links.dismiss(conn, link_id)
        elif link["relation"] == "duplicate":
            links.merge(conn, link_id, link["newer_id"])
        else:
            links.settle(conn, link_id)
    else:
        raise ValueError(f"Unknown action {action}")
