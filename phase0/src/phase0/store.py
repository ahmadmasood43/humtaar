"""Local SQLite store: conversations, full-text index, projects and extractions.

The database lives in the data directory (HUMTAAR_DATA, default
~/humtaar-data/phase0), never inside the repository.
"""

from __future__ import annotations

import json
import os
import sqlite3
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from . import parse_chatgpt, parse_claude
from .models import Conversation, Message

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    external_id TEXT NOT NULL,
    title TEXT NOT NULL,
    created_at TEXT,
    updated_at TEXT,
    content_hash TEXT NOT NULL,
    n_messages INTEGER NOT NULL,
    n_chars INTEGER NOT NULL,
    ingested_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    conv_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    role TEXT NOT NULL,
    text TEXT NOT NULL,
    ts TEXT,
    PRIMARY KEY (conv_id, seq)
);
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    title, text, conv_id UNINDEXED, seq UNINDEXED,
    tokenize = 'unicode61 remove_diacritics 2'
);
CREATE TABLE IF NOT EXISTS projects (
    name TEXT PRIMARY KEY,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS project_conversations (
    project TEXT NOT NULL REFERENCES projects(name) ON DELETE CASCADE,
    conv_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    added_at TEXT NOT NULL,
    PRIMARY KEY (project, conv_id)
);
CREATE TABLE IF NOT EXISTS extractions (
    conv_id TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    model TEXT NOT NULL,
    project TEXT NOT NULL,
    result_json TEXT NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    PRIMARY KEY (conv_id, content_hash, prompt_version, model, project)
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def data_dir() -> Path:
    path = Path(os.environ.get("HUMTAAR_DATA", Path.home() / "humtaar-data" / "phase0"))
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = path or data_dir() / "corpus.sqlite"
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.executescript(SCHEMA)
    return conn


# ---------------------------------------------------------------- reading exports


def _load_json_members(path: Path) -> Iterator[tuple[str, Any]]:
    """Yield (name, parsed JSON) for every conversations*.json in an export.

    Zip members are read in memory and never extracted, so a hostile archive
    cannot write files outside the data directory.
    """
    def wanted(name: str) -> bool:
        base = name.rsplit("/", 1)[-1]
        return base.startswith("conversations") and base.endswith(".json")

    if path.is_file() and path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                if not info.is_dir() and wanted(info.filename):
                    with zf.open(info) as fh:
                        yield info.filename, json.load(fh)
    elif path.is_dir():
        for child in sorted(path.rglob("conversations*.json")):
            with child.open(encoding="utf-8") as fh:
                yield str(child), json.load(fh)
    elif path.is_file() and path.suffix == ".json":
        with path.open(encoding="utf-8") as fh:
            yield str(path), json.load(fh)
    else:
        raise ValueError(f"Not a zip, folder or .json export: {path}")


def read_export(path: Path) -> Iterator[Conversation]:
    found = False
    for name, data in _load_json_members(path):
        found = True
        if parse_chatgpt.looks_like_chatgpt(data):
            yield from parse_chatgpt.parse(data)
        elif parse_claude.looks_like_claude(data):
            yield from parse_claude.parse(data)
        elif isinstance(data, list) and not data:
            continue
        else:
            raise ValueError(f"Unrecognised export format in {name}")
    if not found:
        raise ValueError(f"No conversations*.json found in {path}")


# ---------------------------------------------------------------- writing


def upsert_conversation(conn: sqlite3.Connection, conv: Conversation) -> str:
    """Insert or refresh one conversation. Returns 'added', 'updated' or 'unchanged'."""
    digest = conv.content_hash()
    row = conn.execute(
        "SELECT content_hash FROM conversations WHERE id = ?", (conv.id,)
    ).fetchone()
    if row and row["content_hash"] == digest:
        return "unchanged"
    if row:
        conn.execute("DELETE FROM messages WHERE conv_id = ?", (conv.id,))
        conn.execute("DELETE FROM messages_fts WHERE conv_id = ?", (conv.id,))
    conn.execute(
        """INSERT INTO conversations
           (id, source, external_id, title, created_at, updated_at, content_hash,
            n_messages, n_chars, ingested_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(id) DO UPDATE SET
             title = excluded.title, created_at = excluded.created_at,
             updated_at = excluded.updated_at, content_hash = excluded.content_hash,
             n_messages = excluded.n_messages, n_chars = excluded.n_chars,
             ingested_at = excluded.ingested_at""",
        (
            conv.id, conv.source, conv.external_id, conv.title, conv.created_at,
            conv.updated_at, digest, len(conv.messages),
            sum(len(m.text) for m in conv.messages), now(),
        ),
    )
    for seq, msg in enumerate(conv.messages):
        conn.execute(
            "INSERT INTO messages (conv_id, seq, role, text, ts) VALUES (?, ?, ?, ?, ?)",
            (conv.id, seq, msg.role, msg.text, msg.ts),
        )
        conn.execute(
            "INSERT INTO messages_fts (title, text, conv_id, seq) VALUES (?, ?, ?, ?)",
            (conv.title, msg.text, conv.id, seq),
        )
    return "updated" if row else "added"


def ingest(conn: sqlite3.Connection, path: Path) -> dict[str, int]:
    counts = {"added": 0, "updated": 0, "unchanged": 0}
    with conn:
        for conv in read_export(path):
            counts[upsert_conversation(conn, conv)] += 1
    return counts


# ---------------------------------------------------------------- projects


def create_project(conn: sqlite3.Connection, name: str, description: str = "") -> None:
    with conn:
        conn.execute(
            "INSERT INTO projects (name, description, created_at) VALUES (?, ?, ?) "
            "ON CONFLICT(name) DO UPDATE SET description = excluded.description",
            (name, description, now()),
        )


def get_project(conn: sqlite3.Connection, name: str) -> sqlite3.Row:
    row = conn.execute("SELECT * FROM projects WHERE name = ?", (name,)).fetchone()
    if row is None:
        raise KeyError(f"No project named {name!r}. Create it first.")
    return row


def add_to_project(conn: sqlite3.Connection, name: str, conv_ids: list[str]) -> list[str]:
    """Add chats to a project. Returns any ids that do not exist."""
    get_project(conn, name)
    missing = []
    with conn:
        for conv_id in conv_ids:
            exists = conn.execute(
                "SELECT 1 FROM conversations WHERE id = ?", (conv_id,)
            ).fetchone()
            if not exists:
                missing.append(conv_id)
                continue
            conn.execute(
                "INSERT OR IGNORE INTO project_conversations (project, conv_id, added_at) "
                "VALUES (?, ?, ?)",
                (name, conv_id, now()),
            )
    return missing


def remove_from_project(conn: sqlite3.Connection, name: str, conv_ids: list[str]) -> None:
    with conn:
        conn.executemany(
            "DELETE FROM project_conversations WHERE project = ? AND conv_id = ?",
            [(name, c) for c in conv_ids],
        )


def project_conversations(conn: sqlite3.Connection, name: str) -> list[sqlite3.Row]:
    get_project(conn, name)
    return conn.execute(
        """SELECT c.* FROM conversations c
           JOIN project_conversations pc ON pc.conv_id = c.id
           WHERE pc.project = ?
           ORDER BY coalesce(c.created_at, c.updated_at)""",
        (name,),
    ).fetchall()


# ---------------------------------------------------------------- reading back


def load_conversation(conn: sqlite3.Connection, conv_id: str) -> Conversation:
    row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
    if not row:
        raise KeyError(conv_id)
    msgs = conn.execute(
        "SELECT role, text, ts FROM messages WHERE conv_id = ? ORDER BY seq", (conv_id,)
    ).fetchall()
    return Conversation(
        source=row["source"],
        external_id=row["external_id"],
        title=row["title"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        messages=[Message(m["role"], m["text"], m["ts"]) for m in msgs],
    )
