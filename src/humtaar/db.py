"""SQLite storage and schema migrations.

The raw layer (Sources, Items, Versions, Messages) holds only what the User's
Sources contain and is never changed by a model. Derived tables are added by
later migrations.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from . import paths

MIGRATIONS: list[str] = [
    # 1: raw layer and keyword search
    """
    CREATE TABLE sources (
        id INTEGER PRIMARY KEY,
        kind TEXT NOT NULL CHECK (kind IN ('chatgpt', 'claude', 'notes_folder', 'capture')),
        label TEXT NOT NULL,
        location TEXT,
        created_at TEXT NOT NULL,
        last_import_at TEXT,
        UNIQUE (kind, label)
    );

    CREATE TABLE items (
        id INTEGER PRIMARY KEY,
        source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
        external_id TEXT NOT NULL,
        kind TEXT NOT NULL CHECK (kind IN ('conversation', 'note', 'file', 'link', 'capture')),
        status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'missing')),
        current_version_id INTEGER,
        created_at TEXT,
        first_seen_at TEXT NOT NULL,
        UNIQUE (source_id, external_id)
    );

    CREATE TABLE versions (
        id INTEGER PRIMARY KEY,
        item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
        number INTEGER NOT NULL,
        content_hash TEXT NOT NULL,
        title TEXT NOT NULL,
        body TEXT,
        uri TEXT,
        metadata_json TEXT NOT NULL DEFAULT '{}',
        source_updated_at TEXT,
        recorded_at TEXT NOT NULL,
        UNIQUE (item_id, number)
    );

    CREATE TABLE messages (
        version_id INTEGER NOT NULL REFERENCES versions(id) ON DELETE CASCADE,
        seq INTEGER NOT NULL,
        role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
        text TEXT NOT NULL,
        ts TEXT,
        PRIMARY KEY (version_id, seq)
    );

    CREATE VIRTUAL TABLE search_index USING fts5(
        title, text, item_id UNINDEXED, version_id UNINDEXED, part UNINDEXED,
        tokenize = 'unicode61 remove_diacritics 2'
    );
    """,
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect(path: Path | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(path or paths.db_path())
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    migrate(conn)
    return conn


def migrate(conn: sqlite3.Connection) -> int:
    """Apply pending migrations. Returns the schema version."""
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    for number, sql in enumerate(MIGRATIONS[current:], start=current + 1):
        with conn:
            conn.executescript(f"BEGIN; {sql}; PRAGMA user_version = {number}; COMMIT;")
    return conn.execute("PRAGMA user_version").fetchone()[0]
