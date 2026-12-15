"""SQLite storage and schema migrations.

The raw layer (Sources, Items, Versions, Messages) holds only what the User's
Sources contain and is never changed by a model. Derived tables are added by
later migrations.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from typing import Callable

import sqlite_vec

from . import paths


def _passages_and_vectors(conn: sqlite3.Connection) -> None:
    """2: search works on Passages; vectors for meaning search, shared by identical text."""
    from . import passages

    for sql in [
        """CREATE TABLE passages (
               id INTEGER PRIMARY KEY,
               item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
               version_id INTEGER NOT NULL REFERENCES versions(id) ON DELETE CASCADE,
               part INTEGER NOT NULL,
               start INTEGER NOT NULL,
               text TEXT NOT NULL,
               text_hash TEXT NOT NULL
           )""",
        "CREATE INDEX passages_item ON passages(item_id)",
        "CREATE INDEX passages_hash ON passages(text_hash)",
        """CREATE VIRTUAL TABLE passages_fts USING fts5(
               title, text, tokenize = 'unicode61 remove_diacritics 2'
           )""",
        # Kept in step by triggers, so cascading deletes clean the index too.
        """CREATE TRIGGER passages_ai AFTER INSERT ON passages BEGIN
               INSERT INTO passages_fts (rowid, title, text)
               SELECT new.id, v.title, new.text FROM versions v WHERE v.id = new.version_id;
           END""",
        """CREATE TRIGGER passages_ad AFTER DELETE ON passages BEGIN
               DELETE FROM passages_fts WHERE rowid = old.id;
           END""",
        """CREATE TABLE vectors (
               model TEXT NOT NULL,
               text_hash TEXT NOT NULL,
               embedding BLOB NOT NULL,
               PRIMARY KEY (model, text_hash)
           )""",
        "DROP TABLE search_index",
    ]:
        conn.execute(sql)
    for (item_id,) in conn.execute("SELECT id FROM items").fetchall():
        passages.rebuild(conn, item_id)


MIGRATIONS: list[str | Callable[[sqlite3.Connection], None]] = [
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
    _passages_and_vectors,
]


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect(path: Path | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(path or paths.db_path())
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)  # vector distance functions
    conn.enable_load_extension(False)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    migrate(conn)
    return conn


def migrate(conn: sqlite3.Connection) -> int:
    """Apply pending migrations. Returns the schema version."""
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    for number, step in enumerate(MIGRATIONS[current:], start=current + 1):
        if isinstance(step, str):
            conn.executescript(f"BEGIN; {step}; PRAGMA user_version = {number}; COMMIT;")
            continue
        conn.execute("BEGIN")
        try:
            step(conn)
            conn.execute(f"PRAGMA user_version = {number}")
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
    return conn.execute("PRAGMA user_version").fetchone()[0]
