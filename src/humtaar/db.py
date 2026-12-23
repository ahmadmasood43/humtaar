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


def _automatic_sources(conn: sqlite3.Connection) -> None:
    """5: Claude Code sessions as a Source; what automatic syncing has already seen."""
    # SQLite cannot change a CHECK constraint in place, so the table is rebuilt.
    for sql in [
        """CREATE TABLE sources_new (
               id INTEGER PRIMARY KEY,
               kind TEXT NOT NULL CHECK (kind IN ('chatgpt', 'claude', 'claude_code', 'notes_folder', 'capture')),
               label TEXT NOT NULL,
               location TEXT,
               created_at TEXT NOT NULL,
               last_import_at TEXT,
               UNIQUE (kind, label)
           )""",
        "INSERT INTO sources_new SELECT * FROM sources",
        "DROP TABLE sources",
        "ALTER TABLE sources_new RENAME TO sources",
        # Files already read, so unchanged ones are skipped without parsing them.
        """CREATE TABLE file_state (
               source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
               path TEXT NOT NULL,
               size INTEGER NOT NULL,
               mtime REAL NOT NULL,
               PRIMARY KEY (source_id, path)
           )""",
        # Export zips already imported from a watched folder, by content.
        """CREATE TABLE imported_files (
               path TEXT PRIMARY KEY,
               size INTEGER NOT NULL,
               mtime REAL NOT NULL,
               sha256 TEXT NOT NULL,
               outcome TEXT NOT NULL,
               at TEXT NOT NULL
           )""",
    ]:
        conn.execute(sql)


def _claim_links(conn: sqlite3.Connection) -> None:
    """6: Claims can be merged into or superseded by another; candidate links between Claims."""
    for sql in [
        # The trigger's body names claims; drop it while the table is swapped.
        "DROP TRIGGER citations_ad",
        """CREATE TABLE claims_new (
               id INTEGER PRIMARY KEY,
               segment_id INTEGER REFERENCES segments(id) ON DELETE SET NULL,
               type TEXT NOT NULL CHECK (type IN ('decision', 'open_question', 'constraint', 'preference',
                                                  'commitment', 'progress', 'idea', 'fact')),
               scope TEXT NOT NULL CHECK (scope IN ('project', 'personal')),
               text TEXT NOT NULL,
               model_text TEXT NOT NULL,
               asserted_by TEXT NOT NULL CHECK (asserted_by IN ('user', 'assistant_accepted', 'assistant_unconfirmed')),
               confidence TEXT NOT NULL CHECK (confidence IN ('high', 'medium', 'low')),
               status TEXT NOT NULL DEFAULT 'unreviewed'
                   CHECK (status IN ('unreviewed', 'confirmed', 'edited', 'rejected', 'merged', 'superseded')),
               valid_at TEXT,
               recorded_at TEXT NOT NULL,
               reviewed_at TEXT,
               run_id INTEGER REFERENCES extraction_runs(id) ON DELETE SET NULL,
               origin TEXT NOT NULL DEFAULT 'extraction' CHECK (origin IN ('extraction', 'assistant_proposal')),
               -- set with status merged or superseded: the Claim that now stands for this one
               replaced_by INTEGER REFERENCES claims(id)
           )""",
        """INSERT INTO claims_new (id, segment_id, type, scope, text, model_text, asserted_by, confidence,
                                  status, valid_at, recorded_at, reviewed_at, run_id, origin)
           SELECT id, segment_id, type, scope, text, model_text, asserted_by, confidence,
                  status, valid_at, recorded_at, reviewed_at, run_id, origin FROM claims""",
        "DROP TABLE claims",
        "ALTER TABLE claims_new RENAME TO claims",
        "CREATE INDEX claims_segment ON claims(segment_id)",
        "CREATE INDEX claims_replaced_by ON claims(replaced_by)",
        """CREATE TRIGGER citations_ad AFTER DELETE ON citations BEGIN
               DELETE FROM claims WHERE id = old.claim_id
                   AND NOT EXISTS (SELECT 1 FROM citations WHERE claim_id = old.claim_id);
           END""",
        # If the Claim that replaced others goes, they stand again and wait for review.
        """CREATE TRIGGER claims_ad AFTER DELETE ON claims BEGIN
               UPDATE claims SET status = 'unreviewed', replaced_by = NULL, reviewed_at = NULL
               WHERE replaced_by = old.id;
           END""",
        # One meaning vector per Claim, for finding Claims that say the same or related things.
        """CREATE TABLE claim_vectors (
               claim_id INTEGER PRIMARY KEY REFERENCES claims(id) ON DELETE CASCADE,
               model TEXT NOT NULL,
               text_hash TEXT NOT NULL,
               vector BLOB NOT NULL
           )""",
        # Pairs of Claims that may be duplicates, or where the newer one settles the older one.
        """CREATE TABLE claim_links (
               id INTEGER PRIMARY KEY,
               older_id INTEGER NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
               newer_id INTEGER NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
               distance REAL NOT NULL,
               status TEXT NOT NULL DEFAULT 'candidate'
                   CHECK (status IN ('candidate', 'suggested', 'unrelated', 'accepted', 'dismissed')),
               relation TEXT CHECK (relation IN ('duplicate', 'settles', 'related')),
               reason TEXT NOT NULL DEFAULT '',
               judged_by TEXT,
               created_at TEXT NOT NULL,
               decided_at TEXT,
               UNIQUE (older_id, newer_id)
           )""",
        "CREATE INDEX claim_links_status ON claim_links(status)",
    ]:
        conn.execute(sql)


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
    # 3: the derived layer. Everything here comes from a model or the User's review,
    # can be rebuilt from the raw layer, and is removed with the Items it came from.
    """
    CREATE TABLE projects (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL UNIQUE COLLATE NOCASE,
        description TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'paused', 'archived')),
        created_at TEXT NOT NULL
    );

    CREATE TABLE extraction_runs (
        id INTEGER PRIMARY KEY,
        item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
        version_id INTEGER NOT NULL,
        first_unit INTEGER NOT NULL,
        last_unit INTEGER NOT NULL,
        model TEXT NOT NULL,
        prompt_version TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('submitted', 'done', 'failed', 'discarded')),
        batch_id TEXT,
        input_tokens INTEGER NOT NULL DEFAULT 0,
        output_tokens INTEGER NOT NULL DEFAULT 0,
        error TEXT,
        created_at TEXT NOT NULL,
        finished_at TEXT
    );
    CREATE INDEX extraction_runs_batch ON extraction_runs(batch_id);

    -- How far extraction has got through each Item's current Version.
    CREATE TABLE extraction_state (
        item_id INTEGER PRIMARY KEY REFERENCES items(id) ON DELETE CASCADE,
        version_id INTEGER NOT NULL,
        units_done INTEGER NOT NULL,
        prompt_version TEXT NOT NULL
    );

    CREATE TABLE segments (
        id INTEGER PRIMARY KEY,
        item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
        version_id INTEGER NOT NULL,
        first_unit INTEGER NOT NULL,
        last_unit INTEGER NOT NULL,
        topic TEXT NOT NULL,
        summary TEXT NOT NULL,
        work_name TEXT NOT NULL DEFAULT '',
        run_id INTEGER REFERENCES extraction_runs(id) ON DELETE SET NULL
    );
    CREATE INDEX segments_item ON segments(item_id);

    CREATE TABLE segment_projects (
        segment_id INTEGER NOT NULL REFERENCES segments(id) ON DELETE CASCADE,
        project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
        status TEXT NOT NULL CHECK (status IN ('auto', 'suggested', 'accepted', 'rejected')),
        decided_at TEXT NOT NULL,
        PRIMARY KEY (segment_id, project_id)
    );

    CREATE TABLE claims (
        id INTEGER PRIMARY KEY,
        segment_id INTEGER REFERENCES segments(id) ON DELETE SET NULL,
        type TEXT NOT NULL CHECK (type IN ('decision', 'open_question', 'constraint', 'preference',
                                           'commitment', 'progress', 'idea', 'fact')),
        scope TEXT NOT NULL CHECK (scope IN ('project', 'personal')),
        text TEXT NOT NULL,
        model_text TEXT NOT NULL,
        asserted_by TEXT NOT NULL CHECK (asserted_by IN ('user', 'assistant_accepted', 'assistant_unconfirmed')),
        confidence TEXT NOT NULL CHECK (confidence IN ('high', 'medium', 'low')),
        status TEXT NOT NULL DEFAULT 'unreviewed'
            CHECK (status IN ('unreviewed', 'confirmed', 'edited', 'rejected')),
        valid_at TEXT,
        recorded_at TEXT NOT NULL,
        reviewed_at TEXT,
        run_id INTEGER REFERENCES extraction_runs(id) ON DELETE SET NULL
    );
    CREATE INDEX claims_segment ON claims(segment_id);

    CREATE TABLE citations (
        id INTEGER PRIMARY KEY,
        claim_id INTEGER NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
        item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
        version_id INTEGER NOT NULL REFERENCES versions(id) ON DELETE CASCADE,
        part INTEGER NOT NULL,
        start INTEGER NOT NULL,
        end INTEGER NOT NULL,
        quote TEXT NOT NULL,
        stale INTEGER NOT NULL DEFAULT 0
    );
    CREATE INDEX citations_claim ON citations(claim_id);
    CREATE INDEX citations_item ON citations(item_id);

    -- A Claim always has at least one Citation: when its last one goes, so does the Claim.
    CREATE TRIGGER citations_ad AFTER DELETE ON citations BEGIN
        DELETE FROM claims WHERE id = old.claim_id
            AND NOT EXISTS (SELECT 1 FROM citations WHERE claim_id = old.claim_id);
    END;

    CREATE TABLE candidate_dismissals (
        work_key TEXT PRIMARY KEY,
        dismissed_at TEXT NOT NULL
    );
    """,
    # 4: assistants connected over MCP. What they propose is marked; what they read is logged.
    """
    ALTER TABLE claims ADD COLUMN origin TEXT NOT NULL DEFAULT 'extraction'
        CHECK (origin IN ('extraction', 'assistant_proposal'));

    CREATE TABLE access_log (
        id INTEGER PRIMARY KEY,
        at TEXT NOT NULL,
        tool TEXT NOT NULL,
        args_json TEXT NOT NULL,
        returned TEXT NOT NULL
    );
    """,
    _automatic_sources,
    _claim_links,
    # 7: who reviewed a Claim. An assistant's check is recorded, but is not the User's word.
    """
    ALTER TABLE claims ADD COLUMN reviewed_by TEXT CHECK (reviewed_by IN ('user', 'assistant'));
    UPDATE claims SET reviewed_by = 'user' WHERE reviewed_at IS NOT NULL;
    DROP TRIGGER claims_ad;
    CREATE TRIGGER claims_ad AFTER DELETE ON claims BEGIN
        UPDATE claims SET status = 'unreviewed', replaced_by = NULL, reviewed_at = NULL, reviewed_by = NULL
        WHERE replaced_by = old.id;
    END;
    """,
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
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if 0 < version < len(MIGRATIONS):
        from . import backup

        backup.create(conn, f"before-upgrade-v{len(MIGRATIONS)}")
    migrate(conn)
    return conn


def migrate(conn: sqlite3.Connection) -> int:
    """Apply pending migrations. Returns the schema version."""
    current = conn.execute("PRAGMA user_version").fetchone()[0]
    if current >= len(MIGRATIONS):
        return current
    # Off while migrating, so rebuilding a table does not cascade-delete what refers to it.
    conn.execute("PRAGMA foreign_keys = OFF")
    try:
        _apply(conn, current)
        broken = conn.execute("PRAGMA foreign_key_check").fetchall()
        if broken:
            raise RuntimeError(f"A database upgrade left {len(broken)} broken references.")
    finally:
        conn.execute("PRAGMA foreign_keys = ON")
    return conn.execute("PRAGMA user_version").fetchone()[0]


def _apply(conn: sqlite3.Connection, current: int) -> None:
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
