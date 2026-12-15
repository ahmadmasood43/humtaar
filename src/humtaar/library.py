"""The raw layer: storing Items and their Versions, never altering them.

A change to an Item adds a new Version (ADR 0003). Only the current Version of
each Item is searchable; earlier Versions stay so Citations can still point at
what they quoted.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import uuid
from dataclasses import dataclass, field
from pathlib import Path

from . import paths
from .db import now
from .importers import ImportedItem, exports, notes

SOURCE_LABELS = {"chatgpt": "ChatGPT", "claude": "Claude", "capture": "Quick capture"}


@dataclass
class ImportReport:
    source_id: int
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    missing: int = 0
    item_ids: list[int] = field(default_factory=list)


# ---------------------------------------------------------------- sources


def get_or_create_source(conn: sqlite3.Connection, kind: str, label: str, location: str | None = None) -> int:
    row = conn.execute("SELECT id FROM sources WHERE kind = ? AND label = ?", (kind, label)).fetchone()
    if row:
        return row["id"]
    cur = conn.execute(
        "INSERT INTO sources (kind, label, location, created_at) VALUES (?, ?, ?, ?)",
        (kind, label, location, now()),
    )
    return cur.lastrowid


# ---------------------------------------------------------------- items and versions


def _index(conn: sqlite3.Connection, item_id: int, version_id: int, imp: ImportedItem) -> None:
    conn.execute("DELETE FROM search_index WHERE item_id = ?", (item_id,))
    rows = [(imp.title, m.text, item_id, version_id, seq) for seq, m in enumerate(imp.messages)]
    if imp.body:
        rows.append((imp.title, imp.body, item_id, version_id, -1))
    if imp.uri and imp.kind == "link":
        rows.append((imp.title, imp.uri, item_id, version_id, -2))
    if not rows:  # still findable by title
        rows.append((imp.title, "", item_id, version_id, -1))
    conn.executemany(
        "INSERT INTO search_index (title, text, item_id, version_id, part) VALUES (?, ?, ?, ?, ?)", rows
    )


def store_item(conn: sqlite3.Connection, source_id: int, imp: ImportedItem) -> tuple[str, int]:
    """Store one ImportedItem. Returns ('added'|'updated'|'unchanged', item id)."""
    digest = imp.content_hash()
    item = conn.execute(
        """SELECT i.id, i.status, v.content_hash, v.number FROM items i
           LEFT JOIN versions v ON v.id = i.current_version_id
           WHERE i.source_id = ? AND i.external_id = ?""",
        (source_id, imp.external_id),
    ).fetchone()

    if item and item["content_hash"] == digest:
        if item["status"] != "active":
            conn.execute("UPDATE items SET status = 'active' WHERE id = ?", (item["id"],))
        return "unchanged", item["id"]

    if item:
        item_id, number, outcome = item["id"], item["number"] + 1, "updated"
    else:
        item_id = conn.execute(
            """INSERT INTO items (source_id, external_id, kind, created_at, first_seen_at)
               VALUES (?, ?, ?, ?, ?)""",
            (source_id, imp.external_id, imp.kind, imp.created_at, now()),
        ).lastrowid
        number, outcome = 1, "added"

    version_id = conn.execute(
        """INSERT INTO versions (item_id, number, content_hash, title, body, uri, metadata_json,
                                 source_updated_at, recorded_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (item_id, number, digest, imp.title, imp.body, imp.uri,
         json.dumps(imp.metadata, ensure_ascii=False), imp.updated_at, now()),
    ).lastrowid
    conn.executemany(
        "INSERT INTO messages (version_id, seq, role, text, ts) VALUES (?, ?, ?, ?, ?)",
        [(version_id, seq, m.role, m.text, m.ts) for seq, m in enumerate(imp.messages)],
    )
    conn.execute(
        "UPDATE items SET current_version_id = ?, status = 'active' WHERE id = ?", (version_id, item_id)
    )
    _index(conn, item_id, version_id, imp)
    return outcome, item_id


def _record(report: ImportReport, outcome: str, item_id: int) -> None:
    setattr(report, outcome, getattr(report, outcome) + 1)
    report.item_ids.append(item_id)


# ---------------------------------------------------------------- AI chat exports


def import_export(conn: sqlite3.Connection, path: Path, label: str | None = None) -> tuple[str, ImportReport]:
    """Import a ChatGPT or Claude export. Re-importing only adds what changed.

    Conversations missing from a later export are left alone: exports can be
    partial, and the User's data is never removed without being asked.
    """
    kind, items = exports.read(path.expanduser())
    with conn:
        source_id = get_or_create_source(conn, kind, label or SOURCE_LABELS[kind])
        report = ImportReport(source_id)
        for imp in items:
            _record(report, *store_item(conn, source_id, imp))
        conn.execute("UPDATE sources SET last_import_at = ? WHERE id = ?", (now(), source_id))
    return kind, report


# ---------------------------------------------------------------- notes folders


def add_notes_folder(conn: sqlite3.Connection, folder: Path, label: str | None = None) -> ImportReport:
    folder = folder.expanduser().resolve()
    if not folder.is_dir():
        raise ValueError(f"Not a folder: {folder}")
    with conn:
        existing = conn.execute(
            "SELECT id FROM sources WHERE kind = 'notes_folder' AND location = ?", (str(folder),)
        ).fetchone()
        if existing:
            source_id = existing["id"]
        else:
            # Short label from the folder name, kept unique: two folders can share a name.
            base = label or folder.name or str(folder)
            taken = {r["label"] for r in conn.execute("SELECT label FROM sources WHERE kind = 'notes_folder'")}
            name, n = base, 2
            while name in taken:
                name, n = f"{base} ({n})", n + 1
            source_id = get_or_create_source(conn, "notes_folder", name, str(folder))
    return sync_notes_folder(conn, source_id)


def sync_notes_folder(conn: sqlite3.Connection, source_id: int) -> ImportReport:
    """Bring a notes folder up to date. Deleted files are marked missing, not removed."""
    source = conn.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
    if source is None or source["kind"] != "notes_folder":
        raise ValueError(f"Source {source_id} is not a notes folder")
    folder = Path(source["location"])
    if not folder.is_dir():
        raise ValueError(f"The notes folder no longer exists: {folder}")
    report = ImportReport(source_id)
    with conn:
        seen: set[str] = set()
        for imp in notes.scan(folder):
            seen.add(imp.external_id)
            _record(report, *store_item(conn, source_id, imp))
        for row in conn.execute(
            "SELECT id, external_id FROM items WHERE source_id = ? AND status = 'active'", (source_id,)
        ).fetchall():
            if row["external_id"] not in seen:
                conn.execute("UPDATE items SET status = 'missing' WHERE id = ?", (row["id"],))
                report.missing += 1
        conn.execute("UPDATE sources SET last_import_at = ? WHERE id = ?", (now(), source_id))
    return report


def sync_all_notes(conn: sqlite3.Connection) -> list[tuple[str, ImportReport]]:
    rows = conn.execute("SELECT id, label FROM sources WHERE kind = 'notes_folder'").fetchall()
    return [(r["label"], sync_notes_folder(conn, r["id"])) for r in rows]


# ---------------------------------------------------------------- quick capture


def _capture_source(conn: sqlite3.Connection) -> int:
    return get_or_create_source(conn, "capture", SOURCE_LABELS["capture"])


def capture_text(conn: sqlite3.Connection, text: str, title: str | None = None) -> int:
    text = text.strip()
    if not text:
        raise ValueError("Nothing to capture")
    imp = ImportedItem(
        external_id=f"text:{uuid.uuid4().hex}", kind="capture",
        title=title or text.splitlines()[0][:80], created_at=now(), updated_at=now(), body=text,
    )
    with conn:
        return store_item(conn, _capture_source(conn), imp)[1]


def capture_link(conn: sqlite3.Connection, url: str, note: str = "", title: str | None = None) -> int:
    """Store a link with your note. The page itself is not fetched."""
    url = url.strip()
    if not url.lower().startswith(("http://", "https://")):
        raise ValueError("Links must start with http:// or https://")
    imp = ImportedItem(
        external_id=f"link:{url}", kind="link", title=title or url,
        created_at=now(), updated_at=now(), body=note.strip() or None, uri=url,
    )
    with conn:
        return store_item(conn, _capture_source(conn), imp)[1]


def _file_text(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown", ".txt", ".rst", ".csv", ".json", ".py"}:
        try:
            return path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return None
    if suffix == ".pdf":
        from pypdf import PdfReader

        try:
            reader = PdfReader(str(path))
            return "\n\n".join(page.extract_text() or "" for page in reader.pages).strip() or None
        except Exception:  # damaged or encrypted PDFs are stored without text
            return None
    return None


def capture_file(conn: sqlite3.Connection, path: Path, note: str = "") -> int:
    """Copy a file into Humtaar's storage and index its text where possible."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"Not a file: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    stored = paths.blob_dir() / f"{digest}{path.suffix.lower()}"
    if not stored.exists():
        shutil.copyfile(path, stored)
        stored.chmod(0o600)
    text = _file_text(path)
    body = "\n\n".join(part for part in (note.strip(), text or "") if part) or None
    imp = ImportedItem(
        external_id=f"file:{digest}", kind="file", title=path.name,
        created_at=now(), updated_at=now(), body=body, uri=stored.as_uri(),
        metadata={"original_path": str(path), "has_text": text is not None},
    )
    with conn:
        return store_item(conn, _capture_source(conn), imp)[1]


# ---------------------------------------------------------------- reading and deleting


def get_item(conn: sqlite3.Connection, item_id: int, version: int | None = None) -> dict:
    item = conn.execute(
        """SELECT i.*, s.kind AS source_kind, s.label AS source_label FROM items i
           JOIN sources s ON s.id = i.source_id WHERE i.id = ?""",
        (item_id,),
    ).fetchone()
    if item is None:
        raise KeyError(f"No item #{item_id}")
    if version is None:
        ver = conn.execute("SELECT * FROM versions WHERE id = ?", (item["current_version_id"],)).fetchone()
    else:
        ver = conn.execute(
            "SELECT * FROM versions WHERE item_id = ? AND number = ?", (item_id, version)
        ).fetchone()
        if ver is None:
            raise KeyError(f"Item #{item_id} has no version {version}")
    msgs = conn.execute(
        "SELECT seq, role, text, ts FROM messages WHERE version_id = ? ORDER BY seq", (ver["id"],)
    ).fetchall()
    n_versions = conn.execute("SELECT count(*) FROM versions WHERE item_id = ?", (item_id,)).fetchone()[0]
    return {"item": dict(item), "version": dict(ver), "messages": [dict(m) for m in msgs],
            "n_versions": n_versions}


def delete_item(conn: sqlite3.Connection, item_id: int) -> None:
    """Delete an Item, all its Versions and its search entries. Cannot be undone."""
    with conn:
        if conn.execute("SELECT 1 FROM items WHERE id = ?", (item_id,)).fetchone() is None:
            raise KeyError(f"No item #{item_id}")
        uris = [r["uri"] for r in conn.execute(
            "SELECT DISTINCT uri FROM versions WHERE item_id = ? AND uri LIKE 'file:%'", (item_id,)
        )]
        conn.execute("DELETE FROM search_index WHERE item_id = ?", (item_id,))
        conn.execute("DELETE FROM items WHERE id = ?", (item_id,))
    blob_root = paths.blob_dir().resolve()
    for uri in uris:
        path = Path(uri.removeprefix("file://"))
        still_used = conn.execute("SELECT 1 FROM versions WHERE uri = ?", (uri,)).fetchone()
        if not still_used and path.resolve().parent == blob_root and path.exists():
            path.unlink()
