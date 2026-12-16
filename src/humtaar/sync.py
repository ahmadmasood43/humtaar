"""Bringing everything up to date without the User doing anything.

- Claude Code sessions are read from the files Claude Code keeps on this
  computer. A session still being used waits until it has been quiet for a few
  minutes, so it is not stored again after every message.
- ChatGPT and Claude exports have to be requested by the User (there is no API
  for chat history), but once the zip lands in a watched folder such as
  Downloads, it is imported automatically.
- Notes folders are re-read.

Zips in watched folders are only opened if they contain a conversations*.json,
and are read in memory, never extracted.
"""

from __future__ import annotations

import hashlib
import sqlite3
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from . import library
from .config import SyncConfig
from .db import now
from .importers import claude_code, exports

CLAUDE_CODE_LABEL = "Claude Code"
STILL_DOWNLOADING_SECONDS = 30


@dataclass
class SyncResult:
    name: str
    report: library.ImportReport | None = None
    note: str = ""

    @property
    def changed(self) -> bool:
        r = self.report
        return bool(r and (r.added or r.updated or r.missing))


@dataclass
class SyncSummary:
    results: list[SyncResult] = field(default_factory=list)
    waiting_sessions: int = 0

    @property
    def changed(self) -> bool:
        return any(r.changed for r in self.results)


# ---------------------------------------------------------------- Claude Code


def sync_claude_code(conn: sqlite3.Connection, root: Path, settle_minutes: int = 10,
                     *, clock=time.time) -> tuple[library.ImportReport | None, int]:
    """Import new or changed sessions. Returns (report, sessions still in use)."""
    root = root.expanduser()
    if not root.is_dir():
        return None, 0
    with conn:
        source_id = library.get_or_create_source(conn, "claude_code", CLAUDE_CODE_LABEL, str(root))
    known = {r["path"]: (r["size"], r["mtime"]) for r in conn.execute(
        "SELECT path, size, mtime FROM file_state WHERE source_id = ?", (source_id,))}
    report = library.ImportReport(source_id)
    waiting = 0
    for path in claude_code.session_files(root):
        stat = path.stat()
        if known.get(str(path)) == (stat.st_size, stat.st_mtime):
            continue
        if clock() - stat.st_mtime < settle_minutes * 60:
            waiting += 1
            continue
        item = claude_code.parse_session(path)
        with conn:
            if item is not None:
                outcome, item_id = library.store_item(conn, source_id, item)
                setattr(report, outcome, getattr(report, outcome) + 1)
                report.item_ids.append(item_id)
            conn.execute(
                """INSERT INTO file_state (source_id, path, size, mtime) VALUES (?, ?, ?, ?)
                   ON CONFLICT(source_id, path) DO UPDATE SET size = excluded.size, mtime = excluded.mtime""",
                (source_id, str(path), stat.st_size, stat.st_mtime))
    with conn:
        conn.execute("UPDATE sources SET last_import_at = ? WHERE id = ?", (now(), source_id))
    return report, waiting


# ---------------------------------------------------------------- export zips


def _has_conversations(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as zf:
            return any(n.rsplit("/", 1)[-1].startswith("conversations") and n.endswith(".json")
                       for n in zf.namelist())
    except (zipfile.BadZipFile, OSError):
        return False


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sync_export_folders(conn: sqlite3.Connection, folders: tuple[str, ...], *, clock=time.time) -> list[SyncResult]:
    results: list[SyncResult] = []
    for folder in folders:
        folder_path = Path(folder).expanduser()
        if not folder_path.is_dir():
            continue
        for path in sorted(folder_path.glob("*.zip")):
            stat = path.stat()
            seen = conn.execute("SELECT size, mtime FROM imported_files WHERE path = ?", (str(path),)).fetchone()
            if seen and (seen["size"], seen["mtime"]) == (stat.st_size, stat.st_mtime):
                continue
            if clock() - stat.st_mtime < STILL_DOWNLOADING_SECONDS:
                continue
            digest = _sha256(path)
            same = conn.execute("SELECT outcome FROM imported_files WHERE sha256 = ? AND path != ?",
                                (digest, str(path))).fetchone()
            if same:
                outcome = same["outcome"]  # a copy of a zip already handled
            elif not _has_conversations(path):
                outcome = "not a chat export"
            else:
                try:
                    kind, report = library.import_export(conn, path)
                    results.append(SyncResult(f"{path.name} ({library.SOURCE_LABELS[kind]})", report))
                    outcome = f"imported {kind}"
                except (exports.UnknownExport, ValueError, OSError) as exc:
                    results.append(SyncResult(path.name, note=f"skipped: {exc}"))
                    outcome = "not a chat export"
            with conn:
                conn.execute(
                    """INSERT INTO imported_files (path, size, mtime, sha256, outcome, at) VALUES (?, ?, ?, ?, ?, ?)
                       ON CONFLICT(path) DO UPDATE SET size = excluded.size, mtime = excluded.mtime,
                           sha256 = excluded.sha256, outcome = excluded.outcome, at = excluded.at""",
                    (str(path), stat.st_size, stat.st_mtime, digest, outcome, now()))
    return results


# ---------------------------------------------------------------- everything


def sync_all(conn: sqlite3.Connection, settings: SyncConfig, *, clock=time.time) -> SyncSummary:
    summary = SyncSummary()
    if settings.claude_code:
        report, waiting = sync_claude_code(conn, Path(settings.claude_code_dir), settings.settle_minutes,
                                           clock=clock)
        summary.waiting_sessions = waiting
        if report is not None:
            summary.results.append(SyncResult(CLAUDE_CODE_LABEL, report))
    summary.results += sync_export_folders(conn, settings.export_folders, clock=clock)
    for row in conn.execute("SELECT id, label FROM sources WHERE kind = 'notes_folder'").fetchall():
        try:
            summary.results.append(SyncResult(row["label"], library.sync_notes_folder(conn, row["id"])))
        except ValueError as exc:  # e.g. the folder was moved or its drive is not mounted
            summary.results.append(SyncResult(row["label"], note=str(exc)))
    return summary
