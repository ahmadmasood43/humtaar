"""Copies of the library database, so nothing is lost to a bad upgrade, a bug or a mistake.

Backups are whole SQLite databases made with SQLite's online backup, so they are
consistent even while Humtaar is running. They sit next to the database in
backups/, private to you, and are never sent anywhere.

When they are made:
- before every database upgrade ("before-upgrade"), the riskiest moment;
- at most once a day by `humtaar sync`, `humtaar watch` and `humtaar ui` ("daily");
- when you ask (`humtaar backup now`, "manual");
- before a restore replaces the library ("before-restore").
The newest few of each automatic kind are kept; manual ones are kept until you delete them.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

KEEP = {"daily": 7, "before-upgrade": 3, "before-restore": 3}
DAY_SECONDS = 20 * 3600  # "once a day", with slack for a run that starts a little earlier each day


@dataclass
class Backup:
    path: Path
    reason: str
    made: datetime
    size: int


def db_file(conn: sqlite3.Connection) -> Path | None:
    """The database file behind a connection, or None for an in-memory database."""
    row = conn.execute("PRAGMA database_list").fetchone()
    return Path(row[2]) if row and row[2] else None


def backup_dir(db: Path) -> Path:
    path = db.parent / "backups"
    path.mkdir(mode=0o700, exist_ok=True)
    return path


def listing(db: Path) -> list[Backup]:
    out = []
    folder = db.parent / "backups"
    if not folder.is_dir():
        return out
    for p in folder.glob("humtaar-*.sqlite"):
        parts = p.stem.split("-", 3)  # humtaar, date, time, reason
        try:
            made = datetime.strptime(f"{parts[1]}-{parts[2]}", "%Y%m%d-%H%M%S")
        except (IndexError, ValueError):
            continue
        out.append(Backup(p, parts[3] if len(parts) > 3 else "manual", made, p.stat().st_size))
    return sorted(out, key=lambda b: b.made, reverse=True)


def create(conn: sqlite3.Connection, reason: str = "manual") -> Path | None:
    """Back up the database behind conn. Returns the file, or None for an in-memory database."""
    db = db_file(conn)
    if db is None:
        return None
    folder = backup_dir(db)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    target = folder / f"humtaar-{stamp}-{reason}.sqlite"
    n = 1
    while target.exists():  # two backups in the same second
        n += 1
        target = folder / f"humtaar-{stamp}-{reason}-{n}.sqlite"
    target.touch(mode=0o600)
    dest = sqlite3.connect(target)
    try:
        conn.backup(dest)
    finally:
        dest.close()
    _prune(db)
    return target


def _prune(db: Path) -> None:
    for reason, keep in KEEP.items():
        for old in [b for b in listing(db) if b.reason.startswith(reason)][keep:]:  # newest first
            old.path.unlink(missing_ok=True)


def daily(conn: sqlite3.Connection) -> Path | None:
    """Make the day's backup if there is none yet."""
    db = db_file(conn)
    if db is None:
        return None
    newest = next((b for b in listing(db) if b.reason == "daily"), None)
    if newest and time.time() - newest.path.stat().st_mtime < DAY_SECONDS:
        return None
    return create(conn, "daily")


def check(path: Path, newest_version: int) -> int:
    """Raise ValueError unless path is a sound Humtaar database this version can open. Returns its version."""
    if not path.is_file():
        raise ValueError(f"No such file: {path}")
    try:
        src = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            ok = src.execute("PRAGMA integrity_check").fetchone()[0]
            version = src.execute("PRAGMA user_version").fetchone()[0]
            has_items = src.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'items'").fetchone()
        finally:
            src.close()
    except sqlite3.DatabaseError as exc:
        raise ValueError(f"{path.name} is not a readable database ({exc})") from exc
    if ok != "ok" or not has_items:
        raise ValueError(f"{path.name} is damaged or is not a Humtaar library")
    if version > newest_version:
        raise ValueError(f"{path.name} was made by a newer Humtaar (schema {version}); update Humtaar first")
    return version


def restore(conn: sqlite3.Connection, path: Path, newest_version: int) -> Path:
    """Replace the library behind conn with a backup. The current library is backed up first.

    Returns that safety backup. Close every other Humtaar window (ui, watch, MCP) first.
    """
    check(path, newest_version)
    safety = create(conn, "before-restore")
    src = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        src.backup(conn)
    finally:
        src.close()
    return safety
