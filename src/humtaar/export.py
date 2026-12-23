"""Export everything as open JSON plus Markdown, readable without Humtaar.

The export is a folder (or a zip of it):

    humtaar-export-20261218-153000/
      README.md         what is where
      humtaar.json      every record: sources, items, versions, messages, projects,
                        segments, claims, citations, links, the access log...
      items/            one Markdown file per item (its current version)
      projects/         one Markdown file per project: its context pack and every claim
      claims.md         every claim, including rejected, merged and superseded ones
      files/            copies of files you captured

Search indexes and meaning vectors are left out: Humtaar rebuilds them from the text.
"""

from __future__ import annotations

import base64
import json
import re
import shutil
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from . import packs, paths

FORMAT = "humtaar-export"
FORMAT_VERSION = 1

# Rebuilt from the text, or bookkeeping for importers: not part of your data.
DERIVED = ("passages", "vectors", "claim_vectors", "file_state", "imported_files", "extraction_state")

TYPE_TITLES = {"decision": "Decisions", "open_question": "Open questions", "constraint": "Constraints",
               "commitment": "Commitments", "progress": "Progress", "preference": "Preferences",
               "idea": "Ideas", "fact": "Facts"}


@dataclass
class ExportReport:
    path: Path
    items: int = 0
    projects: int = 0
    claims: int = 0
    files: int = 0


def inside_git_repo(path: Path) -> bool:
    """True if path is inside a git working tree, where an export could be committed by mistake."""
    path = path.resolve()
    return any((p / ".git").exists() for p in (path, *path.parents))


def _slug(text: str, limit: int = 60) -> str:
    return re.sub(r"[^\w]+", "-", text.lower()).strip("-")[:limit] or "untitled"


def _value(v):
    return {"base64": base64.b64encode(v).decode()} if isinstance(v, bytes) else v


def _tables(conn) -> list[str]:
    names = [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
    return [n for n in names if not n.startswith(DERIVED)]


def _json(conn, out: Path) -> None:
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    with out.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"format": FORMAT, "format_version": FORMAT_VERSION, "schema_version": version,
                            "exported_at": datetime.now().astimezone().isoformat(timespec="seconds")})[:-1])
        f.write(', "tables": {')
        for n, table in enumerate(_tables(conn)):
            cur = conn.execute(f'SELECT * FROM "{table}" ORDER BY rowid')
            cols = [d[0] for d in cur.description]
            f.write(("," if n else "") + f"\n{json.dumps(table)}: [")
            for i, row in enumerate(cur):
                f.write(("," if i else "") + "\n  " + json.dumps(
                    {c: _value(v) for c, v in zip(cols, row)}, ensure_ascii=False))
            f.write("]")
        f.write("\n}}\n")


def _item_markdown(conn, item, version, root: Path) -> str:
    out = [f"# {version['title'] or 'Untitled'}", "",
           f"- Source: {item['source_label']} ({item['kind']})",
           f"- Item #{item['id']}, version {version['number']}",
           f"- Date: {(version['source_updated_at'] or item['created_at'] or '')[:19]}"]
    if version["uri"]:
        uri = version["uri"]
        local = Path(uri.removeprefix("file://"))
        out.append(f"- File: files/{local.name}" if uri.startswith("file://") else f"- Link: {uri}")
    out.append("")
    if version["body"]:
        out += [version["body"], ""]
    for m in conn.execute("SELECT seq, role, text, ts FROM messages WHERE version_id = ? ORDER BY seq",
                          (version["id"],)):
        who = "You" if m["role"] == "user" else "Assistant"
        out += [f"### {m['seq'] + 1}. {who}{' · ' + m['ts'][:16] if m['ts'] else ''}", "", m["text"], ""]
    return "\n".join(out)


def _claim_line(k, files: dict[int, str]) -> str:
    status = k["status"]
    if k["replaced_by"]:
        status += f" {'into' if status == 'merged' else 'by'} c{k['replaced_by']}"
    if k["reviewed_by"] == "assistant":
        status += ", by an assistant"
    where = files.get(k["item_id"]) if k["item_id"] else None
    cite = f' ("{k["quote"]}" in [{where}]({where}){"" if k["part"] is None or k["part"] < 0 else f" message {k["part"] + 1}"})' \
        if where and k["quote"] else ""
    return f"- c{k['id']} ({(k['valid_at'] or '')[:10] or 'undated'}, {status}): {k['text']}{cite}"


_CLAIMS = """SELECT k.*, c.item_id, c.part, c.quote FROM claims k
             LEFT JOIN citations c ON c.id = (SELECT min(id) FROM citations WHERE claim_id = k.id)"""


def export_library(conn: sqlite3.Connection, dest: Path, *, as_zip: bool = False) -> ExportReport:
    dest = dest.expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    root = dest / f"humtaar-export-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    root.mkdir(mode=0o700)
    report = ExportReport(root)
    _json(conn, root / "humtaar.json")

    items_dir = root / "items"
    items_dir.mkdir()
    files_dir = root / "files"
    blob_root = paths.blob_dir().resolve()
    item_files: dict[int, str] = {}
    items = conn.execute(
        """SELECT i.*, s.label AS source_label FROM items i JOIN sources s ON s.id = i.source_id
           WHERE i.current_version_id IS NOT NULL ORDER BY i.id""").fetchall()
    for item in items:
        version = conn.execute("SELECT * FROM versions WHERE id = ?", (item["current_version_id"],)).fetchone()
        name = f"{item['id']:05d}-{_slug(version['title'] or '')}.md"
        (items_dir / name).write_text(_item_markdown(conn, item, version, root), encoding="utf-8")
        item_files[item["id"]] = f"items/{name}"
        report.items += 1
    for (uri,) in conn.execute("SELECT DISTINCT uri FROM versions WHERE uri LIKE 'file://%'"):
        src = Path(uri.removeprefix("file://"))
        if src.resolve().parent == blob_root and src.is_file():
            files_dir.mkdir(exist_ok=True)
            shutil.copyfile(src, files_dir / src.name)
            report.files += 1

    up = {i: "../" + f for i, f in item_files.items()}
    projects_dir = root / "projects"
    projects_dir.mkdir()
    for p in conn.execute("SELECT * FROM projects ORDER BY id").fetchall():
        rows = conn.execute(
            _CLAIMS + """ WHERE k.scope = 'project' AND EXISTS (SELECT 1 FROM segment_projects sp
                         WHERE sp.segment_id = k.segment_id AND sp.project_id = ?
                         AND sp.status IN ('auto', 'accepted'))
                         ORDER BY coalesce(k.valid_at, k.recorded_at), k.id""", (p["id"],)).fetchall()
        text = [packs.build(conn, p["name"], max_tokens=10_000_000), "", "---", "",
                f"# Every claim in {p['name']} ({p['status']})", ""]
        for t, title in TYPE_TITLES.items():
            group = [r for r in rows if r["type"] == t]
            if group:
                text += [f"## {title}", ""] + [_claim_line(r, up) for r in group] + [""]
        (projects_dir / f"{_slug(p['name'])}.md").write_text("\n".join(text), encoding="utf-8")
        report.projects += 1

    rows = conn.execute(_CLAIMS + " ORDER BY coalesce(k.valid_at, k.recorded_at), k.id").fetchall()
    text = ["# Every claim", "", "Statuses: unreviewed, confirmed, edited, rejected, merged (into another "
            "claim) and superseded (a newer claim settled it).", ""]
    for scope, title in (("project", "About projects"), ("personal", "About me")):
        text += [f"## {title}", ""]
        for t, heading in TYPE_TITLES.items():
            group = [r for r in rows if r["scope"] == scope and r["type"] == t]
            if group:
                text += [f"### {heading}", ""] + [_claim_line(r, item_files) for r in group] + [""]
    (root / "claims.md").write_text("\n".join(text), encoding="utf-8")
    report.claims = len(rows)

    (root / "README.md").write_text(_README.format(when=datetime.now().strftime("%Y-%m-%d %H:%M")),
                                    encoding="utf-8")
    if as_zip:
        archive = Path(shutil.make_archive(str(root), "zip", root_dir=dest, base_dir=root.name))
        archive.chmod(0o600)
        shutil.rmtree(root)
        report.path = archive
    return report


_README = """# Humtaar export ({when})

Everything in your Humtaar library, in open formats.

- `humtaar.json`: every record, table by table (format "humtaar-export", version 1). Item text is in
  `versions` (titles, bodies) and `messages` (chat messages, `seq` counts from 0). Claims cite
  `citations.item_id` / `version_id` / `part` (the message `seq`) and the exact `quote`.
- `items/`: each item's current version as Markdown.
- `projects/`: each project's context pack, then every claim in it with its status.
- `claims.md`: every claim, including rejected, merged and superseded ones.
- `files/`: files you captured.

Search indexes and meaning vectors are not included; they are rebuilt from the text.
This export holds your private chats and notes: keep it somewhere private.
"""
