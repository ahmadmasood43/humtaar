"""Humtaar command line. `humtaar` alone opens the app; `humtaar commands` lists the rest."""

from __future__ import annotations

import argparse
import errno
import getpass
import socket
import sqlite3
import sys
import threading
from pathlib import Path

from . import __version__, backup, cli_claims, config, db, embeddings, keys, library, llm, paths, search, sync

ROLE = {"user": "You", "assistant": "Assistant"}


def _print_report(name: str, r: library.ImportReport) -> None:
    extra = f", {r.missing} missing" if r.missing else ""
    print(f"{name}: {r.added} added, {r.updated} updated, {r.unchanged} unchanged{extra}")


def _embedder(settings: config.Config):
    return embeddings.default_embedder(settings.search)


def _index(conn, settings: config.Config, *, quiet: bool = False) -> None:
    """Embed new passages for meaning search. Keyword search works either way."""
    embedder = _embedder(settings)
    if embedder is None:
        return
    pending = embeddings.pending_count(conn, embedder.name)
    if not pending:
        return
    if not quiet:
        print(f"Preparing meaning search for {pending:,} passages "
              "(on this computer; the first run downloads the model)...", file=sys.stderr)

    def progress(done: int, total: int) -> None:
        if not quiet and total >= 512:
            print(f"  {done:,} / {total:,}", file=sys.stderr)

    try:
        embeddings.index_pending(conn, embedder, progress=progress)
    except Exception as exc:  # e.g. offline on first run: keep going without meaning search
        print(f"Warning: meaning search is not ready ({type(exc).__name__}: {exc}). "
              "Keyword search still works; run `humtaar index` later.", file=sys.stderr)


# ---------------------------------------------------------------- commands


def cmd_import(args, conn, settings):
    for raw in args.paths:
        kind, report = library.import_export(conn, Path(raw), label=args.label)
        _print_report(f"{Path(raw).name} ({library.SOURCE_LABELS[kind]})", report)
    if not args.no_index:
        _index(conn, settings)


def cmd_notes(args, conn, settings):
    if args.action == "add":
        if not args.folder:
            raise ValueError("Give the folder to add: humtaar notes add <folder>")
        _print_report(args.folder, library.add_notes_folder(conn, Path(args.folder), label=args.label))
    elif args.action == "sync":
        results = library.sync_all_notes(conn)
        if not results:
            print("No notes folders yet. Add one: humtaar notes add <folder>")
        for label, report in results:
            _print_report(label, report)
    if not args.no_index:
        _index(conn, settings)


def cmd_capture(args, conn, settings):
    if args.link:
        item_id = library.capture_link(conn, args.link, note=args.text or "", title=args.title)
    elif args.file:
        item_id = library.capture_file(conn, Path(args.file), note=args.text or "")
    elif args.text:
        item_id = library.capture_text(conn, args.text, title=args.title)
    else:
        raise ValueError("Give text, --link URL or --file PATH")
    print(f"Captured as #{item_id}")
    if not args.no_index:
        _index(conn, settings, quiet=True)


def cmd_search(args, conn, settings):
    embedder = None if args.keyword_only else _embedder(settings)
    try:
        hits = search.search(conn, args.query, embedder=embedder,
                             max_meaning_distance=settings.search.max_meaning_distance,
                             source_kind=args.source, since=args.since,
                             limit=args.limit, include_missing=args.include_missing)
    except Exception as exc:
        if embedder is None or isinstance(exc, sqlite3.Error):
            raise
        print(f"Warning: meaning search failed ({type(exc).__name__}); showing keyword matches only.",
              file=sys.stderr)
        hits = search.search(conn, args.query, source_kind=args.source, since=args.since,
                             limit=args.limit, include_missing=args.include_missing)
    if not hits:
        print("No matches.")
        return
    for h in hits:
        where = f"message {h.part + 1}" if h.part >= 0 else h.kind
        how = "  (by meaning)" if h.matched == "meaning" else ""
        missing = "  [file missing]" if h.status == "missing" else ""
        print(f"#{h.item_id}  {h.date}  {h.title[:70]}  ({h.source_label}, {where}){how}{missing}")
        print(f"      {h.snippet[:180]}")


def _print_sync(summary: "sync.SyncSummary", *, quiet_if_unchanged: bool) -> None:
    for r in summary.results:
        if r.note:
            print(f"{r.name}: {r.note}")
        elif r.report and (r.changed or not quiet_if_unchanged):
            _print_report(r.name, r.report)
    if summary.waiting_sessions and not quiet_if_unchanged:
        print(f"{summary.waiting_sessions} Claude Code session(s) in use; they will be imported once quiet.")


def cmd_sync(args, conn, settings):
    backup.daily(conn)
    summary = sync.sync_all(conn, settings.sync)
    _print_sync(summary, quiet_if_unchanged=False)
    if not summary.results:
        print("Nothing to sync. See the [sync] settings in the README.")
    if not args.no_index:
        _index(conn, settings)


UI_PORT = 8765


def _claim_port(wanted: int | None) -> socket.socket:
    """A listening socket on this computer only. Without a chosen port, try the usual
    one and then the next few; a port the user asked for is used or refused."""
    ports = [wanted] if wanted is not None else range(UI_PORT, UI_PORT + 10)
    for port in ports:
        if not 0 <= port <= 65535:
            raise ValueError(f"{port} is not a valid port (use 0 to 65535).")
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if sys.platform != "win32":  # there it would allow sharing a port that is in use
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
            sock.listen(128)
            return sock
        except OSError as exc:
            sock.close()
            if exc.errno == errno.EADDRINUSE:
                continue
            raise ValueError(f"Can't use port {port}: {exc.strerror}.") from exc
    if wanted is not None:
        raise ValueError(f"Port {wanted} is already in use, perhaps by another Humtaar. "
                         "Stop that one, or leave out --port to use a free one.")
    raise ValueError(f"Ports {ports[0]} to {ports[-1]} are all in use. Choose another with --port.")


def _sync_once(conn, settings, embedder) -> "sync.SyncSummary":
    """One round of what `humtaar watch` and the open app do by themselves."""
    backup.daily(conn)
    summary = sync.sync_all(conn, settings.sync)
    if embedder is not None and embeddings.pending_count(conn, embedder.name):
        embeddings.index_pending(conn, embedder)
    return summary


def start_syncing(settings, embedder) -> threading.Event:
    """Keep the Library up to date in the background while the app is open. Set the event to stop."""
    stop = threading.Event()

    def loop() -> None:
        last_problem = ""
        while not stop.is_set():
            try:
                conn = db.connect()
                try:
                    _sync_once(conn, settings, embedder)
                finally:
                    conn.close()
                last_problem = ""
            except Exception as exc:  # offline, a busy database, an unreadable file: try again next round
                problem = f"{type(exc).__name__}: {exc}"
                if problem != last_problem:
                    print(f"Couldn't update your library just now ({problem}). Trying again.", file=sys.stderr)
                last_problem = problem
            stop.wait(settings.sync.interval_seconds)

    threading.Thread(target=loop, name="humtaar-sync", daemon=True).start()
    return stop


def cmd_ui(args, conn, settings):
    import webbrowser

    import uvicorn

    from . import web

    sock = _claim_port(args.port)  # before the link is printed, so the link always works
    port = sock.getsockname()[1]
    backup.daily(conn)
    token = web.new_token()
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    embedder = _embedder(settings)
    app = web.create_app(db.connect, token=token, hosts=hosts, embedder=embedder)
    url = f"http://127.0.0.1:{port}/login?token={token}"
    if args.port is None and port != UI_PORT:
        print(f"Port {UI_PORT} is already in use, perhaps by another Humtaar. Using {port} instead.")
    print("Humtaar is running on this computer only. Open:")
    print(f"  {url}")
    print("The link works until you stop this command (Ctrl+C). Don't share it.", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    stop = start_syncing(settings, embedder)
    try:
        uvicorn.Server(uvicorn.Config(app, log_level="warning")).run(sockets=[sock])
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        stop.set()


def cmd_watch(args, conn, settings):
    import time
    from datetime import datetime

    interval = args.interval or settings.sync.interval_seconds
    print(f"Watching for new Claude Code sessions, exports in {', '.join(settings.sync.export_folders)} "
          f"and notes changes every {interval}s. Stop with Ctrl+C.", flush=True)
    try:
        while True:
            backup.daily(conn)
            summary = sync.sync_all(conn, settings.sync)
            if summary.changed:
                print(f"[{datetime.now():%H:%M}]", flush=True)
                _print_sync(summary, quiet_if_unchanged=True)
                _index(conn, settings, quiet=True)
                sys.stdout.flush()
            time.sleep(interval)
    except KeyboardInterrupt:
        print("Stopped.")


def cmd_index(args, conn, settings):
    embedder = _embedder(settings)
    if embedder is None:
        print(f"Meaning search is turned off in {config.config_file()}.")
        return
    if args.rebuild:
        embeddings.clear(conn)
    _index(conn, settings)
    print(f"Meaning search: {embeddings.pending_count(conn, embedder.name):,} passages waiting "
          f"(model {embedder.name}).")


def cmd_show(args, conn, settings):
    data = library.get_item(conn, args.item_id, version=args.version)
    item, ver = data["item"], data["version"]
    print(f"#{item['id']}  {ver['title']}")
    print(f"{item['source_label']} · {item['kind']} · version {ver['number']} of {data['n_versions']}"
          f"{' · file missing from its folder' if item['status'] == 'missing' else ''}")
    if ver["uri"]:
        print(ver["uri"])
    print()
    for m in data["messages"]:
        print(f"[{m['seq'] + 1}] {ROLE[m['role']]} ({(m['ts'] or '')[:16].replace('T', ' ')}):")
        print(m["text"])
        print()
    if ver["body"]:
        print(ver["body"])


def cmd_delete(args, conn, settings):
    data = library.get_item(conn, args.item_id)
    title = data["version"]["title"]
    if not args.yes:
        answer = input(f"Permanently delete #{args.item_id} \"{title}\" and all its versions? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            print("Cancelled.")
            return
    library.delete_item(conn, args.item_id)
    print(f"Deleted #{args.item_id}.")


def cmd_status(args, conn, settings):
    rows = conn.execute(
        """SELECT s.kind, s.label, s.last_import_at,
                  count(i.id) AS items, sum(i.status = 'missing') AS missing
           FROM sources s LEFT JOIN items i ON i.source_id = s.id
           GROUP BY s.id ORDER BY s.kind, s.label"""
    ).fetchall()
    if not rows:
        print("Nothing imported yet. Start with: humtaar import <chatgpt-or-claude-export.zip>")
    for r in rows:
        missing = f", {r['missing']} missing" if r["missing"] else ""
        noun = "item" if r["items"] == 1 else "items"
        print(f"{r['label']}  ({r['kind']}): {r['items']} {noun}{missing}, "
              f"last import {(r['last_import_at'] or 'never')[:16].replace('T', ' ')}")
    passages = conn.execute("SELECT count(*) FROM passages WHERE text != ''").fetchone()[0]
    embedder = _embedder(settings)
    if embedder is not None:
        waiting = embeddings.pending_count(conn, embedder.name)
        ready = "ready" if not waiting else f"{waiting:,} passages waiting (run `humtaar index`)"
        print(f"Search: {passages:,} passages; meaning search {ready}")
    else:
        print(f"Search: {passages:,} passages; meaning search turned off")
    n_claims = conn.execute("SELECT count(*) FROM claims WHERE status NOT IN ('rejected', 'merged', 'superseded')").fetchone()[0]
    if n_claims:
        n_projects = conn.execute("SELECT count(*) FROM projects").fetchone()[0]
        print(f"Understanding: {n_claims:,} claims, {n_projects} projects")
    print(f"Data folder: {paths.data_dir()}")
    print(f"Anthropic API key: {keys.key_source('anthropic')}")


def cmd_key(args, conn, settings):
    if args.action == "set":
        value = getpass.getpass(f"Paste your {args.provider} API key (input hidden): ").strip()
        if not value:
            raise ValueError("No key entered")
        keys.set_key(args.provider, value)
        print("Saved in your system keychain.")
    elif args.action == "delete":
        print("Removed." if keys.delete_key(args.provider) else "No key was stored.")
    else:
        print(f"{args.provider}: {keys.key_source(args.provider)}")


def cmd_export(args, conn, settings):
    from . import export

    dest = Path(args.folder).expanduser() if args.folder else Path.home()
    if export.inside_git_repo(dest) and not args.allow_repo:
        raise ValueError(f"{dest} is inside a git repository, where your private chats could be committed. "
                         "Choose another folder, or pass --allow-repo.")
    report = export.export_library(conn, dest, as_zip=args.zip)
    print(f"Exported {report.items} items, {report.projects} projects, {report.claims} claims"
          f"{f' and {report.files} files' if report.files else ''} to:\n  {report.path}")
    print("It holds your private chats and notes: keep it somewhere private.")


def _size(n: int) -> str:
    return f"{n / 1_048_576:.1f} MB" if n >= 1_048_576 else f"{n / 1024:.0f} KB"


def cmd_backup(args, conn, settings):
    db_file = backup.db_file(conn)
    if args.action == "now":
        path = backup.create(conn, "manual")
        print(f"Backed up to {path}")
    elif args.action == "restore":
        if not args.file:
            raise ValueError("Which backup? humtaar backup restore FILE (see humtaar backup list)")
        path = Path(args.file).expanduser()
        if not path.exists() and db_file is not None:
            path = db_file.parent / "backups" / args.file
        version = backup.check(path, len(db.MIGRATIONS))
        if not args.yes:
            print(f"This replaces your whole library with {path.name} (schema {version}). "
                  "Your current library is backed up first. Close `humtaar ui`, `watch` and Claude first.")
            if input("Restore? [y/N] ").strip().lower() not in ("y", "yes"):
                print("Cancelled.")
                return
        safety = backup.restore(conn, path, len(db.MIGRATIONS))
        db.migrate(conn)
        print(f"Restored {path.name}. Your library as it was before is in {safety.name}.")
    else:
        found = backup.listing(db_file) if db_file else []
        if not found:
            print("No backups yet. Make one with: humtaar backup now")
            return
        for b in found:
            print(f"  {b.made:%Y-%m-%d %H:%M}  {b.reason:<22} {_size(b.size):>9}  {b.path.name}")
        print(f"\nIn {found[0].path.parent}. Restore one with: humtaar backup restore FILE")


# ---------------------------------------------------------------- parser


EVERYDAY = ("ask", "search", "import", "extract", "backup", "commands")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="humtaar", description="Your own project memory across every AI assistant. "
                                "Run `humtaar` on its own to open it.")
    p.add_argument("--version", action="version", version=f"humtaar {__version__}")
    p.set_defaults(func=cmd_ui, port=None, no_browser=False)  # `humtaar` alone opens the app
    sub = p.add_subparsers(dest="command", metavar="command", title="commands")

    s = sub.add_parser("import", help="Import ChatGPT or Claude data exports (zip, folder or JSON)")
    s.add_argument("paths", nargs="+")
    s.add_argument("--label", help='Name this source, e.g. "ChatGPT (work)"')
    s.add_argument("--no-index", action="store_true", help="Skip preparing meaning search")
    s.set_defaults(func=cmd_import)

    s = sub.add_parser("notes", help="Add or re-read folders of Markdown notes")
    s.add_argument("action", choices=["add", "sync"])
    s.add_argument("folder", nargs="?")
    s.add_argument("--label")
    s.add_argument("--no-index", action="store_true", help="Skip preparing meaning search")
    s.set_defaults(func=cmd_notes)

    s = sub.add_parser("capture", help="Save a thought, a link or a file")
    s.add_argument("text", nargs="?", help="The text, or your note about a link or file")
    s.add_argument("--link")
    s.add_argument("--file")
    s.add_argument("--title")
    s.add_argument("--no-index", action="store_true", help="Skip preparing meaning search")
    s.set_defaults(func=cmd_capture)

    s = sub.add_parser("search", help="Search everything you have imported")
    s.add_argument("query")
    s.add_argument("--source", choices=["chatgpt", "claude", "claude_code", "notes_folder", "capture"])
    s.add_argument("--since", help="YYYY-MM-DD")
    s.add_argument("--limit", type=int, default=20)
    s.add_argument("--include-missing", action="store_true", help="Include notes whose file was removed")
    s.add_argument("--keyword-only", action="store_true", help="Match words exactly; skip meaning search")
    s.set_defaults(func=cmd_search)

    s = sub.add_parser("sync", help="Import new Claude Code sessions, exports in Downloads, and notes changes")
    s.add_argument("--no-index", action="store_true", help="Skip preparing meaning search")
    s.set_defaults(func=cmd_sync)

    s = sub.add_parser("watch", help="Keep syncing in the background until stopped")
    s.add_argument("--interval", type=int, help="Seconds between checks (default from settings: 60)")
    s.set_defaults(func=cmd_watch)

    s = sub.add_parser("index", help="Prepare meaning search for everything not yet prepared")
    s.add_argument("--rebuild", action="store_true", help="Start again from scratch")
    s.set_defaults(func=cmd_index)

    s = sub.add_parser("show", help="Show one item")
    s.add_argument("item_id", type=int)
    s.add_argument("--version", type=int, help="An earlier version number")
    s.set_defaults(func=cmd_show)

    s = sub.add_parser("delete", help="Permanently delete one item")
    s.add_argument("item_id", type=int)
    s.add_argument("--yes", action="store_true")
    s.set_defaults(func=cmd_delete)

    s = sub.add_parser("ui", help="Open the app in your browser, with options (same as `humtaar` alone)")
    s.add_argument("--port", type=int,
                   help=f"Use exactly this port (default: {UI_PORT}, or the next free one)")
    s.add_argument("--no-browser", action="store_true", help="Print the link without opening it")
    s.set_defaults(func=cmd_ui)

    s = sub.add_parser("export", help="Export everything as open JSON plus Markdown")
    s.add_argument("folder", nargs="?", help="Where to put it (default: your home folder)")
    s.add_argument("--zip", action="store_true", help="One zip file instead of a folder")
    s.add_argument("--allow-repo", action="store_true", help="Allow a folder inside a git repository")
    s.set_defaults(func=cmd_export)

    s = sub.add_parser("backup", help="List, make or restore backups of your library")
    s.add_argument("action", nargs="?", choices=["list", "now", "restore"], default="list")
    s.add_argument("file", nargs="?", help="With restore: the backup file")
    s.add_argument("--yes", action="store_true")
    s.set_defaults(func=cmd_backup)

    s = sub.add_parser("status", help="What is imported and where it is stored")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("key", help="Store your model API key in the system keychain")
    s.add_argument("action", choices=["set", "status", "delete"])
    s.add_argument("provider", nargs="?", default="anthropic", choices=["anthropic"])
    s.set_defaults(func=cmd_key)

    cli_claims.add_commands(sub)

    s = sub.add_parser("commands", help="List every command")
    everything = list(sub._choices_actions)
    s.set_defaults(func=lambda args, conn, settings: print(
        "\n".join(f"  {a.dest:<12}{a.help}" for a in everything)))
    # The help shows only what most people need; the others work the same.
    sub._choices_actions = [a for a in everything if a.dest in EVERYDAY]
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        settings = config.load()
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    conn = db.connect()
    try:
        args.func(args, conn, settings)
    except (KeyError, ValueError, keys.KeychainUnavailable, llm.ModelError) as exc:
        message = exc.args[0] if exc.args else str(exc)
        print(f"Error: {message}", file=sys.stderr)
        return 1
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
