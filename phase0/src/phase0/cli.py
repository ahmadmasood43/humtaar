"""Command line for the Phase 0 concierge test. Run `phase0 --help`."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import extract, pack, search, store
from .llm import DEFAULT_MODEL, PRICES, AnthropicLLM, LLMError, Usage, cost


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "project"


def _out_dir(project: str) -> Path:
    path = store.data_dir() / "packs" / _slug(project)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


# ---------------------------------------------------------------- commands


def cmd_ingest(args, conn):
    for raw in args.paths:
        path = Path(raw).expanduser()
        counts = store.ingest(conn, path)
        print(f"{path.name}: {counts['added']} added, {counts['updated']} updated, "
              f"{counts['unchanged']} unchanged")


def cmd_stats(args, conn):
    rows = conn.execute(
        """SELECT source, count(*) n, sum(n_messages) msgs, sum(n_chars) chars,
                  min(created_at) first, max(updated_at) last
           FROM conversations GROUP BY source"""
    ).fetchall()
    if not rows:
        print("No conversations yet. Run: phase0 ingest <export.zip>")
        return
    for r in rows:
        tokens = int(r["chars"] / extract.CHARS_PER_TOKEN)
        print(f"{r['source']:8} {r['n']:6} chats  {r['msgs']:7} messages  "
              f"~{tokens / 1e6:.1f}M tokens  {(r['first'] or '')[:10]} to {(r['last'] or '')[:10]}")
    print(f"Data folder: {store.data_dir()}")


def cmd_find(args, conn):
    results = search.find(conn, args.query, since=args.since, source=args.source,
                          limit=args.limit, raw=args.raw)
    if not results:
        print("No matches.")
        return
    for r in results:
        date = (r["created_at"] or r["updated_at"] or "")[:10]
        print(f"{r['conv_id']}\n    {date}  {r['title'][:70]}  "
              f"({r['n_messages']} msgs, {r['hits']} hits)\n    {r['snippet'][:160]}")


def cmd_project(args, conn):
    if args.action == "create":
        store.create_project(conn, args.name, args.description or "")
        print(f"Project {args.name!r} saved.")
    elif args.action == "add":
        missing = store.add_to_project(conn, args.name, args.ids)
        for m in missing:
            print(f"Not found, skipped: {m}")
        total = len(store.project_conversations(conn, args.name))
        print(f"Project {args.name!r} now has {total} chats.")
    elif args.action == "remove":
        store.remove_from_project(conn, args.name, args.ids)
        print("Removed.")
    elif args.action == "list":
        for p in conn.execute(
            """SELECT p.name, p.description, count(pc.conv_id) n FROM projects p
               LEFT JOIN project_conversations pc ON pc.project = p.name GROUP BY p.name"""
        ):
            print(f"{p['name']}  ({p['n']} chats)  {p['description']}")
    elif args.action == "show":
        rows = store.project_conversations(conn, args.name)
        total = 0
        for r in rows:
            total += r["n_chars"]
            print(f"{r['id']}\n    {(r['created_at'] or '')[:10]}  {r['title'][:70]}  "
                  f"({r['n_messages']} msgs)")
        print(f"{len(rows)} chats, ~{int(total / extract.CHARS_PER_TOKEN):,} tokens")


def _estimate(model: str, input_tokens: int, n_calls: int) -> str:
    # Each call also sends the instructions (~800 tokens). Output includes the
    # model's thinking, so this is a rough, generous guess.
    guess = Usage(input_tokens + 800 * n_calls, int(input_tokens * 0.1) + 3000 * n_calls)
    value = cost(model, guess)
    return f"about ${value:.2f}" if value is not None else "unknown (no price for this model)"


def cmd_extract(args, conn):
    rows = store.project_conversations(conn, args.name)
    if not rows:
        print("This project has no chats. Use: phase0 project add <name> <ids...>")
        return
    pending = [
        r for r in rows
        if not extract._cached(conn, r["id"], r["content_hash"], args.model, args.name)
    ]
    tokens = int(sum(r["n_chars"] for r in pending) / extract.CHARS_PER_TOKEN)
    print(f"{len(rows)} chats in project, {len(pending)} not yet extracted with {args.model}.")
    print(f"Estimated input ~{tokens:,} tokens, cost {_estimate(args.model, tokens, len(pending))}.")
    print("Content is sent to the Anthropic API under your own API key.")
    if args.dry_run or not pending:
        return
    if not args.yes:
        answer = input("Proceed? [y/N] ").strip().lower()
        if answer not in ("y", "yes"):
            print("Cancelled.")
            return
    llm = AnthropicLLM(args.model, fallback=not args.no_fallback)
    report = extract.extract_project(conn, llm, args.name, workers=args.workers)
    print(f"Called the model for {report.called} chats ({report.cached} cached, "
          f"{len(report.failed)} failed).")
    print(f"Claims kept: {report.kept}. Dropped because the quote was not in the source: "
          f"{report.dropped}.")
    print(f"Tokens: {report.usage.input_tokens:,} in, {report.usage.output_tokens:,} out; "
          f"cost {extract.describe_cost(args.model, report.usage)}.")
    for f in report.failed:
        print(f"  FAILED {f}")


def cmd_pack(args, conn):
    llm = AnthropicLLM(args.model, fallback=not args.no_fallback)
    result = pack.build_pack(conn, llm, args.name, budget_words=args.words)
    out = _out_dir(args.name)
    stamp = _stamp()
    files = {
        f"{stamp}-pack.md": result.markdown,
        f"{stamp}-pack-compact.md": result.compact,
        "latest-pack.md": result.markdown,
        "latest-pack-compact.md": result.compact,
    }
    for name, text in files.items():
        (out / name).write_text(text, encoding="utf-8")
    pack.write_review(result.claims, out / f"{stamp}-review.csv")
    print(f"Pack written to {out / 'latest-pack.md'}")
    print(f"Paste-ready version: {out / 'latest-pack-compact.md'}")
    print(f"Review sheet ({len(result.claims)} claims): {out / f'{stamp}-review.csv'}")
    print(f"{result.cited} claims cited. Bullets without a citation: {result.uncited_bullets}. "
          f"Unknown ids: {', '.join(result.unknown_ids) or 'none'}.")
    print(f"Cost {extract.describe_cost(args.model, result.usage)}.")


def cmd_score(args, conn):
    result = pack.score_review(Path(args.csv).expanduser())
    if not result["by_type"]:
        print("No verdicts filled in yet. Use: ok, wrong, wrong_type, irrelevant, outdated.")
    for ctype, row in sorted(result["by_type"].items(), key=lambda kv: kv[0] != "ALL"):
        print(f"{ctype:14} precision {row['precision']:.2f}  ({row['ok']}/{row['judged']})  "
              f"{json.dumps(row['verdicts'])}")
    for bad in result["invalid"]:
        print(f"Unrecognised verdict, ignored: {bad}")


# ---------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="phase0", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("ingest", help="Import ChatGPT or Claude export zips, folders or JSON files")
    s.add_argument("paths", nargs="+")
    s.set_defaults(func=cmd_ingest)

    s = sub.add_parser("stats", help="Show what has been imported")
    s.set_defaults(func=cmd_stats)

    s = sub.add_parser("find", help="Keyword search to find a project's chats")
    s.add_argument("query")
    s.add_argument("--since", help="YYYY-MM-DD")
    s.add_argument("--source", choices=["chatgpt", "claude"])
    s.add_argument("--limit", type=int, default=20)
    s.add_argument("--raw", action="store_true", help="Pass the query to FTS5 unchanged")
    s.set_defaults(func=cmd_find)

    s = sub.add_parser("project", help="Create a project and choose its chats")
    s.add_argument("action", choices=["create", "add", "remove", "show", "list"])
    s.add_argument("name", nargs="?")
    s.add_argument("ids", nargs="*")
    s.add_argument("--description")
    s.set_defaults(func=cmd_project)

    for name, func, helptext in [
        ("extract", cmd_extract, "Extract cited claims from the project's chats (uses the API)"),
        ("pack", cmd_pack, "Build the context pack and review sheet (uses the API)"),
    ]:
        s = sub.add_parser(name, help=helptext)
        s.add_argument("name")
        s.add_argument("--model", default=DEFAULT_MODEL,
                       help=f"Default {DEFAULT_MODEL}. Priced: {', '.join(PRICES)}")
        s.add_argument("--no-fallback", action="store_true",
                       help="Disable the server-side refusal fallback")
        s.set_defaults(func=func)
        if name == "extract":
            s.add_argument("--workers", type=int, default=4)
            s.add_argument("--dry-run", action="store_true", help="Only show the estimate")
            s.add_argument("--yes", action="store_true", help="Skip the confirmation")
        else:
            s.add_argument("--words", type=int, default=700, help="Word budget for the pack")

    s = sub.add_parser("score", help="Precision per claim type from a filled-in review sheet")
    s.add_argument("csv")
    s.set_defaults(func=cmd_score)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "project" and args.action != "list" and not args.name:
        print("Give a project name.", file=sys.stderr)
        return 2
    conn = store.connect()
    try:
        args.func(args, conn)
    except (KeyError, ValueError, LLMError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
