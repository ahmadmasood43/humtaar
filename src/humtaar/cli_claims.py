"""Commands for extraction, Projects, Claims and the Review inbox."""

from __future__ import annotations

import sys

from . import answers, briefs, claims, config, embeddings, extract, links, llm, packs, projects

# Replaced in tests with a fake, so tests never call Claude.


def make_client(model: str, local_url: str = config.ModelsConfig().local_url):
    """The client for one model; tests replace this."""
    return llm.client_for(model, local_url)


def _model(args, settings, task: str) -> str:
    model = (getattr(args, "model", None) or settings.models.for_task(task)).strip()
    llm.provider(model)  # refuse unknown names before doing any work
    return model


ASSISTANT_STEPS = {
    "extraction": "In Claude (Desktop or Code, connected to Humtaar), ask: \"Process my Humtaar extraction queue.\"",
    "links": "In Claude (Desktop or Code, connected to Humtaar), ask: \"Process my Humtaar link queue.\"",
    "answers": "In Claude (Desktop or Code, connected to Humtaar), ask your question and add \"from Humtaar\".",
}


def _confirm_sending(model: str, usd, args) -> bool:
    """Ask before text leaves this computer at a cost; local models never need asking."""
    if llm.provider(model) != "anthropic" or args.yes or (usd is not None and usd <= CONFIRM_ABOVE_USD):
        return True
    answer = input("Your text goes to Anthropic with your key. Continue? [y/N] ").strip().lower()
    if answer not in ("y", "yes"):
        print("Cancelled.")
        return False
    return True
CONFIRM_ABOVE_USD = 0.50
TYPE_TITLES = {
    "decision": "Decisions", "open_question": "Open questions", "constraint": "Constraints",
    "commitment": "Commitments", "progress": "Progress", "preference": "Preferences",
    "idea": "Ideas", "fact": "Facts",
}


def _ref(value: str, prefix: str) -> int:
    raw = value.lower().removeprefix(prefix)
    if not raw.isdigit():
        raise ValueError(f"Expected an id like {prefix}12, got {value}")
    return int(raw)


def _marks(row: dict) -> str:
    marks = []
    if row.get("is_stale"):
        marks.append("stale")
    if row["status"] != "unreviewed":
        marks.append(row["status"] + (" by an assistant" if row["reviewed_by"] == "assistant" else ""))
    if row["asserted_by"] == "assistant_unconfirmed":
        marks.append("assistant only")
    if row["confidence"] != "high":
        marks.append(f"{row['confidence']} confidence")
    return f"  [{', '.join(marks)}]" if marks else ""


def _print_claim_line(row: dict) -> None:
    print(f"  c{row['id']}  {row['text']}{_marks(row)}")


def _usd(value: float | None) -> str:
    if value is None:
        return "unknown (model not in the price list)"
    if value == 0:
        return "free"
    return "under $0.01" if value < 0.01 else f"about ${value:.2f}"


# ---------------------------------------------------------------- extract


def _print_extract_report(r: extract.Report) -> None:
    a = r.applied
    print(f"{r.succeeded} of {r.requests} requests done: {a.segments} segments, {a.claims} claims kept"
          + (f", {a.dropped} dropped (quote not found in source)" if a.dropped else "")
          + (f", {a.duplicates} already known" if a.duplicates else ""))
    if r.discarded:
        print(f"{r.discarded} results were for items that changed meanwhile; they will be redone.")
    for f in r.failed[:10]:
        print(f"  failed: {f}", file=sys.stderr)


def cmd_extract(args, conn, settings):
    model, effort = _model(args, settings, "extraction"), settings.models.extraction_effort
    local = llm.provider(model) == "local"
    work = extract.plan(conn, item_ids=args.item or None)
    submitted = conn.execute(
        "SELECT count(DISTINCT batch_id) FROM extraction_runs WHERE status = 'submitted'").fetchone()[0]

    if llm.provider(model) == "assistant":
        print(f"{len(work)} requests wait to be processed. Extraction is set to your connected assistant.\n"
              + ASSISTANT_STEPS["extraction"])
        return

    if args.dry_run:
        batch = not local and not args.now and (args.batch or len(work) >= settings.models.batch_from)
        tokens_in, tokens_out, usd = extract.estimate(work, model, batch=batch)
        print(f"{len(work)} requests waiting ({len({w.item_id for w in work})} items), "
              f"about {tokens_in:,} input tokens.")
        print(f"Estimated cost with {model}{' through the Batch API' if batch else ''}: {_usd(usd)}.")
        if submitted:
            print(f"{submitted} batch(es) already sent and waiting for results.")
        return

    if submitted:
        report, waiting = extract.collect_batches(conn, make_client(config.DEFAULT_MODEL))  # batches are Anthropic's
        if report.requests:
            print("Batch results:")
            _print_extract_report(report)
        if waiting:
            print(f"{waiting} batch(es) still processing (usually under an hour). "
                  "Run `humtaar extract` again later.")
        work = extract.plan(conn, item_ids=args.item or None)

    if not work:
        if not submitted:
            print("Everything is extracted.")
        return

    batch = not local and not args.now and (args.batch or len(work) >= settings.models.batch_from)
    tokens_in, _, usd = extract.estimate(work, model, batch=batch)
    print(f"{len(work)} requests to send to {model}"
          f"{' as one batch (half price)' if batch else ''}: {tokens_in:,} input tokens, "
          f"{'free, on this computer' if local else _usd(usd)}.")
    if not _confirm_sending(model, usd, args):
        return
    client = make_client(model, settings.models.local_url)
    if batch:
        report = extract.submit_batch(conn, client, work, model, effort)
        print(f"Sent {report.requests} requests as batch {report.batch_id}. "
              "Results usually arrive within an hour; run `humtaar extract` again to collect them.")
        return
    report = extract.run_now(conn, client, work, model, effort)
    _print_extract_report(report)
    spent = llm.cost(model, report.input_tokens, report.output_tokens)
    if spent is not None:
        print(f"Cost: about ${spent:.3f}.")


# ---------------------------------------------------------------- projects


def cmd_projects(args, conn, settings):
    action = args.action or "list"
    if action == "list":
        rows = projects.summary(conn)
        if not rows:
            print("No projects yet. Create one (humtaar projects add NAME) "
                  "or see what Humtaar found: humtaar projects candidates")
        for r in rows:
            status = "" if r["status"] == "active" else f"  ({r['status']})"
            print(f"{r['name']}{status}: {r['items']} items, {r['claims']} claims")
        n = len(projects.candidates(conn))
        if n:
            print(f"\n{n} candidate project(s): humtaar projects candidates")
        return
    if action == "candidates":
        found = projects.candidates(conn, min_items=1 if args.all else 2)
        if not found:
            print("No candidate projects." + ("" if args.all else " (--all includes work seen only once)"))
        for c in found:
            print(f'"{c.name}": {c.items} items, {c.claims} claims')
        if found:
            print('\nAccept: humtaar projects accept "NAME" [--as "New name" | --into "Existing project"]'
                  '\nDismiss: humtaar projects dismiss "NAME"')
        return
    if action == "show":
        _show_project(conn, _name(args))
        return
    with conn:
        if action == "add":
            projects.create(conn, _name(args), args.description or "")
            print(f'Created project "{_name(args)}".')
        elif action == "accept":
            name, n = projects.accept_candidate(conn, _name(args), as_name=args.as_name, into=args.into,
                                                description=args.description or "")
            print(f'{n} segments now belong to "{name}".')
        elif action == "dismiss":
            projects.dismiss_candidate(conn, _name(args))
            print("Dismissed.")
        elif action == "rename":
            if not args.to:
                raise ValueError('Give the new name: humtaar projects rename OLD --to NEW')
            projects.rename(conn, _name(args), args.to)
            print("Renamed.")
        elif action in ("pause", "archive", "activate"):
            projects.set_status(conn, _name(args), {"activate": "active", "pause": "paused",
                                                    "archive": "archived"}[action])
            print("Done.")
        elif action == "delete":
            name = _name(args)
            projects.get(conn, name)
            if not args.yes and input(f'Delete project "{name}"? Its claims stay, unassigned. [y/N] ') \
                    .strip().lower() not in ("y", "yes"):
                print("Cancelled.")
                return
            projects.delete(conn, name)
            print("Deleted.")


def _name(args) -> str:
    if not args.name:
        raise ValueError(f"Give a project name: humtaar projects {args.action} NAME")
    return args.name


def _show_project(conn, name: str) -> None:
    project = projects.get(conn, name)
    print(project["name"] + (f": {project['description']}" if project["description"] else ""))
    rows = claims.listing(conn, project=project["name"], limit=500)
    if not rows:
        print("No claims yet.")
    for claim_type, title in TYPE_TITLES.items():
        group = [r for r in rows if r["type"] == claim_type]
        if group:
            print(f"\n{title}")
            for r in group:
                _print_claim_line(r)


# ---------------------------------------------------------------- claims and review


def cmd_claims(args, conn, settings):
    rows = claims.listing(conn, project=args.project, personal=args.personal,
                          types=args.type or None, include_rejected=args.all, limit=args.limit)
    if not rows:
        print("No claims match. Run `humtaar extract` to find some.")
    for r in rows:
        print(f"c{r['id']}  {r['type'].replace('_', ' ')}: {r['text']}{_marks(r)}")


def cmd_claim(args, conn, settings):
    claim_id = _ref(args.id, "c")
    if args.action == "show":
        data = claims.get(conn, claim_id)
        k = data["claim"]
        print(f"c{k['id']}  {k['type'].replace('_', ' ')} ({k['scope']}): {k['text']}{_marks(k)}")
        if k["text"] != k["model_text"]:
            print(f"  originally: {k['model_text']}")
        print(f"  projects: {', '.join(data['projects']) or 'none'}"
              f"   said by: {k['asserted_by'].replace('_', ' ')}   when: {(k['valid_at'] or '?')[:10]}")
        if k["replaced_by"]:
            print(f"  {k['status']} {'into' if k['status'] == 'merged' else 'by'} c{k['replaced_by']}"
                  f"   undo: humtaar claim reset c{k['id']}")
        for r in links.replaced(conn, k["id"]):
            print(f"  replaces c{r['id']} ({r['status']}): {r['text']}")
        for c in data["citations"]:
            where = f"message {c['part'] + 1}" if c["part"] >= 0 else "text"
            state = "text no longer in the current version" if c["stale"] else (
                "current version" if c["is_current"] else "earlier version")
            print(f'  "{c["quote"]}"\n    #{c["item_id"]} {c["title"]}, {where}, '
                  f"version {c['version_number']} ({state})")
        return
    with conn:
        if args.action == "keep":
            claims.keep_despite_change(conn, claim_id)
        else:
            if args.type and args.action != "edit":
                raise ValueError("--type goes with edit")
            claims.review(conn, claim_id, args.action, " ".join(args.text) if args.text else None,
                          claim_type=args.type)
    print("Done.")


def cmd_segment(args, conn, settings):
    segment_id = _ref(args.id, "s")
    if args.action == "show":
        row = conn.execute(
            """SELECT s.*, v.title FROM segments s JOIN items i ON i.id = s.item_id
               JOIN versions v ON v.id = i.current_version_id WHERE s.id = ?""", (segment_id,)).fetchone()
        if row is None:
            raise KeyError(f"No segment s{segment_id}")
        links = conn.execute(
            """SELECT p.name, sp.status FROM segment_projects sp JOIN projects p ON p.id = sp.project_id
               WHERE sp.segment_id = ?""", (segment_id,)).fetchall()
        print(f"s{segment_id}  {row['topic']}  (#{row['item_id']} {row['title']}, "
              f"units {row['first_unit']}-{row['last_unit']})")
        print(f"  {row['summary']}")
        print("  projects: " + (", ".join(f"{l['name']} ({l['status']})" for l in links) or "none"))
        return
    with conn:
        if args.action == "move":
            if not args.project and not args.none:
                raise ValueError("Give --to PROJECT, or --none to take it out of every project")
            projects.move_segment(conn, segment_id, None if args.none else args.project)
        else:
            if not args.project:
                raise ValueError(f"Give the project: humtaar segment {args.action} s{segment_id} --to PROJECT")
            projects.decide(conn, segment_id, args.project, accept=args.action == "accept")
    print("Done.")


def cmd_review(args, conn, settings):
    entries, total = claims.inbox(conn, limit=args.limit)
    if not entries:
        print("Nothing to review.")
        return
    for e in entries:
        print(f"{e.ref:>6}  {e.reason}: {e.text}")
        if e.detail:
            print(f"        {'newer: ' if e.kind == 'link' else ''}{e.detail}")
    if total > len(entries):
        print(f"\n…and {total - len(entries)} more (--limit).")
    print("\nClaims: humtaar claim confirm|reject|edit|keep cID   Details: humtaar claim show cID"
          "\nSegments: humtaar segment accept|reject sID --to PROJECT, or move sID --to PROJECT"
          "\nLinks: humtaar link settle|dismiss lID, or merge lID --keep cID   Details: humtaar link show lID")


# ---------------------------------------------------------------- keeping claims current


def cmd_links(args, conn, settings):
    embedder = embeddings.default_embedder(settings.search)
    if embedder is None:
        raise ValueError("Finding related claims needs meaning search, which is turned off in your config.")
    found = links.find(conn, embedder)
    print(f"Compared {found.compared:,} pairs of claims; {found.new_candidates} new pair(s) close enough to check.")
    model = _model(args, settings, "links")
    n_requests, tokens, usd = links.estimate(conn, model)
    waiting = len(links.waiting(conn))
    if args.check and waiting and llm.provider(model) == "assistant":
        print(f"{waiting} pair(s) wait to be checked. Checking is set to your connected assistant.\n"
              + ASSISTANT_STEPS["links"])
    elif args.check and waiting:
        print(f"{waiting} pair(s) to check with {model}: {n_requests} request(s), about {tokens:,} input tokens, "
              f"{_usd(usd)}.")
        if not _confirm_sending(model, usd, args):
            return
        report = links.judge_with_model(conn, make_client(model, settings.models.local_url), model)
        print(f"Checked {report.judged}: {report.suggested} need your decision.")
        for err in report.errors:
            print(f"  A request failed: {err}", file=sys.stderr)
        spent = llm.cost(model, report.input_tokens, report.output_tokens)
        if spent is not None:
            print(f"Cost: about ${spent:.3f}.")
    elif waiting:
        print(f"{waiting} pair(s) wait to be checked: `humtaar links --check` ({_usd(usd)} with {model}), "
              "or ask a connected assistant to process the link queue.")
    c = links.counts(conn)
    if c["suggested"]:
        print(f"{c['suggested']} wait for your decision: humtaar review")


def _print_link(v: dict) -> None:
    kind = "may settle" if v["relation"] == "settles" else "may duplicate"
    print(f"l{v['id']}  newer c{v['newer_id']} {kind} older c{v['older_id']}  ({v['status']})")
    print(f"  older c{v['older_id']} {v['o_type'].replace('_', ' ')}, {(v['o_at'] or '?')[:10]} [{v['o_status']}]: "
          f"{v['o_text']}")
    print(f"  newer c{v['newer_id']} {v['n_type'].replace('_', ' ')}, {(v['n_at'] or '?')[:10]} [{v['n_status']}]: "
          f"{v['n_text']}")
    if v["reason"]:
        print(f"  why: {v['reason']}")


def cmd_link(args, conn, settings):
    link_id = _ref(args.id, "l")
    if args.action == "show":
        _print_link(links.link_view(conn, link_id))
        return
    with conn:
        if args.action == "settle":
            links.settle(conn, link_id)
        elif args.action == "dismiss":
            links.dismiss(conn, link_id)
        else:
            if not args.keep:
                link = links.get(conn, link_id)
                raise ValueError(f"Say which to keep: --keep c{link['older_id']} or --keep c{link['newer_id']}")
            links.merge(conn, link_id, _ref(args.keep, "c"))
    print("Done. Undo with: humtaar claim reset cID (the claim that was retired).")


# ---------------------------------------------------------------- choosing models

KIND_NAMES = {"anthropic": "Anthropic API, your key", "local": "on this computer",
              "assistant": "your connected assistant, through MCP"}


def cmd_models(args, conn, settings):
    m = settings.models
    if args.action == "set":
        if not args.task or not args.model:
            raise ValueError("Usage: humtaar models set TASK MODEL, e.g. humtaar models set answers claude-sonnet-5-5")
        task = args.task
        if task not in ("default", *config.TASKS):
            raise ValueError(f"TASK is default or one of: {', '.join(config.TASKS)}")
        model = "" if args.model == "default" and task != "default" else args.model
        if model:
            llm.provider(model)
        path = config.set_value("models", task, model)
        print(f"{task}: {model or 'the default model'} (saved in {path})")
        return
    if args.action == "list":
        for name, about in llm.choices(m.local_url):
            print(f"  {name:<28} {about}")
        print("\nAny other Claude model id works too, and any local:NAME your local server has.")
        return
    print(f"  {'default':<11} {m.default:<24} {KIND_NAMES.get(llm.provider(m.default), '')}")
    for task, about in config.TASKS.items():
        chosen = m.for_task(task)
        own = getattr(m, task)
        print(f"  {task:<11} {chosen:<24} {'(default) ' if not own else ''}{about.lower()}")
    print("\nChange one: humtaar models set TASK MODEL   See choices: humtaar models list")


# ---------------------------------------------------------------- answers and briefs


def cmd_ask(args, conn, settings):
    question = " ".join(args.question)
    model = _model(args, settings, "answers")
    if llm.provider(model) == "assistant":
        print("Answers are set to your connected assistant.\n" + ASSISTANT_STEPS["answers"])
        return
    embedder = embeddings.default_embedder(settings.search)
    sources, enough = answers.retrieve(conn, question, embedder=embedder, project=args.project,
                                       max_meaning_distance=settings.search.max_meaning_distance)
    if not enough:
        print(answers.NO_ANSWER)
        return
    answer = answers.answer(question, sources, make_client(model, settings.models.local_url), model)
    print(answers.markdown(answer), end="")
    spent = llm.cost(model, answer.input_tokens, answer.output_tokens)
    if spent:
        print(f"({model}, about ${spent:.4f})")


def cmd_brief(args, conn, settings):
    print(briefs.markdown(briefs.build(conn, args.project)), end="")


# ---------------------------------------------------------------- packs and assistants


def cmd_pack(args, conn, settings):
    text = packs.build(conn, args.project, max_tokens=args.max_tokens,
                       include_unreviewed=not args.reviewed_only)
    if args.output:
        from pathlib import Path

        Path(args.output).expanduser().write_text(text, encoding="utf-8")
        print(f"Wrote {args.output} (about {len(text) // packs.CHARS_PER_TOKEN:,} tokens).")
    else:
        print(text, end="")


def cmd_mcp(args, conn, settings):
    conn.close()  # each tool call opens its own connection
    from . import mcp_server

    mcp_server.main()


def cmd_access_log(args, conn, settings):
    rows = conn.execute("SELECT * FROM access_log ORDER BY id DESC LIMIT ?", (args.limit,)).fetchall()
    if not rows:
        print("No assistant has used Humtaar yet.")
    for r in reversed(rows):
        print(f"{r['at'][:19].replace('T', ' ')}  {r['tool']}  {r['args_json']}  -> {r['returned'][:100]}")


# ---------------------------------------------------------------- parser


def add_commands(sub) -> None:
    s = sub.add_parser("extract", help="Find decisions, open questions and more, using Claude with your key")
    s.add_argument("--dry-run", action="store_true", help="Only estimate the cost")
    s.add_argument("--now", action="store_true", help="Process immediately, never as a batch")
    s.add_argument("--batch", action="store_true", help="Use the Batch API even for a few items")
    s.add_argument("--item", type=int, action="append", help="Only this item (repeatable)")
    s.add_argument("--yes", action="store_true", help="Do not ask before sending")
    s.add_argument("--model", help="Use this model this time (see `humtaar models`)")
    s.set_defaults(func=cmd_extract)

    s = sub.add_parser("projects", help="List, create and manage projects and candidate projects")
    s.add_argument("action", nargs="?", choices=["list", "add", "show", "candidates", "accept", "dismiss",
                                                 "rename", "pause", "archive", "activate", "delete"])
    s.add_argument("name", nargs="?")
    s.add_argument("--description")
    s.add_argument("--as", dest="as_name", help="With accept: the project's name")
    s.add_argument("--into", help="With accept: merge into this existing project")
    s.add_argument("--to", help="With rename: the new name")
    s.add_argument("--all", action="store_true", help="With candidates: include work seen once")
    s.add_argument("--yes", action="store_true")
    s.set_defaults(func=cmd_projects)

    s = sub.add_parser("claims", help="List claims")
    s.add_argument("--project")
    s.add_argument("--personal", action="store_true", help="Only claims about you, not a project")
    s.add_argument("--type", action="append", choices=list(TYPE_TITLES))
    s.add_argument("--all", action="store_true", help="Include rejected claims")
    s.add_argument("--limit", type=int, default=50)
    s.set_defaults(func=cmd_claims)

    s = sub.add_parser("claim", help="Show or review one claim")
    s.add_argument("action", choices=["show", "confirm", "reject", "edit", "reset", "keep"])
    s.add_argument("id", help="e.g. c12")
    s.add_argument("text", nargs="*", help="With edit: the corrected text")
    s.add_argument("--type", choices=["decision", "open_question", "constraint", "commitment", "progress",
                                      "preference", "idea", "fact"], help="With edit: the corrected type")
    s.set_defaults(func=cmd_claim)

    s = sub.add_parser("segment", help="Show a segment or change which project it belongs to")
    s.add_argument("action", choices=["show", "move", "accept", "reject"])
    s.add_argument("id", help="e.g. s5")
    s.add_argument("--to", dest="project")
    s.add_argument("--none", action="store_true", help="With move: in no project")
    s.set_defaults(func=cmd_segment)

    s = sub.add_parser("pack", help="A cited context pack for one project, to give to any assistant")
    s.add_argument("project")
    s.add_argument("--max-tokens", type=int, default=packs.DEFAULT_BUDGET)
    s.add_argument("--reviewed-only", action="store_true", help="Leave out claims you have not reviewed")
    s.add_argument("--output", "-o", help="Write to a file instead of printing")
    s.set_defaults(func=cmd_pack)

    s = sub.add_parser("mcp", help="Run as an MCP server over stdio (started by Claude Desktop or Claude Code)")
    s.set_defaults(func=cmd_mcp)

    s = sub.add_parser("access-log", help="What connected assistants have read or written")
    s.add_argument("--limit", type=int, default=50)
    s.set_defaults(func=cmd_access_log)

    s = sub.add_parser("links", help="Find claims that repeat each other, or that a newer claim settles")
    s.add_argument("--check", action="store_true", help="Check the pairs found with the model chosen for links")
    s.add_argument("--yes", action="store_true", help="Do not ask before sending")
    s.add_argument("--model", help="Use this model this time (see `humtaar models`)")
    s.set_defaults(func=cmd_links)

    s = sub.add_parser("link", help="Decide on one pair: merge duplicates, settle, or dismiss")
    s.add_argument("action", choices=["show", "merge", "settle", "dismiss"])
    s.add_argument("id", help="e.g. l3")
    s.add_argument("--keep", help="With merge: the claim to keep, e.g. c12")
    s.set_defaults(func=cmd_link)

    s = sub.add_parser("models", help="Which model does each job: a Claude model, a local one, or your assistant")
    s.add_argument("action", nargs="?", choices=["show", "list", "set"], default="show")
    s.add_argument("task", nargs="?", help="With set: default, extraction, links or answers")
    s.add_argument("model", nargs="?", help='With set: e.g. claude-sonnet-5-5, local:qwen3:8b, assistant, or "default"')
    s.set_defaults(func=cmd_models)

    s = sub.add_parser("ask", help="Answer a question from your library, citing every sentence")
    s.add_argument("question", nargs="+")
    s.add_argument("--project", help="Only this project's chats and notes (and what is about you)")
    s.add_argument("--model", help="Use this model this time (see `humtaar models`)")
    s.set_defaults(func=cmd_ask)

    s = sub.add_parser("brief", help="Where did I leave off? Recent sessions, decisions and open threads")
    s.add_argument("project")
    s.set_defaults(func=cmd_brief)

    s = sub.add_parser("review", help="What needs your judgement, most important first")
    s.add_argument("--limit", type=int, default=30)
    s.set_defaults(func=cmd_review)
