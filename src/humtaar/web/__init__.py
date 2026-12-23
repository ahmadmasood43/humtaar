"""The local web UI: server-rendered pages for searching, reviewing and using a Library.

Started by `humtaar ui`. It listens on 127.0.0.1 only, and every request needs the
launch token (given once in the link the command prints, then kept in a SameSite=Strict
cookie). The Host header is checked against the bound address, which defeats DNS
rebinding, and state-changing requests with a foreign Origin are refused.

Every page works as plain HTML forms. A small script (static/app.js) makes forms and the
search box update in place: requests it sends carry `HX-Request`, and those get a
fragment back instead of a redirect.
"""

from __future__ import annotations

import secrets
import shutil
import sqlite3
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from urllib.parse import quote

from jinja2 import Environment, FileSystemLoader, select_autoescape
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.background import BackgroundTask
from starlette.responses import FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

from .. import answers, backup, briefs, claims, config, library, links, llm, packs, projects
from .. import search as search_mod
from ..packs import SECTIONS
from ..search import Hit

HERE = Path(__file__).parent
COOKIE = "humtaar_session"
SOURCE_KINDS = {"chatgpt": "ChatGPT", "claude": "Claude", "claude_code": "Claude Code",
                "notes_folder": "Notes", "capture": "Captures"}
TYPE_TITLES = dict(SECTIONS) | {"preference": "Preferences"}
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
PACK_BUDGETS = (2000, 4000, 8000)


def cookie_name(request: Request) -> str:
    """Browsers share cookies between ports, so each running copy needs its own name."""
    return f"{COOKIE}_{request.url.port or 80}"


# ---------------------------------------------------------------- security


class Guard:
    """Host check, token check and Origin check, before any route runs."""

    def __init__(self, app: ASGIApp, token: str, hosts: set[str]):
        self.app, self.token, self.hosts = app, token, hosts

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        if request.headers.get("host", "") not in self.hosts:
            await PlainTextResponse("Unknown host.", 400)(scope, receive, send)
            return
        origin = request.headers.get("origin")
        # Browsers label every request with where it came from; anything not from these pages is refused.
        fetch_site = request.headers.get("sec-fetch-site", "same-origin")
        if request.method not in SAFE_METHODS and (
                (origin and origin.split("://", 1)[-1] not in self.hosts) or fetch_site not in ("same-origin", "none")):
            await PlainTextResponse("Request from another site refused.", 403)(scope, receive, send)
            return
        if request.url.path == "/login":
            given = request.query_params.get("token", "")
            if not secrets.compare_digest(given, self.token):
                await _locked()(scope, receive, send)
                return
            response = RedirectResponse("/", 303)
            response.set_cookie(cookie_name(request), self.token, httponly=True, samesite="strict", path="/")
            await response(scope, receive, send)
            return
        cookie = request.cookies.get(cookie_name(request), "")
        bearer = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not (secrets.compare_digest(cookie, self.token) or secrets.compare_digest(bearer, self.token)):
            await _locked()(scope, receive, send)
            return

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers += [
                    (b"content-security-policy",
                     b"default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; form-action 'self'"),
                    (b"x-content-type-options", b"nosniff"),
                    (b"referrer-policy", b"same-origin"),  # no-referrer would make our own form posts say Origin: null
                    (b"cache-control", b"no-store"),
                ]
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


def _locked() -> HTMLResponse:
    return HTMLResponse(
        "<!doctype html><title>Humtaar</title><p>This page needs the link that "
        "<code>humtaar ui</code> printed when it started. Open that link, or run it again.</p>", 401)


# ---------------------------------------------------------------- helpers


def _env() -> Environment:
    env = Environment(loader=FileSystemLoader(HERE / "templates"),
                      autoescape=select_autoescape(["html"]), trim_blocks=True, lstrip_blocks=True)
    env.filters["q"] = lambda s: quote(str(s), safe="")
    env.filters["day"] = lambda s: (s or "")[:10]
    env.filters["words"] = lambda s: (s or "").replace("_", " ")
    env.globals.update(source_kinds=SOURCE_KINDS, type_titles=TYPE_TITLES)
    return env


def _fragment(request: Request) -> bool:
    return request.headers.get("hx-request") == "true"


def _next(form, default: str = "/") -> str:
    """Where a plain-form POST returns to; only paths on this site."""
    target = str(form.get("next") or default)
    return target if target.startswith("/") and not target.startswith("//") else default


def _int(value, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


class App:
    def __init__(self, connect: Callable[[], sqlite3.Connection], embedder=None):
        self.connect = connect
        self.embedder = embedder
        self.embed_lock = threading.Lock()  # one model instance, shared by request threads
        self.env = _env()

    def page(self, name: str, status: int = 200, **ctx) -> HTMLResponse:
        return HTMLResponse(self.env.get_template(name).render(**ctx), status)

    def run(self, fn):
        """Wrap a handler: give it a connection, turn KeyError/ValueError into readable pages."""
        def handler(request: Request):
            conn = self.connect()
            try:
                return fn(request, conn)
            except KeyError as exc:
                return self.page("message.html", 404, title="Not found", text=exc.args[0] if exc.args else "")
            except ValueError as exc:
                return self.page("message.html", 400, title="That didn't work", text=str(exc))
            except llm.ModelError as exc:
                return self.page("message.html", 503, title="The model couldn't be reached",
                                 text=f"{exc} You can also pick another model on the Settings page.")
            finally:
                conn.close()
        return handler

    def run_form(self, fn):
        """Like run, for POST handlers, which need the parsed form first."""
        async def handler(request: Request):
            form = await request.form()
            return await run_in_threadpool(self.run(lambda req, conn: fn(req, conn, form)), request)
        return handler

    # ------------------------------------------------------------ pages

    def home(self, request, conn):
        sources = conn.execute(
            """SELECT s.kind, count(i.id) AS items FROM sources s
               LEFT JOIN items i ON i.source_id = s.id AND i.status = 'active'
               GROUP BY s.kind ORDER BY s.kind""").fetchall()
        recent = conn.execute(
            """SELECT i.id, v.title, s.kind, coalesce(v.source_updated_at, i.created_at) AS at
               FROM items i JOIN versions v ON v.id = i.current_version_id JOIN sources s ON s.id = i.source_id
               WHERE i.status = 'active' ORDER BY at DESC LIMIT 8""").fetchall()
        _, waiting = claims.inbox(conn, limit=1)
        return self.page("home.html", sources=sources, recent=recent, waiting=waiting,
                         projects=[p for p in projects.summary(conn) if p["status"] == "active"],
                         candidates=projects.candidates(conn))

    def _search(self, conn, q: str, source: str | None, since: str | None) -> tuple[list[Hit], str]:
        if not q.strip():
            return [], ""
        if self.embedder is not None:
            try:
                with self.embed_lock:
                    return search_mod.search(conn, q, embedder=self.embedder, source_kind=source, since=since,
                                             limit=30), ""
            except (sqlite3.Error, RuntimeError, OSError):
                pass
        note = "" if self.embedder is None else "Meaning search isn't available; showing keyword matches."
        return search_mod.search(conn, q, source_kind=source, since=since, limit=30), note

    def search(self, request, conn):
        q = request.query_params.get("q", "")
        source = request.query_params.get("source") or None
        since = request.query_params.get("since") or None
        if source and source not in SOURCE_KINDS:
            source = None
        hits, note = self._search(conn, q, source, since)
        template = "_results.html" if _fragment(request) else "search.html"
        return self.page(template, q=q, source=source or "", since=since or "", hits=hits, note=note)

    def item(self, request, conn):
        item_id = request.path_params["item_id"]
        version = request.query_params.get("v")
        data = library.get_item(conn, item_id, _int(version, 0) or None)
        segments = conn.execute(
            f"""SELECT s.*, (SELECT group_concat(p.name, ', ') FROM segment_projects sp
                             JOIN projects p ON p.id = sp.project_id
                             WHERE sp.segment_id = s.id AND sp.status IN {projects.ACTIVE}) AS projects,
                       (SELECT count(*) FROM claims k WHERE k.segment_id = s.id
                                AND k.status NOT IN ('rejected', 'merged', 'superseded')) AS n_claims
                FROM segments s WHERE s.version_id = ? ORDER BY s.first_unit""",
            (data["version"]["id"],)).fetchall()
        cited = {r["part"] for r in conn.execute(
            "SELECT DISTINCT part FROM citations WHERE version_id = ? AND stale = 0", (data["version"]["id"],))}
        starts = {s["first_unit"]: s for s in segments}
        return self.page("item.html", data=data, segments=segments, starts=starts, cited=cited,
                         mark=_int(request.query_params.get("m"), -1))

    def review(self, request, conn):
        entries, total = claims.inbox(conn, limit=50)
        rows = []
        for e in entries:
            if e.kind == "segment":
                rows.append(("segment", self._segment(conn, int(e.ref[1:])), e))
            elif e.kind == "link":
                rows.append(("link", links.link_view(conn, int(e.ref[1:])), e))
            else:
                rows.append(("claim", self._claim_row(conn, int(e.ref[1:])), e))
        return self.page("review.html", rows=rows, total=total)

    def _claim_row(self, conn, claim_id: int) -> dict:
        row = conn.execute(f"SELECT k.*, {claims._IS_STALE} AS is_stale FROM claims k WHERE k.id = ?",
                           (claim_id,)).fetchone()
        if row is None:
            raise KeyError(f"No claim c{claim_id}")
        return dict(row)

    def _segment(self, conn, segment_id: int) -> dict:
        row = conn.execute(
            """SELECT s.*, v.title, p.name AS project, sp.status AS link_status
               FROM segments s JOIN items i ON i.id = s.item_id JOIN versions v ON v.id = i.current_version_id
               LEFT JOIN segment_projects sp ON sp.segment_id = s.id
               LEFT JOIN projects p ON p.id = sp.project_id
               WHERE s.id = ? ORDER BY sp.status = 'suggested' DESC LIMIT 1""", (segment_id,)).fetchone()
        if row is None:
            raise KeyError(f"No segment s{segment_id}")
        return dict(row)

    def claim(self, request, conn):
        data = claims.get(conn, request.path_params["claim_id"])
        row = self._claim_row(conn, data["claim"]["id"])
        by = self._claim_row(conn, row["replaced_by"]) if row["replaced_by"] else None
        return self.page("claim.html", data=data, claim=row, by=by, replaced=links.replaced(conn, row["id"]))

    def link_decide(self, request, conn, form):
        link_id = request.path_params["link_id"]
        action = str(form.get("action", ""))
        with conn:
            if action == "settle":
                links.settle(conn, link_id)
            elif action == "dismiss":
                links.dismiss(conn, link_id)
            elif action == "merge":
                links.merge(conn, link_id, _int(form.get("keep"), 0))
            else:
                raise ValueError(f"Unknown action {action}")
        if _fragment(request):
            return self.page("_link.html", link=links.link_view(conn, link_id), done=action,
                             here=_next(form, "/review"))
        return RedirectResponse(_next(form, "/review"), 303)

    def claim_review(self, request, conn, form):
        claim_id = request.path_params["claim_id"]
        action = str(form.get("action", ""))
        with conn:
            if action == "keep":
                claims.keep_despite_change(conn, claim_id)
            else:
                claims.review(conn, claim_id, action, str(form.get("text") or "") or None)
        if _fragment(request) and form.get("link"):  # undone from a link row: show the pair again
            return self.page("_link.html", link=links.link_view(conn, _int(form.get("link"), 0)),
                             here=_next(form, "/review"))
        if _fragment(request):
            return self.page("_claim.html", claim=self._claim_row(conn, claim_id), done=action,
                             here=_next(form, f"/claims/{claim_id}"))
        return RedirectResponse(_next(form, f"/claims/{claim_id}"), 303)

    def segment_decide(self, request, conn, form):
        segment_id = request.path_params["segment_id"]
        project = str(form.get("project", ""))
        with conn:
            if form.get("action") == "move":
                projects.move_segment(conn, segment_id, project or None)
            else:
                projects.decide(conn, segment_id, project, accept=form.get("action") == "accept")
        if _fragment(request):
            return self.page("_segment.html", seg=self._segment(conn, segment_id), done=form.get("action"),
                             here=_next(form, "/review"))
        return RedirectResponse(_next(form, "/review"), 303)

    def project_list(self, request, conn):
        return self.page("projects.html", projects=projects.summary(conn),
                         candidates=projects.candidates(conn, min_items=1))

    def project_add(self, request, conn, form):
        with conn:
            projects.create(conn, str(form.get("name", "")), str(form.get("description", "")))
        return RedirectResponse(f"/projects/{quote(' '.join(str(form.get('name', '')).split()), safe='')}", 303)

    def candidate(self, request, conn, form):
        name = str(form.get("name", ""))
        with conn:
            if form.get("action") == "dismiss":
                projects.dismiss_candidate(conn, name)
                return RedirectResponse("/projects", 303)
            target, _ = projects.accept_candidate(conn, name, as_name=str(form.get("as") or "").strip() or None,
                                                  description=str(form.get("description", "")))
        return RedirectResponse(f"/projects/{quote(target, safe='')}", 303)

    def project(self, request, conn):
        project = projects.get(conn, request.path_params["name"])
        rows = claims.listing(conn, project=project["name"], limit=1000)
        groups = [(title, [r for r in rows if r["type"] == t]) for t, title in SECTIONS]
        return self.page("project.html", project=project, groups=[g for g in groups if g[1]],
                         n_claims=len(rows), n_unreviewed=sum(r["status"] == "unreviewed" for r in rows),
                         brief=briefs.build(conn, project["name"]))

    # ------------------------------------------------------------ questions

    def ask_page(self, request, conn):
        return self.page("ask.html", question="", project="", answer=None, projects=projects.active(conn),
                         model=config.load().models.for_task("answers"))

    def ask(self, request, conn, form):
        question = str(form.get("q", "")).strip()
        project = str(form.get("project", "")) or None
        settings = config.load()
        model = settings.models.for_task("answers")
        ctx = dict(question=question, project=project or "", projects=projects.active(conn), model=model)
        if not question:
            return self.page("ask.html", answer=None, **ctx)
        with self.embed_lock:
            sources, enough = answers.retrieve(conn, question, embedder=self.embedder, project=project,
                                               max_meaning_distance=settings.search.max_meaning_distance)
        if not enough:
            return self.page("ask.html", answer=answers.Answer(question, "not_found"), **ctx)
        if llm.provider(model) == "assistant":
            return self.page("ask.html", answer=None, assistant=True, sources=sources, **ctx)
        client = llm.client_for(model, settings.models.local_url)
        answer = answers.answer(question, sources, client, model)
        return self.page("ask.html", answer=answer, cost=llm.cost(model, answer.input_tokens, answer.output_tokens),
                         **ctx)

    # ------------------------------------------------------------ settings, backups, export

    def settings_page(self, request, conn, saved: str = ""):
        m = config.load().models
        rows = [("default", "Every job without its own choice", m.default)]
        rows += [(task, about, getattr(m, task)) for task, about in config.TASKS.items()]
        db_file = backup.db_file(conn)
        return self.page("settings.html", rows=rows, choices=llm.choices(m.local_url), saved=saved,
                         backups=backup.listing(db_file) if db_file else [], config_file=config.config_file())

    def settings_models(self, request, conn, form):
        for key in ("default", *config.TASKS):
            value = str(form.get(key, "")).strip()
            if key == "default" and not value:
                value = config.DEFAULT_MODEL
            if value:
                llm.provider(value)  # ValueError names the problem
            current = getattr(config.load().models, key)
            if value != current:
                config.set_value("models", key, value)
        return RedirectResponse("/settings?saved=models", 303)

    def backup_now(self, request, conn, form):
        backup.create(conn, "manual")
        return RedirectResponse("/settings?saved=backup", 303)

    def export(self, request, conn, form):
        from .. import export

        tmp = Path(tempfile.mkdtemp(prefix="humtaar-export-"))
        report = export.export_library(conn, tmp, as_zip=True)
        return FileResponse(report.path, filename=report.path.name, media_type="application/zip",
                            background=BackgroundTask(shutil.rmtree, tmp, ignore_errors=True))

    def _pack(self, request, conn) -> tuple[sqlite3.Row, str, int, bool]:
        project = projects.get(conn, request.path_params["name"])
        budget = _int(request.query_params.get("budget"), packs.DEFAULT_BUDGET)
        budget = budget if budget in PACK_BUDGETS else packs.DEFAULT_BUDGET
        reviewed = request.query_params.get("reviewed") == "1"
        text = packs.build(conn, project["name"], max_tokens=budget, include_unreviewed=not reviewed)
        return project, text, budget, reviewed

    def pack(self, request, conn):
        project, text, budget, reviewed = self._pack(request, conn)
        return self.page("pack.html", project=project, text=text, budget=budget, reviewed=reviewed,
                         budgets=PACK_BUDGETS, tokens=len(text) // packs.CHARS_PER_TOKEN)

    def pack_md(self, request, conn):
        project, text, _, _ = self._pack(request, conn)
        filename = "".join(c if c.isalnum() else "-" for c in project["name"]).strip("-") or "project"
        return Response(text, media_type="text/markdown; charset=utf-8",
                        headers={"content-disposition": f'attachment; filename="{filename}-context.md"'})

    def capture(self, request, conn, form):
        text = str(form.get("text", "")).strip()
        url = str(form.get("url", "")).strip()
        with conn:
            if url:
                if not url.startswith(("http://", "https://")):
                    raise ValueError("A link must start with http:// or https://")
                item_id = library.capture_link(conn, url, note=text)
            elif text:
                item_id = library.capture_text(conn, text)
            else:
                raise ValueError("Write something to capture, or give a link")
        return RedirectResponse(f"/items/{item_id}", 303)


def create_app(connect: Callable[[], sqlite3.Connection], *, token: str, hosts: set[str],
               embedder=None) -> Starlette:
    a = App(connect, embedder)
    routes = [
        Route("/", a.run(a.home)),
        Route("/search", a.run(a.search)),
        Route("/items/{item_id:int}", a.run(a.item)),
        Route("/review", a.run(a.review)),
        Route("/claims/{claim_id:int}", a.run(a.claim)),
        Route("/claims/{claim_id:int}/review", a.run_form(a.claim_review), methods=["POST"]),
        Route("/segments/{segment_id:int}/decide", a.run_form(a.segment_decide), methods=["POST"]),
        Route("/links/{link_id:int}/decide", a.run_form(a.link_decide), methods=["POST"]),
        Route("/projects", a.run(a.project_list)),
        Route("/projects", a.run_form(a.project_add), methods=["POST"]),
        Route("/candidates", a.run_form(a.candidate), methods=["POST"]),
        Route("/projects/{name:path}/pack.md", a.run(a.pack_md)),
        Route("/projects/{name:path}/pack", a.run(a.pack)),
        Route("/projects/{name:path}", a.run(a.project)),
        Route("/capture", a.run_form(a.capture), methods=["POST"]),
        Route("/ask", a.run(a.ask_page)),
        Route("/ask", a.run_form(a.ask), methods=["POST"]),
        Route("/settings", a.run(lambda req, conn: a.settings_page(req, conn, req.query_params.get("saved", "")))),
        Route("/settings/models", a.run_form(a.settings_models), methods=["POST"]),
        Route("/backups", a.run_form(a.backup_now), methods=["POST"]),
        Route("/export", a.run_form(a.export), methods=["POST"]),
        Mount("/static", StaticFiles(directory=HERE / "static"), name="static"),
    ]
    return Starlette(routes=routes, middleware=[Middleware(Guard, token=token, hosts=hosts)])


def new_token() -> str:
    return secrets.token_urlsafe(24)
