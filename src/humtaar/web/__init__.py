"""The local web UI: one box and your projects, one page per project, and settings.

Started by `humtaar`. It listens on 127.0.0.1 only, and every request needs the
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
from datetime import date
from pathlib import Path
from urllib.parse import quote

from jinja2 import Environment, FileSystemLoader, select_autoescape
from markupsafe import Markup, escape
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.background import BackgroundTask
from starlette.responses import FileResponse, HTMLResponse, PlainTextResponse, RedirectResponse, Response
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Receive, Scope, Send

from .. import answers, backup, briefs, config, extract, library, llm, packs, projects
from .. import search as search_mod
from ..packs import SECTIONS
from ..search import Hit
from . import notes

HERE = Path(__file__).parent
COOKIE = "humtaar_session"
SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}
MORE = [(t, title) for t, title in SECTIONS if t not in ("decision", "open_question")]
SHOW_FIRST = 6  # decisions and open questions in view before "Show all"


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
        "Humtaar printed when it started. Open that link, or start Humtaar again.</p>", 401)


# ---------------------------------------------------------------- helpers


def _env() -> Environment:
    env = Environment(loader=FileSystemLoader(HERE / "templates"),
                      autoescape=select_autoescape(["html"]), trim_blocks=True, lstrip_blocks=True)
    env.filters["q"] = lambda s: quote(str(s), safe="")
    env.filters["day"] = _day
    env.filters["marked"] = lambda s: Markup(
        str(escape(s)).replace(search_mod.MARK_START, "<mark>").replace(search_mod.MARK_END, "</mark>"))
    return env


def _day(value: str | None) -> str:
    """2026-12-16... as "16 Dec", with the year when it is not this one."""
    try:
        d = date.fromisoformat((value or "")[:10])
    except ValueError:
        return ""
    return f"{d.day}\u00a0{d:%b}" + ("" if d.year == date.today().year else f"\u00a0{d.year}")  # kept on one line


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
            template = "_message.html" if _fragment(request) else "message.html"
            try:
                return fn(request, conn)
            except KeyError as exc:
                return self.page(template, 404, title="Not found", text=exc.args[0] if exc.args else "")
            except ValueError as exc:
                return self.page(template, 400, title="That didn't work", text=str(exc))
            except llm.ModelError as exc:
                return self.page(template, 503, title="The model couldn't be reached",
                                 text=f"{exc} You can also pick another model in Settings.")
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
        """One box. Empty, it shows the projects; otherwise what matches."""
        q = request.query_params.get("q", "").strip()
        return self.page("_view.html" if _fragment(request) else "home.html", **self._view(conn, q))

    def _view(self, conn, q: str) -> dict:
        if q:
            hits, note = self._search(conn, q)
            return dict(q=q, hits=hits, note=note)
        return dict(q="", projects=self._projects(conn), candidates=projects.candidates(conn),
                    empty=conn.execute("SELECT 1 FROM items LIMIT 1").fetchone() is None)

    def _projects(self, conn) -> list[dict]:
        return [dict(r) for r in conn.execute(
            f"""SELECT p.name, p.description,
                       max(coalesce(m.ts, v.source_updated_at, i.created_at)) AS last_active
                FROM projects p
                LEFT JOIN segment_projects sp ON sp.project_id = p.id AND sp.status IN {projects.ACTIVE}
                LEFT JOIN segments s ON s.id = sp.segment_id
                LEFT JOIN items i ON i.id = s.item_id
                LEFT JOIN versions v ON v.id = i.current_version_id
                LEFT JOIN messages m ON m.version_id = s.version_id AND m.seq = s.last_unit
                WHERE p.status = 'active'
                GROUP BY p.id ORDER BY last_active IS NULL, last_active DESC, p.name COLLATE NOCASE""")]

    def _search(self, conn, q: str) -> tuple[list[Hit], str]:
        if self.embedder is not None:
            try:
                with self.embed_lock:
                    return search_mod.search(conn, q, embedder=self.embedder, limit=20), ""
            except (sqlite3.Error, RuntimeError, OSError):
                pass
        note = "" if self.embedder is None else "Showing exact words only; search by meaning isn't available right now."
        return search_mod.search(conn, q, limit=20), note

    def item(self, request, conn):
        item_id = request.path_params["item_id"]
        version = request.query_params.get("v")
        data = library.get_item(conn, item_id, _int(version, 0) or None)
        topics = {r["first_unit"]: r["topic"] for r in conn.execute(
            "SELECT first_unit, topic FROM segments WHERE version_id = ?", (data["version"]["id"],))}
        cited = {r["part"] for r in conn.execute(
            "SELECT DISTINCT part FROM citations WHERE version_id = ? AND stale = 0", (data["version"]["id"],))}
        return self.page("item.html", data=data, topics=topics, cited=cited,
                         mark=_int(request.query_params.get("m"), -1))

    def note(self, request, conn, form):
        claim_id = request.path_params["claim_id"]
        before = notes.one(conn, claim_id)
        with conn:
            notes.act(conn, claim_id, str(form.get("action", "")), text=str(form.get("text") or ""),
                      was=str(form.get("was") or ""), link_id=_int(form.get("link"), 0))
        if _fragment(request):
            return self.page("_note.html", n=notes.one(conn, claim_id), was=before["was"], here=_next(form))
        return RedirectResponse(_next(form), 303)

    def segment_decide(self, request, conn, form):
        segment_id = request.path_params["segment_id"]
        project = str(form.get("project", ""))
        with conn:
            if form.get("action") == "move":
                projects.move_segment(conn, segment_id, project or None)
            else:
                projects.decide(conn, segment_id, project, accept=form.get("action") == "accept")
        return RedirectResponse(_next(form), 303)

    def project_add(self, request, conn, form):
        with conn:
            projects.create(conn, str(form.get("name", "")), str(form.get("description", "")))
        return RedirectResponse(f"/projects/{quote(' '.join(str(form.get('name', '')).split()), safe='')}", 303)

    def candidate(self, request, conn, form):
        name = str(form.get("name", ""))
        with conn:
            if form.get("action") == "dismiss":
                projects.dismiss_candidate(conn, name)
                return RedirectResponse("/", 303)
            target, _ = projects.accept_candidate(conn, name, as_name=str(form.get("as") or "").strip() or None,
                                                  description=str(form.get("description", "")))
        return RedirectResponse(f"/projects/{quote(target, safe='')}", 303)

    def project(self, request, conn):
        project = projects.get(conn, request.path_params["name"])
        found = notes.of_project(conn, project["id"])
        by_type = {t: [n for n in found if n["type"] == t] for t, _ in SECTIONS}
        maybe = conn.execute(
            """SELECT s.id, s.topic, s.summary, s.item_id, s.first_unit FROM segment_projects sp
               JOIN segments s ON s.id = sp.segment_id
               WHERE sp.project_id = ? AND sp.status = 'suggested' ORDER BY s.id DESC LIMIT 5""",
            (project["id"],)).fetchall()
        return self.page("project.html", project=project, brief=briefs.build(conn, project["name"], sessions=3),
                         main=[("Decisions", by_type["decision"]), ("Open questions", by_type["open_question"])],
                         more=[(title, by_type[t]) for t, title in MORE if by_type[t]], show_first=SHOW_FIRST,
                         any_left_out=any(not n["shared"] for n in found), maybe=maybe)

    # ------------------------------------------------------------ questions

    def ask(self, request, conn, form):
        """Answer what is in the box. Only ever on request: this can send excerpts to a model."""
        question = str(form.get("q", "")).strip()
        if not question:
            raise ValueError("Type a question first.")
        settings = config.load()
        model = settings.models.for_task("answers")
        with self.embed_lock:
            sources, enough = answers.retrieve(conn, question, embedder=self.embedder,
                                               max_meaning_distance=settings.search.max_meaning_distance)
        ctx: dict = {"q": question, "assistant": False}
        if not enough:
            ctx["answer"] = answers.Answer(question, "not_found")
        elif llm.provider(model) == "assistant":
            ctx["assistant"] = True
        else:
            try:
                client = llm.client_for(model, settings.models.local_url)
                ctx["answer"] = answers.answer(question, sources, client, model)
            except llm.NoCredentials:  # no key: Claude can still answer, through the User's subscription
                ctx.update(assistant=True, no_key=True)
        if _fragment(request):
            return self.page("_answer.html", **ctx)
        return self.page("home.html", **{**self._view(conn, question), **ctx, "answered": True})

    # ------------------------------------------------------------ settings, backups, export

    def settings_page(self, request, conn, saved: str = ""):
        m = config.load().models
        db_file = backup.db_file(conn)
        found = backup.listing(db_file) if db_file else []
        total = conn.execute("SELECT count(*) FROM items WHERE status = 'active'").fetchone()[0]
        return self.page("settings.html", default=m.default, choices=llm.choices(m.local_url), saved=saved,
                         rows=[(task, about, getattr(m, task)) for task, about in config.TASKS.items()],
                         last_backup=found[0].made if found else None, about_you=notes.about_you(conn),
                         total=total, unread=len({w.item_id for w in extract.plan(conn)}))

    def settings_models(self, request, conn, form):
        for key in ("default", *config.TASKS):
            if key not in form:
                continue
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

    def pack_md(self, request, conn):
        project = projects.get(conn, request.path_params["name"])
        filename = "".join(c if c.isalnum() else "-" for c in project["name"]).strip("-") or "project"
        return Response(packs.build(conn, project["name"]), media_type="text/markdown; charset=utf-8",
                        headers={"content-disposition": f'attachment; filename="{filename}-context.md"'})

    def capture(self, request, conn, form):
        text = str(form.get("text", "")).strip()
        url = str(form.get("url", "")).strip()
        if not url and text.startswith(("http://", "https://")) and len(text.split()) == 1:
            url, text = text, ""  # a bare link typed into the box
        with conn:
            if url:
                if not url.startswith(("http://", "https://")):
                    raise ValueError("A link must start with http:// or https://")
                item_id = library.capture_link(conn, url, note=text)
            elif text:
                item_id = library.capture_text(conn, text)
            else:
                raise ValueError("Write something to save first.")
        return RedirectResponse(f"/items/{item_id}", 303)


def create_app(connect: Callable[[], sqlite3.Connection], *, token: str, hosts: set[str],
               embedder=None) -> Starlette:
    a = App(connect, embedder)
    routes = [
        Route("/", a.run(a.home)),
        Route("/items/{item_id:int}", a.run(a.item)),
        Route("/notes/{claim_id:int}", a.run_form(a.note), methods=["POST"]),
        Route("/segments/{segment_id:int}/decide", a.run_form(a.segment_decide), methods=["POST"]),
        Route("/projects", a.run_form(a.project_add), methods=["POST"]),
        Route("/candidates", a.run_form(a.candidate), methods=["POST"]),
        Route("/projects/{name:path}/pack.md", a.run(a.pack_md)),
        Route("/projects/{name:path}", a.run(a.project)),
        Route("/capture", a.run_form(a.capture), methods=["POST"]),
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
