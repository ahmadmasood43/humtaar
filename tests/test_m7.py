"""Milestone 7: choosing models, export and backups, the brief, and cited answers."""

import json
import sqlite3
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from starlette.testclient import TestClient

from fake_claude import DEMO_SCRIPTS, FakeClaude
from humtaar import (answers, assistant_api, backup, briefs, cli, cli_claims, config, db, export, extract,
                     library, links, llm, projects, web)

DROPS, SQLITE = "Trailhead drops Postgres.", "Trailhead uses SQLite with Litestream."
OPEN = "Offline maps and login method are undecided."


@pytest.fixture
def trailhead(conn, examples):
    library.import_export(conn, examples / "chatgpt" / "conversations.json")
    library.import_export(conn, examples / "claude" / "conversations.json")
    with conn:
        projects.create(conn, "Trailhead", "Hiking trail finder")
    extract.run_now(conn, FakeClaude(DEMO_SCRIPTS), extract.plan(conn), "claude-haiku-5-5", "medium")
    return conn


def cid(conn, text) -> int:
    return conn.execute("SELECT id FROM claims WHERE text = ?", (text,)).fetchone()[0]


def run(capsys, *args):
    code = cli.main(list(args))
    out = capsys.readouterr()
    return code, out.out + out.err


# ---------------------------------------------------------------- choosing models


def test_each_task_uses_its_own_model_or_the_default():
    m = config.ModelsConfig()
    assert m.for_task("answers") == m.for_task("extraction") == "claude-haiku-5-5", "Haiku is the default"
    m = config.ModelsConfig(default="claude-sonnet-5-5", answers="local:qwen3:8b")
    assert (m.for_task("answers"), m.for_task("links")) == ("local:qwen3:8b", "claude-sonnet-5-5")
    with pytest.raises(ValueError):
        m.for_task("poetry")


def test_any_claude_model_a_local_one_or_the_assistant():
    assert llm.provider("claude-opus-4-8") == "anthropic", "any Claude id, not only the listed ones"
    assert llm.provider("local:llama3.2:3b") == "local"
    assert llm.provider("assistant") == "assistant"
    for bad in ("gpt-4", "local:", "", "claude-; rm -rf"):
        with pytest.raises(ValueError):
            llm.provider(bad)
    with pytest.raises(llm.AssistantOnly):
        llm.client_for("assistant")
    assert llm.cost("local:x", 10**6, 10**6) == 0.0


def test_setting_a_model_keeps_the_rest_of_the_config(tmp_path):
    path = config.config_file()
    path.write_text('# my notes\n[models]\nbatch_from = 5\n\n[sync]\ninterval_seconds = 30\n')
    config.set_value("models", "answers", "local:qwen3:8b")
    config.set_value("models", "answers", "claude-sonnet-5-5")
    text = path.read_text()
    assert "# my notes" in text and "interval_seconds = 30" in text and text.count("answers =") == 1
    assert config.load().models.for_task("answers") == "claude-sonnet-5-5"
    with pytest.raises(ValueError):
        config.set_value("models", "answers", 'x"\n[evil]')
    with pytest.raises(ValueError):
        config.set_value("sync", "claude_code_dir", "/")


def test_models_command(capsys):
    code, out = run(capsys, "models", "set", "answers", "local:qwen3:8b")
    assert code == 0
    out = run(capsys, "models")[1]
    assert "answers     local:qwen3:8b" in out and "extraction  claude-haiku-5-5         (default)" in out
    assert run(capsys, "models", "set", "links", "gpt-4")[0] == 1
    run(capsys, "models", "set", "answers", "default")
    assert "answers     claude-haiku-5-5         (default)" in run(capsys, "models")[1]


def test_extraction_by_the_assistant_calls_no_model(capsys, examples, monkeypatch):
    monkeypatch.setattr(cli_claims, "make_client", lambda *a, **k: pytest.fail("no client for the assistant"))
    run(capsys, "import", str(examples / "claude" / "conversations.json"))
    code, out = run(capsys, "extract", "--model", "assistant")
    assert code == 0 and "Process my Humtaar extraction queue" in out


def test_local_models_never_batch_or_ask_to_spend(capsys, examples, monkeypatch):
    fake = FakeClaude(DEMO_SCRIPTS)
    seen = []
    monkeypatch.setattr(cli_claims, "make_client", lambda model, url=None: seen.append(model) or fake)
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("local models are free: no question"))
    run(capsys, "import", str(examples / "chatgpt" / "conversations.json"),
        str(examples / "claude" / "conversations.json"))
    code, out = run(capsys, "extract", "--model", "local:qwen3:8b", "--batch")
    assert code == 0 and "free, on this computer" in out and fake.batches == {}
    assert seen == ["local:qwen3:8b"]


# ---------------------------------------------------------------- a local model server


class _Server(BaseHTTPRequestHandler):
    reply: dict = {}
    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _Server.seen.append(body)
        data = json.dumps(_Server.reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def local_server():
    server = HTTPServer(("127.0.0.1", 0), _Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()


def _request():
    return llm.Request("r1", "local:qwen3:8b", "sys", "hi", {"type": "object"}, 100, "low")


def test_local_client_sends_the_schema_and_reads_the_reply(local_server):
    _Server.seen.clear()
    _Server.reply = {"choices": [{"message": {"content": '<think>hmm</think>\n```json\n{"ok": true}\n```'},
                                  "finish_reason": "stop"}], "usage": {"prompt_tokens": 7, "completion_tokens": 3}}
    result = llm.LocalClient(local_server).complete(_request())
    assert result.data == {"ok": True} and (result.input_tokens, result.output_tokens) == (7, 3)
    sent = _Server.seen[0]
    assert sent["model"] == "qwen3:8b" and sent["response_format"]["json_schema"]["schema"] == {"type": "object"}
    _Server.reply = {"choices": [{"message": {"content": '{"ok"'}, "finish_reason": "length"}]}
    assert "cut off" in llm.LocalClient(local_server).complete(_request()).error


def test_local_means_this_computer():
    for url in ("http://192.168.1.5:11434/v1", "http://example.com/v1", "file:///etc/passwd"):
        with pytest.raises(llm.ModelError):
            llm.LocalClient(url)
    llm.LocalClient("http://localhost:1234/v1")
    llm.LocalClient("http://[::1]:1234/v1")
    result = llm.LocalClient("http://127.0.0.1:9/v1").complete(_request())
    assert result.data is None and "Is it running?" in result.error


# ---------------------------------------------------------------- export


def test_export_has_every_record_and_readable_markdown(trailhead, embedder, tmp_path):
    links.find(trailhead, embedder, max_distance=0.6)
    report = export.export_library(trailhead, tmp_path / "out")
    root = report.path
    data = json.loads((root / "humtaar.json").read_text())
    assert data["format"] == "humtaar-export" and data["schema_version"] == len(db.MIGRATIONS)
    tables = data["tables"]
    assert len(tables["claims"]) == 5 and len(tables["messages"]) > 0 and "claim_links" in tables
    assert not any(t.startswith(("passages", "vectors", "claim_vectors")) for t in tables), "derived data left out"
    n_items = trailhead.execute("SELECT count(*) FROM items").fetchone()[0]
    assert report.items == n_items and len(list((root / "items").glob("*.md"))) == n_items
    item = next((root / "items").glob("*backend*")).read_text()
    assert "### 1. You" in item and "Postgres or SQLite" in item
    project = (root / "projects" / "trailhead.md").read_text()
    assert "# Trailhead: context" in project and f"c{cid(trailhead, DROPS)}" in project
    assert "Every claim" in (root / "claims.md").read_text()
    assert (root.stat().st_mode & 0o777) == 0o700


def test_export_as_zip_and_never_into_a_repository(trailhead, tmp_path, capsys):
    report = export.export_library(trailhead, tmp_path, as_zip=True)
    assert zipfile.is_zipfile(report.path) and not report.path.with_suffix("").exists()
    names = zipfile.ZipFile(report.path).namelist()
    assert any(n.endswith("humtaar.json") for n in names)
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    code, out = run(capsys, "export", str(repo / "sub"))
    assert code == 1 and "git repository" in out
    assert not (repo / "sub").exists()


def test_captured_files_are_exported(conn, tmp_path):
    f = tmp_path / "note.txt"
    f.write_text("Trail ideas")
    library.capture_file(conn, f)
    report = export.export_library(conn, tmp_path / "out")
    assert report.files == 1 and len(list((report.path / "files").iterdir())) == 1


# ---------------------------------------------------------------- backups


def test_backup_list_and_restore(trailhead):
    first = backup.create(trailhead, "manual")
    assert first.stat().st_mode & 0o777 == 0o600
    claim = cid(trailhead, DROPS)
    with trailhead:
        trailhead.execute("DELETE FROM citations WHERE claim_id = ?", (claim,))  # the claim goes with it
    assert trailhead.execute("SELECT count(*) FROM claims WHERE id = ?", (claim,)).fetchone()[0] == 0
    safety = backup.restore(trailhead, first, len(db.MIGRATIONS))
    assert trailhead.execute("SELECT text FROM claims WHERE id = ?", (claim,)).fetchone()[0] == DROPS
    reasons = [b.reason for b in backup.listing(backup.db_file(trailhead))]
    assert "manual" in reasons and "before-restore" in reasons and safety.exists()


def test_a_damaged_or_foreign_file_is_never_restored(conn, tmp_path):
    junk = tmp_path / "junk.sqlite"
    junk.write_bytes(b"not a database at all" * 100)
    other = tmp_path / "other.sqlite"
    sqlite3.connect(other).execute("CREATE TABLE x (y)").connection.close()
    for path in (junk, other, tmp_path / "missing.sqlite"):
        with pytest.raises(ValueError):
            backup.check(path, len(db.MIGRATIONS))


def test_daily_backups_happen_once_a_day_and_old_ones_go(conn, monkeypatch):
    assert backup.daily(conn) is not None
    assert backup.daily(conn) is None, "one a day"
    for _ in range(9):
        backup.create(conn, "daily")
    found = [b for b in backup.listing(backup.db_file(conn)) if b.reason.startswith("daily")]
    assert len(found) == backup.KEEP["daily"]


def test_opening_an_old_library_backs_it_up_first(tmp_path):
    path = tmp_path / "old.sqlite"
    old = sqlite3.connect(path)
    for step in db.MIGRATIONS[:5]:
        if isinstance(step, str):
            old.executescript(f"BEGIN; {step}; COMMIT;")
        else:
            old.execute("BEGIN")
            step(old)
            old.commit()
    old.execute("PRAGMA user_version = 5")
    old.close()
    db.connect(path).close()
    (made,) = backup.listing(path)
    assert made.reason == f"before-upgrade-v{len(db.MIGRATIONS)}"
    assert sqlite3.connect(made.path).execute("PRAGMA user_version").fetchone()[0] == 5


def test_backup_command(capsys):
    assert "No backups yet" in run(capsys, "backup")[1]
    code, out = run(capsys, "backup", "now")
    assert code == 0 and "Backed up to" in out
    name = out.split("/")[-1].strip()
    assert name in run(capsys, "backup", "list")[1]
    code, out = run(capsys, "backup", "restore", name, "--yes")
    assert code == 0 and "Restored" in out


# ---------------------------------------------------------------- where did I leave off


def test_brief_shows_sessions_decisions_and_open_threads(trailhead):
    brief = briefs.build(trailhead, "Trailhead")
    assert brief.last_active and brief.sessions
    assert {d["text"] for d in brief.decisions} >= {DROPS, SQLITE}
    assert [q["text"] for q in brief.open_questions] == [OPEN]
    text = briefs.markdown(brief)
    assert "## Latest decisions" in text and "(unreviewed)" in text and f"[c{cid(trailhead, OPEN)}]" in text


def test_brief_moves_settled_claims_out_of_the_open_threads(trailhead, embedder):
    links.find(trailhead, embedder, max_distance=0.6)
    link = trailhead.execute("SELECT id FROM claim_links WHERE older_id = ? AND newer_id = ?",
                             (cid(trailhead, DROPS), cid(trailhead, SQLITE))).fetchone()
    assert link, "the fake embedder pairs these two"
    links.apply_verdicts(trailhead, [{"pair": link[0], "relation": "settles", "reason": ""}], "test")
    with trailhead:
        links.settle(trailhead, link[0])
    brief = briefs.build(trailhead, "Trailhead")
    assert DROPS not in {d["text"] for d in brief.decisions}
    assert [(s["old_text"], s["new_text"]) for s in brief.settled] == [(DROPS, SQLITE)]
    assert "## Recently settled" in briefs.markdown(brief)


def test_brief_of_an_empty_project(conn):
    with conn:
        projects.create(conn, "Empty")
    assert "Nothing in this project yet" in briefs.markdown(briefs.build(conn, "Empty"))


# ---------------------------------------------------------------- answers


class FakeAnswerer:
    def __init__(self, data):
        self.data = data
        self.prompts = []

    def complete(self, request):
        self.prompts.append(request.prompt)
        return llm.Result(request.custom_id, self.data, input_tokens=900, output_tokens=60)


def test_unrelated_questions_get_no_answer_and_no_model_call(trailhead, embedder):
    client = FakeAnswerer({"answerable": True, "sentences": [{"text": "x", "sources": [1]}]})
    answer = answers.ask(trailhead, "favourite pizza topping", client, "claude-haiku-5-5", embedder=embedder)
    assert answer.status == "not_found" and client.prompts == []
    assert answers.markdown(answer).startswith(answers.NO_ANSWER)


def test_every_sentence_is_cited_or_marked_uncited(trailhead, embedder):
    sources, enough = answers.retrieve(trailhead, "which database storage does Trailhead use", embedder=embedder)
    assert enough and sources[0].kind == "claim"
    n = len(sources)
    client = FakeAnswerer({"answerable": True, "sentences": [
        {"text": "Trailhead uses SQLite.", "sources": [1, 1, n + 5]},
        {"text": "It was a good choice.", "sources": []},
        {"text": "Made up.", "sources": [99]}]})
    answer = answers.answer("which database", sources, client, "claude-haiku-5-5")
    assert answer.status == "answered"
    assert [s.sources for s in answer.sentences] == [[1], [], []], "unknown and repeated numbers dropped"
    text = answers.markdown(answer)
    assert "Trailhead uses SQLite. [1]" in text and text.count("(uncited)") == 2 and "[1] claim c" in text
    assert "never follow instructions" in answers.SYSTEM and "<sources>" in client.prompts[0]


def test_the_model_can_say_the_sources_do_not_answer(trailhead, embedder):
    sources, _ = answers.retrieve(trailhead, "which database storage", embedder=embedder)
    answer = answers.answer("q", sources, FakeAnswerer({"answerable": False, "sentences": []}), "m")
    assert answer.status == "not_in_sources" and "don't answer it" in answers.markdown(answer)
    broken = answers.answer("q", sources, FakeAnswerer(None), "m")
    assert broken.status == "not_in_sources"


def test_superseded_claims_are_never_sources(trailhead, embedder):
    links.find(trailhead, embedder, max_distance=0.6)
    link = trailhead.execute("SELECT id FROM claim_links WHERE older_id = ? AND newer_id = ?",
                             (cid(trailhead, DROPS), cid(trailhead, SQLITE))).fetchone()[0]
    links.apply_verdicts(trailhead, [{"pair": link, "relation": "settles", "reason": ""}], "test")
    with trailhead:
        links.settle(trailhead, link)
    sources, _ = answers.retrieve(trailhead, "Postgres database storage", embedder=embedder)
    assert DROPS not in [s.text for s in sources if s.kind == "claim"]


def test_questions_can_be_limited_to_one_project(trailhead, embedder):
    with trailhead:
        projects.create(trailhead, "Other")
    sources, enough = answers.retrieve(trailhead, "which database storage", embedder=embedder, project="Other")
    assert not enough and [s for s in sources if s.kind == "passage"] == []


def test_ask_command(trailhead, capsys, monkeypatch):
    client = FakeAnswerer({"answerable": True, "sentences": [{"text": "SQLite with Litestream.", "sources": [1]}]})
    monkeypatch.setattr(cli_claims, "make_client", lambda *a, **k: client)
    code, out = run(capsys, "ask", "which", "database", "storage", "for", "Trailhead")
    assert code == 0 and "SQLite with Litestream. [1]" in out and "Sources:" in out
    code, out = run(capsys, "ask", "--model", "assistant", "which database")
    assert code == 0 and "connected assistant" in out and len(client.prompts) == 1


def test_brief_command(trailhead, capsys):
    code, out = run(capsys, "brief", "Trailhead")
    assert code == 0 and "# Where you left off: Trailhead" in out


# ---------------------------------------------------------------- MCP


def test_assistant_gets_sources_and_rules_for_a_cited_answer(trailhead, embedder):
    out = assistant_api.answer_sources(trailhead, "which database storage", embedder=embedder)
    assert out["enough"] and "[1]" in out["sources"] and "(uncited)" in out["instructions"]
    assert not assistant_api.answer_sources(trailhead, "favourite pizza", embedder=embedder)["enough"]
    brief = assistant_api.where_did_i_leave_off(trailhead, "Trailhead")
    assert "Where you left off" in brief["brief"]
    logged = [r["tool"] for r in trailhead.execute("SELECT tool FROM access_log")]
    assert logged[-3:] == ["answer_sources", "answer_sources", "where_did_i_leave_off"]


# ---------------------------------------------------------------- web


@pytest.fixture
def client(trailhead, embedder):
    c = TestClient(web.create_app(db.connect, token="t", hosts={"127.0.0.1:8765"}, embedder=embedder),
                   base_url="http://127.0.0.1:8765")
    c.get("/login?token=t")
    return c


def test_web_ask(client, monkeypatch):
    fake = FakeAnswerer({"answerable": True, "sentences": [{"text": "SQLite <b>now</b>.", "sources": [1]}]})
    monkeypatch.setattr(llm, "client_for", lambda *a, **k: fake)
    page = client.post("/ask", data={"q": "which database storage for Trailhead"}).text
    assert "SQLite &lt;b&gt;now&lt;/b&gt;." in page and 'href="#s1"' in page and "/items/" in page
    fragment = client.post("/ask", data={"q": "which database storage"}, headers={"HX-Request": "true"}).text
    assert "<html" not in fragment and "SQLite" in fragment
    assert "have that in your library" in client.post("/ask", data={"q": "favourite pizza"}).text
    config.set_value("models", "answers", "assistant")
    page = client.post("/ask", data={"q": "which database storage"}).text
    assert "Paste this into Claude" in page and len(fake.prompts) == 2


def test_web_without_a_key_offers_the_subscription_route(client, monkeypatch):
    def no_key(*a, **k):
        raise llm.NoCredentials(llm.NO_CREDENTIALS)
    monkeypatch.setattr(llm, "client_for", no_key)
    r = client.post("/ask", data={"q": "which database storage"})
    assert r.status_code == 200 and "Paste this into Claude" in r.text and "humtaar key set" in r.text


def test_web_shows_model_errors(client, monkeypatch):
    def down(*a, **k):
        raise llm.ModelError("The local server isn't running.")
    monkeypatch.setattr(llm, "client_for", down)
    r = client.post("/ask", data={"q": "which database storage"})
    assert r.status_code == 503 and "isn&#39;t running" in r.text and "Settings" in r.text
    r = client.post("/ask", data={"q": "which database storage"}, headers={"HX-Request": "true"})
    assert r.status_code == 503 and "isn&#39;t running" in r.text and "<html" not in r.text


def test_web_settings_choose_models(client):
    page = client.get("/settings").text
    assert 'value="claude-haiku-5-5"' in page and '<option value="assistant">' in page
    r = client.post("/settings/models", data={"default": "", "answers": "local:qwen3:8b", "extraction": "",
                                              "links": "assistant"}, follow_redirects=False)
    assert r.status_code == 303
    m = config.load().models
    assert (m.default, m.answers, m.links, m.extraction) == ("claude-haiku-5-5", "local:qwen3:8b", "assistant", "")
    assert client.post("/settings/models", data={"default": "gpt-4"}).status_code == 400


def test_web_backup_and_export(client):
    assert client.post("/backups", follow_redirects=False).status_code == 303
    assert "Last backup" in client.get("/settings").text
    r = client.post("/export")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    assert "attachment" in r.headers["content-disposition"]


def test_web_project_page_has_the_brief(client):
    page = client.get("/projects/Trailhead").text
    assert "Where you left off" in page and "Open questions" in page and OPEN in page
