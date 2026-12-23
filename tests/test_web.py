import re
import socket

import pytest
from starlette.testclient import TestClient

from fake_claude import DEMO_SCRIPTS, FakeClaude
from humtaar import claims, cli, db, extract, library, projects, web

TOKEN = "test-token"
BASE = "http://127.0.0.1:8765"
HX = {"HX-Request": "true"}


@pytest.fixture
def library_conn(conn, examples):
    library.import_export(conn, examples / "chatgpt" / "conversations.json")
    library.import_export(conn, examples / "claude" / "conversations.json")
    with conn:
        projects.create(conn, "Trailhead", "Hiking trail finder")
    extract.run_now(conn, FakeClaude(DEMO_SCRIPTS), extract.plan(conn), "claude-haiku-5-5", "medium")
    return conn


def make_client(embedder=None) -> TestClient:
    app = web.create_app(db.connect, token=TOKEN, hosts={"127.0.0.1:8765", "localhost:8765"},
                         embedder=embedder)
    return TestClient(app, base_url=BASE)


@pytest.fixture
def client(library_conn, embedder) -> TestClient:
    c = make_client(embedder)
    c.get(f"/login?token={TOKEN}", follow_redirects=False)
    return c


def by_text(conn, text):
    return next(r for r in claims.listing(conn, include_rejected=True, limit=200) if r["text"] == text)


# ---------------------------------------------------------------- the guard


def test_every_page_needs_the_token(library_conn):
    c = make_client()
    assert c.get("/").status_code == 401
    assert c.get("/static/style.css").status_code == 401
    assert c.get("/login?token=wrong").status_code == 401
    r = c.get(f"/login?token={TOKEN}", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"
    cookie = r.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    assert c.get("/").status_code == 200, "the cookie now opens every page"


def test_a_bearer_token_also_works(library_conn):
    c = make_client()
    assert c.get("/", headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 200


def test_other_host_names_are_refused_against_dns_rebinding(client):
    assert client.get("/", headers={"host": "evil.example:8765"}).status_code == 400
    assert client.get("/", headers={"host": "localhost:8765"}).status_code == 200


def test_writes_from_another_site_are_refused(client, library_conn):
    k = by_text(library_conn, "Trailhead drops Postgres.")
    r = client.post(f"/notes/{k['id']}", data={"action": "remove"},
                    headers={"origin": "https://evil.example"})
    assert r.status_code == 403
    for headers in ({"origin": "null"}, {"sec-fetch-site": "cross-site"}, {"sec-fetch-site": "same-site"}):
        r = client.post(f"/notes/{k['id']}", data={"action": "remove"}, headers=headers)
        assert r.status_code == 403, headers
    assert claims.get(library_conn, k["id"])["claim"]["status"] == "unreviewed"


def test_plain_form_posts_from_our_own_pages_are_accepted(client, library_conn):
    """What a browser sends for an ordinary form submit (no script) on these pages."""
    k = by_text(library_conn, "Trailhead drops Postgres.")
    r = client.post(f"/notes/{k['id']}", data={"action": "include", "next": "/projects/Trailhead"},
                    headers={"origin": BASE, "sec-fetch-site": "same-origin"}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/projects/Trailhead"
    assert claims.get(library_conn, k["id"])["claim"]["status"] == "confirmed"


def test_security_headers(client):
    r = client.get("/")
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
    # Other sites get no referrer; our own form posts keep a real Origin header.
    assert r.headers["referrer-policy"] == "same-origin"
    assert r.headers["cache-control"] == "no-store"


# ---------------------------------------------------------------- the box


def test_home_is_one_box_and_the_projects(client):
    page = client.get("/").text
    assert page.count('type="search"') == 1
    assert "/projects/Trailhead" in page and "/projects/Trailhead/pack.md" in page
    for jargon in ("claim", "segment", "unreviewed", "judgement"):
        assert jargon not in page.lower()


def test_the_box_searches_and_updates_in_place(client):
    page = client.get("/", params={"q": "Postgres"}).text
    assert "<html" in page and "Trailhead: simplify storage" in page and "<mark>Postgres</mark>" in page
    fragment = client.get("/", params={"q": "Postgres"}, headers=HX).text
    assert "<html" not in fragment and "Trailhead: simplify storage" in fragment
    assert "Nothing found" in client.get("/", params={"q": "zzzqqq"}).text
    assert "/projects/Trailhead" in client.get("/", params={"q": " "}, headers=HX).text


def test_matched_words_are_marked_without_trusting_the_text(client, library_conn):
    with library_conn:
        library.capture_text(library_conn, "Quokka [draft] <script>alert(1)</script>")
    page = client.get("/", params={"q": "quokka"}).text
    assert "<mark>Quokka</mark> [draft] &lt;script&gt;" in page


def test_searching_never_calls_a_model(client, monkeypatch):
    monkeypatch.setattr("humtaar.llm.client_for", lambda *a, **k: pytest.fail("a search must not use a model"))
    assert client.get("/", params={"q": "what did I decide about Postgres?"}).status_code == 200


def test_an_empty_library_says_how_to_start(conn):
    c = make_client()
    c.get(f"/login?token={TOKEN}")
    assert "Nothing here yet" in c.get("/").text


def test_item_page_anchors_each_message_and_marks_cited_ones(client, library_conn):
    k = by_text(library_conn, "Trailhead drops Postgres.")
    cite = claims.get(library_conn, k["id"])["citations"][0]
    page = client.get(f"/items/{cite['item_id']}", params={"m": cite["part"]}).text
    assert f'id="m{cite["part"]}"' in page
    assert "marked" in page and "cited" in page


def test_unknown_things_give_a_readable_404(client):
    r = client.post("/notes/9999", data={"action": "remove"})
    assert r.status_code == 404 and "no longer exists" in r.text
    assert client.get("/projects/Nope").status_code == 404


# ---------------------------------------------------------------- a project and its notes


def test_project_page_shows_the_essentials_with_sources(client, library_conn):
    page = client.get("/projects/Trailhead").text
    for heading in ("Where you left off", "<h2>Decisions", "Copy context"):
        assert heading in page
    k = by_text(library_conn, "Trailhead drops Postgres.")
    cite = claims.get(library_conn, k["id"])["citations"][0]
    assert k["text"] in page
    assert f'/items/{cite["item_id"]}?m={cite["part"]}#m{cite["part"]}' in page
    assert "I&#39;ve decided to drop Postgres" in page


def test_remove_in_place_and_undo_brings_back_who_vouched(client, library_conn):
    k = by_text(library_conn, "Trailhead drops Postgres.")
    for by in ("user", "assistant"):
        with library_conn:
            claims.review(library_conn, k["id"], "confirm", by=by)
        r = client.post(f"/notes/{k['id']}", data={"action": "remove"}, headers=HX)
        assert "<html" not in r.text and f'id="n{k["id"]}"' in r.text and "Undo" in r.text
        assert k["text"] not in client.get("/projects/Trailhead").text
        was = re.search(r'name="was" value="(\w*)"', r.text).group(1)
        client.post(f"/notes/{k['id']}", data={"action": "undo", "was": was}, headers=HX)
        row = claims.get(library_conn, k["id"])["claim"]
        assert (row["status"], row["reviewed_by"]) == ("confirmed", by)


def test_undo_of_a_note_nobody_vouched_for(client, library_conn):
    k = by_text(library_conn, "Trailhead drops Postgres.")
    r = client.post(f"/notes/{k['id']}", data={"action": "remove"}, headers=HX)
    assert 'name="was" value=""' in r.text
    client.post(f"/notes/{k['id']}", data={"action": "undo", "was": ""}, headers=HX)
    assert claims.get(library_conn, k["id"])["claim"]["status"] == "unreviewed"


def test_what_only_the_ai_said_is_shared_only_once_the_user_includes_it(client, library_conn):
    k = by_text(library_conn, "Trailhead drops Postgres.")
    with library_conn:
        library_conn.execute("UPDATE claims SET asserted_by = 'assistant_unconfirmed' WHERE id = ?", (k["id"],))
        claims.review(library_conn, k["id"], "confirm", by="assistant")
    assert "Only the AI said this." in client.get("/projects/Trailhead").text
    assert k["text"] not in client.get("/projects/Trailhead/pack.md").text
    r = client.post(f"/notes/{k['id']}", data={"action": "include"}, headers=HX)
    assert "Include it" not in r.text
    assert k["text"] in client.get("/projects/Trailhead/pack.md").text


def test_an_ai_report_is_shared_and_says_so(client, library_conn):
    k = by_text(library_conn, "Trailhead drops Postgres.")
    with library_conn:
        library_conn.execute("UPDATE claims SET asserted_by = 'assistant_unconfirmed', type = 'progress' WHERE id = ?",
                             (k["id"],))
    assert "An AI reported this." in client.get("/projects/Trailhead").text
    r = client.post(f"/notes/{k['id']}", data={"action": "include"}, headers=HX)
    assert "An AI reported this." not in r.text and 'class="out"' not in r.text


def test_including_a_note_whose_source_changed(client, library_conn):
    k = by_text(library_conn, "Trailhead drops Postgres.")
    with library_conn:
        library_conn.execute("UPDATE citations SET stale = 1 WHERE claim_id = ?", (k["id"],))
    assert "has changed since" in client.get("/projects/Trailhead").text
    client.post(f"/notes/{k['id']}", data={"action": "include"}, headers=HX)
    assert k["text"] in client.get("/projects/Trailhead/pack.md").text


def test_only_redirects_within_the_site(client, library_conn):
    k = by_text(library_conn, "Trailhead drops Postgres.")
    r = client.post(f"/notes/{k['id']}", data={"action": "remove", "next": "//evil.example/"},
                    follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/"


def test_edit_and_bad_action(client, library_conn):
    k = by_text(library_conn, "Demo for Bilal by 2026-11-30.")
    r = client.post(f"/notes/{k['id']}", data={"action": "edit", "text": "Demo for Bilal on 30 November."}, headers=HX)
    assert "Demo for Bilal on 30 November." in r.text
    r = client.post(f"/notes/{k['id']}", data={"action": "edit", "text": "  "}, headers=HX)
    assert r.status_code == 400 and "<html" not in r.text
    assert client.post(f"/notes/{k['id']}", data={"action": "explode"}).status_code == 400


def test_a_chat_that_may_belong_is_asked_on_the_project_page(client, library_conn):
    seg = library_conn.execute("SELECT segment_id FROM segment_projects LIMIT 1").fetchone()[0]
    with library_conn:
        library_conn.execute("UPDATE segment_projects SET status = 'suggested' WHERE segment_id = ?", (seg,))
    assert "Is this part of it?" in client.get("/projects/Trailhead").text
    r = client.post(f"/segments/{seg}/decide", data={"action": "accept", "project": "Trailhead",
                                                     "next": "/projects/Trailhead"}, follow_redirects=False)
    assert r.status_code == 303
    assert "Is this part of it?" not in client.get("/projects/Trailhead").text


def test_project_names_with_odd_characters_round_trip(client, library_conn):
    with library_conn:
        projects.create(library_conn, "Master's thesis / v2")
    assert "/projects/Master%27s%20thesis%20%2F%20v2" in client.get("/").text
    assert client.get("/projects/Master%27s%20thesis%20%2F%20v2").status_code == 200
    assert client.get("/projects/Master%27s%20thesis%20%2F%20v2/pack.md").status_code == 200


def test_the_context_downloads_when_there_is_no_script(client):
    r = client.get("/projects/Trailhead/pack.md")
    assert r.headers["content-type"].startswith("text/markdown")
    assert 'filename="Trailhead-context.md"' in r.headers["content-disposition"]
    assert r.text.startswith("# Trailhead: context")


def test_create_project_and_duplicate(client):
    r = client.post("/projects", data={"name": "  New   thing "}, follow_redirects=False)
    assert r.headers["location"] == "/projects/New%20thing"
    assert client.post("/projects", data={"name": "new thing"}).status_code == 400


# ---------------------------------------------------------------- capture


def test_capture_text_and_link(client, library_conn):
    r = client.post("/capture", data={"text": "Remember: ship <b>M5</b>"}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"].startswith("/items/")
    page = client.get(r.headers["location"]).text
    assert "&lt;b&gt;M5&lt;/b&gt;" in page, "user text is escaped, never rendered as HTML"
    r = client.post("/capture", data={"url": "https://example.com/a", "text": "why"}, follow_redirects=False)
    assert r.status_code == 303
    assert 'href="https://example.com/a"' in client.get(r.headers["location"]).text
    r = client.post("/capture", data={"text": "https://example.com/b"}, follow_redirects=False)
    assert 'href="https://example.com/b"' in client.get(r.headers["location"]).text, "a bare link typed into the box"
    assert client.post("/capture", data={"url": "javascript:alert(1)"}).status_code == 400
    assert client.post("/capture", data={}).status_code == 400


# ---------------------------------------------------------------- starting up


@pytest.fixture
def started(monkeypatch):
    """Run `humtaar ui` without serving; yields the ports it would have served on."""
    ports = []

    def fake_run(self, sockets=None):
        ports.append(sockets[0].getsockname()[1])
        sockets[0].close()

    monkeypatch.setattr("uvicorn.Server.run", fake_run)
    return ports


@pytest.fixture
def busy_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        yield s.getsockname()[1]


def test_a_busy_default_port_moves_to_a_free_one(monkeypatch, capsys, started, busy_port):
    monkeypatch.setattr(cli, "UI_PORT", busy_port)
    assert cli.main(["ui", "--no-browser"]) == 0
    out = capsys.readouterr().out
    assert busy_port < started[0] < busy_port + 10
    assert f"Using {started[0]} instead" in out
    assert f"http://127.0.0.1:{started[0]}/login" in out


def test_a_busy_chosen_port_is_refused_without_a_link(capsys, started, busy_port):
    assert cli.main(["ui", "--no-browser", "--port", str(busy_port)]) == 1
    out = capsys.readouterr()
    assert "already in use" in out.err and "/login" not in out.out
    assert started == []


def test_humtaar_alone_opens_the_app(monkeypatch, started):
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    monkeypatch.setattr(cli, "UI_PORT", 0)
    assert cli.main([]) == 0
    assert started and "/login?token=" in opened[0]


def test_the_help_is_short_but_every_command_still_works(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert "access-log" not in capsys.readouterr().out
    assert cli.main(["commands"]) == 0
    assert "access-log" in capsys.readouterr().out
    assert cli.main(["access-log"]) == 0


def test_an_impossible_port_is_explained(capsys, started):
    assert cli.main(["ui", "--no-browser", "--port", "70000"]) == 1
    assert "not a valid port" in capsys.readouterr().err


def test_two_running_copies_keep_separate_logins(library_conn):
    a = web.create_app(db.connect, token="a", hosts={"127.0.0.1:8765"})
    b = web.create_app(db.connect, token="b", hosts={"127.0.0.1:8766"})
    first = TestClient(a, base_url="http://127.0.0.1:8765")
    first.get("/login?token=a", follow_redirects=False)
    second = TestClient(b, base_url="http://127.0.0.1:8766", cookies=first.cookies)
    second.get("/login?token=b", follow_redirects=False)
    both = dict(second.cookies)
    assert len(both) == 2
    assert TestClient(a, base_url="http://127.0.0.1:8765", cookies=both).get("/").status_code == 200
    assert TestClient(b, base_url="http://127.0.0.1:8766", cookies=both).get("/").status_code == 200


def test_ctrl_c_stops_quietly(monkeypatch, capsys):
    def interrupted(self, sockets=None):
        sockets[0].close()
        raise KeyboardInterrupt

    monkeypatch.setattr("uvicorn.Server.run", interrupted)
    assert cli.main(["ui", "--no-browser", "--port", "0"]) == 0
    assert "Stopped." in capsys.readouterr().out
