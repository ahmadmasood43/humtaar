import re

import pytest
from starlette.testclient import TestClient

from fake_claude import DEMO_SCRIPTS, FakeClaude
from humtaar import claims, db, extract, library, projects, web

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
    r = client.post(f"/claims/{k['id']}/review", data={"action": "reject"},
                    headers={"origin": "https://evil.example"})
    assert r.status_code == 403
    for headers in ({"origin": "null"}, {"sec-fetch-site": "cross-site"}, {"sec-fetch-site": "same-site"}):
        r = client.post(f"/claims/{k['id']}/review", data={"action": "reject"}, headers=headers)
        assert r.status_code == 403, headers
    assert claims.get(library_conn, k["id"])["claim"]["status"] == "unreviewed"


def test_plain_form_posts_from_our_own_pages_are_accepted(client, library_conn):
    """What a browser sends for an ordinary form submit (no script) on these pages."""
    k = by_text(library_conn, "Trailhead drops Postgres.")
    r = client.post(f"/claims/{k['id']}/review", data={"action": "confirm", "next": "/review"},
                    headers={"origin": BASE, "sec-fetch-site": "same-origin"}, follow_redirects=False)
    assert r.status_code == 303
    assert claims.get(library_conn, k["id"])["claim"]["status"] == "confirmed"


def test_security_headers(client):
    r = client.get("/")
    assert "default-src 'self'" in r.headers["content-security-policy"]
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
    # Other sites get no referrer; our own form posts keep a real Origin header.
    assert r.headers["referrer-policy"] == "same-origin"
    assert r.headers["cache-control"] == "no-store"


# ---------------------------------------------------------------- pages


def test_home_shows_projects_and_what_is_waiting(client):
    page = client.get("/").text
    assert "Trailhead" in page and "Hiking trail finder" in page
    assert "built-in method" not in page and re.search(r"\d+ claims from \d+ items?<", page)
    assert "built-in method" not in client.get("/projects").text
    assert "need your judgement" in page or "needs your judgement" in page


def test_search_page_and_fragment(client):
    page = client.get("/search", params={"q": "Postgres"})
    assert page.status_code == 200 and "<html" in page.text
    assert "Trailhead: simplify storage" in page.text
    fragment = client.get("/search", params={"q": "Postgres"}, headers=HX).text
    assert "<html" not in fragment and "Trailhead: simplify storage" in fragment
    assert "Nothing found" in client.get("/search", params={"q": "zzzqqq"}).text


def test_search_filters_by_source(client):
    page = client.get("/search", params={"q": "Postgres", "source": "chatgpt"}).text
    assert "Trailhead: simplify storage" not in page, "that chat came from Claude"


def test_item_page_anchors_each_message_and_marks_cited_ones(client, library_conn):
    k = by_text(library_conn, "Trailhead drops Postgres.")
    cite = claims.get(library_conn, k["id"])["citations"][0]
    page = client.get(f"/items/{cite['item_id']}", params={"m": cite["part"]}).text
    assert f'id="m{cite["part"]}"' in page
    assert "marked" in page and "cited" in page


def test_claim_page_links_to_the_cited_message(client, library_conn):
    k = by_text(library_conn, "Trailhead drops Postgres.")
    cite = claims.get(library_conn, k["id"])["citations"][0]
    page = client.get(f"/claims/{k['id']}").text
    assert f'/items/{cite["item_id"]}?m={cite["part"]}#m{cite["part"]}' in page
    assert "I&#39;ve decided to drop Postgres" in page or "I've decided to drop Postgres" in page


def test_unknown_things_give_a_readable_404(client):
    r = client.get("/claims/9999")
    assert r.status_code == 404 and "No claim c9999" in r.text
    assert client.get("/projects/Nope").status_code == 404


# ---------------------------------------------------------------- review


def test_confirm_in_place_returns_the_updated_row(client, library_conn):
    k = by_text(library_conn, "Trailhead drops Postgres.")
    r = client.post(f"/claims/{k['id']}/review", data={"action": "confirm", "next": "/review"}, headers=HX)
    assert r.status_code == 200 and "<html" not in r.text
    assert f'id="c{k["id"]}"' in r.text and "st-confirmed" in r.text and "Undo" in r.text
    assert claims.get(library_conn, k["id"])["claim"]["status"] == "confirmed"


def test_plain_form_post_redirects_back_but_only_within_the_site(client, library_conn):
    k = by_text(library_conn, "Trailhead drops Postgres.")
    r = client.post(f"/claims/{k['id']}/review", data={"action": "reject", "next": "/review"},
                    follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/review"
    r = client.post(f"/claims/{k['id']}/review", data={"action": "reset", "next": "//evil.example/"},
                    follow_redirects=False)
    assert r.headers["location"] == f"/claims/{k['id']}"


def test_edit_and_bad_action(client, library_conn):
    k = by_text(library_conn, "Demo for Bilal by 2026-11-30.")
    r = client.post(f"/claims/{k['id']}/review",
                    data={"action": "edit", "text": "Demo for Bilal on 30 November."}, headers=HX)
    assert "Demo for Bilal on 30 November." in r.text and "st-edited" in r.text
    r = client.post(f"/claims/{k['id']}/review", data={"action": "edit", "text": "  "}, headers=HX)
    assert r.status_code == 400
    assert client.post(f"/claims/{k['id']}/review", data={"action": "explode"}).status_code == 400


def test_review_page_lists_the_inbox(client, library_conn):
    entries, total = claims.inbox(library_conn, limit=50)
    page = client.get("/review").text
    assert total > 0
    assert f'id="{entries[0].ref}"' in page
    assert entries[0].reason in page


# ---------------------------------------------------------------- projects and packs


def test_project_page_groups_claims_and_shows_recent_work(client):
    page = client.get("/projects/Trailhead").text
    assert "<h2>Decisions" in page
    assert "Trailhead drops Postgres." in page
    assert "Where you left off" in page


def test_project_names_with_odd_characters_round_trip(client, library_conn):
    with library_conn:
        projects.create(library_conn, "Master's thesis / v2")
    page = client.get("/projects").text
    assert "/projects/Master%27s%20thesis%20%2F%20v2" in page
    assert client.get("/projects/Master%27s%20thesis%20%2F%20v2").status_code == 200


def test_pack_page_and_download(client):
    page = client.get("/projects/Trailhead/pack", params={"budget": 2000}).text
    assert "# Trailhead: context" in page and 'value="2000" selected' in page
    r = client.get("/projects/Trailhead/pack.md", params={"reviewed": "1"})
    assert r.headers["content-type"].startswith("text/markdown")
    assert 'filename="Trailhead-context.md"' in r.headers["content-disposition"]
    assert r.text.startswith("# Trailhead: context") and "(unreviewed)" not in r.text


def test_create_project_and_duplicate(client):
    r = client.post("/projects", data={"name": "  New   thing ", "description": "x"}, follow_redirects=False)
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
    assert client.post("/capture", data={"url": "javascript:alert(1)"}).status_code == 400
    assert client.post("/capture", data={}).status_code == 400
