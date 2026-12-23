import re
import sqlite3

import pytest
from starlette.testclient import TestClient

from fake_claude import DEMO_SCRIPTS, FakeClaude
from humtaar import assistant_api as api
from humtaar import claims, cli, db, extract, library, links, llm, packs, projects, web

# The fake embedder is coarse: allow wider pairs than the real model's cutoff.
WIDE = 0.6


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


QUESTION, DROPS, SQLITE = "Postgres or SQLite?", "Trailhead drops Postgres.", "Trailhead uses SQLite with Litestream."


class FakeJudge:
    """Answers link prompts from a table of (older text, newer text) -> relation."""

    def __init__(self, table):
        self.table = table
        self.prompts = []

    def complete(self, request):
        self.prompts.append(request.prompt)
        verdicts = []
        for n, old, new in re.findall(r"\[pair (\d+)\]\nOLDER \([^)]*\): (.*)\nNEWER \([^)]*\): (.*)\n",
                                      request.prompt):
            verdicts.append({"pair": int(n), "relation": self.table.get((old, new), "related"), "reason": "r"})
        return llm.Result(request.custom_id, {"verdicts": verdicts}, input_tokens=500, output_tokens=50)


def judged(conn, embedder, table):
    links.find(conn, embedder, max_distance=WIDE)
    return links.judge_with_model(conn, FakeJudge(table), "claude-haiku-5-5")


def link_between(conn, older, newer) -> int:
    return conn.execute("SELECT id FROM claim_links WHERE older_id = ? AND newer_id = ?",
                        (cid(conn, older), cid(conn, newer))).fetchone()[0]


# ---------------------------------------------------------------- finding


def test_find_pairs_older_with_newer_within_the_same_work(trailhead, embedder):
    report = links.find(trailhead, embedder, max_distance=WIDE)
    assert report.embedded == 5 and report.new_candidates > 0
    pairs = {(p["o_text"], p["n_text"]) for p in links.waiting(trailhead)}
    assert (QUESTION, DROPS) in pairs, "the September question meets the October decision, though only the " \
                                       "October chat is in the project: they share the work name"
    assert (DROPS, QUESTION) not in pairs
    assert links.find(trailhead, embedder, max_distance=WIDE).new_candidates == 0, "known pairs are not repeated"


def test_unrelated_work_and_personal_claims_are_never_compared(trailhead, embedder):
    with trailhead:
        trailhead.execute("UPDATE claims SET scope = 'personal' WHERE text = ?", (DROPS,))
        trailhead.execute("UPDATE segments SET work_name = 'Something else' WHERE id = "
                          "(SELECT segment_id FROM claims WHERE text = ?)", (QUESTION,))
    links.find(trailhead, embedder, max_distance=WIDE)
    texts = {t for p in links.waiting(trailhead) for t in (p["o_text"], p["n_text"])}
    assert QUESTION not in texts and DROPS not in texts


def test_edited_text_is_embedded_again(trailhead, embedder):
    links.find(trailhead, embedder)
    claims.review(trailhead, cid(trailhead, DROPS), "edit", "Trailhead drops Postgres for good.")
    assert links.refresh_vectors(trailhead, embedder) == 1


# ---------------------------------------------------------------- judging


def test_judge_marks_only_duplicates_and_settled_pairs_for_review(trailhead, embedder):
    report = judged(trailhead, embedder, {(QUESTION, DROPS): "settles"})
    assert report.judged == len(trailhead.execute("SELECT * FROM claim_links").fetchall())
    assert report.suggested == 1
    assert [(s["o_text"], s["n_text"]) for s in links.suggested(trailhead)] == [(QUESTION, DROPS)]
    entries, _ = claims.inbox(trailhead)
    assert entries[0].kind == "link" and entries[0].reason == "a newer claim may settle this one"
    assert links.waiting(trailhead) == []


def test_verdicts_for_pairs_not_asked_or_malformed_are_skipped(trailhead, embedder):
    links.find(trailhead, embedder, max_distance=WIDE)
    first = links.waiting(trailhead)[0]["id"]
    r = links.apply_verdicts(trailhead, [{"pair": first, "relation": "settles"}, {"pair": 999, "relation": "duplicate"},
                                         {"pair": first, "relation": "maybe"}, {"relation": "settles"}],
                             "x", asked={first})
    assert (r.judged, r.suggested, r.skipped) == (1, 1, 3)


# ---------------------------------------------------------------- deciding


def test_settle_retires_the_older_claim_and_undo_restores_it(trailhead, embedder):
    judged(trailhead, embedder, {(QUESTION, DROPS): "settles"})
    link = link_between(trailhead, QUESTION, DROPS)
    with trailhead:
        links.settle(trailhead, link)
    q = claims.get(trailhead, cid(trailhead, QUESTION))["claim"]
    assert (q["status"], q["replaced_by"]) == ("superseded", cid(trailhead, DROPS))
    assert QUESTION not in [r["text"] for r in claims.listing(trailhead, limit=100)]
    assert [r["text"] for r in claims.listing(trailhead, include_rejected=True, limit=100)].count(QUESTION) == 1
    assert links.suggested(trailhead) == [] and claims.inbox(trailhead)[0][0].kind != "link"
    assert [r["id"] for r in links.replaced(trailhead, cid(trailhead, DROPS))] == [cid(trailhead, QUESTION)]

    with trailhead:
        claims.review(trailhead, cid(trailhead, QUESTION), "reset")
    q = claims.get(trailhead, cid(trailhead, QUESTION))["claim"]
    assert (q["status"], q["replaced_by"]) == ("unreviewed", None)
    assert links.get(trailhead, link)["status"] == "suggested", "the pair waits for a decision again"


def test_merge_keeps_the_chosen_wording(trailhead, embedder):
    judged(trailhead, embedder, {(DROPS, SQLITE): "duplicate"})
    link = link_between(trailhead, DROPS, SQLITE)
    with pytest.raises(ValueError, match="Keep one of"):
        links.merge(trailhead, link, cid(trailhead, QUESTION))
    with trailhead:
        links.merge(trailhead, link, cid(trailhead, SQLITE))
    dropped = claims.get(trailhead, cid(trailhead, DROPS))["claim"]
    assert (dropped["status"], dropped["replaced_by"]) == ("merged", cid(trailhead, SQLITE))
    assert claims.get(trailhead, cid(trailhead, DROPS))["citations"], "citations stay where they were"
    with pytest.raises(ValueError, match="already merged"):
        links.merge(trailhead, link, cid(trailhead, SQLITE))


def test_retired_claims_leave_the_pack(trailhead, embedder):
    with trailhead:
        claims.review(trailhead, cid(trailhead, DROPS), "confirm")
    assert DROPS in packs.build(trailhead, "Trailhead")
    judged(trailhead, embedder, {(DROPS, SQLITE): "duplicate"})
    with trailhead:
        links.merge(trailhead, link_between(trailhead, DROPS, SQLITE), cid(trailhead, SQLITE))
    assert DROPS not in packs.build(trailhead, "Trailhead")


def test_dismissed_pairs_are_not_suggested_again(trailhead, embedder):
    judged(trailhead, embedder, {(QUESTION, DROPS): "settles"})
    with trailhead:
        links.dismiss(trailhead, link_between(trailhead, QUESTION, DROPS))
    assert links.find(trailhead, embedder, max_distance=WIDE).new_candidates == 0
    assert links.suggested(trailhead) == []


def test_deleting_the_newer_claims_source_brings_the_older_one_back(trailhead, embedder):
    judged(trailhead, embedder, {(QUESTION, DROPS): "settles"})
    with trailhead:
        links.settle(trailhead, link_between(trailhead, QUESTION, DROPS))
    question = cid(trailhead, QUESTION)
    item = claims.get(trailhead, cid(trailhead, DROPS))["citations"][0]["item_id"]
    library.delete_item(trailhead, item)
    q = claims.get(trailhead, question)["claim"]
    assert (q["status"], q["replaced_by"]) == ("unreviewed", None)


# ---------------------------------------------------------------- subscription route


def test_assistant_judges_through_the_link_queue(trailhead, embedder):
    links.MAX_DISTANCE, saved = WIDE, links.MAX_DISTANCE
    try:
        queue = api.link_queue(trailhead, embedder)
    finally:
        links.MAX_DISTANCE = saved
    assert queue["pair_ids"] and "duplicate" in queue["instructions"] and "[pair " in queue["pairs"]
    verdicts = [{"pair": i, "relation": "related", "reason": ""} for i in queue["pair_ids"]]
    verdicts[0]["relation"] = "settles"
    out = api.submit_link_verdicts(trailhead, verdicts)
    assert out == {"judged": len(verdicts), "for_review": 1, "skipped": 0, "still_waiting": 0}
    assert trailhead.execute("SELECT judged_by FROM claim_links WHERE status = 'suggested'").fetchone()[0] \
        == api.ASSISTANT_MODEL
    assert [r["tool"] for r in trailhead.execute("SELECT tool FROM access_log")][-2:] == \
        ["link_queue", "submit_link_verdicts"]


# ---------------------------------------------------------------- CLI and web


def test_cli_links_check_and_decide(trailhead, embedder, monkeypatch, capsys):
    monkeypatch.setattr(links, "MAX_DISTANCE", WIDE)
    import humtaar.cli_claims as cc
    monkeypatch.setattr(cc, "make_client", lambda *a, **k: FakeJudge({(QUESTION, DROPS): "settles"}))
    assert cli.main(["links", "--check", "--yes"]) == 0
    out = capsys.readouterr().out
    assert "1 need your decision" in out and "humtaar review" in out
    link = f"l{link_between(trailhead, QUESTION, DROPS)}"
    assert cli.main(["review"]) == 0 and f"{link:>6}  a newer claim may settle this one" in capsys.readouterr().out
    assert cli.main(["link", "merge", link]) == 1, "merge needs --keep"
    assert cli.main(["link", "settle", link]) == 0
    assert cli.main(["claim", "show", f"c{cid(trailhead, QUESTION)}"]) == 0
    assert f"superseded by c{cid(trailhead, DROPS)}" in capsys.readouterr().out


def test_web_offers_the_newer_note_and_undo_brings_the_offer_back(trailhead, embedder):
    judged(trailhead, embedder, {(QUESTION, DROPS): "settles"})
    link = link_between(trailhead, QUESTION, DROPS)
    segment = trailhead.execute("SELECT segment_id FROM claims WHERE text = ?", (QUESTION,)).fetchone()[0]
    with trailhead:
        projects.move_segment(trailhead, segment, "Trailhead")
    client = TestClient(web.create_app(db.connect, token="t", hosts={"127.0.0.1:8765"}),
                        base_url="http://127.0.0.1:8765")
    client.get("/login?token=t")
    page = client.get("/projects/Trailhead").text
    assert "may be out of date" in page and f"A newer note says: {DROPS}" in page
    hx = {"HX-Request": "true"}
    question = cid(trailhead, QUESTION)
    r = client.post(f"/notes/{question}", data={"action": "replace", "link": link}, headers=hx)
    assert "Replaced by the newer note" in r.text and "Undo" in r.text
    r = client.post(f"/notes/{question}", data={"action": "undo", "was": ""}, headers=hx)
    assert "A newer note says" in r.text
    r = client.post(f"/notes/{question}", data={"action": "keep_both", "link": link}, headers=hx)
    assert "A newer note says" not in r.text and QUESTION in r.text
    other = cid(trailhead, DROPS)
    assert client.post(f"/notes/{other}", data={"action": "replace", "link": link}).status_code == 400


# ---------------------------------------------------------------- upgrading


def test_upgrade_to_6_keeps_claims_and_their_citations(tmp_path):
    seeded = tmp_path / "seeded.sqlite"
    old = sqlite3.connect(seeded)
    for step in db.MIGRATIONS[:5]:
        if isinstance(step, str):
            old.executescript(f"BEGIN; {step}; COMMIT;")
        else:
            old.execute("BEGIN")
            step(old)
            old.commit()
    old.executescript("""
        PRAGMA user_version = 5;
        INSERT INTO sources (id, kind, label, created_at) VALUES (1, 'capture', 'Quick capture', 'x');
        INSERT INTO items (id, source_id, external_id, kind, first_seen_at) VALUES (1, 1, 'a', 'capture', 'x');
        INSERT INTO versions (id, item_id, number, title, content_hash, recorded_at)
            VALUES (1, 1, 1, 't', 'h', 'x');
        UPDATE items SET current_version_id = 1;
        INSERT INTO claims (id, type, scope, text, model_text, asserted_by, confidence, status, recorded_at)
            VALUES (7, 'decision', 'project', 'Keep it.', 'Keep it.', 'user', 'high', 'confirmed', 'x');
        INSERT INTO citations (claim_id, item_id, version_id, part, start, end, quote)
            VALUES (7, 1, 1, 0, 0, 4, 'Keep');
    """)
    old.close()
    conn = db.connect(seeded)
    row = conn.execute("SELECT status, replaced_by FROM claims WHERE id = 7").fetchone()
    assert tuple(row) == ("confirmed", None)
    assert conn.execute("SELECT count(*) FROM citations WHERE claim_id = 7").fetchone()[0] == 1
    with conn:
        conn.execute("DELETE FROM citations WHERE claim_id = 7")
    assert conn.execute("SELECT count(*) FROM claims").fetchone()[0] == 0, "the citation trigger still works"
    conn.close()
