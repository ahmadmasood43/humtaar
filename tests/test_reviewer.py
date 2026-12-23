"""Who reviewed a Claim: an assistant's check is recorded, but is not the User's word."""

import sqlite3

import pytest

from fake_claude import DEMO_SCRIPTS, FakeClaude
from humtaar import briefs, claims, cli, db, extract, library, links, packs, projects


@pytest.fixture
def trailhead(conn, examples):
    library.import_export(conn, examples / "chatgpt" / "conversations.json")
    library.import_export(conn, examples / "claude" / "conversations.json")
    with conn:
        projects.create(conn, "Trailhead", "Hiking trail finder")
    extract.run_now(conn, FakeClaude(DEMO_SCRIPTS), extract.plan(conn), "claude-haiku-5-5", "medium")
    return conn


def rows(conn):
    return claims.listing(conn, project="Trailhead", limit=200)


def test_the_user_is_the_reviewer_by_default_and_reset_forgets(trailhead):
    cid = rows(trailhead)[0]["id"]
    claims.review(trailhead, cid, "confirm")
    assert claims.get(trailhead, cid)["claim"]["reviewed_by"] == "user"
    claims.review(trailhead, cid, "reset")
    assert claims.get(trailhead, cid)["claim"]["reviewed_by"] is None


def test_an_assistants_check_never_lets_in_what_only_an_assistant_said(trailhead):
    k = rows(trailhead)[0]
    trailhead.execute("UPDATE claims SET asserted_by = 'assistant_unconfirmed' WHERE id = ?", (k["id"],))
    claims.review(trailhead, k["id"], "confirm", by="assistant")
    assert k["text"] not in packs.build(trailhead, "Trailhead")
    claims.review(trailhead, k["id"], "confirm")
    assert k["text"] in packs.build(trailhead, "Trailhead"), "the User's own confirmation does"


def test_an_assistants_check_is_labelled_and_left_out_of_reviewed_only(trailhead):
    k = next(r for r in rows(trailhead) if r["type"] == "decision")
    trailhead.execute("UPDATE claims SET asserted_by = 'user', confidence = 'high' WHERE id = ?", (k["id"],))
    claims.review(trailhead, k["id"], "confirm", by="assistant")
    pack = packs.build(trailhead, "Trailhead")
    assert f"{k['text']} (checked by an assistant)" in pack and "not by me" in pack
    assert k["text"] not in packs.build(trailhead, "Trailhead", include_unreviewed=False)
    assert f"{k['text']} (checked by an assistant)" in briefs.markdown(briefs.build(trailhead, "Trailhead"))


def test_editing_only_the_type(trailhead, capsys):
    k = next(r for r in rows(trailhead) if r["type"] == "decision")
    trailhead.commit()
    assert cli.main(["claim", "edit", f"c{k['id']}", "--type", "fact"]) == 0
    after = claims.get(trailhead, k["id"])["claim"]
    assert (after["type"], after["text"], after["status"]) == ("fact", k["text"], "edited")
    assert cli.main(["claim", "confirm", f"c{k['id']}", "--type", "fact"]) == 1
    assert cli.main(["claim", "edit", f"c{k['id']}"]) == 1


def test_settling_a_pair_that_was_never_proposed_can_be_undone(trailhead):
    old, new = [r["id"] for r in rows(trailhead)][:2]
    link = links.settle_pair(trailhead, old, new, "It reports the result.", "assistant")
    k = claims.get(trailhead, old)["claim"]
    assert (k["status"], k["replaced_by"], k["reviewed_by"]) == ("superseded", new, "assistant")
    claims.review(trailhead, old, "reset")
    k = claims.get(trailhead, old)["claim"]
    assert (k["status"], k["replaced_by"], k["reviewed_by"]) == ("unreviewed", None, None)
    assert links.get(trailhead, link)["status"] == "suggested"


def test_earlier_reviews_count_as_the_users(tmp_path):
    path = tmp_path / "v6.sqlite"
    old = sqlite3.connect(path)
    for step in db.MIGRATIONS[:6]:
        if isinstance(step, str):
            old.executescript(f"BEGIN; {step}; COMMIT;")
        else:
            old.execute("BEGIN")
            step(old)
            old.commit()
    old.executescript("""
        PRAGMA user_version = 6;
        INSERT INTO claims (id, type, scope, text, model_text, asserted_by, confidence, status, recorded_at, reviewed_at)
            VALUES (1, 'fact', 'project', 'a', 'a', 'user', 'high', 'confirmed', 'x', 'x'),
                   (2, 'fact', 'project', 'b', 'b', 'user', 'high', 'unreviewed', 'x', NULL);
    """)
    old.close()
    conn = db.connect(path)
    assert [r[0] for r in conn.execute("SELECT reviewed_by FROM claims ORDER BY id")] == ["user", None]
