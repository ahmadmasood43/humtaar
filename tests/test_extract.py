import json
import shutil

import pytest

from fake_claude import DEMO_SCRIPTS, FakeClaude, claim, segment
from humtaar import claims, extract, library, projects

MODEL, EFFORT = "claude-haiku-5-5", "medium"


@pytest.fixture
def demo(conn, examples, tmp_path):
    """Both demo exports imported; the Claude one from a copy the test can change."""
    library.import_export(conn, examples / "chatgpt" / "conversations.json")
    data = json.loads((examples / "claude" / "conversations.json").read_text(encoding="utf-8"))
    path = tmp_path / "claude.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    _, report = library.import_export(conn, path)
    return {"path": path, "data": data, "storage_item": report.item_ids[0]}


def run(conn, client=None):
    client = client or FakeClaude(DEMO_SCRIPTS)
    return extract.run_now(conn, client, extract.plan(conn), MODEL, EFFORT), client


def claim_texts(conn):
    return {r["text"] for r in claims.listing(conn, limit=100)}


def test_claims_need_a_quote_found_in_the_source(conn, demo):
    report, _ = run(conn)
    assert report.succeeded == 3 and not report.failed
    assert report.applied.dropped == 1, "the invented MongoDB quote"
    assert "Uses MongoDB." not in claim_texts(conn)
    assert {"Trailhead drops Postgres.", "Trailhead uses SQLite with Litestream.",
            "Demo for Bilal by 2026-11-30."} <= claim_texts(conn)


def test_citations_hold_the_exact_original_text_and_position(conn, demo):
    run(conn)
    sqlite_claim = next(r for r in claims.listing(conn) if r["text"] == "Trailhead uses SQLite with Litestream.")
    (cite,) = claims.get(conn, sqlite_claim["id"])["citations"]
    assert cite["quote"] == "I'll use SQLite with Litestream backups", "source spelling, not the model's"
    source = library.get_item(conn, demo["storage_item"])["messages"][cite["part"]]["text"]
    assert source[cite["start"]:cite["end"]] == cite["quote"]


def test_a_quote_given_the_wrong_message_number_is_still_found(conn, demo):
    run(conn)
    rows = [r for r in claims.listing(conn, types=["open_question"]) if "Offline" in r["text"]]
    cite = claims.get(conn, rows[0]["id"])["citations"][0]
    assert cite["part"] == 5 and cite["quote"] == "Two open questions stand out"


def test_recurring_work_becomes_a_candidate_project(conn, demo):
    run(conn)
    (cand,) = projects.candidates(conn)
    assert (cand.name, cand.items) == ("Trailhead app", 2)
    assert projects.candidates(conn, min_items=1) == [cand], "the banana bread chat names no work"

    name, n = projects.accept_candidate(conn, "trailhead APP", as_name="Trailhead")
    assert (name, n) == ("Trailhead", 2)
    assert projects.candidates(conn) == []
    assert "Demo for Bilal by 2026-11-30." in {r["text"] for r in claims.listing(conn, project="Trailhead")}


def test_dismissed_candidates_stay_dismissed(conn, demo):
    run(conn)
    projects.dismiss_candidate(conn, "Trailhead app")
    assert projects.candidates(conn) == []


def test_sure_matches_are_assigned_unsure_ones_wait_for_review(conn, demo):
    projects.create(conn, "Trailhead")
    run(conn)
    storage = [r["text"] for r in claims.listing(conn, project="Trailhead")]
    assert "Trailhead drops Postgres." in storage, "high confidence: assigned automatically"

    scripts = {"Trailhead backend stack": lambda f, l, p: {
        "segments": [segment(f, l, "stack", "Trailhead", "medium")], "claims": []}}
    with conn:
        conn.execute("DELETE FROM extraction_state")
    extract.run_now(conn, FakeClaude(scripts), extract.plan(conn, item_ids=[1]), MODEL, EFFORT)
    entries, _ = claims.inbox(conn)
    assert any(e.kind == "segment" and "Trailhead" in e.reason for e in entries)


def test_made_up_project_names_are_ignored(conn, demo):
    scripts = {"Trailhead backend stack": lambda f, l, p: {
        "segments": [segment(f, l, "stack", "Project X", "high")], "claims": []}}
    run(conn, FakeClaude(scripts))
    assert conn.execute("SELECT count(*) FROM segment_projects").fetchone()[0] == 0


def test_a_grown_conversation_is_extracted_only_from_the_new_messages(conn, demo):
    run(conn)
    before = claim_texts(conn)
    demo["data"][0]["chat_messages"].append(
        {"sender": "human", "created_at": "2026-10-07T10:00:00Z", "text": "The demo moved to December 5."})
    demo["path"].write_text(json.dumps(demo["data"]), encoding="utf-8")
    library.import_export(conn, demo["path"])

    (work,) = extract.plan(conn)
    assert (work.first, work.last) == (6, 6)
    assert work.earlier_topics == ["Trailhead storage"]
    scripts = {"Trailhead: simplify storage": lambda f, l, p: {
        "segments": [segment(f, l, "demo date", work="Trailhead app")],
        "claims": [claim(6, "The demo moved to December 5", "commitment", "Demo moved to 2026-12-05.")]}}
    client = FakeClaude(scripts)
    extract.run_now(conn, client, [work], MODEL, EFFORT)
    assert "[u0]" not in client.prompts[0] and "[u6]" in client.prompts[0]
    assert claim_texts(conn) == before | {"Demo moved to 2026-12-05."}
    current = library.get_item(conn, demo["storage_item"])["version"]["id"]
    versions = {c["version_id"] for c in conn.execute("SELECT version_id FROM citations WHERE item_id = ?",
                                                      (demo["storage_item"],))}
    assert versions == {current}, "old citations moved to the new version"


def test_a_session_imported_mid_reply_goes_on_from_the_reply_that_grew(conn, demo):
    run(conn)
    before = claim_texts(conn)
    demo["data"][0]["chat_messages"][-1]["content"][0]["text"] += " One more thing: the demo moved to December 5."
    demo["path"].write_text(json.dumps(demo["data"]), encoding="utf-8")
    library.import_export(conn, demo["path"])

    (work,) = extract.plan(conn)
    assert (work.first, work.last) == (5, 5)
    scripts = {"Trailhead: simplify storage": lambda f, l, p: {
        "segments": [segment(f, l, "demo date", work="Trailhead app")],
        "claims": [claim(5, "the demo moved to December 5", "commitment", "Demo moved to 2026-12-05.")]}}
    extract.run_now(conn, FakeClaude(scripts), [work], MODEL, EFFORT)
    assert claim_texts(conn) == before | {"Demo moved to 2026-12-05."}, "nothing read before is lost"
    spans = [tuple(r) for r in conn.execute(
        "SELECT first_unit, last_unit FROM segments WHERE item_id = ? ORDER BY first_unit", (demo["storage_item"],))]
    assert spans == [(0, 4), (5, 5)]
    assert extract.plan(conn) == []


def test_deleting_an_item_deletes_its_claims_segments_and_runs(conn, demo):
    run(conn)
    library.delete_item(conn, demo["storage_item"])
    assert "Trailhead drops Postgres." not in claim_texts(conn)
    for table in ("citations", "segments", "extraction_runs"):
        assert conn.execute(f"SELECT count(*) FROM {table} WHERE item_id = ?",
                            (demo["storage_item"],)).fetchone()[0] == 0
    assert conn.execute("SELECT count(*) FROM claims WHERE segment_id IS NULL").fetchone()[0] == 0


# ---------------------------------------------------------------- notes, staleness, review


@pytest.fixture
def vault(conn, examples, tmp_path):
    folder = tmp_path / "vault"
    shutil.copytree(examples / "notes", folder)
    library.add_notes_folder(conn, folder)
    return folder


def note_script(first, last, prompt):
    return {"segments": [segment(first, last, "plan", work="Trailhead app")],
            "claims": [claim(0, "Hosting budget: under $20 a month", "constraint", "Hosting under $20/month."),
                       claim(0, "Storage: SQLite with Litestream backups", text="SQLite with Litestream.")]}


def test_edited_note_moves_or_flags_citations(conn, vault):
    run(conn, FakeClaude({"Trailhead plan": note_script}))
    plan = vault / "trailhead-plan.md"
    plan.write_text("New first line.\n\n" + plan.read_text(encoding="utf-8").replace(
        "- Hosting budget: under $20 a month.\n", ""), encoding="utf-8")
    library.sync_all_notes(conn)

    rows = {r["text"]: r for r in claims.listing(conn)}
    assert rows["SQLite with Litestream."]["is_stale"] == 0, "text still there: citation moved"
    assert rows["Hosting under $20/month."]["is_stale"] == 1
    entries, _ = claims.inbox(conn)
    assert entries[0].kind == "stale" and entries[0].text == "Hosting under $20/month."

    claims.keep_despite_change(conn, rows["Hosting under $20/month."]["id"])
    assert all(e.kind != "stale" for e in claims.inbox(conn)[0])


def test_user_decisions_survive_extraction_from_the_start(conn, vault):
    projects.create(conn, "Hiking")
    run(conn, FakeClaude({"Trailhead plan": note_script}))
    (seg,) = conn.execute("""SELECT s.id FROM segments s JOIN items i ON i.id = s.item_id
                             WHERE i.external_id = 'trailhead-plan.md'""").fetchall()
    projects.move_segment(conn, seg["id"], "Hiking")

    plan = vault / "trailhead-plan.md"
    plan.write_text(plan.read_text(encoding="utf-8").replace("500 users", "800 users"), encoding="utf-8")
    library.sync_all_notes(conn)
    (work,) = extract.plan(conn)
    assert work.first == 0, "an edited note is read again from the start"
    extract.run_now(conn, FakeClaude({"Trailhead plan": note_script}), [work], MODEL, EFFORT)

    assert "Hosting under $20/month." in {r["text"] for r in claims.listing(conn, project="Hiking")}
    plan_claims = conn.execute("""SELECT count(DISTINCT c.claim_id) FROM citations c JOIN items i
                                  ON i.id = c.item_id WHERE i.external_id = 'trailhead-plan.md'""").fetchone()[0]
    assert plan_claims == 2, "no duplicates"


def test_inbox_order(conn, demo, vault):
    projects.create(conn, "Trailhead")
    run(conn, FakeClaude({**DEMO_SCRIPTS, "Trailhead plan": note_script}))
    plan = vault / "trailhead-plan.md"
    plan.write_text(plan.read_text(encoding="utf-8").replace("Hosting budget", "Budget"), encoding="utf-8")
    library.sync_all_notes(conn)
    kinds = [(e.kind, e.reason) for e in claims.inbox(conn, limit=100)[0]]
    assert kinds[0] == ("stale", "its quoted text changed in the source")
    assert kinds[1][1].startswith("new ") and "in Trailhead" in kinds[1][1]
    assert kinds[-1][1].endswith("confidence")


def test_review_actions(conn, demo):
    run(conn)
    cid = claims.listing(conn)[0]["id"]
    claims.review(conn, cid, "edit", "Better wording.")
    row = claims.get(conn, cid)["claim"]
    assert (row["text"], row["status"]) == ("Better wording.", "edited") and row["model_text"] != row["text"]
    claims.review(conn, cid, "reject")
    assert cid not in {r["id"] for r in claims.listing(conn)}
    with pytest.raises(KeyError):
        claims.review(conn, 9999, "confirm")


# ---------------------------------------------------------------- batches


def test_batch_results_are_collected_when_ready(conn, demo):
    client = FakeClaude(DEMO_SCRIPTS)
    report = extract.submit_batch(conn, client, extract.plan(conn), MODEL, EFFORT)
    assert report.requests == 3 and extract.plan(conn) == [], "sent work is not sent twice"

    assert extract.collect_batches(conn, client)[1] == 1, "still processing"
    client.ended.add(report.batch_id)
    collected, waiting = extract.collect_batches(conn, client)
    assert waiting == 0 and collected.succeeded == 3
    assert "Trailhead drops Postgres." in claim_texts(conn)


def test_batch_result_for_a_changed_item_is_discarded_and_redone(conn, demo):
    client = FakeClaude(DEMO_SCRIPTS)
    report = extract.submit_batch(conn, client, extract.plan(conn), MODEL, EFFORT)
    demo["data"][0]["chat_messages"][0]["content"] = [{"type": "text", "text": "Rewritten first message."}]
    demo["path"].write_text(json.dumps(demo["data"]), encoding="utf-8")
    library.import_export(conn, demo["path"])

    client.ended.add(report.batch_id)
    collected, _ = extract.collect_batches(conn, client)
    assert collected.discarded == 1
    assert [w.item_id for w in extract.plan(conn)] == [demo["storage_item"]]


def test_failed_requests_are_reported_and_retried(conn, demo):
    class Failing(FakeClaude):
        def complete(self, request):
            from humtaar import llm
            return llm.Result(request.custom_id, None, error="overloaded")

    report = extract.run_now(conn, Failing(), extract.plan(conn), MODEL, EFFORT)
    assert len(report.failed) == 3
    assert len(extract.plan(conn)) == 3


def test_cost_estimate_uses_batch_discount(conn, demo):
    work = extract.plan(conn)
    _, _, now_usd = extract.estimate(work, MODEL, batch=False)
    _, _, batch_usd = extract.estimate(work, MODEL, batch=True)
    assert batch_usd == pytest.approx(now_usd / 2)


def test_a_batch_that_fails_to_send_leaves_items_waiting(conn, demo):
    from humtaar import llm

    class Offline(FakeClaude):
        def submit_batch(self, requests):
            raise llm.NoCredentials("no credentials")

    with pytest.raises(llm.NoCredentials):
        extract.submit_batch(conn, Offline(), extract.plan(conn), MODEL, EFFORT)
    assert len(extract.plan(conn)) == 3
