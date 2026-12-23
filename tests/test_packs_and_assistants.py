import asyncio
import json

import pytest

from fake_claude import DEMO_SCRIPTS, FakeClaude
from humtaar import assistant_api as api
from humtaar import claims, extract, library, packs, projects


@pytest.fixture
def trailhead(conn, examples):
    library.import_export(conn, examples / "chatgpt" / "conversations.json")
    library.import_export(conn, examples / "claude" / "conversations.json")
    projects.create(conn, "Trailhead", "Hiking trail finder")
    extract.run_now(conn, FakeClaude(DEMO_SCRIPTS), extract.plan(conn), "claude-haiku-5-5", "medium")
    return conn


def by_text(conn, text):
    return next(r for r in claims.listing(conn, include_rejected=True, limit=200) if r["text"] == text)


# ---------------------------------------------------------------- packs


def test_pack_includes_only_trustworthy_claims(trailhead):
    pack = packs.build(trailhead, "trailhead")
    assert pack.startswith("# Trailhead: context\n\nHiking trail finder")
    assert "- Trailhead drops Postgres. (unreviewed) [" in pack, "high confidence, said by the user"
    assert "Offline maps" not in pack, "assistant-only and medium confidence: never"
    assert '"I\'ve decided to drop Postgres" (Claude chat "Trailhead: simplify storage", 2026-10-05' in pack
    assert "## Recent activity" in pack


def test_reviewing_changes_the_pack(trailhead):
    claims.review(trailhead, by_text(trailhead, "Trailhead drops Postgres.")["id"], "reject")
    claims.review(trailhead, by_text(trailhead, "Demo for Bilal by 2026-11-30.")["id"], "edit",
                  "Demo for Bilal on 30 November 2026.")
    pack = packs.build(trailhead, "Trailhead")
    assert "drops Postgres" not in pack
    assert "- Demo for Bilal on 30 November 2026. [" in pack, "edited counts as reviewed"
    assert "(unreviewed)" not in packs.build(trailhead, "Trailhead", include_unreviewed=False)


def test_results_only_an_ai_reported_go_in_labelled(trailhead):
    k = by_text(trailhead, "Trailhead uses SQLite with Litestream.")

    def ai(**changes):
        row = {"type": "progress", "confidence": "high", "scope": "project", "origin": "extraction",
               "asserted_by": "assistant_unconfirmed"} | changes
        with trailhead:
            trailhead.execute(f"UPDATE claims SET {', '.join(f'{c} = ?' for c in row)} WHERE id = ?",
                              (*row.values(), k["id"]))
        return packs.build(trailhead, "Trailhead")

    for kind in ("progress", "open_question", "fact"):
        pack = ai(type=kind)
        assert f"- {k['text']} (reported by an AI) [" in pack and "I have not confirmed them" in pack
    assert k["text"] not in packs.build(trailhead, "Trailhead", include_unreviewed=False)
    for left_out in ({"type": "decision"}, {"type": "constraint"}, {"type": "idea"}, {"confidence": "medium"},
                     {"scope": "personal", "type": "fact"}, {"origin": "assistant_proposal"}):
        assert k["text"] not in ai(**left_out), left_out
    ai()
    claims.review(trailhead, k["id"], "confirm")
    assert f"- {k['text']} [" in packs.build(trailhead, "Trailhead"), "no label once the User agrees"


def test_ai_reports_never_push_out_the_users_own_notes(trailhead):
    k = by_text(trailhead, "Trailhead uses SQLite with Litestream.")
    with trailhead:
        trailhead.execute("UPDATE claims SET type = 'open_question', asserted_by = 'assistant_unconfirmed',"
                          " text = ? WHERE id = ?", ("An AI report. " * 200, k["id"]))
        trailhead.execute("UPDATE claims SET scope = 'personal', type = 'fact' WHERE text = ?",
                          ("Demo for Bilal by 2026-11-30.",))
    pack = packs.build(trailhead, "Trailhead", max_tokens=600)
    assert "An AI report." not in pack and "left out to keep this short" in pack
    assert "Trailhead drops Postgres." in pack and "## About me" in pack and "## Recent activity" in pack


def test_personal_claims_appear_in_every_pack(trailhead):
    k = by_text(trailhead, "Trailhead uses SQLite with Litestream.")
    with trailhead:
        trailhead.execute("UPDATE claims SET scope = 'personal', type = 'preference' WHERE id = ?", (k["id"],))
    projects.create(trailhead, "Thesis")
    assert "## How I like to work" in packs.build(trailhead, "Thesis")


def test_pack_respects_its_budget_dropping_least_important_first(trailhead):
    small = packs.build(trailhead, "Trailhead", max_tokens=150)
    assert len(small) < len(packs.build(trailhead, "Trailhead"))
    assert "## Decisions" in small and "## Recent activity" not in small


def test_stale_claims_leave_the_pack(trailhead, tmp_path, examples):
    data = json.loads((examples / "claude" / "conversations.json").read_text(encoding="utf-8"))
    data[0]["chat_messages"][0]["content"] = [{"type": "text", "text": "Rewritten: keeping Postgres."}]
    path = tmp_path / "c.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    library.import_export(trailhead, path)
    assert "drops Postgres" not in packs.build(trailhead, "Trailhead")


# ---------------------------------------------------------------- assistant tools


def test_reads_are_logged(trailhead):
    api.list_projects(trailhead)
    api.search_items(trailhead, "Postgres")
    api.get_item(trailhead, 3)
    api.get_context_pack(trailhead, "Trailhead")
    tools = [r["tool"] for r in trailhead.execute("SELECT tool FROM access_log ORDER BY id")]
    assert tools == ["list_projects", "search", "get_item", "get_context_pack"]


def test_proposed_claims_need_a_real_quote_and_wait_for_review(trailhead):
    with pytest.raises(ValueError, match="not found"):
        api.propose_claim(trailhead, 3, "decision", "Uses MongoDB.", "we chose MongoDB")
    result = api.propose_claim(trailhead, 3, "constraint", "Under 500 users.", "maybe 500 users")
    claim = claims.get(trailhead, result["claim_id"])
    assert claim["claim"]["status"] == "unreviewed" and claim["claim"]["origin"] == "assistant_proposal"
    assert claim["citations"][0]["quote"] == "maybe 500 users"
    assert any(e.ref == f"c{result['claim_id']}" and e.reason == "proposed by an assistant"
               for e in claims.inbox(trailhead, limit=100)[0])
    assert "Under 500 users" not in packs.build(trailhead, "Trailhead"), "unreviewed proposals stay out"


def test_assistant_can_do_extraction_instead_of_the_api(conn, examples):
    library.import_export(conn, examples / "claude" / "conversations.json")
    queue = api.extraction_queue(conn)
    assert queue["waiting_items"] == 1
    task = api.get_extraction_task(conn, queue["next"][0]["item_id"])
    assert "word for word" in task["instructions"] and "[u0] USER" in task["content"]

    result = api.submit_extraction(
        conn, task["item_id"], task["version_id"], task["first_unit"], task["last_unit"],
        [{"first_unit": 0, "last_unit": 5, "topic": "storage", "summary": "Chose SQLite.",
          "project": "", "project_confidence": "low", "work_name": "Trailhead app"}],
        [{"type": "decision", "scope": "project", "text": "Drops Postgres.", "asserted_by": "user",
          "unit": 0, "quote": "I've decided to drop Postgres", "confidence": "high"},
         {"type": "decision", "scope": "project", "text": "Invented.", "asserted_by": "user",
          "unit": 0, "quote": "we picked Oracle", "confidence": "high"},
         {"type": "nonsense", "text": "Malformed."}])
    assert (result["claims_kept"], result["dropped_quote_not_found"], result["dropped_malformed"]) == (1, 1, 1)
    assert api.extraction_queue(conn)["waiting_items"] == 0
    with pytest.raises(ValueError, match="out of date"):
        api.submit_extraction(conn, task["item_id"], task["version_id"], 0, 5, [], [])


# ---------------------------------------------------------------- the MCP server itself


def test_mcp_server_lists_and_runs_tools(trailhead):
    from humtaar import mcp_server

    server = mcp_server.build_server()
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert {"get_context_pack", "search", "propose_claim", "submit_extraction"} <= names
    result = asyncio.run(server.call_tool("get_context_pack", {"project": "Trailhead"}))
    text = "".join(getattr(c, "text", "") for c in result.content)
    assert "Trailhead drops Postgres." in text
