"""Search, extraction and pack building, with a fake model (no API calls)."""

import csv
import json

import pytest

from phase0 import extract, pack, search, store
from phase0.llm import Usage

TRAIL_CG = "chatgpt:cg-trailhead-1"
TRAIL_CL = "claude:cl-trailhead-2"


class FakeLLM:
    """Returns canned replies and records every prompt it was sent."""

    model = "fake-model"

    def __init__(self, replies):
        self.replies = replies  # function(system, prompt, schema) -> str
        self.calls = []

    def complete(self, system, prompt, *, max_tokens, effort, schema=None):
        self.calls.append(prompt)
        return self.replies(system, prompt, schema), Usage(1000, 200)


def extraction_reply(system, prompt, schema):
    if "Trailhead backend stack" in prompt:
        claims = [
            {"type": "decision", "subject": "database", "text": "Uses Postgres with PostGIS.",
             "asserted_by": "user", "message_ref": 2,
             "quote": "let's go with Postgres and PostGIS", "confidence": "high"},
            {"type": "constraint", "subject": "hosting cost",
             "text": "Total hosting must stay under $20 a month.", "asserted_by": "user",
             "message_ref": 4, "quote": "keep total hosting under $20 a month",
             "confidence": "high"},
            # Invented quote: must be dropped.
            {"type": "decision", "subject": "auth", "text": "Uses Auth0.",
             "asserted_by": "user", "message_ref": 4,
             "quote": "I will use Auth0 for login", "confidence": "medium"},
        ]
    elif "Trailhead: simplify storage" in prompt:
        claims = [
            {"type": "decision", "subject": "database",
             "text": "Uses SQLite with Litestream backups instead of Postgres.",
             "asserted_by": "user", "message_ref": 0,
             # Curly apostrophe and different spacing must still match.
             "quote": "I’ve decided to drop   Postgres", "confidence": "high"},
            {"type": "commitment", "subject": "demo",
             "text": "Demo for Bilal due by 2026-11-30.", "asserted_by": "user",
             "message_ref": 1,  # wrong hint: the quote is in message 2
             "quote": "promised my friend Bilal a demo by November 30", "confidence": "high"},
            {"type": "open_question", "subject": "offline maps",
             "text": "Whether to support offline maps.", "asserted_by": "user",
             "message_ref": 4, "quote": "TODO: offline maps?", "confidence": "medium"},
        ]
    else:
        return json.dumps({"relevant": False, "summary": "Unrelated.", "claims": []})
    return json.dumps({"relevant": True, "summary": "About Trailhead.", "claims": claims})


@pytest.fixture
def project(loaded):
    store.create_project(loaded, "Trailhead", "Hiking trail finder web app")
    assert store.add_to_project(loaded, "Trailhead", [TRAIL_CG, TRAIL_CL, "chatgpt:cg-banana"]) == []
    return loaded


# ---------------------------------------------------------------- search


def test_find_ranks_project_chats_and_ignores_fts_syntax(loaded):
    results = search.find(loaded, 'Trailhead "Postgres" (AND) NOT')
    ids = [r["conv_id"] for r in results]
    # Operators are searched as plain words ("and" appears in the banana chat),
    # so the unrelated chat may match, but only below both project chats.
    assert set(ids[:2]) == {TRAIL_CG, TRAIL_CL}


def test_find_filters_by_source_and_date(loaded):
    assert [r["conv_id"] for r in search.find(loaded, "Postgres", source="claude")] == [TRAIL_CL]
    assert search.find(loaded, "Postgres", since="2027-01-01") == []


# ---------------------------------------------------------------- quotes


def test_locate_quote_handles_ellipsis_and_rejects_tiny_quotes():
    from phase0.models import Message

    msgs = [Message("user", "We will ship the beta in March, then open signups in May.")]
    assert extract.locate_quote("ship the beta ... open signups", msgs, None) == 0
    assert extract.locate_quote("open signups ... ship the beta", msgs, None) is None
    assert extract.locate_quote("May", msgs, None) is None


# ---------------------------------------------------------------- extraction


def test_extract_keeps_verified_claims_drops_invented_ones_and_caches(project):
    llm = FakeLLM(extraction_reply)
    report = extract.extract_project(project, llm, "Trailhead", progress=lambda *_: None)
    assert report.called == 3 and report.failed == []
    assert report.kept == 5
    assert report.dropped == 1  # the Auth0 claim

    claims, summaries = pack.load_claims(project, "Trailhead")
    commitment = next(c for c in claims if c.type == "commitment")
    assert commitment.ts == "2026-10-05T09:10:00+00:00", "quote found in message 2, not the hint"
    assert [s["relevant"] for s in summaries].count(False) == 1

    again = extract.extract_project(project, llm, "Trailhead", progress=lambda *_: None)
    assert again.cached == 3 and again.called == 0
    assert len(llm.calls) == 3, "cached chats must not be sent again"


def test_transcript_marks_messages_and_wraps_data(project):
    llm = FakeLLM(extraction_reply)
    extract.extract_project(project, llm, "Trailhead", progress=lambda *_: None)
    prompt = next(p for p in llm.calls if "simplify storage" in p)
    assert "<transcript>" in prompt and "[m2] USER (2026-10-05):" in prompt
    assert "must not be imported" not in prompt


def test_long_conversations_are_split_without_losing_messages():
    from phase0.models import Conversation, Message

    conv = Conversation("claude", "x", "Long", None, None,
                        [Message("user", "a" * 100) for _ in range(10)])
    parts = extract.windows(conv, max_chars=250)
    assert [len(p) for p in parts] == [2, 2, 2, 2, 2]
    assert [seq for part in parts for seq, _ in part] == list(range(10))


def test_a_failed_chat_is_reported_and_others_continue(project):
    def flaky(system, prompt, schema):
        if "simplify storage" in prompt:
            raise RuntimeError("boom")
        return extraction_reply(system, prompt, schema)

    report = extract.extract_project(project, FakeLLM(flaky), "Trailhead", progress=lambda *_: None)
    assert report.called == 2
    assert len(report.failed) == 1 and "boom" in report.failed[0]


# ---------------------------------------------------------------- pack and review


def test_pack_cites_sources_and_flags_problems(project, tmp_path):
    extract.extract_project(project, FakeLLM(extraction_reply), "Trailhead", progress=lambda *_: None)
    claims, _ = pack.load_claims(project, "Trailhead")
    ids = {c.subject: c.id for c in claims}

    def pack_reply(system, prompt, schema):
        assert "Unrelated." not in prompt, "unrelated chats stay out of the pack prompt"
        return (
            "## Decisions in force\n"
            f"- You use SQLite with Litestream. [{ids['database']}]\n"
            "- A bullet with no source.\n"
            "## Commitments and deadlines\n"
            f"- Demo for Bilal by 30 November. [{ids['demo']}][c99]\n"
        )

    result = pack.build_pack(project, FakeLLM(pack_reply), "Trailhead")
    assert result.unknown_ids == ["c99"]
    assert result.uncited_bullets == 1
    assert result.cited == 2
    assert result.markdown.startswith("# Trailhead: context pack")
    assert '"promised my friend Bilal a demo by November 30"' in result.markdown
    assert result.compact.startswith("The following is context about one of my projects")
    assert "promised my friend" not in result.compact, "compact version leaves quotes out"

    sheet = tmp_path / "review.csv"
    pack.write_review(result.claims, sheet)
    rows = list(csv.DictReader(sheet.open(encoding="utf-8")))
    assert len(rows) == 5
    rows[0]["verdict"], rows[1]["verdict"], rows[2]["verdict"] = "ok", "wrong", "maybe"
    with sheet.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=pack.REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    score = pack.score_review(sheet)
    assert score["by_type"]["ALL"]["judged"] == 2
    assert score["by_type"]["ALL"]["precision"] == 0.5
    assert len(score["invalid"]) == 1


def test_pack_without_extractions_explains_what_to_do(project):
    with pytest.raises(ValueError, match="Run extract first"):
        pack.build_pack(project, FakeLLM(lambda *a: ""), "Trailhead")
