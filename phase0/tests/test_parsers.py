import json
import zipfile

import pytest

from phase0 import parse_chatgpt, parse_claude, store


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_chatgpt_follows_the_current_branch_only(fixtures):
    convs = list(parse_chatgpt.parse(load(fixtures / "chatgpt" / "conversations.json")))
    trail = next(c for c in convs if c.external_id == "cg-trailhead-1")
    texts = [m.text for m in trail.messages]
    assert not any("MongoDB" in t for t in texts), "abandoned branch must be skipped"
    assert texts[0].startswith("I'm building Trailhead")
    assert texts[-1].startswith("Then the MapTiler free tier")


def test_chatgpt_skips_system_tool_calls_and_reasoning(fixtures):
    convs = list(parse_chatgpt.parse(load(fixtures / "chatgpt" / "conversations.json")))
    trail = next(c for c in convs if c.external_id == "cg-trailhead-1")
    joined = "\n".join(m.text for m in trail.messages)
    assert "search(" not in joined  # assistant -> browser tool call
    assert "pricing pages" not in joined  # tool output
    assert "internal reasoning" not in joined  # thoughts
    assert {m.role for m in trail.messages} == {"user", "assistant"}
    assert len(trail.messages) == 6


def test_chatgpt_keeps_text_parts_of_multimodal_messages(fixtures):
    convs = list(parse_chatgpt.parse(load(fixtures / "chatgpt" / "conversations.json")))
    banana = next(c for c in convs if c.external_id == "cg-banana")
    assert banana.messages[0].text == "How do I make banana bread with these overripe bananas?"
    assert banana.created_at.startswith("2026-")


def test_claude_keeps_text_blocks_and_attachments_only(fixtures):
    convs = list(parse_claude.parse(load(fixtures / "claude" / "conversations.json")))
    assert [c.external_id for c in convs] == ["cl-trailhead-2"], "empty chat is skipped"
    msgs = convs[0].messages
    joined = "\n".join(m.text for m in msgs)
    assert "must not be imported" not in joined
    assert "search results" not in joined
    assert "[Attachment: notes.md]" in joined and "magic links" in joined
    assert msgs[0].role == "user" and msgs[1].role == "assistant"
    assert msgs[0].ts == "2026-10-05T09:00:00+00:00"


def test_ingest_reads_zip_without_extracting_and_is_idempotent(conn, fixtures, tmp_path):
    archive = tmp_path / "export.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(fixtures / "chatgpt" / "conversations.json", "conversations.json")
        zf.writestr("chat.html", "<html></html>")
    assert store.ingest(conn, archive) == {"added": 2, "updated": 0, "unchanged": 0}
    assert store.ingest(conn, archive) == {"added": 0, "updated": 0, "unchanged": 2}


def test_reingest_replaces_a_changed_conversation(conn, fixtures, tmp_path):
    data = load(fixtures / "claude" / "conversations.json")
    path = tmp_path / "conversations.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    store.ingest(conn, path)

    data[0]["chat_messages"].append(
        {"sender": "human", "created_at": "2026-10-07T10:00:00Z", "text": "Demo moved to December 5."}
    )
    path.write_text(json.dumps(data), encoding="utf-8")
    assert store.ingest(conn, path)["updated"] == 1
    conv = store.load_conversation(conn, "claude:cl-trailhead-2")
    assert conv.messages[-1].text == "Demo moved to December 5."
    fts_rows = conn.execute(
        "SELECT count(*) FROM messages_fts WHERE conv_id = ?", ("claude:cl-trailhead-2",)
    ).fetchone()[0]
    assert fts_rows == len(conv.messages), "old index rows must be replaced, not duplicated"


def test_unknown_format_is_rejected(conn, tmp_path):
    path = tmp_path / "conversations.json"
    path.write_text(json.dumps([{"something": "else"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="Unrecognised"):
        store.ingest(conn, path)
