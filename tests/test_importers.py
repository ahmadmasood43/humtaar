import json
import zipfile

import pytest

from humtaar.importers import chatgpt, claude, exports, notes


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_chatgpt_keeps_only_the_branch_the_user_last_saw(examples):
    items = {i.external_id: i for i in chatgpt.parse(load(examples / "chatgpt" / "conversations.json"))}
    texts = [m.text for m in items["cg-trailhead-1"].messages]
    assert not any("MongoDB" in t for t in texts)
    assert texts[0].startswith("I'm building Trailhead") and len(texts) == 6
    joined = "\n".join(texts)
    for hidden in ("search(", "pricing pages", "internal reasoning"):
        assert hidden not in joined
    assert items["cg-banana"].messages[0].text.startswith("How do I make banana bread")


def test_claude_keeps_text_and_attachments_only(examples):
    items = list(claude.parse(load(examples / "claude" / "conversations.json")))
    assert [i.external_id for i in items] == ["cl-trailhead-2"]
    joined = "\n".join(m.text for m in items[0].messages)
    assert "must not be imported" not in joined and "search results" not in joined
    assert "[Attachment: notes.md]" in joined


def test_export_reader_detects_kind_from_zip_without_extracting(examples, tmp_path):
    archive = tmp_path / "export.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.write(examples / "claude" / "conversations.json", "conversations.json")
        zf.writestr("../../evil.json", "[]")
    kind, items = exports.read(archive)
    assert kind == "claude" and len(items) == 1
    assert not (tmp_path.parent / "evil.json").exists()


def test_export_reader_rejects_unknown_and_mixed_exports(examples, tmp_path):
    bad = tmp_path / "conversations.json"
    bad.write_text(json.dumps([{"other": 1}]), encoding="utf-8")
    with pytest.raises(exports.UnknownExport):
        exports.read(bad)

    mixed = tmp_path / "mixed"
    (mixed / "a").mkdir(parents=True)
    (mixed / "b").mkdir()
    (mixed / "a" / "conversations.json").write_bytes((examples / "chatgpt" / "conversations.json").read_bytes())
    (mixed / "b" / "conversations.json").write_bytes((examples / "claude" / "conversations.json").read_bytes())
    with pytest.raises(exports.UnknownExport, match="mixes"):
        exports.read(mixed)


def test_notes_scan_skips_hidden_folders_and_reads_titles(examples):
    items = {i.external_id: i for i in notes.scan(examples / "notes")}
    assert set(items) == {"trailhead-plan.md", "trips/2026-11-weekend.md"}
    assert items["trailhead-plan.md"].title == "Trailhead plan", "front matter is skipped"
    assert items["trips/2026-11-weekend.md"].kind == "note"


def test_content_hash_ignores_timestamps(examples):
    a = next(notes.scan(examples / "notes"))
    b = next(notes.scan(examples / "notes"))
    b.updated_at = "2030-01-01T00:00:00+00:00"
    assert a.content_hash() == b.content_hash()
