import json
import shutil

import pytest

from humtaar import library, paths, search


def test_reimporting_the_same_export_changes_nothing(conn, examples):
    _, first = library.import_export(conn, examples / "chatgpt" / "conversations.json")
    _, again = library.import_export(conn, examples / "chatgpt" / "conversations.json")
    assert (first.added, again.added, again.unchanged) == (2, 0, 2)


def test_a_changed_conversation_gets_a_new_version_and_keeps_the_old_one(conn, examples, tmp_path):
    data = json.loads((examples / "claude" / "conversations.json").read_text(encoding="utf-8"))
    path = tmp_path / "conversations.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    _, r1 = library.import_export(conn, path)
    item_id = r1.item_ids[0]

    data[0]["chat_messages"].append({"sender": "human", "created_at": "2026-10-07T10:00:00Z",
                                     "text": "Demo moved to December 5 because of the flu."})
    path.write_text(json.dumps(data), encoding="utf-8")
    _, r2 = library.import_export(conn, path)
    assert r2.updated == 1

    current = library.get_item(conn, item_id)
    assert current["version"]["number"] == 2 and current["n_versions"] == 2
    old = library.get_item(conn, item_id, version=1)
    assert "flu" not in "\n".join(m["text"] for m in old["messages"])
    assert [h.item_id for h in search.search(conn, "flu")] == [item_id]
    rows = conn.execute("SELECT DISTINCT version_id FROM search_index WHERE item_id = ?", (item_id,)).fetchall()
    assert [r[0] for r in rows] == [current["version"]["id"]], "only the current version is searchable"


def test_notes_folder_versions_missing_files_and_return(conn, examples, tmp_path):
    folder = tmp_path / "vault"
    shutil.copytree(examples / "notes", folder)
    report = library.add_notes_folder(conn, folder)
    assert report.added == 2

    plan = folder / "trailhead-plan.md"
    plan.write_text(plan.read_text(encoding="utf-8") + "\n- Decided: passkeys.\n", encoding="utf-8")
    (folder / "trips" / "2026-11-weekend.md").unlink()
    (report,) = [r for _, r in library.sync_all_notes(conn)]
    assert (report.updated, report.missing) == (1, 1)
    assert search.search(conn, "ridge loop") == []
    assert len(search.search(conn, "ridge loop", include_missing=True)) == 1

    (folder / "trips" / "2026-11-weekend.md").write_text(
        (examples / "notes" / "trips" / "2026-11-weekend.md").read_text(encoding="utf-8"), encoding="utf-8")
    (report,) = [r for _, r in library.sync_all_notes(conn)]
    assert report.unchanged == 2 and report.missing == 0
    assert len(search.search(conn, "ridge loop")) == 1


def test_notes_folders_with_the_same_name_stay_separate(conn, examples, tmp_path):
    for parent in ("a", "b"):
        shutil.copytree(examples / "notes", tmp_path / parent / "vault")
        library.add_notes_folder(conn, tmp_path / parent / "vault")
    library.add_notes_folder(conn, tmp_path / "a" / "vault")  # adding again reuses the source
    labels = [r["label"] for r in conn.execute("SELECT label FROM sources ORDER BY id")]
    assert labels == ["vault", "vault (2)"]
    assert conn.execute("SELECT count(*) FROM items").fetchone()[0] == 4


def test_capture_text_link_and_file(conn, tmp_path):
    t = library.capture_text(conn, "Idea: show elevation profiles on trail pages")
    link = library.capture_link(conn, "https://example.com/elevation", note="good charting approach")
    doc = tmp_path / "budget.txt"
    doc.write_text("Hosting quote: 12 dollars a month", encoding="utf-8")
    f = library.capture_file(conn, doc, note="from the provider")

    assert {h.item_id for h in search.search(conn, "elevation")} == {t, link}
    assert [h.item_id for h in search.search(conn, "hosting quote")] == [f]
    stored = library.get_item(conn, f)["version"]["uri"]
    assert stored.startswith(paths.blob_dir().as_uri())
    with pytest.raises(ValueError):
        library.capture_link(conn, "javascript:alert(1)")


def test_delete_removes_versions_search_entries_and_the_stored_file(conn, tmp_path):
    doc = tmp_path / "secret.txt"
    doc.write_text("very private plan", encoding="utf-8")
    item_id = library.capture_file(conn, doc)
    blob = list(paths.blob_dir().iterdir())
    assert len(blob) == 1

    library.delete_item(conn, item_id)
    assert search.search(conn, "private plan") == []
    assert conn.execute("SELECT count(*) FROM versions WHERE item_id = ?", (item_id,)).fetchone()[0] == 0
    assert not blob[0].exists()
    with pytest.raises(KeyError):
        library.get_item(conn, item_id)


def test_search_is_safe_with_fts_syntax_and_filters_by_source(conn, examples):
    library.import_export(conn, examples / "chatgpt" / "conversations.json")
    library.import_export(conn, examples / "claude" / "conversations.json")
    titles = [h.title for h in search.search(conn, 'Postgres" OR (NOT) AND*')]
    assert set(titles[:2]) == {"Trailhead backend stack", "Trailhead: simplify storage"}
    assert [h.title for h in search.search(conn, "Postgres", source_kind="claude")] == ["Trailhead: simplify storage"]
    assert search.search(conn, "Postgres", since="2027-01-01") == []
