import json

from humtaar import embeddings, library, search


def test_meaning_search_finds_text_without_shared_words(conn, embedder):
    note = library.capture_text(conn, "We picked SQLite with litestream backups")
    library.capture_text(conn, "Bought apples and pears")
    embeddings.index_pending(conn, embedder)

    assert search.search(conn, "database") == [], "no shared words, so keyword search finds nothing"
    hits = search.search(conn, "database", embedder=embedder)
    assert [h.item_id for h in hits] == [note]
    assert hits[0].matched == "meaning"


def test_passage_found_both_ways_is_marked_both(conn, embedder):
    item = library.capture_text(conn, "Postgres: too much")
    embeddings.index_pending(conn, embedder)
    (hit,) = search.search(conn, "postgres", embedder=embedder)
    assert hit.item_id == item and hit.matched == "both"


def test_unrelated_text_is_not_returned_by_meaning(conn, embedder):
    library.capture_text(conn, "Bought apples and pears")
    embeddings.index_pending(conn, embedder)
    assert search.search(conn, "database", embedder=embedder) == []


def test_filters_apply_to_meaning_matches(conn, embedder, examples):
    library.import_export(conn, examples / "chatgpt" / "conversations.json")
    library.import_export(conn, examples / "claude" / "conversations.json")
    embeddings.index_pending(conn, embedder)
    hits = search.search(conn, "database", embedder=embedder, source_kind="claude")
    assert {h.source_label for h in hits} == {"Claude"}
    assert search.search(conn, "database", embedder=embedder, since="2027-01-01") == []


def test_meaning_search_without_vectors_falls_back_to_keywords(conn, embedder):
    item = library.capture_text(conn, "Postgres was too much")
    assert [h.item_id for h in search.search(conn, "postgres", embedder=embedder)] == [item]
    assert embedder.calls == [], "no vectors yet, so the query is not embedded"


def test_a_growing_conversation_only_embeds_new_messages(conn, embedder, examples, tmp_path):
    data = json.loads((examples / "claude" / "conversations.json").read_text(encoding="utf-8"))
    path = tmp_path / "conversations.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    library.import_export(conn, path)
    first = embeddings.index_pending(conn, embedder)

    data[0]["chat_messages"].append({"sender": "human", "created_at": "2026-10-07T10:00:00Z",
                                     "text": "Demo moved to December 5."})
    path.write_text(json.dumps(data), encoding="utf-8")
    library.import_export(conn, path)
    assert first > 1 and embeddings.index_pending(conn, embedder) == 1


def test_deleting_an_item_removes_its_vectors_and_index_entries(conn, embedder):
    keep = library.capture_text(conn, "Keep this storage note")
    gone = library.capture_text(conn, "Private plan about the database")
    embeddings.index_pending(conn, embedder)
    before = conn.execute("SELECT count(*) FROM vectors").fetchone()[0]

    library.delete_item(conn, gone)
    assert conn.execute("SELECT count(*) FROM vectors").fetchone()[0] == before - 1
    assert conn.execute("SELECT count(*) FROM passages_fts WHERE passages_fts MATCH 'private'").fetchone()[0] == 0
    assert [h.item_id for h in search.search(conn, "database", embedder=embedder)] == [keep]


def test_common_words_do_not_match_everything(conn):
    item = library.capture_text(conn, "Tax forms are due in April")
    library.capture_text(conn, "This is for my weekend trip")
    assert [h.item_id for h in search.search(conn, "where is my tax form")] == [item]
    assert len(search.search(conn, "this")) == 1, "a query of only common words still searches"
