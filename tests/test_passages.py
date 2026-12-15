import sqlite3

from humtaar import db, passages


def test_split_keeps_exact_offsets_and_size_limit():
    text = ("First paragraph about storage. " * 12) + "\n\n" + ("Second one, about maps! " * 30) + "x" * 900
    pieces = passages.split(text)
    assert len(pieces) > 3
    for offset, piece in pieces:
        assert text[offset:offset + len(piece)] == piece
        assert 0 < len(piece) <= passages.MAX_CHARS
    joined = "".join(p for _, p in pieces)
    assert joined.replace(" ", "").replace("\n", "") == text.replace(" ", "").replace("\n", "")


def test_split_prefers_paragraphs_then_urdu_sentence_ends():
    para = "a" * 400 + "\n\n" + "b" * 400
    assert [p[:1] for _, p in passages.split(para)] == ["a", "b"]
    urdu = ("یہ ایک جملہ ہے۔ " * 60).strip()
    assert all(p.endswith("۔") for _, p in passages.split(urdu))


def test_short_and_empty_text():
    assert passages.split("hello") == [(0, "hello")]
    assert passages.split("   \n ") == []


def test_migrating_a_version_1_database_builds_passages(tmp_path):
    path = tmp_path / "old.sqlite"
    old = sqlite3.connect(path)
    old.executescript(f"BEGIN; {db.MIGRATIONS[0]}; PRAGMA user_version = 1; COMMIT;")
    old.executescript("""
        INSERT INTO sources (id, kind, label, created_at) VALUES (1, 'capture', 'Quick capture', 'x');
        INSERT INTO items (id, source_id, external_id, kind, first_seen_at) VALUES (1, 1, 'a', 'capture', 'x');
        INSERT INTO versions (id, item_id, number, content_hash, title, body, recorded_at)
            VALUES (1, 1, 1, 'h', 'Old note', 'Remember the litestream backups', 'x');
        UPDATE items SET current_version_id = 1;
    """)
    old.close()

    conn = db.connect(path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == len(db.MIGRATIONS)
    row = conn.execute("SELECT title FROM passages_fts WHERE passages_fts MATCH 'litestream'").fetchone()
    assert row["title"] == "Old note"
    conn.close()
