from humtaar import quotes

TEXT = "Update: I’ve decided to drop  Postgres.\nI'll use SQLite with Litestream backups."


def span_text(quote):
    span = quotes.find_span(quote, TEXT)
    return TEXT[span[0]:span[1]] if span else None


def test_exact_and_forgiven_differences_map_to_original_offsets():
    assert span_text("drop  Postgres") == "drop  Postgres"
    assert span_text("I've decided to drop postgres") == "I’ve decided to drop  Postgres"
    assert span_text('"use SQLite with Litestream backups"') == "use SQLite with Litestream backups"


def test_ellipsis_spans_the_skipped_text_in_order():
    assert span_text("decided to drop ... Litestream backups") == \
        "decided to drop  Postgres.\nI'll use SQLite with Litestream backups"
    assert span_text("Litestream … decided") is None, "fragments must appear in order"


def test_invented_or_trivial_quotes_are_rejected():
    assert span_text("We will use MongoDB") is None
    assert span_text("drop") is None, "too short to prove anything"
    assert span_text("I’ve decided to drop Postgres entirely") is None
