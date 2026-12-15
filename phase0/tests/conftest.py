from pathlib import Path

import pytest

from phase0 import store

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fixtures() -> Path:
    return FIXTURES


@pytest.fixture
def conn(tmp_path, monkeypatch):
    monkeypatch.setenv("HUMTAAR_DATA", str(tmp_path / "data"))
    c = store.connect()
    yield c
    c.close()


@pytest.fixture
def loaded(conn, fixtures):
    store.ingest(conn, fixtures / "chatgpt" / "conversations.json")
    store.ingest(conn, fixtures / "claude" / "conversations.json")
    return conn
