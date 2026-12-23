import hashlib
import re
import threading
from pathlib import Path

import numpy as np
import pytest

from humtaar import cli, db, embeddings

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"

# Words that mean the same thing to the fake embedder.
CONCEPTS = {
    "database": "storage", "sqlite": "storage", "postgres": "storage", "storage": "storage",
    "store": "storage", "data": "storage",
    "deadline": "due", "demo": "due", "due": "due",
}


class FakeEmbedder:
    """Bag-of-concepts vectors: deterministic, instant and offline."""

    name = "fake-embedder"

    def __init__(self):
        self.calls: list[str] = []

    def embed(self, texts):
        self.calls.extend(texts)
        out = []
        for text in texts:
            v = np.zeros(64, dtype=np.float32)
            for word in re.findall(r"\w+", text.lower()):
                key = CONCEPTS.get(word, word)
                v[int(hashlib.md5(key.encode()).hexdigest(), 16) % 64] += 1
            v /= np.linalg.norm(v) or 1.0
            out.append(v.tobytes())
        return out


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    """Every test gets its own folders and never downloads a model."""
    monkeypatch.setenv("HUMTAAR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("HUMTAAR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("HUMTAAR_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(embeddings, "FastEmbedder", lambda name: FakeEmbedder())
    # Opening the app would sync the real ~/.claude and ~/Downloads of whoever runs the tests.
    monkeypatch.setattr(cli, "start_syncing", lambda settings, embedder: threading.Event())


@pytest.fixture
def examples() -> Path:
    return EXAMPLES


@pytest.fixture
def conn():
    c = db.connect()
    yield c
    c.close()


@pytest.fixture
def embedder():
    return FakeEmbedder()
