"""Vectors for meaning search, computed on this computer.

The model runs locally on the CPU. Its files are downloaded once, the first
time they are needed; no text ever leaves the computer. Vectors are stored per
distinct passage text, so a conversation that grows only needs its new
messages embedded.
"""

from __future__ import annotations

import sqlite3
import threading
from typing import Callable, Protocol

import numpy as np

from . import paths
from .config import SearchConfig


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> list[bytes]:
        """One float32 vector per text, as bytes."""


class FastEmbedder:
    def __init__(self, model_name: str):
        self.name = model_name
        self._model = None
        self._lock = threading.Lock()  # the app searches while it indexes in the background

    def _load(self):
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(self.name, cache_dir=str(paths.model_dir()))
        return self._model

    def embed(self, texts: list[str]) -> list[bytes]:
        with self._lock:
            vectors = self._load().embed(texts, batch_size=64)
            return [np.asarray(v, dtype=np.float32).tobytes() for v in vectors]


def default_embedder(settings: SearchConfig) -> Embedder | None:
    return FastEmbedder(settings.embedding_model) if settings.meaning else None


def has_vectors(conn: sqlite3.Connection, model: str) -> bool:
    return conn.execute("SELECT 1 FROM vectors WHERE model = ? LIMIT 1", (model,)).fetchone() is not None


def pending_count(conn: sqlite3.Connection, model: str) -> int:
    return conn.execute(
        """SELECT count(DISTINCT p.text_hash) FROM passages p
           LEFT JOIN vectors v ON v.model = ? AND v.text_hash = p.text_hash
           WHERE v.text_hash IS NULL AND p.text != ''""",
        (model,),
    ).fetchone()[0]


def remove_orphans(conn: sqlite3.Connection) -> int:
    """Delete vectors of text no longer in any Passage (deleted or superseded)."""
    return conn.execute(
        "DELETE FROM vectors WHERE text_hash NOT IN (SELECT text_hash FROM passages)"
    ).rowcount


def index_pending(
    conn: sqlite3.Connection,
    embedder: Embedder,
    *,
    batch: int = 256,
    progress: Callable[[int, int], None] | None = None,
) -> int:
    """Embed every Passage text that has no vector for this model yet.

    Commits after each batch, so stopping part-way keeps what was done.
    Returns how many texts were embedded.
    """
    total = pending_count(conn, embedder.name)
    done = 0
    while True:
        rows = conn.execute(
            """SELECT p.text_hash, min(p.text) AS text FROM passages p
               LEFT JOIN vectors v ON v.model = ? AND v.text_hash = p.text_hash
               WHERE v.text_hash IS NULL AND p.text != ''
               GROUP BY p.text_hash LIMIT ?""",
            (embedder.name, batch),
        ).fetchall()
        if not rows:
            break
        vectors = embedder.embed([r["text"] for r in rows])
        with conn:
            conn.executemany(
                "INSERT OR REPLACE INTO vectors (model, text_hash, embedding) VALUES (?, ?, ?)",
                [(embedder.name, r["text_hash"], v) for r, v in zip(rows, vectors)],
            )
        done += len(rows)
        if progress:
            progress(done, total)
    with conn:
        remove_orphans(conn)
    return done


def clear(conn: sqlite3.Connection, model: str | None = None) -> None:
    with conn:
        if model is None:
            conn.execute("DELETE FROM vectors")
        else:
            conn.execute("DELETE FROM vectors WHERE model = ?", (model,))
