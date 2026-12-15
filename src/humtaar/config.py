"""Settings, read from config.toml in the config folder. Never holds keys.

Example ~/.config/humtaar/config.toml:

    [search]
    meaning = true
    embedding_model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    max_meaning_distance = 0.8
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

from . import paths

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@dataclass(frozen=True)
class SearchConfig:
    meaning: bool = True
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    # Cosine distance above which a passage counts as unrelated. With the default model,
    # related text measured 0.6-0.75 and unrelated text 0.85 or more.
    max_meaning_distance: float = 0.8


@dataclass(frozen=True)
class Config:
    search: SearchConfig = SearchConfig()


def config_file() -> Path:
    return paths.config_dir() / "config.toml"


def _section(cls, values: dict):
    known = {f.name: f for f in fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"Unknown setting(s) in {config_file()}: {', '.join(sorted(unknown))}")
    return cls(**values)


def load() -> Config:
    path = config_file()
    if not path.exists():
        return Config()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path} is not valid TOML: {exc}") from exc
    return Config(search=_section(SearchConfig, data.get("search", {})))
