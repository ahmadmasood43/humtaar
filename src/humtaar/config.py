"""Settings, read from config.toml in the config folder. Never holds keys.

Example ~/.config/humtaar/config.toml:

    [search]
    meaning = true
    embedding_model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    max_meaning_distance = 0.8

    [models]
    extraction = "claude-haiku-5-5"
    extraction_effort = "medium"
    batch_from = 20     # use the Batch API when this many requests are waiting

    [sync]
    claude_code = true
    claude_code_dir = "~/.claude/projects"
    settle_minutes = 10
    export_folders = ["~/Downloads"]
    interval_seconds = 60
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
class ModelsConfig:
    extraction: str = "claude-haiku-5-5"
    extraction_effort: str = "medium"
    batch_from: int = 20


@dataclass(frozen=True)
class SyncConfig:
    claude_code: bool = True
    claude_code_dir: str = "~/.claude/projects"
    # Sessions changed in the last few minutes may still be in use; they wait.
    settle_minutes: int = 10
    export_folders: tuple[str, ...] = ("~/Downloads",)
    interval_seconds: int = 60


@dataclass(frozen=True)
class Config:
    search: SearchConfig = SearchConfig()
    models: ModelsConfig = ModelsConfig()
    sync: SyncConfig = SyncConfig()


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
    return Config(search=_section(SearchConfig, data.get("search", {})),
                  models=_section(ModelsConfig, data.get("models", {})),
                  sync=_sync_section(data.get("sync", {})))


def _sync_section(values: dict) -> SyncConfig:
    if "export_folders" in values:
        values = {**values, "export_folders": tuple(values["export_folders"])}
    return _section(SyncConfig, values)
