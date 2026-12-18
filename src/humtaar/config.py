"""Settings, read from config.toml in the config folder. Never holds keys.

Example ~/.config/humtaar/config.toml:

    [search]
    meaning = true
    embedding_model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    max_meaning_distance = 0.8

    [models]
    # Which model does each job. A Claude model id (with your key or `ant auth login`),
    # "local:NAME" for a model served on this computer (Ollama, LM Studio, llama.cpp),
    # or "assistant" to let a connected assistant do it through MCP (a Claude subscription).
    default = "claude-haiku-5-5"
    extraction = ""     # empty: use default
    links = ""
    answers = ""
    extraction_effort = "medium"
    batch_from = 20     # use the Batch API when this many requests are waiting
    local_url = "http://127.0.0.1:11434/v1"   # an OpenAI-compatible server on this computer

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


DEFAULT_MODEL = "claude-haiku-5-5"

# The jobs a model can do, and what each one is, for settings screens.
TASKS = {
    "extraction": "Find decisions, open questions and more in your chats and notes",
    "links": "Judge whether two claims repeat each other or one settles the other",
    "answers": "Answer your questions from your library, with citations",
}


@dataclass(frozen=True)
class ModelsConfig:
    default: str = DEFAULT_MODEL
    extraction: str = ""
    links: str = ""
    answers: str = ""
    extraction_effort: str = "medium"
    batch_from: int = 20
    local_url: str = "http://127.0.0.1:11434/v1"

    def for_task(self, task: str) -> str:
        if task not in TASKS:
            raise ValueError(f"Unknown task {task}; one of {', '.join(TASKS)}")
        return (getattr(self, task) or self.default or DEFAULT_MODEL).strip()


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
    return _parse(data)


def _parse(data: dict) -> Config:
    return Config(search=_section(SearchConfig, data.get("search", {})),
                  models=_section(ModelsConfig, data.get("models", {})),
                  sync=_sync_section(data.get("sync", {})))


def _sync_section(values: dict) -> SyncConfig:
    if "export_folders" in values:
        values = {**values, "export_folders": tuple(values["export_folders"])}
    return _section(SyncConfig, values)


_SETTABLE = {"models": {"default", *TASKS}}


def set_value(section: str, key: str, value: str) -> Path:
    """Set one string setting in config.toml, keeping everything else in the file as it is."""
    if key not in _SETTABLE.get(section, set()):
        raise ValueError(f"{section}.{key} cannot be set this way")
    if any(c in value for c in '"\\\n'):
        raise ValueError("A model name cannot contain quotes, backslashes or line breaks")
    path = config_file()
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    line = f'{key} = "{value}"'
    start = next((i for i, l in enumerate(lines) if l.strip() == f"[{section}]"), None)
    if start is None:
        lines += ([""] if lines else []) + [f"[{section}]", line]
    else:
        end = next((i for i in range(start + 1, len(lines)) if lines[i].lstrip().startswith("[")), len(lines))
        for i in range(start + 1, end):
            if lines[i].split("=", 1)[0].strip() == key and "=" in lines[i]:
                lines[i] = line
                break
        else:
            while end > start + 1 and not lines[end - 1].strip():
                end -= 1
            lines.insert(end, line)
    text = "\n".join(lines) + "\n"
    _parse(tomllib.loads(text))  # never write a file that would not load
    path.write_text(text, encoding="utf-8")
    return path
