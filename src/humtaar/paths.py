"""Where Humtaar keeps data and settings. Never inside a code repository."""

from __future__ import annotations

import os
from pathlib import Path

from platformdirs import user_cache_path, user_config_path, user_data_path


def _private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def data_dir() -> Path:
    override = os.environ.get("HUMTAAR_DATA_DIR")
    return _private_dir(Path(override).expanduser() if override else user_data_path("humtaar"))


def config_dir() -> Path:
    override = os.environ.get("HUMTAAR_CONFIG_DIR")
    return _private_dir(Path(override).expanduser() if override else user_config_path("humtaar"))


def db_path() -> Path:
    return data_dir() / "humtaar.sqlite"


def blob_dir() -> Path:
    return _private_dir(data_dir() / "blobs")


def model_dir() -> Path:
    """Downloaded model files. Safe to delete; they are downloaded again when needed."""
    override = os.environ.get("HUMTAAR_CACHE_DIR")
    root = Path(override).expanduser() if override else user_cache_path("humtaar")
    return _private_dir(root / "models")
