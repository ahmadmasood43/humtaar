from pathlib import Path

import pytest

from humtaar import db

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    """Every test gets its own data and config folders, never the real ones."""
    monkeypatch.setenv("HUMTAAR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("HUMTAAR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture
def examples() -> Path:
    return EXAMPLES


@pytest.fixture
def conn():
    c = db.connect()
    yield c
    c.close()
