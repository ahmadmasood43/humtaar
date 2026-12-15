"""The pre-push hook must block private material from reaching the public repo."""

import importlib.machinery
import importlib.util
import subprocess
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[1] / ".githooks" / "pre-push"
ZERO = "0" * 40


def load_hook():
    loader = importlib.machinery.SourceFileLoader("pre_push", str(HOOK))
    spec = importlib.util.spec_from_loader("pre_push", loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


hook = load_hook()


@pytest.fixture
def repo(tmp_path):
    def git(*args):
        return subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True, text=True).stdout

    git("init", "-q", "-b", "main")
    git("config", "user.name", "test")
    git("config", "user.email", "test@example.invalid")
    git("config", "commit.gpgsign", "false")

    def commit(files: dict[str, str]) -> str:
        for name, text in files.items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            git("add", "-f", name)
        git("commit", "-q", "-m", "change")
        return git("rev-parse", "HEAD").strip()

    commit.root = tmp_path
    return commit


def push(repo, sha):
    return hook.main([f"refs/heads/main {sha} refs/heads/main {ZERO}"], cwd=repo.root)


def test_public_code_passes(repo):
    sha = repo({"src/app.py": "print('hello')\n", "examples/chatgpt/conversations.json": "[]",
                "examples/notes/plan.md": "# Demo\n"})
    assert push(repo, sha) == 0


@pytest.mark.parametrize("path", [
    "docs/PRODUCT_SPEC.md", "GLOSSARY.md", "private/notes.txt", "phase0/PROTOCOL.md",
    ".env", "config/.env.local", "data/humtaar.sqlite", "export.zip",
    "conversations.json", "phase0/usage_log_p1.csv", "out/2026-review.csv", "notes/p1.md",
])
def test_private_paths_are_blocked(repo, path, capsys):
    sha = repo({path: "x\n"})
    assert push(repo, sha) == 1
    assert path in capsys.readouterr().err


def test_private_file_in_an_earlier_commit_is_still_blocked(repo):
    repo({"docs/spec.md": "plan\n"})
    subprocess.run(["git", "rm", "-q", "docs/spec.md"], cwd=repo.root, check=True)
    sha = repo({"src/app.py": "x = 1\n"})
    assert push(repo, sha) == 1, "deleting it later does not remove it from history"


def test_secrets_in_content_are_blocked(repo):
    fake_key = "sk-ant-" + "a1B2" * 8  # built at runtime so this file holds no key
    sha = repo({"src/config.py": f"KEY = '{fake_key}'\n"})
    assert push(repo, sha) == 1


def test_denylisted_strings_are_blocked(repo):
    (repo.root / "private").mkdir()
    (repo.root / "private" / "push-denylist.txt").write_text("# comment\nsomeone@private.invalid\n")
    sha = repo({"README.md": "Contact: Someone@Private.invalid\n"})
    assert push(repo, sha) == 1


def test_deleting_a_remote_branch_is_allowed(repo):
    repo({"docs/spec.md": "plan\n"})
    assert hook.main([f"(delete) {ZERO} refs/heads/old {'1' * 40}"], cwd=repo.root) == 0
