import pytest

from fake_claude import DEMO_SCRIPTS, FakeClaude
from humtaar import cli, cli_claims


@pytest.fixture
def claude(monkeypatch):
    fake = FakeClaude(DEMO_SCRIPTS)
    monkeypatch.setattr(cli_claims, "make_client", lambda *a, **k: fake)
    return fake


def run(capsys, *args):
    code = cli.main(list(args))
    out = capsys.readouterr()
    return code, out.out, out.err


@pytest.fixture
def imported(capsys, examples):
    run(capsys, "import", str(examples / "chatgpt" / "conversations.json"),
        str(examples / "claude" / "conversations.json"))


def test_full_flow(capsys, claude, imported):
    code, out, _ = run(capsys, "extract", "--dry-run")
    assert code == 0 and "3 requests waiting" in out and "Estimated cost" in out
    assert claude.prompts == [], "a dry run sends nothing"

    code, out, _ = run(capsys, "extract")
    assert code == 0 and "3 of 3 requests done" in out and "1 dropped (quote not found" in out
    assert "Everything is extracted." in run(capsys, "extract")[1]

    out = run(capsys, "projects")[1]
    assert "1 candidate project(s)" in out
    assert '"Trailhead app": 2 items' in run(capsys, "projects", "candidates")[1]
    code, out, _ = run(capsys, "projects", "accept", "Trailhead app", "--as", "Trailhead")
    assert code == 0 and '2 segments now belong to "Trailhead"' in out

    out = run(capsys, "projects", "show", "Trailhead")[1]
    assert "Decisions" in out and "Trailhead drops Postgres." in out and "Commitments" in out

    out = run(capsys, "review")[1]
    first_ref = out.split()[0]
    assert first_ref.startswith("c") and "new decision in Trailhead" in out

    out = run(capsys, "claim", "show", first_ref)[1]
    assert "version 1 (current version)" in out and "projects: Trailhead" in out
    assert run(capsys, "claim", "confirm", first_ref)[0] == 0
    assert first_ref not in run(capsys, "review")[1].split()

    out = run(capsys, "claims", "--type", "open_question")[1]
    assert "assistant only" in out and "medium confidence" in out
    assert "Understanding:" in run(capsys, "status")[1]


def test_segment_move(capsys, claude, imported):
    run(capsys, "extract")
    run(capsys, "projects", "add", "Hiking")
    code, out, _ = run(capsys, "segment", "move", "s1", "--to", "Hiking")
    assert code == 0
    assert "Hiking (accepted)" in run(capsys, "segment", "show", "s1")[1]
    code, _, err = run(capsys, "segment", "move", "s1")
    assert code == 1 and "--to PROJECT" in err


def test_batch_round_trip(capsys, claude, imported):
    code, out, _ = run(capsys, "extract", "--batch")
    assert code == 0 and "as batch batch-1" in out
    out = run(capsys, "extract")[1]
    assert "still processing" in out
    claude.ended.add("batch-1")
    out = run(capsys, "extract")[1]
    assert "Batch results:" in out and "3 of 3 requests done" in out


def test_expensive_runs_ask_first(capsys, claude, imported, monkeypatch):
    monkeypatch.setattr(cli_claims, "CONFIRM_ABOVE_USD", 0.0)
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    out = run(capsys, "extract", "--now")[1]
    assert "Cancelled." in out and claude.prompts == []
    assert "3 of 3" in run(capsys, "extract", "--now", "--yes")[1]


def test_unknown_ids_are_short_errors(capsys, claude):
    code, _, err = run(capsys, "claim", "show", "c99")
    assert code == 1 and "No claim c99" in err
    code, _, err = run(capsys, "projects", "show", "Nope")
    assert code == 1 and 'No project named "Nope"' in err
