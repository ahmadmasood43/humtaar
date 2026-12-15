from humtaar import cli, keys


def run(capsys, *args):
    code = cli.main(list(args))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_demo_walkthrough(capsys, examples):
    code, out, _ = run(capsys, "import", str(examples / "chatgpt" / "conversations.json"),
                       str(examples / "claude" / "conversations.json"))
    assert code == 0 and "2 added" in out and "1 added" in out
    assert run(capsys, "notes", "add", str(examples / "notes"))[0] == 0

    code, out, _ = run(capsys, "search", "MapTiler tiles")
    assert code == 0 and "Trailhead" in out

    code, out, _ = run(capsys, "show", "3")
    assert code == 0 and "Trailhead: simplify storage" in out and "You (" in out

    code, out, _ = run(capsys, "status")
    assert "ChatGPT  (chatgpt): 2 items" in out and "Anthropic API key: not set" in out


def test_errors_are_short_messages_not_tracebacks(capsys, tmp_path):
    code, _, err = run(capsys, "import", str(tmp_path / "nothing.txt"))
    assert code == 1 and err.startswith("Error: Not a zip")
    code, _, err = run(capsys, "show", "999")
    assert code == 1 and "No item #999" in err


def test_capture_and_delete(capsys):
    code, out, _ = run(capsys, "capture", "Try passkeys for login")
    assert code == 0 and "Captured as #1" in out
    assert run(capsys, "delete", "1", "--yes")[0] == 0
    assert "No matches" in run(capsys, "search", "passkeys")[1]


def test_key_falls_back_to_environment(monkeypatch):
    monkeypatch.setattr(keys.keyring, "get_password", lambda *a: None)
    assert keys.get_key("anthropic") is None
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-value")
    assert keys.get_key("anthropic") == "test-value"
    assert keys.key_source("anthropic") == "environment variable ANTHROPIC_API_KEY"
