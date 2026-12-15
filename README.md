# Humtaar

**Your own project memory across every AI assistant.**

Humtaar (from the Urdu *hum*, together, and *taar*, thread) gathers your AI conversations, notes and files in one private place on your computer, so you can find what you discussed and, soon, hand any assistant the context of a project without explaining it again.

> **Status:** early development (milestone 2). Importing, capture and search by keyword and by meaning work. Project context packs, a local MCP server for assistants and a web UI are next.

## Private by design

- Everything is stored on your computer. Nothing is sent to a Humtaar server; there isn't one.
- Your originals are never changed. When a note or conversation changes, Humtaar keeps a new version alongside the old one.
- Meaning search runs a small model on your own computer. Its files (about 240 MB) are downloaded once from Hugging Face the first time you import something; your text is never sent anywhere.
- API keys, when model features arrive, are kept in your system keychain, never in files.
- Data lives in your user data folder (on Linux `~/.local/share/humtaar`), never inside this repository.

## Install

Requires Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ahmadmasood43/humtaar.git
cd humtaar
uv sync
```

## Try it with the demo data

The `examples/` folder holds a made-up ChatGPT export, Claude export and notes folder. Use a separate data folder so the demo stays apart from your own data:

```bash
export HUMTAAR_DATA_DIR=/tmp/humtaar-demo
uv run humtaar import examples/chatgpt/conversations.json examples/claude/conversations.json
uv run humtaar notes add examples/notes
uv run humtaar search "map tiles"
uv run humtaar search "which database did I choose"
uv run humtaar show 3
uv run humtaar status
```

The second search finds the storage decision by meaning, though it shares no words with it; those results are marked `(by meaning)`.

When you are done: `rm -rf /tmp/humtaar-demo` and `unset HUMTAAR_DATA_DIR`.

## Use it with your own data

1. Export your chats:
   - **ChatGPT:** Settings → Data controls → Export data. The link arrives by email.
   - **Claude:** Settings → Privacy → Export data. The link arrives by email.
2. Import the zip files you downloaded. Importing again later only adds what is new or changed:

   ```bash
   uv run humtaar import ~/Downloads/chatgpt-export.zip ~/Downloads/claude-export.zip
   ```

   With two accounts of the same assistant, name them: `--label "ChatGPT (work)"`.
3. Add notes folders, such as an Obsidian vault, and re-read them whenever you like:

   ```bash
   uv run humtaar notes add ~/Documents/vault
   uv run humtaar notes sync
   ```

## Commands

| Command | What it does |
|---|---|
| `humtaar import <export>...` | Import ChatGPT or Claude exports (zip, folder or `conversations.json`) |
| `humtaar notes add <folder>` / `notes sync` | Add a Markdown notes folder / re-read all of them |
| `humtaar capture "text"` | Save a thought |
| `humtaar capture "why it matters" --link <url>` | Save a link with your note (the page is not fetched) |
| `humtaar capture "note" --file <path>` | Save a copy of a file; text and PDF files become searchable |
| `humtaar search "<words>"` | Search everything by keyword and meaning (`--source`, `--since YYYY-MM-DD`, `--keyword-only`) |
| `humtaar index` | Prepare meaning search for anything not yet prepared (imports do this automatically) |
| `humtaar show <id>` | Show an item (`--version N` for an earlier version) |
| `humtaar delete <id>` | Permanently delete an item and all its versions |
| `humtaar status` | What is imported and where it is stored |
| `humtaar key set` | Store your Anthropic API key in the system keychain |

## Search

Every search combines two methods and merges their rankings:

- **Keyword:** finds the words you typed (common words such as "the" or "mera" are ignored).
- **Meaning:** finds passages that say something similar in other words, also across languages: a question in Urdu can find an English answer.

The default model is small so it runs on any laptop. It handles English and Urdu script well and Roman Urdu poorly; keyword search still finds Roman Urdu words you remember. To change the model or turn meaning search off, create `~/.config/humtaar/config.toml`:

```toml
[search]
meaning = true
embedding_model = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
max_meaning_distance = 0.8   # lower = stricter
```

After changing the model, run `humtaar index`.

## What gets imported from chat exports

- Only the messages you and the assistant exchanged. System messages, tool calls, tool output and the model's hidden reasoning are skipped.
- For ChatGPT, only the branch of each conversation you last saw, not abandoned edits.
- For Claude, attachments' text is kept (shortened when long).

## Development

```bash
uv run python -I -m pytest -q
git config core.hooksPath .githooks
```

The second line turns on a pre-push check that refuses to publish anything that looks like a secret, a database, a chat export or private notes. Please keep it on.

## Licence

MIT. See [LICENSE](LICENSE).
