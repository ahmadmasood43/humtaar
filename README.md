# Humtaar

**Your own project memory across every AI assistant.**

Humtaar (from the Urdu *hum*, together, and *taar*, thread) gathers your AI conversations, notes and files in one private place on your computer, so you can find what you discussed and, soon, hand any assistant the context of a project without explaining it again.

> **Status:** early development (milestone 3). Importing, capture, search by keyword and meaning, and finding decisions, commitments and open questions per project all work. Project context packs, a local MCP server for assistants and a web UI are next.

## Private by design

- Everything is stored on your computer. Nothing is sent to a Humtaar server; there isn't one.
- Your originals are never changed. When a note or conversation changes, Humtaar keeps a new version alongside the old one.
- Meaning search runs a small model on your own computer. Its files (about 240 MB) are downloaded once from Hugging Face the first time you import something; your text is never sent anywhere.
- Finding decisions and other claims uses Claude with **your own** Anthropic account. Text is sent only when you run `humtaar extract`, which shows the cost and asks first. Keys are kept in your system keychain, never in files.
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
| `humtaar extract` | Find claims and topics with Claude (`--dry-run`, `--now`, `--batch`) |
| `humtaar projects` | Projects and candidate projects (`add`, `show`, `candidates`, `accept`, `dismiss`, `rename`, `archive`, `delete`) |
| `humtaar claims` | List claims (`--project`, `--personal`, `--type decision`) |
| `humtaar claim show\|confirm\|reject\|edit\|keep <cID>` | Look at or review one claim |
| `humtaar segment show\|move\|accept\|reject <sID>` | Change which project a segment belongs to |
| `humtaar review` | What needs your judgement |
| `humtaar status` | What is imported and where it is stored |
| `humtaar key set` / `key status` | Store your Anthropic API key in the system keychain |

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

## Find decisions, commitments and open questions

`humtaar extract` sends your items to Claude (Haiku 5.5 by default) and keeps, for each one:

- **segments**: stretches about one topic, so a chat that drifts between two projects is split between them;
- **claims**: decisions, open questions, constraints, commitments, progress, preferences, ideas and facts. Each claim cites a quote, and the quote must be found word for word in your original, or the claim is dropped. Something only the assistant suggested is never recorded as your decision.

You need an Anthropic account for this ([console.anthropic.com](https://console.anthropic.com), billed per use, separate from a Claude.ai subscription). Either sign in with `ant auth login`, or store an API key with `humtaar key set`.

```bash
uv run humtaar extract --dry-run     # how much it would cost
uv run humtaar extract               # big first runs go through the Batch API at half price;
uv run humtaar extract               # run again later to collect the results
```

As a rough guide, a long history of 2,000 conversations costs a few dollars with Haiku 5.5. When a conversation grows, only its new messages are sent again.

### Projects

Humtaar notices work that recurs across items and proposes it as a **candidate project**. You decide:

```bash
uv run humtaar projects candidates
uv run humtaar projects accept "Trailhead app" --as "Trailhead"   # or --into "An existing project"
uv run humtaar projects dismiss "Banana bread"
uv run humtaar projects add "Thesis" --description "MSc thesis on route planning"
uv run humtaar projects show Trailhead
```

Once you have projects, new extractions assign segments to them: clear matches automatically, likely ones after you confirm. Move any segment yourself with `humtaar segment move s12 --to Thesis`.

### Review

`humtaar review` lists what needs your judgement, most important first:

1. **stale claims**: the text they quoted has since changed in your notes or chats;
2. new decisions and commitments in your projects;
3. segments that probably belong to a project;
4. claims Humtaar is less sure about.

Act on them with `humtaar claim confirm|reject|edit c12`, `humtaar claim keep c12` (still true despite the change), and `humtaar segment accept|reject s5 --to PROJECT`.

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
