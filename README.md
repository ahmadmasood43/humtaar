# Humtaar

**Your own project memory across every AI assistant.**

Humtaar (from the Urdu *hum*, together, and *taar*, thread) gathers your AI conversations, notes and files in one private place on your computer, so you can find what you discussed and, soon, hand any assistant the context of a project without explaining it again.

Open it and you see one box and your projects:

- **Type in the box** to search everything you've discussed, or ask a question and get an answer that links to where it came from.
- **Copy context** next to a project, and paste it into any assistant. It knows where you are.
- **Open a project** to see where you left off, what you decided and what is still open. Click any line to see the message it came from, fix it or remove it.

> **Status:** early development. It works, but it is young: check anything important against the linked conversation.

## Private by design

- Everything is stored on your computer. Nothing is sent to a Humtaar server; there isn't one.
- Your originals are never changed. When a note or conversation changes, Humtaar keeps a new version alongside the old one.
- Meaning search runs a small model on your own computer. Its files (about 240 MB) are downloaded once from Hugging Face the first time you import something; your text is never sent anywhere.
- Finding decisions and other claims uses Claude with **your own** Anthropic account. Text is sent only when you run `humtaar extract`, which shows the cost and asks first. Answering a question sends the closest excerpts to the model you chose, and only when you ask for an answer. You can use a model on your own computer for both. Keys are kept in your system keychain, never in files.
- Data lives in your user data folder (on Linux `~/.local/share/humtaar`), never inside this repository.

## Install

Requires Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ahmadmasood43/humtaar.git
cd humtaar
uv sync
```

Then open it:

```bash
uv run humtaar
```

While it is open, Humtaar adds your new Claude Code sessions, any ChatGPT or Claude export you download, and changes in your notes folders. Everything below is optional detail.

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

You don't need these for everyday use: `humtaar` opens the app. `humtaar commands` lists them all.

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
| `humtaar extract` | Find claims and topics (`--dry-run`, `--now`, `--batch`, `--model`) |
| `humtaar projects` | Projects and candidate projects (`add`, `show`, `candidates`, `accept`, `dismiss`, `rename`, `archive`, `delete`) |
| `humtaar claims` | List claims (`--project`, `--personal`, `--type decision`) |
| `humtaar claim show\|confirm\|reject\|edit\|keep <cID>` | Look at or review one claim |
| `humtaar segment show\|move\|accept\|reject <sID>` | Change which project a segment belongs to |
| `humtaar review` | What needs your judgement |
| `humtaar ask "<question>"` | Answer from your library, every sentence cited (`--project`, `--model`) |
| `humtaar brief <project>` | Where you left off: last sessions, latest decisions, open threads |
| `humtaar links` | Find duplicate claims and claims a newer one settles (`--check` to judge them with a model) |
| `humtaar link` | `settle`, `merge --keep cID` or `dismiss` one suggested pair |
| `humtaar pack <project>` | A cited context pack to give any assistant (`--max-tokens`, `-o file`) |
| `humtaar mcp` | Run as an MCP server (started by Claude Desktop or Claude Code) |
| `humtaar access-log` | What connected assistants read and wrote |
| `humtaar sync` / `humtaar watch` | Import new Claude Code sessions, exports in Downloads and note changes, once or continuously |
| `humtaar` | Open the app in your browser (`humtaar ui` for `--port`, `--no-browser`) |
| `humtaar models` | Which model does each job (`list`, `set TASK MODEL`) |
| `humtaar export [folder]` | Everything as open JSON plus Markdown (`--zip`) |
| `humtaar backup` | List backups (`now`, `restore FILE`) |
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

## Keep it up to date automatically

```bash
uv run humtaar sync     # once
uv run humtaar watch    # keep checking every minute until stopped
```

Each sync:

- **imports your Claude Code sessions** from the files Claude Code keeps on your computer (`~/.claude/projects`). Only what you typed and what Claude wrote back is kept: tool calls, command output, file contents, hidden reasoning and system messages are left out. A session still in use is imported once it has been quiet for 10 minutes;
- **imports ChatGPT and Claude exports that land in `~/Downloads`**. Neither service offers a way to read your chat history directly, so you still request an export now and then (see above), but you no longer need to import it: click the emailed link and Humtaar picks up the zip. Other zips are recognised and left alone, and a zip is never imported twice;
- re-reads your notes folders.

To run `watch` whenever you log in on Linux, save this as `~/.config/systemd/user/humtaar.service` (with your path) and run `systemctl --user enable --now humtaar`:

```ini
[Unit]
Description=Humtaar sync

[Service]
ExecStart=uv --directory /path/to/humtaar run humtaar watch
Restart=on-failure

[Install]
WantedBy=default.target
```

Change folders or timings in `~/.config/humtaar/config.toml`:

```toml
[sync]
claude_code = true
claude_code_dir = "~/.claude/projects"
settle_minutes = 10
export_folders = ["~/Downloads"]
interval_seconds = 60
```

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
2. **claims a newer one may settle, and duplicates** (see below);
3. new decisions and commitments in your projects;
4. segments that probably belong to a project;
5. claims Humtaar is less sure about.

Act on them with `humtaar claim confirm|reject|edit c12`, `humtaar claim keep c12` (still true despite the change), and `humtaar segment accept|reject s5 --to PROJECT`.

### Keep claims current

The same decision often comes up in several chats, and later chats answer questions that earlier ones left open. `humtaar links` finds both:

```bash
humtaar links            # find pairs of claims, on your computer, for free
humtaar links --check    # have Claude judge them, with your key (cents per hundred pairs)
```

It compares the meaning of every claim with the others in the same project (or about you), and keeps the close pairs. Closeness alone can't tell "the newer one settles this" from "both are about the same experiment", so a model then judges each pair: **duplicate**, **settles** (it answers the question, reports how a plan turned out, or reverses a decision) or just **related**. With a Claude subscription instead of a key, ask Claude (connected through MCP, see below) to "process the Humtaar link queue".

Only duplicates and settled pairs reach your review inbox, and nothing changes until you decide:

- `humtaar link settle l3`: the older claim is marked superseded by the newer one;
- `humtaar link merge l3 --keep c12`: keep one wording; the other is merged into it;
- `humtaar link dismiss l3`: both stand, and the pair isn't suggested again.

Superseded and merged claims leave context packs and lists, but stay in your library with their citations. `humtaar claim reset c7` undoes it, and the pair comes back to review. In the app, open the older note to see the same choice.

## Ask your library

```bash
humtaar ask "what did I decide about the database?"
humtaar ask "what is still open?" --project Trailhead
```

Humtaar finds the closest claims and passages, then has a model answer **from those sources only**. Every sentence ends with the numbers of the sources it rests on; a sentence no source supports is shown as *(uncited)*, and a number the model made up is dropped. If nothing in your library is close to the question, Humtaar says "I don't have that" without calling a model at all. Claims that a newer one superseded are never used, so answers reflect where things stand now. A question costs a fraction of a cent with Haiku.

## Where did I leave off?

```bash
humtaar brief Trailhead
```

The last few sessions on a project, its latest decisions, the open questions and commitments that still stand, and what was recently settled, each with a date and a claim number. Built from your claims without a model, so it is instant and free. It is also on each project's page in the app, and Claude can ask for it over MCP.

## Choose your models

Each job can use a different model, and Haiku 5.5 is the default for all of them:

```bash
humtaar models                                  # what each job uses
humtaar models list                             # choices, with prices and local models found
humtaar models set answers claude-sonnet-5-5    # any Claude model id
humtaar models set extraction local:qwen3:8b    # a model on this computer
humtaar models set links assistant              # your Claude subscription, through MCP
humtaar models set answers default              # back to the default
```

- **A Claude model** uses your key (`humtaar key set`, or `ant auth login`). Any Claude model id works.
- **`local:NAME`** runs on your own computer through any OpenAI-compatible server: [Ollama](https://ollama.com) (`ollama pull qwen3:8b`), LM Studio or llama.cpp. Nothing leaves your machine and it costs nothing, but small models extract less reliably and can be slow. The server address is `local_url` in the `[models]` settings; only addresses on this computer are accepted.
- **`assistant`** means Humtaar calls no model for that job: you ask Claude (connected through MCP, see below) and it does the work within your subscription.

Commands also take `--model` to use something else once. The same choices are in the app's Settings. They are saved in `config.toml` in Humtaar's config folder.

## Export and backups

```bash
humtaar export ~/Documents           # a folder: humtaar.json, items/, projects/, claims.md, files/
humtaar export ~/Documents --zip
humtaar backup                       # list backups
humtaar backup now
humtaar backup restore humtaar-20261218-090000-daily.sqlite
```

The export holds every record as open JSON, plus readable Markdown: each conversation and note, each project's context pack with every claim and its status, and copies of captured files. It doesn't need Humtaar to read. Humtaar refuses to export into a git repository, where private chats could be committed by mistake.

Backups are complete copies of the library database, kept next to it in `backups/`. Humtaar makes one before every upgrade, once a day while `sync`, `watch` or `ui` runs (the last 7 are kept), and whenever you ask. A restore checks the backup first and backs up the current library before replacing it. Both are also in the app's Settings.

## Use it in your browser

```bash
humtaar
```

One box, your projects, and a Settings page. Searching never uses a model; **Answer from my history** does, and only when you press it. Without an API key, it gives you the question to paste into Claude instead.

What you see in a project are the *claims* described above, called notes in the app. There is no queue to work through: fix or remove a note when you come across one that is wrong. Results an AI reported are copied with a label saying so. Grey notes are left out, usually because they are an AI's own suggestion; open one to include it.

If port 8765 is busy, Humtaar uses the next free one and says so. `--port` picks a port yourself.

The interface listens on `127.0.0.1` only, so nothing else on your network can reach it. Each run makes a new secret link, and every page needs it: other programs on your computer and web pages you visit can't read or change your library through it. Host names other than `127.0.0.1` and `localhost` are refused, which stops DNS-rebinding attacks, and so are changes sent from other sites. Stop it with Ctrl+C; the link then stops working.

Every page works as plain HTML. A small script (no build step, nothing loaded from the internet) adds updates in place and search as you type.

## Give your context to any assistant

### As a context pack

```bash
uv run humtaar pack Trailhead               # print it; paste it into any chat
uv run humtaar pack Trailhead -o pack.md --max-tokens 2000
```

A pack lists the project's decisions, constraints, commitments, open questions and progress, then your general working preferences, each with a numbered source quote. It includes claims you confirmed or edited, plus high-confidence things you said yourself (marked *unreviewed*, or *checked by an assistant* if you had one check them against their sources); high-confidence results, open questions and facts that only an AI reported are added after your own notes, marked *reported by an AI*. It never includes decisions, rules or ideas that only an AI stated, lower-confidence claims, or claims whose source text has changed. What doesn't fit is counted at the end. Building a pack calls no model and costs nothing.

### Connected to Claude (MCP)

Humtaar runs as a local MCP server: the assistant app starts it on your computer and talks to it directly. No network port is opened.

**Claude Code:**

```bash
claude mcp add humtaar --scope user -- uv --directory /path/to/humtaar run humtaar mcp
```

**Claude Desktop:** Settings → Developer → Edit Config, and add:

```json
{
  "mcpServers": {
    "humtaar": {
      "command": "uv",
      "args": ["--directory", "/path/to/humtaar", "run", "humtaar", "mcp"]
    }
  }
}
```

Replace `/path/to/humtaar` with where you cloned this repository, then restart the app. Claude can then:

- read a project's context pack, search your history, and open an item (`get_context_pack`, `search`, `get_item`, `list_projects`, `list_claims`);
- save a note, or propose a claim backed by an exact quote (`capture_note`, `propose_claim`). Proposals wait in `humtaar review`; Claude cannot confirm anything for you.
- judge pairs of related claims for you (`link_queue`, `submit_link_verdicts`), so a subscription can keep your claims current without an API key. Its verdicts only suggest.
- answer your questions with cited sources (`answer_sources`), and tell you where you left off on a project (`where_did_i_leave_off`).

Every read and write is recorded: `humtaar access-log`.

### Use your Claude subscription instead of an API key

With Humtaar connected to Claude Desktop or Claude Code, you can let Claude do the extraction itself, within your plan's usage limits:

> Process my Humtaar extraction queue.

The same works for the other jobs: "Process my Humtaar link queue" checks related claims, and any question with "from Humtaar" gets a cited answer. Set a job to `assistant` (`humtaar models set extraction assistant`) and Humtaar's own commands point you here instead of calling a model.

Claude takes each waiting item (`extraction_queue`, `get_extraction_task`), reads it, and sends back segments and claims (`submit_extraction`). Humtaar checks every quote against your original exactly as it does for `humtaar extract`, and everything stays unreviewed until you look at it. This is slower than the API and uses your plan's limits, so it suits keeping up with new chats; for a first import of a long history, `humtaar extract` with the Batch API is quicker and costs a few dollars.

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
