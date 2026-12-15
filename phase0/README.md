# Humtaar Phase 0 toolkit

Throwaway tooling for a concierge test: building a context pack by hand-checked steps for a few early users. It turns ChatGPT and Claude data exports into a cited **context pack** for one project, plus a **review sheet** for measuring extraction accuracy. It is not the product and will not become it.

## Where data goes

Everything is written to `~/humtaar-data/phase0` (override with `HUMTAAR_DATA`), outside this repository. Chats you add to a project are sent to the Anthropic API when you run `extract` and `pack`. Nothing else leaves your machine. To delete everything: `rm -rf ~/humtaar-data/phase0`.

## Setup

```bash
cd phase0
uv sync
```

API credentials: run `ant auth login` (browser sign-in to a Claude Console account, no key to copy), or set `ANTHROPIC_API_KEY`. If Claude Code warns that its own `/login` is expiring, run `/login` in Claude Code first; otherwise Claude Code can switch to the Console sign-in and bill the conversation there.

## 1. Get your exports

- **ChatGPT:** Settings → Data controls → Export data. A download link arrives by email (it expires after about a day).
- **Claude:** Settings → Privacy → Export data. A download link arrives by email.

Menu names change from time to time; look for "Export data" in settings. Save each zip into its own new folder, for example `~/humtaar-data/exports/`.

## 2. Run the pipeline

```bash
uv run phase0 ingest ~/humtaar-data/exports/chatgpt-export.zip ~/humtaar-data/exports/claude-export.zip
uv run phase0 stats
uv run phase0 find "trailhead sqlite map tiles" --since 2026-06-01
uv run phase0 project create "Trailhead" --description "Hiking trail finder web app"
uv run phase0 project add "Trailhead" chatgpt:abc123 claude:def456
uv run phase0 project show "Trailhead"
uv run phase0 extract "Trailhead" --dry-run
uv run phase0 extract "Trailhead"
uv run phase0 pack "Trailhead"
```

`extract` shows a cost estimate and asks before calling the API. Re-running it only processes chats that are new or changed. The default model is `claude-opus-5-5`; pass `--model claude-haiku-5-5` to compare a cheaper model on the same chats (this is how assumption A3 gets tested).

`pack` writes to `~/humtaar-data/phase0/packs/<project>/`:
- `latest-pack.md`: the pack with a source list and supporting quotes, for checking.
- `latest-pack-compact.md`: the version to paste into an assistant.
- `<timestamp>-review.csv`: one row per claim. Fill in `verdict` with `ok`, `wrong`, `wrong_type`, `irrelevant` or `outdated`.

Then score the review sheet:

```bash
uv run phase0 score ~/humtaar-data/phase0/packs/trailhead/<timestamp>-review.csv
```

## How it works

1. **Import:** ChatGPT exports store each chat as a tree because edits and regenerations create branches. The importer follows only the branch you last saw. It skips system messages, tool calls, tool output and model reasoning. Claude exports are flat; their thinking and tool blocks are skipped too.
2. **Search:** SQLite FTS5 with BM25 ranking, to help you choose which chats belong to the project.
3. **Extract:** one model call per chat (long chats are split) returns typed claims: decision, open question, constraint, preference, commitment, progress, idea or fact. Each claim must include a word-for-word quote. Claims whose quote cannot be found in the chat are dropped. Suggestions that only the assistant made are marked and never treated as your decisions.
4. **Pack:** a second model call writes the pack from the claims. Every bullet cites claim ids, later decisions replace earlier ones, and the tool reports bullets without citations or with unknown ids.

## Tests

```bash
uv run python -I -m pytest -q
```

The tests use made-up exports in `tests/fixtures/` and a fake model, so they need no API key and cost nothing.
