**English** | [日本語](README.ja.md)

# recall

Search local Claude Code and Codex conversations from the command line. Start with keywords or add a model to find conversations that use different wording. No API key is required.

## Install

**Apple Silicon Mac**

```sh
brew install thkt/tap/recall
```

**Linux (x86_64)**

Download `recall-x86_64-unknown-linux-gnu.tar.gz` from [Releases](https://github.com/thkt/recall/releases) and run the following in the download directory. The [release workflow](.github/workflows/linux.yml) builds and tests the archive on Ubuntu 26.04.

```sh
mkdir -p "$HOME/.local/bin"
tar -xzf recall-x86_64-unknown-linux-gnu.tar.gz -C "$HOME/.local/bin" recall
export PATH="$HOME/.local/bin:$PATH"
```

## Find and read a conversation

```sh
recall index
recall "authentication"
```

Run `recall index` to build the index from your logs. Run it again to pick up new conversations. `recall "authentication"` is shorthand for `recall search "authentication"`.

To search for the command names themselves, use `recall search export` or `recall search import`.

Search returns up to 10 sessions by default. Use the `excerpt` to choose what to read.

- **For the matching exchange**, run the result’s `inspect` command with all its arguments. It opens the full session if the range is unknown.
- **For the final decision**, read the full session with `recall show <session_id>`. Later messages may correct or reverse what you see in the excerpt. A unique ID prefix also works.

### Choose a search

| Find | Command |
| --- | --- |
| Conversations under the current project in the last 7 days | `recall search "authentication" --project "$PWD" --days 7` |
| Codex conversations | `recall search "migration" --source codex` |
| Claude Code sessions that touched a file | `recall search --file src/main.rs` |
| A literal phrase | `recall search '"IS NOT NULL"'` |
| Both terms in one message | `recall search 'login AND payment'` |
| Terms split between a question and a reply, in either order | `recall search "Orion production logs" --turn` |
| Replies containing “approved” to questions containing “Orion” | `recall search "approved" --question "Orion"` |
| Matches missing one word if no message contains all words | `recall search "Orion retention revision" --partial` |

Keep the inner double quotes for literal phrases. Phrases and uppercase `AND`, `OR`, and `NOT` search message text only. For `login NOT payment`, a mention of “payment” elsewhere in the session does not disqualify a message.

- `--turn` requires 2–16 distinct terms. The preceding question and one reply must each match at least one term and together cover all terms. It cannot be combined with phrases, Boolean operators, `--question`, or `--partial`.
- `--question` looks for the literal string in the last user message before each reply. Both `--question` and `--turn` skip the model.
- `--partial` takes effect when no message matches every term after filtering. It accepts 3–16 distinct terms, at least two of them three or more characters long. Phrases, Boolean operators, and `--question` disable `--partial`. Semantic search still uses the original query.

By default, search excludes sessions classified as automated and the current session identified by `CLAUDE_CODE_SESSION_ID`. Use `--include-automated` and `--include-current` respectively to include them. See `recall search --help` for more filters.

## Search conversations from another machine

Run `recall index` on the source machine, then `recall export > conversations.jsonl` to export indexed local conversations. The file contains plaintext messages and project paths. Transfer it securely and run `recall import conversations.jsonl` on the destination. You can use `recall search` and `recall show` immediately. For semantic search, install the model and run `recall index` to generate embeddings.

For matching IDs, import accepts continuations, skips identical or older histories, and warns on divergent histories while keeping the existing conversation. Imported conversations survive indexing and are excluded from subsequent exports. This also applies to the entire conversation when you import a continuation of a local session. There is no automatic sync.

## Search by meaning

You can search even if you forget the exact wording. For example, a search for “refund” can find a reply that says “Reimbursement takes five business days.”

```sh
recall model download
recall index
recall search "refund"
```

The default model is about 410 MB. When the index has usable vectors, plain queries combine keyword and semantic search.

Start with a plain search using the words you remember and read the relevant conversations. If the answer is still unclear, search for a synonym like “reimbursement” or a distinctive name on its own. If you discover a name change, search for the new name alone to check for later decisions.

For Japanese paraphrases, you can also use [static-embedding-japanese](https://huggingface.co/hotchpotch/static-embedding-japanese) (about 136 MB). Run these commands from the repository root.

```sh
unset RECALL_DB RECALL_MODEL_DIR
export RECALL_MODEL_MANIFEST="$PWD/models/static-embedding-japanese.json"
recall model download
recall index
recall search "申し込みの期限"
```

These settings apply to the current shell. Each model has a separate index by default. In a new shell, repeat the first two lines from the repository root to update or search the same index.

## Manage the index

| Logs | Default directory | Override |
| --- | --- | --- |
| Claude Code | `~/.claude/projects` or `$CLAUDE_CONFIG_DIR/projects` | `RECALL_CLAUDE_DIR` |
| Codex | `~/.codex/sessions` | `RECALL_CODEX_DIR` |
| Codex archive | `~/.codex/archived_sessions` | `RECALL_CODEX_ARCHIVED_DIR` |

Use absolute paths. If you override the Codex sessions directory and want archived logs too, set both Codex variables.

- `recall status --verbose` shows the database path, session counts, and embedding coverage.
- `recall rebuild` reads the logs again. Use it if `index` missed an edit that preserved the file size and modification time.
- `recall doctor` checks the index and model. Its `--fix` option only deletes vectors without a corresponding chunk marked as embedded.

Upgrading to tokenizers 1.0.1 changes the model identity. Only sessions with available source logs can be reindexed.

- **Default database path** — Run `recall index` after upgrading. It builds an index in the new identity's directory and leaves the old database intact. For keyword searches against the old index, pass its path with `--db-path`. The old database is at `$XDG_DATA_HOME/recall/indexes/<old-identity>/recall.db`. If `XDG_DATA_HOME` is unset, the base directory is `~/.local/share`.
- **Fixed path via `--db-path` or `RECALL_DB`** — Keyword search still works on the old database. Index updates and semantic search require a new database.

If you use a fixed path, the schema is unsupported, or `message_coverage` fails, keep the original database and build a new index at an unused path.

```sh
recall index --db-path ./fresh.db
recall doctor --db-path ./fresh.db
```

Compare the conversations before switching. To use the new index, pass the same `--db-path` to subsequent commands or set `RECALL_DB` to its absolute path.

## Use in scripts

Most commands print JSON by default. When you pipe or redirect stdout, `index` and `rebuild` also emit JSON automatically. Use `--json` only to get JSON instead of a terminal summary from these two commands.

- On success, read `data` from the JSON object on stdout. Check `degraded` and `notes` even on exit code 0.
- On failure, parse the last line of stderr as JSON. It contains `error.code`, `error.message`, and `error.retryable`. It may also include `error.next_step` and `notes`.
- Help and version output are plain text. `recall model manifest` prints the manifest without a `data` wrapper. Save it directly as a JSON file for `--model-manifest`.

## Development

See [Cargo.toml](Cargo.toml) for the minimum Rust version. Install CMake and the Xcode command-line tools on macOS, or `build-essential`, `cmake`, and `pkg-config` on Ubuntu.

```sh
cargo build --release --locked
cargo test --locked
```

Run `make -f verification/Makefile check` for [formal verification](verification/) and tests (requires Lean, Kani, and cargo-nextest). Run `make -f verification/Makefile verus` separately for the Verus proof. For [conversation benchmark](benchmarks/) instructions in Japanese, run `cargo run --locked --example agent -- --help`.

Inspired by [arjunkmrm/recall](https://github.com/arjunkmrm/recall). [MIT license](LICENSE).
