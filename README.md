**English** | [日本語](README.ja.md)

# recall

Search past Claude Code and Codex conversations on your Mac by keyword or meaning. Indexing and search run locally on Apple Silicon. No API key is required.

## Quick start

```sh
brew install thkt/tap/recall
recall model download          # optional: ~558 MB plus the tokenizer
recall index
recall "authentication"
```

Without the model, recall uses full-text search. To add semantic search later, run `recall model download` and then `recall index` again. Search reads the existing index. Run `recall index` after new conversations to make them searchable.

## Find a conversation

```sh
recall search "authentication" --project "$PWD" --days 7
recall search "migration" --source codex
recall search 'auth AND middleware'
recall show abc-123            # use a session ID or unique prefix from the results
```

Uppercase `AND`, `OR` and `NOT` operate within a message. Quote literal phrases, for example `recall search '"IS NOT NULL"'`. To find Claude sessions that touched a file, use `recall search --file src/main.rs`. To include automated sessions, add `--include-automated`.

With embeddings, recall combines keyword and vector ranks and favors recent sessions when scores are close. If the recency boost creates a tie, hybrid search keeps the original combined order. Keyword search breaks ties by session ID.

## Manage the index

| Command | When to use it |
| --- | --- |
| `recall index` | Refresh new or changed logs and retry pending embeddings. |
| `recall status --verbose` | Check embedding coverage, model status and the active database path. |
| `recall rebuild` | Reprocess all available logs, including edits that kept the same size and modification time. |
| `recall classify --all --dry-run` | Preview session classifications. Remove `--dry-run` to apply them. |
| `recall doctor` | Diagnose index or model problems. Review its suggested repairs before using `--fix`. |

The default log directories are `~/.claude/projects`, `~/.codex/sessions` and `~/.codex/archived_sessions`. Codex logs can be plain or compressed (`.jsonl.zst`). Override the directories with absolute paths in `RECALL_CLAUDE_DIR`, `RECALL_CODEX_DIR` and `RECALL_CODEX_ARCHIVED_DIR`. Setting a custom Codex sessions directory also requires explicitly selecting the archive if you want it indexed.

A complete scan removes indexed sessions whose logs have been deleted. If a source cannot be fully scanned, recall skips this cleanup for that source. For scripts, use `--json` and check `degraded` and `notes` even on exit code 0. See `recall --help` or `recall <command> --help` for options.

### Existing indexes

The default database path is specific to the model. When switching from Ruri to Gemma, keep the old binary and index, clear any old `RECALL_DB` override and build the new index from your logs. Before opening a float32 index for writing, keep a copy if you need to roll back to recall 0.17.2 or earlier. Write commands convert its embeddings to int8.

### Optional Claude Code hook

To refresh the index when a Claude Code session ends, add this entry to `~/.claude/settings.json`:

```json
{
  "hooks": {
    "SessionEnd": [{ "matcher": ".*", "hooks": [{ "type": "command", "command": "recall index" }] }]
  }
}
```

## Development

Source builds require Apple Silicon, Rust (see [Cargo.toml](Cargo.toml)), CMake and the Xcode command-line tools.

```sh
git submodule update --init --recursive
cargo build --release --locked
cargo nextest run --profile ci --locked
```

See the [CI workflow](.github/workflows/ci.yml) for lint and public-model tests, and the [backend instructions](vendor/README.md) for native dependency updates.

Inspired by [arjunkmrm/recall](https://github.com/arjunkmrm/recall). [MIT license](LICENSE).
