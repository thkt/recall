**English** | [日本語](README.ja.md)

# recall

Search local Claude Code and Codex conversations by keyword or meaning on an Apple Silicon Mac. No API key is required.

## Quick start

```sh
brew install thkt/tap/recall
recall index
recall "authentication"
```

Run `recall index` after new conversations. For semantic search, run `recall model download` (about 590 MB), then index again.

## Search

```sh
recall search "authentication" --project "$PWD" --days 7
recall search "migration" --source codex
recall search --file src/main.rs   # Claude sessions that touched this file
recall show abc-123                # session ID or unique prefix
```

Uppercase `AND`, `OR` and `NOT` match within a message. To search for a literal phrase, use `recall search '"IS NOT NULL"'`. For more filters, run `recall search --help`. In scripts, use `--json` and check `degraded` and `notes` even on exit code 0.

## Index

For frequent updates, run `recall model serve` in a separate terminal after downloading the model. Once it prints “Model ready”, run `recall index` as usual. Each update reuses the loaded model and waits for the new embeddings to be saved. Press Ctrl-C in the server terminal to release the model.

| Logs | Default directory | Override |
| --- | --- | --- |
| Claude Code | `~/.claude/projects` or `$CLAUDE_CONFIG_DIR/projects` | `RECALL_CLAUDE_DIR` |
| Codex | `~/.codex/sessions` | `RECALL_CODEX_DIR` |
| Codex archive | `~/.codex/archived_sessions` | `RECALL_CODEX_ARCHIVED_DIR` |

Use absolute paths. If you override the Codex sessions directory, set the archive directory explicitly to include archived logs. If one Codex root is missing, recall preserves its indexed sessions and reconciles the other root after a complete scan.

Use `recall status --verbose` to see the active database and embedding progress, `recall doctor` to diagnose problems, and `recall rebuild` to reprocess all available logs.

**Upgrading an old index?** When switching from Ruri to Gemma, keep the old binary and index, unset `RECALL_DB` and run `recall index`. To retain the option of rolling back to 0.17.2 or earlier, copy your float32 index before writing to it. Writes convert embeddings to int8.

## Development

Source builds require Rust (see [Cargo.toml](Cargo.toml)), CMake and the Xcode command-line tools.

```sh
git submodule update --init --recursive
cargo build --release --locked
cargo test --locked
```

[Benchmarks](benchmarks/) · [Gemma rollback test](tests/verify-gemma-independent/main.rs) · [Clippy and CI checks](.github/workflows/ci.yml) · [Backend patch comparison](verification/check-backend)

Inspired by [arjunkmrm/recall](https://github.com/arjunkmrm/recall). [MIT license](LICENSE).
