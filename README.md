**English** | [日本語](README.ja.md)

# recall

Search local Claude Code and Codex conversations by keyword or meaning on an Apple Silicon Mac. No API key is required.

## Quick start

```sh
brew install thkt/tap/recall
recall index
recall "authentication"
```

Run `recall index` after new conversations. For semantic search, run `recall model download` (about 410 MB), then index again.

## Search

```sh
recall search "authentication" --project "$PWD" --days 7
recall search "migration" --source codex
recall search --file src/main.rs   # Claude sessions that touched this file
recall show abc-123                # session ID or unique prefix
```

Quote a phrase to look it up literally, for example `recall search '"IS NOT NULL"'`. Use `recall search 'login AND payment'` to require both terms in one message. `login NOT payment` matches a message containing “login” without “payment”, even if another message in that session mentions “payment”.

Quotes and uppercase `AND`, `OR`, or `NOT` search message bodies without loading the model. Plain queries also use text alone when the index has no usable vectors. Otherwise, recall loads the model to find semantically similar sessions. Terms of one or two characters require checking message text directly, which can be slow on large indexes. Case folding for short terms applies only to ASCII letters.

Search returns up to 10 sessions by default. Start with `--limit 5` for a shorter list. Lists use short excerpts (normally up to 512 UTF-8 bytes). A single text result with a unique matching chunk includes that chunk, up to 4,096 bytes. Long literal matches can also exceed 512 bytes.

Text search uses the same message for ranking a session, selecting the excerpt and locating the original exchange. Ties favor the earlier message. Splitting a reply across chunks does not change which message wins.

To find a specific exchange by name, try `recall search '"Orion"'`. If the evidence is incomplete, remove the inner double quotes and try an alias or another distinctive term. For paraphrases or current decisions, start with a plain query such as `recall search Orion`. An older decision might be the only one that mentions the original name.

To narrow a long list, combine terms from the same question, as in `recall search "Orion retention"`.

If the terms are split across a question and its reply, use `recall search "approved" --question "Orion"` to find replies containing “approved” to questions containing “Orion”. The literal phrase must appear in the most recent user message before the reply. If the user sends a correction, only that last message counts as the question. The text query applies to each assistant message separately. This skips the model. If chunking stops after messages have been saved, replies remain searchable. When the matching exchange has no chunk range, `inspect` opens the full session.

- **To check the latest decision or a reversal**, open each relevant session in full with `recall show <session-id>` from the start. Excerpts and nearby messages can miss later corrections or the end of a long reply.
- **To verify just the matching exchange**, run the result’s `inspect` command with all its arguments.

You can keep reading an existing compatible database. The next `recall index` adds an index to speed up message lookup by session. No `rebuild` is needed.

`show --chunk` requires `--verify`, which checks only the matching exchange in the index. If the same sequence of roles and messages appears more than once in a session, `--verify` alone cannot tell which occurrence you opened. Search again if the content has changed. The check excludes neighboring messages (limited to 4,000 characters each) and the log on disk. When the range is known, you get the full exchange even if it spans several chunks and the result’s `chunk` field is null. When the range is unknown, `inspect` opens the full session.

For filters, run `recall search --help`. In scripts, use `--json` and check `degraded` and `notes` even on exit code 0.

## Index

| Logs | Default directory | Override |
| --- | --- | --- |
| Claude Code | `~/.claude/projects` or `$CLAUDE_CONFIG_DIR/projects` | `RECALL_CLAUDE_DIR` |
| Codex | `~/.codex/sessions` | `RECALL_CODEX_DIR` |
| Codex archive | `~/.codex/archived_sessions` | `RECALL_CODEX_ARCHIVED_DIR` |

Use absolute paths. If you override the Codex sessions directory, set the archive directory explicitly to include archived logs. If one Codex root is missing, recall preserves its indexed sessions and reconciles the other root after a complete scan.

Use `recall status --verbose` to see the active database and embedding progress, `recall doctor` to diagnose problems, and `recall rebuild` to reprocess all available logs.

If `recall doctor` reports a `message_coverage` failure, some messages have no matching session or fall outside a valid stored range. Keep the original database. Running `rebuild` on it can leave old messages in search results. Run `recall index --db-path ./fresh.db` with an unused path, then check `recall doctor --db-path ./fresh.db` and compare the conversations. To use the new index, pass the same `--db-path` to subsequent commands or set `RECALL_DB` to its absolute path. Only available logs can be reindexed. `doctor --fix` does not repair message coverage.

**Upgrading an old index?** This version embeds with bekko-static-embedding-v1 on the CPU, and each model keeps its index in its own directory. Until the first `recall index`, the default search reports “No sessions indexed”. Run `recall model download`, unset `RECALL_DB` if it points at the old index, and run `recall index`; it rebuilds the index from your logs. For about 31,000 conversations, parsing and text indexing alone took about 5 minutes; embedding adds roughly 1–2 minutes on 8 CPU threads, though the whole run has not been measured. The old index stays where it was and is never written: to go back, reinstall the previous release and run it as before. Do not share one `RECALL_MODEL_DIR` between the old and new binaries, because both keep a different `tokenizer.json` under the same name.

## Development

Source builds require Rust (see [Cargo.toml](Cargo.toml)), CMake and the Xcode command-line tools.

```sh
cargo build --release --locked
cargo test --locked
```

The Rust CLI tests run the compiled binary against temporary logs and indexes. Two [indexing tests](tests/model_cli/index.rs) reproduce known limitations. An edit that preserves file size and modification time can go undetected until a rebuild. Without the insert trigger, different chunks can share an ID and generation. The [embedding writer](src/embedder.rs) also checks the content, so this collision alone does not show that a vector was saved to the wrong chunk. Neither case justifies automatic repair.

Run `make -f verification/Makefile check` for the [Lean models and Kani harnesses](verification/) and the CLI and unit tests (requires `cargo-nextest`). Lean proves properties of the models. Kani checks Rust under each harness’s assumptions. The CLI tests exercise SQLite and the filesystem. Run `make -f verification/Makefile verus` separately for the general batch-length proof.

CI runs Lean and the tests. Kani and Verus run separately on your machine. The ranking proofs assume an ordering and monotone rounding. They do not verify SQLite ordering or floating-point arithmetic.

The eight-question conversation benchmark includes a reversal later in a session and conflicting decisions on different dates. Only quotations retrieved with `show` count as evidence. Run `cargo run --locked --example agent -- --help` for instructions in Japanese.

[Benchmark source code](benchmarks/) · [Clippy and CI checks](.github/workflows/ci.yml)

Inspired by [arjunkmrm/recall](https://github.com/arjunkmrm/recall). [MIT license](LICENSE).
