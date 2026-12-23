**English** | [日本語](README.ja.md)

# recall

Search local Claude Code and Codex conversations by keyword or meaning on Apple Silicon Macs and Ubuntu 24.04 (x86_64). No API key is required.

## Quick start

Apple Silicon Mac

```sh
brew install thkt/tap/recall
```

Ubuntu 24.04 (x86_64)

Download `recall-x86_64-unknown-linux-gnu.tar.gz` from a [release](https://github.com/thkt/recall/releases) newer than v0.23.0 and run these commands in the download directory.

```sh
mkdir -p "$HOME/.local/bin"
tar -xzf recall-x86_64-unknown-linux-gnu.tar.gz -C "$HOME/.local/bin" recall
export PATH="$HOME/.local/bin:$PATH"
```

To build from source on Ubuntu, install Rust 1.100.1 or later, `build-essential`, `cmake` and `pkg-config`, then run `cargo install --locked --path .` from the repository root. No GPU is required.

Index and search on either platform

```sh
recall index
recall "authentication"
```

Run `recall index` after new conversations. For semantic search, run `recall model download` (about 410 MB), then index again.

For Japanese paraphrases, try [static-embedding-japanese](https://huggingface.co/hotchpotch/static-embedding-japanese) (about 136 MB). Run this from the repository root to keep the model and index separate from the defaults. Use the same environment settings for later searches and index updates.

```sh
(
  unset RECALL_DB RECALL_MODEL_DIR
  export RECALL_MODEL_MANIFEST="$PWD/models/static-embedding-japanese.json"
  cargo build --locked --release &&
    target/release/recall model download &&
    target/release/recall index &&
    target/release/recall search "申し込みの期限"
)
```

## Search

```sh
recall search "authentication" --project "$PWD" --days 7
recall search "migration" --source codex
recall search --file src/main.rs   # Claude sessions that touched this file
recall show abc-123                # session ID or unique prefix
```

Quote a phrase to look it up literally, for example `recall search '"IS NOT NULL"'`. Use `recall search 'login AND payment'` to require both terms in one message. `login NOT payment` matches a message containing “login” without “payment”, even if another message in that session mentions “payment”.

Quotes and uppercase `AND`, `OR`, or `NOT` search message bodies without loading the model. Plain queries also use text alone when the index has no usable vectors. Otherwise, recall loads the model to find semantically similar sessions. Terms of one or two characters require checking message text directly, which can be slow on large indexes. Case folding for short terms applies only to ASCII letters.

If the session you want is missing, retry the same search with `--partial`. For example, `recall search "Orion retention revision" --partial` looks for any two of the three words in one message if no message matches all three after filtering. Semantic search still uses the original query.

Partial matching uses the same word boundaries as plain text search. It allows one missing word for 3–16 distinct terms, at least two of which must be three or more characters long. Quotes, Boolean operators and `--question` keep their original meaning.

Search returns up to 10 sessions by default. Start with `--limit 5` for a shorter list. Lists use short excerpts (normally up to 512 UTF-8 bytes). A single text result with a unique matching chunk includes that chunk, up to 4,096 bytes. Long literal matches can also exceed 512 bytes.

Each result keeps the full `session_id`. Search omits `slug` when it is empty or repeats the start of that ID. A verified `inspect` command gets the session ID from the chunk and checks it along with the message contents. Run the command as returned. You can still supply a session ID or prefix to `show --chunk` to check ownership explicitly.

Text search uses the same message for ranking a session, selecting the excerpt and locating the original exchange. Ties favor the earlier message. Splitting a reply across chunks does not change which message wins.

For multiple whitespace-separated words with both text and semantic hits, the text rank contribution is scaled by the square root of its strength relative to the best text match. A quarter of the best match strength gives half the rank contribution. Semantic rank contributions stay unchanged.

For a specific exchange, search a literal name with `recall search '"Orion"'`. For a paraphrase or current decision, start with plain search, such as `recall search Orion`.

- If the evidence is thin, search a name from a relevant excerpt on its own, or try a synonym separately. For example, try `recall search reimbursement` after `recall search refund`. If all 10 results are filled and still inconclusive, retry the original query with `--limit 20`.
- If the conversation confirms that Orion became Atlas, search `recall search Atlas` even if Orion returned a decision. Check that the new conversation concerns the same project before relying on it.

To narrow a long list, combine terms from the same question, as in `recall search "Orion retention"`.

If you are unsure which terms are in the question or the reply, retry with `recall search "Orion production logs" --turn`. The preceding user message and one assistant reply must each match at least one term and together cover every term. Separate questions or replies are never combined. This text-only search accepts 2–16 distinct terms using plain search word boundaries. As in plain search, a term of three or more characters causes one- or two-character hiragana-only terms to be dropped. Quoted phrases, Boolean operators, `NEAR(...)`, `NEAR/N`, `--question` and `--partial` are not supported with `--turn`.

If the terms are split across a question and its reply, use `recall search "approved" --question "Orion"` to find replies containing “approved” to questions containing “Orion”. The literal phrase must appear in the most recent user message before the reply. If the user sends a correction, only that last message counts as the question. The text query applies to each assistant message separately. This skips the model. If chunking stops after messages have been saved, replies remain searchable. When the matching exchange has no chunk range, `inspect` opens the full session.

- **To check the latest decision or a reversal**, open each relevant session in full with `recall show <session-id>` from the start. Excerpts and nearby messages can miss later corrections or the end of a long reply.
- **To verify just the matching exchange**, run the result’s `inspect` command with all its arguments.

Existing compatible indexes need no rebuild. If recall reports an unsupported schema, keep the original database. Run `recall index --db-path ./fresh.db` with an unused path, then verify the new index with `recall doctor --db-path ./fresh.db`. Only sessions with available logs can be indexed again.

`show --chunk` requires `--verify`, which checks only the matching exchange in the index. If the same sequence of roles and messages appears more than once in a session, `--verify` alone cannot tell which occurrence you opened. Search again if the content has changed. The check excludes neighboring messages (limited to 4,000 characters each) and the log on disk. When the range is known, you get the full exchange even if it spans several chunks and the result’s `chunk` field is null. When the range is unknown, `inspect` opens the full session.

For filters, run `recall search --help`. Except for terminal summaries from `index` and `rebuild`, commands write one JSON object to stdout with `data`, `degraded`, and `notes`. Check both `degraded` and `notes` even on exit code 0. On failure, the last line of stderr is a JSON object with `error.code`, `error.message`, `error.retryable`, and an optional `error.next_step`. If warnings preceded the failure, the same JSON object includes `notes`. Help and version output are plain text. Save `recall model manifest` directly as a JSON file for `--model-manifest`.

## Index

| Logs | Default directory | Override |
| --- | --- | --- |
| Claude Code | `~/.claude/projects` or `$CLAUDE_CONFIG_DIR/projects` | `RECALL_CLAUDE_DIR` |
| Codex | `~/.codex/sessions` | `RECALL_CODEX_DIR` |
| Codex archive | `~/.codex/archived_sessions` | `RECALL_CODEX_ARCHIVED_DIR` |

When a Codex rollout filename ends in `-<session UUID>_<extra UUID>.jsonl` or its compressed equivalent, recall uses `<session UUID>_<extra UUID>` for that conversation if the first UUID matches the log metadata. The original conversation keeps its ID. Use the full ID from search results with `recall show`. If an older index combined the conversations, keep it and run `recall index --db-path ./fresh.db` with an unused path while both logs are available.

Use absolute paths. If you override the Codex sessions directory, set the archive directory explicitly to include archived logs. If one Codex root is missing, recall preserves its indexed sessions and reconciles the other root after a complete scan.

In a terminal, `recall index` and `recall rebuild` show progress on stderr and a summary on stdout. Embedding progress counts saves among the chunks pending for this run. Use `--verbose` for stage diagnostics on stderr. Use `--json` to suppress progress and get the full report, including counts and timings in `data.observations`. Piping or redirecting stdout selects JSON automatically.

`recall status` reports sessions by source in `data.sources` and embedding coverage in `data.embedded_percent` (null for zero chunks). Keyword search works without a model. Use `recall status --verbose` or `recall doctor --verbose` for the database path, `recall show <session-id> --verbose` for the log path, and `recall classify --dry-run` for individual labels and excerpts. Search results include `parent_session_id` when the parent can be identified from the subagent log path.

`recall doctor --fix` deletes only vectors that have no matching chunk marked as embedded. It skips repairs if the schema is incompatible or the index model identity is unreadable or mismatched. To install or restore the model, run `recall model download`.

If you parse `doctor` JSON, read the `model` entry in `data.checks` for the diagnosis. The response no longer includes `data.model_recovered` or `data.model_recovery_retryable`.

If `recall doctor` reports a `message_coverage` failure, some messages have no matching session or fall outside a valid stored range. Keep the original database. Running `rebuild` on it can leave old messages in search results. Run `recall index --db-path ./fresh.db` with an unused path, then check `recall doctor --db-path ./fresh.db` and compare the conversations. To use the new index, pass the same `--db-path` to subsequent commands or set `RECALL_DB` to its absolute path. Only available logs can be reindexed. `doctor --fix` does not repair message coverage.

**Upgrading to tokenizers 1.0**

Some Unicode characters now produce different embeddings. recall keeps the previous index and uses a new default directory for each model. If `RECALL_DB` points to the old index, unset it. Omit `--db-path` or choose an unused path. Run `recall index` to build the new index from available logs. Until then, the new index has no sessions. You can reuse the cached model files for both supported models.

To search a previous index with a compatible schema by keyword, pass its path to `recall search --db-path`. For semantic search on that index, use the previous binary with the original model. Keep the old index if any logs are missing. For custom models, run `recall model download` with your `--model-manifest` first. Some older tokenizer configurations no longer load. Use separate `RECALL_MODEL_DIR` directories for models with different files.

## Development

On macOS, source builds require Rust (see [Cargo.toml](Cargo.toml)), CMake and the Xcode command-line tools.

```sh
cargo build --release --locked
cargo test --locked
```

The Rust CLI tests run the compiled binary against temporary logs and indexes. Two [indexing tests](tests/model_cli/index.rs) reproduce known limitations. An edit that preserves file size and modification time can go undetected until a rebuild. Without the insert trigger, different chunks can share an ID and generation. The [embedding writer](src/embedder.rs) also checks the content, so this collision alone does not show that a vector was saved to the wrong chunk. Neither case justifies automatic repair.

Run `make -f verification/Makefile check` for the [Lean models and Kani harnesses](verification/) and the CLI and unit tests (requires `cargo-nextest`). Lean proves properties of the models. Kani checks Rust under each harness’s assumptions. The CLI tests exercise SQLite and the filesystem. Run `make -f verification/Makefile verus` separately for the general batch-length proof.

CI runs Lean and the tests. Kani and Verus run separately on your machine. The ranking proofs assume an ordering and monotone rounding. They do not verify SQLite ordering or floating-point arithmetic.

The ten-question conversation benchmark covers reversals, decisions on different dates, renames and paraphrases. Only quotations retrieved with `show` count as evidence. Run `cargo run --locked --example agent -- --help` for instructions in Japanese.

[Benchmark source code](benchmarks/) · [Clippy and CI checks](.github/workflows/ci.yml)

Inspired by [arjunkmrm/recall](https://github.com/arjunkmrm/recall). [MIT license](LICENSE).
