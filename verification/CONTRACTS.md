# State transitions and proof boundaries

Run from the repository root. Kani checks Rust functions. Lean checks the stated models. The tests exercise the mapping between those models and the CLI, SQLite and filesystem. No theorem links all three automatically.

```sh
make -f verification/Makefile lean kani
cargo nextest run --profile ci --locked
cargo build --locked
python3 verification/counterexamples.py target/debug/recall
```

The last command creates temporary logs and a fresh database. It succeeds when both counterexamples reproduce. Use the actual binary path if Cargo has a custom target directory. The independent Verus proof of batch length uses `make -f verification/Makefile verus` with Verus on PATH.

## When can a missing log be removed?

[Scan](../src/indexer/scan/root_scan.rs) starts with no readable root. For each stored path, track whether any missing root covers it. A successful read never clears that flag.

```mermaid
stateDiagram-v2
    [*] --> Missing
    Missing --> Missing: root absent / remember path
    Missing --> ReadExcept: complete
    ReadExcept --> ReadExcept: complete
    ReadExcept --> ReadExcept: root absent / remember path
    Missing --> Incomplete: unreadable
    ReadExcept --> Incomplete: unreadable
    Incomplete --> Incomplete: any observation
```

[Reconciliation](../src/indexer.rs) considers only known sources. A path seen during enumeration is retained. For an unseen path, only ReadExcept outside all missing roots permits removal. A deferred session is protected, and the stored path must still own the session. [IndexScan](IndexScan.lean) proves the fold criterion for arbitrary sequences, treating path containment and ownership as inputs. [Archive tests](../src/indexer/tests/archive.rs) exercise relocation, missing roots and ownership against SQLite.

| Read outcome | Stored line counts | Read error | Index action |
|---|---|---|---|
| No parse result | Unchanged | Unchanged | Count empty |
| Read failed | Retained, initially zero | Set | Count failed |
| Parsed, no bad lines | Clear diagnostic | Cleared | Evaluate messages and ownership |
| Parsed with bad lines | Replace counts | Cleared | Keep usable messages, fail if none |

[Diagnostics](../src/indexer/diagnostics.rs) store three counts. The proof models one count at a time. A file with no parse result differs from a parsed file with no messages.

## Chunk and embedding lifecycle

```mermaid
flowchart LR
    A[Parsed] --> B["Pending −2"]
    B -->|commit| C["Current 2"]
    B -->|rollback or unchanged log| B
    D["NULL or other negative"] -->|commit| E["Legacy 0"]
    C -->|replace without reuse| B
    C -->|reuse existing chunks unless forced| C
    E -->|reparse| B
```

[Indexing](../src/indexer.rs) commits new messages before the [pending chunk pass](../src/indexer/chunks.rs). If that pass fails, text search can still find the new messages. [Question-scoped search](../tests/scenarios.py) uses the last user message in the same session to identify replies, even before chunks exist. Combining the two commits would lose this recovery point. For an edit with reusable chunks, [reconciliation](../src/indexer/tests/reuse.rs) updates the old chunk ranges in the same transaction as the messages. A failure rolls back every file in that transaction, including unrelated additions. Embedding runs after both commits.

[Markers](../src/indexer/chunk_state.rs) −2 and 2 both indicate a current parse. An [interrupted pass](../src/indexer/tests/reuse.rs) resumes at chunking when the log is unchanged. Only 2 indicates completed chunking under current rules, even when zero chunks were produced. Calling the completion update unconditionally twice gives −2 → 2 → 0. The pending predicate makes the guarded pass idempotent, as proved in [IndexScan](IndexScan.lean). [State exploration](../src/indexer/tests/chunk_states.rs) covers commit, rollback, append and reopen.

| Contract | Evidence and boundary |
|---|---|
| A nonempty answer can repeat its question when the whole answer fits or at least four bytes remain. | [ChunkBudget](ChunkBudget.lean) proves arithmetic progress for a next scalar of width 1–4 and the 16,000-byte bound. [Chunk tests](../src/indexer/chunker/tests.rs) cover paragraph choices, 4,096-byte fragments and empty turns. |
| The first item may exceed the byte limit. The split must still advance for positive item limits. | [Kani](batch.rs) covers 0–3 items and arbitrary nonnegative sizes. [Verus](batch_verus.rs) specifies general length. [Batch](Batch.lean) bounds loaded bytes only when each body cannot grow under its identity. |
| Reuse embedded copies first. A replaced row must reject old inference. | [ChunkReuse](ChunkReuse.lean) assumes the input copy order. [ChunkGeneration](ChunkGeneration.lean) assumes a monotone clock and a working insert trigger. [Save](../src/embedder.rs) also compares content. |
| Every settled item counts once. Only saved items leave the remaining snapshot. | [Retry](Retry.lean) covers split inference. [Embedding](Embedding.lean) covers terminal counts for arbitrary event sequences within the budget. Transient in-flight observations are outside that partition. |
| Each token row has 512 indexed components. | [Embedding](Embedding.lean) proves flat offsets are unique and in range for valid IDs. [Rust](../src/static_embedding.rs) stores fixed-width rows. Header multiplication must fit the machine word. A shape of 2^54 by 512 F16 values would need 2^64 bytes. |

## Search, output and recovery

```mermaid
flowchart TD
    Q{Query on populated index} -->|absent| F[File list]
    Q -->|quotation or Boolean operator| T[Text]
    Q -->|plain terms| V{Usable vectors}
    V -->|none| T
    V -->|probe failed| W[Text with warning]
    V -->|present| I{Model identity}
    I -->|mismatch or unreadable| W[Text with warning]
    I -->|matches or unbound| P[Start text and model work]
    P -->|load or vector failure| W
    P -->|no tokens| T
    P -->|vector query succeeds| H[Fused ranking]
```

[SearchRoute](SearchRoute.lean) models successful command paths with a usable query. Empty indexes, syntax errors, zero limits and early query exits have separate [command](../src/commands/search/tests.rs) and [search](../src/search/tests.rs) tests. A warning sets degraded. The excluded-automation notice alone does not. A trusted record can bypass hashing only in TrustRecord mode. Publishing a verification record requires a successful hash and matching file identities before and after. Filesystem races beyond those observations are outside the proof.

| With fix enabled | Repair orphan vectors | Recover a failing model |
|---|---|---|
| Existing index cannot open | No | Yes |
| Identity unreadable | No | Yes |
| Identity mismatch | No | No |
| Matching or unbound, schema not current | No | Yes |
| Matching or unbound, schema current | Yes | Yes |

[Search](../src/search.rs) and [doctor](../src/commands/doctor.rs) use the same [set of chunk IDs](../src/db.rs) marked `embedded = 1`. A vector left under a reused ID while the new chunk is pending cannot enter the nearest-neighbor search or trigger query embedding on its own. Repair removes that vector and leaves the pending chunk for the next index run. The parent IDs in the orphan proof are the IDs in this set.

A missing path returns before this table. Without fix neither operation runs. [Kani](doctor.rs) checks the two [Rust predicates](../src/commands/doctor/gate.rs) over 7 access cases × 2 fix values × 2 probe results. [DoctorOrphans](DoctorOrphans.lean) proves idempotence of the orphan filter. [Doctor tests](../src/commands/doctor/tests.rs) check repairs and failure reports.

## Remaining model boundaries

| Area | Proven property and assumptions |
|---|---|
| Parsing and classification | [CodexIdentity](CodexIdentity.lean) proves fixed IDs and conflicts persist. [Classification](Classification.lean) proves idempotence with stable inputs and retention when origin is unavailable. Concurrent file and DB changes use [retry tests](../src/classify/reclassification_tests.rs). |
| Database | [SchemaMarkers](SchemaMarkers.lean) treats incompatibilities as one class. It does not validate trigger presence or distinguish refusal messages. [SessionClear](SessionClear.lean) assumes complete ranges enclose every owned row. Search reads the session ID from the matching message. Complete ranges restrict deletion and [chunk creation](../src/indexer/tests.rs). Chunking falls back to session ID across all rows when either bound is missing or non-integer. |
| Query language | [Parser tests](../src/fts_query/tests.rs) cover precedence and nesting. [Search tests](../src/search/tests/syntax.rs) check short terms, same-message conditions and literal searches with a model available. |
| Ranking | [KeywordOrder](KeywordOrder.lean) covers ties, prefix ordering and skipped-score bounds with total ordering and monotone rounding. It does not establish floating-point accuracy or SQLite ranking. |
| Time and display | [Calendar](Calendar.lean) covers the year formula. [Kani](day_cutoff.rs) covers the cutoff for positive days. [ShowWindow](ShowWindow.lean) assumes a valid contiguous hit interval. [Ansi](Ansi.lean) covers the control-character state machine, not arbitrary terminal behavior. |

## Reproduced counterexamples

1. Equal size and modification time do not imply equal contents. Replacing `alpha` with `omega` and restoring the timestamp leaves `alpha` visible after incremental indexing. Rebuilding reads `omega`.
2. The generation table can survive the loss of its insert trigger. After removing only that trigger in the temporary database, rebuilding with two different texts produces the same ID and generation. The content check still distinguishes them. This experiment does not demonstrate an incorrect vector write.

The [reproducer](counterexamples.py) tests these assumptions through the CLI. Neither counterexample authorizes automatic repair. CLI argument parsing, I/O failures, exit codes, platform locking, dependency behavior and benchmark timing remain empirical checks.
