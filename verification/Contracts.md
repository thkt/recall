# Recall contracts

## Indexing and stored data

```mermaid
stateDiagram-v2
    [*] --> Parsed: parse and commit
    Parsed --> Parsed: chunk transaction rolls back
    Parsed --> CurrentEmpty: commit zero chunks
    Parsed --> CurrentWithChunks: commit one or more chunks
    CurrentEmpty --> Parsed: changed log is parsed
    CurrentWithChunks --> Parsed: force reparse not deferred for a missing model
    CurrentWithChunks --> CurrentEmpty: reconcile to zero in one transaction
    CurrentWithChunks --> CurrentWithChunks: reconcile and retain or insert chunks
```

**Chunk state.** Parsing writes −2. The chunk transaction commits its rows and marker 2 together. An unchanged current session can skip all message reads even when it owns zero chunks. Incremental reuse requires a current marker and an owned chunk. Other pending markers (NULL or negative) finish at 0. [Stateright model using SQLite](../src/indexer/tests/chunk_states.rs) · [Marker logic](../src/indexer/chunk_state.rs)

**Reuse.** For identical bodies, reuse embedded copies first, then the lowest ID within each priority. Reordering questions can therefore produce different IDs after incremental indexing and rebuilding. [Lean](ChunkReuse.lean) · [Reuse tests](../src/indexer/tests/reuse.rs)

```mermaid
stateDiagram-v2
    [*] --> Missing
    Missing --> Missing: root absent or not a directory, path recorded
    Missing --> ReadExcept: directory read completely
    Missing --> Incomplete: relative path, metadata error, or directory read partly
    ReadExcept --> ReadExcept: directory read completely
    ReadExcept --> ReadExcept: root absent or not a directory, path recorded
    ReadExcept --> Incomplete: relative path, metadata error, or directory read partly
    Incomplete --> Incomplete: any root
```

**Source coverage.** Each source walks its roots in order: Claude has one, and Codex has the live root then the archive. Every root still contributes the logs it reads, even after the source becomes `Incomplete`. A partial read means a directory or entry error, or the depth limit of 10. A stored path is classified as follows.

| State after the scan | Path seen in this scan | Path under a recorded missing root | Other path |
| --- | --- | --- | --- |
| `Missing` | Seen | Unverified | Unverified |
| `ReadExcept` | Seen | Unverified | Confirmed missing |
| `Incomplete` | Seen | Unverified | Unverified |

Only a confirmed-missing path lets reconciliation remove its session. Kani proves for every state with up to two recorded paths that the Rust transition matches `advance` in the Lean model and that classification matches the table. [Kani on Rust](root_scan.rs) A compressed Codex log shadowed by its plain twin counts as seen but is not read. Any explicit live Codex override, even an empty one, suppresses the default archive, and an empty override is an incomplete root. [Lean equivalence](RootCoverage.lean) · [Rust scan](../src/indexer/scan.rs) · [Archive tests](../src/indexer/tests/archive.rs) · [Override tests](../src/indexer/tests.rs)

**Progress and commit.** The five file outcomes plus remaining inputs account for all discoveries. Overlapping roots can count one file twice. Without a model, a file is deferred when its session has an embedded chunk. While reading files, such a scan replaces only sessions without one, so asking per file gives the answer a set read before the scan would give. Afterwards, a session whose log is confirmed missing is removed unless one of its files was deferred. Two deferred files with one session ID count twice in `files_deferred` and once in `preserved_embedded`. Updated files can roll back before commit. Conversely, rejecting the post-commit FTS automerge reset to 4 produces exit 74 with new sessions persisted and automerge still at 0; no test covers this. [Accounting proof](RootCoverage.lean) · [Deferral proof](DeferredSessions.lean) · [Indexer](../src/indexer.rs) · [SQLite tests](../src/indexer/tests.rs)

**Message ownership.** Delete only owned messages inside the recorded bounds. A missing endpoint on a stored session selects the full rowid domain. With no session row, replacement can clear orphan chunks and links while leaving old messages. When the maximum rowid is occupied, automatic IDs can arrive out of order, so record the minimum and maximum across the new inserts. [Lean](SessionClear.lean) · [Indexer tests](../src/indexer/tests.rs)

**Vector ownership.** Deletion checks both chunk ID and rowid. A foreign recorded range preserves the other chunk’s vectors and can leave orphans. Saving accepts each vector only at the first rowid plus its position, so a recorded range holds exactly that chunk's inserts in any allocation order. Migration sorts each owner's rowids; for ascending rowids, first, last and count establish contiguity. Unsorted endpoints do not: 10, 99, 12 pass the endpoint test for three inserts. [Lean proofs](VectorRemoval.lean) · [Kani rowid checks](vector_range.rs) · [Save tests](../src/embedder/tests.rs) · [Migration tests](../src/db/tests.rs)

**Schema and migration.** An incompatible core definition takes precedence over missing tables. Creating missing definitions restores a current schema if existing core definitions are compatible and all auxiliary tables are present. Recognition uses textual markers: it accepts `old_generation` and can miss a missing primary key. Message-range and vector-range migration commit together, so a vector row whose `chunk_id` is not an integer leaves neither repair committed. Converting float vectors to int8 commits separately afterwards. [Lean](SchemaMarkers.lean) · [SQLite tests](../src/db/tests.rs)

## Parsing and classification

**Session identity.** Classification reads the supplied open descriptor, even after unlink. A Codex metadata ID can replace a provisional `rollout-` ID; conflicts persist. Claude checks even hidden meta turns for ID conflicts, but only visible turns contribute records and sidechain evidence. [Codex proof](CodexIdentity.lean) · [Claude proof](Classification.lean) · [Parser tests](../src/parser/tests.rs)

**Text boundaries.** Leading empty text blocks contribute nothing; subsequent blocks add a separator even when empty. Q&A bodies join nonempty answers, retain turn-wide row bounds and repeat the question if the answer fits or four bytes remain after the separator. Index fragments are at most 4,096 bytes. Splitting at consecutive newlines can discard a newline while the stored message retains it. Fragments are cut before token windowing, and the independent verifier checks that every fragment of a long document has a vector. [Lean byte bounds](ChunkBudget.lean) · [Block tests](../src/parser/tests.rs) · [Boundary tests](../src/indexer/chunker/tests.rs) · [Independent verifier](../tests/verify-gemma-independent/main.rs)

**Dates.** Conversion follows the proleptic Gregorian calendar. A record timestamp is `YYYY-MM-DDTHH:MM:SS` in ASCII digits with hour below 24 and minute and second below 60, then an optional `.` with zero or more digits, then `Z`. Surrounding whitespace is trimmed and fractions truncate to milliseconds. A Codex slug starts with the first `sessions/YYYY/MM/DD` directory that is a valid date, else a valid date after `rollout-` in the filename, and ends with the filename's 8-hex short ID; with neither, it is the first 8 characters of the session ID. [Lean](Calendar.lean) · [Calendar tests](../src/date/tests.rs) · [Timestamp tests](../src/parser/tests.rs) · [Filename tests](../src/parser/codex/tests.rs)

```mermaid
flowchart TD
    S[Read database version and snapshot] --> R[Read source files]
    R -->|Readable file stamp changed during read| T[Retry]
    R -->|Prepared preview| P[Return preview]
    R -->|Prepared apply| L[Begin immediate transaction]
    L -->|Writer busy| T
    L -->|Acquired| C{Version and all file stamps still match?}
    C -->|No| B[Roll back]
    B --> T
    C -->|Yes| U[Write labels and commit]
    T -->|Attempts left| S
    T -->|Third attempt exhausted| E[Return temporary failure]
```

**Labels.** For known provenance, either an automated origin or an automated opener sets the label. Stable inputs make apply idempotent. Unavailable provenance preserves an existing label. Preview flattens newlines in its 80-character excerpt; a newline in the session ID can still split one result across two lines. No test covers either. [Lean](Classification.lean) · [SQLite tests](../src/classify/integration_tests.rs) · [CLI tests](../tests/cli_integration.rs)

**Accepted race.** The file check observes size, mtime, permissions and open success. Replacing `"isSidechain":true` with `"isSidechain":null` and restoring mtime can commit the earlier automated label. The next full pass reads interactive. Frequency in ordinary use is unknown. [Reproduction](../src/classify/reclassification_tests.rs)

## Embedding and model loading

**Batch bounds.** Each snapshot page is the longest prefix within 1,024 items and 8 MiB, admitting an oversized first item when the item limit is positive. Inference batches are 128-item slices of a page. Verus covers arbitrary lengths given a deterministic, total, nonnegative size callback and standard saturating addition. Kani checks the returned slice lengths and addresses for up to three items. [Verus](batch_verus.rs) · [Rust loop](../src/batch.rs) · [Kani](batch.rs)

**Snapshot and save.** A chunk is embedded exactly while it records a vector range, and it owns vectors exactly then. Counting and scheduling find pending chunks (no recorded vector range) through their partial index and never read the vector table; scheduling also reads each chunk's generation and byte length. The byte bound applies to fetched bodies only if each fits its snapshot size: growing two 9-byte bodies in place can load more than 8 MiB. Saving rechecks ID, content and generation. Restoring content can permit overwrite; reinsertion with a new generation prevents it. Counter exhaustion rejects the insert. [Page proof](Batch.lean) · [Generation proof](ChunkGeneration.lean) · [Generation counter test](../src/db/tests.rs) · [Stateright model using SQLite](../src/embedder/tests/embedded_states.rs) · [Writer tests](../src/embedder/tests.rs)

```mermaid
flowchart TD
    batch[Infer whole batch] -->|Succeeded| next[Continue with next batch]
    batch -->|Failed| size{Size of failed batch?}
    size -->|One| count[Count all chunks in this batch as inference failures]
    size -->|Two or more| halves[Infer left half, then right half]
    halves -->|Both failed| count
    halves -->|Only one failed| size
    halves -->|Both succeeded| next
    count --> next
```

Each attempt embeds distinct texts in first-occurrence order. An inference error or wrong output count fails the attempt. On success, save that batch immediately. A rollback contributes zero saved chunks and the batch keeps its successful inference outcome. Once all batches finish, return the first save error, if any. For at most 2^k positions, retries add at most 2k inference calls. Across a run, the cumulative `chunks_saved` reported after each batch that saved a chunk strictly increases and never exceeds the snapshot size. [Lean](Retry.lean) · [SQLite tests](../src/embedder/tests.rs)

**Installation.** Index identity is SHA-256 of the compact UTF-8 manifest. Indexing a mismatched index exits 65 and leaves the database unchanged; search returns text-only results with a note. Under the cache lock, weights publish before the tokenizer; failure on the second file preserves the old tokenizer, and successful retry installs the pair. The proof assumes one writer and the reported rename outcome. [Lean](CacheInstall.lean) · [Cache tests](../src/model/cache_tests.rs) · [CLI tests](../tests/cli_integration.rs)

| Probe route | Before loading in the parent | After parent load | If the parent self-check fails |
| --- | --- | --- | --- |
| Cached load with acquired skip marker | Check GPU availability in the parent | Self-check, then return model | Invalidate trusted records and return probe failure |
| Isolated probe, recording enabled | Run isolated model probe | Self-check, record success and return model | Invalidate trusted records, warn and return model |
| Isolated probe, recording unavailable or disabled | Run isolated model probe | Return model directly | — |

Only cached loads (index, rebuild, search and model serve) can take the first route; doctor always probes, and model download runs only the isolated probe. Without `--force`, index first uses a resident server's model when its socket answers and then loads nothing itself. A load that skips the isolated probe holds the marker through the parent self-check and attempts removal on success or error. If the marker cannot be acquired, the isolated probe runs.

**Trust records.** A new artifact record requires a successful hash between matching metadata snapshots. Unreadable, malformed or extended records trigger hashing. Backend, load or probe failure invalidates records trusted on entry; a freshly verified digest survives. Probe records and the resident socket share an environment key. An unlocked or over-30-second running marker disables skipping for that environment. If publishing the prohibition fails, removing the marker can allow skipping again. [Lean](CacheInstall.lean) · [Artifact tests](../src/model/artifact_record_tests.rs) · [Marker tests](../src/model/probe_record_tests.rs) · [Model tests](../src/model/tests.rs)

## Search

| Contract | Evidence |
| --- | --- |
| Every positive i64 day count is accepted. Include dated rows at or after the cutoff and exclude NULL. At 213503982335 days every representable clock covers all dated rows. The former debug overflow starts at 106751991168 days. | [Kani on Rust](day_cutoff.rs) · [Lean](Calendar.lean) · [Filter tests](../src/search/tests/filters.rs) |
| Short words expand to at most 25 terms each. Divide the remaining budget (initially 100) by each lookup size, counting an empty lookup as one. Zero remaining is equivalent to exceeding 100 combinations. Then retain only fixed trigram anchors in order; later lookup errors still propagate. No surviving terms gives no plan. Unmatched short terms retain their embedding text. | [Lean](Vocabulary.lean) · [Query tests](../src/fts_query/tests.rs) |
| AND and left NOT inherit scope, OR makes a required branch alternative, and right NOT excludes its branch from embedding. Only required NOT creates session-wide exclusions. A failed exclusion lookup drops vector-only owners while preserving keyword hits. | [Lean](OperatorScope.lean) · [Hybrid cases](../src/search/tests/syntax.rs) |
| Stored message ranges name a hit's session only when no two nonempty ranges overlap. Otherwise, or when any sessions row has a NULL or non-integer endpoint or a non-text ID, or the range columns are absent, every hit reads the session ID stored on its message. With disjoint ranges, the last range starting at or before the row is the only one that can cover it, and a row outside every range reads its stored ID. A row outside its own range but inside another goes to that other session. | [Lean](RangeOwners.lean) · [Boundary tests](../src/search/message_sessions/tests.rs) · [SQLite tests](../src/search/tests/ranges.rs) |
| Keyword order uses adjusted score then session ID. Metadata errors use raw rank then ID. Fusion assigns tied inputs their mean rank and orders by adjusted score, raw fused score, then ID. Prefix equivalence assumes compatible total comparators. | [Lean](KeywordOrder.lean) · [Rank tests](../src/search/hybrid/tests.rs) |
| A skipped hit warrants an incomplete-results warning if a slot is empty or its bound reaches the cutoff. With missing metadata, use the larger of the unboosted and maximally boosted scores, including for negative keyword scores. The proof assumes finite inputs, a factor in [1, MAX_RECENCY_FACTOR] and monotone rounding. File lists count skips only through the last filled slot. | [Bound proof](KeywordOrder.lean) · [Scoring](../src/search.rs) · [Search tests](../src/search/tests.rs) |
| ID-based filters assume unique session IDs. With duplicate metadata, different rows can satisfy different filters. Keyword search displays an owner once but retains each joined row’s rank contribution and decode warnings. | [Label membership proof](Classification.lean) · [SQLite cases](../src/search/tests/filters.rs) |
| Excerpt priority is the one chunk whose range covers the best-ranked hit, then the FTS snippet of the earliest hit, then the nearest vector chunk. A chunk without a range never supplies a text hit’s excerpt. Missing or unreadable candidates fall through; a readable empty body wins. Only ranged and vector chunks supply an ID. | [Excerpt tests](../src/search/tests/excerpts.rs) |
| Show windows count neighbors within one session in rowid order. No hits yield an empty window. A chunk without a range shows the full session. Windowed bodies clip after cleaning to 4,000 scalars plus an ellipsis; full-session bodies retain all cleaned text. | [Lean](ShowWindow.lean) · [Show tests](../src/commands/show/tests.rs) |

## Read-only access and CLI output

Read commands open the index read-only and read `sqlite_master`. If that read fails with CANTOPEN or READONLY and the directory is unwritable, they reopen the checkpoint as immutable; any other failure is an error. Immutable reads can omit the WAL, so a nonempty WAL adds a note telling the user to copy the index with its sidecars and index the copy.

Even a read-only command in a writable directory can create sidecars. An absolute path follows an empty URI authority, so `//var/…` opens like `/var/…`. With a foreign identity and stale snapshot, search reports identity first, status reports the snapshot first, and show reports only the snapshot. [Read-only tests](../src/db/readonly/tests.rs) · [CLI tests](../tests/cli_integration.rs)

- **Doctor and status.** Status counts distinct non-NULL vector owners, including missing chunks. A chunk or vector is an orphan exactly when no row carries its owner key: a NULL session ID hides no orphan chunk, and a NULL vector owner is always an orphan. Repair is idempotent for fixed chunk IDs. The report is healthy exactly when it carries no note, so a failed repair or a stale snapshot reports degraded. [Lean](DoctorOrphans.lean) · [Doctor tests](../src/commands/doctor/tests.rs) · [Status tests](../src/commands/status/tests.rs)

  With `--fix`, the repairs depend on the index as follows. Kani proves the Rust plan matches every row except the first, which is the early return before any check. [Kani on Rust](doctor_gate.rs) Model recovery also requires the model check to be anything but a pass, including "not installed"; it downloads the model and checks it again.

  | Index file | Opens read-only | Schema | Identity | Orphan repair | Model recovery |
  | --- | --- | --- | --- | --- | --- |
  | Absent | — | — | — | No; nothing is checked, not even the model | No |
  | Present | No | — | — | No | Yes |
  | Present | Yes | Current | Matches or unbound | Yes | Yes |
  | Present | Yes | Current | Unreadable | No | Yes |
  | Present | Yes | Not current or unreadable | Matches, unbound or unreadable | No | Yes |
  | Present | Yes | Any | Mismatch | No | No |
- **Terminal text.** Filtering is idempotent in the Lean model. Newlines survive and terminate unfinished escapes. Diagnostic path labels stop at 240 scalars and can collide. An unterminated OSC in a session ID can swallow the inspect suffix in JSON while text retains it. A positive sum of stored invalid-line counts produces one warning quoting both original counts, even when the sum exceeds i64::MAX. [Lean](Ansi.lean) · [Index reporter tests](../src/commands/index/tests.rs) · [Search output tests](../src/commands/search/tests.rs)
- **Search notices.** A missing model suggests download. Excluded automated matches alone leave `degraded` false. A blank current-session ID makes `--only-current` a usage error; nonblank IDs match literally. Keyword search can complete while model loading is pending. The benchmark accepts a mode when all timed children succeed and unrounded p95 meets its limit. [Command tests](../src/commands/search/tests.rs) · [Timing tests](../benchmarks/measure-search/tests.rs)
- **Exits.** Even in JSON mode, help writes text to stdout (0) and unknown flags write text to stderr (64). Invalid Boolean syntax exits 65. Vocabulary lookup errors retain the SQLite diagnostic (74). Model download or probe failures exit 75; unavailable backend exits 70. Only transient errors are retryable. [Error policy tests](../src/error/tests.rs) · [CLI tests](../tests/cli_integration.rs)

## Verification limits and commands

End-to-end proof remains open for source parsing and ownership, classification interleavings, SQLite recovery and migrations, search selection and floating-point scores, terminal model equivalence, cache trust, resident requests and GPU numerics. The original 286-query evaluation directory and matching index are missing; current ranked-result parity remains unverified. [Frozen parity test](../src/native/real_tests.rs)

Run from the repository root. The recorded Verus run used release `0.2026.11.29.f823b28` and Rust 1.100.0.

```sh
kani --target-dir target/kani-days verification/day_cutoff.rs
verus --crate-type lib verification/batch_verus.rs
kani --target-dir target/kani-batch verification/batch.rs
kani --target-dir target/kani-vector-range verification/vector_range.rs
kani --target-dir target/kani-root-scan verification/root_scan.rs
kani --target-dir target/kani-doctor-gate verification/doctor_gate.rs
cargo test --locked --bin recall chunk_states
cargo test --locked --bin recall embedded_states
for proof in verification/*.lean; do
    lean +leanprover/lean4:v4.36.0 -DwarningAsError=true "$proof" || exit 1
done
cargo test --locked --all-targets
```
