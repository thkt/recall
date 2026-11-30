---
status: "accepted"
date: 2026-06-17
decision-makers: thkt
---

# Forbid Blanket Deletion in the Index Rebuild Path

## Context and Problem Statement

`rebuild` (and any future reset/reset-index path) must re-derive the index from the JSONL session roots. The obvious implementation is "blanket `DELETE FROM sessions` then re-scan and re-insert". At the time of this decision, recall loaded `existing` even under force and routed scan-based deletions through the source-keyed `cleanup_orphans` (both in `index_from_dirs`, src/indexer.rs). Enumeration and cleanup shared a `fully_read` flag through `RemovalGate` (src/indexer/scan.rs). A blanket DELETE bypasses that proof, and the failure mode is silent and unrecoverable: if the Claude or Codex root is missing or unreadable for one run (an unmounted volume, a transient permission error, a depth-truncated tree), a DELETE-then-rescan wipes every session under that root before the scan can prove the files were actually deleted (#177). The index is the only place those parsed sessions live, so the loss does not reverse on the next run.

## Decision Drivers

- A rebuild that destroys the index on a transient root outage is a data-loss bug, and the index is the only durable copy of the parsed sessions
- Enumeration, session cleanup and diagnostic cleanup must use the same evidence of a missing path
- No current test exercises a future reset/export-reset delete path, so the constraint binding those paths cannot be compiler- or test-enforced today
- Deletion requires a stored path to be absent from a scan that covered it

## Considered Options

- Forbid blanket deletion: route every removal through `cleanup_orphans`, gated on a fully-scanned root
- Blanket `DELETE FROM sessions` then re-scan and re-insert on every rebuild
- Delete eagerly but restore from a pre-rebuild backup if the scan comes back short

## Decision Outcome

Chosen option: "Forbid blanket deletion", because it is the only option that never destroys a row the current run could not prove deleted, and it keeps `rebuild` a superset of `index` (re-index every present file) rather than a destructive reset.

### Consequences

- Good, because a missing or unreadable root preserves its unseen sessions
- Good, because any enumeration uncertainty (a `read_dir` error, a per-entry `file_type` failure, or a `MAX_DIR_DEPTH` truncation) flips `fully_read` to false, so the conservative branch is the default rather than an explicit special case (#181, `collect_from_entries` in src/indexer/scan.rs)
- Good, because a `None`-typed source row (an unrecognized DB value) is also preserved rather than deleted
- Good, because a source with several roots (Codex `sessions/` and `archived_sessions/`, #395) keeps the same guarantee per root. One unreadable root blocks every deletion for the source. A session that just moved into that root would otherwise be deleted from the root it left. A missing root preserves only the rows under it, and the other root still reconciles. A root counts as missing when it does not exist or is not a directory. A root that `stat` cannot inspect, such as one behind a permission error, counts as unreadable. A root that is not an absolute path, such as one from an empty environment variable, also counts as unreadable (#398). recall does not read such a root, since it would resolve against the working directory
- Bad, because a genuinely deleted session under a root that fails to enumerate lingers as a stale row until a clean run of that root confirms its absence
- Bad, because the invariant is a code-review constraint on new delete paths, not a type the compiler enforces

### Confirmation

`scan_roots` records the enumeration result for each source. `ScanCoverage::presence` uses that result and the discovered paths to classify a stored path as seen, confirmed missing, or unverified. `reconcile_unseen_sessions` uses this classification both to remove sessions and to count preserved rows. `cleanup_parse_diagnostics` uses it to remove obsolete diagnostics. Tests cover directory-entry errors, depth truncation, missing roots, and a missing archive while the live tree is only partially readable. Future reset paths must apply the same deletion rules. The [index update state diagrams](../index-update.md) show the ownership checks and the effect of deferring a session until its model returns.

Both commands use the following transitions for an existing session. A compressed Codex log with a plain sibling stays in the set of seen paths even though only the plain log enters parsing and legacy file backfill.

```mermaid
flowchart TD
    A{Stored path seen?} -->|Yes| K[Keep]
    A -->|No| C{Did enumeration cover this path?}
    C -->|No| P[Keep and count if the source is known]
    C -->|Yes| D{Update deferred or ownership changed?}
    D -->|Yes| K
    D -->|No| R[Remove session and dependent rows]
```

The indexer tests compare stored rows and vectors across incremental runs and rebuilds. The command test `skipped_roots_alone_degrade` uses a working model to isolate the root warning. The CLI test `skipped_roots_report_the_same_reason` checks the public JSON and stderr against the same expected remedy.

This command runs the coverage and backfill contract tests.

```sh
cargo nextest run --locked -E 'test(indexer::) | test(skipped_roots_)'
```

Two changes in a disposable checkout demonstrate what these tests detect. Treating an incomplete scan as proof of deletion makes `an_unreadable_archive_or_parent` report zero preserved sessions instead of two. Letting legacy backfill open paths outside the selected inputs makes `legacy_file_backfill_retries_only` mark four rows instead of three and prematurely completes the compressed session in `compressed_codex_log_keeps_its_session`.

## More Information

### Reassessment Triggers

- A reset or reset-index command is added that must clear rows a scan cannot reach (then design its delete gate against this ADR before merging)
- The source enumeration gains a reliable "this root is genuinely empty" signal distinct from "this root failed to enumerate", which would let cleanup delete confirmed-empty roots
