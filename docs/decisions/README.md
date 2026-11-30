# Decision records

Each record explains a design constraint and why recall adopted it. For implementation details see the [index update](../index-update.md) and [search routing](../search-routing.md) guides.

## CLI and stored values

| Number | Decision | Status | Date |
| --- | --- | --- | --- |
| [0001](0001-freeze-the-json-output-envelope-as-a-stable-consumer-contract.md) | Freeze the --json Output Envelope as a Stable Consumer Contract | accepted | 2026-06-15 |
| [0002](0002-treat-persisted-and-emitted-string-tokens-as-a-stable-contract.md) | Treat Persisted and Emitted String Tokens as a Stable Contract | accepted | 2026-06-15 |
| [0006](0006-adopt-recall-specific-exit-code-routing-extending-scout-adr-0066-group-2.md) | Adopt Recall-Specific Exit Code Routing Extending Scout ADR-0066 Group 2 | accepted | 2026-06-24 |
| [0008](0008-classify-session-type-by-first-turn-heuristic-with-fail-open-default.md) | Classify Session Type by First-Turn Heuristic with a Fail-Open Default | accepted | 2026-06-24 |

## Index storage and updates

| Number | Decision | Status | Date |
| --- | --- | --- | --- |
| [0003](0003-enforce-owner-only-0600-permission-on-index-database.md) | Enforce Owner-Only 0600 Permission on the Index Database | accepted | 2026-06-15 |
| [0004](0004-forbid-blanket-deletion-in-the-index-rebuild-path.md) | Forbid Blanket Deletion in the Index Rebuild Path | accepted | 2026-06-17 |
| [0005](0005-resolve-fts-hits-to-chunks-by-source-message-rowid-range.md) | Resolve FTS Hits to Chunks by Source-Message Rowid Range | accepted | 2026-06-17 |
| [0007](0007-evolve-the-index-schema-without-a-version-table.md) | Evolve the Index Schema Without a Version Table | accepted | 2026-06-24 |
| [0011](0011-never-skip-a-directory-by-its-mtime-in-incremental-indexing.md) | Never Skip a Directory by Its mtime in Incremental Indexing | accepted | 2026-06-24 |
| [0017](0017-keep-session-rows-when-migrating-the-fts-tokenizer.md) | Keep Session Rows When Migrating the FTS Tokenizer | superseded by DR-0022 | 2026-11-23 |
| [0019](0019-delete-session-messages-by-their-stored-rowid-range.md) | Delete Session Messages by Their Stored Rowid Range | accepted | 2026-11-17 |
| [0020](0020-delete-chunk-embeddings-by-their-stored-rowid-range.md) | Delete Chunk Embeddings by Their Stored Rowid Range | accepted | 2026-11-22 |
| [0022](0022-refuse-indexes-built-before-v0140.md) | Refuse Indexes Built Before v0.14.0 | accepted | 2026-11-23 |
| [0024](0024-store-chunk-embeddings-as-int8-at-a-scale-of-300.md) | Store Chunk Embeddings as int8 at a Scale of 300 | accepted | 2026-11-28 |

## Search and ranking

| Number | Decision | Status | Date |
| --- | --- | --- | --- |
| [0009](0009-preserve-the-recency-blend-sign-invariant-across-ranking-paths.md) | Preserve the Recency-Blend Sign Invariant Across Ranking Paths | accepted | 2026-06-24 |
| [0010](0010-segment-cjk-queries-at-script-boundaries-with-a-min-anchor-gate.md) | Segment CJK Queries at Script Boundaries With a Min-Anchor Gate | accepted | 2026-06-24 |
| [0015](0015-search-uppercase-fts5-operators-on-a-separate-path.md) | Search Uppercase FTS5 Operators on a Separate Path | accepted | 2026-11-10 |
| [0016](0016-rank-every-match-before-cutting-search-results-to-the-limit.md) | Rank Every Match Before Cutting Search Results to the Limit | accepted | 2026-11-11 |
| [0018](0018-give-sessions-tied-in-one-search-the-mean-of-their-rrf-ranks.md) | Give Sessions Tied in One Search the Mean of Their RRF Ranks | accepted | 2026-11-16 |
| [0023](0023-resolve-search-matches-to-sessions-by-stored-message-rowid-range.md) | Resolve Search Matches to Sessions by Stored Message Rowid Range | accepted | 2026-11-25 |
| [0025](0025-factor-out-vocabulary-candidates-and-drop-short-hiragana-words.md) | Factor Out Vocabulary Candidates and Drop Short Hiragana Words | accepted | 2026-11-28 |

## Model loading and builds

| Number | Decision | Status | Date |
| --- | --- | --- | --- |
| [0013](0013-skip-the-isolated-model-probe-on-search-in-a-verified-environment.md) | Skip the Isolated Model Probe on Search in a Verified Environment | accepted | 2026-11-02 |
| [0014](0014-apply-upstream-llama-cpp-fixes-as-build-time-patches-on-the-pinned-submodule.md) | Apply Upstream llama.cpp Fixes as Build-Time Patches on the Pinned Submodule | accepted | 2026-11-03 |
| [0021](0021-skip-the-artifact-sha-256-on-search-for-unchanged-files.md) | Skip the Artifact SHA-256 on Search for Unchanged Files | accepted | 2026-11-22 |

## Testing

| Number | Decision | Status | Date |
| --- | --- | --- | --- |
| [0012](0012-adopt-no-prefix-descriptive-test-names-repo-wide.md) | Adopt No-Prefix Descriptive Test Names Repo-Wide | accepted | 2026-07-19 |
