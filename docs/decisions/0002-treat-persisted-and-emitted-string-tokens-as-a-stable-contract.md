---
status: "accepted"
date: 2026-06-15
decision-makers: thkt
---

# Treat Persisted and Emitted String Tokens as a Stable Contract

Database rows and JSON consumers outlive a Rust enum definition. Keep the strings that cross those boundaries stable. Renaming an internal variant is safe only if the stored and emitted spellings stay the same. Changing a token requires a plan for existing rows and consumers.

- The [parser](../../src/parser/mod.rs) reads and writes source and message role tokens.
- [Classification](../../src/classify.rs) stores `interactive` and `automated`. The [search filter](../../src/search/filter.rs) treats a NULL label as interactive, so older unlabeled sessions remain visible by default.
- [Source enumeration](../../src/indexer/scan.rs) reports both partially and wholly missing root sets as `missing_root`. An unreadable directory reports `incomplete_enumeration`. These spellings appear in `skipped_roots[].reason`.
- The CLI error tokens and their exit codes are listed in [DR 0006](0006-adopt-recall-specific-exit-code-routing-extending-scout-adr-0066-group-2.md).
