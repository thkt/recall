---
status: "accepted"
date: 2026-06-17
decision-makers: thkt
---

# Resolve FTS Hits to Chunks by Source-Message Rowid Range

Use source message rowids to attribute a full-text hit to its chunk. Common short messages can occur in several chunks of one conversation, so a substring match alone cannot identify the right one.

1. The writer inserts messages in conversation order. The [chunker](../../src/chunker.rs) records an inclusive range for each group. Separate groups do not overlap, though chunks split from the same group can share its range.
2. Both ends of a range are present or both are NULL. A known range must have an upper bound at least as large as its lower bound.
3. The [excerpt lookup](../../src/search/excerpt.rs) returns a chunk ID only for an unambiguous range match. A legacy chunk with no range can supply text via a unique substring match. An ambiguous hit falls back to a snippet.
4. The [backfill](../../src/indexer/backfill.rs) compares regenerated chunks to stored chunks in ID order. Both the count and each chunk’s content must match before assigning ranges. A count match alone could attach a message to the wrong text.

See [search routing](../search-routing.md) for the full excerpt selection order.
