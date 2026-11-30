---
status: "accepted"
date: 2026-06-24
decision-makers: thkt
---

# Preserve the Recency-Blend Sign Invariant Across Ranking Paths

For equal relevance, a newer session must move toward the top in both keyword and hybrid search. SQLite bm25 assigns better matches more negative ranks, while reciprocal rank fusion gives better matches larger positive scores. Multiplying a raw score without accounting for its sign could reverse the intended ordering.

[Search](../../src/search.rs) negates keyword ranks before ranking. Both paths then multiply scores by the same recency factor and sort in descending order. The factor starts at 1.2 for a new session, its bonus halves every 30 days, and an unknown timestamp has a factor of 1.

For equal adjusted scores, keyword search orders by session ID. Hybrid search preserves the fusion order, which already breaks equal fusion scores by session ID. See the [ranking implementation](../../src/hybrid.rs) and [search contract](../search-routing.md).
