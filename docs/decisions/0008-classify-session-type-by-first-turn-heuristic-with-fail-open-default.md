---
status: "accepted"
date: 2026-06-24
decision-makers: thkt
---

# Classify Session Type by First-Turn Heuristic with a Fail-Open Default

## Context and Problem Statement

`recall search` excludes hook/script/agent-generated sessions from default results so an agent recalling past work is not buried in synthetic noise (#24). To do that, every session must carry a label: interactive (human-driven) or automated. recall derives that label from parser provenance and literal prefixes on the first user turn and persists it in `sessions.session_type`. Two facts make the heuristic incomplete by construction: the text fallback inspects only the first turn and matches a fixed set of prefixes. So the label can be wrong, and it can be absent entirely for sessions indexed before classification existed (NULL rows). The load-bearing question this ADR records is not the marker spelling (ADR-0002 freezes the token strings) but the direction recall errs when the label is uncertain or missing: which way does the classifier round off, and what does an agent see at search time when `session_type` is NULL? Those two stances are the non-derivable design choices, and they must agree, because a wrong default silently hides real sessions from recall.

## Decision Drivers

- A false positive (labeling a human session automated) hides a real session from default search, which directly defeats recall; a false negative (an automated session shown) is mere noise the agent can skim past (classify.rs:5-7)
- NULL `session_type` is not an error condition: every session indexed before #24 has no label, and re-classifying the whole DB is not a precondition for search to work
- The classifier producer literal (classify.rs:20-25) and the search-side default literal (search.rs:175) are not coupled by the compiler, so the default direction is an explicit, reviewable choice
- Markers are matched literally with no config surface, so changes to the marker set affect the first-turn fallback and any gap is a silent mislabel

## Considered Options

- First-turn heuristic plus a search-side default that fails open to interactive (NULL and unmatched both stay findable)
- First-turn heuristic plus a default that fails open to automated (NULL coalesces to automated)
- First-turn heuristic with no default: treat NULL as a third state that errors or is excluded from default search

## Decision Outcome

Chosen option: "fail open to interactive", because it is the only direction under which a session whose classification is uncertain or absent stays visible in default recall. [The classifier](../../src/classify.rs) assigns `Automated` when the parser identifies an automated origin or the first turn starts with a known marker after leading whitespace. Otherwise it assigns `Interactive`, including for empty turns. During reclassification, an unreadable or unverifiable origin preserves an existing label. An unlabeled row uses the first turn as a fallback. Search includes NULL labels in default results.

### Consequences

- Good, because a session indexed before classification (NULL `session_type`) and a session with an unrecognized opener both remain in default search results: an agent never loses a real session to an uncertain label
- Good, because the asymmetry is intentional and one-directional: the cost of a miss is a little noise, never a hidden session, which matches the recall outcome
- Good, because no DB-wide re-classification is required for search correctness; old NULL rows behave as interactive immediately
- Bad, because an automated session whose opener is not in the marker set, or whose synthetic content begins after the first turn, is labeled interactive and pollutes default results until the marker set is extended
- Bad, because the producer literal (classify.rs:20-25) and the COALESCE default (search.rs:175) are two literals the compiler cannot keep in sync; their token spelling is governed by ADR-0002, but their agreement on direction is enforced only by review and the test below

### Confirmation

[Classifier tests](../../src/classify/tests.rs) cover leading whitespace, blank turns and quoted markers. [Integration tests](../../src/classify/integration_tests.rs) check labels from indexing and reclassification and their visibility in keyword and vector search. [Search tests](../../src/search/tests.rs) also verify that an unlabeled row remains visible when a labeled automated row is excluded.

## More Information

### Relation to ADR-0002

ADR-0002 freezes the `"interactive"` / `"automated"` token spelling as a stable persisted/emitted contract. This ADR does not restate that freeze; it records the orthogonal decision of which token is the fail-open default and why (agent findability), and the contract of the heuristic that produces the token.

### Reassessment Triggers

- A new automated wrapper appears that the literal marker set does not cover, so genuine automated sessions classify interactive and pollute default search; extend `AUTOMATED_MARKERS` (classify.rs:34-42) and add a marker test
- An automated session is observed whose first turn is a benign human-like opener with synthetic content only later; first-turn-only classification would need to widen its scan window
- A real human opener is found to collide with a marker prefix (the single false-positive case the asymmetry forbids), which would force loosening or anchoring that marker
