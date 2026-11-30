---
status: "superseded by DR-0022"
date: 2026-11-23
decision-makers: thkt
---

# Keep Session Rows When Migrating the FTS Tokenizer

**Superseded by [DR 0022](0022-refuse-indexes-built-before-v0140.md).** Recall now refuses indexes with the old tokenizer before writing to them.

The original decision required a tokenizer migration to preserve session text and message rowids. A missing log can leave the index as the only remaining copy, and stored chunk ranges refer to those rowids. Refusing the unsupported schema protects that data without performing an in-place tokenizer migration.
