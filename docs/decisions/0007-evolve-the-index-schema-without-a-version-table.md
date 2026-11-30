---
status: "accepted"
date: 2026-06-24
decision-makers: thkt
---

# Evolve the Index Schema Without a Version Table

Recall inspects the SQLite schema when opening an index. Table definitions identify which features are present. A separate schema version would duplicate that information and could disagree with the stored tables.

[Schema detection](../../src/db/schema.rs) distinguishes empty, complete, incomplete and unsupported shapes. Read-only commands do not upgrade a database. The write path rejects schemas older than v0.14.0 before creating tables or applying supported upgrades. See [DR 0022](0022-refuse-indexes-built-before-v0140.md) for the compatibility boundary.

Supported upgrades check the relevant table or column before changing it. Message and embedding rowid ranges and the int8 conversion are applied transactionally so an interrupted upgrade can be retried. See [database initialization](../../src/db.rs).
