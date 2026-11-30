---
status: "accepted"
date: 2026-06-24
decision-makers: thkt
consulted: scout ADR-0066, scout ADR-0060 (external family-registry refs, not retrievable files; see Context)
informed: AI agent integrators (retry policy consumers)
---

# Adopt Recall-Specific Exit Code Routing Extending Scout ADR-0066 Group 2

## Context and Problem Statement

recall stays anyhow-based internally, yet at the CLI boundary it must hand AI agents a stable signal: agents branch on the process exit code and the JSON `error.code` string to decide whether to retry, fix the invocation, or give up. scout ADR-0066 sorts the CLI family (scout / xr / notch / rurico / amici / sae / yomu / recall / Hook tool) into error-topology groups and places recall in Group 2 (local semantic search), whose baseline is the sysexits-derived set 0 / 64 / 65 / 70 / 73 / 74 / 75 / 104 built on `amici::cli::exit_code::codes`. At the CLI boundary, `error_envelope` in `src/error.rs` assigns one of six classes (UsageError, DataError, Internal, IoError, TempFailure or Unknown). The report supplies both the exit code and the JSON payload. Only TempFailure allows a retry.

scout ADR-0066 and scout ADR-0060 are external family-registry references; they had no record inside recall/docs/decisions/ when this decision was adopted. The recall-specific routing therefore has no local anchor: its prior history was recorded in the issues that shaped it (the replaced `USER_ERROR_MARKERS` stderr-string match that broke on reworded `bail!`, #26 / #82 / #83; the `--json` envelope, #67 Phase 2). An agent integrator or a refactoring contributor cannot read, from one place, which fault maps to which code and why retry is gated to `TempFailure`. A refactor of the classifier could silently shift a class and break agent retry logic.

## Decision Drivers

- AI agent retry policy must stay stable: agents branch on the `error.code` string and the exit code, so the class-to-code mapping is a public contract that must survive refactors
- recall must not drift from the shared Group 2 baseline (`amici::cli::exit_code`), which sae / yomu / rurico / amici also consume
- The `error.code` string tokens intersect ADR-0002 (frozen string tokens) and ADR-0001 (frozen envelope shape); the routing record must point at that intersection
- The JSON `error.code` token and the process exit code must identify the same error class.

## Considered Options

- Cite scout ADR-0066 only, no local ADR (history stays in PR / CHANGELOG)
- Local ADR anchoring recall's routing as a recorded extension of Group 2
- Fork the exit-code policy locally, independent of the family registry

## Decision Outcome

Chosen option: "Local ADR anchoring recall's routing", because scout ADR-0066 and ADR-0060 have no local record here, so citing them alone leaves a refactorer or agent integrator with no readable anchor for recall's actual class table; and forking the policy would drift recall away from `amici::cli::exit_code`, which the rest of the Group 2 family shares. This mirrors sae ADR-0002, which records the same Group 2 extension pattern for sae and notes recall reuses it. The ADR keeps scout upstream and records only recall's local extension as the diff.

### Consequences

- Good, because the six classes recall distinguishes and the `retryable = TempFailure` rule are readable in one place, citable from a classifier refactor PR
- Good, because the boundary between the shared Group 2 baseline and recall's local extension (drop `CANT_CREAT`, add `Unknown` catch-all, the `SanitizeError` split, the `download_error` permanent-vs-transient split) is explicit
- Good, because the agent-facing contract (`error.code` string plus exit code, with retry gated to `TempFailure`) is recorded against the tests that pin it
- Bad, because a revision of scout ADR-0066 Group 2 (a new `amici::cli::exit_code` constant, a changed meaning) requires revising this ADR
- Bad, because adding a `RecallError` variant or a new mapped error type means updating this ADR's table by hand (code review enforces it, as no test reaches an unmapped path)

### Confirmation

Tests in `src/error/tests.rs` check the process code and serialized payload together, including retryability and the optional fields. The spawned CLI tests in `tests/cli_integration.rs` also check success, usage, data and I/O failures.

## More Information

### Routing Table (recall-local extension of scout ADR-0066 Group 2)

The mapping lives in [error.rs](../../src/error.rs). `ErrorCode::code` supplies the number, Serde supplies the token, and `error_envelope` uses the same class for both.

| Exit | `error.code` | Recall routing |
| --- | --- | --- |
| 0 | (none) | Success, including a closed output pipe |
| 64 | USAGE_ERROR | Invalid invocation or `RecallError::Usage` |
| 65 | DATA_ERROR | `DataError`, `QuerySyntax`, `DatabaseRead`, or an empty or unsearchable sanitized query |
| 70 | INTERNAL | `Internal`, including a model download on an unavailable backend |
| 73 | CANT_CREAT | Unused in recall. Output and database I/O failures use 74. |
| 74 | IO_ERROR | Raw I/O or SQLite errors, including vocabulary lookup failures |
| 75 | TEMP_FAILURE | `TempFailure`, including transient download or model probe failures |
| 104 | UNKNOWN | An unclassified error |

Clap handles argument parsing before command dispatch. Once a command runs, its typed error controls its JSON message and recovery hint. Only `QuerySyntax` supplies query syntax guidance. A failed database read can carry recovery guidance in its message.

### Routing Invariants

- Only `TempFailure` is retryable. The serialized report and the doctor check use the same predicate.
- A permanent backend mismatch maps to `Internal`. A failed download or probe maps to `TempFailure`.
- `Unknown` identifies faults that have no typed mapping.
- ADR-0002 freezes the error tokens. ADR-0001 freezes the JSON keys carrying them.

### Reassessment Triggers

- scout ADR-0066 Group 2 baseline is revised (a code added, a meaning changed) or `amici::cli::exit_code::codes` exposes a new constant
- A new `RecallError` variant or a newly mapped error type appears (Group 2 cannot express the topology, or a `CANT_CREAT` output-create path emerges)
- A `BREAKING` routing change is needed (then supersede this ADR)

### Related ADRs

- scout ADR-0066 (CLI exit code policy by error topology) — upstream Group 2 baseline, external family registry, no local record
- scout ADR-0060 (agent-friendly CLI design) — retry-policy context, external, no local record
- recall ADR-0001 (freeze the --json output envelope) — freezes the envelope shape carrying `error.code`
- recall ADR-0002 (persisted and emitted string tokens as a stable contract) — freezes the `error.code` string tokens
- sae ADR-0002 (sae-specific exit code routing extending scout ADR-0066) — sister ADR applying the same Group 2 extension pattern
