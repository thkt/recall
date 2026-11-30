---
status: "accepted"
date: 2026-06-24
decision-makers: thkt
consulted: scout ADR-0066, scout ADR-0060 (external family-registry refs, not retrievable files; see Context)
informed: AI agent integrators (retry policy consumers)
---

# Adopt Recall-Specific Exit Code Routing Extending Scout ADR-0066 Group 2

Recall follows the Group 2 exit-code convention so callers can decide whether to retry using a stable number and JSON token. The CLI defines these values locally. A single error class supplies both representations, so changing a message cannot change retry policy.

## Exit codes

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

## Retry policy

- Only `TempFailure` is retryable. The serialized report and the doctor check use the same predicate.
- A permanent backend mismatch maps to `Internal`. A failed download or probe maps to `TempFailure`.
- `Unknown` identifies faults that have no typed mapping.
- ADR-0002 freezes the error tokens. ADR-0001 freezes the JSON keys carrying them.
