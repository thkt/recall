---
status: "accepted"
date: 2026-07-19
decision-makers: thkt
---

# Adopt No-Prefix Descriptive Test Names Repo-Wide

Name each new test after the behavior it checks. Omit the `test_` prefix: the test runner already identifies the function as a test, and a descriptive name makes a failure understandable in the test report.

Rename older tests as they are touched to avoid unrelated churn. Keep assertions unchanged in a rename-only change so a reviewer can distinguish a new name from a new expectation.
