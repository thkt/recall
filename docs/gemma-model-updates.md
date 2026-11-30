# Gemma model validation, updates, and rollback

Use `recall model manifest` to inspect the selected encoder, pinned artifact revisions and checksums, tokenizer, pooling, prefixes and token limits. The default is EmbeddingGemma 2 BF16. [Model specification](../src/model.rs)

## Independent validation

Use synthetic session roots and a separate database for each model identity. The [verification guide](../scripts/README.md#independent-model-update-and-rollback) runs the CLI against temporary indexes, checks the stored vectors and verifies that restoring the original model and index reproduces its search results.

## Index identity

Default indexes live at
`$XDG_DATA_HOME/recall/indexes/<model-identity>/recall.db`, falling back to
`~/.local/share/recall/indexes/<model-identity>/recall.db`. `<model-identity>` is
`ModelSpec::identity`: the SHA-256 of the selected manifest's fields as recall serializes
them. It is not the SHA-256 of the manifest file. `recall status --verbose` prints the
database path in use. Each database records that value in the `fingerprint` column of
`embedding_identity`, next to the manifest. `RECALL_DB` and
`--db-path` still override the path, but do not override identity checks.

The legacy `~/.local/share/recall/recall.db` is left in place. Every command refuses an
index whose schema predates v0.14.0 before checking its model identity. See the
[index recovery instructions](../README.md#index). For an index recorded
under another model identity, semantic reads fall back to FTS with a degraded note,
status and doctor flag the mismatch, and writes refuse before any schema change,
including when the index is empty. Existing session/message
deletion rules and generation-checked embedding saves remain in force.

## Evaluate an update

1. Archive the currently selected manifest with `recall model manifest` and keep
   its model, tokenizer, binary/backend version, and matching index.
2. Create a separate manifest with full revisions and verified checksums. The
   schema rejects unknown keys and unsupported pooling, dimensions, and splitting.
   A different supported artifact or prefix produces a different fingerprint.
3. Download or stage the candidate artifacts in a separate directory. Build a
   separate index using explicit fixture roots and `--db-path`. Never copy new
   vectors into the currently adopted model's index.
4. Compare the same fixed queries and new independent intents against the currently
   adopted Gemma. Preserve nDCG@10, useful-session and useful-excerpt Success@5,
   paired intervals and the two-point tolerance, including identifier, filter and
   long-text diagnostics. Repeated paraphrases alone do not add independent intents.
5. Recheck real CLI/probe output, token boundaries, resume/no-change behavior and
   resource use with matched timing boundaries. Encoder time and end-to-end CLI
   time are separate measurements. Review the evidence before promotion.

## Roll back

Select the archived manifest and its original matching database; do not relabel
the candidate database as the old model. A saved old manifest reproduces the old
default namespace. With explicit paths:

```sh
RECALL_MODEL_DIR=/absolute/previous/model \
recall --model-manifest /absolute/previous/manifest.json \
  --db-path /absolute/previous/index.db search 'query'
```

For an encoder/backend code rollback, retain and restore the corresponding binary
as well. Keep the previous artifacts and matching index until the successor has been reviewed.

## CI verification

The [CI workflow](../.github/workflows/ci.yml) runs the public model tests on main and conditionally on pull requests. See the [CI and host verification guide](wiki/host-only-model-verification.md) for the triggers, the CLI probe exit codes, and how to tell successful GPU inference from a text-only fallback. For the two local test commands and artifact setup, see [public-model tests](../scripts/README.md#public-model-tests).
