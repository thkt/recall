# Updating the Rust bindings

When importing llama-cpp-rs, keep the standalone Cargo manifests and example-target adjustments.
In `LlamaTimings::new`, initialize `n_reallocs_diff` and `n_reallocs_same` to zero.
Keep bindgen's Rustfmt formatter with logging and Prettyplease disabled.
Gate both the CUDA discovery dependency and its build-script code on the CUDA feature
so Metal builds do not require it.

## Accepting and retiring llama.cpp patches

For a performance-only patch, run `real_model_bit_dump_for_build_parity` on the same host
with the same verified artifacts. Set `RECALL_GEMMA_TEST_ARTIFACT_DIR` to their directory
and `RECALL_GEMMA_TEST_BITS_OUT` to a different output file for each run.

```sh
cargo test --locked --release --bin recall real_model_bit_dump_for_build_parity -- --ignored
```

Run twice with `RECALL_LLAMA_SKIP_PATCHES=1` and compare the dumps with `cmp`.
If they match, unset the variable and run once with the patch. Accept it only if
token IDs, vocabulary pieces and embedding bits match the baseline byte for byte.

When the pinned submodule includes upstream commit `824eaecf48`, remove the
[vocabulary-load backport](llama-cpp-sys-2/patches/0001-llama-30679-faster-vocab-load.patch)
and update the [test that expects its filename](../tests/llama_patches.rs) in the same change.
