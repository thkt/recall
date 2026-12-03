# Updating the Rust bindings

When importing llama-cpp-rs, keep the standalone Cargo manifests and example-target adjustments.
In `LlamaTimings::new`, initialize `n_reallocs_diff` and `n_reallocs_same` to zero.
Keep bindgen's Rustfmt formatter with logging and Prettyplease disabled.
Gate both the CUDA discovery dependency and its build-script code on the CUDA feature
so Metal builds do not require it.

## Accepting and retiring llama.cpp patches

For performance-only patches, compare token IDs, vocabulary pieces and embedding
bits on the same host with the same verified model files. Build the baseline with
`RECALL_LLAMA_SKIP_PATCHES=1`, then repeat with the patch enabled. Remove local
backports once the pinned llama.cpp revision includes the upstream change.
