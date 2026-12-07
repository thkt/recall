.PHONY: proofs lean kani verus
proofs: lean kani verus

lean:
	@set -e; for proof in verification/*.lean; do \
		lean +leanprover/lean4:v4.36.0 -DwarningAsError=true "$$proof"; \
	done

kani:
	kani --target-dir target/kani-days verification/day_cutoff.rs
	kani --target-dir target/kani-batch verification/batch.rs
	kani --target-dir target/kani-vector-range verification/vector_range.rs

VERUS ?= verus
verus:
	$(VERUS) --crate-type lib verification/batch_verus.rs
