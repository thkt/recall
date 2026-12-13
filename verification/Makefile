.PHONY: proofs lean kani verus check test
proofs: lean kani verus

check: lean kani test

test:
	cargo nextest run --profile ci --locked

lean:
	@set -e; for proof in verification/*.lean; do \
		lean +leanprover/lean4:v4.36.0 -DwarningAsError=true "$$proof"; \
	done

kani:
	kani --target-dir target/kani-doctor verification/doctor.rs
	kani --target-dir target/kani-days verification/day_cutoff.rs
	kani --target-dir target/kani-batch verification/batch.rs

VERUS ?= verus
verus:
	$(VERUS) --crate-type lib verification/batch_verus.rs
