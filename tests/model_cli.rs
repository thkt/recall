use std::process::Command;

fn scenario(name: &str) {
    let status = Command::new("python3")
        .args([
            "-I",
            "tests/scenarios.py",
            env!("CARGO_BIN_EXE_recall"),
            name,
        ])
        .status()
        .expect("Python 3 is required for the CLI tests");
    assert!(status.success(), "{name} failed: {status}");
}

macro_rules! offline {
    ($($case:ident),*) => {
        $(
            #[test]
            fn $case() {
                scenario(stringify!($case));
            }
        )*
    };
}

offline!(
    check_queries,
    query_edges,
    question_scope,
    inspect_windows,
    inspect_references,
    reject_old_index,
    lifecycle,
    invalid_indexes,
    scan_changes,
    stale,
    corrupt_rows,
    manifest,
    streams,
    preview
);

#[test]
#[ignore = "requires RECALL_TEST_MODEL_DIR"]
fn public_model_cli_contract() {
    scenario("semantic");
}
