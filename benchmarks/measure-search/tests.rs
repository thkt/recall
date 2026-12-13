use super::*;
use std::env;
use std::os::unix::fs::PermissionsExt;
use std::slice;

#[test]
fn full_precision_and_even_rounding_determine_the_verdict() {
    for (s, pass) in [(2.0, true), (2.0004, false)] {
        let summary = measure(&["q"], 3, 2.0, &[], |_| Ok((s, false, true))).unwrap();
        assert_eq!(summary.p95_seconds, s);
        assert_eq!(summary.passes(2.0), pass);
    }
    let mixed = measure(&["first", "slow"], 2, 0.3, &[], |q| {
        Ok((if q == "slow" { 0.4 } else { 0.1 }, false, false))
    })
    .unwrap();
    assert_eq!(mixed.over_limit, 2);
    assert!(!mixed.passes(0.3));
    let mut samples = (0..=30).rev();
    let summary = measure(&["q"], 30, 28.0, &[], |_| {
        Ok((f64::from(samples.next().unwrap()), false, false))
    })
    .unwrap();
    assert_eq!(
        (
            summary.p50_seconds,
            summary.p95_seconds,
            summary.max_seconds,
            summary.over_limit
        ),
        (14.5, 27., 29., 1)
    );
    assert!(summary.passes(28.));
}

#[cfg(target_os = "macos")]
#[test]
fn every_measured_search_starts_after_all_requested_files_are_evicted() {
    let dir = tempfile::tempdir().unwrap();
    let files = [dir.path().join("index.db"), dir.path().join("index.db-wal")];
    for p in &files {
        fs::write(p, vec![37u8; 65536]).unwrap();
    }
    let mut order = Vec::new();
    let mut run = |q: &str| {
        for p in &files {
            if !order.is_empty() {
                assert_eq!(page_cache::fraction_in_memory(p)?, 0.0);
            }
            fs::read(p)?;
        }
        order.push(q.to_owned());
        Ok((0.4, false, true))
    };
    let summary = measure(&["first", "second"], 2, 0.3, &files, &mut run).unwrap();
    assert_eq!(order, ["first", "first", "first", "second", "second"]);
    assert_eq!(summary.left_in_memory_fraction, Some(0.0));
    assert_eq!((summary.over_limit, summary.degraded), (4, 4));
    assert!(!summary.passes(0.3));
}

#[test]
fn reports_only_counts_and_times_for_success_slow_and_failed_searches() {
    let dir = tempfile::tempdir().unwrap();
    let binary = dir.path().join("recall");
    fs::write(
        binary.with_extension("base"),
        env::var_os("RECALL_MODEL_DIR")
            .unwrap_or_default()
            .as_encoded_bytes(),
    )
    .unwrap();
    fs::write(
        &binary,
        r#"#!/bin/sh
test "$RECALL_DB" = "fixture.db" || exit 9
if [ "$1" = "status" ]; then
    echo '{"data":{"sessions":3,"qa_chunks":5,"embedded":5,"model_ready":true,"private":"secret"}}'
    exit 0
fi
test "$1" = "search" && test "$3" = "--json" || exit 9
case "$2" in
  bad) echo 'private failure' >&2; exit 65 ;;
esac
degraded=false
if ! printf %s "$RECALL_MODEL_DIR" | cmp -s - "$0.base"; then
    test -d "$RECALL_MODEL_DIR" && test -z "$(ls -A "$RECALL_MODEL_DIR")" || exit 9
    degraded=true
fi
echo "{\"degraded\":$degraded,\"data\":{\"results\":[\"private-session\"]}}"
"#,
    )
    .unwrap();
    fs::set_permissions(&binary, fs::Permissions::from_mode(0o700)).unwrap();
    let queries = dir.path().join("queries");
    let mut args = Args::parse_from([
        Path::new("measure-search"),
        &binary,
        &queries,
        Path::new("--db-path"),
        Path::new("fixture.db"),
        Path::new("--runs"),
        Path::new("2"),
    ]);
    args.limit_seconds = f64::MAX;
    for (query, failed, expected_over, pass) in [
        ("private query", 0, 0, true),
        ("bad", 2, 0, false),
        ("slow", 0, 4, false),
    ] {
        fs::write(&args.queries, format!("# skip\n\nfirst\n{query}\n")).unwrap();
        if query == "slow" {
            args.limit_seconds = 0.0;
            args.drop_from_memory.push(args.queries.clone());
        }
        let mut stdout = Vec::new();
        assert_eq!(args.run(&mut stdout).unwrap(), pass);
        let r: Value = serde_json::from_slice(&stdout).unwrap();
        assert_eq!(r["within_limit"], pass);
        assert_eq!(r["queries"], 2);
        assert_eq!(
            r["index"],
            json!({"sessions":3,"qa_chunks":5,"embedded":5,"model_ready":true})
        );
        let cold = query == "slow";
        assert_eq!(
            r["modes"].as_object().unwrap().len(),
            if cold { 4 } else { 2 }
        );
        for (name, degraded) in [("hybrid", 0), ("keyword_only", 4 - failed)] {
            for suffix in if cold {
                &["", "_after_drop"][..]
            } else {
                &[""][..]
            } {
                let m = &r["modes"][format!("{name}{suffix}")];
                assert_eq!(m["runs"], 4);
                assert_eq!(m["failed"], failed);
                assert_eq!(m["over_limit"], expected_over);
                assert_eq!(m["degraded"], degraded);
                assert_eq!(m["left_in_memory_fraction"].is_number(), !suffix.is_empty());
            }
        }
        let output = r.to_string();
        for private in [
            "private query",
            "private failure",
            "private-session",
            "secret",
        ] {
            assert!(!output.contains(private));
        }
    }
}

#[test]
fn invalid_benchmark_inputs_stop_before_writing_a_report() {
    let dir = tempfile::tempdir().unwrap();
    let binary = dir.path().join("recall");
    let queries = dir.path().join("queries");
    let mut args = Args::parse_from([Path::new("measure-search"), &binary, &queries]);
    let rejects = |args: &Args, expected: &str| {
        let mut stdout = Vec::new();
        assert_eq!(args.run(&mut stdout).unwrap_err().to_string(), expected);
        assert!(stdout.is_empty());
    };
    args.drop_from_memory.push(dir.path().join("absent.db"));
    for (limit, input, expected) in [
        (f64::NAN, "needle", "--limit-seconds must be finite"),
        (2.0, "# only comments\n", "the queries file holds no query"),
        (2.0, "needle", "--drop-from-memory names no file: absent.db"),
    ] {
        args.limit_seconds = limit;
        fs::write(&queries, input).unwrap();
        rejects(&args, expected);
    }
    fs::write(&queries, "").unwrap();
    assert_eq!(
        page_cache::drop_files(slice::from_ref(&queries))
            .unwrap_err()
            .to_string(),
        "cannot map queries"
    );
    fs::write(&queries, "needle").unwrap();
    args.drop_from_memory.clear();
    for (script, expected) in [
        (
            "echo unavailable >&2; exit 1",
            "`recall status` failed: unavailable",
        ),
        ("echo '{}'", "status lacks sessions"),
    ] {
        fs::write(&binary, format!("#!/bin/sh\n{script}\n")).unwrap();
        fs::set_permissions(&binary, fs::Permissions::from_mode(0o700)).unwrap();
        rejects(&args, expected);
    }
}
