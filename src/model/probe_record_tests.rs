use super::*;
use std::os::unix::fs::MetadataExt;
use std::time::Duration;

impl ProbeRecords {
    pub(in crate::model) fn leave_unlocked_marker(&self) {
        self.begin_skipped_load().unwrap()._lock.unlock().unwrap();
    }
}

fn records(dir: &Path) -> ProbeRecords {
    ProbeRecords::new(dir.join("probe"), "env")
}

#[test]
fn environment_key_tracks_binary_model_host_and_sorted_ggml_fields() {
    let var = |k: &str, v: &str| (OsString::from(k), OsString::from(v));
    let vars = [var("GGML_A", "1"), var("GGML_B", "2")];
    let time = 1_700_000_000_000_000_000;
    let key = |len, ns, model, os, hw| environment_key(len, ns, model, os, hw, vars.clone());
    let base = key(1000, time, "model", "25A100", "Mac15,3");
    assert_eq!(
        base,
        "96a9e4ff63bef5361f23a87ebba84a208e6c7339cefc8cc86f34a78771e33357"
    );
    for different in [
        key(1001, time, "model", "25A100", "Mac15,3"),
        key(1000, time + 1, "model", "25A100", "Mac15,3"),
        key(1000, time, "model2", "25A100", "Mac15,3"),
        key(1000, time, "model", "25A101", "Mac15,3"),
        key(1000, time, "model", "25A100", "Mac16,1"),
        key(1000, time, "model", "25A100M", "ac15,3"),
    ] {
        assert_ne!(different, base);
    }
    let with_vars = |vars: Vec<_>| environment_key(1000, time, "model", "25A100", "Mac15,3", vars);
    let [a, b] = vars;
    assert_ne!(with_vars(vec![a.clone()]), base);
    assert_eq!(
        with_vars(vec![var("HOME", "/h"), b, var("XGGML_C", "3"), a]),
        base
    );
}

#[cfg(target_vendor = "apple")]
#[test]
fn host_key_reads_the_executable_os_build_and_hardware_model() {
    assert!(fs::metadata(env::current_exe().unwrap()).unwrap().len() > 0);
    for name in [c"kern.osversion", c"hw.model"] {
        assert!(!sysctl_string(name).unwrap().trim().is_empty());
    }
    assert_eq!(host_key("model").unwrap().len(), 64);
}

#[test]
fn marker_inspection_distinguishes_finished_running_unreadable_and_abandoned_loads() {
    use crate::test_support::permissions::temporary_mode;
    for event in ["finish", "unlock", "unreadable", "timeout", "readonly"] {
        let dir = tempfile::TempDir::new().unwrap();
        let env = records(dir.path());
        let other = ProbeRecords::new(&env.dir, "other");
        env.record_success();
        other.record_success();
        assert!(env.may_skip());
        let marker = env.begin_skipped_load().unwrap();
        let path = marker.path.clone();
        for entry in [env.path("ok"), path.clone()] {
            assert_eq!(fs::metadata(entry).unwrap().mode() & 0o077, 0);
        }
        assert!(
            env.may_skip(),
            "a live locked marker allows a concurrent search"
        );
        if event == "finish" {
            let opened = File::open(&path).unwrap();
            marker.finish();
            assert!(!marker_is_abandoned(&path, &opened).unwrap());
            fs::write(&path, b"replacement").unwrap();
            assert!(!marker_is_abandoned(&path, &opened).unwrap());
            fs::remove_file(&path).unwrap();
        } else {
            if event == "timeout" {
                marker
                    ._lock
                    .set_modified(SystemTime::now() - Duration::from_secs(31))
                    .unwrap();
            } else {
                marker._lock.unlock().unwrap();
                if event == "unreadable" {
                    let _restore = temporary_mode(&path, 0);
                    assert!(!env.may_skip());
                    assert!(!env.no_skip());
                }
            }
            {
                let _restore = (event == "readonly").then(|| temporary_mode(&env.dir, 0o500));
                assert!(!env.may_skip());
                assert_eq!(env.no_skip(), event != "readonly");
            }
            marker.finish();
        }
        let eligible = matches!(event, "finish" | "readonly");
        assert_eq!(env.may_skip(), eligible);
        env.record_success();
        assert_eq!(env.may_skip(), eligible, "recording success after {event}");
        assert!(other.may_skip());
    }
}

#[test]
fn unreadable_or_unwritable_record_is_treated_as_absent_without_an_error() {
    let dir = tempfile::TempDir::new().unwrap();
    let unreadable = records(dir.path());
    fs::create_dir_all(unreadable.path("ok")).unwrap();
    assert!(
        !unreadable.may_skip(),
        "a record that cannot be read is absent"
    );
    unreadable.record_success();
    assert_eq!(
        fs::read_dir(&unreadable.dir).unwrap().count(),
        1,
        "a failed record write leaves no temporary file"
    );

    let blocked = dir.path().join("file");
    fs::write(&blocked, b"not a directory").unwrap();
    let unwritable = ProbeRecords::new(blocked.join("probe"), "env");
    unwritable.record_success();
    unwritable.clear();
    assert!(!unwritable.may_skip());
    assert!(unwritable.begin_skipped_load().is_err());

    let mismatched = records(dir.path().join("other").as_path());
    fs::create_dir_all(&mismatched.dir).unwrap();
    fs::write(mismatched.path("ok"), b"different-key").unwrap();
    assert!(!mismatched.may_skip(), "a record for another key is absent");
}
