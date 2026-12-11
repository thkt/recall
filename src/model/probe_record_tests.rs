use super::*;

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
