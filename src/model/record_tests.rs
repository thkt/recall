use super::*;
#[test]
fn probe_record_directory_follows_xdg_cache_home_and_stays_outside_embedding_models() {
    let home = OsStr::new("/home/u");
    let xdg = OsStr::new("/xdg/cache");

    let dir = state_dir(None, Some(xdg), Some(home), "probe").unwrap();

    assert_eq!(dir, Path::new("/xdg/cache/recall/probe"));
    assert!(!dir.starts_with("/xdg/cache/embedding-models"));
    assert_eq!(
        state_dir(Some(OsStr::new("/hf")), Some(xdg), Some(home), "probe").unwrap(),
        Path::new("/hf/recall/probe"),
        "HF_HOME comes first, as for the model cache"
    );
    assert_eq!(
        state_dir(None, Some(OsStr::new("relative")), Some(home), "probe").unwrap(),
        Path::new("/home/u/.cache/recall/probe"),
        "a relative XDG_CACHE_HOME is ignored"
    );
    assert_eq!(state_dir(None, None, None, "probe"), None);
}
