#[path = "support/files.rs"]
mod files;
#[path = "../vendor/llama-cpp-sys-2/patches.rs"]
mod patches;

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, SystemTime},
};
use tempfile::TempDir;

const EDIT_SRC_PATCH: &str = "\
diff --git a/src/a.txt b/src/a.txt
index 0000000..0000000 100644
--- a/src/a.txt
+++ b/src/a.txt
@@ -1,3 +1,3 @@
 one
-two
+TWO
 three
";

const ORIGINAL: &str = "one\ntwo\nthree\n";

fn read(root: &Path, relative: &str) -> String {
    fs::read_to_string(root.join(relative)).unwrap()
}

fn modified_time(path: &Path) -> SystemTime {
    fs::metadata(path).unwrap().modified().unwrap()
}

#[test]
fn staged_patches_report_their_filename_and_leave_the_source_untouched() {
    for (name, patch, expected, nested) in [
        (
            "valid.patch",
            EDIT_SRC_PATCH.to_owned(),
            Some("one\nTWO\nthree\n"),
            false,
        ),
        (
            "outside.patch",
            EDIT_SRC_PATCH.replace("src/a.txt", "ggml/b.txt"),
            None,
            false,
        ),
        (
            "stale.patch",
            EDIT_SRC_PATCH.replace("-two", "-not the second line"),
            None,
            true,
        ),
    ] {
        let work = TempDir::new().unwrap();
        if nested {
            let status = Command::new("git")
                .args(["init", "--quiet"])
                .arg(work.path())
                .env_remove("GIT_DIR")
                .env_remove("GIT_WORK_TREE")
                .env_remove("GIT_INDEX_FILE")
                .status()
                .unwrap();
            assert!(status.success(), "git init failed");
        }
        let source = work.path().join("source");
        let staged = work.path().join("target/out/llama.cpp");
        let patches = work.path().join("patches");
        for file in ["src/a.txt", "ggml/b.txt"] {
            files::write(source.join(file), ORIGINAL);
        }
        patches::sync_changed(&source, &staged).unwrap();
        files::write(patches.join(name), &patch);
        let result = patches::apply_patches(&staged, &patches);
        if expected.is_some() {
            assert_eq!(result.unwrap(), [name]);
        } else {
            let error = result.unwrap_err();
            assert!(error.contains(name), "{error}");
        }
        assert_eq!(read(&staged, "src/a.txt"), expected.unwrap_or(ORIGINAL));
        assert_eq!(read(&staged, "ggml/b.txt"), ORIGINAL);
        for file in ["src/a.txt", "ggml/b.txt"] {
            assert_eq!(read(&source, file), ORIGINAL);
        }
    }
}

#[test]
fn syncing_a_staged_tree_rewrites_only_differing_files_and_keeps_the_modification_time_of_the_rest()
{
    let work = TempDir::new().unwrap();
    let staged = work.path().join("staged");
    let dest = work.path().join("dest");
    let long_ago = SystemTime::UNIX_EPOCH + Duration::from_secs(1_000_000_000);
    for (root, name, contents, backdate) in [
        (&staged, "changed", "new", true),
        (&staged, "same", "same", false),
        (&staged, "added", "added", false),
        (&dest, "changed", "old", true),
        (&dest, "same", "same", true),
    ] {
        let path = root.join(format!("src/{name}.txt"));
        let file = files::write(path, format!("{contents}\n"));
        if backdate {
            file.set_modified(long_ago).unwrap();
        }
    }

    let mut rewritten = patches::sync_changed(&staged, &dest).unwrap();

    rewritten.sort();
    assert_eq!(
        rewritten,
        vec![
            PathBuf::from("src/added.txt"),
            PathBuf::from("src/changed.txt")
        ]
    );
    assert_eq!(read(&dest, "src/changed.txt"), "new\n");
    assert_eq!(read(&dest, "src/added.txt"), "added\n");
    assert_eq!(modified_time(&dest.join("src/same.txt")), long_ago);
    assert!(
        modified_time(&dest.join("src/changed.txt")) > long_ago,
        "a rewritten file gets a newer modification time even when the staged file is as old as the destination, so CMake sees the rewrite"
    );
}

#[test]
fn the_linked_llama_cpp_build_no_longer_applies_the_upstream_vocabulary_loading_patch() {
    assert!(
        !llama_cpp_sys_2::APPLIED_PATCHES.contains(&"0001-llama-30679-faster-vocab-load.patch"),
        "APPLIED_PATCHES = {:?}",
        llama_cpp_sys_2::APPLIED_PATCHES
    );
}
