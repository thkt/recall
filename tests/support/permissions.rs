use std::{fs, mem::DropGuard, os::unix::fs::PermissionsExt, path::Path};

pub fn temporary_mode(path: &Path, mode: u32) -> impl Drop + '_ {
    let previous = fs::metadata(path).unwrap().permissions();
    fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    DropGuard::new(path, move |p| fs::set_permissions(p, previous).unwrap())
}

#[test]
fn read_only_fixture_rejects_file_creation_and_restores_permissions() {
    use std::io::ErrorKind;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    let original = fs::metadata(path).unwrap().permissions().mode();
    {
        let _restore = temporary_mode(path, 0o555);
        let error = tempfile::tempfile_in(path)
            .expect_err("permission tests require a non-privileged process");
        assert_eq!(error.kind(), ErrorKind::PermissionDenied);
    }
    assert_eq!(fs::metadata(path).unwrap().permissions().mode(), original);
    assert_eq!(fs::read_dir(path).unwrap().count(), 0);
}
