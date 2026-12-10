//! Makes the folder tests create their temporary folders in.
//!
//! `.cargo/config.toml` points `TMPDIR` at `local/tmp`, and cargo hands
//! that to build scripts as well as to tests. A fresh checkout has no
//! such folder (`local/` is git-ignored), and every `tempfile::tempdir()`
//! then fails with "No such file or directory". Every crate with such tests
//! depends on this one, so making the folder here covers them all.

fn main() {
    let Some(dir) = std::env::var_os("TMPDIR") else { return };
    if let Err(e) = std::fs::create_dir_all(&dir) {
        println!("cargo:warning=could not create the test temp folder {}: {e}", std::path::Path::new(&dir).display());
    }
    // Run again if the folder goes away (cargo treats a missing path as changed).
    println!("cargo:rerun-if-changed={}", std::path::Path::new(&dir).display());
    println!("cargo:rerun-if-env-changed=TMPDIR");
}
