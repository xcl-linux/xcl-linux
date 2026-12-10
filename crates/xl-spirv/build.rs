//! Builds the vendored dxil-spirv (`third_party/dxil-spirv`, MIT) with CMake
//! and Ninja into `OUT_DIR` and links its C API statically.
//!
//! The library is always built optimised (`Release`): translating a title's
//! corpus with an unoptimised converter takes many times longer, whatever
//! the Rust profile. Its own CLI tools (and with them SPIRV-Tools and
//! SPIRV-Cross, which are not vendored) are left out.

use std::path::{Path, PathBuf};
use std::process::Command;

/// The static libraries of the C API, dependents first (the linker resolves
/// left to right).
const LIBS: &[&str] = &[
    "dxil-spirv-c-static",
    "dxil-converter",
    "spirv-module",
    "glslang-spirv-builder",
    "llvm-bc",
    "dxbc-spirv",
    "bc-decoder",
    "dxil-utils",
    "dxil-debug",
];

fn run(cmd: &mut Command) {
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("running {cmd:?}: {e} (are cmake and ninja installed?)"));
    assert!(status.success(), "{cmd:?} failed: {status}");
}

fn main() {
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let src = manifest.join("../../third_party/dxil-spirv");
    let src = src.canonicalize().unwrap_or(src);
    println!("cargo:rerun-if-changed={}", src.display());
    println!("cargo:rerun-if-changed=build.rs");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    let build = out.join("dxil-spirv-build");
    std::fs::create_dir_all(&build).expect("creating the build folder");

    let cmake = std::env::var_os("CMAKE").unwrap_or_else(|| "cmake".into());
    if !build.join("build.ninja").exists() {
        run(Command::new(&cmake)
            .arg("-G")
            .arg("Ninja")
            .arg("-S")
            .arg(&src)
            .arg("-B")
            .arg(&build)
            .arg("-DCMAKE_BUILD_TYPE=Release")
            .arg("-DDXIL_SPIRV_CLI=OFF")
            .arg("-DCMAKE_POSITION_INDEPENDENT_CODE=ON"));
    }
    let mut b = Command::new(&cmake);
    b.arg("--build").arg(&build).arg("--target").arg("dxil-spirv-c-static");
    if let Some(jobs) = std::env::var_os("NUM_JOBS") {
        b.arg("--parallel").arg(jobs);
    }
    run(&mut b);

    for lib in LIBS {
        let file = format!("lib{lib}.a");
        let dir = find(&build, &file).unwrap_or_else(|| panic!("{file} not built"));
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib=static={lib}");
    }
    // The C++ runtime (MSVC links its own).
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() != Ok("msvc") {
        println!("cargo:rustc-link-lib=stdc++");
    }
}

/// The folder under `dir` holding `file`.
fn find(dir: &Path, file: &str) -> Option<PathBuf> {
    if dir.join(file).is_file() {
        return Some(dir.to_path_buf());
    }
    for e in std::fs::read_dir(dir).ok()?.flatten() {
        let p = e.path();
        if p.is_dir()
            && let Some(found) = find(&p, file)
        {
            return Some(found);
        }
    }
    None
}
