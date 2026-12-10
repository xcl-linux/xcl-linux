//! Builds every `tests/pe/*.c|cpp` into `OUT_DIR` as an MSVC program with the
//! static CRT (`/MT`), the way console titles are built: clang-cl and
//! lld-link against an xwin MSVC sysroot (`XWIN_SYSROOT`, by default `deps/msvc`
//! in the workspace). Such programs import only KERNEL32.
use std::path::{Path, PathBuf};
use std::process::Command;

const DEFAULT_SYSROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../deps/msvc");

fn only_dir(p: &Path) -> PathBuf {
    std::fs::read_dir(p)
        .unwrap_or_else(|e| panic!("{}: {e}", p.display()))
        .flatten()
        .map(|e| e.path())
        .find(|p| p.is_dir())
        .unwrap_or_else(|| panic!("nothing in {}", p.display()))
}

fn main() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/pe");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed={}", src.display());
    println!("cargo:rerun-if-env-changed=XWIN_SYSROOT");
    let root = PathBuf::from(std::env::var("XWIN_SYSROOT").unwrap_or_else(|_| DEFAULT_SYSROOT.into()));
    println!("cargo:rerun-if-changed={}", root.display());
    if !root.join("VC/Tools/MSVC").is_dir() {
        // No MSVC sysroot: build no test programs (the tests that run them
        // say so), so that the workspace still builds without one.
        println!("cargo:warning=no MSVC sysroot at {} (set XWIN_SYSROOT): Windows test programs not built", root.display());
        std::fs::write(
            out.join("programs.rs"),
            "/// `(name, path)` of every built test program (none: no MSVC sysroot).\npub const PROGRAMS: &[(&str, &str)] = &[];\n",
        )
        .unwrap();
        return;
    }
    let msvc = only_dir(&root.join("VC/Tools/MSVC"));
    let kits = only_dir(&root.join("Windows Kits/10/Include"));
    let kit_ver = kits.file_name().unwrap().to_owned();
    let kit_lib = root.join("Windows Kits/10/Lib").join(&kit_ver);
    let includes = [msvc.join("include"), kits.join("ucrt"), kits.join("um"), kits.join("shared")];
    let libs = [msvc.join("lib/x64"), kit_lib.join("ucrt/x64"), kit_lib.join("um/x64")];

    let mut list = String::new();
    let mut entries: Vec<_> = std::fs::read_dir(&src).unwrap().flatten().map(|e| e.path()).collect();
    entries.sort();
    for c in entries.into_iter().filter(|p| p.extension().is_some_and(|e| e == "c" || e == "cpp")) {
        println!("cargo:rerun-if-changed={}", c.display());
        let name = c.file_stem().unwrap().to_str().unwrap().to_string();
        let exe = out.join(format!("{name}.exe"));
        let obj = out.join(format!("{name}.obj"));
        let mut cmd = Command::new("clang-cl");
        let first = std::fs::read_to_string(&c).unwrap_or_default().lines().next().unwrap_or_default().to_string();
        let crt = if first.contains("link: md") { "/MD" } else { "/MT" };
        cmd.args(["/nologo", "/O1", crt, "/EHsc", "/GS", "-fuse-ld=lld", "-Wno-everything"]);
        if crt == "/MD" {
            // Titles ship an msvcp140 older than our headers (14.29 in the
            // one we test with): its std::mutex needs the old constructor.
            cmd.arg("/D_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR");
        }
        for i in &includes {
            cmd.arg("/imsvc").arg(i);
        }
        cmd.arg(format!("/Fo{}", obj.display())).arg(format!("/Fe{}", exe.display())).arg(&c).arg("/link");
        for l in &libs {
            cmd.arg(format!("/libpath:{}", l.display()));
        }
        // "// link: ucrt" on the first line: the C runtime from ucrtbase
        // (api-ms-win-crt-*), the rest static, as titles have it.
        if first.contains("link: ucrt") {
            cmd.args(["/NODEFAULTLIB:libucrt.lib", "ucrt.lib"]);
        }
        let status = cmd.status().unwrap_or_else(|e| panic!("clang-cl: {e} (install clang and lld)"));
        assert!(status.success(), "clang-cl failed on {}", c.display());
        list.push_str(&format!("    ({name:?}, {:?}),\n", exe.display().to_string()));
    }
    std::fs::write(
        out.join("programs.rs"),
        format!("/// `(name, path)` of every built test program.\npub const PROGRAMS: &[(&str, &str)] = &[\n{list}];\n"),
    )
    .unwrap();
}
