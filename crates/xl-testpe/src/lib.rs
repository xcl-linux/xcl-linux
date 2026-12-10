//! Paths of the Windows test programs in `tests/pe`, built by `build.rs`.

include!(concat!(env!("OUT_DIR"), "/programs.rs"));

/// The path of the test program `name` (`tests/pe/<name>.c`).
pub fn path(name: &str) -> &'static str {
    PROGRAMS
        .iter()
        .find(|p| p.0 == name)
        .unwrap_or_else(|| panic!("no test program {name} (built only with an MSVC sysroot: XWIN_SYSROOT or deps/msvc)"))
        .1
}

/// The bytes of the test program `name`.
pub fn bytes(name: &str) -> Vec<u8> {
    std::fs::read(path(name)).unwrap()
}
