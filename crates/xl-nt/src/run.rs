//! Starting a title: load the exe (and what it imports), make the main
//! thread a title thread, run the images' attach callbacks, call the entry.

use std::path::Path;

/// Loads `exe` and runs it on the calling thread; returns its exit code
/// (most titles leave through `ExitProcess` instead).
pub fn run(exe: &Path, args: &[String]) -> Result<u32, String> {
    let exe = exe.canonicalize().map_err(|e| format!("{}: {e}", exe.display()))?;
    let mut cmd = quote(&crate::k32::process::windows_path(&exe));
    for a in args {
        cmd.push(' ');
        cmd += &quote(a);
    }
    crate::k32::process::set_command_line(&cmd);
    let stem = exe.file_stem().map_or("title".into(), |s| s.to_string_lossy().into_owned());
    let game = exe.parent().unwrap_or(std::path::Path::new("/"));
    crate::vfs::init(game, &crate::vfs::default_data_root(&stem));
    crate::teb::enter();
    let main = crate::image::load(&exe)?;
    crate::title_patch::apply(main.base, main.size);
    let unresolved = crate::image::UNRESOLVED.lock().unwrap().clone();
    if !unresolved.is_empty() && std::env::var_os("XEL_LOG_UNRESOLVED").is_some() {
        for u in &unresolved {
            eprintln!("xel-linux: unresolved import {u}");
        }
    }
    // DLLs first (in load order), then the exe's TLS callbacks.
    for m in crate::image::images() {
        if m.is_dll {
            crate::image::run_tls_callbacks(&m, 1);
            if !crate::image::call_dll_main(&m, 1) {
                return Err(format!("{}: DllMain failed", m.name));
            }
        }
    }
    crate::image::run_tls_callbacks(&main, 1);
    Ok(crate::thread::run_as_title(main.entry, crate::teb::peb(), false))
}

fn quote(s: &str) -> String {
    if s.is_empty() || s.contains([' ', '\t', '"']) {
        format!("\"{}\"", s.replace('"', "\\\""))
    } else {
        s.to_string()
    }
}
