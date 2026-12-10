//! The process: command line, environment, modules, exit; thread odds and
//! ends (ids, priorities, sleeping).

#![allow(non_snake_case)]

use std::io::Write as _;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use super::{astr, put_ansi, put_wide, wide, wstr};
use crate::exports;
use crate::image;

static COMMAND_LINE: OnceLock<(Vec<u8>, Vec<u16>)> = OnceLock::new();

/// Sets the command line the title sees (once, before it starts).
pub fn set_command_line(s: &str) {
    let mut a = s.as_bytes().to_vec();
    a.push(0);
    let _ = COMMAND_LINE.set((a, wide(s)));
}

pub extern "win64" fn GetCommandLineA() -> *const u8 {
    COMMAND_LINE.get_or_init(|| (b"title.exe\0".to_vec(), wide("title.exe"))).0.as_ptr()
}

pub extern "win64" fn GetCommandLineW() -> *const u16 {
    COMMAND_LINE.get_or_init(|| (b"title.exe\0".to_vec(), wide("title.exe"))).1.as_ptr()
}

/// A Linux path as the title sees it: `Z:\` plus the path, as Wine does
/// (the console drives come with the file system layer).
pub fn windows_path(p: &Path) -> String {
    format!("Z:{}", p.display()).replace('/', "\\")
}

static EXIT_HOOKS: Mutex<Vec<fn()>> = Mutex::new(Vec::new());

/// Runs at process exit, before the streams are flushed (the C runtime
/// flushes its own buffers here, as it does at `DLL_PROCESS_DETACH`).
pub fn add_exit_hook(f: fn()) {
    EXIT_HOOKS.lock().unwrap().push(f);
}

pub fn flush_and_exit(code: i32) -> ! {
    let hooks = std::mem::take(&mut *EXIT_HOOKS.lock().unwrap());
    for h in hooks.into_iter().rev() {
        h();
    }
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    // SAFETY: ends the process.
    unsafe { libc::_exit(code) }
}

pub extern "win64" fn ExitProcess(code: u32) -> ! {
    flush_and_exit(code as i32)
}

pub extern "win64" fn TerminateProcess(h: usize, code: u32) -> u32 {
    if h == crate::handles::CURRENT_PROCESS {
        flush_and_exit(code as i32);
    }
    crate::teb::set_last_error(5);
    0
}

// --- Environment -------------------------------------------------------------

static ENV: Mutex<Option<Vec<(String, String)>>> = Mutex::new(None);

fn with_env<R>(f: impl FnOnce(&mut Vec<(String, String)>) -> R) -> R {
    let mut e = ENV.lock().unwrap();
    f(e.get_or_insert_with(|| std::env::vars().collect()))
}

fn get_env(name: &str) -> Option<String> {
    with_env(|e| e.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.clone()))
}

fn set_env(name: &str, value: Option<String>) {
    with_env(|e| {
        e.retain(|(k, _)| !k.eq_ignore_ascii_case(name));
        if let Some(v) = value {
            e.push((name.to_string(), v));
        }
    })
}

pub extern "win64" fn GetEnvironmentStringsW() -> *mut u16 {
    let mut block: Vec<u16> = Vec::new();
    with_env(|e| {
        for (k, v) in e.iter() {
            block.extend(format!("{k}={v}").encode_utf16());
            block.push(0);
        }
    });
    block.push(0);
    let p = super::heap::alloc(block.len() * 2, false) as *mut u16;
    // SAFETY: fresh block of that size.
    unsafe { std::ptr::copy_nonoverlapping(block.as_ptr(), p, block.len()) };
    p
}

pub extern "win64" fn FreeEnvironmentStringsW(p: usize) -> u32 {
    super::heap::free(p);
    1
}

pub unsafe extern "win64" fn GetEnvironmentVariableW(name: *const u16, buf: *mut u16, size: u32) -> u32 {
    // SAFETY: the title's string.
    match get_env(&unsafe { wstr(name) }) {
        // SAFETY: the title's buffer of `size`.
        Some(v) => unsafe { put_wide(&v, buf, size as usize) }.0 as u32,
        None => {
            crate::teb::set_last_error(203);
            0
        }
    }
}

pub unsafe extern "win64" fn GetEnvironmentVariableA(name: *const u8, buf: *mut u8, size: u32) -> u32 {
    // SAFETY: the title's string.
    match get_env(&unsafe { astr(name) }) {
        // SAFETY: the title's buffer.
        Some(v) => unsafe { put_ansi(&v, buf, size as usize) }.0 as u32,
        None => {
            crate::teb::set_last_error(203);
            0
        }
    }
}

pub unsafe extern "win64" fn SetEnvironmentVariableW(name: *const u16, value: *const u16) -> u32 {
    // SAFETY: the title's strings.
    let (n, v) = unsafe { (wstr(name), (!value.is_null()).then(|| wstr(value))) };
    set_env(&n, v);
    1
}

pub unsafe extern "win64" fn SetEnvironmentVariableA(name: *const u8, value: *const u8) -> u32 {
    // SAFETY: the title's strings.
    let (n, v) = unsafe { (astr(name), (!value.is_null()).then(|| astr(value))) };
    set_env(&n, v);
    1
}

pub extern "win64" fn GetStartupInfoW(si: *mut u8) {
    // SAFETY: `STARTUPINFOW`, 104 bytes.
    unsafe {
        std::ptr::write_bytes(si, 0, 104);
        *(si as *mut u32) = 104;
    }
}

// --- Modules -----------------------------------------------------------------

fn module_by_name(name: &str) -> Option<usize> {
    if let Some(m) = image::image_named(name) {
        return Some(m.base);
    }
    exports::module_handle(name)
}

pub unsafe extern "win64" fn GetModuleHandleW(name: *const u16) -> usize {
    if name.is_null() {
        return image::main_image().map_or(0, |m| m.base);
    }
    // SAFETY: the title's string.
    module_by_name(&unsafe { wstr(name) }).unwrap_or_else(|| {
        crate::teb::set_last_error(126);
        0
    })
}

pub unsafe extern "win64" fn GetModuleHandleA(name: *const u8) -> usize {
    if name.is_null() {
        return image::main_image().map_or(0, |m| m.base);
    }
    // SAFETY: the title's string.
    module_by_name(&unsafe { astr(name) }).unwrap_or_else(|| {
        crate::teb::set_last_error(126);
        0
    })
}

pub unsafe extern "win64" fn GetModuleHandleExW(flags: u32, name: *const u16, out: *mut usize) -> u32 {
    let h = if flags & 4 != 0 {
        image::image_at(name as usize).map_or(0, |m| m.base)
    } else {
        // SAFETY: as above.
        unsafe { GetModuleHandleW(name) }
    };
    if !out.is_null() {
        // SAFETY: the caller's out parameter.
        unsafe { *out = h };
    }
    if h == 0 {
        crate::teb::set_last_error(126);
    }
    u32::from(h != 0)
}

fn module_path(h: usize) -> Option<String> {
    let m = if h == 0 { image::main_image()? } else { image::images().into_iter().find(|m| m.base == h)? };
    Some(windows_path(&m.path))
}

pub unsafe extern "win64" fn GetModuleFileNameW(h: usize, buf: *mut u16, size: u32) -> u32 {
    let Some(p) = module_path(h) else {
        crate::teb::set_last_error(126);
        return 0;
    };
    // SAFETY: the title's buffer.
    let (n, fits) = unsafe { put_wide(&p, buf, size as usize) };
    if fits {
        n as u32
    } else {
        crate::teb::set_last_error(122);
        size
    }
}

pub unsafe extern "win64" fn GetModuleFileNameA(h: usize, buf: *mut u8, size: u32) -> u32 {
    let Some(p) = module_path(h) else {
        crate::teb::set_last_error(126);
        return 0;
    };
    // SAFETY: the title's buffer.
    let (n, fits) = unsafe { put_ansi(&p, buf, size as usize) };
    if fits {
        n as u32
    } else {
        crate::teb::set_last_error(122);
        size
    }
}

pub unsafe extern "win64" fn GetProcAddress(h: usize, name: *const u8) -> usize {
    let found = if (name as usize) < 0x10000 {
        let ord = name as u16;
        image::images().into_iter().find(|m| m.base == h).and_then(|m| m.ordinals.get(&ord).copied())
    } else {
        // SAFETY: the title's string.
        let n = unsafe { astr(name) };
        if let Some(fam) = exports::family_of_handle(h) {
            exports::lookup_in_family(&fam, &n)
        } else {
            let m = if h == 0 { image::main_image() } else { image::images().into_iter().find(|m| m.base == h) };
            m.and_then(|m| m.exports.get(&n).copied())
        }
    };
    found.unwrap_or_else(|| {
        crate::teb::set_last_error(127);
        0
    })
}

fn load_library(name: &str) -> usize {
    if let Some(h) = module_by_name(name) {
        return h;
    }
    let file = name.replace('\\', "/");
    let file = file.strip_prefix("Z:").or_else(|| file.strip_prefix("z:")).unwrap_or(&file).to_string();
    let path = if Path::new(&file).is_absolute() && Path::new(&file).exists() {
        Some(Path::new(&file).to_path_buf())
    } else {
        image::main_image().and_then(|m| image::find_file(m.path.parent()?, &file))
    };
    let Some(path) = path else {
        crate::teb::set_last_error(126);
        return 0;
    };
    match image::load(&path) {
        Ok(m) => {
            image::run_tls_callbacks(&m, 1);
            image::call_dll_main(&m, 1);
            m.base
        }
        Err(e) => {
            eprintln!("xcl-linux: LoadLibrary({name}): {e}");
            crate::teb::set_last_error(193);
            0
        }
    }
}

pub unsafe extern "win64" fn LoadLibraryExW(name: *const u16, _file: usize, _flags: u32) -> usize {
    // SAFETY: the title's string.
    load_library(&unsafe { wstr(name) })
}

pub unsafe extern "win64" fn LoadLibraryW(name: *const u16) -> usize {
    // SAFETY: as above.
    load_library(&unsafe { wstr(name) })
}

pub unsafe extern "win64" fn LoadLibraryExA(name: *const u8, _file: usize, _flags: u32) -> usize {
    // SAFETY: as above.
    load_library(&unsafe { astr(name) })
}

pub unsafe extern "win64" fn LoadLibraryA(name: *const u8) -> usize {
    // SAFETY: as above.
    load_library(&unsafe { astr(name) })
}

pub extern "win64" fn FreeLibrary(_h: usize) -> u32 {
    1
}

pub extern "win64" fn DisableThreadLibraryCalls(_h: usize) -> u32 {
    1
}

// --- Threads: odds and ends --------------------------------------------------

pub extern "win64" fn GetCurrentProcess() -> usize {
    crate::handles::CURRENT_PROCESS
}

pub extern "win64" fn GetCurrentThread() -> usize {
    crate::handles::CURRENT_THREAD
}

pub extern "win64" fn GetCurrentProcessId() -> u32 {
    // SAFETY: plain syscall.
    unsafe { libc::getpid() as u32 }
}

pub extern "win64" fn GetCurrentThreadId() -> u32 {
    crate::thread::current_tid() as u32
}

pub extern "win64" fn GetCurrentProcessorNumber() -> u32 {
    // SAFETY: plain call.
    unsafe { libc::sched_getcpu().max(0) as u32 }
}

pub extern "win64" fn SetThreadPriority(_h: usize, _p: i32) -> u32 {
    1
}

pub extern "win64" fn GetThreadPriority(_h: usize) -> i32 {
    0
}

pub extern "win64" fn SetThreadDescription(_h: usize, _d: *const u16) -> u32 {
    0
}

pub extern "win64" fn SetThreadAffinityMask(_h: usize, _m: usize) -> usize {
    usize::MAX >> 1
}

pub extern "win64" fn SetThreadIdealProcessor(_h: usize, _p: u32) -> u32 {
    0
}

pub extern "win64" fn SwitchToThread() -> u32 {
    std::thread::yield_now();
    1
}

pub extern "win64" fn Sleep(ms: u32) {
    if ms == 0 {
        std::thread::yield_now();
    } else if ms != u32::MAX {
        std::thread::sleep(std::time::Duration::from_millis(ms as u64));
    } else {
        loop {
            std::thread::park();
        }
    }
}

pub extern "win64" fn SleepEx(ms: u32, _alertable: u32) -> u32 {
    Sleep(ms);
    0
}
