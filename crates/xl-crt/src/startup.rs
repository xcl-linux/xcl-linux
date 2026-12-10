//! Process start and end: argv, the environment, initializer and atexit
//! tables, exit/abort/terminate, threads, signals.

use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use crate::rt::{invalid, set_errno, EINVAL};

// --- The command line ------------------------------------------------------------

/// Splits a command line the way the CRT does (`parse_cmdline`).
pub fn split_command_line(cmd: &[u16]) -> Vec<Vec<u16>> {
    let q = '"' as u16;
    let bs = '\\' as u16;
    let ws = |c: u16| c == ' ' as u16 || c == '\t' as u16;
    let mut args = Vec::new();
    let mut i = 0;
    // The program name: quotes delimit, no escapes.
    let mut a = Vec::new();
    if cmd.first() == Some(&q) {
        i = 1;
        while i < cmd.len() && cmd[i] != q {
            a.push(cmd[i]);
            i += 1;
        }
        i += 1;
    } else {
        while i < cmd.len() && !ws(cmd[i]) {
            a.push(cmd[i]);
            i += 1;
        }
    }
    args.push(a);
    loop {
        while i < cmd.len() && ws(cmd[i]) {
            i += 1;
        }
        if i >= cmd.len() {
            break;
        }
        let mut a = Vec::new();
        let mut quoted = false;
        while i < cmd.len() && (quoted || !ws(cmd[i])) {
            let mut n = 0;
            while i < cmd.len() && cmd[i] == bs {
                n += 1;
                i += 1;
            }
            if i < cmd.len() && cmd[i] == q {
                a.extend(std::iter::repeat_n(bs, n / 2));
                if n % 2 == 1 {
                    a.push(q);
                    i += 1;
                } else if quoted && i + 1 < cmd.len() && cmd[i + 1] == q {
                    a.push(q);
                    i += 2;
                } else {
                    quoted = !quoted;
                    i += 1;
                }
            } else {
                a.extend(std::iter::repeat_n(bs, n));
                if i < cmd.len() && (quoted || !ws(cmd[i])) {
                    a.push(cmd[i]);
                    i += 1;
                }
            }
        }
        args.push(a);
    }
    args
}

struct Argv {
    argc: i32,
    argv: Vec<*mut u8>,
    wargv: Vec<*mut u16>,
}
// SAFETY: the pointers are leaked, immutable strings.
unsafe impl Send for Argv {}
// SAFETY: as above.
unsafe impl Sync for Argv {}

static ARGV: OnceLock<Argv> = OnceLock::new();
static ARGC: AtomicI32 = AtomicI32::new(0);
static ARGV_PTR: AtomicUsize = AtomicUsize::new(0);
static WARGV_PTR: AtomicUsize = AtomicUsize::new(0);

fn leak<T: Copy>(v: Vec<T>) -> *mut T {
    Box::leak(v.into_boxed_slice()).as_mut_ptr()
}

fn command_line() -> Vec<u16> {
    let p = xl_nt::k32::process::GetCommandLineW();
    // SAFETY: our own NUL-terminated command line.
    unsafe { std::slice::from_raw_parts(p, xl_nt::k32::wlen(p)) }.to_vec()
}

fn argv() -> &'static Argv {
    ARGV.get_or_init(|| {
        let args = split_command_line(&command_line());
        let mut argv: Vec<*mut u8> = Vec::new();
        let mut wargv: Vec<*mut u16> = Vec::new();
        for a in &args {
            let mut n = crate::locale::narrow(a).unwrap_or_else(|| String::from_utf16_lossy(a).into_bytes());
            n.push(0);
            argv.push(leak(n));
            let mut w = a.clone();
            w.push(0);
            wargv.push(leak(w));
        }
        argv.push(std::ptr::null_mut());
        wargv.push(std::ptr::null_mut());
        let a = Argv { argc: args.len() as i32, argv, wargv };
        ARGC.store(a.argc, Ordering::Relaxed);
        ARGV_PTR.store(a.argv.as_ptr() as usize, Ordering::Relaxed);
        WARGV_PTR.store(a.wargv.as_ptr() as usize, Ordering::Relaxed);
        a
    })
}

pub extern "win64" fn _configure_narrow_argv(_mode: i32) -> i32 {
    argv();
    0
}

pub extern "win64" fn _configure_wide_argv(_mode: i32) -> i32 {
    argv();
    0
}

pub extern "win64" fn __p___argc() -> *mut i32 {
    argv();
    ARGC.as_ptr()
}

pub extern "win64" fn __p___argv() -> *mut usize {
    argv();
    ARGV_PTR.as_ptr()
}

pub extern "win64" fn __p___wargv() -> *mut usize {
    argv();
    WARGV_PTR.as_ptr()
}

static ACMDLN: OnceLock<(usize, usize)> = OnceLock::new();

fn cmdln() -> (usize, usize) {
    *ACMDLN.get_or_init(|| {
        (xl_nt::k32::process::GetCommandLineA() as usize, xl_nt::k32::process::GetCommandLineW() as usize)
    })
}

pub extern "win64" fn __p__acmdln() -> *const usize {
    cmdln();
    &ACMDLN.get().unwrap().0
}

pub extern "win64" fn __p__wcmdln() -> *const usize {
    cmdln();
    &ACMDLN.get().unwrap().1
}

/// The command line after the program name (`WinMain`'s).
fn winmain_tail<T: Copy + Into<u32>>(p: *const T) -> *const T {
    let at = |i: usize| -> u32 {
        // SAFETY: our own NUL-terminated command line.
        unsafe { (*p.add(i)).into() }
    };
    let mut i = 0;
    let mut quoted = false;
    while at(i) != 0 && (quoted || (at(i) != 0x20 && at(i) != 0x09)) {
        if at(i) == 0x22 {
            quoted = !quoted;
        }
        i += 1;
    }
    while at(i) == 0x20 || at(i) == 0x09 {
        i += 1;
    }
    // SAFETY: inside the string.
    unsafe { p.add(i) }
}

pub extern "win64" fn _get_narrow_winmain_command_line() -> *const u8 {
    winmain_tail(xl_nt::k32::process::GetCommandLineA())
}

pub extern "win64" fn _get_wide_winmain_command_line() -> *const u16 {
    winmain_tail(xl_nt::k32::process::GetCommandLineW())
}

static PGMPTR: OnceLock<(usize, usize)> = OnceLock::new();

fn pgm() -> (usize, usize) {
    *PGMPTR.get_or_init(|| {
        let a = argv();
        (a.argv[0] as usize, a.wargv[0] as usize)
    })
}

pub unsafe extern "win64" fn _get_pgmptr(out: *mut usize) -> i32 {
    // SAFETY: the caller's out parameter.
    unsafe { *out = pgm().0 };
    0
}

pub unsafe extern "win64" fn _get_wpgmptr(out: *mut usize) -> i32 {
    // SAFETY: the caller's out parameter.
    unsafe { *out = pgm().1 };
    0
}

// --- The environment ------------------------------------------------------------

static ENVIRON: Mutex<(usize, usize)> = Mutex::new((0, 0));

fn build_environ() {
    let mut e = ENVIRON.lock().unwrap();
    let vars: Vec<(String, String)> = std::env::vars().collect();
    let mut n: Vec<*mut u8> = vars.iter().map(|(k, v)| leak(format!("{k}={v}\0").into_bytes())).collect();
    n.push(std::ptr::null_mut());
    let mut w: Vec<*mut u16> = vars.iter().map(|(k, v)| leak(xl_nt::k32::wide(&format!("{k}={v}")))).collect();
    w.push(std::ptr::null_mut());
    *e = (leak(n) as usize, leak(w) as usize);
}

pub extern "win64" fn _initialize_narrow_environment() -> i32 {
    build_environ();
    0
}

pub extern "win64" fn _initialize_wide_environment() -> i32 {
    build_environ();
    0
}

pub extern "win64" fn __p__environ() -> *mut usize {
    if ENVIRON.lock().unwrap().0 == 0 {
        build_environ();
    }
    &mut ENVIRON.lock().unwrap().0 as *mut usize
}

pub extern "win64" fn __p__wenviron() -> *mut usize {
    if ENVIRON.lock().unwrap().1 == 0 {
        build_environ();
    }
    &mut ENVIRON.lock().unwrap().1 as *mut usize
}

/// `getenv` hands out pointers that stay valid: one leaked copy per value.
static GETENV: Mutex<Vec<(String, usize, usize)>> = Mutex::new(Vec::new());

fn env_value(name: &str) -> Option<String> {
    let w = xl_nt::k32::wide(name);
    let mut buf = vec![0u16; 32_768];
    // SAFETY: our buffers.
    let n = unsafe { xl_nt::k32::process::GetEnvironmentVariableW(w.as_ptr(), buf.as_mut_ptr(), buf.len() as u32) };
    if n == 0 && xl_nt::teb::last_error() == 203 {
        return None;
    }
    Some(String::from_utf16_lossy(&buf[..n as usize]))
}

fn getenv_ptr(name: &str, wide: bool) -> usize {
    let Some(v) = env_value(name) else { return 0 };
    let mut g = GETENV.lock().unwrap();
    if let Some(e) = g.iter().find(|e| e.0 == v) {
        return if wide { e.2 } else { e.1 };
    }
    let n = leak(format!("{v}\0").into_bytes()) as usize;
    let w = leak(xl_nt::k32::wide(&v)) as usize;
    g.push((v, n, w));
    if wide { w } else { n }
}

pub unsafe extern "win64" fn getenv(name: *const u8) -> usize {
    // SAFETY: the title's string.
    getenv_ptr(&unsafe { xl_nt::k32::astr(name) }, false)
}

pub unsafe extern "win64" fn _wgetenv(name: *const u16) -> usize {
    // SAFETY: the title's string.
    getenv_ptr(&unsafe { xl_nt::k32::wstr(name) }, true)
}

pub unsafe extern "win64" fn getenv_s(ret: *mut usize, buf: *mut u8, size: usize, name: *const u8) -> i32 {
    // SAFETY: the title's string.
    let v = env_value(&unsafe { xl_nt::k32::astr(name) });
    let need = v.as_ref().map_or(0, |v| v.len() + 1);
    if !ret.is_null() {
        // SAFETY: out parameter.
        unsafe { *ret = need };
    }
    if !buf.is_null() && size > 0 {
        // SAFETY: the title's buffer.
        unsafe { *buf = 0 };
    }
    let Some(v) = v else { return 0 };
    if buf.is_null() {
        return 0;
    }
    if need > size {
        return crate::rt::ERANGE;
    }
    // SAFETY: fits.
    unsafe {
        std::ptr::copy_nonoverlapping(v.as_ptr(), buf, v.len());
        *buf.add(v.len()) = 0;
    }
    0
}

pub unsafe extern "win64" fn _dupenv_s(out: *mut usize, len: *mut usize, name: *const u8) -> i32 {
    // SAFETY: the title's string.
    let v = env_value(&unsafe { xl_nt::k32::astr(name) });
    // SAFETY: out parameters.
    unsafe {
        *out = 0;
        if !len.is_null() {
            *len = 0;
        }
    }
    let Some(v) = v else { return 0 };
    let p = crate::rt::malloc(v.len() + 1);
    // SAFETY: a fresh block; out parameters.
    unsafe {
        std::ptr::copy_nonoverlapping(v.as_ptr(), p as *mut u8, v.len());
        *((p + v.len()) as *mut u8) = 0;
        *out = p;
        if !len.is_null() {
            *len = v.len() + 1;
        }
    }
    0
}

fn putenv(name: &str, value: &str) -> i32 {
    if name.is_empty() || name.contains('=') {
        return invalid(EINVAL);
    }
    let n = xl_nt::k32::wide(name);
    let v = xl_nt::k32::wide(value);
    // SAFETY: our strings; an empty value removes the variable.
    unsafe { xl_nt::k32::process::SetEnvironmentVariableW(n.as_ptr(), if value.is_empty() { std::ptr::null() } else { v.as_ptr() }) };
    0
}

pub unsafe extern "win64" fn _putenv_s(name: *const u8, value: *const u8) -> i32 {
    // SAFETY: the title's strings.
    unsafe { putenv(&xl_nt::k32::astr(name), &xl_nt::k32::astr(value)) }
}

pub unsafe extern "win64" fn _wputenv_s(name: *const u16, value: *const u16) -> i32 {
    // SAFETY: the title's strings.
    unsafe { putenv(&xl_nt::k32::wstr(name), &xl_nt::k32::wstr(value)) }
}

pub unsafe extern "win64" fn _putenv(s: *const u8) -> i32 {
    // SAFETY: the title's string.
    let s = unsafe { xl_nt::k32::astr(s) };
    match s.split_once('=') {
        Some((k, v)) => putenv(k, v),
        None => invalid(EINVAL),
    }
}

// --- Initializers and atexit -------------------------------------------------------

pub unsafe extern "win64" fn _initterm(begin: *const usize, end: *const usize) {
    let mut p = begin;
    while p < end {
        // SAFETY: the title's table of function pointers.
        let f = unsafe { *p };
        if f != 0 {
            // SAFETY: an initializer of the title.
            let f: extern "win64" fn() = unsafe { std::mem::transmute(f) };
            f();
        }
        // SAFETY: inside the table.
        p = unsafe { p.add(1) };
    }
}

pub unsafe extern "win64" fn _initterm_e(begin: *const usize, end: *const usize) -> i32 {
    let mut p = begin;
    while p < end {
        // SAFETY: the title's table.
        let f = unsafe { *p };
        if f != 0 {
            // SAFETY: an initializer of the title returning an error code.
            let f: extern "win64" fn() -> i32 = unsafe { std::mem::transmute(f) };
            let r = f();
            if r != 0 {
                return r;
            }
        }
        // SAFETY: inside the table.
        p = unsafe { p.add(1) };
    }
    0
}

/// `_onexit_table_t`: first, last, end.
#[repr(C)]
pub struct OnexitTable {
    first: *mut usize,
    last: *mut usize,
    end: *mut usize,
}

static TABLE_LOCK: Mutex<()> = Mutex::new(());

pub unsafe extern "win64" fn _initialize_onexit_table(t: *mut OnexitTable) -> i32 {
    if t.is_null() {
        return -1;
    }
    // SAFETY: the title's table.
    unsafe {
        if !(*t).first.is_null() {
            return 0;
        }
        (*t).last = std::ptr::null_mut();
        (*t).end = std::ptr::null_mut();
    }
    0
}

pub unsafe extern "win64" fn _register_onexit_function(t: *mut OnexitTable, f: usize) -> i32 {
    if t.is_null() {
        return -1;
    }
    let _g = TABLE_LOCK.lock().unwrap();
    // SAFETY: the title's table; the array is ours (malloc).
    unsafe {
        let t = &mut *t;
        if t.last == t.end {
            let len = if t.first.is_null() { 0 } else { t.end.offset_from(t.first) as usize };
            let used = if t.first.is_null() { 0 } else { t.last.offset_from(t.first) as usize };
            let new = (len * 2).max(32);
            let p = crate::rt::realloc(t.first as usize, new * 8) as *mut usize;
            if p.is_null() {
                return -1;
            }
            t.first = p;
            t.last = p.add(used);
            t.end = p.add(new);
        }
        *t.last = f;
        t.last = t.last.add(1);
    }
    0
}

pub unsafe extern "win64" fn _execute_onexit_table(t: *mut OnexitTable) -> i32 {
    if t.is_null() {
        return -1;
    }
    let (first, last) = {
        let _g = TABLE_LOCK.lock().unwrap();
        // SAFETY: the title's table: taken whole, then emptied.
        unsafe {
            let t = &mut *t;
            let r = (t.first, t.last);
            t.first = std::ptr::null_mut();
            t.last = std::ptr::null_mut();
            t.end = std::ptr::null_mut();
            r
        }
    };
    if first.is_null() {
        return 0;
    }
    let mut p = last;
    while p > first {
        // SAFETY: inside the array, newest first.
        unsafe {
            p = p.sub(1);
            if *p != 0 {
                let f: extern "win64" fn() = std::mem::transmute(*p);
                f();
            }
        }
    }
    crate::rt::free(first as usize);
    0
}

static mut ATEXIT: OnexitTable = OnexitTable { first: std::ptr::null_mut(), last: std::ptr::null_mut(), end: std::ptr::null_mut() };
static mut QUICK_EXIT: OnexitTable =
    OnexitTable { first: std::ptr::null_mut(), last: std::ptr::null_mut(), end: std::ptr::null_mut() };

pub extern "win64" fn _crt_atexit(f: usize) -> i32 {
    // SAFETY: the process table (registration is locked).
    unsafe { _register_onexit_function(&raw mut ATEXIT, f) }
}

pub extern "win64" fn atexit(f: usize) -> i32 {
    _crt_atexit(f)
}

pub extern "win64" fn _crt_at_quick_exit(f: usize) -> i32 {
    // SAFETY: as above.
    unsafe { _register_onexit_function(&raw mut QUICK_EXIT, f) }
}

pub extern "win64" fn at_quick_exit(f: usize) -> i32 {
    _crt_at_quick_exit(f)
}

static TLS_EXIT: AtomicUsize = AtomicUsize::new(0);

pub extern "win64" fn _register_thread_local_exe_atexit_callback(f: usize) {
    TLS_EXIT.store(f, Ordering::Release);
}

static EXITING: Mutex<bool> = Mutex::new(false);

/// What `exit` does before ending the process.
fn run_exit_tables() {
    {
        let mut e = EXITING.lock().unwrap();
        if *e {
            return;
        }
        *e = true;
    }
    let cb = TLS_EXIT.swap(0, Ordering::AcqRel);
    if cb != 0 {
        // SAFETY: the title's TLS callback (`PIMAGE_TLS_CALLBACK`).
        let f: extern "win64" fn(usize, u32, usize) = unsafe { std::mem::transmute(cb) };
        f(0, 0, 0);
    }
    // SAFETY: the process table.
    unsafe { _execute_onexit_table(&raw mut ATEXIT) };
}

pub extern "win64" fn exit(code: i32) -> ! {
    run_exit_tables();
    xl_nt::k32::process::flush_and_exit(code)
}

pub extern "win64" fn quick_exit(code: i32) -> ! {
    // SAFETY: the process table.
    unsafe { _execute_onexit_table(&raw mut QUICK_EXIT) };
    xl_nt::k32::process::flush_and_exit(code)
}

pub extern "win64" fn _exit(code: i32) -> ! {
    xl_nt::k32::process::flush_and_exit(code)
}

pub extern "win64" fn _Exit(code: i32) -> ! {
    _exit(code)
}

pub extern "win64" fn _cexit() {
    run_exit_tables();
    crate::stdio::flush_all();
}

pub extern "win64" fn _c_exit() {}

pub extern "win64" fn _set_app_type(_t: i32) {}

static FMODE: AtomicI32 = AtomicI32::new(0x4000);
static COMMODE: AtomicI32 = AtomicI32::new(0);

/// The default file mode: `_O_TEXT` (0x4000) or `_O_BINARY` (0x8000).
pub fn fmode() -> i32 {
    FMODE.load(Ordering::Relaxed)
}

pub extern "win64" fn _set_fmode(m: i32) -> i32 {
    if m != 0x4000 && m != 0x8000 && m != 0x10000 && m != 0x20000 && m != 0x40000 {
        return invalid(EINVAL);
    }
    FMODE.store(m, Ordering::Relaxed);
    0
}

pub unsafe extern "win64" fn _get_fmode(out: *mut i32) -> i32 {
    // SAFETY: the caller's out parameter.
    unsafe { *out = fmode() };
    0
}

pub extern "win64" fn __p__fmode() -> *mut i32 {
    FMODE.as_ptr()
}

pub extern "win64" fn __p__commode() -> *mut i32 {
    COMMODE.as_ptr()
}

/// `_seh_filter_exe`: no CRT signal handling for faults: let the
/// exception go on to the unhandled-exception report.
pub extern "win64" fn _seh_filter_exe(_code: u32, _ptrs: usize) -> i32 {
    0
}

pub extern "win64" fn _seh_filter_dll(_code: u32, _ptrs: usize) -> i32 {
    0
}

// --- abort, terminate, signals -----------------------------------------------------

static SIGNALS: Mutex<[usize; 23]> = Mutex::new([0; 23]);
const SIGABRT: i32 = 22;

pub extern "win64" fn signal(sig: i32, handler: usize) -> usize {
    if !(0..23).contains(&sig) {
        set_errno(EINVAL);
        return usize::MAX; // SIG_ERR
    }
    std::mem::replace(&mut SIGNALS.lock().unwrap()[sig as usize], handler)
}

pub extern "win64" fn raise(sig: i32) -> i32 {
    if !(0..23).contains(&sig) {
        return invalid(EINVAL);
    }
    let h = std::mem::replace(&mut SIGNALS.lock().unwrap()[sig as usize], 0);
    match h {
        0 => {
            if matches!(sig, 2 | 4 | 8 | 11 | 15 | SIGABRT) {
                eprintln!("xel-linux: the title raised signal {sig}");
                xl_nt::k32::process::flush_and_exit(3);
            }
            0
        }
        1 => 0, // SIG_IGN
        h => {
            // SAFETY: the title's handler.
            let f: extern "win64" fn(i32) = unsafe { std::mem::transmute(h) };
            f(sig);
            0
        }
    }
}

pub extern "win64" fn abort() -> ! {
    raise(SIGABRT);
    eprintln!("xel-linux: abort() was called");
    xl_nt::k32::process::flush_and_exit(3)
}

static TERMINATE: AtomicUsize = AtomicUsize::new(0);

pub extern "win64" fn set_terminate(f: usize) -> usize {
    TERMINATE.swap(f, Ordering::AcqRel)
}

pub extern "win64" fn _get_terminate() -> usize {
    TERMINATE.load(Ordering::Acquire)
}

pub extern "win64" fn terminate() -> ! {
    let h = TERMINATE.load(Ordering::Acquire);
    if h != 0 {
        // SAFETY: the title's terminate handler.
        let f: extern "win64" fn() = unsafe { std::mem::transmute(h) };
        f();
    }
    eprintln!("xel-linux: terminate() was called (an exception nobody caught, or noexcept broken)");
    abort()
}

pub extern "win64" fn _set_abort_behavior(flags: u32, _mask: u32) -> u32 {
    flags
}

pub unsafe extern "win64" fn _wassert(msg: *const u16, file: *const u16, line: u32) -> ! {
    // SAFETY: the title's strings.
    let (m, f) = unsafe { (xl_nt::k32::wstr(msg), xl_nt::k32::wstr(file)) };
    eprintln!("Assertion failed: {m}, file {f}, line {line}");
    abort()
}

pub unsafe extern "win64" fn _assert(msg: *const u8, file: *const u8, line: u32) -> ! {
    // SAFETY: the title's strings.
    let (m, f) = unsafe { (xl_nt::k32::astr(msg), xl_nt::k32::astr(file)) };
    eprintln!("Assertion failed: {m}, file {f}, line {line}");
    abort()
}

// --- Threads ---------------------------------------------------------------------

pub extern "win64" fn _beginthreadex(sa: usize, stack: u32, start: usize, arg: usize, flags: u32, tid: *mut u32) -> usize {
    if start == 0 {
        invalid(EINVAL);
        return 0;
    }
    let h = xl_nt::thread::CreateThread(sa, stack as usize, start, arg, flags, tid);
    if h == 0 {
        set_errno(crate::rt::ENOMEM);
    }
    h
}

pub extern "win64" fn _endthreadex(code: u32) -> ! {
    xl_nt::thread::ExitThread(code)
}

/// `_beginthread`'s routine returns nothing and the handle is closed when
/// it ends; we hand back a handle the title must not wait on (as on Windows).
pub extern "win64" fn _beginthread(start: usize, stack: u32, arg: usize) -> usize {
    let h = _beginthreadex(0, stack, start, arg, 0, std::ptr::null_mut());
    if h == 0 { usize::MAX } else { h }
}

pub extern "win64" fn _endthread() -> ! {
    xl_nt::thread::ExitThread(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(s: &str) -> Vec<String> {
        split_command_line(&s.encode_utf16().collect::<Vec<_>>()).iter().map(|a| String::from_utf16_lossy(a)).collect()
    }

    #[test]
    fn command_line_rules() {
        assert_eq!(split(r#""C:\a b\x.exe" one "two three""#), [r"C:\a b\x.exe", "one", "two three"]);
        assert_eq!(split(r#"x.exe a\\\"b c\\"d e" f\\g"#), ["x.exe", r#"a\"b"#, r"c\d e", r"f\\g"]);
        assert_eq!(split(r#"x.exe "a""b" """#), ["x.exe", r#"a"b"#, ""]);
        assert_eq!(split("x.exe   "), ["x.exe"]);
        assert_eq!(split(r"Z:\path\x.exe"), [r"Z:\path\x.exe"]);
    }
}

pub extern "win64" fn _get_initial_narrow_environment() -> usize {
    // SAFETY: our own pointer cell.
    unsafe { *__p__environ() }
}

pub extern "win64" fn _get_initial_wide_environment() -> usize {
    // SAFETY: our own pointer cell.
    unsafe { *__p__wenviron() }
}
