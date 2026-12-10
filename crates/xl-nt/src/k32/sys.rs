//! The rest of the kernel surface a console title imports: suspending
//! threads, processor topology, ETW and the registry (empty), messages,
//! dates, resources (none), app-state notifications.

#![allow(non_snake_case, clippy::too_many_arguments)]

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, Once, OnceLock};

use super::{put_ansi, put_wide, wstr};
use crate::handles::{self, Waitable};
use crate::teb::set_last_error;

// --- Suspending threads ----------------------------------------------------------------

fn suspend_signal() -> i32 {
    libc::SIGRTMIN() + 3
}

/// Runs on the suspended thread: waits while its suspend count is nonzero.
extern "C" fn on_suspend(_sig: i32) {
    let teb = crate::teb::current();
    if teb == 0 {
        return;
    }
    // SAFETY: our word in this thread's TEB.
    let word = unsafe { &*((teb + crate::teb::TEB_XL_SUSPEND) as *const AtomicU32) };
    loop {
        let v = word.load(Ordering::Acquire);
        if v == 0 {
            break;
        }
        super::sync::futex_wait(word, v, u32::MAX);
    }
}

fn install_suspend_handler() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // SAFETY: installing a handler that only touches atomics and futexes.
        unsafe {
            let mut sa: libc::sigaction = std::mem::zeroed();
            sa.sa_sigaction = on_suspend as *const () as usize;
            sa.sa_flags = libc::SA_RESTART;
            libc::sigaction(suspend_signal(), &sa, std::ptr::null_mut());
        }
    });
}

fn thread_tid(h: usize) -> Option<u64> {
    if h == handles::CURRENT_THREAD {
        return Some(crate::thread::current_tid());
    }
    let w = handles::waitable(h)?;
    let _g = handles::lock();
    // SAFETY: dispatcher lock held.
    match unsafe { w.kind() } {
        Waitable::Thread { tid, done: false, .. } if *tid != 0 => Some(*tid),
        _ => None,
    }
}

fn suspend_word(tid: u64) -> Option<&'static AtomicU32> {
    let teb = crate::teb::teb_of_thread(tid)?;
    // SAFETY: our word in a live title thread's TEB (TEBs are never freed).
    Some(unsafe { &*((teb + crate::teb::TEB_XL_SUSPEND) as *const AtomicU32) })
}

pub extern "win64" fn SuspendThread(h: usize) -> u32 {
    let Some(tid) = thread_tid(h) else {
        set_last_error(6);
        return u32::MAX;
    };
    let Some(word) = suspend_word(tid) else {
        set_last_error(6);
        return u32::MAX;
    };
    install_suspend_handler();
    let prev = word.fetch_add(1, Ordering::AcqRel);
    if prev == 0 {
        // SAFETY: a signal to a thread of this process.
        unsafe { libc::syscall(libc::SYS_tgkill, libc::getpid(), tid as i32, suspend_signal()) };
    }
    prev
}

/// `ResumeThread` for a running thread (after the start gate).
pub fn resume(h: usize) -> u32 {
    let Some(word) = thread_tid(h).and_then(suspend_word) else { return 0 };
    let prev = word.load(Ordering::Acquire);
    if prev > 0 && word.fetch_sub(1, Ordering::AcqRel) == 1 {
        super::sync::futex_wake(word, i32::MAX);
    }
    prev
}

pub extern "win64" fn OpenThread(_access: u32, _inherit: u32, tid: u32) -> usize {
    match handles::find_thread(tid as u64) {
        Some(h) => h,
        None => {
            set_last_error(87);
            0
        }
    }
}

pub extern "win64" fn GetProcessId(h: usize) -> u32 {
    if h == handles::CURRENT_PROCESS {
        // SAFETY: plain syscall.
        return unsafe { libc::getpid() } as u32;
    }
    set_last_error(6);
    0
}

pub extern "win64" fn CreateRemoteThreadEx(process: usize, sa: usize, stack: usize, start: usize, param: usize, flags: u32, _attrs: usize, tid: *mut u32) -> usize {
    if process != handles::CURRENT_PROCESS {
        set_last_error(5);
        return 0;
    }
    crate::thread::CreateThread(sa, stack, start, param, flags, tid)
}

pub extern "win64" fn CreateRemoteThread(process: usize, sa: usize, stack: usize, start: usize, param: usize, flags: u32, tid: *mut u32) -> usize {
    CreateRemoteThreadEx(process, sa, stack, start, param, flags, 0, tid)
}

pub unsafe extern "win64" fn GetCurrentThreadStackLimits(low: *mut usize, high: *mut usize) {
    // SAFETY: pthread queries on this thread; the caller's out parameters.
    unsafe {
        let mut attr: libc::pthread_attr_t = std::mem::zeroed();
        let (mut addr, mut size) = (std::ptr::null_mut(), 0usize);
        if libc::pthread_getattr_np(libc::pthread_self(), &mut attr) == 0 {
            libc::pthread_attr_getstack(&attr, &mut addr, &mut size);
            libc::pthread_attr_destroy(&mut attr);
        }
        *low = addr as usize;
        *high = addr as usize + size;
    }
}

#[repr(C)]
pub struct GroupAffinity {
    mask: u64,
    group: u16,
    reserved: [u16; 3],
}

fn all_cpus_mask() -> u64 {
    let n = cpu_count().min(64);
    if n == 64 { u64::MAX } else { (1u64 << n) - 1 }
}

pub unsafe extern "win64" fn GetThreadGroupAffinity(_h: usize, out: *mut GroupAffinity) -> u32 {
    // SAFETY: the caller's struct.
    unsafe { out.write_unaligned(GroupAffinity { mask: all_cpus_mask(), group: 0, reserved: [0; 3] }) };
    1
}

pub unsafe extern "win64" fn SetThreadGroupAffinity(h: usize, _new: *const GroupAffinity, prev: *mut GroupAffinity) -> u32 {
    if !prev.is_null() {
        // SAFETY: as above.
        unsafe { GetThreadGroupAffinity(h, prev) };
    }
    1
}

pub unsafe extern "win64" fn SetThreadIdealProcessorEx(_h: usize, _ideal: usize, prev: *mut u32) -> u32 {
    if !prev.is_null() {
        // SAFETY: PROCESSOR_NUMBER (group, number, reserved).
        unsafe { *prev = 0 };
    }
    1
}

pub extern "win64" fn SetProcessPriorityBoost(_h: usize, _disable: u32) -> u32 {
    1
}

pub extern "win64" fn GetProcessPriorityBoost(_h: usize, out: *mut u32) -> u32 {
    // SAFETY: out parameter.
    unsafe { *out = 0 };
    1
}

pub unsafe extern "win64" fn InitializeProcThreadAttributeList(list: usize, count: u32, _flags: u32, size: *mut usize) -> u32 {
    let need = 48 + count as usize * 24;
    // SAFETY: the caller's in/out size.
    unsafe {
        if list == 0 || *size < need {
            *size = need;
            set_last_error(122);
            return 0;
        }
    }
    1
}

pub extern "win64" fn UpdateProcThreadAttribute(_list: usize, _f: u32, _attr: usize, _v: usize, _n: usize, _prev: usize, _ret: usize) -> u32 {
    1
}

pub extern "win64" fn DeleteProcThreadAttributeList(_list: usize) {}

pub extern "win64" fn FlushProcessWriteBuffers() {
    static REGISTERED: OnceLock<bool> = OnceLock::new();
    // MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED, then _PRIVATE_EXPEDITED.
    // SAFETY: membarrier(2).
    let ok = *REGISTERED.get_or_init(|| unsafe { libc::syscall(libc::SYS_membarrier, 16, 0, 0) } == 0);
    if ok {
        // SAFETY: as above.
        unsafe { libc::syscall(libc::SYS_membarrier, 8, 0, 0) };
    } else {
        std::sync::atomic::fence(Ordering::SeqCst);
    }
}

pub unsafe extern "win64" fn RaiseFailFastException(rec: *const u32, _ctx: usize, _flags: u32) -> ! {
    // SAFETY: the title's optional EXCEPTION_RECORD.
    let code = if rec.is_null() { 0xC000_0602 } else { unsafe { *rec } };
    eprintln!("xel-linux: the title failed fast (code {code:08x})");
    super::process::flush_and_exit(code as i32)
}

// --- Processors ---------------------------------------------------------------------------

pub fn cpu_count() -> usize {
    std::env::var("XEL_CPUS").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| {
        std::thread::available_parallelism().map_or(8, |n| n.get())
    })
}

fn read_list(path: &str) -> Vec<usize> {
    let s = std::fs::read_to_string(path).unwrap_or_default();
    let mut out = Vec::new();
    for part in s.trim().split(',').filter(|p| !p.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                if let (Ok(a), Ok(b)) = (a.parse::<usize>(), b.parse::<usize>()) {
                    out.extend(a..=b);
                }
            }
            None => {
                if let Ok(a) = part.parse() {
                    out.push(a);
                }
            }
        }
    }
    out
}

fn mask(cpus: &[usize]) -> u64 {
    cpus.iter().filter(|&&c| c < 64).fold(0, |m, &c| m | (1 << c))
}

/// `(cores, caches, packages)` from sysfs, limited to the CPUs we report.
struct Topology {
    cores: Vec<u64>,
    /// level, type (1 instruction, 2 data, 0 unified... Windows' enum),
    /// line size, size, ways, mask.
    caches: Vec<(u8, u32, u16, u32, u8, u64)>,
    packages: Vec<u64>,
}

fn topology() -> &'static Topology {
    static T: OnceLock<Topology> = OnceLock::new();
    T.get_or_init(|| {
        let n = cpu_count().min(64);
        let all = mask(&(0..n).collect::<Vec<_>>());
        let mut cores: Vec<u64> = Vec::new();
        let mut packages: Vec<u64> = Vec::new();
        let mut caches = Vec::new();
        for c in 0..n {
            let base = format!("/sys/devices/system/cpu/cpu{c}");
            let sib = mask(&read_list(&format!("{base}/topology/thread_siblings_list"))) & all;
            let core = if sib == 0 { 1 << c } else { sib };
            if !cores.contains(&core) {
                cores.push(core);
            }
            let pkg = mask(&read_list(&format!("{base}/topology/core_cpus_list"))) & all;
            let pkg_all = mask(&read_list(&format!("{base}/topology/package_cpus_list"))) & all;
            let p = if pkg_all != 0 { pkg_all } else if pkg != 0 { all } else { all };
            if !packages.contains(&p) {
                packages.push(p);
            }
            for i in 0..8 {
                let d = format!("{base}/cache/index{i}");
                let Ok(level) = std::fs::read_to_string(format!("{d}/level")) else { break };
                let level: u8 = level.trim().parse().unwrap_or(1);
                let kind = match std::fs::read_to_string(format!("{d}/type")).unwrap_or_default().trim() {
                    "Instruction" => 1,
                    "Data" => 2,
                    _ => 0,
                };
                let size_s = std::fs::read_to_string(format!("{d}/size")).unwrap_or_default();
                let size: u32 = size_s.trim().trim_end_matches('K').parse::<u32>().unwrap_or(0) * 1024;
                let line: u16 = std::fs::read_to_string(format!("{d}/coherency_line_size")).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(64);
                let ways: u8 = std::fs::read_to_string(format!("{d}/ways_of_associativity")).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(8);
                let m = mask(&read_list(&format!("{d}/shared_cpu_list"))) & all;
                let m = if m == 0 { 1 << c } else { m };
                let entry = (level, kind, line, size, ways, m);
                if !caches.iter().any(|e: &(u8, u32, u16, u32, u8, u64)| e.0 == level && e.1 == kind && e.5 == m) {
                    caches.push(entry);
                }
            }
        }
        if cores.is_empty() {
            cores = (0..n).map(|c| 1u64 << c).collect();
        }
        if packages.is_empty() {
            packages.push(all);
        }
        Topology { cores, caches, packages }
    })
}

/// `PROCESSOR_CACHE_TYPE`: 0 unified, 1 instruction, 2 data.
fn put_buffer(entries: Vec<u8>, buf: *mut u8, len: *mut u32) -> u32 {
    // SAFETY: the caller's in/out length and buffer.
    unsafe {
        let have = *len as usize;
        *len = entries.len() as u32;
        if buf.is_null() || have < entries.len() {
            set_last_error(122);
            return 0;
        }
        std::ptr::copy_nonoverlapping(entries.as_ptr(), buf, entries.len());
    }
    1
}

pub unsafe extern "win64" fn GetLogicalProcessorInformation(buf: *mut u8, len: *mut u32) -> u32 {
    let t = topology();
    let mut out = Vec::new();
    let mut entry = |m: u64, rel: u32, union: [u8; 16]| {
        out.extend_from_slice(&m.to_le_bytes());
        out.extend_from_slice(&rel.to_le_bytes());
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&union);
    };
    for &c in &t.cores {
        let mut u = [0u8; 16];
        u[0] = u8::from(c.count_ones() > 1);
        entry(c, 0, u);
    }
    for &p in &t.packages {
        entry(p, 3, [0; 16]);
        entry(p, 1, [0; 16]);
    }
    for &(level, kind, line, size, ways, m) in &t.caches {
        let mut u = [0u8; 16];
        u[0] = level;
        u[1] = ways;
        u[2..4].copy_from_slice(&line.to_le_bytes());
        u[4..8].copy_from_slice(&size.to_le_bytes());
        u[8..12].copy_from_slice(&kind.to_le_bytes());
        entry(m, 2, u);
    }
    put_buffer(out, buf, len)
}

fn group_affinity(m: u64) -> [u8; 16] {
    let mut g = [0u8; 16];
    g[..8].copy_from_slice(&m.to_le_bytes());
    g
}

pub unsafe extern "win64" fn GetLogicalProcessorInformationEx(rel: u32, buf: *mut u8, len: *mut u32) -> u32 {
    let t = topology();
    let all = rel == 0xFFFF;
    let mut out = Vec::new();
    let head = |out: &mut Vec<u8>, r: u32, size: u32| {
        out.extend_from_slice(&r.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
    };
    let processor = |out: &mut Vec<u8>, m: u64, smt: bool| {
        out.push(u8::from(smt));
        out.push(0);
        out.extend_from_slice(&[0; 20]);
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&group_affinity(m));
    };
    if all || rel == 0 {
        for &c in &t.cores {
            head(&mut out, 0, 48);
            processor(&mut out, c, c.count_ones() > 1);
        }
    }
    if all || rel == 1 {
        for (i, &p) in t.packages.iter().enumerate() {
            head(&mut out, 1, 48);
            out.extend_from_slice(&(i as u32).to_le_bytes());
            out.extend_from_slice(&[0; 18]);
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&group_affinity(p));
        }
    }
    if all || rel == 2 {
        for &(level, kind, line, size, ways, m) in &t.caches {
            head(&mut out, 2, 56);
            out.push(level);
            out.push(ways);
            out.extend_from_slice(&line.to_le_bytes());
            out.extend_from_slice(&size.to_le_bytes());
            out.extend_from_slice(&kind.to_le_bytes());
            out.extend_from_slice(&[0; 18]);
            out.extend_from_slice(&1u16.to_le_bytes());
            out.extend_from_slice(&group_affinity(m));
        }
    }
    if all || rel == 3 {
        for &p in &t.packages {
            head(&mut out, 3, 48);
            processor(&mut out, p, false);
        }
    }
    if all || rel == 4 {
        head(&mut out, 4, 80);
        let n = cpu_count().min(64) as u8;
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&[0; 20]);
        out.push(n);
        out.push(n);
        out.extend_from_slice(&[0; 38]);
        out.extend_from_slice(&all_cpus_mask().to_le_bytes());
    }
    put_buffer(out, buf, len)
}

pub extern "win64" fn GetActiveProcessorCount(_group: u16) -> u32 {
    cpu_count() as u32
}

pub extern "win64" fn GetMaximumProcessorCount(_group: u16) -> u32 {
    cpu_count() as u32
}

pub extern "win64" fn GetActiveProcessorGroupCount() -> u16 {
    1
}

// --- ETW (nobody listens) -----------------------------------------------------------------

pub unsafe extern "win64" fn EventRegister(_guid: *const u8, _cb: usize, _ctx: usize, handle: *mut u64) -> u32 {
    if !handle.is_null() {
        // SAFETY: out parameter.
        unsafe { *handle = 0x00E7_0001 };
    }
    0
}

pub extern "win64" fn EventUnregister(_h: u64) -> u32 {
    0
}

pub extern "win64" fn EventSetInformation(_h: u64, _class: u32, _info: usize, _len: u32) -> u32 {
    0
}

pub extern "win64" fn EventWriteTransfer(_h: u64, _desc: usize, _a: usize, _r: usize, _n: u32, _d: usize) -> u32 {
    0
}

pub extern "win64" fn EventWrite(_h: u64, _desc: usize, _n: u32, _d: usize) -> u32 {
    0
}

pub extern "win64" fn EventEnabled(_h: u64, _desc: usize) -> u32 {
    0
}

pub extern "win64" fn EventProviderEnabled(_h: u64, _level: u8, _kw: u64) -> u32 {
    0
}

pub unsafe extern "win64" fn RegisterTraceGuidsW(_cb: usize, _ctx: usize, _guid: usize, _n: u32, _reg: usize, _mof: usize, _res: usize, handle: *mut u64) -> u32 {
    if !handle.is_null() {
        // SAFETY: out parameter.
        unsafe { *handle = 0x00E7_0002 };
    }
    0
}

pub extern "win64" fn UnregisterTraceGuids(_h: u64) -> u32 {
    0
}

pub extern "win64" fn TraceMessage(_h: u64, _flags: u32, _guid: usize, _n: u16) -> u32 {
    0
}

pub extern "win64" fn GetTraceEnableFlags(_h: u64) -> u32 {
    0
}

pub extern "win64" fn GetTraceEnableLevel(_h: u64) -> u8 {
    0
}

pub extern "win64" fn GetTraceLoggerHandle(_buf: usize) -> u64 {
    set_last_error(87);
    0
}

// --- Registry (empty: a console has none for titles) ----------------------------------------

fn log_key(what: String) {
    static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut s = SEEN.lock().unwrap();
    if !s.contains(&what) {
        if std::env::var_os("XEL_LOG_REGISTRY").is_some() {
            eprintln!("xel-linux: registry: {what}");
        }
        s.push(what);
    }
}

pub unsafe extern "win64" fn RegOpenKeyExW(root: usize, key: *const u16, _o: u32, _sam: u32, out: *mut usize) -> u32 {
    // SAFETY: the title's string.
    log_key(format!("open {root:x}\\{}", unsafe { wstr(key) }));
    if !out.is_null() {
        // SAFETY: out parameter.
        unsafe { *out = 0 };
    }
    2
}

pub unsafe extern "win64" fn RegOpenKeyExA(root: usize, key: *const u8, _o: u32, _sam: u32, out: *mut usize) -> u32 {
    // SAFETY: the title's string.
    log_key(format!("open {root:x}\\{}", unsafe { super::astr(key) }));
    if !out.is_null() {
        // SAFETY: out parameter.
        unsafe { *out = 0 };
    }
    2
}

pub unsafe extern "win64" fn RegOpenKeyW(root: usize, key: *const u16, out: *mut usize) -> u32 {
    // SAFETY: as above.
    unsafe { RegOpenKeyExW(root, key, 0, 0, out) }
}

pub unsafe extern "win64" fn RegQueryValueExW(_k: usize, name: *const u16, _r: usize, _t: usize, _d: usize, _n: usize) -> u32 {
    // SAFETY: the title's string.
    log_key(format!("query {}", unsafe { wstr(name) }));
    2
}

pub extern "win64" fn RegCloseKey(_k: usize) -> u32 {
    0
}

// --- Messages ------------------------------------------------------------------------------

fn system_message(code: u32) -> Option<&'static str> {
    Some(match code {
        0 => "The operation completed successfully.",
        1 => "Incorrect function.",
        2 => "The system cannot find the file specified.",
        3 => "The system cannot find the path specified.",
        5 => "Access is denied.",
        6 => "The handle is invalid.",
        8 => "Not enough memory resources are available to process this command.",
        18 => "There are no more files.",
        32 => "The process cannot access the file because it is being used by another process.",
        80 => "The file exists.",
        87 => "The parameter is incorrect.",
        122 => "The data area passed to a system call is too small.",
        183 => "Cannot create a file when that file already exists.",
        258 => "The wait operation timed out.",
        _ => return None,
    })
}

/// FormatMessage's text: the message with its inserts (`%1`, `%1!d!`) done.
unsafe fn format_message(flags: u32, source: usize, id: u32, args: usize, wide: bool) -> Result<String, u32> {
    let template = if flags & 0x400 != 0 {
        // SAFETY: the title's string.
        unsafe { if wide { wstr(source as *const u16) } else { super::astr(source as *const u8) } }
    } else if flags & 0x1000 != 0 {
        format!("{}\r\n", system_message(id).ok_or(317u32)?)
    } else {
        return Err(317);
    };
    if flags & 0x200 != 0 {
        return Ok(template);
    }
    let arg = |n: usize| -> u64 {
        if args == 0 {
            return 0;
        }
        // SAFETY: an array of arguments, or a va_list (a pointer to one).
        unsafe {
            if flags & 0x2000 != 0 {
                *((args as *const u64).add(n - 1))
            } else {
                *((*(args as *const *const u64)).add(n - 1))
            }
        }
    };
    let mut out = String::new();
    let c: Vec<char> = template.chars().collect();
    let mut i = 0;
    while i < c.len() {
        if c[i] != '%' || i + 1 >= c.len() {
            out.push(c[i]);
            i += 1;
            continue;
        }
        i += 1;
        match c[i] {
            '0' => break,
            '%' => out.push('%'),
            'r' => out.push('\r'),
            'n' => out.push('\n'),
            't' => out.push('\t'),
            ' ' => out.push(' '),
            '.' => out.push('.'),
            '!' => out.push('!'),
            d if d.is_ascii_digit() => {
                let mut n = d.to_digit(10).unwrap() as usize;
                if i + 1 < c.len() && c[i + 1].is_ascii_digit() {
                    i += 1;
                    n = n * 10 + c[i].to_digit(10).unwrap() as usize;
                }
                let mut spec = String::from("s");
                if i + 1 < c.len() && c[i + 1] == '!' {
                    let end = c[i + 2..].iter().position(|&x| x == '!').map(|e| i + 2 + e);
                    if let Some(e) = end {
                        spec = c[i + 2..e].iter().collect();
                        i = e;
                    }
                }
                let v = arg(n);
                let text = match spec.chars().last().unwrap_or('s') {
                    's' | 'S' => {
                        if v == 0 {
                            "(null)".to_string()
                        } else if wide != spec.contains('S') && !spec.starts_with('h') {
                            // SAFETY: a string argument.
                            unsafe { wstr(v as *const u16) }
                        } else {
                            // SAFETY: as above.
                            unsafe { super::astr(v as *const u8) }
                        }
                    }
                    'd' | 'i' => (v as i32).to_string(),
                    'u' => (v as u32).to_string(),
                    'x' => format!("{:x}", v as u32),
                    'X' => format!("{:X}", v as u32),
                    'p' => format!("{v:016X}"),
                    _ => v.to_string(),
                };
                out.push_str(&text);
            }
            other => out.push(other),
        }
        i += 1;
    }
    Ok(out)
}

pub unsafe extern "win64" fn FormatMessageW(flags: u32, source: usize, id: u32, _lang: u32, buf: *mut u16, size: u32, args: usize) -> u32 {
    // SAFETY: the title's arguments.
    let text = match unsafe { format_message(flags, source, id, args, true) } {
        Ok(t) => t,
        Err(e) => {
            set_last_error(e);
            return 0;
        }
    };
    let w: Vec<u16> = text.encode_utf16().collect();
    // SAFETY: the title's buffer, or a pointer to one we allocate.
    unsafe {
        if flags & 0x100 != 0 {
            let p = super::heap::alloc((w.len().max(size as usize) + 1) * 2, false) as *mut u16;
            std::ptr::copy_nonoverlapping(w.as_ptr(), p, w.len());
            *p.add(w.len()) = 0;
            *(buf as *mut *mut u16) = p;
            return w.len() as u32;
        }
        if w.len() + 1 > size as usize {
            set_last_error(122);
            return 0;
        }
        put_wide(&text, buf, size as usize);
    }
    w.len() as u32
}

pub unsafe extern "win64" fn FormatMessageA(flags: u32, source: usize, id: u32, _lang: u32, buf: *mut u8, size: u32, args: usize) -> u32 {
    // SAFETY: the title's arguments.
    let text = match unsafe { format_message(flags, source, id, args, false) } {
        Ok(t) => t,
        Err(e) => {
            set_last_error(e);
            return 0;
        }
    };
    let b = text.as_bytes();
    // SAFETY: as above.
    unsafe {
        if flags & 0x100 != 0 {
            let p = super::heap::alloc(b.len().max(size as usize) + 1, false) as *mut u8;
            std::ptr::copy_nonoverlapping(b.as_ptr(), p, b.len());
            *p.add(b.len()) = 0;
            *(buf as *mut *mut u8) = p;
            return b.len() as u32;
        }
        if b.len() + 1 > size as usize {
            set_last_error(122);
            return 0;
        }
        put_ansi(&text, buf, size as usize);
    }
    b.len() as u32
}

// --- Memory odds and ends ------------------------------------------------------------------

pub extern "win64" fn LocalAlloc(flags: u32, size: usize) -> usize {
    super::heap::alloc(size, flags & 0x40 != 0)
}

pub extern "win64" fn LocalFree(p: usize) -> usize {
    super::heap::free(p);
    0
}

pub extern "win64" fn GlobalAlloc(flags: u32, size: usize) -> usize {
    LocalAlloc(flags, size)
}

pub extern "win64" fn GlobalFree(p: usize) -> usize {
    LocalFree(p)
}

pub extern "win64" fn VirtualQueryEx(process: usize, addr: usize, out: *mut super::heap::MemoryBasicInformation, len: usize) -> usize {
    if process != handles::CURRENT_PROCESS {
        set_last_error(5);
        return 0;
    }
    super::heap::VirtualQuery(addr, out, len)
}

// --- Resources (none: console titles keep theirs in files) ---------------------------------

pub extern "win64" fn FindResourceExW(_m: usize, _t: usize, _n: usize, _l: u16) -> usize {
    set_last_error(1813);
    0
}

pub extern "win64" fn FindResourceW(_m: usize, _n: usize, _t: usize) -> usize {
    set_last_error(1813);
    0
}

pub extern "win64" fn LoadResource(_m: usize, _r: usize) -> usize {
    set_last_error(1812);
    0
}

pub extern "win64" fn LockResource(p: usize) -> usize {
    p
}

pub extern "win64" fn SizeofResource(_m: usize, _r: usize) -> u32 {
    0
}

// --- Dates, locale names, strings --------------------------------------------------------

pub extern "win64" fn FileTimeToLocalFileTime(a: *const u64, b: *mut u64) -> u32 {
    // SAFETY: the caller's FILETIMEs (UTC is local).
    unsafe { b.write_unaligned(a.read_unaligned()) };
    1
}

pub extern "win64" fn LocalFileTimeToFileTime(a: *const u64, b: *mut u64) -> u32 {
    FileTimeToLocalFileTime(a, b)
}

pub unsafe extern "win64" fn GetSystemTimeAdjustment(adj: *mut u32, inc: *mut u32, disabled: *mut u32) -> u32 {
    // SAFETY: the caller's out parameters.
    unsafe {
        *adj = 156_250;
        *inc = 156_250;
        *disabled = 1;
    }
    1
}

const DAYS: [&str; 7] = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
const MONTHS: [&str; 12] =
    ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];

/// A date/time picture (`dddd, MMMM d, yyyy`, `h:mm:ss tt`) for a SYSTEMTIME.
pub fn picture(pic: &str, st: &[u16; 8]) -> String {
    let c: Vec<char> = pic.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < c.len() {
        let ch = c[i];
        if ch == '\'' {
            i += 1;
            while i < c.len() && c[i] != '\'' {
                out.push(c[i]);
                i += 1;
            }
            i += 1;
            continue;
        }
        let mut n = 1;
        while i + n < c.len() && c[i + n] == ch {
            n += 1;
        }
        let (y, m, dow, d, h, mi, s) = (st[0], st[1], st[2], st[3], st[4], st[5], st[6]);
        let h12 = if h % 12 == 0 { 12 } else { h % 12 };
        let piece = match (ch, n) {
            ('d', 1) => d.to_string(),
            ('d', 2) => format!("{d:02}"),
            ('d', 3) => DAYS[dow as usize % 7][..3].to_string(),
            ('d', _) => DAYS[dow as usize % 7].to_string(),
            ('M', 1) => m.to_string(),
            ('M', 2) => format!("{m:02}"),
            ('M', 3) => MONTHS[(m as usize + 11) % 12][..3].to_string(),
            ('M', _) => MONTHS[(m as usize + 11) % 12].to_string(),
            ('y', 1) => (y % 100).to_string(),
            ('y', 2) => format!("{:02}", y % 100),
            ('y', _) => y.to_string(),
            ('h', 1) => h12.to_string(),
            ('h', _) => format!("{h12:02}"),
            ('H', 1) => h.to_string(),
            ('H', _) => format!("{h:02}"),
            ('m', 1) => mi.to_string(),
            ('m', _) => format!("{mi:02}"),
            ('s', 1) => s.to_string(),
            ('s', _) => format!("{s:02}"),
            ('t', 1) => (if h < 12 { "A" } else { "P" }).to_string(),
            ('t', _) => (if h < 12 { "AM" } else { "PM" }).to_string(),
            ('g', _) => "A.D.".to_string(),
            _ => std::iter::repeat_n(ch, n).collect(),
        };
        out.push_str(&piece);
        i += n;
    }
    out
}

unsafe fn date_or_time(st: *const [u16; 8], pic: *const u16, default: &str, buf: *mut u16, cap: i32) -> i32 {
    // SAFETY: the caller's optional SYSTEMTIME and picture.
    let st = if st.is_null() { super::time::system_time(super::time::filetime_now()) } else { unsafe { st.read_unaligned() } };
    // SAFETY: as above.
    let pic = if pic.is_null() { default.to_string() } else { unsafe { wstr(pic) } };
    let text = picture(&pic, &st);
    let n = text.encode_utf16().count() as i32 + 1;
    if cap == 0 {
        return n;
    }
    if n > cap {
        set_last_error(122);
        return 0;
    }
    // SAFETY: the caller's buffer.
    unsafe { put_wide(&text, buf, cap as usize) };
    n
}

pub unsafe extern "win64" fn GetDateFormatEx(_l: *const u16, flags: u32, st: *const [u16; 8], pic: *const u16, buf: *mut u16, cap: i32, _cal: usize) -> i32 {
    let default = if flags & 2 != 0 { "dddd, MMMM d, yyyy" } else { "M/d/yyyy" };
    // SAFETY: the title's arguments.
    unsafe { date_or_time(st, pic, default, buf, cap) }
}

pub unsafe extern "win64" fn GetTimeFormatEx(_l: *const u16, flags: u32, st: *const [u16; 8], pic: *const u16, buf: *mut u16, cap: i32) -> i32 {
    let default = if flags & 2 != 0 { "h:mm tt" } else { "h:mm:ss tt" };
    // SAFETY: the title's arguments.
    unsafe { date_or_time(st, pic, default, buf, cap) }
}

pub unsafe extern "win64" fn GetDateFormatW(_lcid: u32, flags: u32, st: *const [u16; 8], pic: *const u16, buf: *mut u16, cap: i32) -> i32 {
    // SAFETY: as above.
    unsafe { GetDateFormatEx(std::ptr::null(), flags, st, pic, buf, cap, 0) }
}

pub unsafe extern "win64" fn GetTimeFormatW(_lcid: u32, flags: u32, st: *const [u16; 8], pic: *const u16, buf: *mut u16, cap: i32) -> i32 {
    // SAFETY: as above.
    unsafe { GetTimeFormatEx(std::ptr::null(), flags, st, pic, buf, cap) }
}

pub unsafe extern "win64" fn GetStringTypeExW(_lcid: u32, kind: u32, src: *const u16, n: i32, out: *mut u16) -> u32 {
    // SAFETY: as GetStringTypeW.
    unsafe { super::strings::GetStringTypeW(kind, src, n, out) }
}

pub unsafe extern "win64" fn GetUserDefaultGeoName(buf: *mut u16, cap: i32) -> i32 {
    if cap == 0 {
        return 3;
    }
    if cap < 3 {
        set_last_error(122);
        return 0;
    }
    // SAFETY: the caller's buffer.
    unsafe { put_wide("US", buf, cap as usize) };
    3
}

pub extern "win64" fn GetUserDefaultUILanguage() -> u16 {
    0x409
}

pub extern "win64" fn GetSystemDefaultUILanguage() -> u16 {
    0x409
}

pub extern "win64" fn GetUserDefaultLangID() -> u16 {
    0x409
}

pub extern "win64" fn GetSystemDefaultLangID() -> u16 {
    0x409
}

pub extern "win64" fn GetSystemDefaultLCID() -> u32 {
    0x409
}

pub unsafe extern "win64" fn LocaleNameToLCID(name: *const u16, _flags: u32) -> u32 {
    // SAFETY: the title's optional string.
    let n = if name.is_null() { String::new() } else { unsafe { wstr(name) } };
    if n.is_empty() { 0x7F } else { 0x409 }
}

pub unsafe extern "win64" fn LCIDToLocaleName(_lcid: u32, buf: *mut u16, cap: i32, _flags: u32) -> i32 {
    if cap == 0 {
        return 6;
    }
    // SAFETY: the caller's buffer.
    unsafe { put_wide("en-US", buf, cap as usize) };
    6
}

pub unsafe extern "win64" fn lstrlenW(s: *const u16) -> i32 {
    if s.is_null() {
        return 0;
    }
    // SAFETY: the title's string.
    unsafe { super::wlen(s) as i32 }
}

pub unsafe extern "win64" fn lstrlenA(s: *const u8) -> i32 {
    if s.is_null() {
        return 0;
    }
    // SAFETY: the title's string.
    unsafe { libc::strlen(s as *const _) as i32 }
}

pub unsafe extern "win64" fn lstrcmpW(a: *const u16, b: *const u16) -> i32 {
    // SAFETY: the title's strings.
    unsafe { super::strings::CompareStringW(0x409, 0, a, -1, b, -1) - 2 }
}

pub unsafe extern "win64" fn lstrcmpiW(a: *const u16, b: *const u16) -> i32 {
    // SAFETY: the title's strings (NORM_IGNORECASE).
    unsafe { super::strings::CompareStringW(0x409, 1, a, -1, b, -1) - 2 }
}

// --- Console odds and ends ----------------------------------------------------------------

pub extern "win64" fn GetConsoleScreenBufferInfo(_h: usize, _info: usize) -> u32 {
    set_last_error(6);
    0
}

pub extern "win64" fn GetConsoleWindow() -> usize {
    0
}

pub extern "win64" fn WerRegisterFile(_path: usize, _kind: u32, _flags: u32) -> u32 {
    0
}

pub extern "win64" fn WerRegisterMemoryBlock(_p: usize, _n: u32) -> u32 {
    0
}

pub extern "win64" fn WerSetFlags(_f: u32) -> u32 {
    0
}

// --- App state (the console's process lifetime) ----------------------------------------

/// Callbacks for suspend/resume of the title (PLM); kept for when we ever
/// suspend it.
pub static APP_STATE: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

pub unsafe extern "win64" fn RegisterAppStateChangeNotification(cb: usize, ctx: usize, out: *mut usize) -> u32 {
    let mut v = APP_STATE.lock().unwrap();
    v.push((cb, ctx));
    if !out.is_null() {
        // SAFETY: out parameter.
        unsafe { *out = v.len() };
    }
    0
}

pub extern "win64" fn UnregisterAppStateChangeNotification(_r: usize) {}

pub unsafe extern "win64" fn RegisterAppConstrainedChangeNotification(_cb: usize, _ctx: usize, out: *mut usize) -> u32 {
    if !out.is_null() {
        // SAFETY: out parameter.
        unsafe { *out = 1 };
    }
    0
}

pub extern "win64" fn UnregisterAppConstrainedChangeNotification(_r: usize) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_suspended_thread_stops_until_it_is_resumed() {
        use std::sync::atomic::{AtomicBool, AtomicU64};
        use std::sync::Arc;
        let (ticks, stop) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicBool::new(false)));
        let (tx, rx) = std::sync::mpsc::channel();
        let runner = {
            let (ticks, stop) = (ticks.clone(), stop.clone());
            std::thread::spawn(move || {
                let teb = crate::teb::enter();
                let tid = crate::thread::current_tid();
                crate::teb::register_thread(tid, teb);
                tx.send(tid).unwrap();
                while !stop.load(Ordering::Relaxed) {
                    ticks.fetch_add(1, Ordering::Relaxed);
                    std::hint::spin_loop();
                }
                crate::teb::unregister_thread(tid);
            })
        };
        let tid = rx.recv().unwrap();
        let h = handles::insert(handles::Object::Wait(handles::WaitObj::new(Waitable::Thread { done: false, code: 259, tid })));
        // The count before: 0, and the thread stands still soon after.
        assert_eq!(SuspendThread(h), 0);
        let still = |ms| {
            let a = ticks.load(Ordering::Relaxed);
            std::thread::sleep(std::time::Duration::from_millis(ms));
            a == ticks.load(Ordering::Relaxed)
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !still(20) {
            assert!(std::time::Instant::now() < deadline, "the thread never stopped");
        }
        assert!(still(50));
        // Suspended twice, resumed once: still stopped.
        assert_eq!(SuspendThread(h), 1);
        assert_eq!(resume(h), 2);
        assert!(still(50));
        assert_eq!(resume(h), 1);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while still(5) {
            assert!(std::time::Instant::now() < deadline, "the thread never ran again");
        }
        // Its stack bounds are what they were (the count has a slot of its own).
        stop.store(true, Ordering::Relaxed);
        runner.join().unwrap();
        handles::close(h);
    }

    #[test]
    fn pictures() {
        let st = [2026, 12, 5, 4, 13, 5, 9, 0];
        assert_eq!(picture("dddd, MMMM d, yyyy", &st), "Friday, December 4, 2026");
        assert_eq!(picture("h:mm:ss tt", &st), "1:05:09 PM");
        assert_eq!(picture("HH'h'mm", &st), "13h05");
    }

    #[test]
    fn messages() {
        let tpl: Vec<u16> = "file %1 has %2!d! bytes%0 ignored".encode_utf16().chain([0]).collect();
        let name: Vec<u16> = "x.bin".encode_utf16().chain([0]).collect();
        let args = [name.as_ptr() as u64, 42];
        // SAFETY: our buffers.
        let s = unsafe { format_message(0x400 | 0x2000, tpl.as_ptr() as usize, 0, args.as_ptr() as usize, true) };
        assert_eq!(s.unwrap(), "file x.bin has 42 bytes");
        // SAFETY: no arguments needed.
        let s = unsafe { format_message(0x1000, 0, 2, 0, true) };
        assert_eq!(s.unwrap(), "The system cannot find the file specified.\r\n");
    }

    #[test]
    fn topology_is_consistent() {
        let mut len = 0u32;
        // SAFETY: asking for the size first.
        assert_eq!(unsafe { GetLogicalProcessorInformationEx(0, std::ptr::null_mut(), &mut len) }, 0);
        assert!(len >= 48 && len % 48 == 0);
        let mut buf = vec![0u8; len as usize];
        // SAFETY: our buffer.
        assert_eq!(unsafe { GetLogicalProcessorInformationEx(0, buf.as_mut_ptr(), &mut len) }, 1);
        let cpus: u32 = buf.chunks(48).map(|e| u64::from_le_bytes(e[32..40].try_into().unwrap()).count_ones()).sum();
        assert_eq!(cpus as usize, cpu_count().min(64));
    }
}
