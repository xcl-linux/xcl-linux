//! `XEL_CALL_TIMES=1`: how long the title's threads spend in each of our
//! exports, counted and timed per call, and logged every few seconds as a
//! table per frame (`XEL_CALL_TIMES_EVERY=<seconds>`, 5): the top imports
//! by time on the presenting thread, then by time on all threads.
//!
//! Each import bound to one of our exports gets a thunk: it notes the
//! call (import, return address, the caller's stack pointer, the time) on
//! a stack of the thread's own, puts a landing pad in place of the return
//! address and jumps to the export, with the arguments (registers and
//! stack) as the title left them. The pad takes the call off the stack,
//! charges its time, and returns to the title. Calls that never return
//! the usual way (exceptions, `longjmp`, fibers, thread exit) are left
//! unwrapped ([`unwrapped`]); a call abandoned anyway is dropped when a
//! call further out returns (found by its stack pointer).
//!
//! The graphics objects' methods (`ExecuteCommandLists`, `PresentX`) are
//! not imports: their callers charge them with [`charge`] under a [`named`]
//! entry.
//!
//! Off, nothing is wrapped and nothing is paid. On, a call costs some
//! 43 ns more (`wrapped_call_costs` below measures it, on the 7900 XTX
//! machine): under 1 % of a 65 ms frame only while the title makes fewer
//! than ~15,000 import calls a frame, which the table's counts tell; so
//! it is off unless asked for.

use std::cell::UnsafeCell;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Imports and named entries the table has room for.
const MAX: usize = 8192;

struct Counts {
    calls: [AtomicU64; MAX],
    nanos: [AtomicU64; MAX],
    /// Of those, on the thread that presents.
    main_calls: [AtomicU64; MAX],
    main_nanos: [AtomicU64; MAX],
}

static COUNTS: Counts = Counts {
    calls: [const { AtomicU64::new(0) }; MAX],
    nanos: [const { AtomicU64::new(0) }; MAX],
    main_calls: [const { AtomicU64::new(0) }; MAX],
    main_nanos: [const { AtomicU64::new(0) }; MAX],
};

/// Time of the outermost calls (a call made from a callback inside
/// another is in that one's time already): all threads, presenting thread.
static OUTER: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The entries' names, by index.
static NAMES: Mutex<Vec<String>> = Mutex::new(Vec::new());
static USED: AtomicUsize = AtomicUsize::new(0);

/// Whether imports are wrapped (`XEL_CALL_TIMES=1`).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_CALL_TIMES").is_ok_and(|v| v.trim() == "1"))
}

/// A new entry of the table, or `None` when it is full.
fn register(name: String) -> Option<usize> {
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    if names.len() >= MAX {
        return None;
    }
    names.push(name);
    USED.store(names.len(), Relaxed);
    Some(names.len() - 1)
}

/// An entry for calls timed by their callee (a graphics object's method),
/// once per `cell`.
pub fn named(cell: &'static OnceLock<Option<usize>>, name: &'static str) -> Option<usize> {
    *cell.get_or_init(|| register(name.to_string()))
}

thread_local! {
    /// Whether this thread presents (set by the graphics layer).
    static MAIN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The calls in progress on this thread: (entry, return address,
    /// caller's stack pointer after the return, start).
    static STACK: UnsafeCell<Vec<Frame>> = const { UnsafeCell::new(Vec::new()) };
}

#[derive(Clone, Copy)]
struct Frame {
    index: u32,
    ret: usize,
    rsp: usize,
    began: Instant,
}

/// Charges a call of `d` to entry `index` on this thread.
fn add(index: usize, d: Duration, outer: bool) {
    let ns = d.as_nanos() as u64;
    COUNTS.calls[index].fetch_add(1, Relaxed);
    COUNTS.nanos[index].fetch_add(ns, Relaxed);
    let main = MAIN.with(std::cell::Cell::get);
    if main {
        COUNTS.main_calls[index].fetch_add(1, Relaxed);
        COUNTS.main_nanos[index].fetch_add(ns, Relaxed);
    }
    if outer {
        OUTER[0].fetch_add(ns, Relaxed);
        if main {
            OUTER[1].fetch_add(ns, Relaxed);
        }
    }
}

/// Charges a call its callee timed (`index` from [`named`]).
pub fn charge(index: Option<usize>, d: Duration) {
    if let Some(i) = index {
        // Outermost unless made from inside a wrapped import's callback.
        let outer = STACK.try_with(|s| {
            // SAFETY: this thread's own stack, not borrowed elsewhere.
            unsafe { (*s.get()).is_empty() }
        });
        add(i, d, outer.unwrap_or(true));
    }
}

/// The thunk's call on the way in.
extern "win64" fn enter(index: usize, ret: usize, rsp: usize) {
    let began = Instant::now();
    let pushed = STACK.try_with(|s| {
        // SAFETY: this thread's own stack; no other borrow is live.
        unsafe { (*s.get()).push(Frame { index: index as u32, ret, rsp, began }) };
    });
    if pushed.is_err() {
        lost("a call on a thread that is ending");
    }
}

/// The landing pad's call: the return address of the call that returns
/// to stack pointer `rsp`, its time charged.
extern "win64" fn leave(rsp: usize) -> usize {
    let now = Instant::now();
    let found = STACK.try_with(|s| {
        // SAFETY: this thread's own stack; no other borrow is live.
        let stack = unsafe { &mut *s.get() };
        pop(stack, rsp)
    });
    match found {
        Ok(Some((f, outer))) => {
            add(f.index as usize, now.duration_since(f.began), outer);
            f.ret
        }
        _ => lost("a return with no call noted"),
    }
}

/// Takes the call that returns to `rsp` off `stack`, with whether it was
/// the outermost; calls above it were abandoned (never returned) and go.
fn pop(stack: &mut Vec<Frame>, rsp: usize) -> Option<(Frame, bool)> {
    let at = stack.iter().rposition(|f| f.rsp == rsp)?;
    let f = stack[at];
    stack.truncate(at);
    Some((f, at == 0))
}

fn lost(what: &str) -> ! {
    eprintln!("xel-linux: XEL_CALL_TIMES: {what}; the title cannot go on (run without XEL_CALL_TIMES)");
    std::process::abort();
}

/// Exports whose calls do not return the usual way, or that read the
/// stack they are called from: never wrapped. `XEL_CALL_TIMES_SKIP` adds
/// comma-separated names.
pub fn unwrapped(name: &str) -> bool {
    const NAMES: &[&str] = &[
        "RaiseException", "RaiseFailFastException", "RtlRaiseException", "RtlUnwind", "RtlUnwindEx", "RtlRestoreContext",
        "RtlCaptureContext", "RtlCaptureContext2", "RtlVirtualUnwind", "RtlLookupFunctionEntry", "RtlCaptureStackBackTrace",
        "RtlWalkFrameChain", "CaptureStackBackTrace", "NtContinue", "ExitThread", "ExitProcess", "TerminateProcess",
        "TerminateThread", "FreeLibraryAndExitThread", "_exit", "exit", "abort", "quick_exit", "__chkstk", "_alloca_probe",
        "memcpy", "memmove", "memset", "_CxxThrowException", "__C_specific_handler", "__std_terminate", "terminate",
        "RtlExitUserThread", "RtlExitUserProcess", "XThreadExit",
    ];
    const PARTS: &[&str] = &["Fiber", "jmp", "Unwind", "CaptureContext", "StackBackTrace", "FrameHandler"];
    static EXTRA: OnceLock<Vec<String>> = OnceLock::new();
    let extra = EXTRA.get_or_init(|| std::env::var("XEL_CALL_TIMES_SKIP").map(|v| v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()).unwrap_or_default());
    NAMES.contains(&name) || PARTS.iter().any(|p| name.contains(p)) || extra.iter().any(|e| e == name)
}

/// Generated code: the landing pad, then a thunk per import.
struct Area {
    base: usize,
    used: usize,
}
static AREA: Mutex<Area> = Mutex::new(Area { base: 0, used: 0 });
const AREA_SIZE: usize = 4 << 20;
const THUNK: usize = 192;

/// The landing pad: the return values kept, [`leave`] asked where to
/// return, and there.
fn pad_code() -> Vec<u8> {
    let mut c = Vec::with_capacity(96);
    c.extend_from_slice(&[0x48, 0x83, 0xEC, 0x40]); // sub rsp, 0x40
    c.extend_from_slice(&[0x48, 0x89, 0x44, 0x24, 0x20]); // mov [rsp+0x20], rax
    c.extend_from_slice(&[0x48, 0x89, 0x54, 0x24, 0x28]); // mov [rsp+0x28], rdx
    c.extend_from_slice(&[0xF3, 0x0F, 0x7F, 0x44, 0x24, 0x30]); // movdqu [rsp+0x30], xmm0
    c.extend_from_slice(&[0x48, 0x8D, 0x4C, 0x24, 0x40]); // lea rcx, [rsp+0x40] (the caller's rsp)
    c.extend_from_slice(&[0x48, 0xB8]); // mov rax, leave
    c.extend_from_slice(&(leave as *const () as u64).to_le_bytes());
    c.extend_from_slice(&[0xFF, 0xD0]); // call rax
    c.extend_from_slice(&[0x49, 0x89, 0xC3]); // mov r11, rax
    c.extend_from_slice(&[0x48, 0x8B, 0x44, 0x24, 0x20]); // mov rax, [rsp+0x20]
    c.extend_from_slice(&[0x48, 0x8B, 0x54, 0x24, 0x28]); // mov rdx, [rsp+0x28]
    c.extend_from_slice(&[0xF3, 0x0F, 0x6F, 0x44, 0x24, 0x30]); // movdqu xmm0, [rsp+0x30]
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 0x40]); // add rsp, 0x40
    c.extend_from_slice(&[0x41, 0xFF, 0xE3]); // jmp r11
    c
}

/// A thunk for entry `index` that times calls of `target`.
fn thunk_code(index: usize, target: usize, pad: usize) -> Vec<u8> {
    let mut c: Vec<u8> = Vec::with_capacity(THUNK);
    c.extend_from_slice(&[0x48, 0x81, 0xEC, 0x88, 0, 0, 0]); // sub rsp, 0x88
    c.extend_from_slice(&[0x48, 0x89, 0x4C, 0x24, 0x20, 0x48, 0x89, 0x54, 0x24, 0x28]); // save rcx, rdx
    c.extend_from_slice(&[0x4C, 0x89, 0x44, 0x24, 0x30, 0x4C, 0x89, 0x4C, 0x24, 0x38]); // save r8, r9
    for (r, off) in [(0x44u8, 0x40u8), (0x4C, 0x50), (0x54, 0x60), (0x5C, 0x70)] {
        c.extend_from_slice(&[0xF3, 0x0F, 0x7F, r, 0x24, off]); // movdqu [rsp+off], xmm0-3
    }
    c.extend_from_slice(&[0x48, 0xB9]); // mov rcx, index
    c.extend_from_slice(&(index as u64).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x8B, 0x94, 0x24, 0x88, 0, 0, 0]); // mov rdx, [rsp+0x88] (the return address)
    c.extend_from_slice(&[0x4C, 0x8D, 0x84, 0x24, 0x90, 0, 0, 0]); // lea r8, [rsp+0x90] (rsp after the return)
    c.extend_from_slice(&[0x48, 0xB8]); // mov rax, enter
    c.extend_from_slice(&(enter as *const () as u64).to_le_bytes());
    c.extend_from_slice(&[0xFF, 0xD0]); // call rax
    c.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 0x20, 0x48, 0x8B, 0x54, 0x24, 0x28]); // rcx, rdx back
    c.extend_from_slice(&[0x4C, 0x8B, 0x44, 0x24, 0x30, 0x4C, 0x8B, 0x4C, 0x24, 0x38]); // r8, r9 back
    for (r, off) in [(0x44u8, 0x40u8), (0x4C, 0x50), (0x54, 0x60), (0x5C, 0x70)] {
        c.extend_from_slice(&[0xF3, 0x0F, 0x6F, r, 0x24, off]); // xmm0-3 back
    }
    c.extend_from_slice(&[0x48, 0x81, 0xC4, 0x88, 0, 0, 0]); // add rsp, 0x88
    c.extend_from_slice(&[0x48, 0xB8]); // mov rax, pad
    c.extend_from_slice(&(pad as u64).to_le_bytes());
    c.extend_from_slice(&[0x48, 0x89, 0x04, 0x24]); // mov [rsp], rax (returns to the pad)
    c.extend_from_slice(&[0x48, 0xB8]); // mov rax, target
    c.extend_from_slice(&(target as u64).to_le_bytes());
    c.extend_from_slice(&[0xFF, 0xE0]); // jmp rax
    assert!(c.len() <= THUNK);
    c
}

/// `target` (our export `name`) wrapped to be timed, or `target` itself
/// when the table or the code area is full.
pub fn wrap(name: &str, target: usize) -> usize {
    let mut a = AREA.lock().unwrap_or_else(|e| e.into_inner());
    if a.base == 0 {
        // SAFETY: a fresh mapping for generated code.
        let m = unsafe {
            libc::mmap(std::ptr::null_mut(), AREA_SIZE, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0)
        };
        if m == libc::MAP_FAILED {
            return target;
        }
        a.base = m as usize;
        crate::image::add_signal_range(a.base, AREA_SIZE);
        let pad = pad_code();
        // SAFETY: our RWX area.
        unsafe { std::ptr::copy_nonoverlapping(pad.as_ptr(), a.base as *mut u8, pad.len()) };
        a.used = THUNK;
    }
    if a.used + THUNK > AREA_SIZE {
        return target;
    }
    let Some(index) = register(name.to_string()) else { return target };
    let at = a.base + a.used;
    a.used += THUNK;
    let code = thunk_code(index, target, a.base);
    // SAFETY: our RWX area, this thunk's room.
    unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len()) };
    at
}

/// The graphics layer: this thread presents (its calls are the frame's).
pub fn this_thread_presents() {
    MAIN.with(|m| m.set(true));
    PRESENTER.store(crate::thread::current_tid(), Relaxed);
}

/// The thread that presents (0: none yet).
static PRESENTER: AtomicU64 = AtomicU64::new(0);

/// The title's `WaitForSingleObject` calls broken down by what they waited
/// for (the object's kind, whether it is an event a GPU fence sets) and who
/// signalled it last (the title's thread, a GPU fence, file I/O...), on the
/// presenting thread and on all: what the title's frame waits for. Only
/// with `XEL_CALL_TIMES=1` (a lock and a hash per wait).
pub mod waits {
    use super::{MAIN, PRESENTER, Relaxed};
    use crate::handles::Source;
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::time::Duration;

    /// What a wait waited for.
    #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
    pub struct Key {
        pub kind: &'static str,
        /// An event the title asked a GPU fence to set.
        pub fence: bool,
        /// Who signalled it last (a thread's end: `Nobody`, `by` the thread).
        pub source: Source,
        pub by: u64,
        pub timed_out: bool,
    }

    /// (calls, ns) on all threads, then on the presenting thread.
    static TABLE: Mutex<Option<HashMap<Key, [u64; 4]>>> = Mutex::new(None);

    pub fn add(key: Key, d: Duration) {
        let ns = d.as_nanos() as u64;
        let main = MAIN.with(std::cell::Cell::get);
        let mut t = TABLE.lock().unwrap_or_else(|e| e.into_inner());
        let e = t.get_or_insert_with(HashMap::new).entry(key).or_default();
        e[0] += 1;
        e[1] += ns;
        if main {
            e[2] += 1;
            e[3] += ns;
        }
    }

    /// How a key reads in the log.
    pub fn label(k: &Key, presenter: u64) -> String {
        let who = |tid: u64| if tid != 0 && tid == presenter { "the presenting thread".to_string() } else { format!("t{tid}") };
        let mut s = String::from(k.kind);
        if k.fence {
            s.push_str(" for a GPU fence");
        }
        if k.kind == "thread's end" {
            s.push_str(&format!(" of {}", who(k.by)));
        } else {
            match k.source {
                Source::Nobody if k.kind.starts_with("event") || k.kind == "semaphore" || k.kind == "mutex" => s.push_str(", never signalled"),
                Source::Nobody => {}
                Source::Title => s.push_str(&format!(", set by the title on {}", who(k.by))),
                other => s.push_str(&format!(", set by {} on {}", other.name(), who(k.by))),
            }
        }
        if k.timed_out {
            s.push_str(", timed out");
        }
        s
    }

    /// The breakdown per frame of `f` frames (the top entries by time on
    /// the presenting thread, then on all threads); the table starts again.
    pub fn lines(f: f64) -> Vec<String> {
        let Some(t) = TABLE.lock().unwrap_or_else(|e| e.into_inner()).take() else { return Vec::new() };
        let presenter = PRESENTER.load(Relaxed);
        let ms = |ns: u64| ns as f64 / 1e6 / f;
        let mut rows: Vec<(Key, [u64; 4])> = t.into_iter().collect();
        rows.sort_by(|a, b| b.1[3].cmp(&a.1[3]));
        let main: Vec<String> = rows.iter().filter(|r| r.1[2] != 0).take(10).map(|(k, v)| format!("{} {:.2} ms x{:.1}", label(k, presenter), ms(v[3]), v[2] as f64 / f)).collect();
        rows.sort_by(|a, b| b.1[1].cmp(&a.1[1]));
        let all: Vec<String> = rows.iter().take(12).map(|(k, v)| format!("{} {:.2} ms x{:.1}", label(k, presenter), ms(v[1]), v[0] as f64 / f)).collect();
        vec![format!("waits by object, presenting thread: {}", main.join("; ")), format!("waits by object, all threads: {}", all.join("; "))]
    }
}

/// At each present: every `XEL_CALL_TIMES_EVERY` seconds, the table's
/// lines (for the caller to log), else none.
pub fn presented() -> Vec<String> {
    static FRAMES: AtomicU64 = AtomicU64::new(0);
    static SINCE: Mutex<Option<Instant>> = Mutex::new(None);
    static EVERY: OnceLock<u64> = OnceLock::new();
    let every = *EVERY.get_or_init(|| std::env::var("XEL_CALL_TIMES_EVERY").ok().and_then(|v| v.trim().parse().ok()).filter(|&s| s > 0).unwrap_or(5));
    this_thread_presents();
    let frames = FRAMES.fetch_add(1, Relaxed) + 1;
    let mut since = SINCE.lock().unwrap_or_else(|e| e.into_inner());
    let s = since.get_or_insert_with(Instant::now);
    let elapsed = s.elapsed();
    if elapsed < Duration::from_secs(every) {
        return Vec::new();
    }
    *s = Instant::now();
    FRAMES.store(0, Relaxed);
    drop(since);
    report(frames, elapsed)
}

/// The table per frame of `frames` over `elapsed`, as log lines; the
/// counts start again.
pub fn report(frames: u64, elapsed: Duration) -> Vec<String> {
    static TOLD: AtomicBool = AtomicBool::new(false);
    let f = frames.max(1) as f64;
    let n = USED.load(Relaxed);
    let names = NAMES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let mut rows: Vec<(usize, u64, u64, u64, u64)> = (0..n)
        .map(|i| (i, COUNTS.calls[i].swap(0, Relaxed), COUNTS.nanos[i].swap(0, Relaxed), COUNTS.main_calls[i].swap(0, Relaxed), COUNTS.main_nanos[i].swap(0, Relaxed)))
        .filter(|r| r.1 != 0)
        .collect();
    let (outer, outer_main) = (OUTER[0].swap(0, Relaxed), OUTER[1].swap(0, Relaxed));
    let ms = |ns: u64| ns as f64 / 1e6 / f;
    let mut out = vec![format!(
        "call times per frame ({frames} frames, {:.1} ms a frame): the presenting thread in our exports {:.2} ms (all threads {:.2}), {} entries wrapped{}",
        elapsed.as_secs_f64() * 1e3 / f,
        ms(outer_main),
        ms(outer),
        n,
        if TOLD.swap(true, Relaxed) { "" } else { " (ms, calls per frame; nested calls in their callers' time too)" }
    )];
    let row = |r: &(usize, u64, u64, u64, u64), main: bool| {
        let name = names.get(r.0).map_or("?", String::as_str);
        if main { format!("{name} {:.2} ms x{:.0}", ms(r.4), r.3 as f64 / f) } else { format!("{name} {:.2} ms x{:.0}", ms(r.2), r.1 as f64 / f) }
    };
    rows.sort_by(|a, b| b.4.cmp(&a.4));
    let top: Vec<String> = rows.iter().take(15).filter(|r| r.3 != 0).map(|r| row(r, true)).collect();
    out.push(format!("call times, presenting thread: {}", top.join(", ")));
    rows.sort_by(|a, b| b.2.cmp(&a.2));
    let top: Vec<String> = rows.iter().take(15).map(|r| row(r, false)).collect();
    out.push(format!("call times, all threads: {}", top.join(", ")));
    out.extend(waits::lines(f));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A call that returns pops its own frame; calls above it that never
    /// returned (a `longjmp` past them) go with it; an unknown stack
    /// pointer finds nothing.
    #[test]
    fn returns_find_their_call_by_stack_pointer() {
        let t = Instant::now();
        let f = |index, rsp| Frame { index, ret: 0x1000 + index as usize, rsp, began: t };
        let mut s = vec![f(1, 0x9000), f(2, 0x8000), f(3, 0x7000)];
        let (top, outer) = pop(&mut s, 0x7000).unwrap();
        assert_eq!((top.index, outer, s.len()), (3, false, 2));
        // Call 2 abandoned: the return to call 1's stack pointer takes both.
        let (one, outer) = pop(&mut s, 0x9000).unwrap();
        assert_eq!((one.index, one.ret, outer, s.len()), (1, 0x1001, true, 0));
        assert!(pop(&mut s, 0x9000).is_none());
    }

    /// Waits are told by what they waited for and who signalled it, the
    /// presenting thread's apart, per frame.
    #[test]
    fn waits_break_down_by_object_and_signaller() {
        use crate::handles::Source;
        use waits::Key;
        let fence = Key { kind: "event (auto)", fence: true, source: Source::GpuFence, by: 77, timed_out: false };
        let worker = Key { kind: "event (auto)", fence: false, source: Source::Title, by: 4242, timed_out: false };
        let end = Key { kind: "thread's end", fence: false, source: Source::Nobody, by: 99, timed_out: false };
        assert_eq!(waits::label(&fence, 1), "event (auto) for a GPU fence, set by a GPU fence on t77");
        assert_eq!(waits::label(&worker, 4242), "event (auto), set by the title on the presenting thread");
        assert_eq!(waits::label(&end, 1), "thread's end of t99");
        let never = Key { kind: "semaphore", fence: false, source: Source::Nobody, by: 0, timed_out: true };
        assert_eq!(waits::label(&never, 1), "semaphore, never signalled, timed out");
        std::thread::spawn(move || {
            MAIN.with(|m| m.set(true));
            waits::add(fence, Duration::from_millis(30));
            waits::add(fence, Duration::from_millis(10));
        })
        .join()
        .unwrap();
        std::thread::spawn(move || waits::add(worker, Duration::from_millis(8))).join().unwrap();
        let lines = waits::lines(2.0);
        assert_eq!(lines.len(), 2);
        assert!(lines[0].contains("for a GPU fence, set by a GPU fence on t77 20.00 ms x1.0"), "{}", lines[0]);
        assert!(!lines[0].contains("t4242"), "not on the presenting thread: {}", lines[0]);
        assert!(lines[1].contains("on t4242 4.00 ms x0.5"), "{}", lines[1]);
        assert!(waits::lines(1.0).is_empty(), "the table starts again");
    }

    #[test]
    fn calls_that_do_not_return_are_not_wrapped() {
        for n in ["RaiseException", "longjmp", "_setjmp", "SwitchToFiber", "ConvertThreadToFiberEx", "RtlUnwindEx", "ExitThread", "memcpy"] {
            assert!(unwrapped(n), "{n}");
        }
        for n in ["WaitForSingleObject", "Sleep", "ReadFile", "XMemAllocDefault", "QueryPerformanceCounter"] {
            assert!(!unwrapped(n), "{n}");
        }
    }

    extern "win64" fn six(a: u64, b: u64, c: u64, d: u64, e: u64, f: u64) -> u64 {
        a + 10 * b + 100 * c + 1000 * d + 10_000 * e + 100_000 * f
    }

    extern "win64" fn floats(a: f64, b: f32, c: f64, d: f32) -> f64 {
        a * 2.0 + f64::from(b) * 3.0 + c * 5.0 + f64::from(d) * 7.0
    }

    extern "win64" fn nothing(a: u64) -> u64 {
        a
    }

    /// Calls back through another wrapped export: nested calls.
    extern "win64" fn outer_calls(through: extern "win64" fn(u64) -> u64, a: u64) -> u64 {
        through(a) + 1
    }

    fn wrapped<T: Copy>(name: &str, f: usize) -> (T, usize) {
        let at = wrap(name, f);
        assert_ne!(at, f, "wrapped");
        // SAFETY: a thunk for a function of type `T`.
        (unsafe { std::mem::transmute_copy::<usize, T>(&at) }, index_of(name))
    }

    fn index_of(name: &str) -> usize {
        NAMES.lock().unwrap().iter().rposition(|n| n == name).unwrap()
    }

    /// Arguments in registers and on the stack, float and integer results,
    /// nested calls: all as without the thunk, and each call counted.
    #[test]
    fn wrapped_calls_keep_arguments_and_results() {
        let (s, si) = wrapped::<extern "win64" fn(u64, u64, u64, u64, u64, u64) -> u64>("test_six", six as *const () as usize);
        assert_eq!(s(1, 2, 3, 4, 5, 6), 654_321);
        assert_eq!(s(9, 0, 9, 0, 9, 0), 90_909);
        let (fl, _) = wrapped::<extern "win64" fn(f64, f32, f64, f32) -> f64>("test_floats", floats as *const () as usize);
        assert_eq!(fl(1.0, 2.0, 3.0, 4.0), 2.0 + 6.0 + 15.0 + 28.0);
        let (inner, ii) = wrapped::<extern "win64" fn(u64) -> u64>("test_inner", nothing as *const () as usize);
        let (outer, oi) = wrapped::<extern "win64" fn(extern "win64" fn(u64) -> u64, u64) -> u64>("test_outer", outer_calls as *const () as usize);
        assert_eq!(outer(inner, 41), 42);
        assert_eq!(COUNTS.calls[si].load(Relaxed), 2);
        assert_eq!(COUNTS.calls[ii].load(Relaxed), 1);
        assert_eq!(COUNTS.calls[oi].load(Relaxed), 1);
        assert!(COUNTS.nanos[oi].load(Relaxed) >= COUNTS.nanos[ii].load(Relaxed), "the outer call's time holds the inner's");
        STACK.with(|st| assert!(unsafe { (*st.get()).is_empty() }, "every call taken off"));
    }

    /// What a wrapped call costs over a direct one (the benchmark that
    /// decides whether the switch can be on by default): printed; the
    /// bound only catches a thunk gone badly wrong.
    #[test]
    fn wrapped_call_costs() {
        let direct: extern "win64" fn(u64) -> u64 = nothing;
        let (thunk, _) = wrapped::<extern "win64" fn(u64) -> u64>("test_cost", nothing as *const () as usize);
        let n = 2_000_000u64;
        let time = |f: extern "win64" fn(u64) -> u64| {
            let t = Instant::now();
            let mut acc = 0u64;
            for i in 0..n {
                acc = acc.wrapping_add(std::hint::black_box(f)(std::hint::black_box(i)));
            }
            std::hint::black_box(acc);
            t.elapsed().as_nanos() as f64 / n as f64
        };
        let (d, w) = (time(direct), time(thunk));
        eprintln!("XEL_CALL_TIMES: a direct call {d:.1} ns, a wrapped one {w:.1} ns: {:.1} ns more a call", w - d);
        assert!(w - d < 2_000.0, "a wrapped call costs {:.0} ns more", w - d);
    }
}
