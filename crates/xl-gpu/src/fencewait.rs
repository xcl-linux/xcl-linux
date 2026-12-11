//! The title's fence wait (+0x4FB0AD0 in build 1.0.2.1) without its busy
//! loop. After LarpCity `apps/larp/src/hooks.rs` `fence_wait` and
//! `crates/larp-gpu/src/fence.rs` (commits 25234f6, dc60746;
//! larpcity/larp, GPL-3.0-or-later), with a futex in place of
//! `WaitOnAddress`.
//!
//! The title waits for a fence value with `(fence, expected, desc, mode)`:
//! it reads the value at the fence's address (method 0x60) and compares it
//! with `desc.compare(desc.context, observed, expected)`, then spins on
//! `monitorx`/`mwaitx` (mode != 0) or a short sleep (mode 0) until reached.
//! With the default comparison (no context, the title's function at
//! +0x10A330: bit 55 of `observed - expected` clear) the detour reads the
//! value itself: at once, 64 spins, then a futex sleep on the value's low
//! word that [`moved`] (every [`crate::fence::set`]) wakes; a 25 ms timeout
//! bounds a missed wake (a value written without `set`). Anything else (a
//! context, another comparison, a lost device's `u64::MAX`) goes to the
//! title's function as it was.
//!
//! `XEL_FENCE_WAIT_HOOK=0`: not placed (the title spins as before).

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// The title's fence wait.
const WAIT_RVA: usize = 0x4FB_0AD0;
/// Eight pushes and `sub rsp, 58h`: whole instructions, none relative.
const WAIT_ENTRY: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x58];
/// The title's default comparison (`sub rcx, rdx ; bt rcx, 37h ; setae al ; ret`).
const DEFAULT_COMPARE_RVA: usize = 0x10_A330;
/// Spins before sleeping.
const SPINS: u32 = 64;
/// The futex sleep's bound: [`moved`] wakes at once, so this only bounds a
/// missed wake; 25 ms avoids a 1 ms timer wake-up on every GPU-bound frame
/// (LarpCity dc60746).
pub(crate) const TIMEOUT_MS: u32 = 25;

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static DEFAULT_COMPARE: AtomicUsize = AtomicUsize::new(0);
static HOOKED: AtomicBool = AtomicBool::new(false);
/// Threads in (or about to enter) a futex sleep on a fence value.
static SLEEPERS: AtomicU32 = AtomicU32::new(0);

/// How waits ended: at once, after spins, woken, after a timeout, by the
/// title's function.
const FAST: usize = 0;
const SPUN: usize = 1;
const WOKEN: usize = 2;
const TIMED: usize = 3;
const FALLBACK: usize = 4;
const TIMEOUTS: usize = 5;
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// `XEL_FENCE_WAIT_HOOK=0`: the title's wait as it is (on by default).
fn wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_FENCE_WAIT_HOOK").map_or(true, |v| v.trim() != "0"))
}

/// The title's comparison: `observed` is at or past `expected` (it wraps).
fn reached(observed: u64, expected: u64) -> bool {
    observed.wrapping_sub(expected) & 0x0080_0000_0000_0000 == 0
}

/// A fence's value moved (from [`crate::fence::set`]): wakes the threads
/// sleeping on one, if any.
pub(crate) fn moved(value: &AtomicU64) {
    // Against the sleeper's count-then-check: the store before, the count
    // after (a sleeper counted later sees the new value in the kernel).
    std::sync::atomic::fence(Ordering::SeqCst);
    if SLEEPERS.load(Ordering::Relaxed) != 0 {
        xl_nt::k32::sync::futex_wake(low_word(value), i32::MAX);
    }
}

/// The value's low 32 bits (little-endian), the futex word.
fn low_word(value: &AtomicU64) -> &AtomicU32 {
    // SAFETY: the first four bytes of an aligned, live 8-byte atomic.
    unsafe { &*(value as *const AtomicU64).cast::<AtomicU32>() }
}

/// How [`wait_for`] ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ended {
    Fast,
    Spun,
    /// After a sleep that was woken (or found the value already moved).
    Woken,
    /// After a sleep that timed out.
    Timed,
    /// The value is `u64::MAX` (a lost device): the title's to handle.
    Lost,
}

/// Waits until `value` reaches `expected`, sleeping at most `timeout_ms`
/// at a time; each timed-out sleep is counted in `timeouts`.
fn wait_for(value: &AtomicU64, expected: u64, timeout_ms: u32, timeouts: &AtomicU32) -> Ended {
    let mut observed = value.load(Ordering::Acquire);
    if observed == u64::MAX {
        return Ended::Lost;
    }
    if reached(observed, expected) {
        return Ended::Fast;
    }
    for _ in 0..SPINS {
        std::hint::spin_loop();
        observed = value.load(Ordering::Acquire);
        if observed == u64::MAX {
            return Ended::Lost;
        }
        if reached(observed, expected) {
            return Ended::Spun;
        }
    }
    loop {
        SLEEPERS.fetch_add(1, Ordering::SeqCst);
        // Sleeps only while the low word is still what was observed.
        let woken = xl_nt::k32::sync::futex_wait(low_word(value), observed as u32, timeout_ms);
        SLEEPERS.fetch_sub(1, Ordering::Relaxed);
        if !woken {
            timeouts.fetch_add(1, Ordering::Relaxed);
        }
        observed = value.load(Ordering::Acquire);
        if observed == u64::MAX {
            return Ended::Lost;
        }
        if reached(observed, expected) {
            return if woken { Ended::Woken } else { Ended::Timed };
        }
    }
}

/// The title's fence descriptor: a context and a comparison.
#[repr(C)]
struct Desc {
    context: usize,
    compare: usize,
}

type Wait = extern "win64" fn(*const c_void, u64, *const Desc, u64);

/// The detour: `fence_wait(fence, expected, desc, mode)`.
extern "win64" fn fence_wait(obj: *const c_void, expected: u64, desc: *const Desc, mode: u64) {
    let fallback = || {
        COUNTS[FALLBACK].fetch_add(1, Ordering::Relaxed);
        // SAFETY: the function as it was, four arguments (`mode` passed whole).
        let original: Wait = unsafe { std::mem::transmute(ORIGINAL.load(Ordering::Acquire)) };
        original(obj, expected, desc, mode);
    };
    if obj.is_null() || desc.is_null() {
        return fallback();
    }
    // SAFETY: the title's live descriptor for this call.
    let d = unsafe { &*desc };
    if d.context != 0 || d.compare != DEFAULT_COMPARE.load(Ordering::Relaxed) {
        return fallback();
    }
    // SAFETY: a live fence: its address method is at 0x60 (as the title calls it).
    let addr = unsafe {
        let table = *obj.cast::<*const usize>();
        let address: extern "win64" fn(*const c_void) -> u64 = std::mem::transmute(*table.add(0x60 / 8));
        address(obj)
    };
    if addr == 0 || addr & 7 != 0 {
        return fallback();
    }
    // SAFETY: the fence's aligned value, alive while the title waits on it.
    let value = unsafe { &*(addr as *const AtomicU64) };
    let timeouts = AtomicU32::new(0);
    let ended = wait_for(value, expected, TIMEOUT_MS, &timeouts);
    COUNTS[TIMEOUTS].fetch_add(u64::from(timeouts.load(Ordering::Relaxed)), Ordering::Relaxed);
    let which = match ended {
        Ended::Lost => return fallback(),
        Ended::Fast => FAST,
        Ended::Spun => SPUN,
        Ended::Woken => WOKEN,
        Ended::Timed => TIMED,
    };
    let n = COUNTS[which].fetch_add(1, Ordering::Relaxed) + 1;
    if which >= WOKEN && (n == 1 || n.is_power_of_two() && n >= 64 || n % 4096 == 0) {
        let c: Vec<u64> = COUNTS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        tracing::info!(fast = c[FAST], spun = c[SPUN], woken = c[WOKEN], timed = c[TIMED], fallbacks = c[FALLBACK], timeouts = c[TIMEOUTS], "title fence waits");
    }
}

/// Asks for the title's fence wait to be detoured when it is loaded
/// (before `xl_nt::run`); nothing with `XEL_FENCE_WAIT_HOOK=0`.
pub fn install() {
    use xl_nt::detour::{HookGroup, Kind, TitleHook};
    if !wanted() {
        eprintln!("xel-linux: XEL_FENCE_WAIT_HOOK=0: the title spins on its fences");
        return;
    }
    xl_nt::detour::register(HookGroup {
        what: "fence waits sleep",
        hooks: vec![TitleHook {
            name: "fence_wait",
            rva: WAIT_RVA,
            entry: WAIT_ENTRY,
            rip_relative: &[],
            kind: Kind::Detour,
            hook: fence_wait as *const () as usize,
            original: &ORIGINAL,
        }],
        before: Some(|base| DEFAULT_COMPARE.store(base + DEFAULT_COMPARE_RVA, Ordering::Relaxed)),
        placed: &HOOKED,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{HRESULT, S_OK, This, slot};
    use std::time::{Duration, Instant};

    fn new_fence(initial: u64) -> This {
        let mut f = std::ptr::null();
        assert_eq!(crate::fence::create(std::ptr::null(), initial, 0, &crate::fence::FENCE_IIDS[0], &mut f), S_OK);
        f
    }

    fn value_of<'a>(f: This) -> &'a AtomicU64 {
        let at = slot::<extern "win64" fn(This) -> u64>(f, 0x60)(f);
        // SAFETY: the fence's value, alive until released.
        unsafe { &*(at as *const AtomicU64) }
    }

    fn release(f: This) {
        assert_eq!(slot::<extern "win64" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    /// Until `done`, for at most 10 s.
    fn until(done: impl Fn() -> bool) {
        let end = Instant::now() + Duration::from_secs(10);
        while !done() {
            assert!(Instant::now() < end, "not within 10 s");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn the_titles_wrapping_comparison() {
        assert!(reached(42, 42));
        assert!(reached(43, 42));
        assert!(!reached(41, 42));
        assert!(reached(1, u64::MAX - 1));
        assert!(!reached(0x0080_0000_0000_0000, 0));
        const { assert!(TIMEOUT_MS >= 16 && TIMEOUT_MS <= 100) };
    }

    /// A sleeper is woken by the fence's signal, not by its timeout.
    #[test]
    fn a_waiter_wakes_when_the_fence_is_signalled() {
        let f = new_fence(1);
        let value: &'static AtomicU64 = value_of(f);
        let timeouts: &'static AtomicU32 = Box::leak(Box::new(AtomicU32::new(0)));
        assert_eq!(wait_for(value, 1, TIMEOUT_MS, timeouts), Ended::Fast);
        // A timeout far longer than the test: only the wake ends the sleep.
        let tid: &'static AtomicU32 = Box::leak(Box::new(AtomicU32::new(0)));
        let waiter = std::thread::spawn(move || {
            // SAFETY: gettid(2).
            tid.store(unsafe { libc::gettid() } as u32, Ordering::SeqCst);
            wait_for(value, 5, 60_000, timeouts)
        });
        // Asleep: its state is S (it spins running, then sleeps only in the futex).
        until(|| {
            let t = tid.load(Ordering::SeqCst);
            t != 0 && std::fs::read_to_string(format!("/proc/self/task/{t}/stat")).is_ok_and(|s| s.rsplit_once(')').is_some_and(|(_, rest)| rest.trim_start().starts_with('S')))
        });
        let began = Instant::now();
        let signal = slot::<extern "win64" fn(This, u64) -> HRESULT>(f, 0x50);
        assert_eq!(signal(f, 5), S_OK);
        assert_eq!(waiter.join().unwrap(), Ended::Woken);
        assert!(began.elapsed() < Duration::from_secs(30));
        assert_eq!(timeouts.load(Ordering::Relaxed), 0);
        release(f);
    }

    /// Sleeps that time out go on waiting; a value written without a wake
    /// (as by the GPU) is seen at the next look.
    #[test]
    fn a_missed_wake_is_bounded_by_the_timeout() {
        let value: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(10)));
        let timeouts: &'static AtomicU32 = Box::leak(Box::new(AtomicU32::new(0)));
        let waiter = std::thread::spawn(move || wait_for(value, 12, 5, timeouts));
        // Two sleeps timed out and it still waits.
        until(|| timeouts.load(Ordering::Relaxed) >= 2);
        assert!(!waiter.is_finished());
        value.store(11, Ordering::Release);
        let seen = timeouts.load(Ordering::Relaxed);
        until(|| timeouts.load(Ordering::Relaxed) >= seen + 2);
        assert!(!waiter.is_finished(), "11 is not 12");
        value.store(12, Ordering::Release);
        // Timed out, or its next sleep found the value moved.
        let ended = waiter.join().unwrap();
        assert!(matches!(ended, Ended::Timed | Ended::Woken), "{ended:?}");
        // Through the wrap: u64::MAX - 1 is before 1, 0 is too, 1 is reached.
        let value: &'static AtomicU64 = Box::leak(Box::new(AtomicU64::new(u64::MAX - 1)));
        let t: &'static AtomicU32 = Box::leak(Box::new(AtomicU32::new(0)));
        let w = std::thread::spawn(move || wait_for(value, 1, 5, t));
        until(|| t.load(Ordering::Relaxed) >= 2);
        value.store(0, Ordering::Release);
        moved(value);
        let seen = t.load(Ordering::Relaxed);
        until(|| t.load(Ordering::Relaxed) >= seen + 2);
        assert!(!w.is_finished());
        value.store(1, Ordering::Release);
        moved(value);
        until(|| w.is_finished());
        assert!(matches!(w.join().unwrap(), Ended::Timed | Ended::Woken));
        // A lost device is the title's.
        value.store(u64::MAX, Ordering::Release);
        assert_eq!(wait_for(value, 3, 5, timeouts), Ended::Lost);
    }

    static CALLED: AtomicU64 = AtomicU64::new(0);
    extern "win64" fn title_wait(_: *const c_void, expected: u64, _: *const Desc, mode: u64) {
        CALLED.store(expected << 8 | (mode & 0xff), Ordering::SeqCst);
    }

    /// The detour placed over a function of ours with the title's entry:
    /// our fences with the default comparison are waited on here, other
    /// descriptors go to the function as it was.
    #[test]
    fn the_hook_waits_on_fences_and_leaves_other_descriptors_to_the_title() {
        let len = 0x1000usize;
        // SAFETY: a fresh private mapping.
        let image = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) } as usize;
        assert_ne!(image, libc::MAP_FAILED as usize);
        // The entry, then: add rsp, 58h ; eight pops ; mov rax, imm64 ; jmp rax
        // (to `title_wait`, registers as the caller left them).
        let mut code = WAIT_ENTRY.to_vec();
        code.extend([0x48, 0x83, 0xc4, 0x58, 0x5b, 0x5d, 0x5f, 0x5e, 0x41, 0x5c, 0x41, 0x5d, 0x41, 0x5e, 0x41, 0x5f]);
        code.extend([0x48, 0xb8]);
        code.extend((title_wait as *const () as u64).to_le_bytes());
        code.extend([0xff, 0xe0]);
        let at = 0x100usize;
        // SAFETY: our mapping.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), (image + at) as *mut u8, code.len()) };
        static T_HOOKED: AtomicBool = AtomicBool::new(false);
        let group = xl_nt::detour::HookGroup {
            what: "test",
            hooks: vec![xl_nt::detour::TitleHook { name: "fence_wait", rva: at, entry: WAIT_ENTRY, rip_relative: &[], kind: xl_nt::detour::Kind::Detour, hook: fence_wait as *const () as usize, original: &ORIGINAL }],
            before: Some(|_| {}),
            placed: &T_HOOKED,
        };
        // SAFETY: our image, nothing runs in it.
        assert_eq!(unsafe { xl_nt::detour::place_group(image, len, &group) }, xl_nt::detour::Placed::All);
        let compare = 0x1234_5000usize;
        DEFAULT_COMPARE.store(compare, Ordering::Relaxed);
        // SAFETY: the "function" above, through its hook.
        let call: Wait = unsafe { std::mem::transmute(image + at) };
        let f = new_fence(7);
        let ours = Desc { context: 0, compare };
        call(f.cast(), 7, &ours, 1);
        assert_eq!(CALLED.load(Ordering::SeqCst), 0, "reached: answered here");
        // Not reached yet: a signal from another thread ends it.
        let fp = f as usize;
        let signaller = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            let f = fp as This;
            slot::<extern "win64" fn(This, u64) -> HRESULT>(f, 0x50)(f, 9);
        });
        call(f.cast(), 9, &ours, 0);
        signaller.join().unwrap();
        assert_eq!(CALLED.load(Ordering::SeqCst), 0);
        // A context, or another comparison: the title's.
        call(f.cast(), 3, &Desc { context: 1, compare }, 1);
        assert_eq!(CALLED.swap(0, Ordering::SeqCst), 3 << 8 | 1);
        call(f.cast(), 4, &Desc { context: 0, compare: compare + 16 }, 0x7700);
        assert_eq!(CALLED.swap(0, Ordering::SeqCst), 4 << 8);
        // A lost device: the title's.
        value_of(f).store(u64::MAX, Ordering::Release);
        call(f.cast(), 5, &ours, 2);
        assert_eq!(CALLED.swap(0, Ordering::SeqCst), 5 << 8 | 2);
        release(f);
    }
}
