//! Synchronisation: critical sections, SRW locks and condition variables
//! on futexes in the title's own structures; `WaitOnAddress` on hashed
//! buckets (a waker takes the bucket lock, so no wake is lost between the
//! compare and the sleep); events, mutexes and semaphores behind handles.

#![allow(non_snake_case)]

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::handles::{self, Object, Source, WaitObj, Waitable, INFINITE, WAIT_FAILED, WAIT_TIMEOUT};
use crate::teb::set_last_error;

const ERROR_TIMEOUT: u32 = 1460;

// --- Futexes -------------------------------------------------------------------

/// Sleeps while `*word == expected` (or until `ms` pass): false on timeout.
pub fn futex_wait(word: &AtomicU32, expected: u32, ms: u32) -> bool {
    let ts;
    let tp = if ms == INFINITE {
        std::ptr::null()
    } else {
        ts = libc::timespec { tv_sec: (ms / 1000) as i64, tv_nsec: (ms % 1000) as i64 * 1_000_000 };
        &ts as *const libc::timespec
    };
    // SAFETY: futex(2) on a live word.
    let r = unsafe {
        libc::syscall(libc::SYS_futex, word as *const AtomicU32, libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG, expected, tp)
    };
    !(r != 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ETIMEDOUT))
}

pub fn futex_wake(word: &AtomicU32, n: i32) {
    // SAFETY: futex(2).
    unsafe { libc::syscall(libc::SYS_futex, word as *const AtomicU32, libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG, n) };
}

/// # Safety
/// `p` must point at a live, 4-aligned word of the title's.
unsafe fn word<'a>(p: usize) -> &'a AtomicU32 {
    // SAFETY: by the caller.
    unsafe { &*(p as *const AtomicU32) }
}

fn me() -> usize {
    crate::thread::current_tid() as usize
}

// --- Critical sections -----------------------------------------------------------
//
// `RTL_CRITICAL_SECTION` (40 bytes): DebugInfo +0, LockCount +8 (our futex:
// 0 free, 1 held, 2 held and contended), RecursionCount +12, OwningThread
// +16, LockSemaphore +24, SpinCount +32.

const CS_LOCK: usize = 8;
const CS_RECURSION: usize = 12;
const CS_OWNER: usize = 16;
const CS_SPIN: usize = 32;

fn cs_init(cs: usize, spin: u32) {
    // SAFETY: the title's structure.
    unsafe {
        std::ptr::write_bytes(cs as *mut u8, 0, 40);
        *((cs + CS_SPIN) as *mut usize) = spin as usize;
    }
}

pub extern "win64" fn InitializeCriticalSection(cs: usize) {
    cs_init(cs, 0)
}

pub extern "win64" fn InitializeCriticalSectionAndSpinCount(cs: usize, spin: u32) -> u32 {
    cs_init(cs, spin);
    1
}

pub extern "win64" fn InitializeCriticalSectionEx(cs: usize, spin: u32, _flags: u32) -> u32 {
    cs_init(cs, spin);
    1
}

pub extern "win64" fn DeleteCriticalSection(_cs: usize) {}

fn cs_owner(cs: usize) -> &'static AtomicUsize {
    // SAFETY: the title's structure.
    unsafe { &*((cs + CS_OWNER) as *const AtomicUsize) }
}

fn cs_recursion(cs: usize) -> *mut i32 {
    (cs + CS_RECURSION) as *mut i32
}

pub extern "win64" fn TryEnterCriticalSection(cs: usize) -> u32 {
    let tid = me();
    if cs_owner(cs).load(Ordering::Relaxed) == tid {
        // SAFETY: we own it.
        unsafe { *cs_recursion(cs) += 1 };
        return 1;
    }
    // SAFETY: the title's structure.
    let w = unsafe { word(cs + CS_LOCK) };
    if w.compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed).is_ok() {
        cs_owner(cs).store(tid, Ordering::Relaxed);
        // SAFETY: we own it.
        unsafe { *cs_recursion(cs) = 1 };
        return 1;
    }
    0
}

pub extern "win64" fn EnterCriticalSection(cs: usize) {
    let tid = me();
    if cs_owner(cs).load(Ordering::Relaxed) == tid {
        // SAFETY: we own it.
        unsafe { *cs_recursion(cs) += 1 };
        return;
    }
    // SAFETY: the title's structure.
    let w = unsafe { word(cs + CS_LOCK) };
    if w.compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed).is_err() {
        // SAFETY: the title's structure.
        let spin = unsafe { *((cs + CS_SPIN) as *const usize) } & 0xffff;
        let mut got = false;
        for _ in 0..spin.min(4000) {
            std::hint::spin_loop();
            if w.load(Ordering::Relaxed) == 0 && w.compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed).is_ok() {
                got = true;
                break;
            }
        }
        if !got {
            while w.swap(2, Ordering::Acquire) != 0 {
                futex_wait(w, 2, INFINITE);
            }
        }
    }
    cs_owner(cs).store(tid, Ordering::Relaxed);
    // SAFETY: we own it.
    unsafe { *cs_recursion(cs) = 1 };
}

pub extern "win64" fn LeaveCriticalSection(cs: usize) {
    // SAFETY: we own it.
    unsafe {
        *cs_recursion(cs) -= 1;
        if *cs_recursion(cs) > 0 {
            return;
        }
    }
    cs_owner(cs).store(0, Ordering::Relaxed);
    // SAFETY: the title's structure.
    let w = unsafe { word(cs + CS_LOCK) };
    if w.swap(0, Ordering::Release) == 2 {
        futex_wake(w, 1);
    }
}

// --- SRW locks -----------------------------------------------------------------
//
// One word: bit 31 a writer, bit 30 waiters, the rest the reader count.

const SRW_WRITER: u32 = 1 << 31;
const SRW_WAITERS: u32 = 1 << 30;
const SRW_READERS: u32 = SRW_WAITERS - 1;

pub extern "win64" fn InitializeSRWLock(l: *mut usize) {
    // SAFETY: the title's lock.
    unsafe { *l = 0 };
}

pub extern "win64" fn TryAcquireSRWLockExclusive(l: usize) -> u8 {
    // SAFETY: the title's lock.
    let w = unsafe { word(l) };
    u8::from(w.compare_exchange(0, SRW_WRITER, Ordering::Acquire, Ordering::Relaxed).is_ok())
}

pub extern "win64" fn AcquireSRWLockExclusive(l: usize) {
    // SAFETY: the title's lock.
    let w = unsafe { word(l) };
    let mut spins = 0;
    loop {
        let v = w.load(Ordering::Relaxed);
        if v & !SRW_WAITERS == 0 {
            if w.compare_exchange_weak(v, SRW_WRITER | (v & SRW_WAITERS), Ordering::Acquire, Ordering::Relaxed).is_ok() {
                return;
            }
            continue;
        }
        if spins < 100 {
            spins += 1;
            std::hint::spin_loop();
            continue;
        }
        if v & SRW_WAITERS == 0 && w.compare_exchange_weak(v, v | SRW_WAITERS, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            continue;
        }
        futex_wait(w, v | SRW_WAITERS, INFINITE);
    }
}

pub extern "win64" fn TryAcquireSRWLockShared(l: usize) -> u8 {
    // SAFETY: the title's lock.
    let w = unsafe { word(l) };
    let v = w.load(Ordering::Relaxed);
    u8::from(v & SRW_WRITER == 0 && w.compare_exchange(v, v + 1, Ordering::Acquire, Ordering::Relaxed).is_ok())
}

pub extern "win64" fn AcquireSRWLockShared(l: usize) {
    // SAFETY: the title's lock.
    let w = unsafe { word(l) };
    let mut spins = 0;
    loop {
        let v = w.load(Ordering::Relaxed);
        // Writers that wait get in first: readers do not join while any wait.
        if v & (SRW_WRITER | SRW_WAITERS) == 0 {
            if w.compare_exchange_weak(v, v + 1, Ordering::Acquire, Ordering::Relaxed).is_ok() {
                return;
            }
            continue;
        }
        if spins < 100 {
            spins += 1;
            std::hint::spin_loop();
            continue;
        }
        if v & SRW_WAITERS == 0 && w.compare_exchange_weak(v, v | SRW_WAITERS, Ordering::Relaxed, Ordering::Relaxed).is_err() {
            continue;
        }
        futex_wait(w, v | SRW_WAITERS, INFINITE);
    }
}

pub extern "win64" fn ReleaseSRWLockExclusive(l: usize) {
    // SAFETY: the title's lock.
    let w = unsafe { word(l) };
    if w.swap(0, Ordering::Release) & SRW_WAITERS != 0 {
        futex_wake(w, i32::MAX);
    }
}

pub extern "win64" fn ReleaseSRWLockShared(l: usize) {
    // SAFETY: the title's lock.
    let w = unsafe { word(l) };
    let mut v = w.load(Ordering::Relaxed);
    loop {
        let readers = (v & SRW_READERS) - 1;
        let next = if readers == 0 { 0 } else { (v & SRW_WAITERS) | readers };
        match w.compare_exchange_weak(v, next, Ordering::Release, Ordering::Relaxed) {
            Ok(_) => {
                if readers == 0 && v & SRW_WAITERS != 0 {
                    futex_wake(w, i32::MAX);
                }
                return;
            }
            Err(now) => v = now,
        }
    }
}

// --- Condition variables -------------------------------------------------------
//
// One word: a sequence number, bumped by every wake.

pub extern "win64" fn InitializeConditionVariable(cv: *mut usize) {
    // SAFETY: the title's variable.
    unsafe { *cv = 0 };
}

fn cv_sleep(cv: usize, ms: u32, release: impl FnOnce(), reacquire: impl FnOnce()) -> u32 {
    // SAFETY: the title's variable.
    let w = unsafe { word(cv) };
    let seq = w.load(Ordering::Acquire);
    release();
    let woke = futex_wait(w, seq, ms);
    reacquire();
    if woke {
        1
    } else {
        set_last_error(ERROR_TIMEOUT);
        0
    }
}

pub extern "win64" fn SleepConditionVariableCS(cv: usize, cs: usize, ms: u32) -> u32 {
    // The critical section may be held recursively; release it fully.
    // SAFETY: we own it.
    let depth = unsafe { *cs_recursion(cs) };
    cv_sleep(
        cv,
        ms,
        || {
            // SAFETY: we own it.
            unsafe { *cs_recursion(cs) = 1 };
            LeaveCriticalSection(cs)
        },
        || {
            EnterCriticalSection(cs);
            // SAFETY: we own it again.
            unsafe { *cs_recursion(cs) = depth };
        },
    )
}

pub extern "win64" fn SleepConditionVariableSRW(cv: usize, l: usize, ms: u32, flags: u32) -> u32 {
    let shared = flags & 1 != 0;
    cv_sleep(
        cv,
        ms,
        || if shared { ReleaseSRWLockShared(l) } else { ReleaseSRWLockExclusive(l) },
        || if shared { AcquireSRWLockShared(l) } else { AcquireSRWLockExclusive(l) },
    )
}

pub extern "win64" fn WakeConditionVariable(cv: usize) {
    // SAFETY: the title's variable.
    let w = unsafe { word(cv) };
    w.fetch_add(1, Ordering::Release);
    futex_wake(w, 1);
}

pub extern "win64" fn WakeAllConditionVariable(cv: usize) {
    // SAFETY: the title's variable.
    let w = unsafe { word(cv) };
    w.fetch_add(1, Ordering::Release);
    futex_wake(w, i32::MAX);
}

// --- WaitOnAddress ---------------------------------------------------------------

struct Bucket {
    generation: Mutex<u64>,
    cv: Condvar,
}

const BUCKETS: usize = 256;
static WAIT_BUCKETS: [Bucket; BUCKETS] = [const { Bucket { generation: Mutex::new(0), cv: Condvar::new() } }; BUCKETS];

fn bucket(addr: usize) -> &'static Bucket {
    &WAIT_BUCKETS[(addr >> 3).wrapping_mul(0x9E37_79B9) % BUCKETS]
}

/// # Safety
/// Both pointers must hold `size` readable bytes.
unsafe fn same(a: usize, b: usize, size: usize) -> bool {
    // SAFETY: by the caller; volatile, as the title writes it from elsewhere.
    unsafe {
        match size {
            1 => std::ptr::read_volatile(a as *const u8) == *(b as *const u8),
            2 => std::ptr::read_volatile(a as *const u16) == *(b as *const u16),
            4 => std::ptr::read_volatile(a as *const u32) == *(b as *const u32),
            _ => std::ptr::read_volatile(a as *const u64) == *(b as *const u64),
        }
    }
}

pub extern "win64" fn WaitOnAddress(addr: usize, compare: usize, size: usize, ms: u32) -> u32 {
    let b = bucket(addr);
    let deadline = (ms != INFINITE).then(|| Instant::now() + Duration::from_millis(ms as u64));
    let mut g = b.generation.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: the title's words.
    if !unsafe { same(addr, compare, size) } {
        return 1;
    }
    let start = *g;
    while *g == start {
        match deadline {
            None => g = b.cv.wait(g).unwrap_or_else(|e| e.into_inner()),
            Some(d) => {
                let now = Instant::now();
                if now >= d {
                    set_last_error(ERROR_TIMEOUT);
                    return 0;
                }
                g = b.cv.wait_timeout(g, d - now).unwrap_or_else(|e| e.into_inner()).0;
            }
        }
    }
    1
}

pub extern "win64" fn WakeByAddressAll(addr: usize) {
    let b = bucket(addr);
    *b.generation.lock().unwrap_or_else(|e| e.into_inner()) += 1;
    b.cv.notify_all();
}

/// Wakes every waiter of the bucket: a spurious wake is allowed by the API,
/// a lost one is not.
pub extern "win64" fn WakeByAddressSingle(addr: usize) {
    WakeByAddressAll(addr)
}

// --- Init once -----------------------------------------------------------------
//
// One word: low two bits 0 new, 1 running, 2 done; the rest the context.

const ONCE_RUNNING: usize = 1;
const ONCE_DONE: usize = 2;

fn once_word(once: usize) -> &'static AtomicUsize {
    // SAFETY: the title's `INIT_ONCE`.
    unsafe { &*(once as *const AtomicUsize) }
}

fn once_wait(once: usize) -> usize {
    let w = once_word(once);
    loop {
        let v = w.load(Ordering::Acquire);
        if v & 3 != ONCE_RUNNING {
            return v;
        }
        // SAFETY: the low half of the title's word.
        futex_wait(unsafe { word(once) }, v as u32, INFINITE);
    }
}

fn once_set(once: usize, v: usize) {
    once_word(once).store(v, Ordering::Release);
    // SAFETY: as above.
    futex_wake(unsafe { word(once) }, i32::MAX);
}

pub extern "win64" fn InitOnceBeginInitialize(once: usize, flags: u32, pending: *mut u32, ctx: *mut usize) -> u32 {
    let w = once_word(once);
    loop {
        let v = w.load(Ordering::Acquire);
        if v & 3 == ONCE_DONE {
            // SAFETY: the caller's out parameters.
            unsafe {
                *pending = 0;
                if !ctx.is_null() {
                    *ctx = v & !3;
                }
            }
            return 1;
        }
        if flags & 1 != 0 {
            set_last_error(31);
            return 0;
        }
        if v & 3 == 0 && w.compare_exchange(v, ONCE_RUNNING, Ordering::Acquire, Ordering::Relaxed).is_ok() {
            // SAFETY: as above.
            unsafe { *pending = 1 };
            return 1;
        }
        once_wait(once);
    }
}

pub extern "win64" fn InitOnceComplete(once: usize, flags: u32, ctx: usize) -> u32 {
    once_set(once, if flags & 4 != 0 { 0 } else { (ctx & !3) | ONCE_DONE });
    1
}

pub extern "win64" fn InitOnceExecuteOnce(once: usize, f: usize, param: usize, ctx: *mut usize) -> u32 {
    let mut pending = 0u32;
    let mut c = 0usize;
    if InitOnceBeginInitialize(once, 0, &mut pending, &mut c) == 0 {
        return 0;
    }
    if pending == 0 {
        if !ctx.is_null() {
            // SAFETY: the caller's out parameter.
            unsafe { *ctx = c };
        }
        return 1;
    }
    let mut made = 0usize;
    // SAFETY: `PINIT_ONCE_FN`.
    let func: extern "win64" fn(usize, usize, *mut usize) -> u32 = unsafe { std::mem::transmute(f) };
    let ok = func(once, param, &mut made);
    InitOnceComplete(once, if ok != 0 { 0 } else { 4 }, made);
    if ok != 0 && !ctx.is_null() {
        // SAFETY: as above.
        unsafe { *ctx = made & !3 };
    }
    ok
}

// --- Interlocked singly linked lists ---------------------------------------------
//
// `SLIST_HEADER`, 16 bytes: we keep the depth in the first word and the top
// entry in the second, under one lock.

static SLIST: Mutex<()> = Mutex::new(());

pub extern "win64" fn InitializeSListHead(h: *mut [usize; 2]) {
    // SAFETY: the title's header.
    unsafe { *h = [0, 0] };
}

pub extern "win64" fn InterlockedPushEntrySList(h: *mut [usize; 2], e: *mut usize) -> usize {
    let _g = SLIST.lock().unwrap();
    // SAFETY: the title's header and entry.
    unsafe {
        let old = (*h)[1];
        *e = old;
        (*h)[1] = e as usize;
        (*h)[0] += 1;
        old
    }
}

pub extern "win64" fn InterlockedPopEntrySList(h: *mut [usize; 2]) -> usize {
    let _g = SLIST.lock().unwrap();
    // SAFETY: the title's header and entries.
    unsafe {
        let top = (*h)[1];
        if top != 0 {
            (*h)[1] = *(top as *const usize);
            (*h)[0] -= 1;
        }
        top
    }
}

pub extern "win64" fn InterlockedFlushSList(h: *mut [usize; 2]) -> usize {
    let _g = SLIST.lock().unwrap();
    // SAFETY: the title's header.
    unsafe {
        let top = (*h)[1];
        *h = [0, 0];
        top
    }
}

pub extern "win64" fn QueryDepthSList(h: *const [usize; 2]) -> u16 {
    // SAFETY: the title's header.
    unsafe { (*h)[0] as u16 }
}

// --- Events, mutexes, semaphores ---------------------------------------------------

fn new_waitable(k: Waitable) -> usize {
    let w = WaitObj::new(k);
    handles::dump::made(&w);
    handles::insert(Object::Wait(w))
}

pub extern "win64" fn CreateEventW(_sa: usize, manual: u32, initial: u32, _name: usize) -> usize {
    new_waitable(Waitable::Event { manual: manual != 0, set: initial != 0 })
}

pub extern "win64" fn CreateEventA(sa: usize, manual: u32, initial: u32, name: usize) -> usize {
    CreateEventW(sa, manual, initial, name)
}

pub extern "win64" fn CreateEventExW(_sa: usize, _name: usize, flags: u32, _access: u32) -> usize {
    new_waitable(Waitable::Event { manual: flags & 1 != 0, set: flags & 2 != 0 })
}

fn with_waitable<R>(h: usize, f: impl FnOnce(&mut Waitable) -> Option<R>) -> Option<R> {
    let w = handles::waitable(h)?;
    let r = {
        let _g = handles::lock();
        // SAFETY: dispatcher lock held.
        f(unsafe { w.kind() })
    };
    handles::notify();
    r
}

/// [`with_waitable`] for a change that can wake a waiter (an event set, a
/// semaphore or mutex released): `XEL_WAIT_DUMP` remembers who did it.
fn signal_waitable<R>(h: usize, f: impl FnOnce(&mut Waitable) -> Option<R>) -> Option<R> {
    let r = with_waitable(h, f);
    if r.is_some() && handles::dump::on() {
        if let Some(w) = handles::waitable(h) {
            handles::dump::signalled(&w);
        }
    }
    if r.is_some() && crate::calltimes::on() {
        if let Some(w) = handles::waitable(h) {
            let who = SIGNALLING_AS.with(std::cell::Cell::get);
            w.signalled_by.store(handles::pack_signaller(who, crate::thread::current_tid()), Ordering::Relaxed);
        }
    }
    r
}

thread_local! {
    /// Who this thread signals as ([`signalling_as`]); the title by default.
    static SIGNALLING_AS: std::cell::Cell<Source> = const { std::cell::Cell::new(Source::Title) };
}

/// Runs `f` with the signals it makes counted as `who`'s
/// (`XEL_CALL_TIMES=1`'s breakdown of waits), unless an outer call named
/// someone already (a GPU fence's completion setting the fence's events).
pub fn signalling_as<R>(who: Source, f: impl FnOnce() -> R) -> R {
    if !crate::calltimes::on() {
        return f();
    }
    let before = SIGNALLING_AS.with(|c| {
        let b = c.get();
        if b == Source::Title {
            c.set(who);
        }
        b
    });
    let r = f();
    SIGNALLING_AS.with(|c| c.set(before));
    r
}

/// `XEL_CALL_TIMES=1`: event `h` is one the title asked a GPU fence to set.
pub fn note_fence_event(h: usize) {
    if crate::calltimes::on()
        && let Some(w) = handles::waitable(h)
    {
        w.fence_event.store(true, Ordering::Relaxed);
    }
}

pub extern "win64" fn SetEvent(h: usize) -> u32 {
    let r = signal_waitable(h, |k| match k {
        Waitable::Event { set, .. } => {
            *set = true;
            Some(())
        }
        _ => None,
    });
    if r.is_none() {
        set_last_error(6);
    }
    u32::from(r.is_some())
}

pub extern "win64" fn ResetEvent(h: usize) -> u32 {
    let r = with_waitable(h, |k| match k {
        Waitable::Event { set, .. } => {
            *set = false;
            Some(())
        }
        _ => None,
    });
    u32::from(r.is_some())
}

pub extern "win64" fn CreateMutexW(_sa: usize, owned: u32, _name: usize) -> usize {
    let (owner, count) = if owned != 0 { (crate::thread::current_tid(), 1) } else { (0, 0) };
    new_waitable(Waitable::Mutex { owner, count })
}

pub extern "win64" fn CreateMutexA(sa: usize, owned: u32, name: usize) -> usize {
    CreateMutexW(sa, owned, name)
}

pub extern "win64" fn CreateMutexExW(sa: usize, name: usize, flags: u32, _access: u32) -> usize {
    CreateMutexW(sa, flags & 1, name)
}

pub extern "win64" fn ReleaseMutex(h: usize) -> u32 {
    let tid = crate::thread::current_tid();
    let r = signal_waitable(h, |k| match k {
        Waitable::Mutex { owner, count } if *owner == tid && *count > 0 => {
            *count -= 1;
            if *count == 0 {
                *owner = 0;
            }
            Some(())
        }
        _ => None,
    });
    if r.is_none() {
        set_last_error(288);
    }
    u32::from(r.is_some())
}

pub extern "win64" fn CreateSemaphoreW(_sa: usize, initial: i32, max: i32, _name: usize) -> usize {
    new_waitable(Waitable::Semaphore { count: initial, max })
}

pub extern "win64" fn CreateSemaphoreA(sa: usize, initial: i32, max: i32, name: usize) -> usize {
    CreateSemaphoreW(sa, initial, max, name)
}

pub extern "win64" fn CreateSemaphoreExW(sa: usize, initial: i32, max: i32, name: usize, _f: u32, _a: u32) -> usize {
    CreateSemaphoreW(sa, initial, max, name)
}

pub extern "win64" fn ReleaseSemaphore(h: usize, n: i32, prev: *mut i32) -> u32 {
    let r = signal_waitable(h, |k| match k {
        Waitable::Semaphore { count, max } if *count + n <= *max => {
            let before = *count;
            *count += n;
            Some(before)
        }
        _ => None,
    });
    match r {
        Some(before) => {
            if !prev.is_null() {
                // SAFETY: the caller's out parameter.
                unsafe { *prev = before };
            }
            1
        }
        None => {
            set_last_error(298);
            0
        }
    }
}

fn wait_handles(hs: &[usize], all: bool, ms: u32) -> u32 {
    let mut objs = Vec::with_capacity(hs.len());
    for &h in hs {
        match handles::waitable(h) {
            Some(w) => objs.push(w),
            None => {
                // Files and other handles count as signaled.
                if handles::get(h).is_some() && hs.len() == 1 {
                    return 0;
                }
                set_last_error(6);
                return WAIT_FAILED;
            }
        }
    }
    let r = handles::wait(&objs, all, ms);
    if r == WAIT_TIMEOUT {
        set_last_error(0);
    }
    r
}

pub extern "win64" fn WaitForSingleObject(h: usize, ms: u32) -> u32 {
    wait_one(h, ms)
}

pub extern "win64" fn WaitForSingleObjectEx(h: usize, ms: u32, _alertable: u32) -> u32 {
    wait_one(h, ms)
}

/// A wait for one handle; with `XEL_CALL_TIMES=1` its time is charged to
/// what it waited for ([`crate::calltimes::waits`]).
fn wait_one(h: usize, ms: u32) -> u32 {
    if !crate::calltimes::on() {
        return wait_handles(&[h], false, ms);
    }
    let began = Instant::now();
    let r = wait_handles(&[h], false, ms);
    let took = began.elapsed();
    crate::calltimes::waits::add(wait_key(h, r), took);
    r
}

/// What a wait for `h` that returned `r` waited for, and who signalled it.
fn wait_key(h: usize, r: u32) -> crate::calltimes::waits::Key {
    use crate::calltimes::waits::Key;
    let timed_out = r == WAIT_TIMEOUT;
    let Some(w) = handles::waitable(h) else {
        let kind = if r == WAIT_FAILED { "a bad handle" } else { "a file or other handle" };
        return Key { kind, fence: false, source: Source::Nobody, by: 0, timed_out };
    };
    let (kind, thread) = {
        let _g = handles::lock();
        // SAFETY: dispatcher lock held.
        match unsafe { w.kind() } {
            Waitable::Event { manual: true, .. } => ("event (manual)", None),
            Waitable::Event { manual: false, .. } => ("event (auto)", None),
            Waitable::Semaphore { .. } => ("semaphore", None),
            Waitable::Mutex { .. } => ("mutex", None),
            Waitable::Thread { tid, .. } => ("thread's end", Some(*tid)),
        }
    };
    let fence = w.fence_event.load(Ordering::Relaxed);
    match thread {
        Some(tid) => Key { kind, fence, source: Source::Nobody, by: tid, timed_out },
        None => {
            let (source, by) = handles::unpack_signaller(w.signalled_by.load(Ordering::Relaxed));
            Key { kind, fence, source, by, timed_out }
        }
    }
}

pub extern "win64" fn WaitForMultipleObjects(n: u32, hs: *const usize, all: u32, ms: u32) -> u32 {
    // SAFETY: the title's array of `n` handles.
    let hs = unsafe { std::slice::from_raw_parts(hs, n as usize) };
    wait_handles(hs, all != 0, ms)
}

pub extern "win64" fn WaitForMultipleObjectsEx(n: u32, hs: *const usize, all: u32, ms: u32, _alertable: u32) -> u32 {
    WaitForMultipleObjects(n, hs, all, ms)
}

pub extern "win64" fn CloseHandle(h: usize) -> u32 {
    if h == handles::CURRENT_PROCESS || h == handles::CURRENT_THREAD || handles::close(h) {
        return 1;
    }
    set_last_error(6);
    0
}

#[allow(clippy::too_many_arguments)]
pub extern "win64" fn DuplicateHandle(_sp: usize, src: usize, _dp: usize, out: *mut usize, _access: u32, _inherit: u32, options: u32) -> u32 {
    let h = if src == handles::CURRENT_PROCESS { Some(src) } else { handles::duplicate(src) };
    let Some(h) = h else {
        set_last_error(6);
        return 0;
    };
    if options & 1 != 0 {
        handles::close(src);
    }
    if !out.is_null() {
        // SAFETY: the caller's out parameter.
        unsafe { *out = h };
    }
    1
}
