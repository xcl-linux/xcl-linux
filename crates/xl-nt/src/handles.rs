//! Kernel objects behind handles: events, mutexes, semaphores, threads,
//! files. Waits on them share one dispatcher lock and condition variable
//! (correct and simple; a candidate for profiling once the title runs).

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock};
use std::time::{Duration, Instant};

pub const INVALID_HANDLE_VALUE: usize = usize::MAX;
pub const CURRENT_PROCESS: usize = usize::MAX;
pub const CURRENT_THREAD: usize = usize::MAX - 1;

pub const WAIT_OBJECT_0: u32 = 0;
pub const WAIT_ABANDONED_0: u32 = 0x80;
pub const WAIT_TIMEOUT: u32 = 0x102;
pub const WAIT_FAILED: u32 = 0xFFFF_FFFF;
pub const INFINITE: u32 = 0xFFFF_FFFF;

/// State of waitable objects, guarded by the dispatcher lock.
#[derive(Debug)]
pub enum Waitable {
    Event { manual: bool, set: bool },
    Mutex { owner: u64, count: u32 },
    Semaphore { count: i32, max: i32 },
    Thread { done: bool, code: u32, tid: u64 },
}

pub enum Object {
    Wait(Arc<WaitObj>),
    File(Arc<crate::k32::file::File>),
    Find(Mutex<crate::k32::fs::Find>),
    /// Something we only need to hand back (process handles, tokens...).
    Other,
}

pub struct WaitObj {
    pub state: Mutex<()>,
    pub kind: std::cell::UnsafeCell<Waitable>,
    /// With `XEL_CALL_TIMES=1`: who signalled it last ([`Source`] in the
    /// top byte, the thread id below; 0: nobody yet), for the breakdown
    /// of the title's waits ([`crate::calltimes::waits`]).
    pub signalled_by: std::sync::atomic::AtomicU64,
    /// With `XEL_CALL_TIMES=1`: an event the title asked a GPU fence to set
    /// (`SetEventOnCompletion`).
    pub fence_event: std::sync::atomic::AtomicBool,
}

/// Who signals a waitable (`XEL_CALL_TIMES=1`): the title's own call, or
/// one of ours on its behalf.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum Source {
    Nobody = 0,
    /// The title's `SetEvent`, `ReleaseSemaphore`, `ReleaseMutex`.
    Title = 1,
    /// A GPU fence, once the GPU ran the work before the queue's signal.
    GpuFence = 2,
    /// A fence the title set from the CPU (`ID3D12Fence::Signal`).
    CpuFence = 3,
    /// `SetEventOnCompletion` for a value the fence had reached already.
    FenceReached = 4,
    /// A file read or write done (its `OVERLAPPED` event).
    Io = 5,
    /// A thread pool callback returning (`SetEventWhenCallbackReturns`).
    Pool = 6,
}

impl Source {
    pub fn from_u8(v: u8) -> Self {
        match v {
            1 => Source::Title,
            2 => Source::GpuFence,
            3 => Source::CpuFence,
            4 => Source::FenceReached,
            5 => Source::Io,
            6 => Source::Pool,
            _ => Source::Nobody,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Source::Nobody => "nobody yet",
            Source::Title => "the title",
            Source::GpuFence => "a GPU fence",
            Source::CpuFence => "a fence set by the CPU",
            Source::FenceReached => "a fence already there",
            Source::Io => "file I/O",
            Source::Pool => "a pool callback",
        }
    }
}

/// [`WaitObj::signalled_by`]'s packing.
pub fn pack_signaller(source: Source, tid: u64) -> u64 {
    (source as u64) << 56 | (tid & ((1 << 56) - 1))
}

pub fn unpack_signaller(v: u64) -> (Source, u64) {
    (Source::from_u8((v >> 56) as u8), v & ((1 << 56) - 1))
}
// SAFETY: `kind` is only touched with the dispatcher lock held.
unsafe impl Sync for WaitObj {}
// SAFETY: as above.
unsafe impl Send for WaitObj {}

impl WaitObj {
    pub fn new(kind: Waitable) -> Arc<Self> {
        Arc::new(WaitObj {
            state: Mutex::new(()),
            kind: std::cell::UnsafeCell::new(kind),
            signalled_by: std::sync::atomic::AtomicU64::new(0),
            fence_event: std::sync::atomic::AtomicBool::new(false),
        })
    }
    /// # Safety
    /// Only with the dispatcher lock held.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn kind(&self) -> &mut Waitable {
        // SAFETY: by the caller.
        unsafe { &mut *self.kind.get() }
    }
}

static TABLE: RwLock<Option<HashMap<usize, Arc<Object>>>> = RwLock::new(None);
static NEXT: AtomicUsize = AtomicUsize::new(0x100);

pub fn insert(o: Object) -> usize {
    let h = NEXT.fetch_add(4, Ordering::Relaxed);
    TABLE.write().unwrap().get_or_insert_with(HashMap::new).insert(h, Arc::new(o));
    h
}

pub fn get(h: usize) -> Option<Arc<Object>> {
    TABLE.read().unwrap().as_ref()?.get(&h).cloned()
}

pub fn close(h: usize) -> bool {
    TABLE.write().unwrap().get_or_insert_with(HashMap::new).remove(&h).is_some()
}

pub fn duplicate(h: usize) -> Option<usize> {
    let o = if h == CURRENT_THREAD {
        Arc::new(Object::Wait(crate::thread::current_object()?))
    } else {
        get(h)?
    };
    let n = NEXT.fetch_add(4, Ordering::Relaxed);
    TABLE.write().unwrap().get_or_insert_with(HashMap::new).insert(n, o);
    Some(n)
}

pub fn waitable(h: usize) -> Option<Arc<WaitObj>> {
    if h == CURRENT_THREAD {
        return crate::thread::current_object();
    }
    match &*get(h)? {
        Object::Wait(w) => Some(w.clone()),
        _ => None,
    }
}

// --- The dispatcher ------------------------------------------------------------

static DISPATCH: Mutex<()> = Mutex::new(());
static CHANGED: Condvar = Condvar::new();

pub fn lock() -> MutexGuard<'static, ()> {
    DISPATCH.lock().unwrap_or_else(|e| e.into_inner())
}

/// Wakes every waiter to look again (after a state change, lock held or not).
pub fn notify() {
    CHANGED.notify_all();
}

fn signaled(w: &Waitable, me: u64) -> bool {
    match w {
        Waitable::Event { set, .. } => *set,
        Waitable::Mutex { owner, count } => *count == 0 || *owner == me,
        Waitable::Semaphore { count, .. } => *count > 0,
        Waitable::Thread { done, .. } => *done,
    }
}

fn acquire(w: &mut Waitable, me: u64) {
    match w {
        Waitable::Event { manual: false, set } => *set = false,
        Waitable::Mutex { owner, count } => {
            *owner = me;
            *count += 1;
        }
        Waitable::Semaphore { count, .. } => *count -= 1,
        _ => {}
    }
}

/// `WaitForMultipleObjects` over objects (`all`: every one at once).
pub fn wait(objs: &[Arc<WaitObj>], all: bool, ms: u32) -> u32 {
    let me = crate::thread::current_tid();
    let deadline = (ms != INFINITE).then(|| Instant::now() + Duration::from_millis(ms as u64));
    let mut g = lock();
    // Listed for `XEL_WAIT_DUMP` from the first time it blocks until it
    // returns (dropped with the dispatcher lock still held).
    let mut blocked: Option<dump::Blocked> = None;
    loop {
        // SAFETY: dispatcher lock held.
        let states: Vec<bool> = objs.iter().map(|o| signaled(unsafe { o.kind() }, me)).collect();
        if all {
            if states.iter().all(|&s| s) {
                for o in objs {
                    // SAFETY: dispatcher lock held.
                    acquire(unsafe { o.kind() }, me);
                }
                return WAIT_OBJECT_0;
            }
        } else if let Some(i) = states.iter().position(|&s| s) {
            // SAFETY: dispatcher lock held.
            acquire(unsafe { objs[i].kind() }, me);
            return WAIT_OBJECT_0 + i as u32;
        }
        if blocked.is_none() && dump::on() {
            blocked = Some(dump::Blocked::enter(me, objs, all, ms));
        }
        match deadline {
            None => g = CHANGED.wait(g).unwrap_or_else(|e| e.into_inner()),
            Some(d) => {
                let now = Instant::now();
                if now >= d {
                    return WAIT_TIMEOUT;
                }
                g = CHANGED.wait_timeout(g, d - now).unwrap_or_else(|e| e.into_inner()).0;
            }
        }
    }
}

/// A new handle to the title thread with this id.
pub fn find_thread(tid: u64) -> Option<usize> {
    if tid == crate::thread::current_tid() {
        return duplicate(CURRENT_THREAD);
    }
    let found = {
        let t = TABLE.read().unwrap();
        let _g = lock();
        t.as_ref()?.values().find_map(|o| match &**o {
            // SAFETY: dispatcher lock held.
            Object::Wait(w) if matches!(unsafe { w.kind() }, Waitable::Thread { tid: t, .. } if *t == tid) => Some(o.clone()),
            _ => None,
        })
    }?;
    let n = NEXT.fetch_add(4, Ordering::Relaxed);
    TABLE.write().unwrap().get_or_insert_with(HashMap::new).insert(n, found);
    Some(n)
}

// --- Who waits on what (`XEL_WAIT_DUMP`) ------------------------------------------

/// `XEL_WAIT_DUMP=<file>`: whenever `<file>.req` appears (touch it when the
/// title hangs), every thread blocked in a handle wait is appended to
/// `<file>`: what it waits on (handles, kinds, states), for how long, and
/// the return addresses into loaded images found on its stack, innermost
/// first (the title's frames, which `eu-stack` cannot walk: no DWARF).
/// `XEL_WAIT_DUMP_PEEK=<addr>:<len>,*<addr>:<len>,...` (hex) adds dumps of
/// title memory; `*` follows the pointer stored at the address first.
/// The dump also writes itself, once per wait, when the title's first thread
/// has been in one endless wait for `XEL_WAIT_DUMP_STUCK` seconds (30 when
/// not given, 0 for never): a hang that nobody watches is still caught.
/// With the variable set, every event, mutex and semaphore also remembers
/// who made it and who signalled it last (thread, return address into the
/// title, how long ago, how often): a waiter's line tells who was expected
/// to wake it. Costs nothing when the variable is not set.
pub mod dump {
    use super::{Arc, Instant, Object, WaitObj, TABLE};
    use std::collections::HashMap;
    use std::fmt::Write as _;
    use std::path::PathBuf;
    use std::sync::{Mutex, OnceLock};
    use std::time::Duration;

    /// The most stack looked at above a waiter, and the most addresses told.
    const SCAN_BYTES: usize = 1 << 20;
    const SCAN_FRAMES: usize = 64;

    struct Entry {
        id: u64,
        tid: u64,
        since: Instant,
        /// An address inside the waiter's own frame, and its stack's top.
        sp: usize,
        top: usize,
        objs: Vec<Arc<WaitObj>>,
        all: bool,
        ms: u32,
    }

    static LIST: Mutex<Vec<Entry>> = Mutex::new(Vec::new());
    static FILE: OnceLock<Option<PathBuf>> = OnceLock::new();
    static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

    /// Whether dumps were asked for; the first call starts the watcher.
    pub fn on() -> bool {
        FILE.get_or_init(|| {
            let file = std::env::var_os("XEL_WAIT_DUMP").map(PathBuf::from)?;
            let watched = file.clone();
            let _ = std::thread::Builder::new().name("xel-wait-dump".into()).spawn(move || watch(watched));
            Some(file)
        })
        .is_some()
    }

    fn watch(file: PathBuf) {
        let mut req = file.clone().into_os_string();
        req.push(".req");
        let req = PathBuf::from(req);
        let stuck_after = Duration::from_secs(std::env::var("XEL_WAIT_DUMP_STUCK").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(30));
        // SAFETY: plain syscall. The title's first thread is the process's.
        let first = unsafe { libc::getpid() } as u64;
        let mut told = 0u64;
        loop {
            std::thread::sleep(Duration::from_millis(250));
            let asked = req.exists();
            let stuck = {
                let list = LIST.lock().unwrap_or_else(|e| e.into_inner());
                let waits: Vec<Wait> = list.iter().map(|e| Wait { id: e.id, tid: e.tid, endless: e.ms == super::INFINITE, waited: e.since.elapsed() }).collect();
                stuck(&waits, first, stuck_after).filter(|&id| id != told)
            };
            if !asked && stuck.is_none() {
                continue;
            }
            let mut out = String::new();
            if asked {
                let _ = std::fs::remove_file(&req);
            } else if let Some(id) = stuck {
                told = id;
                let _ = writeln!(out, "(written by itself: the title's first thread, tid {first}, has been in one wait for {} s)", stuck_after.as_secs());
            }
            out.push_str(&text(&in_images));
            out.push_str(&peeks(std::env::var("XEL_WAIT_DUMP_PEEK").unwrap_or_default().as_str()));
            use std::io::Write;
            let _ = std::fs::OpenOptions::new().create(true).append(true).open(&file).and_then(|mut f| f.write_all(out.as_bytes()));
        }
    }

    /// One blocked waiter, as far as [`stuck`] cares.
    pub struct Wait {
        pub id: u64,
        pub tid: u64,
        pub endless: bool,
        pub waited: Duration,
    }

    /// The wait (its id) in which thread `tid` has been for `after` or
    /// longer without a timeout of its own; `after` of zero: never.
    pub fn stuck(waits: &[Wait], tid: u64, after: Duration) -> Option<u64> {
        if after.is_zero() {
            return None;
        }
        waits.iter().find(|w| w.tid == tid && w.endless && w.waited >= after).map(|w| w.id)
    }

    // --- Who made and who signals what ---------------------------------------

    /// What is remembered of one waitable (by its address, which a later
    /// object may reuse: `made` starts over).
    #[derive(Clone, Copy, Default)]
    pub struct Note {
        made_by: u64,
        made_at: usize,
        signals: u64,
        last_by: u64,
        last_at: usize,
        last: Option<Instant>,
    }

    static NOTES: Mutex<Option<HashMap<usize, Note>>> = Mutex::new(None);

    /// The most stack looked at above us for the title's return address.
    const CALLER_BYTES: usize = 1024;

    /// The first return address into a loaded image above the caller's
    /// frame: where the title called the function that asked. 0 if none.
    #[inline(never)]
    fn caller() -> usize {
        let here = 0usize;
        let sp = std::ptr::addr_of!(here) as usize & !7;
        let mut bytes = [0u8; CALLER_BYTES];
        let got = read(sp, &mut bytes);
        let words: Vec<usize> = bytes[..got - got % 8].chunks_exact(8).map(|c| usize::from_le_bytes(c.try_into().unwrap())).collect();
        let before = |ret: usize| {
            let mut b = [0u8; 7];
            (read(ret - 7, &mut b) == 7).then_some(b)
        };
        frames(&words, &in_images, &before).first().copied().unwrap_or(0)
    }

    /// Remembers that the calling thread made `obj` (only when dumps are on).
    pub fn made(obj: &Arc<WaitObj>) {
        if on() {
            note_made(Arc::as_ptr(obj) as usize, crate::thread::current_tid(), caller());
        }
    }

    /// Remembers that the calling thread signalled `obj`: set the event,
    /// released the semaphore or the mutex (only when dumps are on).
    pub fn signalled(obj: &Arc<WaitObj>) {
        if on() {
            note_signalled(Arc::as_ptr(obj) as usize, crate::thread::current_tid(), caller());
        }
    }

    pub fn note_made(obj: usize, tid: u64, at: usize) {
        NOTES.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new).insert(obj, Note { made_by: tid, made_at: at, ..Note::default() });
    }

    pub fn note_signalled(obj: usize, tid: u64, at: usize) {
        let mut notes = NOTES.lock().unwrap_or_else(|e| e.into_inner());
        let n = notes.get_or_insert_with(HashMap::new).entry(obj).or_default();
        n.signals += 1;
        n.last_by = tid;
        n.last_at = at;
        n.last = Some(Instant::now());
    }

    /// What is remembered of the waitable at `obj`, as text ("" if nothing).
    pub fn note_text(obj: usize) -> String {
        let Some(n) = NOTES.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&obj).copied()) else {
            return String::new();
        };
        let mut out = String::new();
        if n.made_by != 0 {
            let _ = write!(out, " made by tid {} from {:#x},", n.made_by, n.made_at);
        }
        match n.last {
            Some(t) => {
                let _ = write!(out, " signalled {} time(s), last by tid {} from {:#x} {:.3} s ago", n.signals, n.last_by, n.last_at, t.elapsed().as_secs_f64());
            }
            None => out.push_str(" never signalled"),
        }
        out
    }

    /// A waiter's entry in the list, removed when dropped.
    pub struct Blocked(u64);

    impl Blocked {
        /// Lists the calling thread as blocked on `objs`. Called (and
        /// dropped) with the dispatcher lock held.
        #[inline(never)]
        pub fn enter(tid: u64, objs: &[Arc<WaitObj>], all: bool, ms: u32) -> Blocked {
            let here = 0usize;
            let sp = std::ptr::addr_of!(here) as usize;
            let teb = crate::teb::current();
            // SAFETY: the calling thread's own, live TEB.
            let top = if teb != 0 { unsafe { crate::teb::read::<usize>(teb, crate::teb::TEB_STACK_BASE) } } else { 0 };
            let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            LIST.lock().unwrap_or_else(|e| e.into_inner()).push(Entry { id, tid, since: Instant::now(), sp, top, objs: objs.to_vec(), all, ms });
            Blocked(id)
        }
    }

    impl Drop for Blocked {
        fn drop(&mut self) {
            LIST.lock().unwrap_or_else(|e| e.into_inner()).retain(|e| e.id != self.0);
        }
    }

    /// Reads our own memory without faulting on a page that is not there.
    fn read(addr: usize, out: &mut [u8]) -> usize {
        let local = libc::iovec { iov_base: out.as_mut_ptr().cast(), iov_len: out.len() };
        let remote = libc::iovec { iov_base: addr as *mut libc::c_void, iov_len: out.len() };
        // SAFETY: reads this process into `out`; a bad `addr` is an error.
        let n = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
        usize::try_from(n).unwrap_or(0)
    }

    fn in_images(addr: usize) -> bool {
        crate::image::image_at(addr).is_some()
    }

    /// Whether the bytes before `ret` are a call (so `ret` is likely a
    /// return address and not just a pointer into code or data).
    pub fn after_call(before: &[u8; 7]) -> bool {
        let call_rm = |modrm: u8| (modrm >> 3) & 7 == 2;
        before[2] == 0xe8                                   // call rel32
            || (before[1] == 0xff && before[2] == 0x15)     // call [rip+d32]
            || (before[5] == 0xff && call_rm(before[6]) && before[6] >> 6 != 1 && before[6] >> 6 != 2) // call r / [r]
            || (before[4] == 0xff && call_rm(before[5]) && before[5] >> 6 == 1) // call [r+d8]
            || (before[1] == 0xff && call_rm(before[2]) && before[2] >> 6 == 2) // call [r+d32]
            || (before[0] == 0xff && before[1] == 0x94)     // call [r+r*s+d32]
            || (before[3] == 0xff && before[4] == 0x54)     // call [r+r*s+d8]
    }

    /// The likely return addresses in a stack's words, innermost first.
    pub fn frames(words: &[usize], is_code: &dyn Fn(usize) -> bool, bytes_before: &dyn Fn(usize) -> Option<[u8; 7]>) -> Vec<usize> {
        words
            .iter()
            .copied()
            .filter(|&w| w > 7 && is_code(w) && bytes_before(w).is_some_and(|b| after_call(&b)))
            .take(SCAN_FRAMES)
            .collect()
    }

    /// Every waitable handle now open (read before the dispatcher lock is
    /// taken: `find_thread` takes the two the other way round).
    fn open_handles() -> Vec<(usize, Arc<WaitObj>)> {
        let table = TABLE.read().unwrap_or_else(|e| e.into_inner());
        let mut hs: Vec<(usize, Arc<WaitObj>)> = table
            .iter()
            .flat_map(|t| t.iter())
            .filter_map(|(h, o)| match &**o {
                Object::Wait(w) => Some((*h, w.clone())),
                _ => None,
            })
            .collect();
        hs.sort_unstable_by_key(|(h, _)| *h);
        hs
    }

    /// Every blocked waiter, as text. Takes the dispatcher lock: no waiter
    /// returns (and its stack above the wait stays as it is) meanwhile.
    pub fn text(is_code: &dyn Fn(usize) -> bool) -> String {
        let open = open_handles();
        let handles_of = |obj: &Arc<WaitObj>| open.iter().filter(|(_, w)| Arc::ptr_eq(w, obj)).map(|(h, _)| *h).collect::<Vec<_>>();
        let _g = super::lock();
        let list = LIST.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = format!("=== {} threads blocked in handle waits ===\n", list.len());
        for e in list.iter() {
            let _ = write!(out, "tid {} for {:.3} s, {} of {} object(s), timeout {:#x}:", e.tid, e.since.elapsed().as_secs_f64(), if e.all { "all" } else { "any" }, e.objs.len(), e.ms);
            for o in &e.objs {
                // SAFETY: dispatcher lock held.
                let _ = write!(out, " handles {:x?} {:?}{};", handles_of(o), unsafe { o.kind() }, note_text(Arc::as_ptr(o) as usize));
            }
            out.push('\n');
            let len = if e.top > e.sp { (e.top - e.sp).min(SCAN_BYTES) } else { 0x10000 };
            let mut bytes = vec![0u8; len];
            let got = read(e.sp, &mut bytes);
            let words: Vec<usize> = bytes[..got - got % 8].chunks_exact(8).map(|c| usize::from_le_bytes(c.try_into().unwrap())).collect();
            let before = |ret: usize| {
                let mut b = [0u8; 7];
                (read(ret - 7, &mut b) == 7).then_some(b)
            };
            let _ = write!(out, "  stack:");
            for f in frames(&words, is_code, &before) {
                let _ = write!(out, " {f:#x}");
            }
            out.push('\n');
        }
        out
    }

    /// The memory asked for with `XEL_WAIT_DUMP_PEEK`, as text.
    pub fn peeks(spec: &str) -> String {
        let mut out = String::new();
        for item in spec.split(',').map(str::trim).filter(|i| !i.is_empty()) {
            let (follow, item) = item.strip_prefix('*').map_or((false, item), |i| (true, i));
            let hex = |s: &str| usize::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
            let Some((Some(mut addr), Some(len))) = item.split_once(':').map(|(a, l)| (hex(a), hex(l))) else {
                let _ = writeln!(out, "peek {item}: expected <hex address>:<hex length>");
                continue;
            };
            if follow {
                let mut p = [0u8; 8];
                if read(addr, &mut p) != 8 {
                    let _ = writeln!(out, "peek *{addr:#x}: not readable");
                    continue;
                }
                let _ = writeln!(out, "peek *{addr:#x} = {:#x}", usize::from_le_bytes(p));
                addr = usize::from_le_bytes(p);
            }
            let mut bytes = vec![0u8; len.min(0x10000)];
            let got = read(addr, &mut bytes);
            let _ = writeln!(out, "peek {addr:#x}, {got:#x} bytes:");
            for (i, row) in bytes[..got].chunks(16).enumerate() {
                let _ = write!(out, "  {:#x}:", addr + i * 16);
                for q in row.chunks(4) {
                    let mut w = [0u8; 4];
                    w[..q.len()].copy_from_slice(q);
                    let _ = write!(out, " {:08x}", u32::from_le_bytes(w));
                }
                out.push('\n');
            }
        }
        out
    }
}

#[cfg(test)]
mod dump_tests {
    use super::*;

    #[test]
    fn a_return_address_is_told_from_other_pointers_into_code() {
        // call rel32; call [rip+d32]; call rax; call [rax+0x60]; mov.
        let code: &[(&[u8], bool)] = &[
            (&[0x90, 0x90, 0xe8, 1, 2, 3, 4], true),
            (&[0x90, 0xff, 0x15, 1, 2, 3, 4], true),
            (&[0x90, 0x90, 0x90, 0x90, 0x90, 0xff, 0xd0], true),
            (&[0x90, 0x90, 0x90, 0x90, 0xff, 0x50, 0x60], true),
            (&[0x90, 0x90, 0x90, 0x90, 0x48, 0x89, 0xc8], false),
        ];
        for (bytes, call) in code {
            assert_eq!(dump::after_call((*bytes).try_into().unwrap()), *call, "{bytes:x?}");
        }
        let words = [0x10, 0x1400_0100, 0x7fff_0000, 0x1400_0200, 0x1400_0300];
        let found = dump::frames(&words, &|a| (0x1400_0000..0x1500_0000).contains(&a), &|a| {
            (a != 0x1400_0200).then_some([0x90, 0x90, 0xe8, 0, 0, 0, 0])
        });
        assert_eq!(found, [0x1400_0100, 0x1400_0300]);
    }

    #[test]
    fn a_blocked_waiter_is_listed_with_what_it_waits_on_until_it_returns() {
        // SAFETY: only ever set here, before the first `dump::on()`; the
        // file is never written (no `.req` is made).
        unsafe { std::env::set_var("XEL_WAIT_DUMP", std::env::temp_dir().join("xel-wait-dump-test-never-written")) };
        let event = WaitObj::new(Waitable::Event { manual: false, set: false });
        let h = insert(Object::Wait(event.clone()));
        let waiter = {
            let event = event.clone();
            std::thread::spawn(move || wait(&[event], false, INFINITE))
        };
        let needle = format!("handles [{h:x}] Event {{ manual: false, set: false }}");
        let deadline = Instant::now() + Duration::from_secs(10);
        while !dump::text(&|_| false).contains(&needle) {
            assert!(Instant::now() < deadline, "the waiter was never listed:\n{}", dump::text(&|_| false));
            std::thread::sleep(Duration::from_millis(2));
        }
        {
            let _g = lock();
            // SAFETY: dispatcher lock held.
            *unsafe { event.kind() } = Waitable::Event { manual: false, set: true };
        }
        notify();
        assert_eq!(waiter.join().unwrap(), WAIT_OBJECT_0);
        assert!(!dump::text(&|_| false).contains(&needle), "listed after it returned");
        close(h);
    }

    #[test]
    fn only_an_endless_wait_of_the_first_thread_that_lasted_counts_as_stuck() {
        let wait = |id, tid, endless, secs| dump::Wait { id, tid, endless, waited: Duration::from_secs(secs) };
        let waits = [wait(1, 7, true, 100), wait(2, 5, false, 100), wait(3, 5, true, 29), wait(4, 5, true, 31)];
        assert_eq!(dump::stuck(&waits, 5, Duration::from_secs(30)), Some(4));
        assert_eq!(dump::stuck(&waits[..3], 5, Duration::from_secs(30)), None, "another thread, a timed wait, a short wait");
        assert_eq!(dump::stuck(&waits, 5, Duration::ZERO), None, "0 turns it off");
    }

    #[test]
    fn a_waitable_remembers_who_made_it_and_who_signalled_it_last() {
        // Addresses no live object has: the notes are keyed by address.
        let (a, b) = (0x10usize, 0x18usize);
        assert_eq!(dump::note_text(a), "");
        dump::note_made(a, 11, 0x1_4000_1000);
        assert_eq!(dump::note_text(a), " made by tid 11 from 0x140001000, never signalled");
        dump::note_signalled(a, 12, 0x1_4000_2000);
        dump::note_signalled(a, 13, 0x1_4000_3000);
        let text = dump::note_text(a);
        assert!(text.starts_with(" made by tid 11 from 0x140001000, signalled 2 time(s), last by tid 13 from 0x140003000 0.0"), "{text}");
        // Signalled without having been seen made (made before dumps were on).
        dump::note_signalled(b, 14, 0);
        assert!(dump::note_text(b).starts_with(" signalled 1 time(s), last by tid 14 from 0x0"), "{}", dump::note_text(b));
        // A new object at an old address starts over.
        dump::note_made(a, 15, 0x1_4000_4000);
        assert_eq!(dump::note_text(a), " made by tid 15 from 0x140004000, never signalled");
    }

    #[test]
    fn memory_asked_for_is_dumped_and_bad_addresses_are_told() {
        static WORDS: [u32; 4] = [0x11223344, 0x55667788, 0x99aabbcc, 0xddeeff00];
        static POINTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        POINTER.store(WORDS.as_ptr() as usize, Ordering::SeqCst);
        let text = dump::peeks(&format!("{:#x}:10, *{:#x}:8, 8:8, junk", WORDS.as_ptr() as usize, std::ptr::addr_of!(POINTER) as usize));
        assert!(text.contains("11223344 55667788 99aabbcc ddeeff00"), "{text}");
        assert!(text.contains(&format!("peek *{:#x} = {:#x}", std::ptr::addr_of!(POINTER) as usize, WORDS.as_ptr() as usize)), "{text}");
        assert!(text.contains("peek 0x8, 0x0 bytes"), "{text}");
        assert!(text.contains("peek junk: expected"), "{text}");
    }
}
