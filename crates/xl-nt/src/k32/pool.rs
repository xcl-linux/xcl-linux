//! The thread pool (`CreateThreadpoolWork`, timers, waits,
//! `QueueUserWorkItem`). Workers are title threads (TEB, TLS) made on
//! demand; one timer thread and one waiter per armed wait.

#![allow(non_snake_case)]

use std::collections::{BinaryHeap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

enum Job {
    Work(Arc<Item>),
    Timer(Arc<Item>),
    Wait(Arc<Item>, u32),
    Simple(usize, usize),
    UserWork(usize, usize),
}

/// A work, timer or wait object (the title holds `Arc::into_raw`).
pub struct Item {
    callback: usize,
    context: usize,
    /// Callbacks queued or running.
    outstanding: Mutex<u32>,
    idle: Condvar,
    /// Bumped to cancel what is armed (timers, waits).
    generation: AtomicU64,
    period_ms: AtomicU64,
}

struct Pool {
    queue: Mutex<VecDeque<Job>>,
    ready: Condvar,
    workers: AtomicUsize,
    idle: AtomicUsize,
}

static POOL: OnceLock<Pool> = OnceLock::new();

fn pool() -> &'static Pool {
    POOL.get_or_init(|| Pool { queue: Mutex::new(VecDeque::new()), ready: Condvar::new(), workers: AtomicUsize::new(0), idle: AtomicUsize::new(0) })
}

const MAX_WORKERS: usize = 64;

fn push(job: Job) {
    let p = pool();
    p.queue.lock().unwrap().push_back(job);
    p.ready.notify_one();
    // A worker for it if none is idle.
    if p.idle.load(Ordering::Acquire) == 0 && p.workers.load(Ordering::Acquire) < MAX_WORKERS {
        p.workers.fetch_add(1, Ordering::AcqRel);
        let h = crate::thread::CreateThread(0, 256 << 10, worker as *const () as usize, 0, 0, std::ptr::null_mut());
        if h == 0 {
            p.workers.fetch_sub(1, Ordering::AcqRel);
        } else {
            crate::handles::close(h);
        }
    }
}

fn begin(item: &Arc<Item>) {
    *item.outstanding.lock().unwrap() += 1;
}

fn end(item: &Arc<Item>) {
    let mut n = item.outstanding.lock().unwrap();
    *n -= 1;
    if *n == 0 {
        item.idle.notify_all();
    }
}

/// `TP_CALLBACK_INSTANCE`: ours, one per callback.
#[repr(C)]
struct Instance {
    magic: u64,
}

extern "win64" fn worker(_p: usize) -> u32 {
    let p = pool();
    loop {
        let job = {
            let mut q = p.queue.lock().unwrap();
            p.idle.fetch_add(1, Ordering::AcqRel);
            loop {
                if let Some(j) = q.pop_front() {
                    break j;
                }
                q = p.ready.wait(q).unwrap();
            }
        };
        p.idle.fetch_sub(1, Ordering::AcqRel);
        let mut inst = Instance { magic: 0x7470 };
        let ip = &mut inst as *mut Instance as usize;
        // SAFETY: the title's callbacks, with their documented signatures.
        unsafe {
            match job {
                Job::Work(it) => {
                    let f: extern "win64" fn(usize, usize, usize) = std::mem::transmute(it.callback);
                    f(ip, it.context, Arc::as_ptr(&it) as usize);
                    end(&it);
                }
                Job::Timer(it) => {
                    let f: extern "win64" fn(usize, usize, usize) = std::mem::transmute(it.callback);
                    f(ip, it.context, Arc::as_ptr(&it) as usize);
                    end(&it);
                }
                Job::Wait(it, result) => {
                    let f: extern "win64" fn(usize, usize, usize, u32) = std::mem::transmute(it.callback);
                    f(ip, it.context, Arc::as_ptr(&it) as usize, result);
                    end(&it);
                }
                Job::Simple(cb, ctx) => {
                    let f: extern "win64" fn(usize, usize) = std::mem::transmute(cb);
                    f(ip, ctx);
                }
                Job::UserWork(cb, ctx) => {
                    let f: extern "win64" fn(usize) -> u32 = std::mem::transmute(cb);
                    f(ctx);
                }
            }
        }
    }
}

fn new_item(callback: usize, context: usize) -> usize {
    Arc::into_raw(Arc::new(Item {
        callback,
        context,
        outstanding: Mutex::new(0),
        idle: Condvar::new(),
        generation: AtomicU64::new(0),
        period_ms: AtomicU64::new(0),
    })) as usize
}

fn item(p: usize) -> Option<Arc<Item>> {
    if p == 0 {
        return None;
    }
    // SAFETY: an item of ours the title still holds; a new reference.
    unsafe {
        Arc::increment_strong_count(p as *const Item);
        Some(Arc::from_raw(p as *const Item))
    }
}

fn close_item(p: usize) {
    if p != 0 {
        if let Some(it) = item(p) {
            it.generation.fetch_add(1, Ordering::AcqRel);
        }
        // SAFETY: the title's reference, given back.
        unsafe { drop(Arc::from_raw(p as *const Item)) };
    }
}

/// Waits for the item's callbacks; with `cancel`, drops the queued ones.
fn wait_callbacks(p: usize, cancel: bool, is: fn(&Job, *const Item) -> bool) {
    let Some(it) = item(p) else { return };
    if cancel {
        let mut q = pool().queue.lock().unwrap();
        let before = q.len();
        q.retain(|j| !is(j, Arc::as_ptr(&it)));
        let dropped = before - q.len();
        drop(q);
        let mut n = it.outstanding.lock().unwrap();
        *n -= dropped as u32;
        if *n == 0 {
            it.idle.notify_all();
        }
    }
    let mut n = it.outstanding.lock().unwrap();
    while *n > 0 {
        n = it.idle.wait(n).unwrap();
    }
}

// --- Work ----------------------------------------------------------------------------

pub extern "win64" fn CreateThreadpoolWork(cb: usize, ctx: usize, _env: usize) -> usize {
    new_item(cb, ctx)
}

pub extern "win64" fn SubmitThreadpoolWork(w: usize) {
    if let Some(it) = item(w) {
        begin(&it);
        push(Job::Work(it));
    }
}

pub extern "win64" fn WaitForThreadpoolWorkCallbacks(w: usize, cancel: u32) {
    wait_callbacks(w, cancel != 0, |j, p| matches!(j, Job::Work(i) if Arc::as_ptr(i) == p));
}

pub extern "win64" fn CloseThreadpoolWork(w: usize) {
    close_item(w);
}

pub extern "win64" fn TrySubmitThreadpoolCallback(cb: usize, ctx: usize, _env: usize) -> u32 {
    push(Job::Simple(cb, ctx));
    1
}

pub extern "win64" fn QueueUserWorkItem(cb: usize, ctx: usize, _flags: u32) -> u32 {
    push(Job::UserWork(cb, ctx));
    1
}

pub extern "win64" fn CallbackMayRunLong(_inst: usize) -> u32 {
    1
}

pub extern "win64" fn DisassociateCurrentThreadFromCallback(_inst: usize) {}

pub extern "win64" fn FreeLibraryWhenCallbackReturns(_inst: usize, _module: usize) {}

pub extern "win64" fn SetEventWhenCallbackReturns(_inst: usize, ev: usize) {
    super::sync::signalling_as(crate::handles::Source::Pool, || super::sync::SetEvent(ev));
}

pub extern "win64" fn CreateThreadpool(_r: usize) -> usize {
    0x7470_0001
}

pub extern "win64" fn CloseThreadpool(_p: usize) {}

pub extern "win64" fn SetThreadpoolThreadMaximum(_p: usize, _n: u32) {}

pub extern "win64" fn SetThreadpoolThreadMinimum(_p: usize, _n: u32) -> u32 {
    1
}

// --- Timers --------------------------------------------------------------------------

struct Armed {
    at: Instant,
    item: Arc<Item>,
    generation: u64,
}

impl PartialEq for Armed {
    fn eq(&self, o: &Self) -> bool {
        self.at == o.at
    }
}
impl Eq for Armed {}
impl PartialOrd for Armed {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Armed {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.at.cmp(&self.at)
    }
}

struct Timers {
    heap: Mutex<BinaryHeap<Armed>>,
    changed: Condvar,
}

static TIMERS: OnceLock<Timers> = OnceLock::new();

fn timers() -> &'static Timers {
    TIMERS.get_or_init(|| {
        std::thread::Builder::new()
            .name("xl-tp-timers".into())
            .spawn(timer_thread)
            .expect("timer thread");
        Timers { heap: Mutex::new(BinaryHeap::new()), changed: Condvar::new() }
    })
}

fn timer_thread() {
    let t = timers();
    let mut h = t.heap.lock().unwrap();
    loop {
        let now = Instant::now();
        while let Some(top) = h.peek() {
            if top.at > now {
                break;
            }
            let a = h.pop().unwrap();
            if a.item.generation.load(Ordering::Acquire) != a.generation {
                continue;
            }
            let period = a.item.period_ms.load(Ordering::Acquire);
            if period > 0 {
                h.push(Armed { at: a.at + Duration::from_millis(period), item: a.item.clone(), generation: a.generation });
            }
            begin(&a.item);
            push(Job::Timer(a.item));
        }
        h = match h.peek().map(|a| a.at) {
            Some(at) => t.changed.wait_timeout(h, at.saturating_duration_since(Instant::now())).unwrap().0,
            None => t.changed.wait(h).unwrap(),
        };
    }
}

/// A due time as Windows gives it: negative is relative (100 ns), positive
/// is an absolute FILETIME.
fn due(ft: i64) -> Instant {
    let now = Instant::now();
    if ft < 0 {
        now + Duration::from_nanos((-ft) as u64 * 100)
    } else {
        let wall = super::time::filetime_now() as i64;
        now + Duration::from_nanos((ft - wall).max(0) as u64 * 100)
    }
}

pub extern "win64" fn CreateThreadpoolTimer(cb: usize, ctx: usize, _env: usize) -> usize {
    new_item(cb, ctx)
}

pub unsafe extern "win64" fn SetThreadpoolTimer(t: usize, due_time: *const i64, period: u32, _window: u32) {
    let Some(it) = item(t) else { return };
    let g = it.generation.fetch_add(1, Ordering::AcqRel) + 1;
    if due_time.is_null() {
        return;
    }
    // SAFETY: the title's FILETIME.
    let ft = unsafe { due_time.read_unaligned() };
    it.period_ms.store(period as u64, Ordering::Release);
    let tm = timers();
    tm.heap.lock().unwrap().push(Armed { at: due(ft), item: it, generation: g });
    tm.changed.notify_one();
}

pub unsafe extern "win64" fn SetThreadpoolTimerEx(t: usize, due_time: *const i64, period: u32, window: u32) -> u32 {
    let was = IsThreadpoolTimerSet(t);
    // SAFETY: as above.
    unsafe { SetThreadpoolTimer(t, due_time, period, window) };
    u32::from(was)
}

pub extern "win64" fn IsThreadpoolTimerSet(t: usize) -> u32 {
    let Some(it) = item(t) else { return 0 };
    let g = it.generation.load(Ordering::Acquire);
    u32::from(timers().heap.lock().unwrap().iter().any(|a| Arc::ptr_eq(&a.item, &it) && a.generation == g))
}

pub extern "win64" fn WaitForThreadpoolTimerCallbacks(t: usize, cancel: u32) {
    if cancel != 0
        && let Some(it) = item(t)
    {
        it.generation.fetch_add(1, Ordering::AcqRel);
    }
    wait_callbacks(t, cancel != 0, |j, p| matches!(j, Job::Timer(i) if Arc::as_ptr(i) == p));
}

pub extern "win64" fn CloseThreadpoolTimer(t: usize) {
    close_item(t);
}

// --- Waits ---------------------------------------------------------------------------

pub extern "win64" fn CreateThreadpoolWait(cb: usize, ctx: usize, _env: usize) -> usize {
    new_item(cb, ctx)
}

pub unsafe extern "win64" fn SetThreadpoolWait(w: usize, h: usize, timeout: *const i64) {
    let Some(it) = item(w) else { return };
    let g = it.generation.fetch_add(1, Ordering::AcqRel) + 1;
    if h == 0 {
        return;
    }
    let Some(obj) = crate::handles::waitable(h) else { return };
    // SAFETY: the title's optional FILETIME.
    let deadline = if timeout.is_null() { None } else { Some(due(unsafe { timeout.read_unaligned() })) };
    std::thread::spawn(move || {
        loop {
            if it.generation.load(Ordering::Acquire) != g {
                return;
            }
            let slice = match deadline {
                Some(d) => {
                    let left = d.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        begin(&it);
                        push(Job::Wait(it, crate::handles::WAIT_TIMEOUT));
                        return;
                    }
                    left.min(Duration::from_millis(50))
                }
                None => Duration::from_millis(50),
            };
            if crate::handles::wait(&[obj.clone()], false, slice.as_millis() as u32) == 0 {
                if it.generation.load(Ordering::Acquire) == g {
                    begin(&it);
                    push(Job::Wait(it, 0));
                }
                return;
            }
        }
    });
}

pub extern "win64" fn WaitForThreadpoolWaitCallbacks(w: usize, cancel: u32) {
    if cancel != 0
        && let Some(it) = item(w)
    {
        it.generation.fetch_add(1, Ordering::AcqRel);
    }
    wait_callbacks(w, cancel != 0, |j, p| matches!(j, Job::Wait(i, _) if Arc::as_ptr(i) == p));
}

pub extern "win64" fn CloseThreadpoolWait(w: usize) {
    close_item(w);
}
