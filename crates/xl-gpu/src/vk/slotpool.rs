//! A few threads that share a descriptor heap's sync with the thread that
//! runs it ([`super::heaps`]): the slots to mirror are cut into chunks of
//! disjoint slots, and the caller and the helpers take chunks until none
//! are left. The caller returns once every chunk ran, so a job may borrow
//! the caller's data.
//!
//! `XEL_VK_SLOT_THREADS=<n>`: threads a sync runs on, the caller among
//! them (0 or 1: the serial sync, as before).
//!
//! The syncs are short (some 30 a frame, 0.2-2 ms each), so helpers wait
//! for the next one spinning a little before they sleep: waking a sleeping
//! thread costs some 5-50 us.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};

/// [`threads`] when `XEL_VK_SLOT_THREADS` is not set: the serial sync.
/// Four threads halved the benchmark's sync (`slot_sync_cost`) but not the
/// game's (play11 A/B, intro: slot writes 11.0 ms a frame with one, 17.1
/// with four, texture views 5.3 against 9.0): the first slot of each
/// texture record (views made, textures loaded) stays on the sync's thread
/// anyway, and three helpers spinning after each of ~30 syncs a frame take
/// cores from the title's threads and the upload workers.
const DEFAULT_THREADS: usize = 1;

/// Threads a heap sync runs on, the caller among them: 1 is the serial
/// sync (`XEL_VK_SLOT_THREADS`; 0 is read as 1).
pub(crate) fn threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        let wanted = std::env::var("XEL_VK_SLOT_THREADS").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(DEFAULT_THREADS.min(cores / 2)).clamp(1, 16);
        if wanted > 1 {
            tracing::info!(threads = wanted, "vulkan: descriptor heap syncs run on several threads (XEL_VK_SLOT_THREADS)");
        }
        wanted
    })
}

/// A job: called with each chunk's index, on any thread.
type Job<'a> = dyn Fn(usize) + Sync + 'a;

struct Posted {
    /// The job (its lifetime erased: [`run`] waits until no thread holds
    /// it before it returns), or none.
    job: Option<&'static Job<'static>>,
    epoch: u64,
    /// Helpers inside the job.
    active: usize,
    /// Helpers the job is for (those numbered below).
    wanted: usize,
}

struct Pool {
    posted: Mutex<Posted>,
    wake: Condvar,
    /// [`Posted::epoch`], read by spinning helpers without the lock.
    epoch: AtomicU64,
    /// The next chunk to take, and how many there are.
    next: AtomicUsize,
    chunks: AtomicUsize,
    /// Chunks finished.
    done: AtomicUsize,
    /// A chunk panicked on a helper.
    panicked: AtomicBool,
    /// Helpers started.
    helpers: Mutex<usize>,
}

static POOL: OnceLock<Pool> = OnceLock::new();
/// Serializes [`run`]s (heaps are synced on more than one thread: the
/// lanes, presync).
static RUNS: Mutex<()> = Mutex::new(());

/// The pool, with at least `helpers` helpers started (if they can be);
/// how many there are.
fn pool(helpers: usize) -> (&'static Pool, usize) {
    let p = POOL.get_or_init(|| Pool {
        posted: Mutex::new(Posted { job: None, epoch: 0, active: 0, wanted: 0 }),
        wake: Condvar::new(),
        epoch: AtomicU64::new(0),
        next: AtomicUsize::new(0),
        chunks: AtomicUsize::new(0),
        done: AtomicUsize::new(0),
        panicked: AtomicBool::new(false),
        helpers: Mutex::new(0),
    });
    let mut started = p.helpers.lock().unwrap_or_else(|e| e.into_inner());
    while *started < helpers {
        let k = *started;
        if std::thread::Builder::new().name(format!("xel-slots-{k}")).spawn(move || help(k)).is_err() {
            break;
        }
        *started += 1;
    }
    (p, *started)
}

/// How long a helper spins for the next job before it sleeps.
const SPIN: std::time::Duration = std::time::Duration::from_micros(200);

/// Helper number `me`.
fn help(me: usize) {
    let p = POOL.get().expect("the pool is set before its helpers start");
    let mut seen = p.posted.lock().unwrap_or_else(|e| e.into_inner()).epoch;
    loop {
        let began = std::time::Instant::now();
        while p.epoch.load(Ordering::Acquire) == seen && began.elapsed() < SPIN {
            for _ in 0..64 {
                std::hint::spin_loop();
            }
        }
        let job = {
            let mut g = p.posted.lock().unwrap_or_else(|e| e.into_inner());
            while g.epoch == seen {
                g = p.wake.wait(g).unwrap_or_else(|e| e.into_inner());
            }
            seen = g.epoch;
            let Some(job) = g.job.filter(|_| me < g.wanted) else { continue };
            g.active += 1;
            job
        };
        take_chunks(p, job);
        let mut g = p.posted.lock().unwrap_or_else(|e| e.into_inner());
        g.active -= 1;
    }
}

/// Runs chunks of `job` until none are left. A chunk that panics is
/// counted done all the same (so [`run`] does not wait forever, nor return
/// while a helper still holds the job), and said in `panicked`.
fn take_chunks(p: &Pool, job: &Job<'_>) {
    let n = p.chunks.load(Ordering::Acquire);
    loop {
        let k = p.next.fetch_add(1, Ordering::AcqRel);
        if k >= n {
            return;
        }
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(k))).is_err() {
            p.panicked.store(true, Ordering::Release);
        }
        p.done.fetch_add(1, Ordering::AcqRel);
    }
}

/// Calls `job(k)` for each `k` in `0..chunks`, on this thread and up to
/// `threads - 1` helpers; returns once all have returned. Each `k` is run
/// exactly once.
pub(crate) fn run(threads: usize, chunks: usize, job: &(dyn Fn(usize) + Sync)) {
    run_with(threads, chunks, job, None::<fn()>);
}

/// Runs `main` on this thread while a helper runs `side`; returns once
/// both have (both here, one after the other, with no helper free).
pub(crate) fn run_beside(side: &(dyn Fn() + Sync), main: impl FnOnce()) {
    run_with(2, 1, &|_| side(), Some(main));
}

/// [`run`], `first` called on this thread once the chunks are handed out
/// (before it takes any itself).
fn run_with<F: FnOnce()>(threads: usize, chunks: usize, job: &(dyn Fn(usize) + Sync), mut first: Option<F>) {
    fn inline<F: FnOnce()>(first: &mut Option<F>, chunks: usize, job: &(dyn Fn(usize) + Sync)) {
        if let Some(f) = first.take() {
            f();
        }
        (0..chunks).for_each(job);
    }
    if threads <= 1 || chunks == 0 || (chunks == 1 && first.is_none()) {
        return inline(&mut first, chunks, job);
    }
    let (p, helpers) = pool(threads - 1);
    // With no helper, or the helpers busy with another heap's sync (the
    // lanes of other queues): all here, as the serial sync would.
    // (A run that panicked left the lock poisoned: still free.)
    let _one = match (helpers, RUNS.try_lock()) {
        (1.., Ok(g)) => g,
        (1.., Err(std::sync::TryLockError::Poisoned(e))) => e.into_inner(),
        _ => return inline(&mut first, chunks, job),
    };
    p.next.store(0, Ordering::Release);
    p.done.store(0, Ordering::Release);
    p.chunks.store(chunks, Ordering::Release);
    // SAFETY: the reference is taken away again below, under the lock,
    // only once no helper holds it; helpers take it only under the lock.
    let erased: &'static Job<'static> = unsafe { std::mem::transmute::<&Job<'_>, &'static Job<'static>>(job) };
    {
        let mut g = p.posted.lock().unwrap_or_else(|e| e.into_inner());
        g.job = Some(erased);
        g.wanted = threads - 1;
        g.epoch += 1;
        p.epoch.store(g.epoch, Ordering::Release);
    }
    p.wake.notify_all();
    let mine = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if let Some(f) = first.take() {
            f();
        }
    }));
    take_chunks(p, job);
    // Every chunk finished, then no helper inside the job.
    while p.done.load(Ordering::Acquire) < chunks {
        std::hint::spin_loop();
    }
    loop {
        let mut g = p.posted.lock().unwrap_or_else(|e| e.into_inner());
        if g.active == 0 {
            g.job = None;
            break;
        }
        drop(g);
        std::hint::spin_loop();
    }
    if let Err(e) = mine {
        std::panic::resume_unwind(e);
    }
    if p.panicked.swap(false, Ordering::AcqRel) {
        panic!("a descriptor heap sync's chunk panicked");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_chunk_runs_once_on_several_threads() {
        let counts: Vec<AtomicUsize> = (0..1000).map(|_| AtomicUsize::new(0)).collect();
        let threads = std::sync::Mutex::new(std::collections::HashSet::new());
        // (Runs while another test's run holds the helpers go all here:
        // until the helpers took chunks, or long enough.)
        let mut runs = 0;
        while runs < 50 || (threads.lock().unwrap().len() < 2 && runs < 5000) {
            runs += 1;
            run(4, counts.len(), &|k| {
                counts[k].fetch_add(1, Ordering::Relaxed);
                threads.lock().unwrap().insert(std::thread::current().id());
                for _ in 0..200 {
                    std::hint::spin_loop();
                }
            });
        }
        assert!(counts.iter().all(|c| c.load(Ordering::Relaxed) == runs), "each chunk once a run");
        assert!(threads.lock().unwrap().len() > 1, "helpers took chunks");
    }

    #[test]
    fn the_main_part_runs_in_the_caller_beside_the_other() {
        let me = std::thread::current().id();
        for _ in 0..100 {
            let (side, main) = (AtomicUsize::new(0), AtomicUsize::new(0));
            run_beside(&|| {
                side.fetch_add(1, Ordering::Relaxed);
            }, || {
                assert_eq!(std::thread::current().id(), me);
                main.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!((side.into_inner(), main.into_inner()), (1, 1));
        }
    }

    #[test]
    fn a_chunk_that_panics_is_said_and_the_pool_goes_on() {
        let n = AtomicUsize::new(0);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run(4, 64, &|k| {
                n.fetch_add(1, Ordering::Relaxed);
                assert_ne!(k, 7, "chunk 7 panics");
            })
        }));
        assert!(r.is_err());
        // (All here with the helpers busy elsewhere: up to the panic.)
        assert!(n.load(Ordering::Relaxed) >= 8);
        // The pool goes on.
        let m = AtomicUsize::new(0);
        run(4, 64, &|_| {
            m.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(m.load(Ordering::Relaxed), 64);
    }

    #[test]
    fn one_thread_runs_in_the_caller() {
        let me = std::thread::current().id();
        let n = AtomicUsize::new(0);
        run(1, 10, &|_| {
            assert_eq!(std::thread::current().id(), me);
            n.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(n.load(Ordering::Relaxed), 10);
    }
}
