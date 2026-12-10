//! A few threads for bulk byte work the submitting thread need not do
//! itself: reading and detiling textures into staging
//! ([`super::ahead::upload_later`]) and fingerprinting title memory
//! ([`super::images::recheck`]). While a scene streams in, those were
//! 40-65 ms of a frame on the one thread everything else waits for.
//!
//! Jobs belong to a [`Group`]; [`wait`] returns once the group's jobs have
//! all run, running queued jobs itself meanwhile (so nothing waits for a
//! thread that is not there, and with no threads everything runs in the
//! caller). `XEL_VK_WORKERS=<n>` sets the thread count (default 4, 0: none).

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, OnceLock};

type Job = Box<dyn FnOnce() + Send + 'static>;

/// Jobs handed out together, waited for together.
#[derive(Default)]
pub(crate) struct Group {
    left: Mutex<usize>,
    done: Condvar,
}

impl Group {
    pub(crate) fn new() -> Arc<Group> {
        Arc::new(Group::default())
    }

    /// Jobs of the group not yet finished.
    pub(crate) fn left(&self) -> usize {
        *self.left.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// One job less in its group when dropped (also when the job panicked: a
/// waiter must not hang).
struct Finish(Arc<Group>);

impl Drop for Finish {
    fn drop(&mut self) {
        let mut left = self.0.left.lock().unwrap_or_else(|e| e.into_inner());
        *left -= 1;
        if *left == 0 {
            self.0.done.notify_all();
        }
    }
}

struct Queue {
    jobs: Mutex<VecDeque<(Job, Finish)>>,
    wake: Condvar,
}

static QUEUE: Queue = Queue { jobs: Mutex::new(VecDeque::new()), wake: Condvar::new() };

/// Threads to start by default.
const THREADS: usize = 4;

/// How many threads run jobs (`XEL_VK_WORKERS`), started at the first call.
pub(crate) fn threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        let wanted = std::env::var("XEL_VK_WORKERS").ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(THREADS.min(cores.saturating_sub(1))).min(32);
        let mut started = 0;
        for k in 0..wanted {
            if std::thread::Builder::new().name(format!("xel-bytes-{k}")).spawn(work).is_ok() {
                started += 1;
            }
        }
        started
    })
}

fn work() {
    loop {
        let (job, finish) = {
            let mut jobs = QUEUE.jobs.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(j) = jobs.pop_front() {
                    break j;
                }
                jobs = QUEUE.wake.wait(jobs).unwrap_or_else(|e| e.into_inner());
            }
        };
        run(job, finish);
    }
}

fn run(job: Job, finish: Finish) {
    // A panic is the job's alone (logged by the hook): the thread and
    // whoever waits for the group go on.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
    drop(finish);
}

/// Queues `job` in `group`. With no threads it runs here, now.
pub(crate) fn spawn(group: &Arc<Group>, job: impl FnOnce() + Send + 'static) {
    *group.left.lock().unwrap_or_else(|e| e.into_inner()) += 1;
    let finish = Finish(group.clone());
    if threads() == 0 {
        return run(Box::new(job), finish);
    }
    QUEUE.jobs.lock().unwrap_or_else(|e| e.into_inner()).push_back((Box::new(job), finish));
    QUEUE.wake.notify_one();
}

/// Returns once every job of `group` has run. Runs queued jobs (of any
/// group) while it waits.
pub(crate) fn wait(group: &Group) {
    loop {
        if group.left() == 0 {
            return;
        }
        let next = QUEUE.jobs.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
        match next {
            Some((job, finish)) => run(job, finish),
            None => {
                // The rest are running on the threads.
                let mut left = group.left.lock().unwrap_or_else(|e| e.into_inner());
                while *left > 0 {
                    left = group.done.wait(left).unwrap_or_else(|e| e.into_inner());
                }
                return;
            }
        }
    }
}

/// `f(k)` for each `k` in `0..n`, on the threads and here; the results in
/// order. Returns when all are done.
pub(crate) fn map<T: Send + 'static>(n: usize, f: impl Fn(usize) -> T + Send + Sync + 'static) -> Vec<T> {
    if n <= 1 || threads() == 0 {
        return (0..n).map(f).collect();
    }
    let out: Arc<Mutex<Vec<Option<T>>>> = Arc::new(Mutex::new((0..n).map(|_| None).collect()));
    let f = Arc::new(f);
    let group = Group::new();
    for k in 0..n {
        let (out, f) = (out.clone(), f.clone());
        spawn(&group, move || {
            let v = f(k);
            out.lock().unwrap_or_else(|e| e.into_inner())[k] = Some(v);
        });
    }
    wait(&group);
    let mut out = out.lock().unwrap_or_else(|e| e.into_inner());
    // (A job that panicked left none: its caller's panic.)
    out.iter_mut().map(|v| v.take().expect("a job's result")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Every job of a group has run when `wait` returns, whoever ran it,
    /// and a group waits for its own jobs only.
    #[test]
    fn a_wait_returns_when_the_groups_jobs_ran() {
        let ran = Arc::new(AtomicUsize::new(0));
        for round in 0..50 {
            let group = Group::new();
            for _ in 0..40 {
                let ran = ran.clone();
                spawn(&group, move || {
                    std::hint::black_box((0..2000u64).sum::<u64>());
                    ran.fetch_add(1, Ordering::Relaxed);
                });
            }
            wait(&group);
            assert_eq!(group.left(), 0);
            assert_eq!(ran.load(Ordering::Relaxed), (round + 1) * 40, "all of the group's jobs ran before the wait returned");
        }
        // Nothing queued: at once.
        wait(&Group::new());
    }

    /// A job that panics still counts as done (no waiter hangs).
    #[test]
    fn a_panicking_job_is_done_too() {
        let group = Group::new();
        spawn(&group, || std::panic::resume_unwind(Box::new("a job's panic")));
        spawn(&group, || {});
        wait(&group);
        assert_eq!(group.left(), 0);
    }

    #[test]
    fn map_keeps_the_order() {
        let v = map(100, |k| k * k);
        assert_eq!(v, (0..100).map(|k| k * k).collect::<Vec<_>>());
        assert!(map(0, |k| k).is_empty());
    }
}
