//! Submissions in order, without holding up the thread that submits.
//!
//! On the console `ExecuteCommandLists` returns at once, and a list may
//! wait on the GPU for a value in memory that the submitting thread writes
//! afterwards (the title's streaming does: a table of values, one per list,
//! written once the lists are submitted). Waiting for it inside the call
//! can never be met: the title only writes it once the call returns.
//!
//! So a submission runs at once while nothing of its queue is behind; at a
//! wait not met it is cut: what came before goes to the GPU, and the rest
//! of it, with every submission and signal made on that queue after it,
//! goes into the lane, in order, for a thread of ours to run once the value
//! is there. Other queues go on meanwhile (the title's copy queue signals
//! the fence it waits for before writing the value).

use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};

use xl_vk::Gpu;

use super::record::{Held, Recording, run_part};
use crate::list::ValueWait;
use crate::object::This;

enum Work {
    /// Lists, from (list, command) on, behind `wait` when it is given.
    Run { lists: Lists, from: (usize, usize), wait: Option<(ValueWait, std::time::Instant)>, ahead: Ahead },
    /// A queue's fence signal, after the work before it.
    Signal { fence: usize, value: u64 },
    /// A queue operation done on the CPU (`CopyPageMappings`' page moves),
    /// once the GPU has run every submission made before it; the queue's
    /// later work waits for it.
    Call(Box<dyn FnOnce() + Send>),
    /// The title's page moves on the GPU's timeline ([`remap`]): the CPU's
    /// mappings change when its turn comes; the GPU's binds, which the
    /// closure returns, are queued behind the work submitted before them.
    /// `ranges`: the title addresses that move, `(va, bytes)`.
    Remap { ranges: Vec<(u64, u64)>, f: Box<dyn FnOnce() -> Vec<crate::vk_memory::Run> + Send> },
    /// A present, once everything given before it has been submitted
    /// (but queues held behind a value not there yet).
    Present(Box<dyn FnOnce() + Send>),
}

/// Whether every submission goes into the lane (`XEL_VK_DEFER=1`; off:
/// only those cut at a wait). Off by default: the title waits for its own
/// fences each frame, so it barely ran ahead (16-17 fps against 15.5 in
/// the world, run *-xel-lane) and loading took twice as long): the title's thread only hands its lists over, and
/// ours translates and submits them while the title makes its next frame.
pub(crate) fn deferring() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_DEFER").is_ok_and(|v| v.trim() == "1"))
}

/// `XEL_VK_HAND_OFF=1` (an experiment, off by default): a submission made
/// while the lane's thread runs a job goes into the lane, as with
/// [`deferring`], instead of waiting on the title's thread for the
/// recorder the lane holds (`record::RUNNER`; the lane's thread records
/// some 30 ms a frame in the world scene). The present then waits until
/// the lane has run all it can (what of a queue is behind a value not
/// there yet aside), so a frame shows what it showed before.
pub(crate) fn hand_off() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_HAND_OFF").is_ok_and(|v| v.trim() == "1"))
}

/// Presents the title may be ahead of ours by (`XEL_VK_LATENCY`, 1-4; 2).
fn latency() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("XEL_VK_LATENCY").ok().and_then(|v| v.trim().parse().ok()).filter(|n| (1..=4).contains(n)).unwrap_or(2))
}

/// Presents in the lane not yet run.
static PRESENTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Wakes a title thread held in [`present`].
static PRESENTED: Condvar = Condvar::new();

/// A job's lists, shared with our thread while it records a part of them
/// ahead with the lane's lock let go of ([`Ahead`]).
#[derive(Clone)]
struct Lists(std::sync::Arc<Vec<Recording>>);

// SAFETY: read only, and only by our thread (the title's threads only add
// jobs); the lists' pointers are to title objects that live while the
// lists are given.
unsafe impl Send for Lists {}
// SAFETY: as above.
unsafe impl Sync for Lists {}

impl Lists {
    fn new(lists: Vec<Recording>) -> Lists {
        Lists(std::sync::Arc::new(lists))
    }
}

impl std::ops::Deref for Lists {
    type Target = [Recording];
    fn deref(&self) -> &[Recording] {
        &self.0
    }
}

/// What of a `Work::Run` was recorded while it waited (`XEL_VK_OVERLAP`,
/// [`super::record::overlap`]): parts held, in order, each behind the wait
/// the one before ended at (the first behind the job's own); `from` of the
/// job is where what is not recorded yet starts.
#[derive(Default)]
struct Ahead {
    /// Whether the job may be recorded ahead (the switch, as it was when
    /// the lists were given).
    on: bool,
    /// An id to find the job again after recording a part without the lock.
    id: u64,
    parts: VecDeque<Held>,
    /// Every list recorded.
    all: bool,
}

impl Ahead {
    fn new() -> Ahead {
        static IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let on = super::record::overlap();
        Ahead { on, id: if on { IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) } else { 0 }, parts: VecDeque::new(), all: false }
    }
}

/// Work of one queue (the queue object's address).
struct Job {
    queue: usize,
    work: Work,
}

struct Lane {
    jobs: VecDeque<Job>,
    /// The queue whose job our thread is running (taken out of `jobs`).
    busy: Option<usize>,
}

impl Lane {
    /// Whether work of `queue` is in the lane (new work of it goes behind).
    fn holds(&self, queue: usize) -> bool {
        self.busy == Some(queue) || self.jobs.iter().any(|j| j.queue == queue)
    }

    fn empty(&self) -> bool {
        self.busy.is_none() && self.jobs.is_empty()
    }

    /// Whether the first job of `queue` waits for a value not there yet.
    fn stuck(&self, queue: usize) -> bool {
        self.busy != Some(queue)
            && self.jobs.iter().find(|j| j.queue == queue).is_some_and(|j| matches!(&j.work, Work::Run { wait: Some((w, _)), .. } if !met(w)))
    }

    /// The first job free to run: the oldest of its queue, not behind a
    /// value not there yet. Nothing after a present runs before it.
    fn next(&mut self) -> Option<Job> {
        let mut seen: Vec<usize> = Vec::new();
        for i in 0..self.jobs.len() {
            let j = &self.jobs[i];
            if matches!(j.work, Work::Present(_)) {
                let free = self.busy.is_none() && self.jobs.iter().take(i).all(|o| self.stuck(o.queue));
                return if free { self.jobs.remove(i) } else { None };
            }
            if seen.contains(&j.queue) || self.busy == Some(j.queue) {
                continue;
            }
            seen.push(j.queue);
            if let Work::Run { wait: Some((w, _)), .. } = &j.work
                && !met(w)
            {
                continue;
            }
            return self.jobs.remove(i);
        }
        None
    }

    /// A job to record a part of ahead ([`Ahead`]): the oldest run with
    /// lists not recorded, its queue stuck behind a value. Not past a queue
    /// operation done on the CPU (page moves): what is given after one
    /// reads title memory as it leaves it.
    fn to_prepare(&self) -> Option<(u64, Lists, (usize, usize))> {
        if !super::record::may_hold() {
            return None;
        }
        for j in &self.jobs {
            match &j.work {
                // (Until it has run: its moves change what is read.)
                Work::Call(_) | Work::Remap { .. } => return None,
                Work::Run { lists, from, ahead, .. } if ahead.on && !ahead.all && self.busy != Some(j.queue) => {
                    return Some((ahead.id, lists.clone(), *from));
                }
                _ => {}
            }
        }
        None
    }

    /// Takes a part recorded ahead into its job (`None`: the job's lists
    /// were all recorded with it).
    fn add_part(&mut self, id: u64, part: Held) {
        let Some(job) = self.jobs.iter_mut().find(|j| matches!(&j.work, Work::Run { ahead, .. } if ahead.id == id)) else {
            // (Only our thread takes jobs out: it is there.)
            unreachable!("a job recorded ahead left the lane");
        };
        let Work::Run { from, ahead, .. } = &mut job.work else { unreachable!() };
        match part.next() {
            Some((next, _)) => *from = next,
            None => ahead.all = true,
        }
        ahead.parts.push_back(part);
    }

    /// Records no more of a job ahead (a part failed to record).
    fn stop_ahead(&mut self, id: u64) {
        for j in &mut self.jobs {
            if let Work::Run { ahead, .. } = &mut j.work
                && ahead.id == id
            {
                ahead.on = false;
            }
        }
    }
}

/// Whether what `w` waits for is in memory, or will be when the GPU has
/// run what was submitted so far ([`super::record::met_by_order`]).
fn met(w: &ValueWait) -> bool {
    w.met() || super::gpu().is_some_and(|gpu| super::record::met_by_order(gpu, w, &[]))
}

static LANE: Mutex<Lane> = Mutex::new(Lane { jobs: VecDeque::new(), busy: None });
static WAKE: Condvar = Condvar::new();
/// Wakes [`drain`] when the lane empties.
static IDLE: Condvar = Condvar::new();

fn lane() -> std::sync::MutexGuard<'static, Lane> {
    LANE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Runs `lists` on the GPU, in order after what of `queue` is in the
/// lane, without waiting for any value they wait for.
pub(crate) fn submit(gpu: &'static Gpu, queue: usize, lists: &[&Recording]) {
    if deferring() {
        start(gpu);
    }
    {
        let began = std::time::Instant::now();
        let mut l = lane();
        if l.holds(queue) || deferring() || (hand_off() && l.busy.is_some()) {
            l.jobs.push_back(Job { queue, work: Work::Run { lists: Lists::new(lists.iter().map(|r| (*r).clone()).collect()), from: (0, 0), wait: None, ahead: Ahead::new() } });
            WAKE.notify_all();
            drop(l);
            super::timing::spot(super::timing::Spot::HandOff, began.elapsed());
            return;
        }
    }
    match run_part(gpu, lists, (0, 0)) {
        Ok(None) => {}
        Ok(Some((list, cmd, wait))) => {
            let rest: Vec<Recording> = lists[list..].iter().map(|r| (*r).clone()).collect();
            start(gpu);
            let mut l = lane();
            // In front of anything of the queue put behind it meanwhile.
            l.jobs.push_front(Job { queue, work: Work::Run { lists: Lists::new(rest), from: (0, cmd + 1), wait: Some((wait, std::time::Instant::now())), ahead: Ahead::new() } });
            WAKE.notify_all();
        }
        Err(e) => super::once("run", format_args!("a submission failed: {e:#}")),
    }
}

/// Sets `fence` to `value` once the work submitted before it has run
/// (behind what of `queue` is in the lane).
pub(crate) fn signal(queue: usize, fence: This, value: u64) {
    let mut l = lane();
    if l.holds(queue) {
        l.jobs.push_back(Job { queue, work: Work::Signal { fence: fence as usize, value } });
        WAKE.notify_all();
        return;
    }
    drop(l);
    super::completion::signal(fence, value);
}

/// Runs `f` once the GPU has run every submission made before it (behind
/// what of `queue` is in the lane), and holds the queue's later work until
/// it has: the title's page moves, which the work queued before them must
/// not see and the work after them must.
pub(crate) fn call(gpu: &'static Gpu, queue: usize, f: Box<dyn FnOnce() + Send>) {
    start(gpu);
    lane().jobs.push_back(Job { queue, work: Work::Call(f) });
    WAKE.notify_all();
}

/// `XEL_VK_PAGEMAP_WAIT=full`: the title's page moves wait on the lane's
/// thread for the GPU to have run everything submitted before them
/// ([`call`]), as before. Otherwise ([`remap`], the default) only the
/// GPU's binds wait, on the GPU's timeline. Full also with card copies
/// (`XEL_VK_CARD=1`), which bind pages of their own while moves are made.
pub(crate) fn pagemap_full() -> bool {
    static FULL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FULL.get_or_init(|| std::env::var("XEL_VK_PAGEMAP_WAIT").is_ok_and(|v| v.trim() == "full")) || super::cache::on()
}

/// The title's page moves (`CopyPageMappings`), in `queue`'s order without
/// a wait for the GPU: when the queue's work before them has been
/// submitted, `f` moves the CPU's pages and returns the GPU's binds
/// ([`crate::vk_memory::binds_of`]), which are queued on the GPU's
/// timeline behind every submission made so far, and every later
/// submission waits for them (`record::bind_in_order`). The work before
/// them reads the pages as they were; the work after, as they are now.
///
/// The CPU's writes that belong to the work before them and land once the
/// GPU has run it go first: textures copied back there land in the old
/// pages (the lane waits for those alone, [`super::images::landed_before_moving`]),
/// and value writes pending there no longer count for waits
/// ([`super::record::forget_writes_in`]). `ranges`: the title addresses
/// that move, `(va, bytes)`.
pub(crate) fn remap(gpu: &'static Gpu, queue: usize, ranges: Vec<(u64, u64)>, f: Box<dyn FnOnce() -> Vec<crate::vk_memory::Run> + Send>) {
    #[cfg(test)]
    if broken_order() {
        // The moves made at the call, out of the queue's order.
        let runs = f();
        let _ = super::record::bind_in_order(gpu, &runs);
        return;
    }
    start(gpu);
    lane().jobs.push_back(Job { queue, work: Work::Remap { ranges, f } });
    WAKE.notify_all();
}

/// Tests, `XEL_TEST_BREAK_PAGEMAP=1`: [`remap`] moves the pages at the
/// call, out of the queue's order (to see the ordering tests fail).
#[cfg(test)]
fn broken_order() -> bool {
    std::env::var("XEL_TEST_BREAK_PAGEMAP").is_ok_and(|v| v == "1")
}

/// The lane's time in page moves (`Call`s and `Remap`s): how many, their
/// total and the longest (from the job taken to the lane going on).
static MOVES: Mutex<(u64, std::time::Duration, std::time::Duration)> = Mutex::new((0, std::time::Duration::ZERO, std::time::Duration::ZERO));

/// The lane's time in page moves so far: count, total, longest.
pub(crate) fn page_moves_took() -> (u64, std::time::Duration, std::time::Duration) {
    *MOVES.lock().unwrap_or_else(|e| e.into_inner())
}

fn moved(took: std::time::Duration, full: bool) {
    let (n, total) = {
        let mut m = MOVES.lock().unwrap_or_else(|e| e.into_inner());
        m.0 += 1;
        m.1 += took;
        m.2 = m.2.max(took);
        (m.0, m.1)
    };
    if n.is_power_of_two() {
        tracing::info!(moves = n, this_ms = took.as_secs_f64() * 1e3, mean_ms = total.as_secs_f64() * 1e3 / n as f64, full, "lane: page moves (CopyPageMappings) took");
    }
}

/// Runs `f` (the present of a frame) once what was given before it has
/// been submitted; the title goes on unless it is more than [`latency`]
/// presents ahead.
pub(crate) fn present(gpu: &'static Gpu, f: Box<dyn FnOnce() + Send>) {
    if !deferring() {
        if hand_off() {
            let held = std::time::Instant::now();
            ran_all_it_can(std::time::Duration::from_millis(250));
            super::timing::held(held.elapsed());
        }
        return f();
    }
    use std::sync::atomic::Ordering::AcqRel;
    start(gpu);
    let mut l = lane();
    l.jobs.push_back(Job { queue: usize::MAX, work: Work::Present(f) });
    PRESENTS.fetch_add(1, AcqRel);
    WAKE.notify_all();
    let held = std::time::Instant::now();
    // Not for ever: a queue the lane holds may wait for a value the title
    // writes only later (then the lane is let to fall behind).
    while PRESENTS.load(std::sync::atomic::Ordering::Acquire) > latency() && held.elapsed() < std::time::Duration::from_millis(250) {
        l = PRESENTED.wait_timeout(l, std::time::Duration::from_millis(5)).unwrap_or_else(|e| e.into_inner()).0;
    }
    drop(l);
    super::timing::held(held.elapsed());
}

/// Whether the lane has nothing it could run now: its thread idle, and
/// each queue's work in it behind a value not there yet.
fn nothing_to_run(l: &Lane) -> bool {
    l.busy.is_none() && l.jobs.iter().all(|j| l.stuck(j.queue))
}

/// Waits (up to `limit`) until the lane has run what it can.
fn ran_all_it_can(limit: std::time::Duration) {
    let began = std::time::Instant::now();
    let mut l = lane();
    while !nothing_to_run(&l) && began.elapsed() < limit {
        l = PRESENTED.wait_timeout(l, std::time::Duration::from_millis(2)).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// Whether nothing is in the lane.
pub(crate) fn idle() -> bool {
    lane().empty()
}

/// Waits until the lane is empty (tests; things that must see all work).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn drain() {
    let mut l = lane();
    while !l.empty() {
        l = IDLE.wait(l).unwrap_or_else(|e| e.into_inner());
    }
}

fn start(gpu: &'static Gpu) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        std::thread::Builder::new().name("xel-lane".into()).spawn(move || serve(gpu)).expect("the lane's thread");
    });
}

fn serve(gpu: &'static Gpu) {
    let mut said = 0;
    loop {
        let job = {
            let mut l = lane();
            loop {
                if let Some(j) = l.next() {
                    l.busy = Some(j.queue);
                    break j;
                }
                if l.jobs.is_empty() {
                    IDLE.notify_all();
                    said = 0;
                    l = WAKE.wait(l).unwrap_or_else(|e| e.into_inner());
                } else if let Some((id, lists, from)) = l.to_prepare() {
                    // Behind values not there yet: meanwhile, record what
                    // waits (`XEL_VK_OVERLAP`), a part at a time (a job
                    // that can run goes first).
                    drop(l);
                    let refs: Vec<&Recording> = lists.iter().collect();
                    let began = std::time::Instant::now();
                    super::timing::event("lane: recording ahead begins, lists, from", refs.len() as u64, from.0 as u64);
                    let part = super::record::prepare(gpu, &refs, from);
                    super::timing::lane_run(began.elapsed());
                    l = lane();
                    match part {
                        Ok(Some(part)) => l.add_part(id, part),
                        // Not now (asked first: `to_prepare`).
                        Ok(None) => {}
                        Err(e) => {
                            super::once("ahead", format_args!("recording ahead failed: {e:#}"));
                            l.stop_ahead(id);
                        }
                    }
                } else {
                    // Behind values not there yet: look again shortly (the
                    // CPU writes them without telling us).
                    // One wait of a queue that has lasted long (each queue
                    // waits every frame for a value the title writes then:
                    // the lane is seldom empty, and that is no stall).
                    let mut seen: Vec<usize> = Vec::new();
                    for j in &l.jobs {
                        if seen.contains(&j.queue) {
                            continue;
                        }
                        seen.push(j.queue);
                        if let Work::Run { wait: Some((w, began)), lists, .. } = &j.work {
                            let s = began.elapsed().as_secs() / 10;
                            if s > said && !met(w) {
                                said = s;
                                let behind = l.jobs.iter().filter(|o| o.queue == j.queue).count() - 1;
                                tracing::warn!(seconds = s * 10, queue = format_args!("{:#x}", j.queue), lists = lists.len(), behind, "vulkan: a queue still waits for a value in memory: {}", w.describe());
                            }
                        }
                    }
                    if seen.is_empty() {
                        said = 0;
                    }
                    l = WAKE.wait_timeout(l, std::time::Duration::from_micros(200)).unwrap_or_else(|e| e.into_inner()).0;
                }
            }
        };
        let queue = job.queue;
        match job.work {
            Work::Signal { fence, value } => super::completion::signal(fence as This, value),
            Work::Call(f) => {
                let began = std::time::Instant::now();
                super::timing::event("lane: a call begins, queue", queue as u64, 0);
                super::record::wait_for(gpu, super::record::submitted());
                super::timing::event("lane: a call's wait for the GPU ends, queue", queue as u64, 0);
                f();
                super::timing::event("lane: a call ends, queue", queue as u64, 0);
                moved(began.elapsed(), true);
            }
            Work::Remap { ranges, f } => {
                let began = std::time::Instant::now();
                super::timing::event("lane: page moves begin, queue", queue as u64, 0);
                let (n, waited) = super::images::landed_before_moving(gpu, &ranges, || {
                    super::record::forget_writes_in(&ranges);
                    let runs = f();
                    if !runs.is_empty()
                        && let Err(e) = super::record::bind_in_order(gpu, &runs)
                    {
                        tracing::error!("binding title memory on the GPU: {e:#}");
                    }
                    runs.len()
                });
                if waited {
                    super::timing::event("lane: page moves waited for textures copied back there, queue", queue as u64, 0);
                }
                super::timing::event("lane: page moves end, queue, runs", queue as u64, n as u64);
                moved(began.elapsed(), false);
            }
            Work::Present(f) => {
                f();
                PRESENTS.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                PRESENTED.notify_all();
            }
            Work::Run { lists, mut from, wait, mut ahead } => {
                if let Some((w, began)) = wait {
                    waited(&w, began, queue);
                }
                // What was recorded ahead goes first, each part once the
                // wait before it is met.
                let mut gate = None;
                while let Some(part) = ahead.parts.pop_front() {
                    let next = part.next();
                    super::timing::event("lane: a part recorded ahead is submitted, queue", queue as u64, 0);
                    if let Err(e) = super::record::submit_held(gpu, part) {
                        super::once("run", format_args!("a submission failed: {e:#}"));
                    }
                    if let Some((_, Some(w))) = next
                        && !met(&w)
                    {
                        gate = Some(w);
                        break;
                    }
                }
                if let Some(w) = gate {
                    // Behind a wait again: back in front of the queue's work.
                    lane().jobs.push_front(Job { queue, work: Work::Run { lists, from, wait: Some((w, std::time::Instant::now())), ahead } });
                } else if !ahead.all {
                    let refs: Vec<&Recording> = lists.iter().collect();
                    let began = std::time::Instant::now();
                    super::timing::event("lane: a run begins, queue, lists", queue as u64, refs.len() as u64);
                    let ran = run_part(gpu, &refs, from);
                    super::timing::lane_run(began.elapsed());
                    super::timing::event("lane: a run ends, queue, cut", queue as u64, u64::from(matches!(ran, Ok(Some(_)))));
                    drop(refs);
                    match ran {
                        Ok(Some((list, cmd, w))) => {
                            // Cut again: back in front of the queue's work.
                            from = (list, cmd + 1);
                            let rest = Job { queue, work: Work::Run { lists, from, wait: Some((w, std::time::Instant::now())), ahead } };
                            lane().jobs.push_front(rest);
                        }
                        Ok(None) => {}
                        Err(e) => super::once("run", format_args!("a submission failed: {e:#}")),
                    }
                }
            }
        }
        lane().busy = None;
        // (A present may wait for the lane to have run what it can.)
        PRESENTED.notify_all();
    }
}

/// Says how long the lane's waits for values took (the first ones).
fn waited(w: &ValueWait, began: std::time::Instant, queue: usize) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static WAITS: AtomicU64 = AtomicU64::new(0);
    static TOTAL_US: AtomicU64 = AtomicU64::new(0);
    let n = WAITS.fetch_add(1, Relaxed);
    let took = began.elapsed();
    let total = TOTAL_US.fetch_add(took.as_micros() as u64, Relaxed) + took.as_micros() as u64;
    if n < 8 || n.is_power_of_two() || took.as_millis() >= 500 {
        tracing::info!(waits = n + 1, this_ms = took.as_secs_f64() * 1e3, all_s = total as f64 / 1e6, queue = format_args!("{queue:#x}"), "vulkan: the lane went on past a value in memory: {}", w.describe());
    }
}
