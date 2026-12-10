//! Where the submitting thread's time goes, per frame: the breakdown the
//! first performance runs read (`XCL_VK_TIMING=0` turns the line off).
//! Each second a line `vulkan time per frame (ms): ...` is logged.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    /// Title texture contents checked and uploaded.
    Textures,
    /// Descriptor heaps mirrored from title memory.
    Descriptors,
    /// Lists replayed into the command buffer (descriptors not counted).
    Record,
    /// Waiting for the GPU to finish a submission.
    Wait,
    /// Presenting.
    Present,
}

const PHASES: usize = 5;
const NAMES: [&str; PHASES] = ["textures", "descriptors", "record", "gpu wait", "present"];

static NANOS: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
static SUBMITS: AtomicU64 = AtomicU64::new(0);
/// GPU time of title submissions (their timestamps), and of the waits
/// charged to [`Phase::Wait`] those for memory values.
static GPU_BUSY: AtomicU64 = AtomicU64::new(0);
static VALUE_WAITS: AtomicU64 = AtomicU64::new(0);

/// Time the title's threads spent in our ExecuteCommandLists and Present,
/// and of that held back for the lane ([`super::lane::present`]): what is
/// left of a frame is the title's own.
static TITLE_CALLS: AtomicU64 = AtomicU64::new(0);
static HELD: AtomicU64 = AtomicU64::new(0);

pub(crate) fn title_call(d: Duration) {
    TITLE_CALLS.fetch_add(d.as_nanos() as u64, Relaxed);
}

pub(crate) fn held(d: Duration) {
    HELD.fetch_add(d.as_nanos() as u64, Relaxed);
}

/// From an event asked for a fence value not reached (or a blocking wait
/// for one) to the value set: the longest the title waited for the GPU.
static FENCE_WAITS: AtomicU64 = AtomicU64::new(0);
static FENCE_WAIT_COUNT: AtomicU64 = AtomicU64::new(0);

/// Time the lane's thread spent recording and submitting (the rest of
/// the phases' total was on the title's submitting threads).
static LANE_RUNS: AtomicU64 = AtomicU64::new(0);

/// Time and slots of the heap mirrored ahead of its sync
/// (`heaps::presync`), outside any submission's phases.
static PRESYNC: AtomicU64 = AtomicU64::new(0);
static PRESYNC_SLOTS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn presync(d: Duration, slots: u32) {
    PRESYNC.fetch_add(d.as_nanos() as u64, Relaxed);
    PRESYNC_SLOTS.fetch_add(u64::from(slots), Relaxed);
}

pub(crate) fn lane_run(d: Duration) {
    LANE_RUNS.fetch_add(d.as_nanos() as u64, Relaxed);
}

pub(crate) fn fence_wait(d: Duration) {
    FENCE_WAITS.fetch_add(d.as_nanos() as u64, Relaxed);
    FENCE_WAIT_COUNT.fetch_add(1, Relaxed);
}

/// `XCL_VK_TIMELINE=<frame>[:<frames>]`: what the title's threads and ours
/// did in those frames (3), with the time of each event, logged when they
/// are over: where a frame's time goes between the title's submits, our
/// recording, and the GPU reaching the title's fences.
fn timeline_wanted() -> Option<(u64, u64)> {
    static W: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    *W.get_or_init(|| {
        let v = std::env::var("XCL_VK_TIMELINE").ok()?;
        let (f, n) = v.split_once(':').unwrap_or((&v, "3"));
        Some((f.trim().parse().ok()?, n.trim().parse().ok()?))
    })
}

type Event = (Instant, u64, &'static str, u64, u64);
static EVENTS: Mutex<Vec<Event>> = Mutex::new(Vec::new());

/// Notes an event of the timeline (nothing unless a frame of it is on).
pub(crate) fn event(what: &'static str, a: u64, b: u64) {
    let Some((first, n)) = timeline_wanted() else { return };
    let frame = crate::queue::frames_now();
    if frame < first || frame >= first + n {
        return;
    }
    // SAFETY: gettid has no preconditions.
    let thread = unsafe { libc::syscall(libc::SYS_gettid) } as u64;
    EVENTS.lock().unwrap_or_else(|e| e.into_inner()).push((Instant::now(), thread, what, a, b));
}

/// At a present: logs the timeline once its frames are over.
fn timeline_frame() {
    let Some((first, n)) = timeline_wanted() else { return };
    if crate::queue::frames_now() < first + n {
        return;
    }
    let events = std::mem::take(&mut *EVENTS.lock().unwrap_or_else(|e| e.into_inner()));
    let Some(start) = events.first().map(|e| e.0) else { return };
    let mut text = format!("vulkan: timeline of frames {first}..{} (ms, thread, event)", first + n);
    for (at, thread, what, a, b) in events {
        text += &format!("\n  {:9.3} t{thread} {what} {a:#x} {b}", at.duration_since(start).as_secs_f64() * 1e3);
    }
    tracing::info!("{text}");
}

/// A submission's time on the GPU.
pub(crate) fn gpu_busy(d: Duration) {
    GPU_BUSY.fetch_add(d.as_nanos() as u64, Relaxed);
}

/// Of [`Phase::Wait`]: a wait for a memory value.
pub(crate) fn value_wait(d: Duration) {
    VALUE_WAITS.fetch_add(d.as_nanos() as u64, Relaxed);
}

pub(crate) fn add(phase: Phase, d: Duration) {
    NANOS[phase as usize].fetch_add(d.as_nanos() as u64, Relaxed);
}

/// Runs `f`, its time charged to `phase`.
pub(crate) fn time<T>(phase: Phase, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let r = f();
    add(phase, start.elapsed());
    r
}

/// Parts inside the phases, timed and counted (where the descriptor and
/// texture time goes); logged on a second line.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Part {
    /// Slots written into the mirror heaps.
    SlotWrite,
    /// The texture views those writes asked for (creation and loading).
    TextureView,
    /// Images made.
    Make,
    /// Uploads: reading title memory, detiling, recording the copy.
    Upload,
    /// Of the uploads: reading title memory.
    UploadRead,
    /// `vkGetDescriptorEXT`.
    GetDescriptor,
    /// Scans of tracked memory for title writes (`dirty::poll*`).
    Poll,
    /// Texture checks of `images::recheck` once a frame (fingerprints).
    Fingerprint,
    /// Texture checks of `images::recheck` for writes the kernel saw.
    KernelCheck,
    /// Card copies of title pages looked at, filled, bound (`cache::prepare`).
    Card,
    /// Of the slot writes, sampled ([`sampled`]): reading and parsing the
    /// record (`descriptor::view`), finding it made before, telling the
    /// images the slot shows, writing the arrays.
    SlotView,
    SlotFind,
    SlotShown,
    SlotPut,
    /// Of the texture views, sampled: finding the image, loading it
    /// (`images::load`), the view.
    TexFind,
    TexLoad,
    TexView,
    /// Of the write scans, those before every submission (`poll_eager`).
    PollEager,
    /// Waiting for (and helping with) texture bytes the worker threads
    /// still write: at the end of a heap sync or texture recheck, or
    /// before a submission (`ahead::wait_fills`, `ahead::take`).
    UploadWait,
}

const PARTS: usize = 19;
const PART_NAMES: [&str; PARTS] = ["slot writes", "texture views", "images made", "uploads", "upload reads", "get descriptor", "write scans", "fingerprints", "kernel checks", "card copies", "~slot view", "~slot find", "~slot shown", "~slot put", "~tex find", "~tex load", "~tex view", "eager scans", "upload waits"];
static PART_NANOS: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];
static PART_COUNT: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];
static UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);

/// Runs `f`, its time and one call charged to `part`.
pub(crate) fn part<T>(part: Part, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let r = f();
    PART_NANOS[part as usize].fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
    PART_COUNT[part as usize].fetch_add(1, Relaxed);
    r
}

/// [`part`] for one call in [`SAMPLE`], charged that many times over: for
/// calls too short and many to time each (the clock costs ~20 ns a
/// reading). Parts named with `~` in the line are so estimated.
pub(crate) fn sampled<T>(part: Part, f: impl FnOnce() -> T) -> T {
    thread_local! {
        static N: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    let n = N.with(|c| {
        let n = c.get().wrapping_add(1);
        c.set(n);
        n
    });
    if n % SAMPLE != 0 {
        return f();
    }
    let start = Instant::now();
    let r = f();
    PART_NANOS[part as usize].fetch_add(start.elapsed().as_nanos() as u64 * u64::from(SAMPLE), Relaxed);
    PART_COUNT[part as usize].fetch_add(u64::from(SAMPLE), Relaxed);
    r
}

const SAMPLE: u32 = 64;

/// Charges `d` and `calls` calls to `part`: for many short calls timed
/// together (the clock costs some 20 ns a reading).
pub(crate) fn part_add(part: Part, d: Duration, calls: u64) {
    PART_NANOS[part as usize].fetch_add(d.as_nanos() as u64, Relaxed);
    PART_COUNT[part as usize].fetch_add(calls, Relaxed);
}

/// Times [`Part`] `part` until dropped.
pub(crate) struct PartGuard(Part, Instant);

pub(crate) fn part_guard(part: Part) -> PartGuard {
    PartGuard(part, Instant::now())
}

impl Drop for PartGuard {
    fn drop(&mut self) {
        PART_NANOS[self.0 as usize].fetch_add(self.1.elapsed().as_nanos() as u64, Relaxed);
        PART_COUNT[self.0 as usize].fetch_add(1, Relaxed);
    }
}

pub(crate) fn uploaded(bytes: u64) {
    UPLOAD_BYTES.fetch_add(bytes, Relaxed);
}

fn parts_line(frames: u64) -> String {
    let f = frames.max(1) as f64;
    let parts: Vec<String> = (0..PARTS)
        .map(|i| format!("{} {:.2} ms x{:.0}", PART_NAMES[i], PART_NANOS[i].swap(0, Relaxed) as f64 / 1e6 / f, PART_COUNT[i].swap(0, Relaxed) as f64 / f))
        .collect();
    // Descriptor slots told by marks and found changed with none (since the last line).
    static LAST: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];
    #[cfg(not(windows))]
    let (taken, unmarked) = (xl_nt::marks::TAKEN.load(Relaxed), super::heaps::UNMARKED.load(Relaxed));
    #[cfg(windows)]
    let (taken, unmarked) = (0, 0);
    let (taken, unmarked) = (taken - LAST[0].swap(taken, Relaxed), unmarked - LAST[1].swap(unmarked, Relaxed));
    format!(
        "{}, uploaded {:.1} MB, marked slots {:.0}, unmarked {:.0}",
        parts.join(", "),
        UPLOAD_BYTES.swap(0, Relaxed) as f64 / 1e6 / f,
        taken as f64 / f,
        unmarked as f64 / f
    )
}

/// `XCL_VK_COUNTS=1`: events of the replay counted by where they happened
/// (passes ended, barriers, passes begun), logged each second per frame.
pub(crate) fn counts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_VK_COUNTS").is_ok_and(|v| v == "1"))
}

static COUNTS: std::sync::Mutex<Option<std::collections::HashMap<(&'static str, u32), u64>>> = std::sync::Mutex::new(None);

/// Counts `what` at `line` (with [`counts_on`]).
pub(crate) fn counted(what: &'static str, line: u32) {
    if counts_on() {
        *COUNTS.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).entry((what, line)).or_default() += 1;
    }
}

/// The counts per frame of `frames`, most first; they start again.
fn counts_line(frames: u64) -> String {
    let taken = COUNTS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut v: Vec<_> = taken.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    let f = frames.max(1) as f64;
    v.iter().map(|((w, l), n)| format!("{w}:{l} {:.0}", *n as f64 / f)).collect::<Vec<_>>().join(", ")
}

pub(crate) fn submitted() {
    SUBMITS.fetch_add(1, Relaxed);
}

/// The totals since the last take, as milliseconds per frame of `frames`,
/// and submissions per frame; the counters start again.
pub(crate) fn take(frames: u64) -> ([f64; PHASES], f64) {
    let f = frames.max(1) as f64;
    let ms = std::array::from_fn(|i| NANOS[i].swap(0, Relaxed) as f64 / 1e6 / f);
    (ms, SUBMITS.swap(0, Relaxed) as f64 / f)
}

/// One line: each phase's ms per frame, the sum, submissions per frame.
pub(crate) fn line(ms: &[f64; PHASES], submits: f64) -> String {
    let parts: Vec<String> = NAMES.iter().zip(ms).map(|(n, v)| format!("{n} {v:.2}")).collect();
    format!("{}, total {:.2}, submissions {submits:.1}", parts.join(", "), ms.iter().sum::<f64>())
}

/// Called at each present: logs the line once a second.
pub(crate) fn frame() {
    static LAST: Mutex<Option<(Instant, u64)>> = Mutex::new(None);
    timeline_frame();
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| std::env::var("XCL_VK_TIMING").is_ok_and(|v| v == "0")) {
        return;
    }
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let (since, frames) = last.get_or_insert((Instant::now(), 0));
    *frames += 1;
    if since.elapsed() >= Duration::from_secs(1) {
        let (ms, submits) = take(*frames);
        let f = (*frames).max(1) as f64;
        let (busy, values) = (GPU_BUSY.swap(0, Relaxed) as f64 / 1e6 / f, VALUE_WAITS.swap(0, Relaxed) as f64 / 1e6 / f);
        tracing::info!(target: "fps", "vulkan time per frame (ms): {}; gpu busy {busy:.2}, of the wait for memory values {values:.2}", line(&ms, submits));
        let per = |a: &AtomicU64| a.swap(0, Relaxed) as f64 / 1e6 / (*frames).max(1) as f64;
        let (calls, held) = (per(&TITLE_CALLS), per(&HELD));
        let (fences, fence_count) = (per(&FENCE_WAITS), FENCE_WAIT_COUNT.swap(0, Relaxed) as f64 / f);
        tracing::info!(target: "fps", "title thread per frame (ms): in our calls {calls:.2}, of that held for the lane {held:.2}, lane {}, fences asked for to set {fences:.2} x{fence_count:.1}, lane thread busy {:.2}, slots mirrored ahead {:.2} x{:.0}", if super::lane::deferring() { "on" } else { "off" }, per(&LANE_RUNS), per(&PRESYNC), PRESYNC_SLOTS.swap(0, Relaxed) as f64 / f);
        tracing::info!(target: "fps", "vulkan parts per frame: {}", parts_line(*frames));
        if let Some(card) = super::cache::line() {
            tracing::info!(target: "fps", "vulkan {card}");
        }
        if counts_on() {
            tracing::info!(target: "fps", "vulkan counts per frame: {}", counts_line(*frames));
        }
        *last = Some((Instant::now(), 0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Times charged to phases come out per frame, in milliseconds, and
    /// the counters start again after a take.
    #[test]
    fn phases_come_out_per_frame() {
        let _ = take(1);
        add(Phase::Descriptors, Duration::from_millis(30));
        add(Phase::Wait, Duration::from_millis(10));
        add(Phase::Wait, Duration::from_millis(10));
        submitted();
        submitted();
        let (ms, submits) = take(10);
        assert_eq!(ms, [0.0, 3.0, 0.0, 2.0, 0.0]);
        assert_eq!(submits, 0.2);
        assert_eq!(line(&ms, submits), "textures 0.00, descriptors 3.00, record 0.00, gpu wait 2.00, present 0.00, total 5.00, submissions 0.2");
        assert_eq!(take(1), ([0.0; PHASES], 0.0));
    }
}
