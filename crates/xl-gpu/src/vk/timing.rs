//! Where the submitting thread's time goes, per frame: the breakdown the
//! first performance runs read (`XEL_VK_TIMING=0` turns the line off).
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

#[cfg(test)]
thread_local! {
    /// A test thread's own phase times and submissions ([`counted_here`]):
    /// [`add`], [`submitted`] and [`take`] on it count there, not in the
    /// process's, which the other tests running add to meanwhile.
    static HERE: std::cell::RefCell<Option<([u64; PHASES], u64)>> = const { std::cell::RefCell::new(None) };
}

/// The thread's own counts ([`HERE`]), if it keeps them.
#[cfg(test)]
fn here<R>(f: impl FnOnce(&mut ([u64; PHASES], u64)) -> R) -> Option<R> {
    HERE.with_borrow_mut(|h| h.as_mut().map(f))
}

#[cfg(not(test))]
fn here<R>(_: impl FnOnce(&mut ([u64; PHASES], u64)) -> R) -> Option<R> {
    None
}

/// From now on this test thread counts its phase times and submissions
/// apart from the other tests'.
#[cfg(test)]
pub(crate) fn counted_here() {
    HERE.set(Some(([0; PHASES], 0)));
}
/// GPU time of title submissions (their timestamps), and of the waits
/// charged to [`Phase::Wait`] those for memory values.
static GPU_BUSY: AtomicU64 = AtomicU64::new(0);
static VALUE_WAITS: AtomicU64 = AtomicU64::new(0);

/// Time the title's threads spent in our ExecuteCommandLists and Present,
/// and of that held back for the lane ([`super::lane::present`]): what is
/// left of a frame is the title's own.
static TITLE_CALLS: AtomicU64 = AtomicU64::new(0);
static HELD: AtomicU64 = AtomicU64::new(0);

thread_local! {
    /// Whether this thread is in one of the title's calls ([`TitleCall`]).
    static IN_CALL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static TID: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Of [`TITLE_CALLS`]: the phases charged on the title's threads while in
/// those calls (the rest of the phases' time was on the lane's thread).
static TITLE_PHASES: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];

/// Spots timed that no phase holds (or that are parts of one), for the
/// breakdown of the title's calls.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Spot {
    /// Waiting for the recorder (`record::RUNNER`), which one submission
    /// at a time holds: the lane's thread, another title thread.
    RecorderLock,
    /// Handing lists to the lane: its lock, and the lists copied.
    HandOff,
    /// Textures copied back into title memory at a present
    /// (`images::write_back`: a GPU round trip, or with
    /// `XEL_VK_TEXBACK_ASYNC` on, the copies recorded and submitted).
    WriteBack,
    /// Of the present: the swapchain image acquired.
    Acquire,
    /// Of the present: waiting for the GPU to run the copy to the
    /// swapchain image (behind everything submitted before it).
    CopyWait,
}

const SPOTS: usize = 5;
static TITLE_SPOTS: [AtomicU64; SPOTS] = [const { AtomicU64::new(0) }; SPOTS];
/// The same spots outside the title's calls (the lane's thread).
static OTHER_SPOTS: [AtomicU64; SPOTS] = [const { AtomicU64::new(0) }; SPOTS];

fn in_call() -> bool {
    IN_CALL.with(std::cell::Cell::get)
}

/// Charges `d` to `spot`, in the title's calls or out of them.
pub(crate) fn spot(spot: Spot, d: Duration) {
    let to = if in_call() { &TITLE_SPOTS } else { &OTHER_SPOTS };
    to[spot as usize].fetch_add(d.as_nanos() as u64, Relaxed);
}

/// Runs `f`, its time charged to `s`.
pub(crate) fn spotted<T>(s: Spot, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let r = f();
    spot(s, start.elapsed());
    r
}

/// Each title thread's time in its calls (thread id, ns).
static BY_THREAD: Mutex<Vec<(u64, u64, u64)>> = Mutex::new(Vec::new());

/// One of the title's calls into us (`ExecuteCommandLists`, `PresentX`),
/// timed until dropped: [`TITLE_CALLS`], the thread's share, and the
/// entry `name` of `XEL_CALL_TIMES`' table.
pub(crate) struct TitleCall {
    began: Instant,
    outer: bool,
    name: &'static std::sync::OnceLock<Option<usize>>,
    label: &'static str,
}

impl TitleCall {
    pub(crate) fn begin(label: &'static str, name: &'static std::sync::OnceLock<Option<usize>>) -> Self {
        let outer = !IN_CALL.with(|c| c.replace(true));
        TitleCall { began: Instant::now(), outer, name, label }
    }
}

impl Drop for TitleCall {
    fn drop(&mut self) {
        let d = self.began.elapsed();
        if !self.outer {
            return;
        }
        IN_CALL.with(|c| c.set(false));
        let ns = d.as_nanos() as u64;
        TITLE_CALLS.fetch_add(ns, Relaxed);
        let tid = TID.with(|t| {
            if t.get() == 0 {
                // SAFETY: gettid has no preconditions.
                t.set(unsafe { libc::syscall(libc::SYS_gettid) } as u64);
            }
            t.get()
        });
        {
            let mut b = BY_THREAD.lock().unwrap_or_else(|e| e.into_inner());
            match b.iter_mut().find(|e| e.0 == tid) {
                Some(e) => {
                    e.1 += ns;
                    e.2 += 1;
                }
                None => b.push((tid, ns, 1)),
            }
        }
        #[cfg(not(windows))]
        if xl_nt::calltimes::on() {
            xl_nt::calltimes::charge(xl_nt::calltimes::named(self.name, self.label), d);
        }
        #[cfg(windows)]
        let _ = (self.name, self.label);
    }
}

/// The title's calls per frame of `frames`, broken down so the parts sum
/// to the whole: the phases on the title's threads, the spots no phase
/// holds, and what is left (`other`); then each thread's share, and the
/// spots outside the title's calls. The counters start again.
fn title_calls_line(frames: u64, calls: f64, held: f64) -> String {
    let f = frames.max(1) as f64;
    let ms = |a: &AtomicU64| a.swap(0, Relaxed) as f64 / 1e6 / f;
    let phases: Vec<f64> = TITLE_PHASES.iter().map(ms).collect();
    let spots: Vec<f64> = TITLE_SPOTS.iter().map(ms).collect();
    let others: Vec<f64> = OTHER_SPOTS.iter().map(ms).collect();
    let [textures, descriptors, record, wait, present] = [phases[0], phases[1], phases[2], phases[3], phases[4]];
    let [lock, hand_off, write_back, acquire, copy_wait] = [spots[0], spots[1], spots[2], spots[3], spots[4]];
    let work = textures + descriptors + record + hand_off + write_back;
    let waits = wait + lock + held;
    let other = calls - work - waits - present;
    let mut threads = std::mem::take(&mut *BY_THREAD.lock().unwrap_or_else(|e| e.into_inner()));
    threads.sort_by(|a, b| b.1.cmp(&a.1));
    let threads: Vec<String> = threads.iter().take(6).map(|(t, ns, n)| format!("t{t} {:.2} x{:.1}", *ns as f64 / 1e6 / f, *n as f64 / f)).collect();
    format!(
        "title calls per frame (ms): {calls:.2} = work {work:.2} (textures {textures:.2}, descriptors {descriptors:.2}, record {record:.2}, lane hand-off {hand_off:.2}, texture write-back {write_back:.2}) + waits {waits:.2} (gpu {wait:.2}, recorder lock {lock:.2}, held for the lane {held:.2}) + present {present:.2} (of that acquire {acquire:.2}, copy wait {copy_wait:.2}) + other {other:.2}; by thread: {}; outside the title's calls: recorder lock {:.2}, hand-off {:.2}, write-back {:.2}",
        threads.join(", "),
        others[0],
        others[1],
        others[2],
    )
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

/// Time spent mirroring descriptor tables on the title's threads as they
/// are filled (`heaps::table_filled`), and the slots that changed.
static FILLED: AtomicU64 = AtomicU64::new(0);
static FILLED_SLOTS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn fill_mirrored(d: Duration, slots: u32) {
    FILLED.fetch_add(d.as_nanos() as u64, Relaxed);
    FILLED_SLOTS.fetch_add(u64::from(slots), Relaxed);
}

pub(crate) fn lane_run(d: Duration) {
    LANE_RUNS.fetch_add(d.as_nanos() as u64, Relaxed);
}

pub(crate) fn fence_wait(d: Duration) {
    FENCE_WAITS.fetch_add(d.as_nanos() as u64, Relaxed);
    FENCE_WAIT_COUNT.fetch_add(1, Relaxed);
}

/// `XEL_VK_TIMELINE=<frame>[:<frames>]`: what the title's threads and ours
/// did in those frames (3), with the time of each event, logged when they
/// are over: where a frame's time goes between the title's submits, our
/// recording, and the GPU reaching the title's fences.
fn timeline_wanted() -> Option<(u64, u64)> {
    static W: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    *W.get_or_init(|| {
        let v = std::env::var("XEL_VK_TIMELINE").ok()?;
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
    if here(|h| h.0[phase as usize] += d.as_nanos() as u64).is_none() {
        NANOS[phase as usize].fetch_add(d.as_nanos() as u64, Relaxed);
    }
    if in_call() {
        TITLE_PHASES[phase as usize].fetch_add(d.as_nanos() as u64, Relaxed);
    }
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
    /// Textures prepared ahead (`texahead`): taken by the lane (its time
    /// there, the copy recorded), and prepared by their threads (theirs).
    AheadTaken,
    AheadPrepared,
    /// Images made by the lane with none prepared (counted, no time).
    AheadMissed,
}

const PARTS: usize = 22;
const PART_NAMES: [&str; PARTS] = ["slot writes", "texture views", "images made", "uploads", "upload reads", "get descriptor", "write scans", "fingerprints", "kernel checks", "card copies", "~slot view", "~slot find", "~slot shown", "~slot put", "~tex find", "~tex load", "~tex view", "eager scans", "upload waits", "ahead taken", "ahead prepared", "ahead missed"];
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

/// The parts line of `frames` frames now (benchmarks); they start again.
#[cfg(test)]
pub(crate) fn parts_for_test(frames: u64) -> String {
    parts_line(frames)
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
    let a = super::texahead::counts_since();
    format!(
        "{}, uploaded {:.1} MB, marked slots {:.0}, unmarked {:.0}, textures ahead (XEL_VK_TEX_AHEAD=0: off): offered {:.0} prepared {:.0} taken {:.0} written again {:.0} dropped {:.0} over budget {:.0} not in time {:.0}",
        parts.join(", "),
        UPLOAD_BYTES.swap(0, Relaxed) as f64 / 1e6 / f,
        taken as f64 / f,
        unmarked as f64 / f,
        a[0] as f64 / f,
        a[1] as f64 / f,
        a[2] as f64 / f,
        a[3] as f64 / f,
        a[4] as f64 / f,
        a[5] as f64 / f,
        a[6] as f64 / f
    ) + &transfer_words(f)
}

/// The transfer queue's uploads (`XEL_VK_TRANSFER_QUEUE=1`) a frame, if any.
fn transfer_words(f: f64) -> String {
    let t = super::transfer::counts_since();
    if t == [0; 3] {
        return String::new();
    }
    format!(", transfer queue: uploads {:.0} {:.1} MB batches {:.1}", t[0] as f64 / f, t[1] as f64 / 1e6 / f, t[2] as f64 / f)
}

/// `XEL_VK_COUNTS=1`: events of the replay counted by where they happened
/// (passes ended, barriers, passes begun), logged each second per frame.
pub(crate) fn counts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_COUNTS").is_ok_and(|v| v == "1"))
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
    if here(|h| h.1 += 1).is_none() {
        SUBMITS.fetch_add(1, Relaxed);
    }
}

/// The totals since the last take, as milliseconds per frame of `frames`,
/// and submissions per frame; the counters start again.
pub(crate) fn take(frames: u64) -> ([f64; PHASES], f64) {
    let f = frames.max(1) as f64;
    let (nanos, submits) = here(std::mem::take).unwrap_or_else(|| (std::array::from_fn(|i| NANOS[i].swap(0, Relaxed)), SUBMITS.swap(0, Relaxed)));
    (nanos.map(|n| n as f64 / 1e6 / f), submits as f64 / f)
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
    if *OFF.get_or_init(|| std::env::var("XEL_VK_TIMING").is_ok_and(|v| v == "0")) {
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
        tracing::info!(target: "fps", "title thread per frame (ms): in our calls {calls:.2}, of that held for the lane {held:.2}, lane {}, fences asked for to set {fences:.2} x{fence_count:.1}, lane thread busy {:.2}, slots mirrored ahead {:.2} x{:.0}, at table fills {:.2} x{:.0} ({} of {} fills)", if super::lane::deferring() { "on" } else { "off" }, per(&LANE_RUNS), per(&PRESYNC), PRESYNC_SLOTS.swap(0, Relaxed) as f64 / f, per(&FILLED), FILLED_SLOTS.swap(0, Relaxed) as f64 / f, super::tablefill::MIRRORED.swap(0, Relaxed), super::tablefill::SEEN.swap(0, Relaxed));
        tracing::info!(target: "fps", "{}", title_calls_line(*frames, calls, held));
        tracing::info!(target: "fps", "vulkan parts per frame: {}", parts_line(*frames));
        tracing::info!(target: "fps", "vulkan {}; {}; {}", crate::streamed::line(*frames), crate::texevents::line(*frames), crate::mips::line(*frames));
        if let Some(card) = super::cache::line() {
            tracing::info!(target: "fps", "vulkan {card}");
        }
        if let Some(feed) = crate::heapfeed::line() {
            tracing::info!(target: "fps", "vulkan {feed}");
        }
        if let Some(back) = super::images::texback_line(*frames) {
            tracing::info!(target: "fps", "{back}");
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

    /// The title's calls broken down: phases and spots charged on a title
    /// thread in a call go to it (and only those: a phase outside a call is
    /// the lane's), what is not timed is `other`, and the parts sum to the
    /// whole.
    #[test]
    fn title_calls_break_down_into_parts_that_sum_to_them() {
        static NAME: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        let ms = Duration::from_millis;
        let tid = std::thread::spawn(move || {
            // Outside a call: not the title's.
            add(Phase::Descriptors, ms(50));
            spot(Spot::RecorderLock, ms(7));
            let call = TitleCall::begin("test call", &NAME);
            {
                // A call inside the call counts once.
                let _inner = TitleCall::begin("test call", &NAME);
                add(Phase::Record, ms(3));
            }
            spot(Spot::RecorderLock, ms(2));
            spot(Spot::CopyWait, ms(1));
            add(Phase::Present, ms(4));
            std::thread::sleep(ms(20));
            drop(call);
            // SAFETY: gettid has no preconditions.
            unsafe { libc::syscall(libc::SYS_gettid) as u64 }
        })
        .join()
        .unwrap();
        let calls = TITLE_CALLS.swap(0, Relaxed) as f64 / 1e6;
        assert!(calls >= 20.0, "the call's time: {calls}");
        let line = title_calls_line(1, calls, 0.0);
        let num = |after: &str| -> f64 {
            let at = line.find(after).unwrap_or_else(|| panic!("{after} in {line}")) + after.len();
            line[at..].split(|c: char| c != '.' && !c.is_ascii_digit() && c != '-').next().unwrap().parse().unwrap()
        };
        assert_eq!(num("record "), 3.0);
        assert_eq!(num("descriptors "), 0.0, "the phase outside the call is not the title's");
        assert_eq!(num("(gpu 0.00, recorder lock "), 2.0);
        assert_eq!(num("present "), 4.0);
        assert_eq!(num("copy wait "), 1.0, "part of the present, not added again");
        // (Other tests' submissions wait for the recorder outside calls too.)
        assert!(num("outside the title's calls: recorder lock ") >= 7.0);
        let (work, waits, present, other) = (num("= work "), num("+ waits "), num("+ present "), num("+ other "));
        assert!((work + waits + present + other - calls).abs() < 0.02, "{line}");
        assert!(line.contains(&format!("t{tid} ")), "the thread's share: {line}");
    }

    /// Times charged to phases come out per frame, in milliseconds, and
    /// the counters start again after a take.
    #[test]
    fn phases_come_out_per_frame() {
        // (Its own counts: other tests' submissions wait meanwhile.)
        counted_here();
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
