//! One frame's GPU time by pipeline (`XCL_VK_PROFILE=<frame>`): every
//! draw, dispatch and copy of that frame between two timestamps, each
//! submission waited for and read back, and the costliest pipelines
//! logged once the frame is over. The frame runs slowly; the others not
//! at all differently.

use std::collections::HashMap;
use std::sync::Mutex;

use xl_vk::Gpu;
use xl_vk::ash::vk;

/// The frame profiled, if asked for: `XCL_VK_PROFILE=<frame>`, or
/// `XCL_VK_PROFILE=<seconds>s`, the first frame presented that long after
/// the first present (frame numbers differ from run to run).
fn wanted() -> Option<u64> {
    static F: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    static AT: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
    static PICKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    if let Some(f) = *F.get_or_init(|| std::env::var("XCL_VK_PROFILE").ok().and_then(|v| v.trim().parse().ok())) {
        return Some(f);
    }
    let secs = (*AT.get_or_init(|| std::env::var("XCL_VK_PROFILE").ok().and_then(|v| v.trim().strip_suffix('s')?.parse().ok())))?;
    let picked = PICKED.load(std::sync::atomic::Ordering::Relaxed);
    if picked != 0 {
        return Some(picked);
    }
    let now = crate::queue::frames_now();
    if now == 0 {
        return None;
    }
    let start = *START.get_or_init(std::time::Instant::now);
    if start.elapsed().as_secs_f64() >= secs {
        let f = now + 1;
        PICKED.store(f, std::sync::atomic::Ordering::Relaxed);
        tracing::info!(frame = f, "vulkan: the profiled frame");
        return Some(f);
    }
    None
}

/// Whether the work recorded now is profiled.
pub(crate) fn on() -> bool {
    wanted().is_some_and(|f| crate::queue::frames_now() == f) && !DONE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Logged already (work submitted after the frame's present is not its).
static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Timestamps of one submission: what each pair measured.
pub(crate) struct Marks {
    pool: vk::QueryPool,
    what: Vec<(String, &'static str)>,
}

const MOST: u32 = 8192;

/// Per pipeline (or kind of work): GPU nanoseconds and how many.
static TOTALS: Mutex<Option<HashMap<(String, &'static str), (f64, u64)>>> = Mutex::new(None);

impl Marks {
    /// A pool for a submission, reset in `cb` (outside a render pass).
    pub(crate) fn new(gpu: &Gpu, cb: vk::CommandBuffer) -> Option<Marks> {
        // SAFETY: our device and command buffer, recording.
        unsafe {
            let pool = gpu.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(MOST), None).ok()?;
            gpu.device.cmd_reset_query_pool(cb, pool, 0, MOST);
            Some(Marks { pool, what: Vec::new() })
        }
    }

    /// Before a piece of work; `None` when the pool is full.
    pub(crate) fn begin(&mut self, gpu: &Gpu, cb: vk::CommandBuffer) -> Option<u32> {
        let n = self.what.len() as u32 * 2;
        if n + 2 > MOST {
            return None;
        }
        // SAFETY: recording into `cb`; query `n` reset above.
        unsafe { gpu.device.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, self.pool, n) };
        Some(n)
    }

    /// After it: `label` is its pipeline, `kind` draw, dispatch, copy...
    pub(crate) fn end(&mut self, gpu: &Gpu, cb: vk::CommandBuffer, at: u32, label: String, kind: &'static str) {
        // SAFETY: as in `begin`.
        unsafe { gpu.device.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, self.pool, at + 1) };
        self.what.push((label, kind));
    }

    /// Once the submission has run: adds its times up.
    pub(crate) fn read(self, gpu: &Gpu) {
        let n = self.what.len() * 2;
        let mut t = vec![0u64; n];
        // SAFETY: the queries written by a submission that has run.
        let ok = n == 0 || unsafe { gpu.device.get_query_pool_results(self.pool, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.is_ok();
        // SAFETY: nothing uses the pool any more.
        unsafe { gpu.device.destroy_query_pool(self.pool, None) };
        if !ok {
            return;
        }
        let period = f64::from(gpu.properties.limits.timestamp_period);
        let mut totals = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
        let map = totals.get_or_insert_default();
        for (i, key) in self.what.into_iter().enumerate() {
            let ns = t[2 * i + 1].saturating_sub(t[2 * i]) as f64 * period;
            let e = map.entry(key).or_insert((0.0, 0));
            e.0 += ns;
            e.1 += 1;
        }
    }
}

thread_local! {
    /// The marks of the work between a submission's commands (copies of
    /// depth twins, the bounding of indirect records), while it is
    /// recorded in the profiled frame.
    static GAPS: std::cell::RefCell<Option<Marks>> = const { std::cell::RefCell::new(None) };
}

/// Begins the marks of what lies between the commands of the submission
/// recorded into `cb` on this thread (in the profiled frame).
pub(crate) fn gaps_begin(gpu: &Gpu, cb: vk::CommandBuffer) {
    if on() {
        GAPS.with(|g| *g.borrow_mut() = Marks::new(gpu, cb));
    }
}

/// `f`, which records work of `kind` into `cb`, between two timestamps
/// when the submission's gaps are marked (kinds begin with `+`: their
/// time may lie inside a command's, and is not added to the frame's).
pub(crate) fn gap<T>(gpu: &Gpu, cb: vk::CommandBuffer, kind: &'static str, f: impl FnOnce() -> T) -> T {
    let at = GAPS.with(|g| g.borrow_mut().as_mut().and_then(|m| m.begin(gpu, cb)));
    let r = f();
    if let Some(at) = at {
        GAPS.with(|g| {
            if let Some(m) = g.borrow_mut().as_mut() {
                m.end(gpu, cb, at, String::new(), kind);
            }
        });
    }
    r
}

/// Once the submission has run: adds its gaps' times up.
pub(crate) fn gaps_read(gpu: &Gpu) {
    if let Some(m) = GAPS.with(|g| g.borrow_mut().take()) {
        m.read(gpu);
    }
}

/// At a present: once past the profiled frame, logs what it found.
pub(crate) fn presented() {
    let Some(f) = wanted() else { return };
    if crate::queue::frames_now() <= f {
        return;
    }
    if DONE.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let Some(map) = TOTALS.lock().unwrap_or_else(|e| e.into_inner()).take() else { return };
    // (The submissions whole hold the commands' times again.)
    let total: f64 = map.iter().filter(|(k, _)| k.1 != "whole" && !k.1.starts_with('+')).map(|(_, v)| v.0).sum();
    let mut by_kind: HashMap<&str, (f64, u64)> = HashMap::new();
    for ((_, kind), (ns, n)) in &map {
        let e = by_kind.entry(kind).or_default();
        e.0 += ns;
        e.1 += n;
    }
    let mut rows: Vec<_> = map.into_iter().collect();
    rows.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
    let kinds: Vec<String> = by_kind.iter().map(|(k, (ns, n))| format!("{k} {:.2} ms x{n}", ns / 1e6)).collect();
    let mut text = format!("vulkan: GPU time of frame {f} by pipeline: {:.2} ms in all ({})", total / 1e6, kinds.join(", "));
    for ((label, kind), (ns, n)) in rows.iter().take(1000) {
        text += &format!("\n  {:8.3} ms {:5.1}% x{n:<5} {kind:8} {label}", ns / 1e6, 100.0 * ns / total.max(1.0));
    }
    tracing::info!("{text}");
}
