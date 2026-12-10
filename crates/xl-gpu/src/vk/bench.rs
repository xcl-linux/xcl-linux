//! A benchmark run, figured as VIctoria's (`victory-core/src/bench.rs`,
//! `victory-gpu/src/bench.rs`), so the two can be set side by side:
//! `XCL_BENCH=1` times the frames presented from the first one; after
//! `XCL_BENCH_MINUTES` (5) the frame about to be presented is saved as
//! `screenshot.ppm` with the figures (`bench_stats.txt`, VIctoria's keys)
//! and a frame rate a second (`timeline.tsv`) in `XCL_BENCH_DIR`, and the
//! game ends. Getting into the world is the run script's (`XCL_AUTO_ENTER`,
//! `XCL_SKIP_BINK`), as VIctoria's benchmark presses Enter and skips movies.

use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use xl_vk::Gpu;

use crate::object::This;

/// Seconds at the start left out of the figures (loading and menus), in
/// runs of at least twice this.
const SKIPPED_SECONDS: f64 = 60.0;

pub(crate) fn running() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_BENCH").is_ok_and(|v| v == "1"))
}

fn minutes() -> u64 {
    std::env::var("XCL_BENCH_MINUTES").ok().and_then(|v| v.trim().parse().ok()).filter(|m| (1..=240).contains(m)).unwrap_or(5)
}

#[derive(Default)]
struct Run {
    started: Option<Instant>,
    last: Option<Instant>,
    sampled: Option<Instant>,
    frames: Vec<f64>,
    vram_peak: u64,
    ram_peak: u64,
}

static RUN: Mutex<Option<Run>> = Mutex::new(None);

/// The figures of a run's frame times (seconds each), as VIctoria's
/// `Recorder::summary`.
#[derive(Debug, PartialEq)]
struct Summary {
    seconds: f64,
    frames: usize,
    average: f64,
    low_1pct: f64,
    lowest: f64,
    highest: f64,
}

fn summary(all: &[f64]) -> Option<Summary> {
    let total: f64 = all.iter().sum();
    let skip = if total >= 2.0 * SKIPPED_SECONDS - 10.0 { SKIPPED_SECONDS } else { 0.0 };
    let mut at = 0.0;
    let first = all.iter().position(|dt| {
        at += dt;
        at > skip
    })?;
    let frames = &all[first..];
    let seconds: f64 = frames.iter().sum();
    let average = frames.len() as f64 / seconds;
    let mut sorted = frames.to_vec();
    sorted.sort_by(f64::total_cmp);
    let slow = sorted[((sorted.len() as f64 * 0.99) as usize).min(sorted.len() - 1)];
    let (mut lowest, mut highest) = (f64::INFINITY, 0.0f64);
    let (mut span, mut count) = (0.0, 0u32);
    for dt in frames {
        span += dt;
        count += 1;
        if span >= 1.0 {
            let fps = f64::from(count) / span;
            lowest = lowest.min(fps);
            highest = highest.max(fps);
            (span, count) = (0.0, 0);
        }
    }
    if highest == 0.0 {
        (lowest, highest) = (average, average);
    }
    Some(Summary { seconds, frames: frames.len(), average, low_1pct: 1.0 / slow, lowest, highest })
}

/// The frame rate of each whole second from the first frame on.
fn timeline(all: &[f64]) -> Vec<f64> {
    let (mut out, mut span, mut count) = (Vec::new(), 0.0, 0u32);
    for dt in all {
        span += dt;
        count += 1;
        if span >= 1.0 {
            out.push(f64::from(count) / span);
            (span, count) = (0.0, 0);
        }
    }
    out
}

/// Video memory in use on the card (all processes: the kernel's count),
/// and this process's resident memory, in bytes.
fn memory() -> (u64, u64) {
    let read = |p: &std::path::Path| std::fs::read_to_string(p).ok();
    let vram = std::fs::read_dir("/sys/class/drm")
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| read(&e.path().join("device/mem_info_vram_used")))
        .filter_map(|s| s.trim().parse::<u64>().ok())
        .max()
        .unwrap_or(0);
    let ram = read(std::path::Path::new("/proc/self/status"))
        .and_then(|s| s.lines().find(|l| l.starts_with("VmRSS:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok()))
        .map_or(0, |kb| kb * 1024);
    (vram, ram)
}

/// A frame of `resource` is about to be presented: timed, and at the end
/// of the run saved with the figures, and the game ended.
pub(crate) fn presented(gpu: &Gpu, resource: This) {
    if !running() {
        return;
    }
    let now = Instant::now();
    let done = {
        let mut guard = RUN.lock().unwrap_or_else(|e| e.into_inner());
        let r = guard.get_or_insert_with(Run::default);
        let started = *r.started.get_or_insert(now);
        if let Some(last) = r.last.replace(now) {
            let dt = now.duration_since(last).as_secs_f64();
            if dt > 0.0 {
                r.frames.push(dt);
            }
        }
        if r.sampled.is_none_or(|s| now.duration_since(s) >= Duration::from_secs(1)) {
            r.sampled = Some(now);
            let (vram, ram) = memory();
            r.vram_peak = r.vram_peak.max(vram);
            r.ram_peak = r.ram_peak.max(ram);
        }
        now.duration_since(started) >= Duration::from_secs(60 * minutes())
    };
    if done {
        finish(gpu, resource);
    }
}

fn finish(gpu: &Gpu, resource: This) -> ! {
    let folder = PathBuf::from(std::env::var_os("XCL_BENCH_DIR").unwrap_or_else(|| ".".into()));
    let _ = std::fs::create_dir_all(&folder);
    let mut text = String::new();
    match super::present::shot_whole(gpu, resource, &folder.join("screenshot.ppm")) {
        Ok((w, h)) => text.push_str(&format!("width={w}\nheight={h}\n")),
        Err(e) => tracing::warn!("benchmark: no screenshot: {e:#}"),
    }
    let r = RUN.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    if let Some(s) = summary(&r.frames) {
        text.push_str(&format!(
            "seconds={:.0}\nframes={}\naverage={:.1}\nlow_1pct={:.1}\nlowest={:.1}\nhighest={:.1}\n",
            s.seconds, s.frames, s.average, s.low_1pct, s.lowest, s.highest
        ));
    }
    let gb = |b: u64| b as f64 / f64::from(1u32 << 30);
    text.push_str(&format!("vram_gb={:.1}\nram_gb={:.1}\n", gb(r.vram_peak), gb(r.ram_peak)));
    if let Err(e) = std::fs::write(folder.join("bench_stats.txt"), text) {
        tracing::warn!("benchmark: figures not written: {e}");
    }
    let lines: String = timeline(&r.frames).iter().enumerate().map(|(i, f)| format!("{}\t{f:.1}\n", i + 1)).collect();
    let _ = std::fs::write(folder.join("timeline.tsv"), format!("second\tfps\n{lines}"));
    tracing::info!(folder = %folder.display(), "benchmark: done, closing");
    std::process::exit(0);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As VIctoria's: a run of two minutes or more leaves its first minute
    /// out; the figures of the rest.
    #[test]
    fn the_first_minute_of_a_long_run_is_left_out() {
        // A minute at 8 fps, then a minute at 50 with one slow frame.
        let mut frames = vec![0.125; 480];
        frames.extend(std::iter::repeat_n(0.02, 2999));
        frames.push(0.5);
        let s = summary(&frames).unwrap();
        assert_eq!(s.frames, 3000);
        assert!((s.seconds - 60.48).abs() < 1e-6);
        assert!((s.average - 3000.0 / 60.48).abs() < 1e-6);
        assert!((s.low_1pct - 50.0).abs() < 1e-6, "{}", s.low_1pct);
        assert!((s.highest - 50.0).abs() < 1e-6);
    }

    #[test]
    fn a_short_run_counts_from_the_first_frame() {
        let s = summary(&[0.05; 100]).unwrap();
        assert_eq!(s.frames, 100);
        assert!((s.average - 20.0).abs() < 1e-6);
        assert_eq!(timeline(&[0.25; 8]), [4.0, 4.0]);
    }
}
