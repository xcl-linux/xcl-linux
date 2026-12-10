//! Draws and dispatches that wait for their pipeline instead of being left
//! out (Vulkan backend).
//!
//! A draw whose Vulkan pipeline is still being made is left out, and for
//! work the title does every frame that costs a frame or two. Work it does
//! once is lost for good: the lookup tables of the lighting (environment
//! BRDF, area lights, the hair's phase), the characters' skin and
//! decoration bakes. Left out, those targets stay zero for the rest of the
//! run (dark skin, wrong eye and skin lighting). So:
//!
//! - draws of the title's one-time passes ([`ONCE_PIXEL_SHADERS`]) always
//!   wait for their pipeline, however long;
//! - while the title is loading ([`loading`]: it creates pipelines in
//!   bursts, or the recorded pipelines are being made at startup,
//!   `created`) every draw and dispatch waits;
//! - `XEL_VK_WAIT_PIPES=all`: every draw and dispatch waits, always;
//!   `XEL_VK_WAIT_PIPES=0`: none waits (left out until made, as before).
//!
//! A caller that waits makes the pipeline itself if no builder has taken it
//! yet (rather than wait behind the queue), else waits for the builder.
//! Meanwhile the title's watchdog is fed ([`feeder`]): its heartbeat is
//! written as if the title advanced, or the watchdog would end the title
//! after 30 s without a frame (`+0x23cf683`).
//!
//! After LarpCity (GPL-3.0, `larp-gpu/src/draw.rs` for the list of
//! one-time passes, `larp-gpu/src/pipeline/make.rs` `wait_for` and `feeder`
//! for the wait and the watchdog's feeding): its draws of the same build
//! wait for their pipeline the same way. Its shader hashes are the first 16
//! hex digits of the BLAKE3 of the title's container, as ours
//! (`pipeline::shader`): the same names (checked against our run logs).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// The pixel shaders of the title's one-time passes, by the first 16 hex
/// digits of their container's BLAKE3 (LarpCity's `BAKE_PIXEL_SHADERS`).
pub(crate) const ONCE_PIXEL_SHADERS: [&str; 12] = [
    // PS_BakeDecorations_*: the decoration bake (a 256x256 corner of
    // 2048x2048 targets).
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
    // PS_DecorationBlend_*: one-time character decoration passes.
    "fcee612943c008e0",
    "d126bcae5d5d8d26",
    // One-time environment BRDF, area light and hair phase lookup tables:
    // dropped once, these targets stay zero (black skin, crushed interiors).
    "a467d848ace5810d",
    "8992ac65c3b6b5eb",
    "f9b6e2728e0628b0",
    "1b86ffadd1d70850",
    "8919e24c5ce2816a",
    "2a0d503ba0532798",
];

/// Whether a shader of this hash belongs to a one-time pass.
pub(crate) fn is_once(hash: &str) -> bool {
    ONCE_PIXEL_SHADERS.contains(&hash)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    /// None waits (`XEL_VK_WAIT_PIPES=0`).
    Off,
    /// One-time passes always, everything while loading (the default).
    Once,
    /// Everything (`XEL_VK_WAIT_PIPES=all`).
    All,
}

pub(crate) fn parse_mode(v: Option<&str>) -> Mode {
    match v.map(str::trim) {
        Some("0" | "off" | "no") => Mode::Off,
        Some("all") => Mode::All,
        _ => Mode::Once,
    }
}

pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let m = parse_mode(std::env::var("XEL_VK_WAIT_PIPES").ok().as_deref());
        tracing::info!(mode = ?m, "pipelines: draws that wait for their pipeline (XEL_VK_WAIT_PIPES: 0 none, all every one; default the one-time passes, and all while the title loads)");
        m
    })
}

/// Whether a draw (or a dispatch) of a pipeline not made yet waits for it:
/// `once`, the pipeline is of a one-time pass.
pub(crate) fn waits(mode: Mode, once: bool, loading: bool) -> bool {
    match mode {
        Mode::Off => false,
        Mode::All => true,
        Mode::Once => once || loading,
    }
}

/// Seconds since the first call (the clock of [`created_one`]).
fn now_s() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs()
}

/// The second creations are counted in, how many so far in it, and the
/// second loading lasts until.
static BURST: [AtomicU64; 3] = [const { AtomicU64::new(u64::MAX) }, const { AtomicU64::new(0) }, const { AtomicU64::new(0) }];

/// Creations in one second that make it a loading second.
const BURST_MIN: u64 = 32;
/// Seconds loading lasts after its last such second.
const BURST_TAIL: u64 = 3;

/// The title created a pipeline. It creates them in bursts while it loads
/// (some 60,000 before its menu, 23,500 after the start is pressed) and a
/// few at a time in play.
pub(crate) fn created_one() {
    let s = now_s();
    if BURST[0].swap(s, Relaxed) != s {
        BURST[1].store(0, Relaxed);
    }
    if BURST[1].fetch_add(1, Relaxed) + 1 >= BURST_MIN {
        BURST[2].fetch_max(s + BURST_TAIL, Relaxed);
    }
}

/// Whether the title is loading: it created pipelines in a burst in the
/// last seconds, or the recorded pipelines are being made at startup.
pub(crate) fn loading() -> bool {
    now_s() < BURST[2].load(Relaxed) || super::created::warming()
}

/// Title threads (or replays) waiting for a pipeline now.
static IN_WAIT: AtomicU64 = AtomicU64::new(0);
/// Waits, their total and the longest (µs), for the log.
static WAITS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Held while a caller waits for (or makes) its pipeline: the watchdog is
/// fed meanwhile.
pub(crate) struct Scope {
    started: Instant,
}

pub(crate) fn scope() -> Scope {
    feeder();
    IN_WAIT.fetch_add(1, Relaxed);
    Scope { started: Instant::now() }
}

impl Drop for Scope {
    fn drop(&mut self) {
        IN_WAIT.fetch_sub(1, Relaxed);
        let us = self.started.elapsed().as_micros() as u64;
        let n = WAITS[0].fetch_add(1, Relaxed) + 1;
        WAITS[1].fetch_add(us, Relaxed);
        let longest = WAITS[2].fetch_max(us, Relaxed).max(us);
        if us >= 250_000 && (n <= 16 || n.is_power_of_two()) {
            tracing::info!(ms = us / 1000, waits = n, total_ms = WAITS[1].load(Relaxed) / 1000, longest_ms = longest / 1000, "pipelines: a draw or dispatch waited for its pipeline");
        }
    }
}

/// Waits so far, their total and the longest in ms.
pub(crate) fn counts() -> (u64, u64, u64) {
    (WAITS[0].load(Relaxed), WAITS[1].load(Relaxed) / 1000, WAITS[2].load(Relaxed) / 1000)
}

/// Times the watchdog was fed.
pub(crate) static FEEDS: AtomicU64 = AtomicU64::new(0);

/// Starts, once, the thread that feeds the title's watchdog twice a second
/// while a caller waits for a pipeline or the recorded pipelines are being
/// made (`created`), as LarpCity's `feeder`: the heartbeat changes as when
/// the title advances, and the watchdog ends the title only after 30
/// seconds without a change. Nothing is fed for a build the heartbeat is
/// not known for (`xl_nt::title_patch::watchdog_heartbeat`).
pub(crate) fn feeder() {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let spawned = std::thread::Builder::new().name("xel-watchdog-feed".into()).spawn(|| {
            let mut said = false;
            loop {
                std::thread::sleep(Duration::from_millis(500));
                let Some(at) = xl_nt::title_patch::watchdog_heartbeat() else { continue };
                if IN_WAIT.load(Relaxed) == 0 && !super::created::warming() {
                    continue;
                }
                // SAFETY: the heartbeat of this build of the title, an
                // aligned 8-byte value in its mapped data; the title only
                // stores times there and compares them.
                unsafe { (*(at as *const AtomicU64)).fetch_add(1, Relaxed) };
                FEEDS.fetch_add(1, Relaxed);
                if !said {
                    said = true;
                    tracing::info!("title's watchdog: fed while draws wait for pipelines or recorded pipelines are made");
                }
            }
        });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "title's watchdog: no thread to feed it");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_off_all_and_the_default() {
        assert_eq!(parse_mode(Some("0")), Mode::Off);
        assert_eq!(parse_mode(Some("all")), Mode::All);
        assert_eq!(parse_mode(Some("1")), Mode::Once);
        assert_eq!(parse_mode(None), Mode::Once);
    }

    #[test]
    fn one_time_passes_wait_always_others_while_loading() {
        assert!(waits(Mode::Once, true, false));
        assert!(waits(Mode::Once, false, true));
        assert!(!waits(Mode::Once, false, false));
        assert!(!waits(Mode::Off, true, true), "=0 restores leaving them out");
        assert!(waits(Mode::All, false, false));
    }

    #[test]
    fn the_one_time_list_is_larpcitys_twelve() {
        assert_eq!(ONCE_PIXEL_SHADERS.len(), 12);
        assert!(ONCE_PIXEL_SHADERS.iter().all(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit())));
        assert!(is_once("a467d848ace5810d"));
        assert!(!is_once("dfafaf385b2f94e8"));
    }

    #[test]
    fn a_burst_of_creations_is_loading() {
        for _ in 0..2 * BURST_MIN + 1 {
            created_one();
        }
        assert!(loading());
    }
}
