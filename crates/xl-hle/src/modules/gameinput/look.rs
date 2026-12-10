//! Mouse look on Linux: the port of `mouse.rs`'s frame-synchronized mouse
//! to right stick (VIctoria's `VICTORY_PC_CONTROLS`), on the window's SDL
//! events. The title reads only gamepads and the keyboard (its device
//! callbacks ask for kinds 0x40000 and 0x10, never the mouse), so the mouse
//! is the stand-in pad's right stick, as on Windows:
//!
//! - Motion (raw, SDL's relative mode, `xl_window::mouse_look`) adds up as
//!   it comes, on the window's thread; nothing is lost between polls.
//! - Each `GetCurrentReading` for a gamepad takes what has added up since
//!   the last one, over the time between them: pixels a second, through
//!   RAGE's stick dead zone, as stick ([`Motion::sample_frame`]). Reads
//!   less than 4 ms apart (one frame's subsystems) get the same stick.
//! - No smoothing: a frame without motion is a centred stick. VIctoria's
//!   blend (0.72 a frame) and one-frame decay come back with
//!   `XEL_MOUSE_SMOOTH=1`.
//! - Left button: right trigger (fire); right: left trigger (aim); middle:
//!   right stick click. The wheel: keys 0x81 (up) and 0x82 (down) on the
//!   keyboard device, held 55 ms, as VIctoria's native mode gives them.
//!
//! `VICTORY_MOUSE_SENS` and `VICTORY_MOUSE_INVERT_Y` as on Windows;
//! `XEL_MOUSE_LOOK=0` turns all of it off.

use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

use super::{KeyState, PadState, RIGHT_STICK, lock};

/// Pixels a second that are a full stick (at sensitivity 1), as Windows.
const FULL_SPEED: f32 = 1050.0;
/// RAGE's inner dead zone on the camera stick.
const DEAD_ZONE: f32 = 0.16;
/// Wheel keys stay down this long, so a frame at a low rate sees them.
const WHEEL_HOLD: Duration = Duration::from_millis(55);

pub(super) fn enabled() -> bool {
    xl_window::mouse_look()
}

fn sensitivity() -> f32 {
    static SCALE: LazyLock<f32> = LazyLock::new(|| {
        std::env::var("VICTORY_MOUSE_SENS")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0)
    });
    *SCALE
}

fn invert_y() -> bool {
    static INVERT: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("VICTORY_MOUSE_INVERT_Y").is_some_and(|v| v == "1"));
    *INVERT
}

/// `XEL_MOUSE_SMOOTH=1`: VIctoria's blend and decay.
fn smoothing() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var("XEL_MOUSE_SMOOTH").is_ok_and(|v| v.trim() == "1"));
    *ON
}

/// Mouse motion to right stick, a frame at a time.
#[derive(Default)]
pub(super) struct Motion {
    /// Pixels since the last frame (y up).
    pending: [f32; 2],
    velocity: [f32; 2],
    last_stick: [f32; 2],
    sampled: Option<Instant>,
    idle_frames: u8,
}

impl Motion {
    pub(super) fn add(&mut self, dx: f32, dy: f32) {
        self.pending[0] += dx;
        self.pending[1] -= dy;
    }

    pub(super) fn reset(&mut self) {
        *self = Motion { sampled: self.sampled, ..Motion::default() };
    }

    /// The stick for the frame read at `now`: what added up since the last
    /// frame, as speed. Reads within 4 ms of the last get its stick.
    pub(super) fn sample_frame(&mut self, now: Instant, sens: f32, invert: bool, smooth: bool) -> [f32; 2] {
        if let Some(prev) = self.sampled
            && now.duration_since(prev) < Duration::from_millis(4)
        {
            return self.last_stick;
        }
        let dt = self
            .sampled
            .replace(now)
            .map_or(0.033, |t| now.duration_since(t).as_secs_f32())
            .clamp(0.008, 0.150);
        let mut d = std::mem::take(&mut self.pending);
        if invert {
            d[1] = -d[1];
        }
        let target = [d[0] * sens / (dt * FULL_SPEED), d[1] * sens / (dt * FULL_SPEED)];
        let moved = d != [0.0; 2];
        if !smooth {
            self.velocity = target;
        } else if moved {
            self.idle_frames = 0;
            for (v, t) in self.velocity.iter_mut().zip(target) {
                *v += 0.72 * (t - *v);
            }
        } else {
            self.idle_frames = self.idle_frames.saturating_add(1);
            if self.idle_frames >= 2 {
                self.velocity = [0.0; 2];
            } else {
                self.velocity = self.velocity.map(|v| v * 0.35);
            }
        }
        let [x, y] = self.velocity;
        let len = x.hypot(y);
        self.last_stick = if len < 0.004 {
            [0.0; 2]
        } else {
            // Past the dead zone at once, then a slightly sub-linear curve.
            let gain = (DEAD_ZONE + (1.0 - DEAD_ZONE) * len.min(1.0).powf(0.85)) / len;
            [(x * gain).clamp(-1.0, 1.0), (y * gain).clamp(-1.0, 1.0)]
        };
        self.last_stick
    }
}

#[derive(Default)]
struct Look {
    motion: Motion,
    /// Buttons down: 1 left, 2 right, 4 middle.
    buttons: u8,
    /// The wheel key held (0x81 up, 0x82 down) and until when.
    wheel: Option<(u8, Instant)>,
}

static LOOK: LazyLock<Mutex<Look>> = LazyLock::new(Mutex::default);
/// Whether the mouse has been used: until then it adds nothing to the pad.
static USED: AtomicBool = AtomicBool::new(false);

/// A window event (as it comes): motion adds up, buttons and the wheel are
/// held; losing focus drops it all.
pub(super) fn event(e: &xl_window::Event) {
    let mut l = lock(&LOOK);
    match *e {
        xl_window::Event::MouseMotion { dx, dy } => l.motion.add(dx, dy),
        xl_window::Event::MouseButton { button, down } => {
            let bit = match button {
                1 => 1,
                3 => 2,
                2 => 4,
                _ => return,
            };
            if down {
                l.buttons |= bit;
            } else {
                l.buttons &= !bit;
            }
        }
        xl_window::Event::Wheel { dy, .. } if dy != 0.0 => {
            l.wheel = Some((if dy > 0.0 { 0x81 } else { 0x82 }, Instant::now() + WHEEL_HOLD));
        }
        xl_window::Event::Focus(false) => {
            l.motion.reset();
            l.buttons = 0;
            l.wheel = None;
            return;
        }
        _ => return,
    }
    USED.store(true, Relaxed);
}

/// The buttons as the stand-in pad has them (the poll's part; the stick
/// is added at each read, [`apply`]).
pub(super) fn pad() -> PadState {
    if !enabled() || !USED.load(Relaxed) {
        return PadState::default();
    }
    buttons_pad(lock(&LOOK).buttons)
}

fn buttons_pad(buttons: u8) -> PadState {
    PadState {
        right_trigger: f32::from(buttons & 1),
        left_trigger: f32::from((buttons >> 1) & 1),
        buttons: if buttons & 4 != 0 { RIGHT_STICK } else { 0 },
        ..PadState::default()
    }
}

/// The wheel's key, while held.
pub(super) fn wheel_key() -> Option<KeyState> {
    if !enabled() {
        return None;
    }
    let mut l = lock(&LOOK);
    let (vk, until) = l.wheel?;
    if Instant::now() >= until {
        l.wheel = None;
        return None;
    }
    Some(KeyState { scan_code: if vk == 0x81 { 0x69 } else { 0x6a }, virtual_key: vk, ..KeyState::default() })
}

/// `base` (the stand-in pad as the poll made it, without the mouse) with
/// this frame's mouse stick: per axis, the one pushed further.
pub(super) fn apply(base: PadState) -> PadState {
    if !enabled() || !USED.load(Relaxed) {
        return base;
    }
    let stick = lock(&LOOK).motion.sample_frame(Instant::now(), sensitivity(), invert_y(), smoothing());
    with_stick(base, stick)
}

fn with_stick(base: PadState, [x, y]: [f32; 2]) -> PadState {
    let further = |a: f32, b: f32| if b.abs() > a.abs() { b } else { a };
    PadState { right_x: further(base.right_x, x), right_y: further(base.right_y, y), ..base }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn motion_is_speed_over_the_frame_with_no_smoothing() {
        let t0 = Instant::now();
        let mut m = Motion::default();
        m.sample_frame(t0, 1.0, false, false);
        // 35 px right and 17.5 px up in one 66.7 ms frame: half speed each way.
        m.add(20.0, -10.0);
        m.add(15.0, -7.5);
        let ms = |n: u64| t0 + Duration::from_millis(n);
        let first = m.sample_frame(t0 + Duration::from_micros(66_667), 1.0, false, false);
        assert!(first[0] > DEAD_ZONE && first[1] > DEAD_ZONE, "{first:?}");
        assert!((first[0] - 2.0 * first[1]).abs() < 1e-4, "the direction kept: {first:?}");
        // The same frame's other reads get the same stick.
        assert_eq!(m.sample_frame(t0 + Duration::from_micros(68_000), 1.0, false, false), first);
        // The next frame without motion: centred at once (no decay).
        assert_eq!(m.sample_frame(ms(133), 1.0, false, false), [0.0, 0.0]);
        // Faster motion is more stick, up to full.
        m.add(5000.0, 0.0);
        assert_eq!(m.sample_frame(ms(200), 1.0, false, false)[0], 1.0);
        // A pixel is past the dead zone.
        m.add(1.0, 0.0);
        let small = m.sample_frame(ms(266), 1.0, false, false)[0];
        assert!(small > DEAD_ZONE && small < 0.2, "{small}");
    }

    #[test]
    fn victorias_smoothing_is_a_switch() {
        let t0 = Instant::now();
        let mut m = Motion::default();
        m.sample_frame(t0, 1.0, false, true);
        m.add(35.0, 0.0);
        let moving = m.sample_frame(t0 + Duration::from_millis(67), 1.0, false, true)[0];
        assert!(moving > 0.0);
        // One frame of decay, then still.
        let bridge = m.sample_frame(t0 + Duration::from_millis(134), 1.0, false, true)[0];
        assert!(bridge > 0.0 && bridge < moving);
        assert_eq!(m.sample_frame(t0 + Duration::from_millis(201), 1.0, false, true), [0.0, 0.0]);
    }

    #[test]
    fn nothing_is_lost_between_reads() {
        let t0 = Instant::now();
        let mut m = Motion::default();
        m.sample_frame(t0, 1.0, false, false);
        for _ in 0..100 {
            m.add(0.5, 0.0);
        }
        // 50 px over 100 ms: 500 px/s, the same as one 50 px packet.
        let many = m.sample_frame(t0 + Duration::from_millis(100), 1.0, false, false);
        let mut one = Motion::default();
        one.sample_frame(t0, 1.0, false, false);
        one.add(50.0, 0.0);
        assert_eq!(one.sample_frame(t0 + Duration::from_millis(100), 1.0, false, false), many);
    }

    #[test]
    fn buttons_are_triggers_and_a_real_stick_is_kept() {
        let pad = buttons_pad(1 | 4);
        assert_eq!((pad.right_trigger, pad.left_trigger, pad.buttons), (1.0, 0.0, RIGHT_STICK));
        assert_eq!(buttons_pad(2).left_trigger, 1.0);
        let base = PadState { right_x: 0.9, right_y: 0.0, ..PadState::default() };
        let out = with_stick(base, [0.3, -0.5]);
        assert_eq!((out.right_x, out.right_y), (0.9, -0.5));
        assert_eq!(with_stick(base, [0.0, 0.0]).right_x, 0.9);
    }

    #[test]
    fn inverted_y_flips_only_y() {
        let t0 = Instant::now();
        let mut m = Motion::default();
        m.sample_frame(t0, 1.0, true, false);
        m.add(10.0, -10.0);
        let s = m.sample_frame(t0 + Duration::from_millis(33), 1.0, true, false);
        assert!(s[0] > 0.0 && s[1] < 0.0, "{s:?}");
    }
}
