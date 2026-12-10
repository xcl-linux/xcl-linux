//! `gameinput.dll`: input devices from the host. Gamepads come from XInput
//! (host slots 0-3); while none is connected, the keyboard drives one
//! stand-in gamepad (`FALLBACK_BUTTONS`). The keyboard is a device of its own
//! too. A poll thread turns host state into readings (a new one per change)
//! and runs device callbacks on connect and disconnect.
#![allow(non_snake_case)]
// Title code calls these through the objects, passing pointers the real API
// would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, LazyLock, Mutex, MutexGuard, PoisonError};
use std::thread::ThreadId;
use std::time::{Duration, Instant};

use super::xasync::{E_INVALIDARG, E_NOTIMPL};
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleExport, HleModule};

mod hid;

#[cfg(windows)]
pub(super) mod mouse;

#[cfg(not(windows))]
mod look;

/// The documented errors.
pub(crate) const DEVICE_DISCONNECTED: HRESULT = 0x838A_0001_u32 as i32;
pub(crate) const DEVICE_NOT_FOUND: HRESULT = 0x838A_0002_u32 as i32;
pub(crate) const READING_NOT_FOUND: HRESULT = 0x838A_0003_u32 as i32;
pub(crate) const REFERENCE_TOO_OLD: HRESULT = 0x838A_0004_u32 as i32;
const E_NOINTERFACE: HRESULT = 0x8000_4002_u32 as i32;

/// Input kinds (bits) our devices have.
const KEYBOARD_KIND: u32 = 0x10;
const GAMEPAD_KIND: u32 = 0x4_0000;
/// Device status of a connected device: connected, input enabled.
const STATUS_CONNECTED: u32 = 0x3;
const ASYNC_ENUMERATION: u32 = 1;

/// Gamepad buttons; the title maps each bit to one of its pad buttons.
const MENU: u32 = 0x1;
const VIEW: u32 = 0x2;
const A: u32 = 0x4;
const B: u32 = 0x8;
const X: u32 = 0x10;
const Y: u32 = 0x20;
const UP: u32 = 0x40;
const DOWN: u32 = 0x80;
const LEFT: u32 = 0x100;
const RIGHT: u32 = 0x200;
const LEFT_SHOULDER: u32 = 0x400;
const RIGHT_SHOULDER: u32 = 0x800;
const LEFT_STICK: u32 = 0x1000;
const RIGHT_STICK: u32 = 0x2000;

/// Devices: host pad slots, the keyboard's stand-in pad, the keyboard.
const PADS: usize = 4;
const FALLBACK: usize = PADS;
const KEYBOARD: usize = PADS + 1;
const DEVICES: usize = PADS + 2;

/// Readings kept per device for next/previous lookups.
const HISTORY: usize = 256;
const POLL: Duration = Duration::from_millis(8);
/// The least time between two polls woken by input.
const POLL_GAP: Duration = Duration::from_millis(1);

/// Whether a key or pad change wakes the poll at once (`XEL_INPUT_WAKE`,
/// on; `0`: only the poll every [`POLL`], as before, so a change waited
/// up to 8 ms, 4 on average, before the title could read it).
fn waking() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| xl_window::parse_switch(std::env::var("XEL_INPUT_WAKE").ok().as_deref()));
    *ON
}

/// Input changed since the poll last looked, and what wakes it.
static WAKE: (Mutex<bool>, Condvar) = (Mutex::new(false), Condvar::new());

/// Tells the poll that input changed.
fn wake_poll() {
    *lock(&WAKE.0) = true;
    WAKE.1.notify_all();
}

/// Waits until input changed or `most` passed; whether it changed.
fn woken(most: Duration) -> bool {
    let mut changed = lock(&WAKE.0);
    let until = Instant::now() + most;
    while !*changed {
        let left = until.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return false;
        }
        changed = WAKE.1.wait_timeout(changed, left).unwrap_or_else(PoisonError::into_inner).0;
    }
    *changed = false;
    true
}

/// The keyboard's stand-in gamepad (virtual key, button); README lists it.
/// Sticks: W/A/S/D left, I/J/K/L right; triggers Z and C.
const FALLBACK_BUTTONS: [(u8, u32); 14] = [
    (0x1B, MENU), // Esc
    (0x09, VIEW), // Tab
    (0x0D, A),    // Enter
    (0x08, B),    // Backspace
    (b'X', X),
    (b'Y', Y),
    (0x26, UP), // arrows
    (0x28, DOWN),
    (0x25, LEFT),
    (0x27, RIGHT),
    (b'Q', LEFT_SHOULDER),
    (b'E', RIGHT_SHOULDER),
    (b'F', LEFT_STICK),
    (b'H', RIGHT_STICK),
];

/// Opt-in PC-style keyboard bindings for the stand-in gamepad
/// (`VICTORY_KBM_PC=1`). Left stick stays W/A/S/D; right stick is driven by
/// mouse look (toggled with F2 or `` ` `` / `~`) plus I/J/K/L fallback;
/// triggers come from LMB (RT) and RMB (LT). `Host::keys()` reports specific
/// left/right modifiers (`0xA0..=0xA5`) rather than generic `0x10..=0x12`.
const PC_BUTTONS: [(u8, u32); 26] = [
    (0x1B, MENU),           // Esc (also unlocks mouse look)
    (b'P', MENU),           // Pause / Map
    (b'V', VIEW),           // Change camera perspective
    (0xA0, A),              // Left Shift: Sprint
    (0xA1, A),              // Right Shift: Sprint
    (0x0D, A),              // Enter: Confirm (menus)
    (0x20, X),              // Space: Jump / Climb / Vault
    (b'X', X),              // X fallback
    (b'R', B),              // Reload / Melee
    (0x08, B),              // Backspace: Back / Cancel (menus)
    (b'F', Y),              // Enter / Exit vehicle
    (0x09, LEFT_SHOULDER),  // Tab: Weapon wheel (LB)
    (b'Q', RIGHT_SHOULDER), // Q: Take cover / Handbrake (RB)
    (0xA2, LEFT_STICK),     // Left Ctrl: Crouch / Stealth / Horn (L3)
    (0xA3, LEFT_STICK),     // Right Ctrl: Crouch / Stealth / Horn (L3)
    (b'C', RIGHT_STICK),    // C: Look behind / Special (R3)
    (0x14, RIGHT_STICK),    // Caps Lock: Special (R3)
    (b'H', RIGHT_STICK),    // H fallback (R3)
    (b'E', RIGHT),          // E: Interact / Talk (D-pad Right)
    (0x27, RIGHT),          // Right arrow (D-pad Right)
    (0x26, UP),             // Up arrow: Phone (D-pad Up)
    (b'M', UP),             // M: Phone / Menu (D-pad Up)
    (0x28, DOWN),           // Down arrow: Character wheel / Minimap (D-pad Down)
    (b'Z', DOWN),           // Z: Expand minimap / Character wheel (D-pad Down)
    (0x25, LEFT),           // Left arrow (D-pad Left)
    (b'G', LEFT),           // G: Throw / Context left (D-pad Left)
];

/// Whether mouse-look lock (`~` / `F2`) is currently active; read by
/// `lifecycle` on `WM_SETCURSOR` to auto-hide the Windows cursor inside the
/// game window's client area while locked.
#[cfg(windows)]
static CURSOR_LOCKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Returns true while mouse-look lock (`~` / `F2`) is active and the
/// cursor should be hidden inside the client area.
#[cfg(windows)]
pub(crate) fn cursor_locked() -> bool {
    CURSOR_LOCKED.load(Ordering::Relaxed)
}

/// Parses an opt-in boolean environment variable (`1`, `true`, `yes`, `on`,
/// ignoring surrounding whitespace and ASCII case).
fn parse_env_flag(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// PC-style keyboard + mouse stand-in pad (`VICTORY_KBM_PC=1`).
/// Off by default so the existing keyboard table and tests stay unchanged.
fn pc_kbm() -> bool {
    static ENABLED: LazyLock<bool> =
        LazyLock::new(|| std::env::var("VICTORY_KBM_PC").is_ok_and(|v| parse_env_flag(&v)));
    *ENABLED
}

/// Mouse-look sensitivity multiplier for `VICTORY_KBM_PC=1`
/// (`VICTORY_MOUSE_SENS`, default `1.0`).
#[cfg(windows)]
fn mouse_sens() -> f32 {
    static SENS: LazyLock<f32> = LazyLock::new(|| {
        std::env::var("VICTORY_MOUSE_SENS")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0)
    });
    *SENS
}

/// Invert mouse Y axis for `VICTORY_KBM_PC=1` (`VICTORY_MOUSE_INVERT_Y=1`).
#[cfg(windows)]
fn mouse_invert_y() -> bool {
    static INVERT: LazyLock<bool> =
        LazyLock::new(|| std::env::var("VICTORY_MOUSE_INVERT_Y").is_ok_and(|v| parse_env_flag(&v)));
    *INVERT
}

/// Exponentially smoothed mouse-delta to right-stick velocity converter.
///
/// The poll loop runs at 125 Hz (8 ms) while 3D gameplay may render at low
/// framerates (~5 FPS). A 45 ms half-life keeps flicks alive long enough for
/// the next rendered frame to sample them while settling cleanly to zero.
#[cfg(any(windows, test))]
#[derive(Default)]
struct MouseLook {
    vx: f32,
    vy: f32,
}

#[cfg(any(windows, test))]
impl MouseLook {
    const BASE_SENS: f32 = 0.022;
    const HALF_LIFE_SECS: f32 = 0.045;
    const DEADZONE: f32 = 0.015;

    fn reset(&mut self) {
        self.vx = 0.0;
        self.vy = 0.0;
    }

    fn step(&mut self, dx: i32, dy: i32, dt: Duration, sens: f32, invert_y: bool) -> (f32, f32) {
        let dt_secs = dt.as_secs_f32().clamp(0.001, 0.25);
        let decay = 0.5_f32.powf(dt_secs / Self::HALF_LIFE_SECS);
        let scale = Self::BASE_SENS * sens;
        let y_sign = if invert_y { 1.0 } else { -1.0 };
        self.vx = (self.vx * decay + dx as f32 * scale).clamp(-1.0, 1.0);
        self.vy = (self.vy * decay + dy as f32 * scale * y_sign).clamp(-1.0, 1.0);
        // Only snap tiny residual decay to zero at rest so low-sensitivity
        // 1-pixel movements are never dropped.
        if dx == 0 && self.vx.abs() < Self::DEADZONE {
            self.vx = 0.0;
        }
        if dy == 0 && self.vy.abs() < Self::DEADZONE {
            self.vy = 0.0;
        }
        (self.vx, self.vy)
    }
}

/// Edge-captured state for `[LMB, RMB, MMB]` so holding a button on window
/// chrome or in another app and dragging into the client area never fires
/// triggers or buttons.
#[cfg(any(windows, test))]
#[derive(Default)]
struct MouseButtons {
    seeded: bool,
    prev: [bool; 3],
    captured: [bool; 3],
}

#[cfg(any(windows, test))]
impl MouseButtons {
    fn reset(&mut self) {
        self.seeded = false;
        self.prev = [false; 3];
        self.captured = [false; 3];
    }

    fn update(&mut self, down: [bool; 3], eligible: bool) -> [bool; 3] {
        if !self.seeded {
            self.seeded = true;
            self.prev = down;
            self.captured = [false; 3];
            return self.captured;
        }
        for ((&is_down, prev), captured) in down.iter().zip(&mut self.prev).zip(&mut self.captured)
        {
            if !is_down {
                *captured = false;
            } else if !*prev && eligible {
                *captured = true;
            }
            *prev = is_down;
        }
        self.captured
    }
}

/// Optional target action for `VICTORY_KEYBINDS=Key=Target,...`.
#[cfg(any(windows, test))]
#[derive(Clone, Copy, Debug, PartialEq)]
enum Bind {
    Button(u32),
    LeftTrigger,
    RightTrigger,
    Nothing,
}

#[cfg(any(windows, test))]
fn key_named(name: &str) -> Option<u8> {
    let upper = name.to_ascii_uppercase();
    if let [c @ (b'A'..=b'Z' | b'0'..=b'9')] = *upper.as_bytes() {
        return Some(c);
    }
    if let Some(n) = upper.strip_prefix('F').and_then(|n| n.parse::<u8>().ok())
        && (1..=12).contains(&n)
    {
        return Some(0x6F + n);
    }
    Some(match upper.as_str() {
        "BACKSPACE" => 0x08,
        "TAB" => 0x09,
        "ENTER" => 0x0D,
        "CAPSLOCK" => 0x14,
        "ESC" | "ESCAPE" => 0x1B,
        "SPACE" => 0x20,
        "LEFT" => 0x25,
        "UP" => 0x26,
        "RIGHT" => 0x27,
        "DOWN" => 0x28,
        "SHIFT" | "LSHIFT" => 0xA0,
        "RSHIFT" => 0xA1,
        "CTRL" | "LCTRL" => 0xA2,
        "RCTRL" => 0xA3,
        "ALT" | "LALT" => 0xA4,
        "RALT" => 0xA5,
        _ => return None,
    })
}

#[cfg(any(windows, test))]
fn bind_named(name: &str) -> Option<Bind> {
    Some(match name.to_ascii_uppercase().as_str() {
        "A" => Bind::Button(A),
        "B" => Bind::Button(B),
        "X" => Bind::Button(X),
        "Y" => Bind::Button(Y),
        "LB" => Bind::Button(LEFT_SHOULDER),
        "RB" => Bind::Button(RIGHT_SHOULDER),
        "LS" | "L3" => Bind::Button(LEFT_STICK),
        "RS" | "R3" => Bind::Button(RIGHT_STICK),
        "MENU" | "START" => Bind::Button(MENU),
        "VIEW" | "BACK" => Bind::Button(VIEW),
        "DUP" => Bind::Button(UP),
        "DDOWN" => Bind::Button(DOWN),
        "DLEFT" => Bind::Button(LEFT),
        "DRIGHT" => Bind::Button(RIGHT),
        "LT" => Bind::LeftTrigger,
        "RT" => Bind::RightTrigger,
        "NONE" => Bind::Nothing,
        _ => return None,
    })
}

#[cfg(any(windows, test))]
fn parse_keybinds(spec: &str) -> Vec<(u8, Bind)> {
    let mut out = Vec::new();
    for entry in spec.split(',').map(str::trim).filter(|e| !e.is_empty()) {
        let parsed = entry
            .split_once('=')
            .and_then(|(k, v)| Some((key_named(k.trim())?, bind_named(v.trim())?)));
        if let Some((vk, bind)) = parsed {
            out.retain(|&(existing, _)| existing != vk);
            out.push((vk, bind));
        } else {
            tracing::warn!(entry, "VICTORY_KEYBINDS: entry not understood, left out");
        }
    }
    out
}

#[cfg(any(windows, test))]
static EXTRA_BINDS: LazyLock<Vec<(u8, Bind)>> =
    LazyLock::new(|| parse_keybinds(&std::env::var("VICTORY_KEYBINDS").unwrap_or_default()));

/// PC-style desktop keyboard mapping for open-world titles (`VICTORY_PC_CONTROLS=1`).
/// `F` (auto) / `F5` (manual) toggles On-Foot <-> Driving (when driving,
/// `W`/`S` are pedals and `Space` is handbrake `RB`).
#[cfg(any(windows, test))]
fn pc_keyboard(keys: &[KeyState], driving: bool) -> PadState {
    pc_keyboard_with(keys, driving, &EXTRA_BINDS)
}

#[cfg(any(windows, test))]
fn pc_keyboard_with(keys: &[KeyState], driving: bool, extra_binds: &[(u8, Bind)]) -> PadState {
    let down = |vk| keys.iter().any(|key| key.virtual_key == vk);
    let axis = |positive, negative| {
        f32::from(u8::from(down(positive))) - f32::from(u8::from(down(negative)))
    };
    let mut pad = PadState {
        left_trigger: f32::from(u8::from(driving && down(b'S'))),
        right_trigger: f32::from(u8::from(driving && down(b'W'))),
        left_x: f32::from(u8::from(down(b'D') || down(0x66)))
            - f32::from(u8::from(down(b'A') || down(0x64))),
        left_y: f32::from(u8::from(down(0x68) || !driving && down(b'W')))
            - f32::from(u8::from(down(0x62) || !driving && down(b'S'))),
        right_x: axis(b'L', b'J'),
        right_y: axis(b'I', b'K'),
        ..PadState::default()
    };
    for key in keys {
        if let Some(&(_, override_bind)) = extra_binds.iter().find(|(vk, _)| *vk == key.virtual_key)
        {
            match override_bind {
                Bind::Button(bit) => pad.buttons |= bit,
                Bind::LeftTrigger => pad.left_trigger = 1.0,
                Bind::RightTrigger => pad.right_trigger = 1.0,
                Bind::Nothing => {}
            }
            continue;
        }
        pad.buttons |= match key.virtual_key {
            0x1B | b'P' => MENU,               // Esc / P: Pause / Map
            b'V' => VIEW,                      // V: Camera view
            0x0D | 0xA0 | 0xA1 => A,           // Shift / Enter: Sprint / Confirm
            0x20 if driving => RIGHT_SHOULDER, // Space while driving: Handbrake (RB)
            0x20 | b'X' => X,                  // Space on foot / X: Jump, Switch weapon
            0x08 | b'R' => B,                  // R / Backspace: Reload / Melee / Back
            b'F' | b'Y' => Y,                  // F / Y: Enter / Exit vehicle
            0x09 => LEFT_SHOULDER,             // Tab: Weapon wheel (LB)
            b'Q' => RIGHT_SHOULDER,            // Q: Cover / Handbrake (RB)
            0xA2 | 0xA3 => LEFT_STICK,         // Ctrl: Crouch / Stealth / Horn (LS)
            b'E' if driving => LEFT_STICK,     // E while driving: Horn (LS)
            b'E' => RIGHT,                     // E on foot: Interact (D-pad Right)
            b'H' if driving => RIGHT,          // H while driving: Headlights (D-pad Right)
            b'C' | 0x14 | b'H' => RIGHT_STICK, // C / CapsLock / H: Look behind / Special (RS)
            0x26 | b'M' => UP,                 // Up / M: Phone (D-pad Up)
            0x28 | b'Z' => DOWN,               // Down / Z: Minimap / Character wheel (D-pad Down)
            0x25 | b'G' => LEFT,               // Left / G: Context / Throw (D-pad Left)
            0x27 => RIGHT,                     // Right arrow: D-pad Right
            _ => 0,
        };
    }
    pad
}

/// A gamepad reading: triggers 0 to 1, sticks -1 to 1 (up positive).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct PadState {
    buttons: u32,
    left_trigger: f32,
    right_trigger: f32,
    left_x: f32,
    left_y: f32,
    right_x: f32,
    right_y: f32,
}

/// One key held down: scan code (0xE0xx when extended), character, key.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct KeyState {
    scan_code: u32,
    code_point: u32,
    virtual_key: u8,
    dead_key: bool,
}

const _: () = assert!(size_of::<KeyState>() == 12 && size_of::<PadState>() == 28);

/// Host input, or a fake in tests.
trait Source: Send {
    /// The pad in host slot `slot`, `None` when the slot is empty.
    fn pad(&mut self, slot: usize) -> Option<PadState>;
    /// Keys held down; none while the title's window lacks focus.
    fn keys(&mut self) -> Vec<KeyState>;
    /// Motor speeds: low frequency (left), high frequency (right).
    fn rumble(&mut self, slot: usize, low: u16, high: u16);
    /// Extra stand-in pad input from the mouse when `VICTORY_KBM_PC=1`.
    /// When `active` is false (a physical controller owns input), any active
    /// mouse-look capture must be released without warping the cursor.
    fn mouse_pad(&mut self, _active: bool) -> PadState {
        PadState::default()
    }
}

fn fallback(keys: &[KeyState]) -> PadState {
    fallback_for(keys, pc_kbm())
}

fn fallback_for(keys: &[KeyState], pc_style: bool) -> PadState {
    let on = |vk: u8| {
        if keys.iter().any(|k| k.virtual_key == vk) {
            1.0
        } else {
            0.0
        }
    };
    let table: &[(u8, u32)] = if pc_style {
        &PC_BUTTONS
    } else {
        &FALLBACK_BUTTONS
    };
    PadState {
        buttons: table
            .iter()
            .filter(|(vk, _)| on(*vk) != 0.0)
            .fold(0, |all, (_, bit)| all | bit),
        left_trigger: if pc_style { 0.0 } else { on(b'Z') },
        right_trigger: if pc_style { 0.0 } else { on(b'C') },
        left_x: on(b'D') - on(b'A'),
        left_y: on(b'W') - on(b'S'),
        right_x: on(b'L') - on(b'J'),
        right_y: on(b'I') - on(b'K'),
    }
}

/// Two pads as one: buttons of both, and of each axis and trigger the one
/// pushed further.
fn merged(a: PadState, b: PadState) -> PadState {
    let further = |x: f32, y: f32| if y.abs() > x.abs() { y } else { x };
    PadState {
        buttons: a.buttons | b.buttons,
        left_trigger: further(a.left_trigger, b.left_trigger),
        right_trigger: further(a.right_trigger, b.right_trigger),
        left_x: further(a.left_x, b.left_x),
        left_y: further(a.left_y, b.left_y),
        right_x: further(a.right_x, b.right_x),
        right_y: further(a.right_y, b.right_y),
    }
}

/// Whether the title sees one pad that is always there, fed by the keyboard
/// and by every host pad (on by default; `VICTORY_ONE_PAD=0` shows each host
/// pad as a device of its own, and the stand-in only while there is none).
/// The title keeps to the pad it started with: with the stand-in taken away
/// when a pad was switched on, it showed its controller-disconnected screen
/// until the pad was off again. It also keeps a pad the host lists twice (its
/// own slot and a remapper's) from being two players.
fn parse_one_pad(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_none_or(|v| v != "0")
}

fn one_pad() -> bool {
    parse_one_pad(std::env::var_os("VICTORY_ONE_PAD").as_deref())
}

/// `pad` with the sticks and triggers the keys hold (`keyboard_events::held_axes`):
/// each the one further from rest, the mouse's or the keys'.
#[cfg_attr(not(windows), allow(dead_code))]
fn with_held_axes(pad: PadState, [lx, ly, rx, ry, lt, rt]: [f32; 6]) -> PadState {
    let further = |a: f32, b: f32| if b.abs() > a.abs() { b } else { a };
    PadState {
        left_x: further(pad.left_x, lx),
        left_y: further(pad.left_y, ly),
        right_x: further(pad.right_x, rx),
        right_y: further(pad.right_y, ry),
        left_trigger: pad.left_trigger.max(lt),
        right_trigger: pad.right_trigger.max(rt),
        ..pad
    }
}

/// The d-pad of the arrow keys that are down (in play, with
/// `keyboard_events::arrows_are_dpad`).
#[cfg_attr(not(windows), allow(dead_code))]
fn arrows_dpad(keys: &[KeyState]) -> u32 {
    [(0x25u8, LEFT), (0x26, UP), (0x27, RIGHT), (0x28, DOWN)]
        .into_iter()
        .filter(|&(vk, _)| keys.iter().any(|k| k.virtual_key == vk))
        .fold(0, |bits, (_, bit)| bits | bit)
}

#[repr(C)]
struct Table<const N: usize>([*const (); N]);
// SAFETY: function addresses only.
unsafe impl<const N: usize> Sync for Table<N> {}

/// The input object; one per hub.
#[repr(C)]
pub(crate) struct Object {
    vtable: &'static Table<22>,
    hub: *const Hub,
}

#[repr(C)]
pub(crate) struct Device {
    vtable: &'static Table<21>,
    hub: *const Hub,
    index: usize,
    info: DeviceInfo,
}

/// What a device says about itself. The title reads `id` (+0x20); the rest
/// follows the public layout and is zero where we have nothing to say.
#[repr(C)]
#[derive(Default)]
#[allow(dead_code)] // read by title code
struct DeviceInfo {
    size: u32,
    vendor: u16,
    product: u16,
    revision: u16,
    interface: u8,
    collection: u8,
    usage: [u16; 2],
    versions: [u16; 8],
    id: [u8; 32],
    root_id: [u8; 32],
    family: i32,
    capabilities: u32,
    supported_input: u32,
    rumble_motors: u32,
    /// Counts and optional detail pointers.
    rest: [u64; 26],
}

const _: () = assert!(std::mem::offset_of!(DeviceInfo, id) == 0x20);

fn kind(index: usize) -> u32 {
    if index == KEYBOARD {
        KEYBOARD_KIND
    } else {
        GAMEPAD_KIND
    }
}

impl Device {
    fn new(index: usize) -> Device {
        let mut id = [0; 32];
        id[..7].copy_from_slice(b"victory");
        id[31] = index as u8 + 1;
        let info = DeviceInfo {
            size: size_of::<DeviceInfo>() as u32,
            id,
            root_id: id,
            supported_input: kind(index),
            // Low and high frequency.
            rumble_motors: if index <= FALLBACK { 0x3 } else { 0 },
            ..Default::default()
        };
        Device {
            vtable: &DEVICE,
            hub: std::ptr::null(),
            index,
            info,
        }
    }

    fn hub(&self) -> &'static Hub {
        // SAFETY: set by `Hub::new`; hubs are never freed.
        unsafe { &*self.hub }
    }
}

#[derive(PartialEq)]
enum Value {
    Pad(PadState),
    Keys(Vec<KeyState>),
}

#[repr(C)]
pub(crate) struct Reading {
    vtable: &'static Table<25>,
    refs: AtomicU32,
    device: *const Device,
    sequence: u64,
    timestamp: u64,
    value: Value,
}

impl Reading {
    fn kind(&self) -> u32 {
        match self.value {
            Value::Pad(_) => GAMEPAD_KIND,
            Value::Keys(_) => KEYBOARD_KIND,
        }
    }
}

/// A counted reference to a reading.
struct Ref(NonNull<Reading>);

impl Ref {
    fn new(reading: Reading) -> Ref {
        Ref(NonNull::from(Box::leak(Box::new(reading))))
    }

    /// Another reference, for the title.
    fn share(&self) -> *const Reading {
        reading_add_ref(self.0.as_ptr());
        self.0.as_ptr()
    }
}

impl Deref for Ref {
    type Target = Reading;
    fn deref(&self) -> &Reading {
        // SAFETY: we hold a reference, so it is alive.
        unsafe { self.0.as_ref() }
    }
}

impl Drop for Ref {
    fn drop(&mut self) {
        reading_release(self.0.as_ptr());
    }
}

type DeviceCallback = extern "win64" fn(u64, *mut c_void, *const Device, u64, u32, u32);

#[derive(Clone, Copy)]
struct Registration {
    token: u64,
    /// One device's address, or 0 for any.
    device: usize,
    kind: u32,
    status: u32,
    context: usize,
    callback: DeviceCallback,
}

impl Registration {
    fn matches(&self, devices: &[Device; DEVICES], index: usize) -> bool {
        kind(index) & self.kind != 0
            && (self.device == 0 || self.device == &devices[index] as *const Device as usize)
    }

    fn event(&self, device: usize, timestamp: u64, current: u32, previous: u32) -> Event {
        Event {
            registration: *self,
            device,
            timestamp,
            current,
            previous,
        }
    }
}

struct Event {
    registration: Registration,
    device: usize,
    timestamp: u64,
    current: u32,
    previous: u32,
}

#[derive(Default)]
struct Slot {
    connected: bool,
    sequence: u64,
    history: VecDeque<Ref>,
}

/// (VIctory-BigCheese) Milliseconds for keyboard left-stick X to ramp from
/// center to full lock (`VICTORY_KEY_STEER_MS`; 0 = instant). Returns to
/// center / opposite direction twice as fast so tapping A/D in cars doesn't
/// swerve violently at low frame rates.
///
/// Unset, instant: a ramp the console's stick does not have, and lag. At
/// 250 ms, A or D held one 15 fps frame (67 ms) gave the title 0.27 of the
/// stick, inside its dead zone, so strafing and steering began two to
/// four frames late. `XEL_KEY_INSTANT=0` brings the 250 ms ramp back.
fn key_steer_ms() -> u64 {
    if cfg!(test) {
        return 0;
    }
    static MS: LazyLock<u64> = LazyLock::new(|| {
        steer_ms(
            std::env::var("VICTORY_KEY_STEER_MS").ok().as_deref(),
            std::env::var("XEL_KEY_INSTANT").ok().as_deref(),
        )
    });
    *MS
}

/// [`key_steer_ms`] of its two switches: the milliseconds asked for, else
/// none unless `instant` is `0` (then VIctoria's 250).
fn steer_ms(asked: Option<&str>, instant: Option<&str>) -> u64 {
    asked
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(if xl_window::parse_switch(instant) { 0 } else { 250 })
}

#[derive(Default)]
struct Steer {
    x: f32,
    at: u64,
}

impl Steer {
    fn smooth(&mut self, pad: PadState, now: u64, ramp_ms: u64) -> PadState {
        let target = pad.left_x;
        let elapsed = now.saturating_sub(self.at).min(100_000);
        self.at = now;
        if ramp_ms == 0 {
            self.x = target;
            return pad;
        }
        let mut step = elapsed as f32 / (ramp_ms as f32 * 1000.0);
        if target.abs() < self.x.abs() || target * self.x < 0.0 {
            step *= 2.0;
        }
        let gap = target - self.x;
        self.x = if gap.abs() <= step {
            target
        } else {
            self.x + step * gap.signum()
        };
        PadState {
            left_x: self.x,
            ..pad
        }
    }
}

struct State {
    slots: [Slot; DEVICES],
    callbacks: Vec<Registration>,
    /// Asynchronous enumerations, delivered by the next poll.
    pending: Vec<Event>,
    /// Device callbacks running now: token and thread.
    running: Vec<(u64, ThreadId)>,
    /// Eased keyboard left-stick X (`VICTORY_KEY_STEER_MS`).
    steer: Steer,
    /// The stand-in pad as the last poll made it, before the mouse's stick
    /// is added at a read (`look::apply`).
    #[cfg(not(windows))]
    fallback_base: PadState,
    /// Native KB/M pause/settings menu mouse stepper.
    #[cfg(windows)]
    menu_stepper: mouse::MenuStepper,
    /// Native KB/M Weapon/Radio Wheel radial stick.
    #[cfg(windows)]
    wheel_stick: mouse::WheelStick,
    /// Latched scroll wheel key (0x81 up / 0x82 down) and expiry timestamp (us).
    #[cfg(windows)]
    wheel_hold: (u8, u64),
    /// Latched map zoom direction (1=RT in / 2=LT out) and expiry timestamp (us).
    #[cfg(windows)]
    zoom_hold: (u8, u64),
}

pub(crate) struct Hub {
    object: Object,
    devices: [Device; DEVICES],
    /// Apart from the state: XInput can be slow, and the title reads
    /// readings every frame.
    source: Mutex<Box<dyn Source>>,
    /// The title sees one pad ([`one_pad`]).
    one_pad: bool,
    state: Mutex<State>,
    /// A device callback returned.
    returned: Condvar,
}

fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

// SAFETY: the back pointers are set before the hub is shared and never
// change; what changes sits behind the mutex or is atomic.
unsafe impl Send for Hub {}
// SAFETY: as above.
unsafe impl Sync for Hub {}

static START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Microseconds, the clock of every timestamp we hand out.
fn now() -> u64 {
    START.elapsed().as_micros() as u64
}

impl Hub {
    fn new(source: Box<dyn Source>, one_pad: bool) -> &'static Hub {
        let hub = Box::into_raw(Box::new(Hub {
            object: Object {
                vtable: &INPUT,
                hub: std::ptr::null(),
            },
            devices: std::array::from_fn(Device::new),
            source: Mutex::new(source),
            one_pad,
            state: Mutex::new(State {
                slots: Default::default(),
                callbacks: Vec::new(),
                pending: Vec::new(),
                running: Vec::new(),
                steer: Steer::default(),
                #[cfg(not(windows))]
                fallback_base: PadState::default(),
                #[cfg(windows)]
                menu_stepper: mouse::MenuStepper::default(),
                #[cfg(windows)]
                wheel_stick: mouse::WheelStick::default(),
                #[cfg(windows)]
                wheel_hold: (0, 0),
                #[cfg(windows)]
                zoom_hold: (0, 0),
            }),
            returned: Condvar::new(),
        }));
        // SAFETY: just allocated and never freed; nothing else sees it yet.
        unsafe {
            (*hub).object.hub = hub;
            for device in &mut (*hub).devices {
                device.hub = hub;
            }
            &*hub
        }
    }

    /// A hub over the host's input, polled from now on: every [`POLL`], and
    /// at once when a key or pad changes ([`woken`]).
    fn start(source: Box<dyn Source>) -> &'static Hub {
        let hub = Hub::new(source, one_pad());
        hub.poll();
        let _ = std::thread::Builder::new().name("xel-input".into()).spawn(move || {
            let mut last = Instant::now();
            loop {
                if waking() {
                    woken(POLL);
                    // Not more than once a millisecond (a moving stick
                    // sends an event per report).
                    if let Some(rest) = POLL_GAP.checked_sub(last.elapsed()) {
                        std::thread::sleep(rest);
                    }
                } else {
                    std::thread::sleep(POLL);
                }
                last = Instant::now();
                hub.poll();
            }
        });
        hub
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Reads the host once; device callbacks run on the calling thread.
    fn poll(&self) {
        let (pads, keys, mouse) = {
            let mut source = lock(&self.source);
            let pads: [_; PADS] = std::array::from_fn(|slot| source.pad(slot));
            let keys = source.keys();
            let stand_in_active = self.one_pad || pads.iter().all(Option::is_none);
            let mouse = source.mouse_pad(stand_in_active);
            (pads, keys, mouse)
        };
        let events = self
            .state()
            .poll(&self.devices, self.one_pad, pads, keys, mouse);
        self.deliver(events);
    }

    /// Runs callbacks, never under our lock: they call back into us. One
    /// unregistered since the event was taken does not run, and
    /// `UnregisterCallback` waits for one that runs.
    fn deliver(&self, events: Vec<Event>) {
        let me = std::thread::current().id();
        for e in events {
            let r = e.registration;
            {
                let mut state = self.state();
                if !state.callbacks.iter().any(|c| c.token == r.token) {
                    continue;
                }
                state.running.push((r.token, me));
            }
            (r.callback)(
                r.token,
                r.context as *mut c_void,
                &self.devices[e.device],
                e.timestamp,
                e.current,
                e.previous,
            );
            let mut state = self.state();
            if let Some(i) = state.running.iter().position(|&x| x == (r.token, me)) {
                state.running.swap_remove(i);
            }
            self.returned.notify_all();
        }
    }

    fn index(&self, device: *const Device) -> Option<usize> {
        self.devices.iter().position(|d| std::ptr::eq(d, device))
    }
}

impl State {
    fn poll(
        &mut self,
        devices: &[Device; DEVICES],
        one_pad: bool,
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        mouse: PadState,
    ) -> Vec<Event> {
        let now = now();
        let mut events = std::mem::take(&mut self.pending);
        #[allow(unused_mut)]
        let mut keys = keys;
        #[cfg(windows)]
        let stand_in = if mouse::native_input() {
            const WHEEL_HOLD_US: u64 = 55_000;
            let nm = mouse::read_native();
            let in_menu = crate::loader::keyboard_events::IN_MENU.load(Ordering::Relaxed);
            let in_map = crate::loader::keyboard_events::IN_MAP.load(Ordering::Relaxed);
            let in_wheel = crate::loader::keyboard_events::IN_WHEEL.load(Ordering::Relaxed);

            // Mouse buttons 1..5 -> F13..F17 on the title's keyboard device.
            for (bit, (vk, scan)) in [
                (0x7cu8, 0x64u32),
                (0x7d, 0x65),
                (0x7e, 0x66),
                (0x7f, 0x67),
                (0x80, 0x68),
            ]
            .into_iter()
            .enumerate()
            {
                if nm.buttons & (1u8 << bit) != 0 && !keys.iter().any(|k| k.virtual_key == vk) {
                    keys.push(KeyState {
                        scan_code: scan,
                        virtual_key: vk,
                        ..Default::default()
                    });
                }
            }

            // Mouse wheel -> native WheelUp/WheelDown (0x81/0x82) outside map,
            // or RT/LT map zoom inside map, latched briefly so 20-30 FPS polls never miss notches.
            if !in_map {
                if nm.wheel > 0 {
                    self.wheel_hold = (0x81, now + WHEEL_HOLD_US);
                } else if nm.wheel < 0 {
                    self.wheel_hold = (0x82, now + WHEEL_HOLD_US);
                }
                if self.wheel_hold.0 != 0 && now <= self.wheel_hold.1 {
                    let vk = self.wheel_hold.0;
                    let scan = if vk == 0x81 { 0x69 } else { 0x6a };
                    if !keys.iter().any(|k| k.virtual_key == vk) {
                        keys.push(KeyState {
                            scan_code: scan,
                            virtual_key: vk,
                            ..Default::default()
                        });
                    }
                } else {
                    self.wheel_hold = (0, 0);
                }
            } else {
                self.wheel_hold = (0, 0);
            }

            let mut zoom = (0.0f32, 0.0f32);
            if in_menu && in_map {
                if nm.wheel > 0 {
                    self.zoom_hold = (1, now + WHEEL_HOLD_US);
                } else if nm.wheel < 0 {
                    self.zoom_hold = (2, now + WHEEL_HOLD_US);
                }
                if self.zoom_hold.0 == 1 && now <= self.zoom_hold.1 {
                    zoom.1 = 1.0; // RT = zoom in
                } else if self.zoom_hold.0 == 2 && now <= self.zoom_hold.1 {
                    zoom.0 = 1.0; // LT = zoom out
                } else {
                    self.zoom_hold = (0, 0);
                }
            } else {
                self.zoom_hold = (0, 0);
            }

            let mut pad = PadState::default();
            // The wheel first: opened where walking is off, the menu flag
            // goes down at the next look (`keyboard_events::context`, every
            // 50 ms), and meanwhile the mouse would step as in a menu.
            if in_wheel {
                self.menu_stepper.clear();
                let (wx, wy) = self.wheel_stick.step(nm.raw, mouse::sensitivity());
                pad.right_x = wx;
                pad.right_y = wy;
            } else if in_menu {
                self.wheel_stick.clear();
                if in_map {
                    self.menu_stepper.clear();
                    pad.left_x = nm.stick[0];
                    pad.left_y = nm.stick[1];
                    pad.left_trigger = zoom.0;
                    pad.right_trigger = zoom.1;
                } else {
                    pad.buttons |= self.menu_stepper.step(now, nm.raw);
                }
            } else {
                self.menu_stepper.clear();
                self.wheel_stick.clear();
                pad.right_x = nm.stick[0];
                pad.right_y = nm.stick[1];
                if crate::loader::keyboard_events::arrows_are_dpad() {
                    pad.buttons |= arrows_dpad(&keys);
                }
            }
            with_held_axes(pad, crate::loader::keyboard_events::held_axes())
        } else if mouse::enabled() {
            self.steer.smooth(mouse::read(&keys), now, key_steer_ms())
        } else {
            self.steer
                .smooth(merged(fallback(&keys), mouse), now, key_steer_ms())
        };
        #[cfg(not(windows))]
        let stand_in = self
            .steer
            .smooth(merged(fallback(&keys), mouse), now, key_steer_ms());
        if one_pad {
            let pad = pads.into_iter().flatten().fold(stand_in, merged);
            #[cfg(not(windows))]
            {
                self.fallback_base = pad;
            }
            self.update(devices, FALLBACK, Some(Value::Pad(pad)), now, &mut events);
            self.update(devices, KEYBOARD, Some(Value::Keys(keys)), now, &mut events);
            return events;
        }
        let any_pad = pads.iter().any(Option::is_some);
        for (slot, pad) in pads.into_iter().enumerate() {
            self.update(devices, slot, pad.map(Value::Pad), now, &mut events);
        }
        #[cfg(not(windows))]
        {
            self.fallback_base = stand_in;
        }
        let fallback = (!any_pad).then_some(Value::Pad(stand_in));
        self.update(devices, FALLBACK, fallback, now, &mut events);
        self.update(devices, KEYBOARD, Some(Value::Keys(keys)), now, &mut events);
        events
    }

    /// Records a device's state: a reading when it changed, callbacks when
    /// the device came or went.
    fn update(
        &mut self,
        devices: &[Device; DEVICES],
        index: usize,
        value: Option<Value>,
        now: u64,
        events: &mut Vec<Event>,
    ) {
        let slot = &mut self.slots[index];
        let was = slot.connected;
        slot.connected = value.is_some();
        if let Some(value) = value
            && (!was || slot.history.back().is_none_or(|r| r.value != value))
        {
            slot.sequence += 1;
            if slot.history.len() == HISTORY {
                slot.history.pop_front();
            }
            slot.history.push_back(Ref::new(Reading {
                vtable: &READING,
                refs: AtomicU32::new(1),
                device: &devices[index],
                sequence: slot.sequence,
                timestamp: now,
                value,
            }));
        }
        if was != slot.connected {
            tracing::info!(device = index, connected = !was, "input device");
            let (current, previous) = if was {
                (0, STATUS_CONNECTED)
            } else {
                (STATUS_CONNECTED, 0)
            };
            events.extend(
                self.callbacks
                    .iter()
                    .filter(|r| r.matches(devices, index) && r.status & STATUS_CONNECTED != 0)
                    .map(|r| r.event(index, now, current, previous)),
            );
        }
    }
}

#[cfg(windows)]
fn host() -> Box<dyn Source> {
    Box::new(host::Host::default())
}

/// Seconds after the title first reads input in which `XEL_AUTO_ENTER`
/// presses Enter, as VIctoria's benchmark runs do.
const ENTER_SECONDS: std::ops::Range<f64> = 5.0..65.0;

/// Whether the automatic Enter is down at `seconds`: briefly, once a second.
fn enter_down(seconds: f64) -> bool {
    ENTER_SECONDS.contains(&seconds) && seconds.fract() < 0.15
}

/// Enter as a key held in the window reports it (HID usage, carriage return).
fn enter_key() -> KeyState {
    KeyState { scan_code: 0x28, code_point: 0x0d, virtual_key: 0x0d, dead_key: false }
}

/// Keys held in the title's window (`xl-window` events, through the
/// window module's message pump).
static HELD_KEYS: Mutex<Vec<KeyState>> = Mutex::new(Vec::new());

/// A window event for input: keys held, focus; a key or pad change wakes
/// the poll, so the title's next read has it. Called as each event comes
/// (on the window's thread, `xl_window::threaded`).
pub(crate) fn host_event(e: &xl_window::Event) {
    #[cfg(not(windows))]
    look::event(e);
    let mut held = HELD_KEYS.lock().unwrap_or_else(PoisonError::into_inner);
    match *e {
        xl_window::Event::Key { usage, down, .. } => {
            let Some(vk) = super::window::virtual_key(usage) else { return };
            held.retain(|k| k.virtual_key != vk as u8);
            if down {
                let ch = match vk {
                    0x41..=0x5a => vk + 0x20,
                    0x30..=0x39 | 0x20 | 0x0d => vk,
                    _ => 0,
                };
                held.push(KeyState { scan_code: usage, code_point: ch, virtual_key: vk as u8, dead_key: false });
            }
        }
        xl_window::Event::Focus(false) => held.clear(),
        // Mouse motion is taken at each read; buttons and the wheel are
        // polled.
        xl_window::Event::Gamepad | xl_window::Event::MouseButton { .. } | xl_window::Event::Wheel { .. } => {}
        _ => return,
    }
    drop(held);
    wake_poll();
}

#[cfg(not(windows))]
fn host() -> Box<dyn Source> {
    /// Pads from SDL (XInput-style bits there), keys from the window. The
    /// pads are read once a poll (at slot 0; slots are asked in order).
    struct Sdl {
        pads: Vec<xl_window::Pad>,
    }
    const BUTTONS: [(u16, u32); 14] = [
        (0x0001, UP),
        (0x0002, DOWN),
        (0x0004, LEFT),
        (0x0008, RIGHT),
        (0x0010, MENU),
        (0x0020, VIEW),
        (0x0040, LEFT_STICK),
        (0x0080, RIGHT_STICK),
        (0x0100, LEFT_SHOULDER),
        (0x0200, RIGHT_SHOULDER),
        (0x1000, A),
        (0x2000, B),
        (0x4000, X),
        (0x8000, Y),
    ];
    /// `XEL_AUTO_ENTER=1`: Enter and the first pad's A down briefly once a
    /// second, from 5 to 65 s after the title first reads input, as
    /// VIctoria's benchmark runs do: that gets past the start screens and
    /// skips the opening cutscene, straight into the world.
    fn auto_enter() -> bool {
        use std::time::Instant;
        static ON: LazyLock<bool> = LazyLock::new(|| std::env::var("XEL_AUTO_ENTER").is_ok_and(|v| v == "1"));
        static SINCE: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        *ON && crate::modules::gameinput::enter_down(SINCE.get_or_init(Instant::now).elapsed().as_secs_f64())
    }

    /// `XEL_PRESS=<seconds>:<button>,...`: pad buttons (A, B, X, Y, Menu,
    /// View, Up, Down, Left, Right) pressed 0.2 s that long after input
    /// starts, on a stand-in pad in slot 0 when there is no real one.
    fn pressed() -> Option<u32> {
        use std::time::{Duration, Instant};
        static SCRIPT: LazyLock<Option<(Instant, Vec<(Duration, u32)>)>> = LazyLock::new(|| {
            let list = std::env::var("XEL_PRESS").ok()?;
            let presses = list
                .split(',')
                .filter_map(|e| {
                    let (at, b) = e.split_once(':')?;
                    let bit = match b.trim() {
                        "A" => A,
                        "B" => B,
                        "X" => X,
                        "Y" => Y,
                        "Menu" => MENU,
                        "View" => VIEW,
                        "Up" => UP,
                        "Down" => DOWN,
                        "Left" => LEFT,
                        "Right" => RIGHT,
                        _ => return None,
                    };
                    Some((Duration::try_from_secs_f64(at.trim().parse().ok()?).ok()?, bit))
                })
                .collect();
            Some((Instant::now(), presses))
        });
        let live = match (control_presses(), auto_enter()) {
            (l, false) => l,
            (l, true) => Some(l.unwrap_or(0) | A),
        };
        let Some((start, presses)) = SCRIPT.as_ref() else { return live };
        let now = start.elapsed();
        let scripted = presses.iter().filter(|(at, _)| now >= *at && now < *at + Duration::from_millis(200)).fold(0, |all, (_, b)| all | b);
        Some(scripted | live.unwrap_or(0))
    }

    /// `XEL_CONTROL=<dir>`: a file `<dir>/press` naming buttons (as
    /// `XEL_PRESS`, one per line or comma) is taken and each held 0.2 s
    /// from then: input from outside the game while it runs (an agent
    /// driving it with no access to the desktop). Looked for every 50 ms.
    fn control_presses() -> Option<u32> {
        use std::sync::Mutex;
        use std::time::{Duration, Instant};
        let dir = std::env::var_os("XEL_CONTROL")?;
        static STATE: Mutex<(Option<Instant>, Vec<(Instant, u32)>)> = Mutex::new((None, Vec::new()));
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        if st.0.is_none_or(|t| now.duration_since(t) >= Duration::from_millis(50)) {
            st.0 = Some(now);
            let path = std::path::Path::new(&dir).join("press");
            if let Ok(text) = std::fs::read_to_string(&path) {
                let _ = std::fs::remove_file(&path);
                // Pressed one after another, 0.3 s apart.
                let mut at = now;
                for b in text.split([',', '\n']).map(str::trim).filter(|b| !b.is_empty()) {
                    let bit = match b {
                        "A" => A,
                        "B" => B,
                        "X" => X,
                        "Y" => Y,
                        "Menu" => MENU,
                        "View" => VIEW,
                        "Up" => UP,
                        "Down" => DOWN,
                        "Left" => LEFT,
                        "Right" => RIGHT,
                        _ => continue,
                    };
                    st.1.push((at, bit));
                    at += Duration::from_millis(300);
                }
            }
        }
        st.1.retain(|(at, _)| now < *at + Duration::from_millis(200));
        Some(st.1.iter().filter(|(at, _)| now >= *at).fold(0, |all, (_, b)| all | b))
    }
    /// A pad button by name: as `XEL_PRESS`, and LB, RB, LS, RS.
    fn button_named(name: &str) -> Option<u32> {
        Some(match name {
            "A" => A,
            "B" => B,
            "X" => X,
            "Y" => Y,
            "Menu" => MENU,
            "View" => VIEW,
            "Up" => UP,
            "Down" => DOWN,
            "Left" => LEFT,
            "Right" => RIGHT,
            "LB" => LEFT_SHOULDER,
            "RB" => RIGHT_SHOULDER,
            "LS" => LEFT_STICK,
            "RS" => RIGHT_STICK,
            _ => return None,
        })
    }

    /// `XEL_CONTROL=<dir>`, the file `<dir>/hold`: lines `<seconds> <what>...`
    /// held that long, one line after the other (a new file is queued after
    /// what is still held). `<what>`: `LX=`, `LY=`, `RX=`, `RY=` (-1 to 1, up
    /// positive), `LT=`, `RT=` (0 to 1), or button names; a line of only
    /// seconds waits. `<dir>/hold` with `stop` drops what is queued. Walking
    /// needs a stick held, which `press` (0.2 s taps) cannot do.
    fn control_held() -> PadState {
        use std::sync::Mutex;
        use std::time::{Duration, Instant};
        static STATE: Mutex<(Option<Instant>, Vec<(Instant, Instant, PadState)>)> = Mutex::new((None, Vec::new()));
        let Some(dir) = std::env::var_os("XEL_CONTROL") else { return PadState::default() };
        let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        if st.0.is_none_or(|t| now.duration_since(t) >= Duration::from_millis(50)) {
            st.0 = Some(now);
            let path = std::path::Path::new(&dir).join("hold");
            if let Ok(text) = std::fs::read_to_string(&path) {
                let _ = std::fs::remove_file(&path);
                if text.trim() == "stop" {
                    st.1.clear();
                }
                let mut at = st.1.iter().map(|h| h.1).max().filter(|&e| e > now).unwrap_or(now);
                for line in text.lines() {
                    let mut words = line.split_whitespace();
                    let Some(secs) = words.next().and_then(|w| w.parse::<f64>().ok()).and_then(|v| Duration::try_from_secs_f64(v).ok()) else {
                        continue;
                    };
                    let mut pad = PadState::default();
                    for w in words {
                        if let Some((k, v)) = w.split_once('=') {
                            let v: f32 = v.parse().unwrap_or(0.0);
                            match k {
                                "LX" => pad.left_x = v.clamp(-1.0, 1.0),
                                "LY" => pad.left_y = v.clamp(-1.0, 1.0),
                                "RX" => pad.right_x = v.clamp(-1.0, 1.0),
                                "RY" => pad.right_y = v.clamp(-1.0, 1.0),
                                "LT" => pad.left_trigger = v.clamp(0.0, 1.0),
                                "RT" => pad.right_trigger = v.clamp(0.0, 1.0),
                                _ => {}
                            }
                        } else if let Some(bit) = button_named(w) {
                            pad.buttons |= bit;
                        }
                    }
                    st.1.push((at, at + secs, pad));
                    at += secs;
                }
            }
        }
        st.1.retain(|h| now < h.1);
        st.1.iter().filter(|h| now >= h.0).fold(PadState::default(), |all, h| merged(all, h.2))
    }

    impl Source for Sdl {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            if slot == 0 {
                self.pads = xl_window::pads();
            }
            let held = if slot == 0 { control_held() } else { PadState::default() };
            if slot == 0
                && self.pads.is_empty()
                && let Some(buttons) = pressed()
            {
                return Some(merged(PadState { buttons, ..PadState::default() }, held));
            }
            if slot == 0 && self.pads.is_empty() && held != PadState::default() {
                return Some(held);
            }
            let p = *self.pads.get(slot)?;
            // With a real pad the start screen listens to it: the automatic
            // Enter is its A too.
            let auto = if slot == 0 && auto_enter() { A } else { 0 };
            let live = pressed().unwrap_or(0);
            Some(merged(held, PadState {
                buttons: live | BUTTONS.iter().filter(|(b, _)| p.buttons & b != 0).fold(auto, |all, (_, bit)| all | bit),
                left_trigger: p.triggers.0,
                right_trigger: p.triggers.1,
                left_x: p.left.0,
                left_y: p.left.1,
                right_x: p.right.0,
                right_y: p.right.1,
            }))
        }
        fn mouse_pad(&mut self, _active: bool) -> PadState {
            look::pad()
        }
        fn keys(&mut self) -> Vec<KeyState> {
            let mut keys = HELD_KEYS.lock().unwrap_or_else(PoisonError::into_inner).clone();
            keys.extend(look::wheel_key());
            if auto_enter() && !keys.iter().any(|k| k.virtual_key == 0x0D) {
                keys.push(KeyState { virtual_key: 0x0D, ..crate::modules::gameinput::enter_key() });
            }
            keys
        }
        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            xl_window::rumble(slot, low, high);
        }
    }
    Box::new(Sdl { pads: Vec::new() })
}

static HUB: LazyLock<&'static Hub> = LazyLock::new(|| Hub::start(host()));

type This = *const Object;
type Out = *mut *const c_void;

/// The DLL's only export (ordinal 1): the input object, static and shared.
pub(crate) extern "win64" fn GameInputCreate(out: *mut This) -> HRESULT {
    tracing::info!("GameInputCreate");
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes room for a pointer.
    unsafe { out.write(&HUB.object) };
    S_OK
}

fn hub(this: This) -> &'static Hub {
    // SAFETY: `this` is a hub's object; hubs are never freed.
    unsafe { &*(*this).hub }
}

/// Clears a COM out pointer and returns `hr`.
fn fail(out: Out, hr: HRESULT) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(std::ptr::null()) };
    }
    hr
}

/// Gives the title a reference to `reading`, or fails as with none.
fn hand(out: Out, reading: Option<&Ref>) -> HRESULT {
    match reading {
        _ if out.is_null() => E_INVALIDARG,
        Some(reading) => {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(reading.share().cast()) };
            S_OK
        }
        None => fail(out, READING_NOT_FOUND),
    }
}

extern "win64" fn no_interface(_: *const c_void, _iid: *const c_void, out: Out) -> HRESULT {
    tracing::warn!("input QueryInterface not implemented");
    fail(out, E_NOINTERFACE)
}
/// The input object and devices live as long as the process.
extern "win64" fn add_ref(_: *const c_void) -> u32 {
    1
}

extern "win64" fn timestamp(_: This) -> u64 {
    now()
}

extern "win64" fn current_reading(
    this: This,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let mut state = hub.state();
    #[cfg(windows)]
    if kind & GAMEPAD_KIND != 0 && mouse::enabled() && state.slots[FALLBACK].connected {
        let base = state.slots[FALLBACK]
            .history
            .back()
            .and_then(|r| match r.value {
                Value::Pad(p) => Some(p),
                Value::Keys(_) => None,
            });
        if let Some(base) = base {
            let pad = mouse::sample_for_frame(base);
            if pad != base {
                let mut ignored = Vec::new();
                state.update(
                    &hub.devices,
                    FALLBACK,
                    Some(Value::Pad(pad)),
                    now(),
                    &mut ignored,
                );
            }
        }
    }
    // The mouse's stick for this frame, read now (`look`).
    #[cfg(not(windows))]
    if kind & GAMEPAD_KIND != 0 && look::enabled() && state.slots[FALLBACK].connected {
        let pad = look::apply(state.fallback_base);
        let mut ignored = Vec::new();
        state.update(&hub.devices, FALLBACK, Some(Value::Pad(pad)), now(), &mut ignored);
    }
    let newest = |i: usize| {
        state.slots[i]
            .history
            .back()
            .filter(|r| r.kind() & kind != 0)
    };
    let found = if device.is_null() {
        (0..DEVICES)
            .filter(|&i| state.slots[i].connected)
            .filter_map(newest)
            .max_by_key(|r| r.timestamp)
    } else {
        match hub.index(device) {
            None => return fail(out, E_INVALIDARG),
            Some(i) if !state.slots[i].connected => return fail(out, DEVICE_DISCONNECTED),
            Some(i) => newest(i),
        }
    };
    tracing::trace!(
        kind = format_args!("{kind:#x}"),
        device = ?hub.index(device),
        sequence = found.map(|r| r.sequence),
        "current reading"
    );
    hand(out, found)
}

/// The reading after (`forward`) or before `reference` on its device.
fn relative(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
    forward: bool,
) -> HRESULT {
    if reference.is_null() {
        return fail(out, E_INVALIDARG);
    }
    let hub = hub(this);
    // SAFETY: a reading we handed out and the title still holds.
    let reference = unsafe { &*reference };
    // shortcut: with no device given only the reference's device is walked,
    // not every device's readings in time order; the title walks
    // only keyboard readings (one device) and the current pad's previous one.
    let Some(index) = hub.index(reference.device) else {
        return fail(out, E_INVALIDARG);
    };
    if !device.is_null() && !std::ptr::eq(device, reference.device) {
        return fail(out, E_INVALIDARG);
    }
    let state = hub.state();
    let history = &state.slots[index].history;
    if history
        .front()
        .is_none_or(|oldest| reference.sequence < oldest.sequence)
    {
        return fail(out, REFERENCE_TOO_OLD);
    }
    let wanted = |r: &&Ref| r.kind() & kind != 0;
    let found = if forward {
        history
            .iter()
            .filter(|r| r.sequence > reference.sequence)
            .find(wanted)
    } else {
        history
            .iter()
            .rev()
            .filter(|r| r.sequence < reference.sequence)
            .find(wanted)
    };
    hand(out, found)
}
extern "win64" fn next_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, true)
}
extern "win64" fn previous_reading(
    this: This,
    reference: *const Reading,
    kind: u32,
    device: *const Device,
    out: Out,
) -> HRESULT {
    relative(this, reference, kind, device, out, false)
}
/// The device's reading at `time`, among those still kept.
extern "win64" fn temporal_reading(
    this: This,
    time: u64,
    device: *const Device,
    out: Out,
) -> HRESULT {
    let hub = hub(this);
    let Some(index) = hub.index(device) else {
        return fail(out, E_INVALIDARG);
    };
    let state = hub.state();
    let history = &state.slots[index].history;
    hand(out, history.iter().rev().find(|r| r.timestamp <= time))
}

static NEXT_TOKEN: AtomicU64 = AtomicU64::new(1);

fn token(out: *mut u64) -> HRESULT {
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(NEXT_TOKEN.fetch_add(1, Ordering::Relaxed)) };
    }
    S_OK
}

// shortcut: reading callbacks never run; the title registers none
// (it polls).
extern "win64" fn register_reading(
    _: This,
    _device: *const c_void,
    _kind: u32,
    _threshold: f32,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    tracing::warn!("input reading callbacks are never called");
    token(out)
}

/// Device callbacks run on our poll thread when a device comes or goes.
/// Enumeration reports the devices already there: blocking on the caller's
/// thread before we return (the title registers holding a lock its callback
/// takes again), asynchronous on the next poll.
extern "win64" fn register_device(
    this: This,
    device: *const Device,
    kind: u32,
    status: u32,
    enumeration: u32,
    context: *mut c_void,
    callback: Option<DeviceCallback>,
    out: *mut u64,
) -> HRESULT {
    let Some(callback) = callback else {
        return E_INVALIDARG;
    };
    let hub = hub(this);
    let registration = Registration {
        token: NEXT_TOKEN.fetch_add(1, Ordering::Relaxed),
        device: device as usize,
        kind,
        status,
        context: context as usize,
        callback,
    };
    let mut found = Vec::new();
    {
        let mut state = hub.state();
        if enumeration != 0 && status & STATUS_CONNECTED != 0 {
            let now = now();
            found = (0..DEVICES)
                .filter(|&i| state.slots[i].connected && registration.matches(&hub.devices, i))
                .map(|i| registration.event(i, now, STATUS_CONNECTED, 0))
                .collect();
        }
        tracing::info!(
            kind = format_args!("{kind:#x}"),
            enumeration,
            devices = found.len(),
            "input device callback"
        );
        state.callbacks.push(registration);
        if enumeration == ASYNC_ENUMERATION {
            state.pending.append(&mut found);
        }
    }
    if !out.is_null() {
        // SAFETY: checked non-null.
        unsafe { out.write(registration.token) };
    }
    hub.deliver(found);
    S_OK
}
/// Guide button and keyboard layout callbacks: neither ever changes here.
extern "win64" fn register_other(
    _: This,
    _device: *const c_void,
    _context: *mut c_void,
    _callback: *const c_void,
    out: *mut u64,
) -> HRESULT {
    token(out)
}

fn forget(this: This, token: u64) {
    let mut state = hub(this).state();
    state.callbacks.retain(|r| r.token != token);
    state.pending.retain(|e| e.registration.token != token);
}
extern "win64" fn stop_callback(this: This, token: u64) {
    forget(this, token);
}
/// Stops the callback, then waits up to `timeout` µs for a call of it that
/// is running; false on time-out, or from inside that callback (it cannot
/// wait for itself), as documented. Either way it is never called again.
extern "win64" fn unregister_callback(this: This, token: u64, timeout: u64) -> bool {
    forget(this, token);
    let hub = hub(this);
    let me = std::thread::current().id();
    let deadline = Instant::now().checked_add(Duration::from_micros(timeout));
    let mut state = hub.state();
    loop {
        let running = state.running.iter().filter(|r| r.0 == token);
        if running.clone().any(|r| r.1 == me) {
            return false;
        }
        if running.count() == 0 {
            return true;
        }
        state = match deadline {
            None => hub
                .returned
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner),
            Some(deadline) => {
                let Some(left) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                let waited = hub.returned.wait_timeout(state, left);
                waited.unwrap_or_else(PoisonError::into_inner).0
            }
        };
    }
}

/// Dispatcher and aggregate device: no title of ours asks for them.
extern "win64" fn create_dispatcher(_: This, out: Out) -> HRESULT {
    tracing::warn!("input dispatcher not implemented");
    fail(out, E_NOTIMPL)
}
extern "win64" fn create_aggregate(_: This, _kind: u32, out: Out) -> HRESULT {
    tracing::warn!("aggregate input device not implemented");
    fail(out, E_NOTIMPL)
}
extern "win64" fn find_by_id(this: This, id: *const [u8; 32], out: Out) -> HRESULT {
    if id.is_null() || out.is_null() {
        return fail(out, E_INVALIDARG);
    }
    // SAFETY: checked non-null; the title passes a device id.
    let id = unsafe { &*id };
    match hub(this).devices.iter().find(|d| d.info.id == *id) {
        Some(device) => {
            // SAFETY: checked non-null.
            unsafe { out.write((device as *const Device).cast()) };
            S_OK
        }
        None => fail(out, DEVICE_NOT_FOUND),
    }
}
/// Lookup by object, platform handle or platform string: our devices have
/// none of these.
extern "win64" fn find_device(_: This, _value: *const c_void, out: Out) -> HRESULT {
    fail(out, DEVICE_NOT_FOUND)
}
extern "win64" fn enable_oem_device(
    _: This,
    _vendor: u16,
    _product: u16,
    _interface: u8,
    _collection: u8,
) -> HRESULT {
    S_OK
}
extern "win64" fn set_focus_policy(_: This, _policy: u32) {}

static INPUT: Table<22> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    timestamp as *const (),           // 0x18
    current_reading as *const (),     // 0x20
    next_reading as *const (),        // 0x28
    previous_reading as *const (),    // 0x30
    temporal_reading as *const (),    // 0x38
    register_reading as *const (),    // 0x40
    register_device as *const (),     // 0x48
    register_other as *const (),      // 0x50 guide button
    register_other as *const (),      // 0x58 keyboard layout
    stop_callback as *const (),       // 0x60
    unregister_callback as *const (), // 0x68
    create_dispatcher as *const (),   // 0x70
    create_aggregate as *const (),    // 0x78
    find_by_id as *const (),          // 0x80
    find_device as *const (),         // 0x88 by object
    find_device as *const (),         // 0x90 by platform handle
    find_device as *const (),         // 0x98 by platform string
    enable_oem_device as *const (),   // 0xa0
    set_focus_policy as *const (),    // 0xa8
]);

extern "win64" fn device_info(this: *const Device) -> *const DeviceInfo {
    // SAFETY: one of our devices.
    unsafe { &(*this).info }
}
extern "win64" fn device_status(this: *const Device) -> u32 {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    if device.hub().state().slots[device.index].connected {
        STATUS_CONNECTED
    } else {
        0
    }
}
// shortcut: trigger motors are dropped (XInput has none). The host API that
// drives them without a redistributable is Windows.Gaming.Input (WinRT
// `Gamepad.Vibration`), which needs WinRT bindings this crate lacks outside
// diagnostics builds; the title sends trigger levels in slot 0x50.
extern "win64" fn set_rumble(this: *const Device, params: *const [f32; 4]) {
    // SAFETY: one of our devices.
    let device = unsafe { &*this };
    let one_pad = device.hub().one_pad;
    if device.index >= PADS && !(one_pad && device.index == FALLBACK) {
        return;
    }
    let [low, high, ..] = if params.is_null() {
        [0.0; 4]
    } else {
        // SAFETY: checked non-null; four motor levels.
        unsafe { *params }
    };
    let speed = |level: f32| (level.clamp(0.0, 1.0) * f32::from(u16::MAX)) as u16;
    let mut source = lock(&device.hub().source);
    if one_pad {
        // The one pad is every host pad.
        for slot in 0..PADS {
            if source.pad(slot).is_some() {
                source.rumble(slot, speed(low), speed(high));
            }
        }
    } else {
        source.rumble(device.index, speed(low), speed(high));
    }
}
extern "win64" fn unsupported<const SLOT: usize>(_: *const c_void) -> HRESULT {
    tracing::warn!(
        slot = format_args!("{SLOT:#x}"),
        "input device method not implemented"
    );
    E_NOTIMPL
}

static DEVICE: Table<21> = Table([
    no_interface as *const (),        // 0x00
    add_ref as *const (),             // 0x08 AddRef
    add_ref as *const (),             // 0x10 Release
    device_info as *const (),         // 0x18
    device_status as *const (),       // 0x20
    unsupported::<0x28> as *const (), // battery
    unsupported::<0x30> as *const (), // force feedback
    unsupported::<0x38> as *const (), //
    unsupported::<0x40> as *const (), //
    unsupported::<0x48> as *const (), // haptics
    set_rumble as *const (),          // 0x50
    unsupported::<0x58> as *const (), // input synchronization
    unsupported::<0x60> as *const (), //
    unsupported::<0x68> as *const (), // power off
    unsupported::<0x70> as *const (), // raw device access
    unsupported::<0x78> as *const (), //
    unsupported::<0x80> as *const (), //
    unsupported::<0x88> as *const (), //
    unsupported::<0x90> as *const (), //
    unsupported::<0x98> as *const (), //
    unsupported::<0xa0> as *const (), //
]);

fn reading<'a>(this: *const Reading) -> &'a Reading {
    // SAFETY: a reading we handed out and the title still holds.
    unsafe { &*this }
}
extern "win64" fn reading_add_ref(this: *const Reading) -> u32 {
    reading(this).refs.fetch_add(1, Ordering::Relaxed) + 1
}
extern "win64" fn reading_release(this: *const Reading) -> u32 {
    let left = reading(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if left == 0 {
        // SAFETY: the last reference is gone; `Ref::new` boxed it.
        drop(unsafe { Box::from_raw(this.cast_mut()) });
    }
    left
}
extern "win64" fn input_kind(this: *const Reading) -> u32 {
    reading(this).kind()
}
extern "win64" fn sequence_number(this: *const Reading, kind: u32) -> u64 {
    let reading = reading(this);
    if reading.kind() & kind != 0 {
        reading.sequence
    } else {
        0
    }
}
extern "win64" fn reading_timestamp(this: *const Reading) -> u64 {
    reading(this).timestamp
}
extern "win64" fn reading_device(this: *const Reading, out: *mut *const Device) {
    if !out.is_null() {
        // SAFETY: checked non-null; devices need no reference.
        unsafe { out.write(reading(this).device) };
    }
}
extern "win64" fn key_count(this: *const Reading) -> u32 {
    match &reading(this).value {
        Value::Keys(keys) => keys.len() as u32,
        Value::Pad(_) => 0,
    }
}
extern "win64" fn key_state(this: *const Reading, count: u32, out: *mut KeyState) -> u32 {
    let Value::Keys(keys) = &reading(this).value else {
        return 0;
    };
    if out.is_null() {
        return 0;
    }
    let n = keys.len().min(count as usize);
    // SAFETY: the title passes room for `count` keys.
    unsafe { std::ptr::copy_nonoverlapping(keys.as_ptr(), out, n) };
    n as u32
}
extern "win64" fn gamepad_state(this: *const Reading, out: *mut PadState) -> bool {
    match &reading(this).value {
        Value::Pad(state) if !out.is_null() => {
            // SAFETY: checked non-null.
            unsafe { out.write(*state) };
            true
        }
        _ => false,
    }
}
/// Kinds our devices do not have: no count, no state.
extern "win64" fn nothing(_: *const c_void) -> usize {
    0
}

static READING: Table<25> = Table([
    no_interface as *const (),      // 0x00
    reading_add_ref as *const (),   // 0x08
    reading_release as *const (),   // 0x10
    input_kind as *const (),        // 0x18
    sequence_number as *const (),   // 0x20
    reading_timestamp as *const (), // 0x28
    reading_device as *const (),    // 0x30
    nothing as *const (),           // 0x38 raw report
    nothing as *const (),           // 0x40 controller axes, buttons, switches
    nothing as *const (),           // 0x48
    nothing as *const (),           // 0x50
    nothing as *const (),           // 0x58
    nothing as *const (),           // 0x60
    nothing as *const (),           // 0x68
    key_count as *const (),         // 0x70
    key_state as *const (),         // 0x78
    nothing as *const (),           // 0x80 mouse
    nothing as *const (),           // 0x88 touch
    nothing as *const (),           // 0x90
    nothing as *const (),           // 0x98 motion
    nothing as *const (),           // 0xa0 arcade stick
    nothing as *const (),           // 0xa8 flight stick
    gamepad_state as *const (),     // 0xb0
    nothing as *const (),           // 0xb8 racing wheel
    nothing as *const (),           // 0xc0 UI navigation
]);

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "gameinput",
        dlls: &["gameinput.dll"],
        // Titles import it by ordinal only.
        exports: vec![HleExport {
            name: "#1",
            address: GameInputCreate as *const () as usize,
        }],
    }
}

/// Host input: XInput pads, the keyboard while our process has focus.
#[cfg(windows)]
mod host {
    use std::time::{Duration, Instant};

    use windows_sys::Win32::Foundation::{HWND, POINT};
    use windows_sys::Win32::System::Threading::GetCurrentProcessId;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        GetAsyncKeyState, MAPVK_VK_TO_VSC_EX, MapVirtualKeyW,
    };
    use windows_sys::Win32::UI::Input::XboxController::{
        XINPUT_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
        XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
        XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB,
        XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_START,
        XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_STATE, XINPUT_VIBRATION, XInputGetState,
        XInputSetState,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetCursorPos, GetForegroundWindow, GetWindowInfo, GetWindowThreadProcessId, HTCLIENT,
        PostMessageW, SetCursorPos, WINDOWINFO, WM_MOUSEMOVE, WM_SETCURSOR,
    };

    use super::*;

    /// Asking XInput about an empty slot is slow; look again this often.
    const EMPTY_SLOT_RECHECK: Duration = Duration::from_secs(1);

    const BUTTONS: [(u16, u32); 14] = [
        (XINPUT_GAMEPAD_START, MENU),
        (XINPUT_GAMEPAD_BACK, VIEW),
        (XINPUT_GAMEPAD_A, A),
        (XINPUT_GAMEPAD_B, B),
        (XINPUT_GAMEPAD_X, X),
        (XINPUT_GAMEPAD_Y, Y),
        (XINPUT_GAMEPAD_DPAD_UP, UP),
        (XINPUT_GAMEPAD_DPAD_DOWN, DOWN),
        (XINPUT_GAMEPAD_DPAD_LEFT, LEFT),
        (XINPUT_GAMEPAD_DPAD_RIGHT, RIGHT),
        (XINPUT_GAMEPAD_LEFT_SHOULDER, LEFT_SHOULDER),
        (XINPUT_GAMEPAD_RIGHT_SHOULDER, RIGHT_SHOULDER),
        (XINPUT_GAMEPAD_LEFT_THUMB, LEFT_STICK),
        (XINPUT_GAMEPAD_RIGHT_THUMB, RIGHT_STICK),
    ];

    /// Raw values, no dead zone: titles apply their own.
    pub(super) fn convert(pad: &XINPUT_GAMEPAD) -> PadState {
        let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
        PadState {
            buttons: BUTTONS
                .iter()
                .filter(|(host, _)| pad.wButtons & host != 0)
                .fold(0, |all, (_, bit)| all | bit),
            left_trigger: f32::from(pad.bLeftTrigger) / 255.0,
            right_trigger: f32::from(pad.bRightTrigger) / 255.0,
            left_x: stick(pad.sThumbLX),
            left_y: stick(pad.sThumbLY),
            right_x: stick(pad.sThumbRX),
            right_y: stick(pad.sThumbRY),
        }
    }

    #[derive(Default)]
    pub(super) struct Host {
        empty_until: [Option<Instant>; PADS],
        /// Pads XInput does not list, and which of them sits in each slot
        /// XInput leaves empty.
        hid: super::hid::Pads,
        hid_slots: [Option<u64>; PADS],
        mouse_locked: bool,
        just_locked: bool,
        toggle_was_down: bool,
        anchor: (i32, i32),
        mouse_last_poll: Option<Instant>,
        mouse_look: MouseLook,
        mouse_buttons: MouseButtons,
    }

    impl Host {
        fn set_mouse_locked(&mut self, locked: bool, hwnd: Option<HWND>) {
            if self.mouse_locked == locked {
                return;
            }
            self.mouse_locked = locked;
            CURSOR_LOCKED.store(locked, Ordering::Release);
            if let Some(hwnd) = hwnd {
                // Prompt the window's UI thread to run WM_SETCURSOR right away
                // so the cursor hides/reappears the instant `~`/`F2`/`Esc`/`P`
                // is pressed, even before moving the mouse.
                let lparam = (HTCLIENT as isize) | ((WM_MOUSEMOVE as isize) << 16);
                // SAFETY: asynchronous post to our own process's foreground window.
                unsafe {
                    let _ = PostMessageW(hwnd, WM_SETCURSOR, hwnd as usize, lparam);
                }
            }
        }

        fn disarm_mouse(&mut self, hwnd: Option<HWND>, reason: &'static str) {
            if self.mouse_locked {
                self.set_mouse_locked(false, hwnd);
                tracing::info!(reason, "mouse look unlocked");
            }
            self.just_locked = false;
            self.mouse_look.reset();
            self.mouse_last_poll = None;
            self.toggle_was_down = false;
            self.mouse_buttons.reset();
        }
    }

    impl Host {
        /// An XInput pad in this slot, or `None` while XInput leaves the
        /// slot empty.
        fn xinput(&mut self, slot: usize) -> Option<PadState> {
            if self.empty_until[slot].is_some_and(|until| Instant::now() < until) {
                return None;
            }
            let mut state = XINPUT_STATE::default();
            // SAFETY: room for the state.
            if unsafe { XInputGetState(slot as u32, &mut state) } != 0 {
                // A scripted run with no pad gets a host pad in slot 0: the
                // title's account screen does not take the stand-in's A.
                #[cfg(feature = "diagnostics")]
                if slot == 0 && std::env::var_os("VICTORY_KEYS").is_some() {
                    let mut pad = convert(&state.Gamepad);
                    for vk in scripted() {
                        if let Some(&(_, button)) =
                            super::FALLBACK_BUTTONS.iter().find(|(key, _)| *key == vk)
                        {
                            pad.buttons |= button;
                        }
                    }
                    return Some(pad);
                }
                self.empty_until[slot] = Some(Instant::now() + EMPTY_SLOT_RECHECK);
                return None;
            }
            self.empty_until[slot] = None;
            Some(convert(&state.Gamepad))
        }

        /// The HID pad in this slot: the one it had while that one is still
        /// connected, else the oldest one in no slot yet.
        fn hid(&mut self, slot: usize) -> Option<PadState> {
            let connected = self.hid.connected();
            let kept = self.hid_slots[slot].filter(|id| connected.iter().any(|(c, _)| c == id));
            let id = kept.or_else(|| {
                connected
                    .iter()
                    .map(|&(id, _)| id)
                    .find(|id| !self.hid_slots.contains(&Some(*id)))
            });
            self.hid_slots[slot] = id;
            connected
                .into_iter()
                .find(|&(c, _)| Some(c) == id)
                .map(|(_, pad)| pad)
        }
    }

    impl Source for Host {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            #[allow(unused_mut)]
            let mut pad = match self.xinput(slot) {
                Some(pad) => {
                    // An XInput pad takes the slot; a HID pad there moves
                    // to a free one.
                    self.hid_slots[slot] = None;
                    pad
                }
                None => self.hid(slot)?,
            };
            // Without focus a pad reads as connected and untouched
            // (`VICTORY_PAD_FOCUS=1`): avoids ghost inputs when unfocused
            // without triggering the title's controller-lost screen.
            if pad_needs_focus() && !focused() {
                return Some(PadState::default());
            }
            // The scripted keys (`VICTORY_KEYS`) also press the first
            // pad's buttons, by the stand-in pad's table: with a real pad
            // connected the stand-in is not there, and a title that listens
            // to the pad (the title's start screen) saw nothing.
            #[cfg(feature = "diagnostics")]
            if slot == 0 {
                for vk in scripted() {
                    if let Some(&(_, button)) =
                        super::FALLBACK_BUTTONS.iter().find(|(key, _)| *key == vk)
                    {
                        pad.buttons |= button;
                    }
                }
            }
            // A benchmark's Enter is also the first pad's A: with a pad
            // connected the start screen listens to it.
            if slot == 0 && xl_core::bench::presses_enter() {
                pad.buttons |= A;
            }
            Some(pad)
        }

        fn keys(&mut self) -> Vec<KeyState> {
            #[cfg(feature = "diagnostics")]
            let mut down = scripted();
            #[cfg(not(feature = "diagnostics"))]
            let mut down = Vec::new();
            if focused() && !xl_core::menu::is_open() {
                // Left/right modifier keys only, as devices report them; no
                // mouse buttons (below 0x08).
                let held: Vec<u8> = (0x08..=0xFE_u8)
                    .filter(|vk| !(0x10..=0x12).contains(vk) && !down.contains(vk))
                    // SAFETY: plain queries.
                    .filter(|&vk| unsafe { GetAsyncKeyState(i32::from(vk)) } < 0)
                    .collect();
                down.extend(held);
            }
            // A benchmark run gets past the start screens by itself.
            if xl_core::bench::presses_enter() && !down.contains(&0x0D) {
                down.push(0x0D);
            }
            down.into_iter()
                .map(|vk| KeyState {
                    // Ensure extended navigation keys (Arrow/Insert/Delete/Home/End/PgUp/PgDn)
                    // carry the 0xE000 prefix RAGE's keyboard mapper expects.
                    scan_code: {
                        // SAFETY: plain query.
                        let sc = unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC_EX) };
                        match vk {
                            0x21..=0x28 | 0x2D | 0x2E => sc | 0xE000,
                            _ => sc,
                        }
                    },
                    virtual_key: vk,
                    // shortcut: no characters (code point 0);
                    // the title reads scan codes and virtual keys only.
                    ..Default::default()
                })
                .collect()
        }

        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            let speeds = XINPUT_VIBRATION {
                wLeftMotorSpeed: low,
                wRightMotorSpeed: high,
            };
            // SAFETY: a valid vibration; an empty slot just fails.
            unsafe { XInputSetState(slot as u32, &speeds) };
            if let Some(id) = self.hid_slots[slot] {
                self.hid.rumble(id, low, high);
            }
        }

        fn mouse_pad(&mut self, active: bool) -> PadState {
            if super::mouse::enabled() || !pc_kbm() || !active {
                self.disarm_mouse(foreground_window(), "stand-in inactive");
                return PadState::default();
            }
            let Some(hwnd) = foreground_window() else {
                self.disarm_mouse(None, "focus lost");
                return PadState::default();
            };

            // The settings menu is open: the title gets no mouse.
            if xl_core::menu::is_open() {
                return PadState::default();
            }
            let key_down = |vk: i32| {
                // SAFETY: plain async key state query.
                unsafe { GetAsyncKeyState(vk) < 0 }
            };

            // Toggle mouse-look lock with F2 (0x71, layout-independent) or
            // VK_OEM_3 (0xC0, `` ` `` / `~` on US layouts).
            let toggle_down = key_down(0x71) || key_down(0xC0);
            if toggle_down && !self.toggle_was_down {
                let next = !self.mouse_locked;
                self.set_mouse_locked(next, Some(hwnd));
                self.just_locked = next;
                self.mouse_look.reset();
                tracing::info!(locked = next, "mouse look toggled");
            }
            self.toggle_was_down = toggle_down;

            // Esc (0x1B) or P opens the pause menu and frees the mouse so the
            // user is never trapped in mouse-look mode.
            if self.mouse_locked && (key_down(0x1B) || key_down(i32::from(b'P'))) {
                self.set_mouse_locked(false, Some(hwnd));
                self.just_locked = false;
                self.mouse_look.reset();
                tracing::info!("mouse look unlocked (menu key)");
            }

            let Some((c_left, c_top, c_right, c_bottom)) = client_rect_screen(hwnd) else {
                self.disarm_mouse(Some(hwnd), "client unavailable");
                return PadState::default();
            };
            let mut pos = POINT::default();
            // SAFETY: valid pointer to our initialized POINT.
            if unsafe { GetCursorPos(&mut pos) } == 0 {
                self.disarm_mouse(Some(hwnd), "cursor query failed");
                return PadState::default();
            }

            let now = Instant::now();
            let dt = self
                .mouse_last_poll
                .replace(now)
                .map_or(POLL, |prev| now.saturating_duration_since(prev));

            let (right_x, right_y) = if self.mouse_locked {
                let cx = c_left + (c_right - c_left) / 2;
                let cy = c_top + (c_bottom - c_top) / 2;
                let (dx, dy) = if self.just_locked {
                    self.just_locked = false;
                    if let Some(anchor) = recenter_cursor(cx, cy) {
                        self.anchor = anchor;
                    } else {
                        self.set_mouse_locked(false, Some(hwnd));
                        self.mouse_look.reset();
                        tracing::warn!("mouse look unlocked (cursor warp failed)");
                    }
                    (0, 0)
                } else {
                    let dx = pos.x - self.anchor.0;
                    let dy = pos.y - self.anchor.1;
                    if dx != 0 || dy != 0 {
                        if let Some(anchor) = recenter_cursor(cx, cy) {
                            self.anchor = anchor;
                            (dx, dy)
                        } else {
                            self.set_mouse_locked(false, Some(hwnd));
                            self.mouse_look.reset();
                            tracing::warn!("mouse look unlocked (cursor warp failed)");
                            (0, 0)
                        }
                    } else {
                        (0, 0)
                    }
                };
                if self.mouse_locked {
                    self.mouse_look
                        .step(dx, dy, dt, mouse_sens(), mouse_invert_y())
                } else {
                    (0.0, 0.0)
                }
            } else {
                self.mouse_look.reset();
                (0.0, 0.0)
            };

            let in_client =
                (c_left..c_right).contains(&pos.x) && (c_top..c_bottom).contains(&pos.y);
            let [lmb, rmb, mmb] = self.mouse_buttons.update(
                [key_down(0x01), key_down(0x02), key_down(0x04)],
                self.mouse_locked || in_client,
            );
            let mut pad = PadState {
                right_x,
                right_y,
                ..Default::default()
            };
            if lmb {
                pad.right_trigger = 1.0; // LMB: Shoot / Attack / Gas (RT)
            }
            if rmb {
                pad.left_trigger = 1.0; // RMB: Aim / Brake-Reverse (LT)
            }
            if mmb {
                pad.buttons |= RIGHT_STICK; // MMB: Look behind / Special (R3)
            }
            pad
        }
    }

    /// Debugging aid: `VICTORY_KEYS=<seconds>:<key>,...` holds each key for
    /// 0.2 s that long after input starts (`<from>-<to>:<key>`: all that
    /// time), with or without focus. A key is a
    /// letter, a digit, or `Enter`, `Esc`, `Tab`, `Back`, `Space`, `Shift`, `Up`, `Down`,
    /// `Left`, `Right` (the stand-in pad's table maps them to buttons).
    #[cfg(feature = "diagnostics")]
    fn scripted() -> Vec<u8> {
        type Keys = Vec<(Duration, Duration, u8)>;
        fn vk(key: &str) -> Option<u8> {
            Some(match key.trim() {
                "Enter" => 0x0D,
                "Esc" => 0x1B,
                "Tab" => 0x09,
                "Back" => 0x08,
                "Space" => 0x20,
                "Shift" => 0xA0,
                "Up" => 0x26,
                "Down" => 0x28,
                "Left" => 0x25,
                "Right" => 0x27,
                k if k.len() == 1 && k.as_bytes()[0].is_ascii_alphanumeric() => {
                    k.as_bytes()[0].to_ascii_uppercase()
                }
                _ => return None,
            })
        }
        fn parse(name: &str) -> Keys {
            let list = std::env::var(name).unwrap_or_default();
            let keys = list.split(',').filter_map(|entry| {
                let (at, key) = entry.split_once(':')?;
                let vk = vk(key)?;
                let time = |t: &str| Duration::try_from_secs_f64(t.trim().parse().ok()?).ok();
                let (from, to) = match at.split_once('-') {
                    Some((from, to)) => (time(from)?, time(to)?),
                    None => (time(at)?, time(at)? + Duration::from_millis(200)),
                };
                Some((from, to, vk))
            });
            keys.collect()
        }
        static SCRIPT: LazyLock<(Instant, Keys, Keys)> = LazyLock::new(|| {
            (
                Instant::now(),
                parse("VICTORY_KEYS"),
                parse("VICTORY_KEYS_WORLD"),
            )
        });
        // `VICTORY_KEYS_FILE=<path>`: the keys named in that file (by
        // whitespace) are held for as long as they are there; read at most
        // every 30 ms. Drives a running game from a shell, by hand.
        static FILE: LazyLock<Option<std::path::PathBuf>> =
            LazyLock::new(|| std::env::var_os("VICTORY_KEYS_FILE").map(Into::into));
        static FROM_FILE: Mutex<(Option<Instant>, Vec<u8>)> = Mutex::new((None, Vec::new()));
        let mut held = Vec::new();
        if let Some(path) = &*FILE {
            let mut from = FROM_FILE.lock().unwrap_or_else(PoisonError::into_inner);
            if from.0.is_none_or(|at| at.elapsed() >= Duration::from_millis(30)) {
                from.0 = Some(Instant::now());
                from.1 = std::fs::read_to_string(path)
                    .unwrap_or_default()
                    .split_whitespace()
                    .filter_map(vk)
                    .collect();
            }
            held.clone_from(&from.1);
        }
        let (start, boot, world) = &*SCRIPT;
        let (now, keys) = if !world.is_empty()
            && let Some(t) = crate::gpu::frame::scripted_world()
        {
            (t, world)
        } else {
            (start.elapsed(), boot)
        };
        held.extend(
            keys.iter()
                .filter(|&&(from, to, _)| (from..to).contains(&now))
                .map(|&(_, _, vk)| vk),
        );
        held
    }

    /// Whether pads are read only while our window has focus
    /// (`VICTORY_PAD_FOCUS=1`; off by default, as the console reads pads).
    fn pad_needs_focus() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("VICTORY_PAD_FOCUS").is_none_or(|v| v != "0"))
    }

    /// The foreground window if it belongs to our process.
    fn foreground_window() -> Option<HWND> {
        let mut process = 0;
        // SAFETY: plain queries; a null window gives process 0.
        unsafe {
            let hwnd = GetForegroundWindow();
            if hwnd.is_null() {
                return None;
            }
            GetWindowThreadProcessId(hwnd, &mut process);
            (process == GetCurrentProcessId()).then_some(hwnd)
        }
    }

    /// The foreground window is one of ours (the title's or our fallback).
    fn focused() -> bool {
        foreground_window().is_some()
    }

    /// Recenters the cursor at `(cx, cy)` and reads back its actual screen
    /// position so fractional DPI scaling never introduces phantom drift.
    /// Returns `None` if either Win32 call fails.
    fn recenter_cursor(cx: i32, cy: i32) -> Option<(i32, i32)> {
        // SAFETY: recenters the cursor inside our own foreground window.
        if unsafe { SetCursorPos(cx, cy) } == 0 {
            return None;
        }
        let mut settled = POINT::default();
        // SAFETY: valid pointer to our initialized POINT.
        if unsafe { GetCursorPos(&mut settled) } == 0 {
            return None;
        }
        Some((settled.x, settled.y))
    }

    /// Client area in screen coordinates directly from Win32 `GetWindowInfo`.
    fn client_rect_screen(hwnd: HWND) -> Option<(i32, i32, i32, i32)> {
        let mut info = WINDOWINFO {
            cbSize: size_of::<WINDOWINFO>() as u32,
            ..Default::default()
        };
        // SAFETY: valid initialized WINDOWINFO with cbSize set.
        if unsafe { GetWindowInfo(hwnd, &mut info) } == 0 {
            return None;
        }
        let rc = info.rcClient;
        if rc.right - rc.left < 64 || rc.bottom - rc.top < 64 {
            return None;
        }
        Some((rc.left, rc.top, rc.right, rc.bottom))
    }

    #[test]
    fn host_pads_convert_to_console_pads() {
        let pad = XINPUT_GAMEPAD {
            wButtons: XINPUT_GAMEPAD_A | XINPUT_GAMEPAD_START | XINPUT_GAMEPAD_DPAD_LEFT,
            bLeftTrigger: 255,
            sThumbLX: -32768,
            sThumbLY: 32767,
            ..Default::default()
        };
        let state = convert(&pad);
        assert_eq!(state.buttons, A | MENU | LEFT);
        assert_eq!(
            (
                state.left_trigger,
                state.left_x,
                state.left_y,
                state.right_x
            ),
            (1.0, -1.0, 1.0, 0.0)
        );
    }
}

#[cfg(test)]
mod auto_enter_tests {
    /// The automatic Enter is down for 0.15 s of each second from 5 s to
    /// 65 s, and never outside them.
    #[test]
    fn the_automatic_enter_taps_once_a_second_for_a_minute() {
        assert!(!super::enter_down(0.05));
        assert!(!super::enter_down(4.9));
        assert!(super::enter_down(5.0));
        assert!(super::enter_down(5.1));
        assert!(!super::enter_down(5.2));
        assert!(super::enter_down(64.05));
        assert!(!super::enter_down(65.05));
        let taps = (0..7000).filter(|i| super::enter_down(f64::from(*i) / 100.0) && i % 100 == 0).count();
        assert_eq!(taps, 60);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;

    #[derive(Default)]
    struct FakeHost {
        pads: [Option<PadState>; PADS],
        keys: Vec<KeyState>,
        mouse: PadState,
        mouse_active_log: Vec<bool>,
        rumble: Vec<(usize, u16, u16)>,
    }

    struct Fake(Arc<Mutex<FakeHost>>);

    impl Source for Fake {
        fn pad(&mut self, slot: usize) -> Option<PadState> {
            self.0.lock().unwrap().pads[slot]
        }
        fn keys(&mut self) -> Vec<KeyState> {
            self.0.lock().unwrap().keys.clone()
        }
        fn rumble(&mut self, slot: usize, low: u16, high: u16) {
            self.0.lock().unwrap().rumble.push((slot, low, high));
        }
        fn mouse_pad(&mut self, active: bool) -> PadState {
            let mut host = self.0.lock().unwrap();
            host.mouse_active_log.push(active);
            if active {
                host.mouse
            } else {
                PadState::default()
            }
        }
    }

    fn fake() -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        fake_with(false)
    }

    fn fake_with(one_pad: bool) -> (&'static Hub, Arc<Mutex<FakeHost>>) {
        let host = Arc::new(Mutex::new(FakeHost::default()));
        let hub = Hub::new(Box::new(Fake(Arc::clone(&host))), one_pad);
        hub.poll();
        (hub, host)
    }

    fn key(virtual_key: u8) -> KeyState {
        KeyState {
            scan_code: u32::from(virtual_key) + 0x100,
            virtual_key,
            ..Default::default()
        }
    }

    fn slot<F: Copy, T>(object: *const T, offset: usize) -> F {
        // SAFETY: our objects start with their table, which has the slot.
        let f = unsafe { *(*(object as *const *const *const ())).add(offset / 8) };
        // SAFETY: the caller names the slot's signature.
        unsafe { std::mem::transmute_copy(&f) }
    }

    /// Device callbacks seen: device index, current and previous status.
    type Log = Mutex<Vec<(usize, u32, u32)>>;

    extern "win64" fn record(
        _token: u64,
        context: *mut c_void,
        device: *const Device,
        _timestamp: u64,
        current: u32,
        previous: u32,
    ) {
        // SAFETY: the test passes its log and one of the hub's devices.
        let (log, index) = unsafe { (&*(context as *const Log), (*device).index) };
        log.lock().unwrap().push((index, current, previous));
    }

    fn register(hub: &Hub, kind: u32, enumeration: u32, log: &Log) -> u64 {
        type Register = extern "win64" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let mut token = 0;
        let context = log as *const Log as *mut c_void;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let hr = register(
            &hub.object,
            std::ptr::null(),
            kind,
            1,
            enumeration,
            context,
            Some(record),
            &mut token,
        );
        assert_eq!(hr, S_OK);
        assert_ne!(token, 0);
        token
    }

    fn result(hr: HRESULT, out: *const c_void) -> Result<*const Reading, HRESULT> {
        if hr == S_OK {
            Ok(out.cast())
        } else {
            assert!(out.is_null());
            Err(hr)
        }
    }

    fn current(hub: &Hub, kind: u32, device: usize) -> Result<*const Reading, HRESULT> {
        type Current = extern "win64" fn(This, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let hr = slot::<Current, _>(&hub.object, 0x20)(
            &hub.object,
            kind,
            &hub.devices[device],
            &mut out,
        );
        result(hr, out)
    }

    fn walk(hub: &Hub, offset: usize, from: *const Reading) -> Result<*const Reading, HRESULT> {
        type Walk = extern "win64" fn(This, *const Reading, u32, *const Device, Out) -> HRESULT;
        let mut out = std::ptr::null();
        let device = reading(from).device;
        let hr =
            slot::<Walk, _>(&hub.object, offset)(&hub.object, from, GAMEPAD_KIND, device, &mut out);
        result(hr, out)
    }

    fn pad(reading: *const Reading) -> PadState {
        let mut state = PadState::default();
        let get =
            slot::<extern "win64" fn(*const Reading, *mut PadState) -> bool, _>(reading, 0xb0);
        assert!(get(reading, &mut state));
        state
    }

    fn stamp(reading: *const Reading) -> (u64, u64) {
        let time = slot::<extern "win64" fn(*const Reading) -> u64, _>(reading, 0x28);
        let sequence = slot::<extern "win64" fn(*const Reading, u32) -> u64, _>(reading, 0x20);
        (time(reading), sequence(reading, GAMEPAD_KIND))
    }

    fn release(reading: *const Reading) {
        slot::<extern "win64" fn(*const Reading) -> u32, _>(reading, 0x10)(reading);
    }

    #[test]
    fn keyboard_steering_is_instant_unless_asked() {
        assert_eq!(steer_ms(None, None), 0);
        assert_eq!(steer_ms(None, Some("1")), 0);
        assert_eq!(steer_ms(None, Some("0")), 250, "XEL_KEY_INSTANT=0: VIctoria's ramp");
        assert_eq!(steer_ms(Some("120"), None), 120, "VICTORY_KEY_STEER_MS still wins");
        assert_eq!(steer_ms(Some("x"), Some("0")), 250);
        // Instant: a key held is full stick in the first reading.
        let mut steer = Steer::default();
        let pad = steer.smooth(PadState { left_x: 1.0, ..PadState::default() }, 1_000, steer_ms(None, None));
        assert_eq!(pad.left_x, 1.0);
        // The old ramp: one 15 fps frame in, about a quarter of the stick.
        let mut steer = Steer { x: 0.0, at: 0 };
        let pad = steer.smooth(PadState { left_x: 1.0, ..PadState::default() }, 66_667, 250);
        assert!((pad.left_x - 0.27).abs() < 0.01, "{}", pad.left_x);
    }

    #[test]
    fn a_key_or_pad_change_wakes_the_poll_at_once() {
        // Nothing changed: the wait runs its time out.
        assert!(!woken(Duration::from_millis(1)));
        let start = Instant::now();
        let waker = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(20));
            host_event(&xl_window::Event::Key { usage: 7, down: true, repeat: false }); // D
        });
        // Far longer than the poll's 8 ms: only the key ends it early.
        assert!(woken(Duration::from_secs(30)));
        assert!(start.elapsed() < Duration::from_secs(5));
        waker.join().unwrap();
        assert!(HELD_KEYS.lock().unwrap().iter().any(|k| k.virtual_key == b'D'));
        host_event(&xl_window::Event::Key { usage: 7, down: false, repeat: false });
        assert!(woken(Duration::ZERO), "a release wakes it too");
        assert!(!HELD_KEYS.lock().unwrap().iter().any(|k| k.virtual_key == b'D'));
        // Window events that are not input leave it asleep.
        host_event(&xl_window::Event::Resized { width: 1, height: 1 });
        assert!(!woken(Duration::from_millis(1)));
    }

    #[test]
    fn ordinal_one_resolves_to_create() {
        crate::register();
        assert!(xl_nt::exports::lookup("GameInput.dll", "#1").is_some());
        assert!(xl_nt::exports::lookup("GameInput.dll", "#2").is_none());
    }

    #[test]
    fn pads_connect_report_and_disconnect() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        // Blocking enumeration ran before registration returned: with no
        // host pad the keyboard's stand-in is the only one.
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        host.lock().unwrap().pads[1] = Some(PadState {
            buttons: A,
            left_x: 0.5,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[1..],
            [(1, STATUS_CONNECTED, 0), (FALLBACK, 0, STATUS_CONNECTED)]
        );

        let first = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(first).buttons, A);
        assert_eq!(pad(first).left_x, 0.5);
        // No change, no new reading.
        hub.poll();
        let again = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(again, first);
        release(again);

        std::thread::sleep(Duration::from_millis(2));
        host.lock().unwrap().pads[1].as_mut().unwrap().buttons = B;
        hub.poll();
        let second = current(hub, GAMEPAD_KIND, 1).unwrap();
        assert_eq!(pad(second).buttons, B);
        let (t1, s1) = stamp(first);
        let (t2, s2) = stamp(second);
        assert!(t2 > t1 && s2 == s1 + 1);
        assert!(t2 <= now());

        // The title's edge check: previous of current, and back again.
        assert_eq!(walk(hub, 0x30, second), Ok(first));
        assert_eq!(walk(hub, 0x28, first), Ok(second));
        assert_eq!(walk(hub, 0x28, second), Err(READING_NOT_FOUND));
        assert_eq!(walk(hub, 0x30, first), Err(READING_NOT_FOUND));
        for r in [first, first, second, second] {
            release(r);
        }

        host.lock().unwrap().pads[1] = None;
        hub.poll();
        assert_eq!(
            log.lock().unwrap()[3..],
            [(1, 0, STATUS_CONNECTED), (FALLBACK, STATUS_CONNECTED, 0)]
        );
        assert_eq!(current(hub, GAMEPAD_KIND, 1), Err(DEVICE_DISCONNECTED));
        // The stand-in is back, at rest.
        let rest = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(pad(rest), PadState::default());
        release(rest);
    }

    #[test]
    fn keys_feed_the_keyboard_and_the_stand_in_pad() {
        let (hub, host) = fake();
        let log = Log::default();
        register(hub, KEYBOARD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(KEYBOARD, STATUS_CONNECTED, 0)]);

        let keys = vec![key(b'W'), key(0x0D), key(b'L'), key(b'C')];
        host.lock().unwrap().keys = keys.clone();
        hub.poll();
        let r = current(hub, KEYBOARD_KIND, KEYBOARD).unwrap();
        let count = slot::<extern "win64" fn(*const Reading) -> u32, _>(r, 0x70);
        let state =
            slot::<extern "win64" fn(*const Reading, u32, *mut KeyState) -> u32, _>(r, 0x78);
        assert_eq!(count(r), 4);
        let mut got = [KeyState::default(); 8];
        assert_eq!(state(r, 8, got.as_mut_ptr()), 4);
        assert_eq!(got[..4], keys[..]);
        release(r);

        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        assert_eq!(
            pad(r),
            PadState {
                buttons: A,
                left_y: 1.0,
                right_x: 1.0,
                right_trigger: 1.0,
                ..Default::default()
            }
        );
        release(r);
        // A keyboard reading is no gamepad reading.
        assert_eq!(current(hub, GAMEPAD_KIND, KEYBOARD), Err(READING_NOT_FOUND));
    }

    /// The keys' axes go into the stand-in's reading where they are further
    /// from rest than the mouse's; its buttons stay as they were.
    #[test]
    fn held_axes_join_the_stand_in() {
        let mouse = PadState {
            buttons: A,
            right_x: 0.4,
            left_trigger: 0.2,
            ..Default::default()
        };
        let pad = with_held_axes(mouse, [1.0, -0.5, 0.1, 0.0, 0.0, 1.0]);
        assert_eq!(
            pad,
            PadState {
                buttons: A,
                left_x: 1.0,
                left_y: -0.5,
                right_x: 0.4,
                right_y: 0.0,
                left_trigger: 0.2,
                right_trigger: 1.0,
            }
        );
        assert_eq!(with_held_axes(mouse, [0.0; 6]), mouse);
    }

    /// The arrow keys down press the d-pad's buttons, nothing else does.
    #[test]
    fn arrow_keys_are_the_dpad() {
        let k = |vk: u8| KeyState {
            virtual_key: vk,
            ..Default::default()
        };
        assert_eq!(arrows_dpad(&[]), 0);
        assert_eq!(arrows_dpad(&[k(0x26)]), UP);
        assert_eq!(arrows_dpad(&[k(0x28), k(b'W')]), DOWN);
        assert_eq!(arrows_dpad(&[k(0x25), k(0x27), k(0x26)]), LEFT | RIGHT | UP);
    }

    #[test]
    fn a_host_pad_feeds_the_one_pad_which_never_goes() {
        let (hub, host) = fake_with(true);
        let log = Log::default();
        register(hub, GAMEPAD_KIND, 2, &log);
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);
        let pad = |hub: &Hub| match &hub.state().slots[FALLBACK].history.back().unwrap().value {
            Value::Pad(p) => *p,
            Value::Keys(_) => unreachable!(),
        };
        host.lock().unwrap().keys = vec![key(b'D')];
        hub.poll();
        assert_eq!(pad(hub).left_x, 1.0);
        // A pad is switched on, in any slot: its input arrives, beside the
        // keyboard's, and no device comes or goes.
        host.lock().unwrap().pads[2] = Some(PadState {
            buttons: A,
            left_y: -0.5,
            ..Default::default()
        });
        hub.poll();
        let p = pad(hub);
        assert_eq!((p.buttons, p.left_x, p.left_y), (A, 1.0, -0.5));
        let device: *const Device = &hub.devices[FALLBACK];
        set_rumble(device, &[1.0, 0.0, 0.0, 0.0]);
        assert_eq!(host.lock().unwrap().rumble, [(2, u16::MAX, 0)]);
        // And off again.
        host.lock().unwrap().pads[2] = None;
        host.lock().unwrap().keys.clear();
        hub.poll();
        assert_eq!(pad(hub), PadState::default());
        assert_eq!(log.lock().unwrap().len(), 1);
        assert!(!hub.state().slots[2].connected);
    }

    #[test]
    fn async_enumeration_waits_for_the_poll_and_unregistering_stops_callbacks() {
        let (hub, host) = fake();
        let log = Log::default();
        let token = register(hub, GAMEPAD_KIND, ASYNC_ENUMERATION, &log);
        assert!(log.lock().unwrap().is_empty());
        hub.poll();
        assert_eq!(*log.lock().unwrap(), [(FALLBACK, STATUS_CONNECTED, 0)]);

        let unregister = slot::<extern "win64" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(unregister(&hub.object, token, 5000));
        host.lock().unwrap().pads[0] = Some(PadState::default());
        hub.poll();
        assert_eq!(log.lock().unwrap().len(), 1);
    }

    #[test]
    fn unregistering_waits_for_a_running_callback() {
        use std::sync::atomic::AtomicBool;
        static INSIDE: AtomicBool = AtomicBool::new(false);
        static LEAVE: AtomicBool = AtomicBool::new(false);
        static FROM_INSIDE: AtomicU32 = AtomicU32::new(0);
        extern "win64" fn slow(
            token: u64,
            context: *mut c_void,
            _: *const Device,
            _: u64,
            _: u32,
            _: u32,
        ) {
            // From inside its own callback, unregistering fails at once.
            let unregister = slot::<extern "win64" fn(This, u64, u64) -> bool, _>(context, 0x68);
            if !unregister(context.cast(), token, 0) {
                FROM_INSIDE.fetch_add(1, Ordering::SeqCst);
            }
            INSIDE.store(true, Ordering::SeqCst);
            while !LEAVE.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let (hub, host) = fake();
        type Register = extern "win64" fn(
            This,
            *const Device,
            u32,
            u32,
            u32,
            *mut c_void,
            Option<DeviceCallback>,
            *mut u64,
        ) -> HRESULT;
        let register = slot::<Register, _>(&hub.object, 0x48);
        let mut token = 0;
        let context = (&raw const hub.object).cast_mut().cast();
        assert_eq!(
            register(
                &hub.object,
                std::ptr::null(),
                GAMEPAD_KIND,
                1,
                0,
                context,
                Some(slow),
                &mut token
            ),
            S_OK
        );
        host.lock().unwrap().pads[1] = Some(PadState::default());
        let poller = std::thread::spawn(|| hub.poll());
        while !INSIDE.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        let unregister = slot::<extern "win64" fn(This, u64, u64) -> bool, _>(&hub.object, 0x68);
        assert!(
            !unregister(&hub.object, token, 5000),
            "times out while it runs"
        );
        let leave = std::thread::spawn(|| {
            std::thread::sleep(Duration::from_millis(50));
            LEAVE.store(true, Ordering::SeqCst);
        });
        let start = Instant::now();
        assert!(unregister(&hub.object, token, u64::MAX), "waits for it");
        assert!(start.elapsed() >= Duration::from_millis(40));
        assert_eq!(FROM_INSIDE.load(Ordering::SeqCst), 1);
        poller.join().unwrap();
        leave.join().unwrap();
    }

    #[test]
    fn devices_are_found_by_id_and_rumble_reaches_the_host() {
        let (hub, host) = fake();
        host.lock().unwrap().pads[2] = Some(PadState::default());
        hub.poll();
        let device = &hub.devices[2] as *const Device;
        let info = slot::<extern "win64" fn(*const Device) -> *const u8, _>(device, 0x18);
        // SAFETY: the info has the id at +0x20.
        let id = unsafe { *(info(device).add(0x20) as *const [u8; 32]) };
        assert_ne!(id, [0; 32]);

        type Find = extern "win64" fn(This, *const [u8; 32], Out) -> HRESULT;
        let find = slot::<Find, _>(&hub.object, 0x80);
        let mut out = std::ptr::null();
        assert_eq!(find(&hub.object, &id, &mut out), S_OK);
        assert_eq!(out, device.cast());
        assert_eq!(find(&hub.object, &[1; 32], &mut out), DEVICE_NOT_FOUND);
        assert!(out.is_null());

        type Rumble = extern "win64" fn(*const Device, *const [f32; 4]);
        let rumble = slot::<Rumble, _>(device, 0x50);
        rumble(device, &[0.5, 1.0, 1.0, 1.0]);
        rumble(&hub.devices[FALLBACK], &[1.0; 4]);
        rumble(device, std::ptr::null());
        assert_eq!(host.lock().unwrap().rumble, [(2, 32767, 65535), (2, 0, 0)]);
    }

    #[test]
    fn pc_kbm_maps_pc_style_keys_and_smooths_mouse_look() {
        let keys = vec![
            key(b'W'),
            key(0xA0), // Left Shift -> A (Sprint)
            key(0x20), // Space -> X (Jump)
            key(b'R'), // R -> B (Reload)
            key(b'F'), // F -> Y (Enter/Exit vehicle)
            key(0x09), // Tab -> LB (Weapon wheel)
            key(b'Q'), // Q -> RB (Cover)
            key(0xA2), // Left Ctrl -> L3 (Crouch)
            key(b'C'), // C -> R3 (Look behind), not RT
            key(b'E'), // E -> D-pad Right (Interact)
            key(b'Z'), // Z -> D-pad Down (Minimap), not LT
            key(b'V'), // V -> View (Camera)
            key(0x1B), // Esc -> Menu
        ];
        let mapped = fallback_for(&keys, true);
        assert_eq!(
            mapped.buttons,
            A | X
                | B
                | Y
                | LEFT_SHOULDER
                | RIGHT_SHOULDER
                | LEFT_STICK
                | RIGHT_STICK
                | RIGHT
                | DOWN
                | VIEW
                | MENU
        );
        assert_eq!(mapped.left_y, 1.0);
        assert_eq!(mapped.left_trigger, 0.0);
        assert_eq!(mapped.right_trigger, 0.0);

        // Mouse pad merges cleanly into the stand-in pad.
        let (hub, host) = fake_with(true);
        {
            let mut h = host.lock().unwrap();
            h.keys = vec![key(b'W')];
            h.mouse = PadState {
                buttons: RIGHT_STICK,
                left_trigger: 1.0,
                right_trigger: 1.0,
                right_x: 0.75,
                right_y: -0.25,
                ..Default::default()
            };
        }
        hub.poll();
        let r = current(hub, GAMEPAD_KIND, FALLBACK).unwrap();
        let got = pad(r);
        assert_eq!(got.buttons, RIGHT_STICK);
        assert_eq!(
            (
                got.left_y,
                got.left_trigger,
                got.right_trigger,
                got.right_x,
                got.right_y
            ),
            (1.0, 1.0, 1.0, 0.75, -0.25)
        );
        release(r);

        let mut look = MouseLook::default();
        let (rx, ry) = look.step(20, -10, POLL, 1.0, false);
        assert!(
            (0.3..=1.0).contains(&rx),
            "mouse right should push +right_x, got {rx}"
        );
        assert!(
            (0.15..=1.0).contains(&ry),
            "mouse up (-dy) should push +right_y, got {ry}"
        );
        // Inverted Y flips the vertical axis.
        look.reset();
        let (_, ry_inv) = look.step(0, -10, POLL, 1.0, true);
        assert!(ry_inv < -0.15, "invert_y should flip right_y, got {ry_inv}");
        // Decays back to zero when the mouse stops moving.
        for _ in 0..40 {
            look.step(0, 0, POLL, 1.0, false);
        }
        assert_eq!(look.step(0, 0, POLL, 1.0, false), (0.0, 0.0));
        // Low-sensitivity 1-pixel movement is not swallowed by the rest deadzone.
        let (fine_x, _) = look.step(1, 0, POLL, 0.3, false);
        assert!(
            fine_x > 0.0,
            "1px low-sens motion should stay non-zero, got {fine_x}"
        );

        // Strict boolean env parsing rejects "false", "0", " 0 ", and "".
        assert!(parse_env_flag("1"));
        assert!(parse_env_flag(" true "));
        assert!(parse_env_flag("YES"));
        assert!(!parse_env_flag("0"));
        assert!(!parse_env_flag(" 0 "));
        assert!(!parse_env_flag("false"));
        assert!(!parse_env_flag(""));

        // Dragging a held button from outside (chrome / another app) into the
        // client area must not fire triggers until released and pressed fresh.
        let mut buttons = MouseButtons::default();
        assert_eq!(buttons.update([true, false, false], true), [false; 3]);
        assert_eq!(buttons.update([true, false, false], true), [false; 3]);
        assert_eq!(buttons.update([false, false, false], true), [false; 3]);
        assert_eq!(buttons.update([true, false, false], false), [false; 3]);
        assert_eq!(buttons.update([true, false, false], true), [false; 3]);
        assert_eq!(buttons.update([false, false, false], true), [false; 3]);
        assert_eq!(
            buttons.update([true, false, true], true),
            [true, false, true]
        );
        assert_eq!(
            buttons.update([true, false, true], false),
            [true, false, true]
        );
        assert_eq!(buttons.update([false, false, false], false), [false; 3]);
    }

    #[test]
    fn physical_controller_takeover_disarms_mouse_pad_when_not_one_pad() {
        let (hub, host) = fake_with(false);
        host.lock().unwrap().pads[0] = Some(PadState {
            buttons: A,
            ..Default::default()
        });
        hub.poll();
        assert_eq!(host.lock().unwrap().mouse_active_log.last(), Some(&false));

        host.lock().unwrap().pads[0] = None;
        hub.poll();
        assert_eq!(host.lock().unwrap().mouse_active_log.last(), Some(&true));
    }

    #[test]
    fn one_pad_is_on_by_default_and_disabled_only_by_zero() {
        use std::ffi::OsStr;
        assert!(parse_one_pad(None));
        assert!(parse_one_pad(Some(OsStr::new("1"))));
        assert!(!parse_one_pad(Some(OsStr::new("0"))));
    }
}
