//! The pieces of VIctoria's loader the console APIs referred to.

/// Keyboard-to-pad state the input layer reads (set by the window's
/// keyboard handling).
pub mod keyboard_events {
    use std::sync::atomic::AtomicBool;

    pub static IN_MENU: AtomicBool = AtomicBool::new(false);
    pub static IN_MAP: AtomicBool = AtomicBool::new(false);
    pub static IN_WHEEL: AtomicBool = AtomicBool::new(false);

    pub fn arrows_are_dpad() -> bool {
        std::env::var_os("XCL_ARROWS_DPAD").is_none_or(|v| v != "0")
    }

    /// Held keyboard axes: left x/y, right x/y, triggers. Filled from the
    /// window's keys.
    pub fn held_axes() -> [f32; 6] {
        *HELD.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub static HELD: std::sync::Mutex<[f32; 6]> = std::sync::Mutex::new([0.0; 6]);
}

/// Where an import came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Provenance {
    Hle,
    Host,
}

pub fn log_crash(what: &str) {
    eprintln!("xcl-linux: {what}");
}
