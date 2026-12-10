//! `VICTORY_GLASS_DITHER_OFF=1`: the house window glass program (container
//! hash b37565055f2f7d3b) picks a neighboring light-grid cell per pixel from
//! its lane number plus the frame counter (`v_mbcnt_lo_u32_b32` at 0x5730,
//! `v_add_nc_u32 v57, s63, v57` at 0x574c). Its pixel waves are 32 lanes on
//! the console and 64 on the host, where the lane number comes out the same
//! for the upper half of each wave, so half the rows took one cell and half
//! another, flipping every frame: dark stripes on the glass every other frame.
//! With the switch, that sum is 0, so every pixel reads the same cell every
//! frame (the console's per-pixel dither is lost). Found by pinning the sum in
//! a running game. Off by default.

use std::cell::Cell;

const HASH: &str = "b37565055f2f7d3b";
/// The console instruction whose result is the dither (lane plus frame).
pub const AT: u32 = 0x574c;

thread_local! {
    static CURRENT: Cell<bool> = const { Cell::new(false) };
}

fn on() -> bool {
    crate::envs::var("VICTORY_GLASS_DITHER_OFF").is_ok_and(|v| v == "1")
}

/// Whether the switch applies to this program.
pub fn applies_to(container: &[u8]) -> bool {
    on() && blake3::hash(container).to_hex().starts_with(HASH)
}

/// Marks the program being translated on this thread.
pub fn set(applies: bool) {
    CURRENT.with(|c| c.set(applies));
}

/// Whether the program being translated on this thread takes the switch.
pub fn current() -> bool {
    CURRENT.with(Cell::get)
}
