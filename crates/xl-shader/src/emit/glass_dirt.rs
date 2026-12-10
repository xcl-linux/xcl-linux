//! `VICTORY_GLASS_DIRT_OPACITY=<float>`: the house window glass program
//! (container hash b37565055f2f7d3b) reads its dirt texture at 0x5b0, and
//! that texture's fourth channel, clamped at 0x9b8 (`v_max_f32 v41, v46, v46
//! clamp`), sets how much dirt covers each pixel. Here that channel draws grey
//! vertical drips that console footage of the same windows does not show
//! (even milky haze with specks). With the switch the clamped value is that
//! constant everywhere: the haze stays, the drips go; the texture's color
//! channels, and with them the specks, are left as they are. 0.4 keeps the
//! panes' average brightness (desk window, 2026-12-02). Found by pinning the
//! value in a running game. Off unless set.

use std::cell::Cell;

const HASH: &str = "b37565055f2f7d3b";
/// The console instruction whose result is the dirt opacity.
pub const AT: u32 = 0x9b8;

thread_local! {
    static CURRENT: Cell<Option<u32>> = const { Cell::new(None) };
}

/// The opacity's bits, if the switch is set.
fn value() -> Option<u32> {
    crate::envs::var("VICTORY_GLASS_DIRT_OPACITY")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .map(f32::to_bits)
}

/// The opacity's bits, if the switch applies to this program.
pub fn applies_to(container: &[u8]) -> Option<u32> {
    value().filter(|_| blake3::hash(container).to_hex().starts_with(HASH))
}

/// Marks the program being translated on this thread.
pub fn set(applies: Option<u32>) {
    CURRENT.with(|c| c.set(applies));
}

/// The opacity's bits, if the program being translated on this thread takes the switch.
pub fn current() -> Option<u32> {
    CURRENT.with(Cell::get)
}
