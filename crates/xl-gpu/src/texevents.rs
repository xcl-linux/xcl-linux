//! Texture uploads driven by the title's events: the creation of a placed
//! texture view (device method 0x230, `descriptor::create_placed_srv`),
//! and the release of what it shows. After LarpCity
//! `crates/larp-gpu/src/texevents.rs` (larpcity/larp, GPL-3.0-or-later),
//! cut down to what our textures need:
//!
//! - At a 0x230 call with a texture view ([`placed_view`]) the memory it
//!   names is offered to be prepared at once (`vk::texahead`: the image
//!   made, its bytes read and detiled into staging on the texture threads,
//!   the copy recorded ahead of the next submission), not when its record
//!   is first seen in the shader-visible heap: the title made the view
//!   because a texture is there now. The lane takes it at its look-up as
//!   one it made (checked fresh there, by its final generation or its
//!   write generation and fingerprint, as before).
//! - The invalidations: a placed chunk's release (`crate::streamed`, the
//!   title's own functions detoured), and the title memory's pages taken
//!   away or shown again from other pages ([`unmapped`]: `xl_nt::um`'s
//!   bind events, the pager's unmap for us). LarpCity's third, a mip
//!   handle's release, belongs to its own mip streaming, which we do not
//!   have: the title's own mip changes come as new views and placements.
//!
//! `XEL_VIEW_EVENTS=0`: placed views are offered when their records are
//! seen in the heap, as before.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// `XEL_VIEW_EVENTS` (on unless `0`).
pub(crate) fn on() -> bool {
    // Tests of other modules make views they never show: off there, and
    // on only for the thread of a test here that turns it on.
    #[cfg(test)]
    return tests::ON.get();
    #[cfg(not(test))]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("XEL_VIEW_EVENTS").map_or(true, |v| v.trim() != "0"))
    }
}

/// Counts since the last [`line`]: views created, offered at their
/// creation, ranges unmapped, final ranges those ended.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const VIEWS: usize = 0;
const OFFERED: usize = 1;
const UNMAPS: usize = 2;
const UNMAP_ENDED: usize = 3;

/// The address a placed view's description names (words 10 and 11).
fn address(desc: &[u32; 16]) -> u64 {
    u64::from(desc[10]) | u64::from(desc[11]) << 32
}

/// Device method 0x230 made a shader view of a texture the title placed
/// itself (`resource`, `desc` as words): its memory is offered to be
/// prepared now. A buffer's view, or one naming no memory, is not.
pub(crate) fn placed_view(resource: &[u32; 14], desc: &[u32; 16]) {
    if !on() || !crate::vk::texahead::on() {
        return;
    }
    let r = crate::resource::ResourceDesc::from_words(resource);
    let at = address(desc);
    if r.dimension() < 2 || at == 0 {
        return;
    }
    COUNTS[VIEWS].fetch_add(1, Relaxed);
    // The device exists once the title makes views (made at its creation).
    let Ok(gpu) = xl_vk::gpu() else { return };
    if crate::vk::texahead::offer_counted(gpu, at, &r) {
        COUNTS[OFFERED].fetch_add(1, Relaxed);
    }
}

/// `[va, va + len)` of title memory shows other pages, or none, from now
/// on (`xl_nt::um`'s events): what was final there no longer is.
pub(crate) fn unmapped(va: u64, len: u64) {
    COUNTS[UNMAPS].fetch_add(1, Relaxed);
    if crate::streamed::written(va, len) {
        COUNTS[UNMAP_ENDED].fetch_add(1, Relaxed);
    }
}

/// The per-frame counts for the frame line, since the last.
pub(crate) fn line(frames: u64) -> String {
    let f = frames.max(1) as f64;
    let c: [f64; 4] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed) as f64 / f);
    format!(
        "view events (XEL_VIEW_EVENTS=0: off): texture views placed {:.1}, offered at once {:.1}; memory unmapped {:.1}, ending final ranges {:.2}",
        c[VIEWS], c[OFFERED], c[UNMAPS], c[UNMAP_ENDED]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    thread_local! {
        /// [`on`] in tests: only this module's turn it on, for their own
        /// thread (on for all, the views other tests make in the meantime
        /// were offered, into the one table of textures prepared ahead).
        pub(super) static ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    #[test]
    fn a_views_address_is_words_ten_and_eleven() {
        let mut d = [0u32; 16];
        d[10] = 0x4560_0000;
        d[11] = 0x7;
        assert_eq!(address(&d), 0x7_4560_0000);
    }

    /// A placed texture view's memory is prepared from its creation: the
    /// lane's look-up finds it ready.
    #[test]
    fn a_placed_view_is_prepared_at_its_creation() {
        let name = "a_placed_view_is_prepared_at_its_creation";
        if let Err(e) = xl_vk::gpu() {
            return xl_vk::skip_test(name, e);
        }
        if !crate::vk::texahead::on() {
            return xl_vk::skip_test(name, "textures ahead off");
        }
        // Alone on the textures prepared ahead (another test drops what is
        // not taken).
        let _one = crate::vk::heaps::tests::hold_ahead();
        ON.set(true);
        // SAFETY: a fresh private mapping of our own, never unmapped.
        let at = unsafe { libc::mmap(std::ptr::null_mut(), 64 << 10, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) } as u64;
        assert_ne!(at, libc::MAP_FAILED as u64);
        let mut words = [0u32; 14];
        (words[0], words[4], words[6], words[7], words[8], words[9]) = (3, 64, 64, 1 | 1 << 16, 28, 1);
        let mut view = [0u32; 16];
        (view[10], view[11]) = (at as u32, (at >> 32) as u32);
        let before = COUNTS[OFFERED].load(Relaxed);
        placed_view(&words, &view);
        assert!(COUNTS[OFFERED].load(Relaxed) > before, "offered at once");
        crate::vk::texahead::settle();
        let desc = crate::resource::ResourceDesc::from_words(&words);
        let key = (at, crate::vk::images::shape_for_test(&desc));
        assert!(crate::vk::texahead::take(&key).is_some(), "prepared for the lane");
        // A buffer's view is not offered.
        words[0] = 1;
        let before = COUNTS[VIEWS].load(Relaxed);
        placed_view(&words, &view);
        assert_eq!(COUNTS[VIEWS].load(Relaxed), before);
        ON.set(false);
    }

    /// Memory taken away or shown again from other pages ends the final
    /// ranges over it, at that address only.
    #[test]
    fn unmapped_memory_is_final_no_more() {
        let _s = crate::streamed::tests::SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        crate::streamed::tests::reset();
        let one = crate::streamed::Windows { cpu: 0, size: 0, gpu: 0 };
        let a = 0x9_0000_0000u64;
        crate::streamed::placed(one, &[(a, 0x4_0000)]);
        assert!(crate::streamed::final_over(a, 0x4_0000).is_some());
        unmapped(a + 0x1_0000, 0x1_0000);
        assert_eq!(crate::streamed::final_over(a, 0x4_0000), None);
        assert!(crate::streamed::final_over(a, 0x1_0000).is_some());
        assert!(crate::streamed::final_over(a + 0x2_0000, 0x2_0000).is_some());
        crate::streamed::tests::reset();
    }
}
