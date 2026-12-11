//! The title's graphics heap on the card (`XEL_HEAP_FEED=1`, off by
//! default): a first step of LarpCity's fed heap
//! (`crates/larp-gpu/src/heapfeed.rs`, `wcheap.rs`, `wcdemand.rs`,
//! `apps/larp/src/heap_events.rs`; larpcity/larp, GPL-3.0-or-later).
//!
//! The graphics heap is the title's XMem reservations with attributes
//! 0x27 (LarpCity `regions::GRAPHICS_HEAP`): its transient pool, frame
//! heaps, material and record pools. Its buffers are upload-heap buffers
//! the CPU writes every frame, so `vk::cache` (`XEL_VK_CARD`) leaves them
//! in the PC's memory, and shaders read them over the bus (~17x slower
//! than the card's own memory, `reads_from_title_memory_against_the_card`).
//!
//! What is ported here:
//! - **The heap on the card.** With the switch, buffers inside the graphics
//!   heap are card copies of `vk::cache` (64 KiB pages of card memory bound
//!   at the same GPU address) though they are upload-heap buffers; other
//!   title buffers only with `XEL_VK_CARD=1` as before. CPU writes reach the
//!   copies as for any copied page: the kernel's write tracking finds them
//!   and they are copied up at the start of the next submission; shader
//!   writes give a page up (`unordered_seen`). This is correct without any
//!   announcement, at the cost of the scans and copies
//!   (`graphics_heap_feed_cost`, RX 7900 XTX: a submission 1.7 ms with
//!   nothing written, 2.2 ms with 1 MB, 3-4 ms with 8-32 MB written).
//! - **The title's announcements, counted.** `xmem_cache_writeback_range`
//!   (+0x4E4B670) and `frameheap_flip` (+0x26784B0) are detoured (bytes
//!   checked) and the bytes the title states written in the heap are
//!   counted beside the bytes the tracking copied up ("heap feed" line).
//!
//! Not ported (weeks, LarpCity's 17 detours of `heap_events.rs`): the
//! remaining announcements (enqueues, kicks, transient pages, the five
//! material writers, record pool, instance lists, draw packets), without
//! which an announcement-driven feed would leave stale bytes on the card,
//! so the tracking stays the truth here; the frame heaps 4 and 5 the card
//! alone writes (`cards_own`); the copy-queue submission and the small-write
//! coalescing of 60cf468.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

/// `XEL_HEAP_FEED=1`.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    FORCED.load(Relaxed) || *ON.get_or_init(|| std::env::var("XEL_HEAP_FEED").is_ok_and(|v| v.trim() == "1"))
}

static FORCED: AtomicBool = AtomicBool::new(false);
#[cfg(test)]
pub(crate) fn force_on() {
    FORCED.store(true, Relaxed);
}

/// The XMem attributes of the reservations that make up the graphics heap.
pub(crate) const GRAPHICS_HEAP: u64 = 0x27;

/// Whether `[va, va + size)` lies in one graphics heap reservation.
pub(crate) fn in_heap(va: u64, size: u64) -> bool {
    xl_nt::um::xmem_of(va as usize, size as usize).is_some_and(|(_, _, flags)| flags == GRAPHICS_HEAP)
}

/// Counts since the start: write-backs, bytes they stated in the heap,
/// flips.
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

// The two announcements and their entries: after LarpCity
// crates/larp-game/src/hooks.rs and apps/larp/src/heap_events.rs
// (larpcity/larp, GPL-3.0-or-later).
const WRITEBACK_RVA: usize = 0x4E4_B670;
/// `lea rax, [rdx+rcx-1]`.
const WRITEBACK_ENTRY: &[u8] = &[0x48, 0x8D, 0x44, 0x0A, 0xFF];
const FLIP_RVA: usize = 0x267_84B0;
/// `movzx eax, byte [rip+...]` (a buffer index), RIP-relative at 3.
const FLIP_ENTRY: &[u8] = &[0x0F, 0xB6, 0x05, 0x4D, 0x5E, 0x13, 0x05];

static WRITEBACK: AtomicUsize = AtomicUsize::new(0);
static FLIP: AtomicUsize = AtomicUsize::new(0);
static HOOKED: AtomicBool = AtomicBool::new(false);

/// In place of `xmem_cache_writeback_range(address, len)`: `[address,
/// address + len)` is final; counted when in the heap.
extern "win64" fn written_back(address: u64, len: u64) -> u64 {
    // SAFETY: the function as it was, two arguments.
    let original: extern "win64" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(WRITEBACK.load(std::sync::atomic::Ordering::Acquire)) };
    if len > 0 && in_heap(address, len) {
        COUNTS[0].fetch_add(1, Relaxed);
        COUNTS[1].fetch_add(len, Relaxed);
    }
    original(address, len)
}

/// In place of `frameheap_flip()`.
extern "win64" fn flipped() -> u64 {
    // SAFETY: the function as it was, no arguments.
    let original: extern "win64" fn() -> u64 = unsafe { std::mem::transmute(FLIP.load(std::sync::atomic::Ordering::Acquire)) };
    COUNTS[2].fetch_add(1, Relaxed);
    original()
}

/// Asks for the two announcements to be detoured when the title is loaded
/// (`XEL_HEAP_FEED=1` only).
pub fn install() {
    use xl_nt::detour::{HookGroup, Kind, TitleHook};
    if !on() {
        return;
    }
    eprintln!("xel-linux: XEL_HEAP_FEED=1: the title's graphics heap is kept on the card");
    xl_nt::detour::register(HookGroup {
        what: "graphics heap announcements (counted)",
        hooks: vec![
            TitleHook { name: "xmem_cache_writeback_range", rva: WRITEBACK_RVA, entry: WRITEBACK_ENTRY, rip_relative: &[], kind: Kind::Detour, hook: written_back as *const () as usize, original: &WRITEBACK },
            TitleHook { name: "frameheap_flip", rva: FLIP_RVA, entry: FLIP_ENTRY, rip_relative: &[3], kind: Kind::Detour, hook: flipped as *const () as usize, original: &FLIP },
        ],
        before: None,
        placed: &HOOKED,
    });
}

/// For the parts line: what the title announced since the last call.
pub(crate) fn line() -> Option<String> {
    if !on() {
        return None;
    }
    static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    let c: Vec<u64> = COUNTS.iter().zip(&LAST).map(|(c, l)| {
        let now = c.load(Relaxed);
        now - l.swap(now, Relaxed)
    }).collect();
    Some(format!("heap feed: write-backs {} ({:.1} MB stated), flips {}", c[0], c[1] as f64 / 1e6, c[2]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two detours over functions of ours with the title's entries:
    /// counted, and the functions run as they were.
    #[test]
    fn the_announcements_are_heard_and_the_functions_run() {
        let len = 0x2000usize;
        // SAFETY: a fresh private mapping.
        let image = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) } as usize;
        assert_ne!(image, libc::MAP_FAILED as usize);
        let (wb, flip, global) = (0x100usize, 0x800usize, 0x1000usize);
        // write-back: lea rax, [rdx+rcx-1] ; ret
        let put = |at: usize, code: &[u8]| {
            // SAFETY: our mapping.
            unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), (image + at) as *mut u8, code.len()) }
        };
        put(wb, &[0x48, 0x8D, 0x44, 0x0A, 0xFF, 0xC3]);
        // flip: movzx eax, byte [rip+d] ; ret, the byte 9 at `global`.
        let mut f = vec![0x0F, 0xB6, 0x05];
        f.extend(((global as i64 - (flip as i64 + 7)) as i32).to_le_bytes());
        f.push(0xC3);
        put(flip, &f);
        put(global, &[9]);
        let flip_entry: &'static [u8] = Box::leak(f[..7].to_vec().into_boxed_slice());
        static T_HOOKED: AtomicBool = AtomicBool::new(false);
        let group = xl_nt::detour::HookGroup {
            what: "test",
            hooks: vec![
                xl_nt::detour::TitleHook { name: "wb", rva: wb, entry: WRITEBACK_ENTRY, rip_relative: &[], kind: xl_nt::detour::Kind::Detour, hook: written_back as *const () as usize, original: &WRITEBACK },
                xl_nt::detour::TitleHook { name: "flip", rva: flip, entry: flip_entry, rip_relative: &[3], kind: xl_nt::detour::Kind::Detour, hook: flipped as *const () as usize, original: &FLIP },
            ],
            before: None,
            placed: &T_HOOKED,
        };
        // SAFETY: our image, nothing runs in it.
        assert_eq!(unsafe { xl_nt::detour::place_group(image, len, &group) }, xl_nt::detour::Placed::All);
        let heap = 0x7700_0000_0000u64;
        xl_nt::um::note_origin(heap as usize, 1 << 20, "XMemVirtualAlloc", GRAPHICS_HEAP, 4);
        xl_nt::um::note_origin(heap as usize + (2 << 20), 1 << 20, "XMemVirtualAlloc", 0x21, 4);
        let before: Vec<u64> = COUNTS.iter().map(|c| c.load(Relaxed)).collect();
        type Wb = unsafe extern "win64" fn(u64, u64) -> u64;
        type Flip = unsafe extern "win64" fn() -> u64;
        // SAFETY: the functions above, through their hooks.
        unsafe {
            let wb: Wb = std::mem::transmute(image + wb);
            assert_eq!(wb(heap + 0x100, 0x40), heap + 0x13f, "the title's result");
            assert_eq!(wb(0x1000, 0x40), 0x103f, "outside the heap: not counted");
            assert_eq!(std::mem::transmute::<usize, Flip>(image + flip)(), 9, "the flip's RIP-relative load moved");
        }
        let after: Vec<u64> = COUNTS.iter().map(|c| c.load(Relaxed)).collect();
        assert!(after[0] > before[0] && after[1] >= before[1] + 0x40 && after[2] > before[2]);
        assert!(in_heap(heap + 0x100, 0x40), "in the graphics heap");
        assert!(!in_heap(heap + (1 << 20) - 0x10, 0x20), "past its end");
        assert!(!in_heap(heap + (2 << 20), 0x20), "in XMem of other attributes");
    }
}
