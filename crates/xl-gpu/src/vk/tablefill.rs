//! Descriptor tables mirrored when the title fills them.
//!
//! The title's unit is the fill: a flush that needs a table allocates it in
//! the shader-visible view heap, fills it whole in one call and binds it
//! (`descriptor_table_fill` for graphics, and dispatches on a graphics
//! context; `cctx_descriptor_table_fill_impl` for async compute; the same
//! arguments: binding block, layout, table). Nothing writes the table after
//! the fill. After LarpCity `crates/larp-gpu/src/tablefill.rs` and its front
//! end's detours (`apps/larp/src/hooks.rs` `table_filled`; larpcity/larp,
//! GPL-3.0-or-later), whose functions, entries and layout offsets for this
//! build (1.0.2.1) these are.
//!
//! Each fill is detoured ([`xl_nt::detour`]): after the title's own fill the
//! table is captured whole on the thread that filled it
//! ([`super::heaps::table_filled`], `heaps::VkHeap::fill`): each slot is
//! given the id of what was made of its record, found in a cache many
//! threads read at once (made there if new), and its marks are cleared, so
//! the sync before the next submission does not visit it again. A table in
//! pages a sync is reading, or filled while the ids are swept, keeps its
//! marks and is mirrored by the next sync, as before.
//!
//! `XEL_VK_TABLE_FILLS=1` detours the fills (off by default until the game
//! shows it pays); `=locked` mirrors them the first way, on the filling
//! thread only when the heap's one mirror lock is free (`VkHeap::capture`).
//! On the bench (`heaps` `table_fill_cost`, frames of 166k slot writes in
//! tables of 8 to 64, filled on 1 to 8 threads while the last submission
//! syncs; CPU time, a loaded machine): the submitting thread's 17-45 ms a
//! frame go to 0.03-0.09 ms with every table captured, for 28-60 ms of the
//! fill threads' CPU (about 1.5 times the sync's per slot: each thread
//! looks records up in caches of its own); `=locked` left 76-97% of the
//! tables to the sync with 4 or 8 threads. Needs `XEL_VK_SLOT_INDEX` (the
//! default): without a table of slot indices every table is the sync's.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// The two fill functions as they were (graphics, async compute).
static FILLS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

/// Set once both detours are placed (by `xl_nt::detour`).
static PLACED: AtomicBool = AtomicBool::new(false);

/// Fills seen, and those mirrored at the fill.
pub(crate) static SEEN: AtomicU64 = AtomicU64::new(0);
pub(crate) static MIRRORED: AtomicU64 = AtomicU64::new(0);

/// How filled tables are mirrored (`XEL_VK_TABLE_FILLS`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// `0`: by the syncs alone (the fills not detoured).
    Off,
    /// `1`: captured whole by the filling threads at once
    /// (`heaps::VkHeap::fill`).
    Captured,
    /// `locked`: mirrored on the filling thread when the heap's mirror is
    /// free (`heaps::VkHeap::capture`, the first way, for comparison).
    Locked,
}

fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("XEL_VK_TABLE_FILLS").as_deref().map(str::trim) {
        Ok("0") | Ok("off") => Mode::Off,
        Ok("locked") => Mode::Locked,
        Ok(_) => Mode::Captured,
        Err(_) => DEFAULT,
    })
}

/// [`mode`] with no `XEL_VK_TABLE_FILLS`.
const DEFAULT: Mode = Mode::Off;

/// Whether tables are mirrored as they are filled where they can be; else
/// by the syncs alone.
pub(crate) fn on() -> bool {
    mode() != Mode::Off
}

/// `XEL_VK_TABLE_FILLS=locked`.
pub(crate) fn locked() -> bool {
    mode() == Mode::Locked
}

/// The table's size in slots, from its layout (title data: a 16-bit count
/// at +8, as the title's fill and LarpCity's `tablefill::entries` read it).
fn slots_of(layout: u64) -> u32 {
    if layout == 0 {
        return 0;
    }
    // SAFETY: the layout the title's fill has just read, title data that
    // lives as long as the program or the object using it.
    u32::from(unsafe { ((layout + 8) as *const u16).read_unaligned() })
}

/// In place of a fill `fn(binding block, layout, table)`: the title's fill,
/// then the table mirrored.
fn filled<const N: usize>(block: u64, layout: u64, table: u64) -> u64 {
    // SAFETY: the function as it was, three integer arguments; it returns
    // nothing, and `rax` is passed back as it comes.
    let original: extern "win64" fn(u64, u64, u64) -> u64 = unsafe { std::mem::transmute(FILLS[N].load(Ordering::Acquire)) };
    let result = original(block, layout, table);
    SEEN.fetch_add(1, Ordering::Relaxed);
    if super::heaps::table_filled(table, slots_of(layout)) {
        MIRRORED.fetch_add(1, Ordering::Relaxed);
    }
    result
}

extern "win64" fn filled_graphics(block: u64, layout: u64, table: u64) -> u64 {
    filled::<0>(block, layout, table)
}

extern "win64" fn filled_compute(block: u64, layout: u64, table: u64) -> u64 {
    filled::<1>(block, layout, table)
}

/// Asks for the fills' detours (call before the title is loaded; they go
/// in with the title's other hooks, both or neither, if their first bytes
/// are this build's).
pub(crate) fn register() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if !on() {
        return;
    }
    ONCE.call_once(|| {
        use xl_nt::detour::{HookGroup, Kind, TitleHook};
        // Each begins with eight pushes and the frame's allocation; the
        // first four pushes (r15, r14, r13, r12) are displaced.
        const ENTRY: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];
        let hook = |name, rva, hook: extern "win64" fn(u64, u64, u64) -> u64, original| TitleHook {
            name,
            rva,
            entry: ENTRY,
            rip_relative: &[],
            kind: Kind::Detour,
            hook: hook as usize,
            original,
        };
        xl_nt::detour::register(HookGroup {
            what: "descriptor table fills (XEL_VK_TABLE_FILLS=1)",
            hooks: vec![
                hook("descriptor_table_fill", 0x4D9_EFD0, filled_graphics, &FILLS[0]),
                hook("cctx_descriptor_table_fill_impl", 0x4EE_C8E0, filled_compute, &FILLS[1]),
            ],
            before: None,
            placed: &PLACED,
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A layout's count is the 16 bits at +8; no layout, no slots.
    #[test]
    fn a_layout_gives_its_table_size() {
        let mut layout = [0u8; 32];
        layout[8..10].copy_from_slice(&300u16.to_le_bytes());
        assert_eq!(slots_of(layout.as_ptr() as u64), 300);
        assert_eq!(slots_of(0), 0);
    }

    /// The hook runs the fill as it was, with its arguments, and passes its
    /// result back.
    #[test]
    fn a_fill_runs_as_it_was_first() {
        static ARGS: std::sync::Mutex<Vec<(u64, u64, u64)>> = std::sync::Mutex::new(Vec::new());
        extern "win64" fn fill(block: u64, layout: u64, table: u64) -> u64 {
            ARGS.lock().unwrap().push((block, layout, table));
            0x1234
        }
        FILLS[1].store(fill as *const () as usize, Ordering::Release);
        // No heap holds table 0x40: nothing mirrored.
        assert_eq!(filled_compute(7, 0, 0x40), 0x1234);
        assert_eq!(ARGS.lock().unwrap().as_slice(), &[(7, 0, 0x40)]);
    }
}
