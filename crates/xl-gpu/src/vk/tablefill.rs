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
//! table's slots are mirrored at once, on the thread that filled it, when
//! the heap's mirror is not busy ([`super::heaps::table_filled`]). The
//! marks the fill's hooked stores left on its slots (`xl_nt::title_patch`)
//! are cleared before they are read, so the sync before the next
//! submission does not visit them again: the table's slot writes leave the
//! submitting thread for the many threads that fill. A table the fill
//! could not mirror (the heap busy: a sync, another thread's fill) keeps
//! its marks and is mirrored by that sync, as before.
//!
//! `XEL_VK_TABLE_FILLS=1` detours the fills; off by default until the
//! game shows it pays. On the bench (`heaps` `table_fill_cost`, frames of
//! 166k slot writes in tables of 8 to 64) a table mirrored at its fill
//! costs about a third more than in the sync (per-call locking and
//! setup), and the heap's mirror is one: fills on 4 to 8 threads at once
//! find it busy for most tables, which the sync then mirrors as before
//! (submitting thread 17.1 ms a frame with no fill mirrored; 0.0 ms with
//! one filling thread, 23 ms on it; 14.8 ms with four, 5.7 ms on them).

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// The two fill functions as they were (graphics, async compute).
static FILLS: [AtomicUsize; 2] = [const { AtomicUsize::new(0) }; 2];

/// Set once both detours are placed (by `xl_nt::detour`).
static PLACED: AtomicBool = AtomicBool::new(false);

/// Fills seen, and those mirrored at the fill.
pub(crate) static SEEN: AtomicU64 = AtomicU64::new(0);
pub(crate) static MIRRORED: AtomicU64 = AtomicU64::new(0);

/// `XEL_VK_TABLE_FILLS=1`: tables are mirrored as they are filled where
/// they can be; else by the syncs alone.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_TABLE_FILLS").is_ok_and(|v| v.trim() == "1"))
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
