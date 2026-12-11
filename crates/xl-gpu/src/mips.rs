//! Streamed mip levels: a texture's levels are final from the title's
//! swap-in to the release of their memory. After LarpCity
//! `apps/larp/src/mips.rs`, `crates/larp-gpu/src/mips.rs` and the mip-handle
//! release of `crates/larp-gpu/src/texevents.rs` (larpcity/larp,
//! GPL-3.0-or-later); the title's functions, their offsets and the layout
//! of its classes, slots and job entries are theirs, for the same build
//! (1.0.2.1).
//!
//! **What LarpCity does.** It replaces the title's mip streaming functions
//! whole (residency update, commit, drop, swap-in, release, the slot's
//! free, the address getter, the view writers, the CPU readers): where the
//! title asked its allocator for a range of memory for a texture's levels
//! it hands out a handle, the levels' file reads land in a buffer of the
//! layer's and go straight into a host texture, and the handle's release
//! ends that texture. Title memory never holds the levels.
//!
//! **What is done here.** The title keeps its own functions and its own
//! memory; five of them are detoured ([`install`], `xl_nt::detour`, all or
//! none) and tell us what LarpCity's replacements act on:
//!
//! - `tex_mip_swap_in_levels(texinfo, entry)` (+0x43C4BF0) runs once the
//!   job's reads have landed (its caller compares the job's issued
//!   sequence with the reader's completed one first): the slot texture's
//!   memory now holds the new level set. That memory is final, with a new
//!   generation ([`swapped_in`]): a texture over it is uploaded once for
//!   that generation and neither watched nor fingerprinted (`vk::images`,
//!   as for stage 2's chunks), until its release.
//! - `tex_mip_release_levels_q(texinfo, entry)` (+0x121C70): the job's old
//!   memory after a swap to other memory; `tex_mip_drop_levels_q(texinfo,
//!   entry, &counter)` (+0x43C4D90): a drop to no level; and
//!   `tex_mip_slot_free_memory_q(texinfo, &slot.texture)` (+0x516B5D0):
//!   the slot's memory given back. Heard before the title's function runs:
//!   the final range at that memory ends ([`released`]) and the images over
//!   it are let go of (`vk::images::let_go_released`): out of our maps at
//!   once (a texture later at that memory is a new image), their slots
//!   given the null descriptor once they are not looked up any more, their
//!   device memory freed after the work that used them.
//! - `tex_mip_commit_levels_q(texinfo, entry)` (+0x43C4850), before the
//!   reads into fresh memory are asked: a final range still over that
//!   memory (its release unheard) is released then.
//!
//! An in-place texture keeps its memory while its levels come and go: the
//! range stays final while new levels are read into it (the title shows
//! them only from the swap-in, which sets the view's first level), and the
//! swap-in gives it a new generation.
//!
//! A final range ends whole when anything writes into it (our writes, the
//! GPU's, pages mapped there; [`written`]): its texture goes back to the
//! old path at its next look-up. Ranges never overlap: one made over
//! another ends that one.
//!
//! `XEL_MIP_EVENTS=1` turns it on (off by default).

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

/// Tag of a mip generation: final (`crate::streamed::FINAL`) and apart
/// from the chunks' generations, which never reach bit 61.
pub(crate) const MIP: u64 = crate::streamed::FINAL | 1 << 61;

struct Ranges {
    /// start → (end, generation): apart.
    map: BTreeMap<u64, (u64, u64)>,
    next: u64,
    /// Ranges made final since [`take_placed`] (their watches to drop).
    placed: Vec<(u64, u64)>,
    /// Ranges released since [`take_released`] (their images to let go).
    released: Vec<(u64, u64)>,
}

static RANGES: Mutex<Ranges> = Mutex::new(Ranges { map: BTreeMap::new(), next: 1, placed: Vec::new(), released: Vec::new() });
/// Whether any range is final (no lock taken while none is).
static ANY: AtomicBool = AtomicBool::new(false);

fn ranges() -> std::sync::MutexGuard<'static, Ranges> {
    RANGES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Takes out the ranges overlapping `[a, b)`, whole.
fn take_overlapping(map: &mut BTreeMap<u64, (u64, u64)>, a: u64, b: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    if a >= b {
        return out;
    }
    if let Some((&s, &(e, _))) = map.range(..a).next_back()
        && e > a
    {
        out.push((s, e));
    }
    out.extend(map.range(a..b).map(|(&s, &(e, _))| (s, e)));
    for &(s, _) in &out {
        map.remove(&s);
    }
    out
}

/// Takes out the ranges that begin in `[a, b)`, whole.
fn take_beginning(map: &mut BTreeMap<u64, (u64, u64)>, a: u64, b: u64) -> Vec<(u64, u64)> {
    let out: Vec<(u64, u64)> = map.range(a..b).map(|(&s, &(e, _))| (s, e)).collect();
    for &(s, _) in &out {
        map.remove(&s);
    }
    out
}

/// Counts since the last [`line`].
static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const SWAPPED: usize = 0;
const RELEASED: usize = 1;
const RELEASED_FINAL: usize = 2;
const ENDED_BY_WRITE: usize = 3;
const LET_GO: usize = 4;
const LET_GO_BYTES: usize = 5;
const UNHEARD: usize = 6;

fn count(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Relaxed);
}

/// Images let go of at a release, of `bytes` of device memory.
pub(crate) fn let_go(images: u64, bytes: u64) {
    count(LET_GO, images);
    count(LET_GO_BYTES, bytes);
}

/// The pager's windows (`crate::streamed::Windows`): a range is final at
/// the title's address and at the one the GPU is given for it.
fn both(w: crate::streamed::Windows, at: u64) -> Vec<u64> {
    let b = w.bound(at);
    if b == at { vec![at] } else { vec![at, b] }
}

/// The slot texture's memory `[at, at + len)` holds its levels now: final
/// from now on with a new generation, in place of any range over it.
pub(crate) fn swapped_in(w: crate::streamed::Windows, at: u64, len: u64) {
    if at == 0 || len == 0 {
        return;
    }
    count(SWAPPED, 1);
    let mut r = ranges();
    let g = r.next;
    r.next += 1;
    for a in both(w, at) {
        let Some(end) = a.checked_add(len) else { continue };
        take_overlapping(&mut r.map, a, end);
        r.map.insert(a, (end, g));
        if r.placed.len() < 1 << 16 {
            r.placed.push((a, end));
        }
    }
    ANY.store(true, Relaxed);
}

/// The title gives back the memory whose final range begins in
/// `[at, at + span)` (at both windows): it ends, and the images over it are
/// to be let go of. Before the title's function runs, so before the memory
/// can be handed out again.
pub(crate) fn released(w: crate::streamed::Windows, at: u64, span: u64) {
    if at == 0 {
        return;
    }
    count(RELEASED, 1);
    if !ANY.load(Relaxed) {
        return;
    }
    let mut r = ranges();
    for a in both(w, at) {
        let gone = take_beginning(&mut r.map, a, a.saturating_add(span.max(1)));
        count(RELEASED_FINAL, gone.len() as u64);
        if r.released.len() < 1 << 16 {
            r.released.extend(gone);
        }
    }
}

/// Fresh memory `[at, at + len)` is to be read into: a final range still
/// over it was released unheard; it is released now.
pub(crate) fn fresh(w: crate::streamed::Windows, at: u64, len: u64) {
    if at == 0 || len == 0 || !ANY.load(Relaxed) {
        return;
    }
    let mut r = ranges();
    for a in both(w, at) {
        let gone = take_overlapping(&mut r.map, a, a.saturating_add(len));
        count(UNHEARD, gone.len() as u64);
        if r.released.len() < 1 << 16 {
            r.released.extend(gone);
        }
    }
}

/// `[at, at + len)` of title memory was written by us or by the GPU, or
/// shows other pages: the final ranges over it end, whole. Whether any did.
pub(crate) fn written(at: u64, len: u64) -> bool {
    if !ANY.load(Relaxed) || len == 0 {
        return false;
    }
    let ended = !take_overlapping(&mut ranges().map, at, at.saturating_add(len)).is_empty();
    if ended {
        count(ENDED_BY_WRITE, 1);
    }
    ended
}

/// The generation (tagged [`MIP`]) of the final range `[at, at + len)`
/// lies in, if it lies in one.
pub(crate) fn final_over(at: u64, len: u64) -> Option<u64> {
    if !ANY.load(Relaxed) || len == 0 {
        return None;
    }
    let end = at.checked_add(len)?;
    let r = ranges();
    let (_, &(e, g)) = r.map.range(..=at).next_back()?;
    (e >= end).then_some(g | MIP)
}

/// The ranges made final since the last call (their watches to drop).
pub(crate) fn take_placed() -> Vec<(u64, u64)> {
    if !ANY.load(Relaxed) {
        return Vec::new();
    }
    std::mem::take(&mut ranges().placed)
}

/// The ranges released since the last call (their images to let go of).
pub(crate) fn take_released() -> Vec<(u64, u64)> {
    if !ANY.load(Relaxed) {
        return Vec::new();
    }
    std::mem::take(&mut ranges().released)
}

/// The per-frame counts for the frame line, since the last.
pub(crate) fn line(frames: u64) -> String {
    let f = frames.max(1) as f64;
    let c: [f64; 7] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed) as f64);
    if !active() {
        return "mip events off (XEL_MIP_EVENTS=1: on)".into();
    }
    let (n, bytes) = {
        let r = ranges();
        (r.map.len(), r.map.iter().map(|(s, (e, _))| e - s).sum::<u64>())
    };
    format!(
        "mip events: swapped in {:.1}, released {:.1} (final {:.1}, unheard {:.2}), ended by writes {:.2}, final ranges {} ({:.0} MB), images let go {:.1} ({:.1} MB)",
        c[SWAPPED] / f,
        c[RELEASED] / f,
        c[RELEASED_FINAL] / f,
        c[UNHEARD] / f,
        c[ENDED_BY_WRITE] / f,
        n,
        bytes as f64 / 1e6,
        c[LET_GO] / f,
        c[LET_GO_BYTES] / 1e6 / f,
    )
}

// The title's side: its functions detoured, its tables read.

/// `XEL_MIP_EVENTS=1`: the title's mip events are heard.
fn wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_MIP_EVENTS").is_ok_and(|v| v.trim() == "1"))
}

/// Set once the hooks are placed.
static HOOKED: AtomicBool = AtomicBool::new(false);

/// Whether mip events are heard.
pub(crate) fn active() -> bool {
    HOOKED.load(Relaxed)
}

/// The title's functions as they were.
static COMMIT: AtomicUsize = AtomicUsize::new(0);
static SWAP_IN: AtomicUsize = AtomicUsize::new(0);
static RELEASE_LEVELS: AtomicUsize = AtomicUsize::new(0);
static DROP_LEVELS: AtomicUsize = AtomicUsize::new(0);
static SLOT_FREE: AtomicUsize = AtomicUsize::new(0);
/// The addresses of the title's globals: the class table (the array),
/// the slots (a pointer to them), and the pager's window A base, size and
/// window B base.
static GLOBALS: [AtomicUsize; 5] = [const { AtomicUsize::new(0) }; 5];
const CLASSES: usize = 0;
const SLOTS: usize = 1;

/// Offsets in the title's exe (1.0.2.1, LarpCity's `larp-game` `mips.rs`).
const COMMIT_RVA: usize = 0x43c_4850;
const SWAP_IN_RVA: usize = 0x43c_4bf0;
const RELEASE_LEVELS_RVA: usize = 0x12_1c70;
const DROP_LEVELS_RVA: usize = 0x43c_4d90;
const SLOT_FREE_RVA: usize = 0x516_b5d0;
const GLOBAL_RVAS: [usize; 5] = [0x9c3_e1d0, 0x9c3_e108, 0x9e1_dac0, 0x9e1_dac8, 0x9e1_dad0];

/// A value at `at` of title memory.
///
/// # Safety
/// `at` is readable for `T`.
unsafe fn get<T: Copy>(at: usize) -> T {
    // SAFETY: by the caller.
    unsafe { (at as *const T).read_unaligned() }
}

fn global(i: usize) -> usize {
    GLOBALS[i].load(Relaxed)
}

fn windows() -> crate::streamed::Windows {
    let read = |i: usize| {
        let at = global(i);
        // SAFETY: the title's globals in its image (stored before any hook
        // could run); 0 before.
        if at == 0 { 0 } else { unsafe { get::<u64>(at) } }
    };
    crate::streamed::Windows { cpu: read(2), size: read(3), gpu: read(4) }
}

/// A class table entry (56 bytes): +0 the key, +4 the level counts, +24
/// the level entries' offsets and +32 their pages (4 KiB units, u16 each),
/// +44 the full texture's bytes, +48 the in-place base.
#[derive(Clone, Copy)]
struct Class(usize);

impl Class {
    fn of(texinfo: usize) -> Class {
        // SAFETY: the title's texinfo.
        let key = unsafe { get::<u32>(texinfo) };
        Class(global(CLASSES) + 56 * (key as usize & 0xfff))
    }
    fn key(self) -> u32 {
        // SAFETY: the title's class entry.
        unsafe { get(self.0) }
    }
    fn d1(self) -> u32 {
        // SAFETY: as above.
        unsafe { get(self.0 + 4) }
    }
    /// The count of levels that reload whole.
    fn n(self) -> u32 {
        (self.d1() >> 24) & 7
    }
    fn entries(self) -> u32 {
        (self.d1() & 7) + u32::from(self.key() >= 0x1000_0000)
    }
    /// The level entry where a set of `k` levels starts.
    fn first(self, k: u32) -> u32 {
        self.entries().wrapping_sub(k)
    }
    fn pages(self, entry: u32) -> u64 {
        if entry >= 4 {
            return 0;
        }
        // SAFETY: as above.
        u64::from(unsafe { get::<u16>(self.0 + 32 + 2 * entry as usize) })
    }
    fn size(self) -> u64 {
        // SAFETY: as above.
        u64::from(unsafe { get::<u32>(self.0 + 44) })
    }
    fn base(self) -> u64 {
        // SAFETY: as above.
        u64::from(unsafe { get::<u16>(self.0 + 48) })
    }
    /// The bytes of a whole set of `k` levels.
    fn whole(self, k: u32) -> u64 {
        self.pages(self.first(k)) << 12
    }
    /// The bytes of an in-place texture from its memory field (its range
    /// plus the base).
    fn in_place(self) -> u64 {
        self.size().saturating_sub(self.base())
    }
}

/// A mip slot (16 bytes): +0 the texture, +12 the levels requested.
#[derive(Clone, Copy)]
struct Slot(usize);

impl Slot {
    fn of(texinfo: usize) -> Slot {
        // SAFETY: the title's slot array (a pointer to it) and texinfo.
        unsafe { Slot(get::<usize>(global(SLOTS)) + 16 * usize::from(get::<u16>(texinfo + 6))) }
    }
    fn texture(self) -> u64 {
        // SAFETY: the title's slot.
        unsafe { get(self.0) }
    }
    fn requested(self) -> u32 {
        // SAFETY: as above.
        u32::from(unsafe { get::<u8>(self.0 + 12) })
    }
}

/// A job entry (16 bytes): the levels (now in bits 0-2, wanted in 61-63)
/// with the texinfo, then the memory.
#[derive(Clone, Copy)]
struct Entry(usize);

impl Entry {
    fn levels(self) -> u64 {
        // SAFETY: the title's job entry.
        unsafe { get(self.0) }
    }
    fn cur(self) -> u32 {
        (self.levels() & 7) as u32
    }
    fn wanted(self) -> u32 {
        (self.levels() >> 61) as u32
    }
    fn memory(self) -> u64 {
        // SAFETY: as above.
        unsafe { get(self.0 + 8) }
    }
}

/// A texture's memory field (+0x18).
fn memory(texture: u64) -> u64 {
    if texture == 0 {
        return 0;
    }
    // SAFETY: the title's texture.
    unsafe { get(texture as usize + 0x18) }
}

/// The in-place memory a release names was rounded down to 64 KiB by the
/// title: the range there begins within that much of it.
const IN_PLACE_SPAN: u64 = 0x1_0000;

/// `tex_mip_commit_levels_q(texinfo, entry)`: fresh memory the reads go
/// into is final no more (a release we missed), then the title's own.
extern "win64" fn commit(texinfo: usize, entry: usize) -> u64 {
    // SAFETY: the function as it was, two arguments.
    let original: extern "win64" fn(usize, usize) -> u64 = unsafe { std::mem::transmute(COMMIT.load(std::sync::atomic::Ordering::Acquire)) };
    if texinfo != 0 && entry != 0 {
        let e = Entry(entry);
        let (cur, w) = (e.cur(), e.wanted());
        let class = Class::of(texinfo);
        let n = class.n();
        // The memory read into, as the title finds it: with no level yet
        // the entry names the new texture, whose memory field is the range.
        let fresh_at = if cur == 0 && w == 0 {
            None
        } else if n >= w {
            // A whole set: a new range, unless the entry has none (the
            // slot texture's own).
            match (e.memory(), cur) {
                (0, _) => None,
                (m, 0) => Some((memory(m), class.whole(w))),
                (m, _) => Some((m, class.whole(w))),
            }
        } else if cur == 0 {
            Some((memory(e.memory()), class.in_place()))
        } else if n < cur {
            // In place to in place: the texture's own memory, final while
            // its new levels are read (shown only from the swap-in).
            None
        } else {
            // Whole to in place: a new range.
            Some((e.memory(), class.in_place()))
        };
        if let Some((at, len)) = fresh_at {
            fresh(windows(), at, len);
        }
    }
    original(texinfo, entry)
}

/// `tex_mip_swap_in_levels(texinfo, entry)`: the title's own, then the
/// slot texture's memory holds the wanted levels: final.
extern "win64" fn swap_in(texinfo: usize, entry: usize) -> u64 {
    // SAFETY: the function as it was, two arguments.
    let original: extern "win64" fn(usize, usize) -> u64 = unsafe { std::mem::transmute(SWAP_IN.load(std::sync::atomic::Ordering::Acquire)) };
    let result = original(texinfo, entry);
    if texinfo != 0 && entry != 0 {
        let w = Entry(entry).wanted();
        let texture = Slot::of(texinfo).texture();
        let at = memory(texture);
        if w != 0 && at != 0 {
            let class = Class::of(texinfo);
            let len = if class.n() >= w { class.whole(w) } else { class.in_place() };
            swapped_in(windows(), at, len);
        }
    }
    result
}

/// `tex_mip_release_levels_q(texinfo, entry)`: the job's old memory (entry
/// +8, after the swap-in) is released, then the title's own gives it back.
extern "win64" fn release_levels(texinfo: usize, entry: usize) -> u64 {
    // SAFETY: the function as it was, two arguments.
    let original: extern "win64" fn(usize, usize) -> u64 = unsafe { std::mem::transmute(RELEASE_LEVELS.load(std::sync::atomic::Ordering::Acquire)) };
    if texinfo != 0 && entry != 0 {
        let e = Entry(entry);
        let (cur, w) = (e.cur(), e.wanted());
        let n = Class::of(texinfo).n();
        if cur != 0 && e.memory() != 0 {
            if n >= cur {
                released(windows(), e.memory(), 1);
            } else if n >= w {
                released(windows(), e.memory(), IN_PLACE_SPAN);
            }
        }
    }
    original(texinfo, entry)
}

/// `tex_mip_drop_levels_q(texinfo, entry, &counter)`: a drop to no level
/// releases the slot texture's memory, then the title's own.
extern "win64" fn drop_levels(texinfo: usize, entry: usize, counter: usize) -> u64 {
    // SAFETY: the function as it was, three arguments.
    let original: extern "win64" fn(usize, usize, usize) -> u64 = unsafe { std::mem::transmute(DROP_LEVELS.load(std::sync::atomic::Ordering::Acquire)) };
    if texinfo != 0 && entry != 0 {
        let e = Entry(entry);
        let (cur, w) = (e.cur(), e.wanted());
        if cur != 0 || w != 0 {
            let n = Class::of(texinfo).n();
            let at = memory(Slot::of(texinfo).texture());
            if at != 0 {
                if n >= cur {
                    released(windows(), at, 1);
                } else if w == 0 {
                    released(windows(), at & !(IN_PLACE_SPAN - 1), IN_PLACE_SPAN);
                }
            }
        }
    }
    original(texinfo, entry, counter)
}

/// `tex_mip_slot_free_memory_q(texinfo, &slot.texture)`: the slot
/// texture's memory is released, then the title's own gives it back.
extern "win64" fn slot_free(texinfo: usize, at_texture: usize) -> u64 {
    // SAFETY: the function as it was, two arguments.
    let original: extern "win64" fn(usize, usize) -> u64 = unsafe { std::mem::transmute(SLOT_FREE.load(std::sync::atomic::Ordering::Acquire)) };
    if texinfo != 0 && at_texture != 0 {
        // SAFETY: the title's slot field.
        let at = memory(unsafe { get::<u64>(at_texture) });
        if at != 0 {
            let n = Class::of(texinfo).n();
            let requested = Slot::of(texinfo).requested();
            let in_place = if requested != 0 { n < requested } else { n == 0 };
            if in_place {
                released(windows(), at & !(IN_PLACE_SPAN - 1), IN_PLACE_SPAN);
            } else {
                released(windows(), at, 1);
            }
        }
    }
    original(texinfo, at_texture)
}

/// The five hooks, with their entries (each checked before anything is
/// written; the releases first: a swap-in heard without them would leave
/// ranges final after their release).
fn hooks() -> Vec<xl_nt::detour::TitleHook> {
    use xl_nt::detour::{Kind, TitleHook};
    let hook = |name, rva, entry, hook, original| TitleHook { name, rva, entry, rip_relative: &[], kind: Kind::Detour, hook, original };
    vec![
        // push r14, rsi, rdi, rbx; sub rsp, 28h.
        hook("tex_mip_release_levels_q", RELEASE_LEVELS_RVA, &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28], release_levels as *const () as usize, &RELEASE_LEVELS),
        // push r15, r14, r13, r12.
        hook("tex_mip_drop_levels_q", DROP_LEVELS_RVA, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54], drop_levels as *const () as usize, &DROP_LEVELS),
        // push r15, r14, rsi, rdi, rbx.
        hook("tex_mip_slot_free_memory_q", SLOT_FREE_RVA, &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53], slot_free as *const () as usize, &SLOT_FREE),
        // push r15, r14, r13, r12.
        hook("tex_mip_commit_levels_q", COMMIT_RVA, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54], commit as *const () as usize, &COMMIT),
        // push rsi, rdi, rbp, rbx; movzx eax, word [rcx+6].
        hook("tex_mip_swap_in_levels", SWAP_IN_RVA, &[0x56, 0x57, 0x55, 0x53, 0x0f, 0xb7, 0x41, 0x06], swap_in as *const () as usize, &SWAP_IN),
    ]
}

/// Asks for the title's mip functions to be detoured when it is loaded
/// (before `xl_nt::run`); only with `XEL_MIP_EVENTS=1`.
pub fn install() {
    if !wanted() {
        return;
    }
    xl_nt::detour::register(xl_nt::detour::HookGroup {
        what: "streamed mip levels final from swap-in to release (XEL_MIP_EVENTS=1)",
        hooks: hooks(),
        before: Some(|base| {
            for (slot, rva) in GLOBALS.iter().zip(GLOBAL_RVAS) {
                slot.store(base + rva, Relaxed);
            }
        }),
        placed: &HOOKED,
    });
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Tests that touch the final ranges run one at a time (with the
    /// chunks' tests: images look at both).
    pub(crate) use crate::streamed::tests::SERIAL;

    pub(crate) fn set_active(on: bool) {
        HOOKED.store(on, Relaxed);
    }

    pub(crate) fn reset() {
        let mut r = ranges();
        r.map.clear();
        r.placed.clear();
        r.released.clear();
        ANY.store(false, Relaxed);
    }

    pub(crate) const ONE: crate::streamed::Windows = crate::streamed::Windows { cpu: 0, size: 0, gpu: 0 };
    const W: crate::streamed::Windows = crate::streamed::Windows { cpu: 0x10_0000_0000, size: 0x1_0000_0000, gpu: 0x20_0000_0000 };

    #[test]
    fn swapped_in_levels_are_final_until_released_at_both_windows() {
        let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let a = W.cpu + 0x40_0000;
        swapped_in(W, a, 0x2_0000);
        let g = final_over(a, 0x2_0000).expect("final");
        assert_eq!(g & MIP, MIP);
        assert_ne!(g & crate::streamed::FINAL, 0);
        assert_eq!(final_over(W.bound(a) + 0x100, 0x1000), Some(g));
        assert_eq!(final_over(a, 0x2_0001), None, "past the range");
        let mut p = take_placed();
        p.sort();
        assert_eq!(p, [(a, a + 0x2_0000), (W.bound(a), W.bound(a) + 0x2_0000)]);
        // Swapped in again: a new generation.
        swapped_in(W, a, 0x2_0000);
        let h = final_over(a, 0x1000).expect("final");
        assert!(h > g);
        // A release names the range's start: it goes whole, at both.
        released(W, a, 1);
        assert_eq!(final_over(a, 0x1000), None);
        assert_eq!(final_over(W.bound(a), 0x1000), None);
        let mut r = take_released();
        r.sort();
        assert_eq!(r, [(a, a + 0x2_0000), (W.bound(a), W.bound(a) + 0x2_0000)]);
        reset();
    }

    #[test]
    fn a_release_names_only_the_ranges_beginning_there() {
        let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        // Two small whole sets in one 64 KiB block, an in-place texture at
        // its range plus the base after them.
        let (a, b, c) = (0x50_0000u64, 0x50_4000u64, 0x51_0000u64 + 0x200);
        swapped_in(ONE, a, 0x4000);
        swapped_in(ONE, b, 0x4000);
        swapped_in(ONE, c, 0x8_0000);
        released(ONE, b, 1);
        assert!(final_over(a, 0x4000).is_some(), "the neighbour stays");
        assert_eq!(final_over(b, 0x4000), None);
        // The in-place release names the range rounded down.
        released(ONE, 0x51_0000, IN_PLACE_SPAN);
        assert_eq!(final_over(c, 0x1000), None);
        assert!(final_over(a, 0x4000).is_some());
        assert_eq!(take_released().len(), 2);
        reset();
    }

    #[test]
    fn writes_and_fresh_reads_end_a_range_whole() {
        let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let a = 0x60_0000u64;
        swapped_in(ONE, a, 0x4_0000);
        assert!(written(a + 0x3_0000, 0x10));
        assert_eq!(final_over(a, 0x1000), None, "the whole range, not the part written");
        assert!(take_released().is_empty(), "a write lets no image go");
        swapped_in(ONE, a, 0x4_0000);
        fresh(ONE, a + 0x1_0000, 0x1_0000);
        assert_eq!(final_over(a, 0x1000), None);
        assert_eq!(take_released(), [(a, a + 0x4_0000)], "memory read into again: its images go");
        // Made over another: that one ends.
        swapped_in(ONE, a, 0x4_0000);
        swapped_in(ONE, a + 0x2_0000, 0x4_0000);
        assert_eq!(final_over(a, 0x1000), None);
        assert!(final_over(a + 0x2_0000, 0x4_0000).is_some());
        reset();
    }

    /// The title's tables laid out as the hooks read them.
    pub(crate) struct Title {
        pub classes: Vec<u8>,
        pub slots: Vec<u8>,
        pub slots_ptr: Box<u64>,
        pub texinfo: Vec<u8>,
        pub texture: Vec<u8>,
        pub entry: Vec<u8>,
        pub windows: [u64; 3],
    }

    impl Title {
        /// One class (index 3): `n` levels reload whole, 4 level entries
        /// of `pages` each (entry k from offset 0), `size` bytes in full,
        /// in-place base `base`; texinfo of slot 2.
        pub(crate) fn new(n: u32, pages: [u16; 4], size: u32, base: u16) -> Box<Title> {
            let mut classes = vec![0u8; 56 * 4];
            let c = 56 * 3;
            classes[c..c + 4].copy_from_slice(&3u32.to_le_bytes());
            classes[c + 4..c + 8].copy_from_slice(&(4 | n << 24).to_le_bytes());
            for (k, p) in pages.iter().enumerate() {
                classes[c + 32 + 2 * k..c + 34 + 2 * k].copy_from_slice(&p.to_le_bytes());
            }
            classes[c + 44..c + 48].copy_from_slice(&size.to_le_bytes());
            classes[c + 48..c + 50].copy_from_slice(&base.to_le_bytes());
            let mut texinfo = vec![0u8; 16];
            texinfo[0..4].copy_from_slice(&3u32.to_le_bytes());
            texinfo[6..8].copy_from_slice(&2u16.to_le_bytes());
            let slots = vec![0u8; 16 * 4];
            let mut t = Box::new(Title { classes, slots, slots_ptr: Box::new(0), texinfo, texture: vec![0u8; 0x40], entry: vec![0u8; 16], windows: [0; 3] });
            *t.slots_ptr = t.slots.as_ptr() as u64;
            GLOBALS[CLASSES].store(t.classes.as_ptr() as usize, Relaxed);
            GLOBALS[SLOTS].store(&*t.slots_ptr as *const u64 as usize, Relaxed);
            for i in 0..3 {
                GLOBALS[2 + i].store(&t.windows[i] as *const u64 as usize, Relaxed);
            }
            t
        }
        /// The slot shows the texture, `requested` levels asked for.
        pub(crate) fn slot_shows_texture(&mut self, requested: u8) {
            let tex = self.texture.as_ptr() as u64;
            self.slots[32..40].copy_from_slice(&tex.to_le_bytes());
            self.slots[32 + 12] = requested;
        }
        pub(crate) fn set_texture_memory(&mut self, at: u64) {
            self.texture[0x18..0x20].copy_from_slice(&at.to_le_bytes());
        }
        pub(crate) fn set_entry(&mut self, cur: u64, wanted: u64, memory: u64) {
            let levels = (self.texinfo.as_ptr() as u64) | cur | wanted << 61;
            self.entry[0..8].copy_from_slice(&levels.to_le_bytes());
            self.entry[8..16].copy_from_slice(&memory.to_le_bytes());
        }
        pub(crate) fn texinfo(&self) -> usize {
            self.texinfo.as_ptr() as usize
        }
        pub(crate) fn entry(&self) -> usize {
            self.entry.as_ptr() as usize
        }
        pub(crate) fn texture(&self) -> u64 {
            self.texture.as_ptr() as u64
        }
    }

    impl Drop for Title {
        fn drop(&mut self) {
            for g in &GLOBALS {
                g.store(0, Relaxed);
            }
        }
    }

    /// The five hooks placed over functions of ours with the title's
    /// entries: each calls the function as it was, and a whole set's and
    /// an in-place texture's swap-ins and releases are heard as the title
    /// lays its tables out.
    #[test]
    fn the_hooks_hear_the_title_and_call_its_functions() {
        let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let len = 0x1_0000usize;
        // SAFETY: a fresh private mapping.
        let image = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) } as usize;
        assert_ne!(image, libc::MAP_FAILED as usize);
        let put = |at: usize, code: &[u8]| {
            // SAFETY: our mapping.
            unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), (image + at) as *mut u8, code.len()) }
        };
        // Each "function": its entry, then mov eax, <k>, then the entry's
        // pushes undone, ret. sub rsp is undone with add rsp.
        let fns: [(usize, &[u8], &[u8]); 5] = [
            (0x1000, &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x28], &[0x48, 0x83, 0xc4, 0x28, 0x5b, 0x5f, 0x5e, 0x41, 0x5e, 0xc3]),
            (0x2000, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54], &[0x41, 0x5c, 0x41, 0x5d, 0x41, 0x5e, 0x41, 0x5f, 0xc3]),
            (0x3000, &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53], &[0x5b, 0x5f, 0x5e, 0x41, 0x5e, 0x41, 0x5f, 0xc3]),
            (0x4000, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54], &[0x41, 0x5c, 0x41, 0x5d, 0x41, 0x5e, 0x41, 0x5f, 0xc3]),
            (0x5000, &[0x56, 0x57, 0x55, 0x53, 0x0f, 0xb7, 0x41, 0x06], &[0x5b, 0x5d, 0x5f, 0x5e, 0xc3]),
        ];
        for (k, (at, entry, tail)) in fns.iter().enumerate() {
            let mut code = entry.to_vec();
            code.extend([0xb8, 10 + k as u8, 0, 0, 0]);
            code.extend_from_slice(tail);
            put(*at, &code);
        }
        static T_HOOKED: AtomicBool = AtomicBool::new(false);
        let mut hs = hooks();
        for (h, (at, _, _)) in hs.iter_mut().zip(fns.iter()) {
            h.rva = *at;
        }
        let group = xl_nt::detour::HookGroup { what: "test", hooks: hs, before: Some(|_| {}), placed: &T_HOOKED };
        // SAFETY: our image, nothing runs in it.
        assert_eq!(unsafe { xl_nt::detour::place_group(image, len, &group) }, xl_nt::detour::Placed::All);
        type Two = unsafe extern "win64" fn(usize, usize) -> u64;
        type Three = unsafe extern "win64" fn(usize, usize, usize) -> u64;
        let call2 = |at: usize, a: usize, b: usize| {
            // SAFETY: the "functions" above, through their hooks.
            unsafe { std::mem::transmute::<usize, Two>(image + at)(a, b) }
        };
        let call3 = |at: usize, a: usize, b: usize, c: usize| {
            // SAFETY: as above.
            unsafe { std::mem::transmute::<usize, Three>(image + at)(a, b, c) }
        };
        // A class whose 2 coarsest levels reload whole: level entries of 1,
        // 2, 4 and 8 pages; 1 MiB in full, base 0x200.
        let mut t = Title::new(2, [8, 4, 2, 1], 0x10_0000, 0x200);
        t.slot_shows_texture(2);
        // A whole set of 2 levels (entry 2: 2 pages) swapped in at `a`.
        let a = 0x7_0000_0000u64;
        t.set_texture_memory(a);
        t.set_entry(1, 2, 0x7_1000_0000);
        assert_eq!(call2(0x4000, t.texinfo(), t.entry()), 13, "commit: the title's result");
        assert_eq!(final_over(0x7_1000_0000, 0x10), None);
        assert_eq!(call2(0x5000, t.texinfo(), t.entry()), 14, "swap-in: the title's result");
        assert!(final_over(a, 0x2000).is_some(), "the slot texture's memory, its two levels' pages");
        assert_eq!(final_over(a, 0x2001), None);
        // The old memory released after a swap to other memory: the entry
        // names it (here: `a` itself).
        t.set_entry(2, 1, a);
        assert_eq!(call2(0x1000, t.texinfo(), t.entry()), 10);
        assert_eq!(final_over(a, 0x10), None);
        assert_eq!(take_released(), [(a, a + 0x2000)]);
        // In place (4 levels wanted, n = 2): the texture's memory field is
        // its range plus the base; final over the full texture from there.
        let range = 0x7_2000_0000u64;
        t.set_texture_memory(range + 0x200);
        t.set_entry(3, 4, 0);
        assert_eq!(call2(0x5000, t.texinfo(), t.entry()), 14);
        assert!(final_over(range + 0x200, 0x10_0000 - 0x200).is_some());
        // Its growth's commit does not end it (its new levels are shown
        // from the swap-in); a drop to no level does, by the rounded range.
        t.set_entry(3, 4, 0);
        call2(0x4000, t.texinfo(), t.entry());
        assert!(final_over(range + 0x200, 0x10).is_some());
        t.set_entry(4, 0, 0);
        assert_eq!(call3(0x2000, t.texinfo(), t.entry(), 0), 11);
        assert_eq!(final_over(range + 0x200, 0x10), None);
        // The slot's memory given back: a whole set (2 levels requested).
        t.set_texture_memory(a);
        t.set_entry(0, 2, 0);
        call2(0x5000, t.texinfo(), t.entry());
        assert!(final_over(a, 0x10).is_some());
        let mut slot = t.texture();
        assert_eq!(call2(0x3000, t.texinfo(), &mut slot as *mut u64 as usize), 12);
        assert_eq!(final_over(a, 0x10), None);
        // A first residency's commit: the entry names the new texture,
        // whose memory still has a range final over it (a release unheard).
        swapped_in(ONE, a, 0x2000);
        t.set_texture_memory(a);
        let texture = t.texture();
        t.set_entry(0, 2, texture);
        take_released();
        call2(0x4000, t.texinfo(), t.entry());
        assert_eq!(final_over(a, 0x10), None);
        assert_eq!(take_released(), [(a, a + 0x2000)]);
        drop(t);
        reset();
    }
}
