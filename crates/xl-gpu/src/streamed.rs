//! Streamed resources' physical chunks: written once by the loader, final
//! from their placement to their release. After LarpCity
//! `crates/larp-gpu/src/streamed.rs` and the detours of
//! `apps/larp/src/hooks.rs` (larpcity/larp, GPL-3.0-or-later); the title's
//! functions and offsets are theirs, for the same build (1.0.2.1).
//!
//! **What the title says.** Every streamed resource is placed by its
//! store's place function on the streaming thread, and every place
//! function ends with `xmem_pager_writeback_ranges_if_unaliased_q(map)`
//! (+0x50F75C0): the walk of the map's physical chunks that writes their
//! cache lines back on the console when the pager's two windows are one.
//! No place function writes a physical chunk, and no code of the title's
//! writes one afterwards. A chunk goes back to the pager through
//! `xmem_stream_free_single_chunk_q(address, size, is_physical)`
//! (+0x4F8EB60), or, below 0x801 bytes and for a map with a page count,
//! through `xmem_resource_map_release_q(manager, map)` (+0x4F8EA40), which
//! walks the map's chunks.
//!
//! **What is done with it.** The three functions are detoured
//! ([`install`], `xl_nt::detour`; the releases first, all or none) and
//! call the title's own as they were. A placed chunk's range is final with
//! a new generation ([`placed`]), at its address in the pager's CPU window
//! (window A, as the map names it) and at the address the GPU is given for
//! it (window B: `x - A + B`, from the title's globals at +0x9E1DAC0, C8,
//! D0). A texture whose memory lies in final ranges is uploaded once for
//! their generation, and neither watched nor fingerprinted
//! (`vk::images`); its watch is dropped ([`take_placed`]). A release ends
//! the range ([`released`]), and so does a write of ours or of the GPU's
//! ([`written`]): the texture then goes back to the old way at its next
//! look-up.
//!
//! `XEL_STREAMED_EVENTS=0`: no hook, every texture as before.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};

/// The pager's windows, as the title's globals hold them at a call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Windows {
    /// Window A's base (`xmem_pager_cpu_window_A`).
    pub cpu: u64,
    /// The bytes of each window (`xmem_pager_window_size`).
    pub size: u64,
    /// Window B's base (`xmem_pager_gpu_window_B`).
    pub gpu: u64,
}

impl Windows {
    /// The address the GPU is given for title address `at`: moved from
    /// window A to window B, as the title's conversions do; else itself.
    pub(crate) fn bound(&self, at: u64) -> u64 {
        if at >= self.cpu && at - self.cpu < self.size { at - self.cpu + self.gpu } else { at }
    }
}

/// Tag of a final generation: never a kernel watch's (below 2^62) nor a
/// fingerprint's (`vk::images` sets the top bit on those it compares).
pub(crate) const FINAL: u64 = 3 << 62;

/// The final ranges: start → (end, generation), apart.
struct Finals {
    ranges: BTreeMap<u64, (u64, u64)>,
    next: u64,
    /// Ranges made final since [`take_placed`].
    placed: Vec<(u64, u64)>,
}

static FINALS: Mutex<Finals> = Mutex::new(Finals { ranges: BTreeMap::new(), next: 1, placed: Vec::new() });
/// Whether any range is final (no lock taken while none is).
static ANY: AtomicBool = AtomicBool::new(false);

fn finals() -> std::sync::MutexGuard<'static, Finals> {
    FINALS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Takes `[a, b)` out of `ranges` (those over it cut or removed); whether
/// any was.
fn carve(ranges: &mut BTreeMap<u64, (u64, u64)>, a: u64, b: u64) -> bool {
    if a >= b {
        return false;
    }
    let mut over: Vec<(u64, u64, u64)> = Vec::new();
    if let Some((&s, &(e, g))) = ranges.range(..a).next_back()
        && e > a
    {
        over.push((s, e, g));
    }
    over.extend(ranges.range(a..b).map(|(&s, &(e, g))| (s, e, g)));
    for &(s, e, g) in &over {
        ranges.remove(&s);
        if s < a {
            ranges.insert(s, (a, g));
        }
        if e > b {
            ranges.insert(b, (e, g));
        }
    }
    !over.is_empty()
}

/// Counts since the last [`line`].
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
const PLACED: usize = 0;
const RELEASED: usize = 1;
const ENDED_BY_WRITE: usize = 2;
const WATCHES_DROPPED: usize = 3;
const UPLOADS: usize = 4;
const AVOIDED: usize = 5;
const AVOIDED_BYTES: usize = 6;
const LAPSED: usize = 7;

fn count(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Relaxed);
}

/// A texture's kernel watch dropped: its memory is final.
pub(crate) fn watches_dropped(n: u64) {
    count(WATCHES_DROPPED, n);
}

/// A texture uploaded for its final generation (once after placement).
pub(crate) fn uploaded_once() {
    count(UPLOADS, 1);
    #[cfg(test)]
    tests::UPLOADS_HERE.with(|n| n.set(n.get() + 1));
}

/// A look at a final texture that read none of its bytes (no fingerprint,
/// no upload), of `bytes`.
pub(crate) fn read_avoided(bytes: u64) {
    count(AVOIDED, 1);
    count(AVOIDED_BYTES, bytes);
}

/// A texture's memory stopped being final since it was last looked at.
pub(crate) fn lapsed() {
    count(LAPSED, 1);
}

/// The title placed a resource whose physical chunks are `chunks`
/// (address in window A as its map names it, bytes): each is final from
/// now on, at that address and at the one the GPU is given, with a new
/// generation, in place of any final range over it.
pub(crate) fn placed(windows: Windows, chunks: &[(u64, u64)]) {
    let mut f = finals();
    let g = f.next;
    f.next += 1;
    let mut n = 0;
    for &(title, size) in chunks {
        if title == 0 || size == 0 {
            continue;
        }
        n += 1;
        let bound = windows.bound(title);
        for at in if bound == title { vec![title] } else { vec![title, bound] } {
            let Some(end) = at.checked_add(size) else { continue };
            carve(&mut f.ranges, at, end);
            f.ranges.insert(at, (end, g));
            if f.placed.len() < 1 << 16 {
                f.placed.push((at, end));
            }
        }
    }
    if n > 0 {
        ANY.store(true, Relaxed);
    }
    count(PLACED, n);
}

/// The title gives the physical chunk at `title` (window A), `size`
/// bytes, back to the pager: what is final there stops being so. Called
/// before the title's function runs, so before the range can be handed
/// out again.
pub(crate) fn released(windows: Windows, title: u64, size: u64) {
    if title == 0 {
        return;
    }
    count(RELEASED, 1);
    if !ANY.load(Relaxed) {
        return;
    }
    let size = size.max(1);
    let bound = windows.bound(title);
    let mut f = finals();
    carve(&mut f.ranges, title, title.saturating_add(size));
    if bound != title {
        carve(&mut f.ranges, bound, bound.saturating_add(size));
    }
}

/// `[at, at + len)` of title memory was written by us or by the GPU:
/// what is final there stops being so. Whether any was.
pub(crate) fn written(at: u64, len: u64) -> bool {
    if !ANY.load(Relaxed) || len == 0 {
        return false;
    }
    let ended = carve(&mut finals().ranges, at, at.saturating_add(len));
    if ended {
        count(ENDED_BY_WRITE, 1);
    }
    ended
}

/// The generation (tagged [`FINAL`]) of the final ranges `[at, at + len)`
/// lies in wholly, if it does: those of adjoining chunks are one, their
/// latest generation theirs (a new one is above every other, so a change
/// of any of them shows).
pub(crate) fn final_over(at: u64, len: u64) -> Option<u64> {
    if !ANY.load(Relaxed) || len == 0 {
        return None;
    }
    let end = at.checked_add(len)?;
    let f = finals();
    let (_, &(mut reach, mut g)) = f.ranges.range(..=at).next_back()?;
    if reach <= at {
        return None;
    }
    while reach < end {
        let &(e, h) = f.ranges.get(&reach)?;
        reach = e;
        g = g.max(h);
    }
    Some(g | FINAL)
}

/// The ranges made final since the last call (their watches to drop).
pub(crate) fn take_placed() -> Vec<(u64, u64)> {
    if !ANY.load(Relaxed) {
        return Vec::new();
    }
    std::mem::take(&mut finals().placed)
}

/// The per-frame counts for the frame line, since the last.
pub(crate) fn line(frames: u64) -> String {
    let f = frames.max(1) as f64;
    let c: [f64; 8] = std::array::from_fn(|i| COUNTS[i].swap(0, Relaxed) as f64);
    if !active() {
        return "streamed chunks off".into();
    }
    let (ranges, bytes) = {
        let f = finals();
        (f.ranges.len(), f.ranges.values().zip(f.ranges.keys()).map(|((e, _), s)| e - s).sum::<u64>())
    };
    format!(
        "streamed chunks (XEL_STREAMED_EVENTS=0: off): placed {:.1} released {:.1} ended by writes {:.2}, final ranges {} ({:.0} MB), watches dropped {:.1}, uploads once {:.1}, reads avoided {:.0} ({:.1} MB), lapsed {:.1}",
        c[PLACED] / f,
        c[RELEASED] / f,
        c[ENDED_BY_WRITE] / f,
        ranges,
        bytes as f64 / 1e6,
        c[WATCHES_DROPPED] / f,
        c[UPLOADS] / f,
        c[AVOIDED] / f,
        c[AVOIDED_BYTES] / 1e6 / f,
        c[LAPSED] / f,
    )
}

// The title's side: its functions detoured, its globals read.

/// `XEL_STREAMED_EVENTS=0`: the title's chunk events are not heard.
fn wanted() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_STREAMED_EVENTS").map_or(true, |v| v.trim() != "0"))
}

/// Set once the three hooks are placed.
static HOOKED: AtomicBool = AtomicBool::new(false);

/// Whether chunk events are heard (the hooks are in).
pub(crate) fn active() -> bool {
    HOOKED.load(Relaxed)
}

/// The title's functions as they were.
static PLACE: AtomicUsize = AtomicUsize::new(0);
static RELEASE: AtomicUsize = AtomicUsize::new(0);
static RELEASE_MAP: AtomicUsize = AtomicUsize::new(0);
/// The addresses of the title's globals: window A's base, the windows'
/// size, window B's base.
static GLOBALS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];

/// Offsets in the title's exe (1.0.2.1, LarpCity's `larp-game` hooks).
const PLACE_RVA: usize = 0x50f_75c0;
const RELEASE_RVA: usize = 0x4f8_eb60;
const RELEASE_MAP_RVA: usize = 0x4f8_ea40;
const WINDOW_GLOBALS: [usize; 3] = [0x9e1_dac0, 0x9e1_dac8, 0x9e1_dad0];

/// The pager's windows as the title's globals hold them now.
fn windows() -> Windows {
    let read = |i: usize| {
        let at = GLOBALS[i].load(Relaxed);
        // SAFETY: the title's globals, eight bytes each, in its mapped
        // image (stored before any hook could run); 0 before.
        if at == 0 { 0 } else { unsafe { (at as *const u64).read_volatile() } }
    };
    Windows { cpu: read(0), size: read(1), gpu: read(2) }
}

/// The physical chunks of a resource map as the title lays it out: counts
/// of virtual and physical chunks at +0 and +1, chunks of 24 bytes
/// `{source, destination, size}` from +16, the physical ones after the
/// virtual ones; (destination, size) of each.
///
/// # Safety
/// `map` is a resource map the title passed to one of its functions,
/// alive for the call.
unsafe fn physical_chunks(map: *const u8) -> Vec<(u64, u64)> {
    if map.is_null() {
        return Vec::new();
    }
    // SAFETY: by the contract, the header and the chunks it counts.
    unsafe {
        let (virtuals, physicals) = (usize::from(map.read()), usize::from(map.add(1).read()));
        (virtuals..virtuals + physicals)
            .map(|i| {
                let chunk = map.add(16 + 24 * i).cast::<u64>();
                (chunk.add(1).read_unaligned(), chunk.add(2).read_unaligned())
            })
            .collect()
    }
}

/// `xmem_pager_writeback_ranges_if_unaliased_q(map)`: the title's own,
/// then the map's physical chunks are final.
extern "win64" fn chunks_placed(map: *const u8) -> u64 {
    // SAFETY: the function as it was, one argument.
    let original: extern "win64" fn(*const u8) -> u64 = unsafe { std::mem::transmute(PLACE.load(std::sync::atomic::Ordering::Acquire)) };
    let result = original(map);
    // SAFETY: the map the title passed, alive for this call.
    let chunks = unsafe { physical_chunks(map) };
    placed(windows(), &chunks);
    result
}

/// `xmem_stream_free_single_chunk_q(address, size, is_physical)`: a
/// physical chunk stops being final, then the title's function gives it
/// back.
extern "win64" fn chunk_released(address: u64, size: u64, is_physical: u64) -> u64 {
    // SAFETY: the function as it was, three arguments.
    let original: extern "win64" fn(u64, u64, u64) -> u64 = unsafe { std::mem::transmute(RELEASE.load(std::sync::atomic::Ordering::Acquire)) };
    // A byte, in the low byte of its register.
    if is_physical & 0xff != 0 {
        released(windows(), address, size);
    }
    original(address, size, is_physical)
}

/// `xmem_resource_map_release_q(manager, map)`: the map's physical chunks
/// that go back other than through `xmem_stream_free_single_chunk_q`
/// (under 0x801 bytes, to the tiny slab; all of a map with a page count
/// at +2) stop being final, then the title's function releases the map.
extern "win64" fn map_released(manager: u64, map: *const u8) -> u64 {
    // SAFETY: the function as it was, two arguments.
    let original: extern "win64" fn(u64, *const u8) -> u64 = unsafe { std::mem::transmute(RELEASE_MAP.load(std::sync::atomic::Ordering::Acquire)) };
    if !map.is_null() {
        // SAFETY: the map the title passed, alive for this call.
        let (whole, chunks) = unsafe { (map.add(2).cast::<u16>().read_unaligned() != 0, physical_chunks(map)) };
        let w = windows();
        for (address, size) in chunks {
            if address != 0 && (whole || size < 0x801) {
                released(w, address, size);
            }
        }
    }
    original(manager, map)
}

/// Asks for the title's chunk functions to be detoured when it is loaded
/// (before `xl_nt::run`); nothing with `XEL_STREAMED_EVENTS=0`.
pub fn install() {
    use xl_nt::detour::{HookGroup, Kind, TitleHook};
    if !wanted() {
        eprintln!("xel-linux: XEL_STREAMED_EVENTS=0: streamed chunks are watched as any memory");
        return;
    }
    let hook = |name, rva, entry, rip_relative, hook, original| TitleHook { name, rva, entry, rip_relative, kind: Kind::Detour, hook, original };
    xl_nt::detour::register(HookGroup {
        what: "streamed chunks final from placement to release",
        // The releases first: a placement heard without them would leave
        // ranges final after their release.
        hooks: vec![
            // The frame's allocation.
            hook("xmem_stream_free_single_chunk_q", RELEASE_RVA, &[0x48, 0x81, 0xec, 0x98, 0x00, 0x00, 0x00], &[], chunk_released as *const () as usize, &RELEASE),
            // Five pushes.
            hook("xmem_resource_map_release_q", RELEASE_MAP_RVA, &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53], &[], map_released as *const () as usize, &RELEASE_MAP),
            // The load of window A's base, RIP-relative (then the compare
            // with window B's, a short branch and a return).
            hook("xmem_pager_writeback_ranges_if_unaliased_q", PLACE_RVA, &[0x48, 0x8b, 0x05, 0xf9, 0x64, 0xd2, 0x04], &[3], chunks_placed as *const () as usize, &PLACE),
        ],
        before: Some(|base| {
            for (slot, rva) in GLOBALS.iter().zip(WINDOW_GLOBALS) {
                slot.store(base + rva, Relaxed);
            }
        }),
        placed: &HOOKED,
    });
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Tests that touch the final ranges run one at a time.
    pub(crate) static SERIAL: Mutex<()> = Mutex::new(());

    /// Hooks taken as placed (or not), for tests of the texture side.
    pub(crate) fn set_active(on: bool) {
        HOOKED.store(on, Relaxed);
    }

    thread_local! {
        /// Uploads once counted on this thread: a test's own (the
        /// process's count has the other tests' loads too, the mip tests'
        /// among them).
        pub(super) static UPLOADS_HERE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }

    /// Uploads once counted on this thread so far.
    pub(crate) fn uploads() -> u64 {
        UPLOADS_HERE.get()
    }

    pub(crate) fn reset() {
        let mut f = finals();
        f.ranges.clear();
        f.placed.clear();
        ANY.store(false, Relaxed);
    }

    const W: Windows = Windows { cpu: 0x10_0000_0000, size: 0x1_0000_0000, gpu: 0x20_0000_0000 };

    #[test]
    fn placed_chunks_are_final_at_both_windows_until_released() {
        let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        let a = W.cpu + 0x10_0000;
        assert_eq!(final_over(a, 0x1000), None);
        placed(W, &[(a, 0x2_0000), (0, 0x100), (a + 0x2_0000, 0x1_0000)]);
        let g = final_over(a + 0x100, 0x1000).expect("final");
        assert_eq!(g & FINAL, FINAL);
        // Adjoining chunks of one placement are one.
        assert_eq!(final_over(a, 0x3_0000), Some(g));
        assert_eq!(final_over(a, 0x3_0001), None, "past the last chunk");
        let b = W.bound(a);
        assert_eq!(b, W.gpu + 0x10_0000);
        assert_eq!(final_over(b + 0x2_8000, 0x100), Some(g), "at the GPU's address too");
        let mut p = take_placed();
        p.sort();
        assert_eq!(p, [(a, a + 0x2_0000), (a + 0x2_0000, a + 0x3_0000), (b, b + 0x2_0000), (b + 0x2_0000, b + 0x3_0000)]);
        assert!(take_placed().is_empty());
        // Placed again over part of it: a new generation there.
        placed(W, &[(a + 0x2_0000, 0x1_0000)]);
        let h = final_over(a + 0x2_0000, 0x100).expect("final");
        assert!(h > g);
        assert_eq!(final_over(a, 0x100), Some(g), "the rest keeps its generation");
        assert_eq!(final_over(a, 0x3_0000), Some(h), "over both: the latest");
        // Released: not final at either address; the rest stays.
        released(W, a, 0x2_0000);
        assert_eq!(final_over(a + 0x1000, 0x100), None);
        assert_eq!(final_over(b + 0x1000, 0x100), None);
        assert_eq!(final_over(a, 0x3_0000), None);
        assert_eq!(final_over(a + 0x2_0000, 0x1_0000), Some(h));
        // A write of ours into part of it ends that part only.
        assert!(written(a + 0x2_4000, 0x10));
        assert_eq!(final_over(a + 0x2_0000, 0x4000), Some(h));
        assert_eq!(final_over(a + 0x2_0000, 0x4011), None);
        assert_eq!(final_over(a + 0x2_4010, 0x100), Some(h));
        assert!(!written(a + 0x9_0000, 0x10), "nothing final there");
        reset();
    }

    #[test]
    fn carving_cuts_ranges_over_both_ends() {
        let mut r = BTreeMap::new();
        r.insert(0x1000, (0x3000, 1));
        r.insert(0x3000, (0x5000, 2));
        r.insert(0x8000, (0x9000, 3));
        assert!(carve(&mut r, 0x2000, 0x4000));
        assert_eq!(r.into_iter().collect::<Vec<_>>(), [(0x1000, (0x2000, 1)), (0x4000, (0x5000, 2)), (0x8000, (0x9000, 3))]);
        let mut r = BTreeMap::new();
        r.insert(0x1000, (0x9000, 1));
        assert!(carve(&mut r, 0x2000, 0x3000));
        assert_eq!(r.into_iter().collect::<Vec<_>>(), [(0x1000, (0x2000, 1)), (0x3000, (0x9000, 1))]);
        let mut r: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
        assert!(!carve(&mut r, 0x2000, 0x3000));
    }

    /// The map's physical chunks are read as the title lays them out: the
    /// virtual ones skipped.
    #[test]
    fn a_maps_physical_chunks_are_read_after_its_virtual_ones() {
        let mut map = [0u8; 16 + 24 * 3];
        map[0] = 1;
        map[1] = 2;
        for (i, (dst, size)) in [(0x111u64, 0x10u64), (0x2000, 0x800), (0x4000, 0x1_0000)].into_iter().enumerate() {
            let at = 16 + 24 * i;
            map[at..at + 8].copy_from_slice(&0xdeadu64.to_le_bytes());
            map[at + 8..at + 16].copy_from_slice(&dst.to_le_bytes());
            map[at + 16..at + 24].copy_from_slice(&size.to_le_bytes());
        }
        // SAFETY: a map laid out as the title's.
        assert_eq!(unsafe { physical_chunks(map.as_ptr()) }, [(0x2000, 0x800), (0x4000, 0x1_0000)]);
    }

    /// The three hooks, placed over functions of ours with the title's
    /// entries: each calls the function as it was, and the placement and
    /// releases are heard.
    #[test]
    fn the_hooks_hear_the_title_and_call_its_functions() {
        let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        reset();
        // An "image": the three functions at their offsets' low 16 bits
        // apart, the window globals after them.
        let len = 0x1_0000usize;
        // A fresh private mapping, with room near it for the detours' block.
        let image = xl_nt::detour::test_image(len);
        let (place, release, release_map, globals) = (0x1000usize, 0x2000usize, 0x3000usize, 0x8000usize);
        let put = |at: usize, code: &[u8]| {
            // SAFETY: our mapping.
            unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), (image + at) as *mut u8, code.len()) }
        };
        // place: mov rax, [rip+globals-...] ; mov eax, 7 ; ret (its entry's displacement aims at window A's base).
        let mut p = vec![0x48, 0x8b, 0x05];
        p.extend(((globals as i64 - (place as i64 + 7)) as i32).to_le_bytes());
        p.extend([0xb8, 7, 0, 0, 0, 0xc3]);
        put(place, &p);
        // release: sub rsp, 98h ; lea rax, [rcx+rdx] ; add rsp, 98h ; ret
        put(release, &[0x48, 0x81, 0xec, 0x98, 0, 0, 0, 0x48, 0x8d, 0x04, 0x11, 0x48, 0x81, 0xc4, 0x98, 0, 0, 0, 0xc3]);
        // release_map: five pushes ; mov rax, rdx ; five pops ; ret
        put(release_map, &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x89, 0xd0, 0x5b, 0x5f, 0x5e, 0x41, 0x5e, 0x41, 0x5f, 0xc3]);
        let g = image + globals;
        // SAFETY: our mapping.
        unsafe {
            *(g as *mut u64) = W.cpu;
            *((g + 8) as *mut u64) = W.size;
            *((g + 16) as *mut u64) = W.gpu;
        }
        static T_HOOKED: AtomicBool = AtomicBool::new(false);
        // The hooks read the statics of this module: point them at ours.
        let entry_place: &'static [u8] = Box::leak(p[..7].to_vec().into_boxed_slice());
        let group = xl_nt::detour::HookGroup {
            what: "test",
            hooks: vec![
                xl_nt::detour::TitleHook { name: "release", rva: release, entry: &[0x48, 0x81, 0xec, 0x98, 0x00, 0x00, 0x00], rip_relative: &[], kind: xl_nt::detour::Kind::Detour, hook: chunk_released as *const () as usize, original: &RELEASE },
                xl_nt::detour::TitleHook { name: "release_map", rva: release_map, entry: &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53], rip_relative: &[], kind: xl_nt::detour::Kind::Detour, hook: map_released as *const () as usize, original: &RELEASE_MAP },
                xl_nt::detour::TitleHook { name: "place", rva: place, entry: entry_place, rip_relative: &[3], kind: xl_nt::detour::Kind::Detour, hook: chunks_placed as *const () as usize, original: &PLACE },
            ],
            before: Some(|_| {}),
            placed: &T_HOOKED,
        };
        // SAFETY: our image, nothing runs in it.
        assert_eq!(unsafe { xl_nt::detour::place_group(image, len, &group) }, xl_nt::detour::Placed::All);
        for (i, at) in [g, g + 8, g + 16].into_iter().enumerate() {
            GLOBALS[i].store(at, Relaxed);
        }
        let a = W.cpu + 0x40_0000;
        let mut map = [0u8; 16 + 24 * 2];
        map[1] = 2;
        map[16 + 8..16 + 16].copy_from_slice(&a.to_le_bytes());
        map[16 + 16..16 + 24].copy_from_slice(&0x1_0000u64.to_le_bytes());
        map[40 + 8..40 + 16].copy_from_slice(&(a + 0x2_0000).to_le_bytes());
        map[40 + 16..40 + 24].copy_from_slice(&0x800u64.to_le_bytes());
        type Place = unsafe extern "win64" fn(*const u8) -> u64;
        type Release = unsafe extern "win64" fn(u64, u64, u64) -> u64;
        type ReleaseMap = unsafe extern "win64" fn(u64, *const u8) -> u64;
        // SAFETY: the "functions" above, through their hooks.
        unsafe {
            assert_eq!(std::mem::transmute::<usize, Place>(image + place)(map.as_ptr()), 7, "the title's result");
            let made = final_over(a, 0x1_0000).expect("placed");
            assert_eq!(final_over(W.bound(a) + 0x100, 0x100), Some(made));
            assert_eq!(final_over(a + 0x2_0000, 0x800), Some(made));
            // Not physical: nothing ends.
            assert_eq!(std::mem::transmute::<usize, Release>(image + release)(a, 0x1_0000, 0x100), a + 0x1_0000);
            assert_eq!(final_over(a, 0x1_0000), Some(made));
            assert_eq!(std::mem::transmute::<usize, Release>(image + release)(a, 0x1_0000, 1), a + 0x1_0000);
            assert_eq!(final_over(a, 0x100), None);
            assert_eq!(final_over(a + 0x2_0000, 0x800), Some(made));
            // The map: its tiny chunk goes.
            assert_eq!(std::mem::transmute::<usize, ReleaseMap>(image + release_map)(5, map.as_ptr()), map.as_ptr() as u64);
            assert_eq!(final_over(a + 0x2_0000, 0x800), None);
        }
        for s in &GLOBALS {
            s.store(0, Relaxed);
        }
        reset();
    }
}
