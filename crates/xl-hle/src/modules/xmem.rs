//! `xmem.dll`: console memory on the shared title space (`xl_nt::um`).
//! Everything the title gets is reachable by the GPU at the same address;
//! memory types and bandwidth classes change nothing, the address
//! constraints (alignment, 2 MiB pages, address bits) are honoured.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::sync::atomic::{AtomicUsize, Ordering};

use xl_nt::um;

use crate::{HleModule, hle_export};

const MIB: usize = 1 << 20;
const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
const MEM_RESERVE_PLACEHOLDER: u32 = 0x4_0000;
/// Console additions to the allocation type: 2 MiB pages, and with the
/// next bit 64 KiB pages (reservations for physical pages).
const PAGES_2M: u32 = 0x2000_0000;
const PAGES_64K_BIT: u32 = 0x40_0000;
const PAGES_64K: u32 = PAGES_2M | PAGES_64K_BIT;
/// XMem flags: memory both processors reach (all of ours), 32-bit.
const GRAPHICS: u64 = 3;
const ADDRESS_32BIT: u64 = 4;

/// Standard memory the title handed to the system.
static TRANSFERRED: AtomicUsize = AtomicUsize::new(0);

/// The addresses XMem `flags` allow: below 4 GiB for 32-bit memory, else
/// from 4 GiB up to 40 bits (or the field at bit 12: 47 minus it), capped
/// by the shared space.
fn address_range(flags: u64) -> (usize, usize) {
    let bits = match (flags & ADDRESS_32BIT, flags >> 12 & 7) {
        (0, 0) => 40,
        (0, field) => 47 - field as u32,
        _ => return (um::SPACE.0, 1 << 32),
    };
    (um::HIGH, ((1usize << bits) - 1).min(um::SPACE.1))
}

/// The title's reservations (`XEL_XMEM_PACK`, default on) above 4 GiB placed after
/// the highest one made so far (as a bottom-up allocator would), not in
/// the first hole from 4 GiB: its heaps stay within 4 GiB of each other.
/// The title keeps 32-bit offsets from its game heap's base (0xd80400000
/// in run 1544) to objects it allocates; one allocated in a heap placed
/// below that base (0x124700000, in a hole under the image) gives a wrong
/// pointer (crash at +0x2b985e4). On by default: Windows places them
/// bottom-up too (LarpCity, larpcity/larp, keeps them together the same
/// way). `XEL_XMEM_PACK=0`: first fit, as before.
fn xmem_pack() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("XEL_XMEM_PACK").is_ok_and(|v| v.trim() == "0"))
}

/// The end of the highest reservation above 4 GiB made ([`xmem_pack`]).
static PACK_FLOOR: AtomicUsize = AtomicUsize::new(0);

/// Where a reservation in `[lo, hi)` is looked for with [`xmem_pack`]:
/// from the highest end so far, when that is inside the range.
fn packed_lo(lo: usize, hi: usize, floor: usize) -> usize {
    if lo >= um::HIGH && floor > lo && floor < hi { floor } else { lo }
}

pub extern "win64" fn XMemVirtualAlloc(base: usize, size: usize, kind: u32, flags: u64, protect: u32) -> usize {
    if size == 0 {
        xl_nt::teb::set_last_error(87);
        return 0;
    }
    let physical = kind & PAGES_64K == PAGES_64K && kind & MEM_COMMIT == 0;
    let placeholder = kind & MEM_RESERVE_PLACEHOLDER != 0 || physical;
    if kind & MEM_REPLACE_PLACEHOLDER != 0 {
        // Part of a placeholder the title split: it stays one.
        return base;
    }
    let protect = match protect & 0x1ff {
        0 => 1,
        p => p,
    };
    if base == 0 || kind & MEM_RESERVE != 0 {
        let (lo, hi) = address_range(flags);
        let align = if kind & PAGES_64K == PAGES_2M { 2 * MIB } else { 0 };
        let what = if placeholder { um::Kind::Physical } else { um::Kind::Private };
        let packed = if base == 0 && xmem_pack() { packed_lo(lo, hi, PACK_FLOOR.load(Ordering::Relaxed)) } else { lo };
        let found = if packed != lo { um::reserve(0, size, align, packed, hi, protect, what) } else { None };
        let Some(at) = found.or_else(|| um::reserve(base, size, align, lo, hi, protect, what)) else {
            tracing::warn!(size, kind = format_args!("{kind:#x}"), flags = format_args!("{flags:#x}"), "XMemVirtualAlloc refused");
            xl_nt::teb::set_last_error(8);
            return 0;
        };
        um::note_origin(at, size, "XMemVirtualAlloc", flags, protect);
        if at >= um::HIGH && at < hi {
            PACK_FLOOR.fetch_max((at + size).next_multiple_of(um::GRANULE), Ordering::Relaxed);
        }
        let at = if base != 0 { base } else { at };
        if kind & MEM_COMMIT != 0 && !placeholder && !um::commit(at, size, protect) {
            um::release(at & !(um::GRANULE - 1));
            xl_nt::teb::set_last_error(8);
            return 0;
        }
        return at;
    }
    if !um::commit(base, size, protect) {
        xl_nt::teb::set_last_error(487);
        return 0;
    }
    base
}

#[repr(C)]
pub struct BasicInformation {
    host: xl_nt::k32::heap::MemoryBasicInformation,
    flags: u64,
    tag_code: u32,
    tag: [u8; 4],
}

pub extern "win64" fn XMemVirtualQuery(_process: usize, address: usize, out: *mut BasicInformation) -> u32 {
    if out.is_null() {
        return 0;
    }
    // SAFETY: the title passes room for the whole structure.
    unsafe {
        let host = &raw mut (*out).host;
        if xl_nt::k32::heap::VirtualQuery(address, host, size_of::<xl_nt::k32::heap::MemoryBasicInformation>()) == 0 {
            return 0;
        }
        (*out).flags = if (*host).State == MEM_COMMIT { GRAPHICS } else { 0 };
        (*out).tag_code = 0;
        (*out).tag = [0; 4];
    }
    1
}

// --- The general allocator -------------------------------------------------------------

// `XMemAlloc` attributes: alignment as log2 (5 bits at 24), then the
// memory type; bit 33: a 32-bit address.
const ALIGNMENT_SHIFT: u64 = 24;
const ALLOC_32BIT: u64 = 1 << 33;
/// Our block header below the pointer handed out: size (or `WHOLE`) and
/// alignment.
const HEADER: usize = 2 * size_of::<usize>();
const WHOLE: usize = usize::MAX;

type AllocRoutine = extern "win64" fn(usize, u64) -> usize;
type FreeRoutine = extern "win64" fn(usize, u64);

/// The routines the title exports as `__XMemAllocationHooks__`, which
/// `XMemAlloc`/`XMemFree` call (the `…Default` exports do not).
fn hooks() -> [usize; 2] {
    static AT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let at = match AT.get() {
        Some(&at) => at,
        None => match xl_nt::image::main_image() {
            Some(img) => *AT.get_or_init(|| {
                // SAFETY: a mapped image and a NUL-terminated name.
                let at = unsafe { xl_nt::k32::process::GetProcAddress(img.base, c"__XMemAllocationHooks__".as_ptr().cast()) };
                tracing::info!(found = at != 0, "xmem allocation hooks");
                at
            }),
            None => 0,
        },
    };
    if at == 0 {
        return [0; 2];
    }
    // SAFETY: the export is two routine pointers.
    unsafe { (at as *const [usize; 2]).read() }
}

pub extern "win64" fn XMemAlloc(size: usize, attributes: u64) -> usize {
    match hooks()[0] {
        0 => XMemAllocDefault(size, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let alloc: AllocRoutine = unsafe { std::mem::transmute(hook) };
            alloc(size, attributes)
        }
    }
}

pub extern "win64" fn XMemFree(address: usize, attributes: u64) {
    match hooks()[1] {
        0 => XMemFreeDefault(address, attributes),
        hook => {
            // SAFETY: the title's own routine of this type.
            let free: FreeRoutine = unsafe { std::mem::transmute(hook) };
            free(address, attributes)
        }
    }
}

fn alignment(attributes: u64) -> usize {
    1usize << (attributes >> ALIGNMENT_SHIFT & 0x1f).max(4)
}

/// A block's header size word with this bit: a slab block of the shared
/// space ([`slab_alloc`]), its class size in the other bits.
const SLAB: usize = 1 << 62;
/// Bytes reserved at a time for one size class's slab.
const SLAB_CHUNK: usize = 4 << 20;

/// Free blocks by class (`1 << k` bytes), and the rest of each class's
/// current chunk.
static SLABS: std::sync::Mutex<Vec<(Vec<usize>, usize, usize)>> = std::sync::Mutex::new(Vec::new());

/// Small allocations come from the host's heap (outside the shared space)
/// only with `XEL_XMEM_SMALL_HOST=1`: the GPU cannot reach them there, and
/// the title hands some to the GPU (the ray-tracing builder's build
/// records: the header init read zeros, no structure ever reset).
fn small_on_host() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_XMEM_SMALL_HOST").is_ok_and(|v| v == "1"))
}

/// A block of `class` bytes (a power of two, at most [`SLAB_CHUNK`]) in
/// the shared space, aligned to `class`; 0 when the space is out.
fn slab_alloc(class: usize) -> usize {
    let k = class.trailing_zeros() as usize;
    let mut slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
    if slabs.len() <= k {
        slabs.resize_with(k + 1, || (Vec::new(), 0, 0));
    }
    let (free, next, end) = &mut slabs[k];
    if let Some(block) = free.pop() {
        return block;
    }
    if *next + class > *end || *next == 0 {
        let at = XMemVirtualAlloc(0, SLAB_CHUNK, MEM_RESERVE | MEM_COMMIT, GRAPHICS, 4);
        if at == 0 {
            return 0;
        }
        (*next, *end) = (at, at + SLAB_CHUNK);
    }
    let block = *next;
    *next += class;
    block
}

fn slab_free(block: usize, class: usize) {
    let k = class.trailing_zeros() as usize;
    let mut slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((free, _, _)) = slabs.get_mut(k) {
        free.push(block);
    }
}

/// The system allocator: blocks of 64 KiB and up get their own
/// reservation in the shared space, smaller ones a block of a size class's
/// slab there (as on the console, everything the title gets is reachable
/// by the GPU at its address).
pub extern "win64" fn XMemAllocDefault(size: usize, attributes: u64) -> usize {
    let align = alignment(attributes);
    if attributes & ALLOC_32BIT != 0 {
        return XMemVirtualAlloc(0, size, MEM_RESERVE | MEM_COMMIT, GRAPHICS | ADDRESS_32BIT, 4);
    }
    let Some(total) = size.checked_add(align) else { return 0 };
    if size >= um::GRANULE && align <= um::GRANULE {
        let at = XMemVirtualAlloc(0, total, MEM_RESERVE | MEM_COMMIT, GRAPHICS, 4);
        if at == 0 {
            return 0;
        }
        let user = at + align;
        // SAFETY: the header fits in the alignment gap of our block.
        unsafe { ((user - HEADER) as *mut [usize; 2]).write([WHOLE, align]) };
        return user;
    }
    if !small_on_host() && total <= SLAB_CHUNK {
        let class = total.next_power_of_two().max(32);
        let block = slab_alloc(class);
        if block == 0 {
            return 0;
        }
        let user = block + align;
        // SAFETY: the header fits in the alignment gap of the block, which
        // holds `total` bytes from `block`.
        unsafe { ((user - HEADER) as *mut [usize; 2]).write([SLAB | class, align]) };
        return user;
    }
    let Ok(layout) = Layout::from_size_align(total, align) else { return 0 };
    // SAFETY: a non-zero layout.
    let block = unsafe { std::alloc::alloc(layout) } as usize;
    if block == 0 {
        return 0;
    }
    let user = block + align;
    // SAFETY: as above.
    unsafe { ((user - HEADER) as *mut [usize; 2]).write([total, align]) };
    user
}

pub extern "win64" fn XMemFreeDefault(address: usize, attributes: u64) {
    if address == 0 {
        return;
    }
    if attributes & ALLOC_32BIT != 0 {
        um::release(address);
        return;
    }
    // SAFETY: a block from `XMemAllocDefault` with these attributes.
    unsafe {
        let [size, align] = ((address - HEADER) as *const [usize; 2]).read();
        if size == WHOLE {
            um::release(address - align);
        } else if size & SLAB != 0 {
            slab_free(address - align, size & !SLAB);
        } else {
            std::alloc::dealloc((address - align) as *mut u8, Layout::from_size_align_unchecked(size, align));
        }
    }
}

/// A retail console has no tools memory.
pub extern "win64" fn XMemIsToolsMemAvailable() -> u32 {
    0
}

// --- Physical pages ---------------------------------------------------------------------

/// Page numbers the title sees are 4 KiB frame numbers, offset so that
/// none is zero.
const FRAMES: usize = um::GRANULE >> 12;
const FIRST: usize = 0x10_0000;

fn number_of(page: u32) -> usize {
    FIRST + page as usize * FRAMES
}

fn page_of(number: usize) -> Option<u32> {
    (number >= FIRST && (number - FIRST).is_multiple_of(FRAMES)).then(|| ((number - FIRST) / FRAMES) as u32)
}

/// Logs the page calls now and then: calls and pages, per kind.
fn count_call(what: &'static str, pages: usize) {
    use std::sync::atomic::AtomicU64;
    static N: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    let i = match what {
        "XMemAllocatePhysicalPages" => 0,
        "XMemFreePhysicalPages" => 2,
        _ => 4,
    };
    let calls = N[i].fetch_add(1, Ordering::Relaxed) + 1;
    let total = N[i + 1].fetch_add(pages as u64, Ordering::Relaxed) + pages as u64;
    if calls.is_power_of_two() {
        tracing::info!(what, calls, pages = total, "xmem: physical page calls");
    }
}

pub extern "win64" fn XMemAllocatePhysicalPages(flags: u64, count: *mut usize, pages: *mut usize) -> u32 {
    if count.is_null() || pages.is_null() {
        return 0;
    }
    // SAFETY: the title's in/out count.
    let n = unsafe { *count };
    count_call("XMemAllocatePhysicalPages", n);
    let Some(got) = um::alloc_physical(n) else {
        tracing::warn!(mb = n * um::GRANULE >> 20, flags = format_args!("{flags:#x}"), "XMemAllocatePhysicalPages refused");
        // SAFETY: as above.
        unsafe { *count = 0 };
        return 0;
    };
    for (i, p) in got.into_iter().enumerate() {
        // SAFETY: the title's array of `n`.
        unsafe { *pages.add(i) = number_of(p) };
    }
    1
}

pub extern "win64" fn XMemFreePhysicalPages(n: usize, pages: *const usize) -> u32 {
    count_call("XMemFreePhysicalPages", n);
    if pages.is_null() {
        return 0;
    }
    // SAFETY: the title's array of `n`.
    let numbers = unsafe { std::slice::from_raw_parts(pages, n) };
    let Some(list) = numbers.iter().map(|&x| page_of(x)).collect::<Option<Vec<_>>>() else { return 0 };
    um::free_physical(&list);
    1
}

/// Maps `n` pages at `address` (a reservation for 64 KiB pages); no page
/// list unmaps.
pub extern "win64" fn XMemMapPhysicalPages(address: usize, n: usize, pages: *const usize) -> usize {
    count_call("XMemMapPhysicalPages", n);
    if address % um::GRANULE != 0 || n == 0 {
        return 0;
    }
    let list: Option<Vec<Option<u32>>> = if pages.is_null() {
        Some(vec![None; n])
    } else {
        // SAFETY: the title's array of `n`.
        unsafe { std::slice::from_raw_parts(pages, n) }.iter().map(|&x| page_of(x).map(Some)).collect()
    };
    let Some(list) = list else {
        tracing::warn!("XMemMapPhysicalPages: unknown page");
        return 0;
    };
    if um::map_physical(address, &list, 4) { address } else { 0 }
}

pub extern "win64" fn XMemMapPhysicalPagesScatter(addresses: *const usize, n: usize, pages: *const usize) -> u32 {
    if addresses.is_null() {
        return 0;
    }
    let mut i = 0;
    while i < n {
        // SAFETY: the title's arrays of `n`.
        let (at, page) = unsafe { (*addresses.add(i), if pages.is_null() { 0 } else { *pages.add(i) }) };
        // Consecutive addresses with pages (or without) go in one call.
        let mut j = i + 1;
        // SAFETY: as above.
        while j < n
            && unsafe { *addresses.add(j) } == at + (j - i) * um::GRANULE
            && (pages.is_null() || (page != 0) == (unsafe { *pages.add(j) } != 0))
        {
            j += 1;
        }
        // SAFETY: as above.
        let list = if pages.is_null() || page == 0 { std::ptr::null() } else { unsafe { pages.add(i) } };
        if XMemMapPhysicalPages(at, j - i, list) == 0 {
            return 0;
        }
        i = j;
    }
    1
}

/// The page moves of a queue's `CopyPageMappings`: `(to, from, len)`
/// ranges, `from` 0 to unmap; later ranges see the earlier ones' result.
pub(crate) fn plan_aliases(ranges: &[(u64, u64, u64)]) -> Box<dyn FnOnce() -> bool + Send> {
    let mut given: std::collections::HashMap<usize, Option<u32>> = std::collections::HashMap::new();
    let mut plan = Vec::new();
    let mut ok = true;
    for &(to, from, len) in ranges {
        if to as usize % um::GRANULE != 0 || from as usize % um::GRANULE != 0 {
            tracing::warn!("a page-mapping copy of not whole pages");
            return Box::new(|| false);
        }
        for k in (0..len as usize).step_by(um::GRANULE) {
            let t = to as usize + k;
            let page = if from == 0 {
                None
            } else {
                let f = from as usize + k;
                given.get(&f).copied().unwrap_or_else(|| um::page_at(f))
            };
            ok &= from == 0 || page.is_some();
            given.insert(t, page);
            plan.push((t, page));
        }
    }
    Box::new(move || plan.iter().fold(ok, |ok, &(t, p)| um::map_physical(t, &[p], 4) && ok))
}

/// Whether every page of a destination list (`offset` into the first,
/// `len` bytes) is a page the title has.
pub(crate) fn pages_known(pages: &[usize], offset: usize, len: usize) -> bool {
    let n = (offset + len).div_ceil(um::GRANULE);
    pages.len() >= n && pages[..n].iter().all(|&p| page_of(p).is_some_and(|p| um::page_ptr(p).is_some()))
}

/// Writes `data` into physical pages, `offset` into the first.
pub(crate) fn write_physical(pages: &[usize], offset: usize, data: &[u8]) -> bool {
    let mut at = 0;
    while at < data.len() {
        let pos = offset + at;
        let Some(page) = pages.get(pos / um::GRANULE).and_then(|&p| page_of(p)) else { return false };
        let Some(ptr) = um::page_ptr(page) else { return false };
        let within = pos % um::GRANULE;
        let n = (um::GRANULE - within).min(data.len() - at);
        // SAFETY: our view of the page holds `GRANULE` bytes.
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().add(at), ptr.add(within), n) };
        at += n;
    }
    true
}

/// Diagnostics of the stream trace: where the pages are shown (unknown
/// here: nothing is tracked) and mapping costs (none).
pub(crate) fn pages_shown(_pages: &[usize], _offset: usize, _len: usize) -> Vec<(usize, usize)> {
    Vec::new()
}

pub(crate) fn map_costs() -> Option<String> {
    None
}

// --- Statistics ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Default)]
pub struct WorkingSet {
    pub title_limit: usize,
    pub title_used: usize,
    pub tools_limit: usize,
    pub tools_used: usize,
    pub stack_used: u32,
    pub physical_pages: u32,
    pub gpu_optimal_limit: usize,
    pub gpu_optimal_used: usize,
    pub tools_gpu_optimal_limit: usize,
    pub tools_gpu_optimal_used: usize,
    pub kernel_pool_used: u32,
    pub kernel_pool_limit: u32,
}

pub extern "win64" fn XMemGetWorkingSetStatistics(_which: u32, out: *mut WorkingSet) -> u32 {
    if out.is_null() {
        return 0;
    }
    let (gpu_optimal, standard) = crate::gpu::console::current().title_memory();
    let stats = WorkingSet {
        title_limit: gpu_optimal + standard - TRANSFERRED.load(Ordering::Relaxed),
        // The title's own memory: what the pool backs.
        title_used: um::pool_used(),
        gpu_optimal_limit: gpu_optimal,
        ..Default::default()
    };
    // SAFETY: checked non-null.
    unsafe { out.write(stats) };
    1
}

/// Hands title memory (standard, in 2 MiB pages) to the system.
pub extern "win64" fn XMemTransferMemory(kind: u32, size: usize) -> u32 {
    if size == 0 {
        return 1;
    }
    let Some(size) = size.checked_next_multiple_of(2 * MIB) else { return 0 };
    let standard = crate::gpu::console::current().title_memory().1;
    let moved = kind == 0
        && TRANSFERRED
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |t| t.checked_add(size).filter(|&t| t <= standard))
            .is_ok();
    moved.into()
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "xmem",
        dlls: &["xmem.dll"],
        exports: vec![
            hle_export!(XMemAlloc),
            hle_export!(XMemFree),
            hle_export!(XMemAllocDefault),
            hle_export!(XMemFreeDefault),
            hle_export!(XMemVirtualAlloc),
            hle_export!(XMemVirtualQuery),
            hle_export!(XMemIsToolsMemAvailable),
            hle_export!(XMemAllocatePhysicalPages),
            hle_export!(XMemFreePhysicalPages),
            hle_export!(XMemMapPhysicalPages),
            hle_export!(XMemMapPhysicalPagesScatter),
            hle_export!(XMemGetWorkingSetStatistics),
            hle_export!(XMemTransferMemory),
        ],
    }
}

#[cfg(test)]
mod tests {
    /// `XEL_XMEM_PACK=1` looks from the highest end so far, only above
    /// 4 GiB and only inside the range asked for.
    #[test]
    fn packed_reservations_go_after_the_highest_one() {
        use super::{packed_lo, um};
        let hi = 1usize << 40;
        assert_eq!(packed_lo(um::HIGH, hi, 0), um::HIGH, "nothing yet");
        assert_eq!(packed_lo(um::HIGH, hi, 0xe52f0_0000), 0xe52f0_0000, "after the game heaps");
        assert_eq!(packed_lo(um::SPACE.0, 1 << 32, 0xe52f0_0000), um::SPACE.0, "32-bit memory as before");
        assert_eq!(packed_lo(um::HIGH, 0x1_0000_0000_0, hi), um::HIGH, "past the range: as before");
    }

    use super::*;

    #[test]
    fn physical_pages_map_at_two_addresses() {
        let mut n = 2usize;
        let mut pages = [0usize; 2];
        assert_eq!(XMemAllocatePhysicalPages(0, &mut n, pages.as_mut_ptr()), 1);
        let a = XMemVirtualAlloc(0, 2 * um::GRANULE, MEM_RESERVE | PAGES_64K, GRAPHICS, 4);
        let b = XMemVirtualAlloc(0, um::GRANULE, MEM_RESERVE | PAGES_64K, GRAPHICS, 4);
        assert!(a >= um::HIGH && b >= um::HIGH);
        assert_eq!(XMemMapPhysicalPages(a, 2, pages.as_ptr()), a);
        let addrs = [b];
        assert_eq!(XMemMapPhysicalPagesScatter(addrs.as_ptr(), 1, pages[1..].as_ptr()), 1);
        // SAFETY: mapped above.
        unsafe {
            *((a + um::GRANULE) as *mut u32) = 5;
            assert_eq!(*(b as *const u32), 5);
        }
        assert_eq!(XMemMapPhysicalPages(b, 1, std::ptr::null()), b);
        assert_eq!(XMemFreePhysicalPages(2, pages.as_ptr()), 1);
    }

    #[test]
    fn default_allocator_honours_alignment_and_32_bits() {
        for (size, log2) in [(100, 4), (100, 12), (1 << 20, 8), (3 << 16, 16)] {
            let attrs = (log2 as u64) << ALIGNMENT_SHIFT;
            let p = XMemAllocDefault(size, attrs);
            assert!(p != 0 && p % (1 << log2) == 0, "{size} {log2}");
            // SAFETY: the block holds `size` bytes.
            unsafe { std::ptr::write_bytes(p as *mut u8, 1, size) };
            assert!(um::page_at(p).is_some(), "blocks of any size are GPU memory: {size}");
            XMemFreeDefault(p, attrs);
        }
        let p = XMemAllocDefault(4096, ALLOC_32BIT);
        assert!(p != 0 && p < 1 << 32);
        XMemFreeDefault(p, ALLOC_32BIT);
    }

    #[test]
    fn small_blocks_share_slabs_and_come_back() {
        let attrs = 4u64 << ALIGNMENT_SHIFT;
        let blocks: Vec<usize> = (0..64).map(|i| XMemAllocDefault(24 + i, attrs)).collect();
        // Each holds its bytes without touching another's.
        let mut spans: Vec<(usize, usize)> = blocks.iter().enumerate().map(|(i, &p)| (p, p + 24 + i)).collect();
        spans.sort_unstable();
        for w in spans.windows(2) {
            assert!(w[0].1 <= w[1].0, "{:#x?} {:#x?}", w[0], w[1]);
        }
        for &p in &blocks {
            assert!(p % 16 == 0 && (um::SPACE.0..um::SPACE.1).contains(&p));
        }
        let last = *blocks.last().unwrap();
        XMemFreeDefault(last, attrs);
        assert_eq!(XMemAllocDefault(24 + 63, attrs), last, "a freed block is given out again");
        for &p in &blocks {
            XMemFreeDefault(p, attrs);
        }
    }

    #[test]
    fn address_bits_cap_reservations() {
        assert_eq!(address_range(ADDRESS_32BIT), (um::SPACE.0, 1 << 32));
        assert_eq!(address_range(0).0, um::HIGH);
        assert_eq!(address_range(5 << 12).1, um::SPACE.1);
    }
}
