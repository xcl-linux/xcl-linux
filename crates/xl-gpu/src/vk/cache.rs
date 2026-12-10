//! Card copies of title buffers (`XEL_VK_CARD=1`). Title memory is the
//! PC's memory, imported into the space as dma-bufs: shaders read it over
//! the bus, at 24 GB/s against 400 from the card's own memory
//! (`reads_from_title_memory_against_the_card`; VIctoria keeps card copies
//! of title buffers, `shadow.rs`, with a driver of its own that NVIDIA has
//! no counterpart of). Here a 64 KiB page of the space that only buffers
//! shaders cannot write lie on is bound to a page of the card's memory
//! instead, at the same GPU address: descriptors, root addresses and raw
//! pointers stay as they are.
//!
//! The PC's page stays the truth; the card's is a copy shaders read:
//! - **filled** from the PC's page before it is bound (a whole page, after
//!   all work submitted before; its watch starts first, so no write is
//!   lost between);
//! - **CPU writes** are found by the kernel's write tracking (an eager
//!   watch over the page, scanned before every submission) and copied up at
//!   the start of the submission;
//! - **GPU writes** of the replay (memory copies, value writes, texture
//!   to buffer copies) into a copied page are done to the PC's page too
//!   ([`gpu_writes`]);
//! - **shader writes** never reach a copy: pages of buffers that allow
//!   unordered access, and any page an unordered view or root view was
//!   seen over, are left to the PC's memory for good ([`unordered_seen`]).
//!   A copied page found so is written back to the PC's page at the end of
//!   the submission that might write it, then given up;
//! - a page the title maps at another address too (writes there are not
//!   seen here), unmaps, or maps anew is given up (`vk_memory::listen`).
//!
//! `XEL_VK_CARD_MB` (6144) caps the card memory used.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};

use xl_nt::um::{self, GRANULE, SPACE};
use xl_vk::Gpu;
use xl_vk::ash::vk;

use crate::dirty::Watch;

/// D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.
pub(crate) const UNORDERED: u32 = 0x4;
const G: u64 = GRANULE as u64;
/// Card memory is allocated in blocks of this many bytes.
const BLOCK: u64 = 256 << 20;
/// Pages filled at most per submission (the rest wait for the next).
const FILLS: usize = 4096;
/// Frames a page of card memory given up waits before it is used again
/// (work in flight may still read it).
const REUSE_AFTER: u64 = 4;

pub(crate) fn on() -> bool {
    card_on() || crate::heapfeed::on()
}

/// `XEL_VK_CARD=1`: every title buffer that may be; else only the
/// graphics heap's with `XEL_HEAP_FEED=1` (`crate::heapfeed`).
fn card_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    FORCED.load(Relaxed) || *ON.get_or_init(|| std::env::var("XEL_VK_CARD").is_ok_and(|v| v == "1"))
}

/// Whether a buffer is followed here, and whether it may be copied: not
/// written by shaders; upload heaps the CPU writes each frame and readback
/// ones it reads are left in its memory, but for the graphics heap's with
/// `XEL_HEAP_FEED=1` (CPU writes are tracked and copied up as anywhere).
fn kind_of(va: u64, size: u64, flags: u32, heap_kind: u32) -> Option<bool> {
    let heap = crate::heapfeed::on() && crate::heapfeed::in_heap(va, size);
    if !heap && !card_on() {
        return None;
    }
    Some(flags & UNORDERED == 0 && (heap || (heap_kind != 2 && heap_kind != 3)))
}

/// Tests turn copies on without the environment.
static FORCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(test)]
pub(crate) fn force_on() {
    FORCED.store(true, Relaxed);
}

/// Whether the page at `va` has a card copy now (tests).
#[cfg(test)]
pub(crate) fn copied(va: u64) -> bool {
    with(|s| s.pages.get(&(va & !(G - 1))).is_some_and(|e| e.copy.is_some()))
}

fn budget() -> u64 {
    static MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MB.get_or_init(|| std::env::var("XEL_VK_CARD_MB").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(6144)) << 20
}

/// A page of card memory: the space's index of its block, and the offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Slot {
    memory: usize,
    offset: u64,
}

#[derive(Default)]
struct Page {
    /// Buffers on it that may be copied, and those that may not (shaders
    /// write them, or the CPU reads them back).
    ok: u32,
    bad: u32,
    /// An unordered view was seen over it: never copied again.
    written: bool,
    copy: Option<Copied>,
}

struct Copied {
    slot: Slot,
    watch: Arc<Watch>,
}

#[derive(Default)]
struct State {
    /// By title address (a multiple of [`G`]).
    pages: HashMap<u64, Page>,
    /// Pages to look at again before the next submission.
    pending: BTreeSet<u64>,
    /// The buffers made: start → (end, may be copied).
    buffers: BTreeMap<u64, (u64, bool)>,
    /// Pool page → the title address of its copy (to see it mapped again
    /// elsewhere).
    by_pool: HashMap<u32, u64>,
    /// Card memory: blocks (space index, a buffer over it), free pages,
    /// pages given up waiting for [`REUSE_AFTER`] frames.
    blocks: Vec<(usize, vk::Buffer, vk::DeviceMemory)>,
    free: Vec<Slot>,
    later: VecDeque<(u64, Slot)>,
    used: u64,
    /// The memory type for blocks (None: none fits: no copies).
    memory_type: Option<Option<u32>>,
    /// Buffers over the space's imported chunks, for copies to and from
    /// the PC's pages, by space index.
    chunk_buffers: HashMap<usize, vk::Buffer>,
    /// Copied pages to write back to the PC's pages at the end of the
    /// submission being recorded, then give up.
    write_back: BTreeSet<u64>,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

fn with<T>(f: impl FnOnce(&mut State) -> T) -> T {
    f(state().get_or_insert_with(State::default))
}

/// Pages copied now, and their bytes filled and kept up to date (counts
/// for the parts line).
pub(crate) static COPIED: AtomicU64 = AtomicU64::new(0);
pub(crate) static FILLED_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static UPDATED_BYTES: AtomicU64 = AtomicU64::new(0);

fn pages_of(va: u64, len: u64) -> impl Iterator<Item = u64> {
    let first = va & !(G - 1);
    let end = va.saturating_add(len.max(1));
    (first..end).step_by(G as usize)
}

fn in_space(va: u64) -> bool {
    (SPACE.0 as u64..SPACE.1 as u64).contains(&va)
}

/// The title made a buffer of `size` bytes at `va`.
pub(crate) fn buffer_made(va: u64, size: u64, flags: u32, heap_kind: u32) {
    census(va, size, flags, heap_kind);
    if !on() || size == 0 || !in_space(va) {
        return;
    }
    let Some(ok) = kind_of(va, size, flags, heap_kind) else { return };
    with(|s| {
        s.buffers.insert(va, (va + size, ok));
        for p in pages_of(va, size) {
            let e = s.pages.entry(p).or_default();
            if ok { e.ok += 1 } else { e.bad += 1 }
            s.pending.insert(p);
        }
    });
}

/// The title let go of a buffer [`buffer_made`] was told of.
pub(crate) fn buffer_gone(va: u64, size: u64, flags: u32, heap_kind: u32) {
    if !on() || size == 0 || !in_space(va) {
        return;
    }
    let Some(ok) = kind_of(va, size, flags, heap_kind) else { return };
    with(|s| {
        if s.buffers.get(&va).is_some_and(|&(end, k)| end == va + size && k == ok) {
            s.buffers.remove(&va);
        }
        for p in pages_of(va, size) {
            if let Some(e) = s.pages.get_mut(&p) {
                if ok { e.ok = e.ok.saturating_sub(1) } else { e.bad = e.bad.saturating_sub(1) }
                s.pending.insert(p);
            }
        }
    });
}

/// Shaders may write `[va, va + len)` (an unordered view, a root view of
/// unknown size: `len` 0, the buffer it lies in). Its pages are never
/// copied again; copied ones are written back after the submission being
/// recorded and given up.
pub(crate) fn unordered_seen(va: u64, len: u64) {
    if !on() || va == 0 {
        return;
    }
    with(|s| {
        let (a, b) = if len > 0 {
            (va, va + len)
        } else {
            match s.buffers.range(..=va).next_back() {
                Some((&start, &(end, _))) if va < end => (start, end),
                _ => (va, va + 1),
            }
        };
        for p in pages_of(a, b - a) {
            let e = s.pages.entry(p).or_default();
            if !e.written {
                e.written = true;
                if e.copy.is_some() {
                    s.write_back.insert(p);
                }
                s.pending.insert(p);
            }
        }
    });
}

/// The GPU is about to write `[va, va + len)` by a replayed copy or value
/// write: the parts of it on copied pages, as (buffer over the PC's
/// chunk, offset there, offset in the range, bytes), for the same write
/// to be done there too.
pub(crate) fn gpu_writes(va: u64, len: u64) -> Vec<(vk::Buffer, u64, u64, u64)> {
    if !on() || len == 0 {
        return Vec::new();
    }
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return Vec::new() };
    let mut out = Vec::new();
    for p in pages_of(va, len) {
        if s.pages.get(&p).is_none_or(|e| e.copy.is_none()) {
            continue;
        }
        let (a, b) = (va.max(p), (va + len).min(p + G));
        let Some((chunk, offset)) = crate::vk_memory::page_on_gpu(p as usize) else { continue };
        let Some(buffer) = chunk_buffer(s, chunk) else { continue };
        out.push((buffer, offset + (a - p), a - va, b - a));
    }
    out
}

/// A buffer over the space's chunk `chunk` (the PC's pages), for copies.
fn chunk_buffer(s: &mut State, chunk: usize) -> Option<vk::Buffer> {
    if let Some(&b) = s.chunk_buffers.get(&chunk) {
        return Some(b);
    }
    let gpu = xl_vk::gpu().ok()?;
    let space = crate::vk_memory::space()?;
    let memory = space.memory(chunk)?;
    let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(space.mode().handle_type());
    let info = vk::BufferCreateInfo::default()
        .size(um::chunk_bytes() as u64)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
        .push_next(&mut external);
    // SAFETY: a buffer of ours over memory the space imported (whole chunks).
    let buffer = unsafe {
        let b = gpu.device.create_buffer(&info, None).ok()?;
        if gpu.device.bind_buffer_memory(b, memory, 0).is_err() {
            gpu.device.destroy_buffer(b, None);
            return None;
        }
        b
    };
    s.chunk_buffers.insert(chunk, buffer);
    Some(buffer)
}

/// A page of card memory, from a new block when none is free.
fn take_slot(gpu: &Gpu, s: &mut State) -> Option<Slot> {
    if let Some(slot) = s.free.pop() {
        return Some(slot);
    }
    if s.used + BLOCK > budget() {
        return None;
    }
    let space = crate::vk_memory::space()?;
    let ty = *s.memory_type.get_or_insert_with(|| {
        let ty = gpu.memory_type(space.memory_type_bits(gpu), vk::MemoryPropertyFlags::DEVICE_LOCAL);
        if ty.is_none() {
            tracing::warn!("card copies: no card memory the space's pages may be bound to; none made");
        }
        ty
    });
    let ty = ty?;
    // SAFETY: memory and a buffer of ours.
    let (memory, buffer) = unsafe {
        let memory = gpu.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(BLOCK).memory_type_index(ty), None).ok()?;
        let buffer = gpu.device.create_buffer(&vk::BufferCreateInfo::default().size(BLOCK).usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST), None).ok()?;
        if gpu.device.bind_buffer_memory(buffer, memory, 0).is_err() {
            gpu.device.destroy_buffer(buffer, None);
            gpu.device.free_memory(memory, None);
            return None;
        }
        (memory, buffer)
    };
    let index = space.add_memory(memory);
    s.blocks.push((index, buffer, memory));
    s.used += BLOCK;
    tracing::info!(mb = s.used >> 20, "card copies: a block of card memory");
    let mut slots: Vec<Slot> = (0..BLOCK / G).map(|k| Slot { memory: index, offset: k * G }).collect();
    slots.reverse();
    let slot = slots.pop();
    s.free.extend(slots);
    slot
}

fn block_buffer(s: &State, memory: usize) -> Option<vk::Buffer> {
    s.blocks.iter().find(|b| b.0 == memory).map(|b| b.1)
}

/// The title's pages bound anew (`vk_memory::listen`, after binding the
/// PC's pages or none there): copies there are gone; a pool page shown
/// again elsewhere is given up where it was copied (writes at the new
/// address would not be seen).
pub(crate) fn rebound(binds: &[(u64, u64, Option<u32>)]) {
    if !on() {
        return;
    }
    let mut drop_elsewhere = Vec::new();
    with(|s| {
        let frame = crate::queue::frames_now();
        for &(va, len, first_page) in binds {
            for (k, p) in pages_of(va, len).enumerate() {
                if let Some(e) = s.pages.get_mut(&p)
                    && let Some(c) = e.copy.take()
                {
                    s.later.push_back((frame, c.slot));
                    s.by_pool.retain(|_, at| *at != p);
                    COPIED.fetch_sub(1, Relaxed);
                }
                s.pending.insert(p);
                if let Some(page) = first_page
                    && let Some(&at) = s.by_pool.get(&(page + k as u32))
                    && at != p
                {
                    drop_elsewhere.push(at);
                }
            }
        }
    });
    for at in drop_elsewhere {
        give_up(at);
    }
}

/// Binds the PC's page again where `p` was copied (now, waited for).
fn give_up(p: u64) {
    let Ok(gpu) = xl_vk::gpu() else { return };
    let Some(space) = crate::vk_memory::space() else { return };
    let slot = with(|s| {
        let c = s.pages.get_mut(&p)?.copy.take()?;
        s.by_pool.retain(|_, at| *at != p);
        s.later.push_back((crate::queue::frames_now(), c.slot));
        s.pending.insert(p);
        COPIED.fetch_sub(1, Relaxed);
        Some(c.slot)
    });
    if slot.is_none() {
        return;
    }
    let run = match crate::vk_memory::page_on_gpu(p as usize) {
        Some((chunk, offset)) => (p - SPACE.0 as u64, Some(chunk), offset, G),
        None => (p - SPACE.0 as u64, None, 0, G),
    };
    if let Err(e) = space.bind(gpu, &[run]) {
        tracing::error!("card copies: binding the PC's page again: {e:#}");
    }
}

/// Before a submission is recorded: pages looked at again (copied,
/// given up), card pages let go of long enough ago free again.
pub(crate) fn prepare(gpu: &Gpu) {
    if !on() {
        return;
    }
    let Some(space) = crate::vk_memory::space() else { return };
    let frame = crate::queue::frames_now();
    let (mut fill, mut drop) = (Vec::new(), Vec::new());
    with(|s| {
        while s.later.front().is_some_and(|&(f, _)| f + REUSE_AFTER <= frame) {
            let (_, slot) = s.later.pop_front().unwrap();
            s.free.push(slot);
        }
        if s.pending.is_empty() {
            return;
        }
        let pending: Vec<u64> = std::mem::take(&mut s.pending).into_iter().collect();
        for (n, p) in pending.iter().copied().enumerate() {
            if fill.len() >= FILLS {
                s.pending.extend(pending[n..].iter().copied());
                break;
            }
            let Some(e) = s.pages.get(&p) else { continue };
            let want = e.ok > 0 && e.bad == 0 && !e.written;
            if !want {
                if e.copy.is_some() && !s.write_back.contains(&p) {
                    drop.push(p);
                }
                if e.ok == 0 && e.bad == 0 && !e.written && e.copy.is_none() {
                    s.pages.remove(&p);
                }
                continue;
            }
            if e.copy.is_some() {
                continue;
            }
            // Mapped at one address only, and there.
            let Some(page) = um::page_at(p as usize) else { continue };
            if um::shown_elsewhere(p as usize, G as usize) {
                continue;
            }
            let Some((chunk, offset)) = crate::vk_memory::page_on_gpu(p as usize) else { continue };
            let Some(source) = chunk_buffer(s, chunk) else { continue };
            let Some(slot) = take_slot(gpu, s) else { break };
            fill.push((p, page, source, offset, slot));
        }
    });
    for p in drop {
        give_up(p);
    }
    if fill.is_empty() {
        return;
    }
    // Watches first: a write from here on is seen and copied up.
    let watches: Vec<Option<Arc<Watch>>> = fill.iter().map(|f| crate::dirty::watch_eager(f.0, G)).collect();
    let copies = with(|s| fill.iter().map(|f| (f.2, block_buffer(s, f.4.memory), f.3, f.4.offset)).collect::<Vec<_>>());
    // After everything submitted before (a barrier's first scope), the
    // PC's pages into the card's, waited for; then bound.
    let filled = gpu.run_once(|cb| {
        super::record::full_barrier(gpu, cb);
        for &(src, dst, from, to) in &copies {
            if let Some(dst) = dst {
                // SAFETY: buffers of ours, the ranges inside them.
                unsafe { gpu.device.cmd_copy_buffer(cb, src, dst, &[vk::BufferCopy { src_offset: from, dst_offset: to, size: G }]) };
            }
        }
    });
    if let Err(e) = filled {
        tracing::error!("card copies: filling: {e:#}");
        with(|s| s.free.extend(fill.iter().map(|f| f.4)));
        return;
    }
    let runs: Vec<(u64, Option<usize>, u64, u64)> = fill.iter().map(|f| (f.0 - SPACE.0 as u64, Some(f.4.memory), f.4.offset, G)).collect();
    if let Err(e) = space.bind(gpu, &runs) {
        tracing::error!("card copies: binding: {e:#}");
        with(|s| s.free.extend(fill.iter().map(|f| f.4)));
        return;
    }
    FILLED_BYTES.fetch_add(fill.len() as u64 * G, Relaxed);
    with(|s| {
        for (f, w) in fill.iter().zip(watches) {
            let Some(watch) = w else {
                // Not tracked by the kernel: not kept (writes unseen).
                s.later.push_back((frame, f.4));
                s.pending.insert(f.0);
                continue;
            };
            if let Some(e) = s.pages.get_mut(&f.0) {
                e.copy = Some(Copied { slot: f.4, watch });
                s.by_pool.insert(f.1, f.0);
                COPIED.fetch_add(1, Relaxed);
            }
        }
    });
    // Pages bound to a slot but no longer kept (no watch) go back now.
    let unkept: Vec<u64> = with(|s| fill.iter().filter(|f| s.pages.get(&f.0).is_none_or(|e| e.copy.is_none())).map(|f| f.0).collect());
    if !unkept.is_empty() {
        let runs: Vec<_> = unkept
            .iter()
            .map(|&p| match crate::vk_memory::page_on_gpu(p as usize) {
                Some((chunk, offset)) => (p - SPACE.0 as u64, Some(chunk), offset, G),
                None => (p - SPACE.0 as u64, None, 0, G),
            })
            .collect();
        let _ = space.bind(gpu, &runs);
    }
}

/// At the start of a submission's command buffer: what the CPU wrote to
/// copied pages since the last one, copied up (the watches were scanned
/// just before), then a barrier. `held`: a part recorded ahead
/// (`XEL_VK_OVERLAP`), submitted only later: the writes stay noted, so
/// the next submission made meanwhile copies them up too (a copy up again
/// is harmless: the PC's page is the truth).
pub(crate) fn record_updates(gpu: &Gpu, cb: vk::CommandBuffer, held: bool) {
    if !on() {
        return;
    }
    let mut copies: Vec<(vk::Buffer, vk::Buffer, vk::BufferCopy)> = Vec::new();
    with(|s| {
        let Some(space) = crate::vk_memory::space() else { return };
        let pages: Vec<u64> = s.pages.iter().filter(|(_, e)| e.copy.is_some()).map(|(&p, _)| p).collect();
        for p in pages {
            let written = s.pages.get(&p).and_then(|e| e.copy.as_ref()).map(|c| if held { c.watch.peek() } else { c.watch.take() }).unwrap_or_default();
            if written.is_empty() {
                continue;
            }
            let Some((chunk, offset)) = crate::vk_memory::page_on_gpu(p as usize) else { continue };
            let Some(src) = chunk_buffer(s, chunk) else { continue };
            for (a, b) in written {
                let (a, b) = (a.max(p), b.min(p + G));
                if a >= b {
                    continue;
                }
                let (dst, at) = space.at(a - SPACE.0 as u64);
                copies.push((src, dst, vk::BufferCopy { src_offset: offset + (a - p), dst_offset: at, size: b - a }));
                UPDATED_BYTES.fetch_add(b - a, Relaxed);
            }
        }
    });
    if copies.is_empty() {
        return;
    }
    // After what earlier submissions read; before what this one reads.
    super::record::full_barrier(gpu, cb);
    for (src, dst, c) in &copies {
        // SAFETY: recording into our command buffer; ranges inside the buffers.
        unsafe { gpu.device.cmd_copy_buffer(cb, *src, *dst, std::slice::from_ref(c)) };
    }
    super::record::full_barrier(gpu, cb);
}

/// At the end of a submission's command buffer: copied pages shaders may
/// have written in it, back to the PC's pages; given up before the next.
pub(crate) fn record_write_backs(gpu: &Gpu, cb: vk::CommandBuffer) {
    if !on() {
        return;
    }
    let mut copies = Vec::new();
    with(|s| {
        let Some(space) = crate::vk_memory::space() else { return };
        for p in std::mem::take(&mut s.write_back) {
            if s.pages.get(&p).is_none_or(|e| e.copy.is_none()) {
                continue;
            }
            let Some((chunk, offset)) = crate::vk_memory::page_on_gpu(p as usize) else { continue };
            let Some(dst) = chunk_buffer(s, chunk) else { continue };
            let (src, at) = space.at(p - SPACE.0 as u64);
            copies.push((src, dst, vk::BufferCopy { src_offset: at, dst_offset: offset, size: G }));
            s.pending.insert(p);
        }
    });
    if copies.is_empty() {
        return;
    }
    super::record::full_barrier(gpu, cb);
    for (src, dst, c) in &copies {
        // SAFETY: as above.
        unsafe { gpu.device.cmd_copy_buffer(cb, *src, *dst, std::slice::from_ref(c)) };
    }
    super::record::full_barrier(gpu, cb);
}

/// For the parts line: pages copied, MB filled and MB kept up to date
/// since the last call.
pub(crate) fn line() -> Option<String> {
    if !on() {
        return None;
    }
    let (filled, updated) = (FILLED_BYTES.swap(0, Relaxed), UPDATED_BYTES.swap(0, Relaxed));
    let used = with(|s| s.used);
    Some(format!("card copies {} pages ({} MB of {} MB of card memory), filled {:.1} MB, updated {:.1} MB", COPIED.load(Relaxed), COPIED.load(Relaxed) * G >> 20, used >> 20, filled as f64 / 1e6, updated as f64 / 1e6))
}

// --- The census (`XEL_VK_BUFFERS=1`): what buffers the title makes. ---

/// By heap type (0 unknown, 1 default, 2 upload, 3 readback, 4 custom) and
/// whether shaders may write: buffers made, and their bytes.
static MADE: [[[AtomicU64; 2]; 2]; 5] = [const { [const { [const { AtomicU64::new(0) }; 2] }; 2] }; 5];

fn census_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_BUFFERS").is_ok_and(|v| v == "1"))
}

fn census(va: u64, size: u64, flags: u32, heap_kind: u32) {
    if !census_on() {
        return;
    }
    let k = (heap_kind as usize).min(4);
    let w = usize::from(flags & UNORDERED != 0);
    MADE[k][w][0].fetch_add(1, Relaxed);
    MADE[k][w][1].fetch_add(size, Relaxed);
    if size >= 64 << 20 {
        tracing::info!(va = format_args!("{va:#x}"), mb = size >> 20, flags = format_args!("{flags:#x}"), heap_kind, "a big buffer");
    }
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_none_or(|t| t.elapsed() >= std::time::Duration::from_secs(30)) {
        *last = Some(std::time::Instant::now());
        let mut parts = Vec::new();
        for (k, name) in ["unknown", "default", "upload", "readback", "custom"].iter().enumerate() {
            for (w, kind) in ["read-only", "writable"].iter().enumerate() {
                let (n, b) = (MADE[k][w][0].load(Relaxed), MADE[k][w][1].load(Relaxed));
                if n > 0 {
                    parts.push(format!("{name} {kind}: {n} buffers {} MB", b >> 20));
                }
            }
        }
        tracing::info!("buffers made so far: {}", parts.join("; "));
    }
}
