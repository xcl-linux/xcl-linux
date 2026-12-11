//! Host structures on Vulkan: what a build, rehydrate or copy of the
//! title's ([`super::inputs`]) becomes at the replay of its list, in the
//! GPU's order. After LarpCity `crates/larp-gpu/src/rt.rs`
//! (larpcity/larp, GPL-3.0-or-later), ported from D3D12 to
//! `VK_KHR_acceleration_structure`.
//!
//! **Shadows by title address.** The title's structure memory stays the
//! title's: its allocator, arena and budgets run as on the console (the
//! console library's prebuild sizes them). Each structure it builds is
//! made on the host as well, in the card's own memory ([`Slab`]s), and
//! named by its title address in [`State::map`]: a build's, rehydrate's
//! or copy's destination. Nothing of the host's is ever written to title
//! memory but the compacted sizes the title asks for (the query's result,
//! copied there by the GPU).
//!
//! - **bottom levels** read the title's vertices and indices where they
//!   are (the space, `ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY`); the
//!   console's packed indices (format 53) and quantised positions (format
//!   16) are decoded by passes of ours first (`shaders/packed.comp`,
//!   `shaders/quantised.comp`); each geometry's transform as the title's
//!   bytes were at the call;
//! - **top levels** are built from a copy of the title's instances in
//!   which each bottom level's title address is its shadow's device
//!   address (`shaders/instances.comp`, by a sorted table of every bottom
//!   level alive, [`Live`]); an instance naming none gets mask 0;
//! - **updates** are in place where the shadow takes them (same level,
//!   built with `ALLOW_UPDATE`, the same geometry), else full builds;
//! - **copies** clone, or compact to the size the build's query wrote.
//!
//! **Lifetimes.** What the GPU may still use is let go of through
//! [`retire`]: destroyed two frames on, once the GPU has run what was
//! submitted by then (as images, `vk::images`). A top level holds every
//! bottom level that was alive when it was built ([`Live`]), so no
//! bottom level's memory is reused while a top level that may name it
//! stands. The title's frees ([`freed`]) end the shadows in what it gives
//! back.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use xl_vk::Gpu;
use xl_vk::ash::vk;

use super::inputs::{self, ALLOW_COMPACTION, ALLOW_UPDATE, Build, Geometry, Indices, Level, PERFORM_UPDATE, Refusal};

/// What a list asks of the host's ray tracing, at its replay.
#[derive(Debug)]
pub(crate) enum Op {
    /// A build or rehydrate call's structures (each, or why it has none).
    Build { asked: inputs::Asked, rehydrate: bool },
    /// `CopyRaytracingAccelerationStructure`: clone (0) or compact (1).
    Copy { dest: u64, source: u64, mode: u32 },
}

/// Where title memory is for the GPU: the space (the game), or a test's
/// buffer.
pub(crate) trait Place {
    /// The device address of `[title, title + len)`, if the GPU has it all.
    fn gpu(&self, title: u64, len: u64) -> Option<u64>;
    /// Where a GPU write of `len` bytes (within one page) at `title` goes:
    /// the space, and the card's copy of the page where there is one.
    fn targets(&self, title: u64, len: u64) -> Vec<(vk::Buffer, u64)>;
}

/// The title's memory in the space.
pub(crate) struct Space;

impl Place for Space {
    fn gpu(&self, title: u64, len: u64) -> Option<u64> {
        let first = crate::vk_memory::gpu_address(title as usize)?;
        crate::vk_memory::gpu_address(title.checked_add(len.max(1) - 1)? as usize)?;
        Some(first)
    }

    fn targets(&self, title: u64, len: u64) -> Vec<(vk::Buffer, u64)> {
        let (Some(space), Some(a)) = (crate::vk_memory::space(), crate::vk_memory::gpu_address(title as usize)) else {
            return Vec::new();
        };
        let mut out = vec![space.at(a - space.address)];
        out.extend(crate::vk::cache::gpu_writes(title, len).into_iter().map(|(b, o, _, _)| (b, o)));
        out
    }
}

/// Counters since the start (said by [`report`]).
pub(crate) const C_CALL_BUILDS: usize = 0;
pub(crate) const C_CALL_REHYDRATES: usize = 1;
pub(crate) const C_CALL_COPIES: usize = 2;
pub(crate) const C_BOTTOMS: usize = 3;
pub(crate) const C_TOPS: usize = 4;
pub(crate) const C_UPDATES: usize = 5;
pub(crate) const C_UPDATE_AS_BUILD: usize = 6;
pub(crate) const C_REHYDRATED: usize = 7;
pub(crate) const C_COMPACTED: usize = 8;
pub(crate) const C_CLONED: usize = 9;
pub(crate) const C_COPY_WITHOUT: usize = 10;
pub(crate) const C_NO_GPU_MEMORY: usize = 11;
pub(crate) const C_NO_MEMORY: usize = 12;
pub(crate) const C_FREED: usize = 13;
pub(crate) const C_POSTS: usize = 14;
pub(crate) const C_POSTS_OTHER: usize = 15;
pub(crate) const C_PACKED: usize = 16;
pub(crate) const C_QUANTISED: usize = 17;
pub(crate) const C_FORMAT: usize = 18;
pub(crate) const C_REFUSED: usize = 19;
const COUNTERS: usize = C_REFUSED + Refusal::ALL.len();
pub(crate) static C: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];

pub(crate) fn count(i: usize, n: u64) {
    C[i].fetch_add(n, Ordering::Relaxed);
}

/// Bytes of the host's structures alive.
static BYTES: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Memory

/// A buffer of the card's memory for structures (`slab`: shared by many,
/// handed out in ranges on 256 bytes).
struct Slab {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    address: u64,
    /// Free ranges: start → length.
    free: Mutex<BTreeMap<u64, u64>>,
}

impl Drop for Slab {
    fn drop(&mut self) {
        if let Ok(gpu) = xl_vk::gpu() {
            // SAFETY: our objects; dropped once nothing can use them
            // ([`retire`]).
            unsafe {
                gpu.device.destroy_buffer(self.buffer, None);
                gpu.device.free_memory(self.memory, None);
            }
        }
    }
}

/// Bytes of a shared slab.
const SLAB: u64 = 64 << 20;
/// Structures larger than this get a buffer of their own.
const OWN: u64 = 16 << 20;

/// The card's memory of `size` bytes as a buffer with `usage` and its
/// device address.
fn device_buffer(gpu: &Gpu, size: u64, usage: vk::BufferUsageFlags, visible: bool) -> Option<(vk::Buffer, vk::DeviceMemory, u64, *mut u8)> {
    let d = &gpu.device;
    // SAFETY: creation of our own objects.
    unsafe {
        let buffer = d.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS), None).ok()?;
        let req = d.get_buffer_memory_requirements(buffer);
        let ty = if visible {
            let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            gpu.memory_type(req.memory_type_bits, host | vk::MemoryPropertyFlags::DEVICE_LOCAL).or_else(|| gpu.memory_type(req.memory_type_bits, host))
        } else {
            gpu.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        };
        let Some(ty) = ty else {
            d.destroy_buffer(buffer, None);
            return None;
        };
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut flags);
        let Ok(memory) = d.allocate_memory(&info, None) else {
            d.destroy_buffer(buffer, None);
            return None;
        };
        if d.bind_buffer_memory(buffer, memory, 0).is_err() {
            d.destroy_buffer(buffer, None);
            d.free_memory(memory, None);
            return None;
        }
        let ptr = if visible {
            match d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) {
                Ok(p) => p.cast::<u8>(),
                Err(_) => {
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                    return None;
                }
            }
        } else {
            std::ptr::null_mut()
        };
        let address = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
        Some((buffer, memory, address, ptr))
    }
}

fn new_slab(gpu: &Gpu, size: u64) -> Option<Arc<Slab>> {
    let (buffer, memory, address, _) = device_buffer(gpu, size, vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR, false)?;
    let mut free = BTreeMap::new();
    free.insert(0, size);
    Some(Arc::new(Slab { buffer, memory, address, free: Mutex::new(free) }))
}

static SLABS: Mutex<Vec<Arc<Slab>>> = Mutex::new(Vec::new());

/// A range of a slab, given back when dropped.
struct Alloc {
    slab: Arc<Slab>,
    offset: u64,
    len: u64,
}

impl Alloc {
    fn address(&self) -> u64 {
        self.slab.address + self.offset
    }
}

impl Drop for Alloc {
    fn drop(&mut self) {
        BYTES.fetch_sub(self.len, Ordering::Relaxed);
        let mut free = self.slab.free.lock().unwrap_or_else(|e| e.into_inner());
        let (mut at, mut len) = (self.offset, self.len);
        if let Some((&p, &n)) = free.range(..at).next_back()
            && p + n == at
        {
            free.remove(&p);
            at = p;
            len += n;
        }
        if let Some(n) = free.remove(&(at + len)) {
            len += n;
        }
        free.insert(at, len);
    }
}

/// First fit in `free` for `len` bytes on 256.
fn take_range(free: &mut BTreeMap<u64, u64>, len: u64) -> Option<u64> {
    let (&at, &n) = free.iter().find(|&(&at, &n)| at.next_multiple_of(256) + len <= at + n)?;
    free.remove(&at);
    let start = at.next_multiple_of(256);
    if start > at {
        free.insert(at, start - at);
    }
    if start + len < at + n {
        free.insert(start + len, at + n - start - len);
    }
    Some(start)
}

/// `len` bytes of structure memory.
fn alloc(gpu: &Gpu, len: u64) -> Option<Alloc> {
    let len = len.max(256).next_multiple_of(256);
    let got = if len > OWN {
        let slab = new_slab(gpu, len)?;
        slab.free.lock().unwrap_or_else(|e| e.into_inner()).clear();
        Some(Alloc { slab, offset: 0, len })
    } else {
        let mut slabs = SLABS.lock().unwrap_or_else(|e| e.into_inner());
        let found = slabs.iter().find_map(|s| {
            let at = take_range(&mut s.free.lock().unwrap_or_else(|e| e.into_inner()), len)?;
            Some(Alloc { slab: s.clone(), offset: at, len })
        });
        match found {
            Some(a) => Some(a),
            None => {
                let slab = new_slab(gpu, SLAB)?;
                let at = take_range(&mut slab.free.lock().unwrap_or_else(|e| e.into_inner()), len)?;
                slabs.push(slab.clone());
                Some(Alloc { slab, offset: at, len })
            }
        }
    };
    if got.is_some() {
        BYTES.fetch_add(len, Ordering::Relaxed);
    }
    got
}

/// A buffer of ours for one replay's passes and builds (scratch, decoded
/// inputs, instances; transforms where `visible`), reused once let go of.
struct Chunk {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    address: u64,
    size: u64,
    ptr: *mut u8,
    visible: bool,
}

// SAFETY: plain handles and a mapping written only by the replay that
// took the chunk (or the one that made a table), read by the GPU.
unsafe impl Send for Chunk {}
unsafe impl Sync for Chunk {}

impl Chunk {
    fn destroy(self, gpu: &Gpu) {
        // SAFETY: our objects, no longer used.
        unsafe {
            gpu.device.destroy_buffer(self.buffer, None);
            gpu.device.free_memory(self.memory, None);
        }
    }
}

/// Chunks free for use.
static CHUNKS: Mutex<Vec<Chunk>> = Mutex::new(Vec::new());
/// Chunks kept free at most (others are destroyed when given back).
const CHUNKS_KEPT: usize = 32;

fn take_chunk(gpu: &Gpu, need: u64, visible: bool) -> Option<Chunk> {
    {
        let mut free = CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = free.iter().position(|c| c.visible == visible && c.size >= need) {
            return Some(free.swap_remove(i));
        }
    }
    let size = need.next_power_of_two().max(if visible { 1 << 20 } else { 4 << 20 });
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
    let (buffer, memory, address, ptr) = device_buffer(gpu, size, usage, visible)?;
    Some(Chunk { buffer, memory, address, size, ptr, visible })
}

fn give_chunk(gpu: &Gpu, c: Chunk) {
    let mut free = CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
    if free.len() < CHUNKS_KEPT {
        free.push(c);
    } else {
        drop(free);
        c.destroy(gpu);
    }
}

// ---------------------------------------------------------------------------
// Let go of, once the GPU is done

/// What is let go of: (frame, the timeline value the GPU must reach, what
/// to do then).
type Gone = (u64, Option<u64>, Box<dyn FnOnce() + Send>);
static GONE: Mutex<Vec<Gone>> = Mutex::new(Vec::new());

/// Lets go of what work recorded so far may use: `then` runs once that
/// work has run (see `vk::images::gone_after`).
pub(crate) fn retire(then: impl FnOnce() + Send + 'static) {
    GONE.lock().unwrap_or_else(|e| e.into_inner()).push((crate::queue::frames_now(), None, Box::new(then)));
}

/// Runs what was let go of and is no longer used (each replay calls it).
pub(crate) fn collect(gpu: &Gpu) {
    let now = crate::queue::frames_now();
    let ahead = crate::vk::ahead::pending();
    let recording = crate::vk::record::recording();
    let done = crate::vk::record::completed(gpu);
    let submitted = crate::vk::record::submitted();
    let ready: Vec<Box<dyn FnOnce() + Send>> = {
        let mut gone = GONE.lock().unwrap_or_else(|e| e.into_inner());
        let mut ready = Vec::new();
        let mut keep = Vec::with_capacity(gone.len());
        for mut g in gone.drain(..) {
            // (Not while a batch taken ahead is unsubmitted: `ahead::pending`.)
            if g.1.is_none()
                && now >= g.0 + 2
                && let Some(ahead) = ahead
            {
                g.1 = Some(submitted + u64::from(ahead) + u64::from(recording));
            }
            match g.1 {
                Some(v) if done >= v => ready.push(g.2),
                _ => keep.push(g),
            }
        }
        *gone = keep;
        ready
    };
    for f in ready {
        f();
    }
}

/// Tests: waits for the device and runs everything let go of.
#[cfg(test)]
pub(crate) fn collect_idle(gpu: &Gpu) {
    // SAFETY: a plain wait.
    unsafe {
        let q = gpu.queue.lock().unwrap_or_else(|e| e.into_inner());
        let _ = gpu.device.queue_wait_idle(*q);
    }
    let all: Vec<Gone> = std::mem::take(&mut *GONE.lock().unwrap_or_else(|e| e.into_inner()));
    for g in all {
        (g.2)();
    }
}

// ---------------------------------------------------------------------------
// Structures

/// A host structure, named by a title address in [`State::map`].
pub(crate) struct Shadow {
    accel: vk::AccelerationStructureKHR,
    /// Its device address (what instances and ray queries take).
    pub(crate) address: u64,
    mem: Alloc,
    pub(crate) top: bool,
    /// The build flags it was built with (`ALLOW_UPDATE`, ...).
    flags: u32,
    /// The inputs' shape an update must keep ([`signature`]).
    signature: u64,
    /// Its compacted-size query (a number of [`QUERIES`]'s ring).
    query: Option<u64>,
    /// A top level: the bottom levels alive at its build, which its
    /// instances may name.
    live: Mutex<Option<Arc<Live>>>,
}

impl Drop for Shadow {
    fn drop(&mut self) {
        if let Ok(gpu) = xl_vk::gpu()
            && let Some(rt) = &gpu.rt
        {
            // SAFETY: dropped once nothing can use it ([`retire`]).
            unsafe { rt.accel.destroy_acceleration_structure(self.accel, None) };
        }
    }
}

/// Every bottom level alive at a moment: the table the instance pass
/// looks title addresses up in (title, device; by title address), and
/// the shadows themselves, held.
pub(crate) struct Live {
    table: Chunk,
    entries: u32,
    holds: Vec<Arc<Shadow>>,
}

impl Drop for Live {
    fn drop(&mut self) {
        if let Ok(gpu) = xl_vk::gpu() {
            let c = std::mem::replace(&mut self.table, Chunk { buffer: vk::Buffer::null(), memory: vk::DeviceMemory::null(), address: 0, size: 0, ptr: std::ptr::null_mut(), visible: true });
            give_chunk(gpu, c);
        }
        let _ = &self.holds;
    }
}

struct State {
    map: BTreeMap<u64, Arc<Shadow>>,
    /// Changes of bottom levels in the map, and the [`Live`] made at the
    /// count it was made at.
    bottoms: u64,
    live: Option<(u64, Arc<Live>)>,
}

static STATE: Mutex<State> = Mutex::new(State { map: BTreeMap::new(), bottoms: 0, live: None });

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

impl State {
    /// `s` stands at `at` now; the one there before is let go of.
    fn put(&mut self, at: u64, s: Arc<Shadow>) {
        if !s.top {
            self.bottoms += 1;
        }
        if let Some(old) = self.map.insert(at, s) {
            self.bottom_gone(&old);
            retire(move || drop(old));
        }
    }

    /// No structure at `at` any more.
    fn end(&mut self, at: u64) {
        if let Some(old) = self.map.remove(&at) {
            self.bottom_gone(&old);
            retire(move || drop(old));
        }
    }

    fn bottom_gone(&mut self, s: &Shadow) {
        if !s.top {
            self.bottoms += 1;
        }
    }

    /// The bottom levels alive now, made again only when one changed.
    fn live(&mut self, gpu: &Gpu) -> Option<Arc<Live>> {
        if let Some((at, l)) = &self.live
            && *at == self.bottoms
        {
            return Some(l.clone());
        }
        let holds: Vec<Arc<Shadow>> = self.map.values().filter(|s| !s.top).cloned().collect();
        let titles: Vec<u64> = self.map.iter().filter(|(_, s)| !s.top).map(|(&t, _)| t).collect();
        let bytes = (16 * holds.len() as u64).max(16);
        let table = take_chunk(gpu, bytes, true)?;
        let mut words = Vec::with_capacity(2 * holds.len());
        for (t, s) in titles.iter().zip(&holds) {
            words.push(*t);
            words.push(s.address);
        }
        // SAFETY: the chunk's mapping holds `bytes` or more.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), table.ptr, words.len() * 8) };
        let live = Arc::new(Live { table, entries: holds.len() as u32, holds });
        if let Some((_, old)) = self.live.replace((self.bottoms, live.clone())) {
            retire(move || drop(old));
        }
        Some(live)
    }
}

/// The device address of the host top level at title address `at` (for
/// a program that queries the structure a view names), with the shadow
/// to hold while work that uses it may run.
pub(crate) fn top_level(at: u64) -> Option<Arc<Shadow>> {
    state().map.get(&at).filter(|s| s.top).cloned()
}

/// The title gives back its structure memory `[at, at + len)` (`len` 0:
/// the one structure at `at`): the shadows there end.
pub(crate) fn freed(at: u64, len: u64) {
    let mut s = state();
    let ends: Vec<u64> = if len == 0 { s.map.contains_key(&at).then_some(at).into_iter().collect() } else { s.map.range(at..at.saturating_add(len)).map(|(&k, _)| k).collect() };
    count(C_FREED, ends.len() as u64);
    for k in ends {
        s.end(k);
    }
}

/// The shapes an update must keep: level, count, and per geometry its
/// triangles, formats, flags and whether it has a transform.
fn signature(b: &Build) -> u64 {
    let mut h = blake3::Hasher::new();
    match &b.level {
        Level::Top { count, .. } => {
            h.update(&[1]);
            h.update(&count.to_le_bytes());
        }
        Level::Bottom(gs) => {
            h.update(&[0]);
            for g in gs {
                h.update(&g.triangles().to_le_bytes());
                h.update(&g.vertex_count.to_le_bytes());
                h.update(&g.vertex_format.to_le_bytes());
                h.update(&g.flags.to_le_bytes());
                h.update(&[u8::from(g.transform.is_some()), match g.indices {
                    Indices::None => 0,
                    Indices::Plain { wide: false, .. } | Indices::Packed { .. } => 1,
                    Indices::Plain { wide: true, .. } => 2,
                }]);
            }
        }
    }
    let d = h.finalize();
    u64::from_le_bytes(d.as_bytes()[..8].try_into().unwrap_or([0; 8]))
}

// ---------------------------------------------------------------------------
// Passes, queries, the empty top level

pub(super) struct Pass {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
}

impl Pass {
    pub(super) fn new(gpu: &Gpu, bytes: &[u8]) -> Option<Pass> {
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let d = &gpu.device;
        // SAFETY: our objects; the module is valid SPIR-V (spirv-val).
        unsafe {
            let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(48)];
            let layout = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None).ok()?;
            let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None).ok()?;
            let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
            let made = d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None);
            d.destroy_shader_module(module, None);
            match made {
                Ok(p) => Some(Pass { pipeline: p[0], layout }),
                Err((_, e)) => {
                    tracing::warn!("host ray tracing: a pass of ours has no pipeline: {e}");
                    None
                }
            }
        }
    }

    /// One dispatch of `groups` groups with `push` (48 bytes at most).
    pub(super) fn run(&self, gpu: &Gpu, cb: vk::CommandBuffer, push: &[u8], groups: u32) {
        // SAFETY: recording into `cb`; our program and layout.
        unsafe {
            gpu.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            gpu.device.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            gpu.device.cmd_dispatch(cb, groups.max(1), 1, 1);
        }
    }
}

/// Push constants of a pass: its qwords, then its dwords.
pub(super) fn push(qwords: &[u64], dwords: &[u32]) -> Vec<u8> {
    let mut p = Vec::with_capacity(48);
    for q in qwords {
        p.extend_from_slice(&q.to_le_bytes());
    }
    for d in dwords {
        p.extend_from_slice(&d.to_le_bytes());
    }
    p
}

/// Compacted-size queries in the ring.
const QUERIES: u64 = 16384;

/// What the host side needs, made once.
pub(super) struct Ready {
    pub(super) packed: Pass,
    pub(super) quantised: Pass,
    instances: Pass,
    queries: vk::QueryPool,
    /// The next query number (its slot: the number modulo [`QUERIES`]).
    next_query: AtomicU64,
    /// Misses and named instances of the instance pass (host-visible).
    counts: Chunk,
    /// A top level of no instances, built once.
    empty: Arc<Shadow>,
    /// Vertex formats the device builds from (DXGI number → format).
    formats: Mutex<HashMap<u32, Option<vk::Format>>>,
}

// SAFETY: plain handles; the counters' mapping is read only.
unsafe impl Send for Ready {}
unsafe impl Sync for Ready {}

static READY: OnceLock<Option<Ready>> = OnceLock::new();

/// [`Ready`], made at the first use; `None` without ray tracing on the
/// device.
pub(super) fn ready(gpu: &Gpu) -> Option<&'static Ready> {
    READY
        .get_or_init(|| {
            let made = make_ready(gpu);
            if made.is_none() && gpu.rt.is_some() {
                tracing::warn!("host ray tracing: its passes or empty top level could not be made; the title's structures are not built");
            }
            made
        })
        .as_ref()
}

fn make_ready(gpu: &Gpu) -> Option<Ready> {
    let rt = gpu.rt.as_ref()?;
    let packed = Pass::new(gpu, include_bytes!("shaders/packed.spv"))?;
    let quantised = Pass::new(gpu, include_bytes!("shaders/quantised.spv"))?;
    let instances = Pass::new(gpu, include_bytes!("shaders/instances.spv"))?;
    // SAFETY: a query pool of our device.
    let queries = unsafe {
        gpu.device
            .create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR).query_count(QUERIES as u32), None)
            .ok()?
    };
    let counts = take_chunk(gpu, 256, true)?;
    // SAFETY: its mapping.
    unsafe { std::ptr::write_bytes(counts.ptr, 0, 256) };
    let empty = empty_top(gpu, rt)?;
    Some(Ready { packed, quantised, instances, queries, next_query: AtomicU64::new(0), counts, empty, formats: Mutex::new(HashMap::new()) })
}

/// A top level of no instances, for a program bound before anything was
/// built where its view points.
fn empty_top(gpu: &Gpu, rt: &xl_vk::RayTracing) -> Option<Arc<Shadow>> {
    let geometry = [vk::AccelerationStructureGeometryKHR::default()
        .geometry_type(vk::GeometryTypeKHR::INSTANCES)
        .geometry(vk::AccelerationStructureGeometryDataKHR { instances: vk::AccelerationStructureGeometryInstancesDataKHR::default() })];
    let mut info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::TOP_LEVEL)
        .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
        .geometries(&geometry);
    let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
    // SAFETY: a size query.
    unsafe { rt.accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &[0], &mut sizes) };
    let shadow = Arc::new(new_shadow(gpu, rt, true, sizes.acceleration_structure_size, 0, 0)?);
    let scratch = take_chunk(gpu, sizes.build_scratch_size.max(256) + 256, false)?;
    info = info.dst_acceleration_structure(shadow.accel).scratch_data(vk::DeviceOrHostAddressKHR { device_address: scratch.address.next_multiple_of(256) });
    let ranges = [vk::AccelerationStructureBuildRangeInfoKHR::default()];
    let built = gpu.run_once(|cb| {
        // SAFETY: recording into `cb`; our structure and scratch.
        unsafe { rt.accel.cmd_build_acceleration_structures(cb, &[info], &[&ranges]) };
    });
    give_chunk(gpu, scratch);
    built.ok()?;
    Some(shadow)
}

/// The empty top level's device address and shadow.
pub(crate) fn empty_top_level() -> Option<Arc<Shadow>> {
    let gpu = crate::vk::gpu().or_else(|| xl_vk::gpu().ok())?;
    ready(gpu).map(|r| r.empty.clone())
}

/// A structure of `size` bytes in memory of ours.
fn new_shadow(gpu: &Gpu, rt: &xl_vk::RayTracing, top: bool, size: u64, flags: u32, signature: u64) -> Option<Shadow> {
    let mem = alloc(gpu, size)?;
    let ty = if top { vk::AccelerationStructureTypeKHR::TOP_LEVEL } else { vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL };
    let info = vk::AccelerationStructureCreateInfoKHR::default().buffer(mem.slab.buffer).offset(mem.offset).size(size).ty(ty);
    // SAFETY: a structure in our buffer's range.
    let accel = unsafe { rt.accel.create_acceleration_structure(&info, None) }.ok()?;
    // SAFETY: a plain query of our structure.
    let address = unsafe { rt.accel.get_acceleration_structure_device_address(&vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(accel)) };
    debug_assert_eq!(address, mem.address(), "a structure's address is its range's");
    Some(Shadow { accel, address, mem, top, flags, signature, query: None, live: Mutex::new(None) })
}

/// The host format of DXGI vertex format `dxgi` if the device builds
/// from it (the quantised format is decoded to three floats first).
fn vertex_format(gpu: &Gpu, ready: &Ready, dxgi: u32) -> Option<vk::Format> {
    let mut known = ready.formats.lock().unwrap_or_else(|e| e.into_inner());
    *known.entry(dxgi).or_insert_with(|| {
        let f = match dxgi {
            6 | inputs::QUANTISED => vk::Format::R32G32B32_SFLOAT,
            10 => vk::Format::R16G16B16A16_SFLOAT,
            34 => vk::Format::R16G16_SFLOAT,
            13 => vk::Format::R16G16B16A16_SNORM,
            37 => vk::Format::R16G16_SNORM,
            11 => vk::Format::R16G16B16A16_UNORM,
            35 => vk::Format::R16G16_UNORM,
            24 => vk::Format::A2B10G10R10_UNORM_PACK32,
            28 => vk::Format::R8G8B8A8_UNORM,
            31 => vk::Format::R8G8B8A8_SNORM,
            49 => vk::Format::R8G8_UNORM,
            51 => vk::Format::R8G8_SNORM,
            _ => return None,
        };
        // SAFETY: a plain query.
        let p = unsafe { gpu.instance.get_physical_device_format_properties(gpu.physical, f) };
        p.buffer_features.contains(vk::FormatFeatureFlags::ACCELERATION_STRUCTURE_VERTEX_BUFFER_KHR).then_some(f)
    })
}

// ---------------------------------------------------------------------------
// Replay

/// Bytes of the decoded indices of `triangles` (12 a pair), on 256.
fn packed_bytes(triangles: u32) -> u64 {
    (u64::from(triangles.div_ceil(2)) * 12).next_multiple_of(256)
}

/// Scratch of one batch of builds at most (more goes in batches with a
/// barrier between, reusing it).
const SCRATCH_MOST: u64 = 256 << 20;


/// Where an input lies before the replay's chunks are taken.
#[derive(Clone, Copy)]
enum At {
    /// A device address (title memory).
    Gpu(u64),
    /// An offset in the device chunk (a pass's output).
    Device(u64),
    /// An offset in the host chunk (a transform).
    Host(u64),
    None,
}

/// A geometry as the build reads it.
#[derive(Clone, Copy)]
struct Input {
    format: vk::Format,
    vertices: At,
    stride: u64,
    max_vertex: u32,
    index: vk::IndexType,
    indices: At,
    transform: At,
    triangles: u32,
    flags: u32,
}

/// What one replay lays out in its chunks: bytes of each, and the passes.
#[derive(Default)]
struct Layout {
    device: u64,
    host: u64,
    /// (output offset, packed buffer's device address, triangles, swap)
    packed: Vec<(u64, u64, u32, bool)>,
    /// (output offset, header's device address, vertices, stride)
    quantised: Vec<(u64, u64, u32, u32)>,
    /// (host offset, the transform's 12 dwords)
    transforms: Vec<(u64, [u32; 12])>,
    /// (output offset, the title's instances' device address, count, live)
    instances: Vec<(u64, u64, u32, Arc<Live>)>,
}

impl Layout {
    fn device(&mut self, len: u64, align: u64) -> u64 {
        let at = self.device.next_multiple_of(align);
        self.device = at + len;
        at
    }

    fn host(&mut self, len: u64, align: u64) -> u64 {
        let at = self.host.next_multiple_of(align);
        self.host = at + len;
        at
    }
}

/// `g` as the build reads it, its decodes and transform laid out; `None`
/// (counted) when the host cannot build from it.
fn plan_geometry(gpu: &Gpu, ready: &Ready, g: &Geometry, place: &dyn Place, l: &mut Layout) -> Option<Input> {
    let Some(format) = vertex_format(gpu, ready, g.vertex_format) else {
        count(C_FORMAT, 1);
        return None;
    };
    let quantised = g.vertex_format == inputs::QUANTISED;
    let (vertices, stride) = if g.vertex_count == 0 {
        (At::None, 12)
    } else {
        let len = u64::from(g.vertex_count - 1) * g.stride + inputs::vertex_bytes(g.vertex_format);
        if quantised {
            let header = g.vertices - inputs::QUANTISED_HEADER;
            let Some(src) = place.gpu(header, inputs::QUANTISED_HEADER + len) else {
                count(C_NO_GPU_MEMORY, 1);
                return None;
            };
            let at = l.device(u64::from(g.vertex_count) * 12, 256);
            l.quantised.push((at, src, g.vertex_count, g.stride as u32));
            (At::Device(at), 12)
        } else {
            let Some(src) = place.gpu(g.vertices, len) else {
                count(C_NO_GPU_MEMORY, 1);
                return None;
            };
            (At::Gpu(src), g.stride)
        }
    };
    let triangles = g.triangles();
    let (index, indices) = match g.indices {
        Indices::None => (vk::IndexType::NONE_KHR, At::None),
        Indices::Plain { at, wide } => {
            let Some(src) = place.gpu(at, u64::from(g.index_count) * if wide { 4 } else { 2 }) else {
                count(C_NO_GPU_MEMORY, 1);
                return None;
            };
            (if wide { vk::IndexType::UINT32 } else { vk::IndexType::UINT16 }, At::Gpu(src))
        }
        Indices::Packed { at, bytes, swap } => {
            let Some(src) = place.gpu(at, bytes) else {
                count(C_NO_GPU_MEMORY, 1);
                return None;
            };
            let out = l.device(packed_bytes(triangles), 256);
            l.packed.push((out, src, triangles, swap));
            (vk::IndexType::UINT16, At::Device(out))
        }
    };
    let transform = match g.transform {
        Some(t) => {
            let at = l.host(48, 16);
            l.transforms.push((at, t));
            At::Host(at)
        }
        None => At::None,
    };
    Some(Input { format, vertices, stride, max_vertex: g.vertex_count.saturating_sub(1), index, indices, transform, triangles, flags: g.flags })
}

/// One structure to build in this replay.
struct Job {
    dest: u64,
    top: bool,
    /// Build flags (`PERFORM_UPDATE` not among them).
    flags: u32,
    update: bool,
    shadow: Arc<Shadow>,
    inputs: Vec<Input>,
    /// A top level: its instances (an offset in the device chunk) and count.
    instances: Option<(u64, u32)>,
    live: Option<Arc<Live>>,
    scratch: u64,
    posts: Vec<u64>,
    /// A new shadow (not an update of one standing).
    new: bool,
}

/// Vulkan's geometries of `j` (addresses from the chunks' bases) and
/// each one's primitive count.
fn geometries(j: &Job, device: u64, host: u64) -> (Vec<vk::AccelerationStructureGeometryKHR<'static>>, Vec<u32>) {
    let at = |a: At| match a {
        At::Gpu(x) => x,
        At::Device(o) => device + o,
        At::Host(o) => host + o,
        At::None => 0,
    };
    if let Some((instances, n)) = j.instances {
        let data = vk::AccelerationStructureGeometryInstancesDataKHR::default()
            .array_of_pointers(false)
            .data(vk::DeviceOrHostAddressConstKHR { device_address: if n == 0 { 0 } else { device + instances } });
        let g = vk::AccelerationStructureGeometryKHR::default().geometry_type(vk::GeometryTypeKHR::INSTANCES).geometry(vk::AccelerationStructureGeometryDataKHR { instances: data });
        return (vec![g], vec![n]);
    }
    let mut out = Vec::with_capacity(j.inputs.len());
    let mut counts = Vec::with_capacity(j.inputs.len());
    for i in &j.inputs {
        let t = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
            .vertex_format(i.format)
            .vertex_data(vk::DeviceOrHostAddressConstKHR { device_address: at(i.vertices) })
            .vertex_stride(i.stride)
            .max_vertex(i.max_vertex)
            .index_type(i.index)
            .index_data(vk::DeviceOrHostAddressConstKHR { device_address: at(i.indices) })
            .transform_data(vk::DeviceOrHostAddressConstKHR { device_address: at(i.transform) });
        out.push(
            vk::AccelerationStructureGeometryKHR::default()
                .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                .geometry(vk::AccelerationStructureGeometryDataKHR { triangles: t })
                .flags(vk::GeometryFlagsKHR::from_raw(i.flags)),
        );
        counts.push(i.triangles);
    }
    (out, counts)
}

fn level(top: bool) -> vk::AccelerationStructureTypeKHR {
    if top { vk::AccelerationStructureTypeKHR::TOP_LEVEL } else { vk::AccelerationStructureTypeKHR::BOTTOM_LEVEL }
}

/// A run of `n` query slots that does not wrap: (its first number, its
/// first slot). A run that would wrap is taken again past the ring's end
/// (the slots between are left unused).
fn queries(ready: &Ready, n: u64) -> (u64, u32) {
    loop {
        let first = ready.next_query.fetch_add(n, Ordering::Relaxed);
        if first % QUERIES + n <= QUERIES {
            return (first, (first % QUERIES) as u32);
        }
    }
}

/// Records `op` into `cb` (outside rendering, between full barriers):
/// the decode and instance passes, the builds, the compacted sizes.
pub(crate) fn run(gpu: &Gpu, cb: vk::CommandBuffer, op: &Op, place: &dyn Place) {
    collect(gpu);
    let (Some(rt), Some(ready)) = (gpu.rt.as_ref(), ready(gpu)) else { return };
    match op {
        Op::Build { asked, rehydrate } => build(gpu, rt, ready, cb, asked, *rehydrate, place),
        Op::Copy { dest, source, mode } => copy(gpu, rt, ready, cb, *dest, *source, *mode),
    }
    report();
}

fn barrier(gpu: &Gpu, cb: vk::CommandBuffer) {
    crate::vk::record::full_barrier(gpu, cb);
}

#[allow(clippy::too_many_arguments)]
fn build(gpu: &Gpu, rt: &xl_vk::RayTracing, ready: &Ready, cb: vk::CommandBuffer, asked: &inputs::Asked, rehydrate: bool, place: &dyn Place) {
    let mut st = state();
    let mut l = Layout::default();
    let mut jobs: Vec<Job> = Vec::new();
    for (dest, b) in asked {
        let b = match b {
            Ok(b) => b,
            Err(r) => {
                count(C_REFUSED + r.index(), 1);
                st.end(*dest);
                continue;
            }
        };
        let top = b.top();
        let (inputs, instances, live) = match &b.level {
            Level::Top { instances, count: n } => {
                let src = if *n == 0 { Some(0) } else { place.gpu(*instances, u64::from(*n) * 64).filter(|a| a % 4 == 0) };
                let (Some(src), Some(live)) = (src, st.live(gpu)) else {
                    count(C_NO_GPU_MEMORY, 1);
                    st.end(*dest);
                    continue;
                };
                let at = l.device(u64::from(*n) * 64, 256);
                if *n > 0 {
                    l.instances.push((at, src, *n, live.clone()));
                }
                (Vec::new(), Some((at, *n)), Some(live))
            }
            Level::Bottom(gs) => {
                let planned: Option<Vec<Input>> = gs.iter().map(|g| plan_geometry(gpu, ready, g, place, &mut l)).collect();
                let Some(planned) = planned else {
                    st.end(*dest);
                    continue;
                };
                (planned, None, None)
            }
        };
        let sig = signature(b);
        let flags = b.flags & inputs::BUILD_FLAGS;
        let standing = st.map.get(dest).cloned();
        let mut update = b.flags & PERFORM_UPDATE != 0;
        // (an update from another structure into this one is made a full
        // build)
        let in_place = b.source == 0 || b.source == *dest;
        if update && !(in_place && standing.as_ref().is_some_and(|s| s.top == top && s.flags & ALLOW_UPDATE != 0 && s.signature == sig)) {
            count(C_UPDATE_AS_BUILD, 1);
            update = false;
        }
        let mut job = Job { dest: *dest, top, flags, update, shadow: ready.empty.clone(), inputs, instances, live, scratch: 0, posts: b.posts.clone(), new: !update };
        let (geoms, counts) = geometries(&job, 0, 0);
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(level(top))
            .flags(vk::BuildAccelerationStructureFlagsKHR::from_raw(flags))
            .mode(vk::BuildAccelerationStructureModeKHR::BUILD)
            .geometries(&geoms);
        // A top level is made for a power of two of instances (64 at
        // least): its memory class stays the same from frame to frame.
        let counts: Vec<u32> = if top { counts.iter().map(|c| c.next_power_of_two().max(64)).collect() } else { counts };
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        // SAFETY: a size query; no address is read.
        unsafe { rt.accel.get_acceleration_structure_build_sizes(vk::AccelerationStructureBuildTypeKHR::DEVICE, &info, &counts, &mut sizes) };
        match (update, standing) {
            (true, Some(s)) => {
                job.shadow = s;
                job.scratch = sizes.update_scratch_size;
            }
            _ => match new_shadow(gpu, rt, top, sizes.acceleration_structure_size, flags, sig) {
                Some(s) => {
                    job.shadow = Arc::new(s);
                    job.scratch = sizes.build_scratch_size;
                }
                None => {
                    count(C_NO_MEMORY, 1);
                    st.end(*dest);
                    continue;
                }
            },
        }
        job.scratch = job.scratch.max(1).next_multiple_of(256);
        jobs.push(job);
    }
    if jobs.is_empty() {
        return;
    }
    // The chunks: the passes' outputs, then scratch for a batch.
    let scratch_need = jobs.iter().map(|j| j.scratch).max().unwrap_or(0).max(jobs.iter().map(|j| j.scratch).sum::<u64>().min(SCRATCH_MOST));
    let scratch_at = l.device(scratch_need, 256);
    let device = take_chunk(gpu, l.device + 256, false);
    let host = if l.host > 0 { take_chunk(gpu, l.host + 16, true) } else { None };
    let (Some(device), true) = (device, l.host == 0 || host.is_some()) else {
        count(C_NO_MEMORY, jobs.len() as u64);
        for j in &jobs {
            st.end(j.dest);
        }
        return;
    };
    let dbase = device.address.next_multiple_of(256);
    let hbase = host.as_ref().map_or(0, |h| h.address.next_multiple_of(16));
    if let Some(h) = &host {
        let off = hbase - h.address;
        for (at, t) in &l.transforms {
            // SAFETY: inside the chunk's mapping (laid out above).
            unsafe { std::ptr::copy_nonoverlapping(t.as_ptr().cast::<u8>(), h.ptr.add((off + at) as usize), 48) };
        }
    }
    // The passes.
    for &(at, src, triangles, swap) in &l.packed {
        ready.packed.run(gpu, cb, &push(&[src, dbase + at], &[triangles, u32::from(swap)]), triangles.div_ceil(2).div_ceil(64));
        count(C_PACKED, 1);
    }
    for &(at, src, vertices, stride) in &l.quantised {
        ready.quantised.run(gpu, cb, &push(&[src, dbase + at], &[vertices, stride]), vertices.div_ceil(64));
        count(C_QUANTISED, 1);
    }
    for (at, src, n, live) in &l.instances {
        ready.instances.run(gpu, cb, &push(&[*src, dbase + at, live.table.address, ready.counts.address], &[*n, live.entries]), n.div_ceil(64));
    }
    if !l.packed.is_empty() || !l.quantised.is_empty() || !l.instances.is_empty() {
        barrier(gpu, cb);
    }
    // The builds, in batches whose scratch fits.
    let mut i = 0;
    while i < jobs.len() {
        let mut used = 0u64;
        let mut end = i;
        while end < jobs.len() && (end == i || used + jobs[end].scratch <= scratch_need) {
            used += jobs[end].scratch;
            end += 1;
        }
        let batch = &jobs[i..end];
        let all: Vec<_> = batch.iter().map(|j| geometries(j, dbase, hbase)).collect();
        let mut infos = Vec::with_capacity(batch.len());
        let mut ranges: Vec<Vec<vk::AccelerationStructureBuildRangeInfoKHR>> = Vec::with_capacity(batch.len());
        let mut at = dbase + scratch_at;
        for (j, (geoms, counts)) in batch.iter().zip(&all) {
            let mut info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                .ty(level(j.top))
                .flags(vk::BuildAccelerationStructureFlagsKHR::from_raw(if j.update { j.shadow.flags } else { j.flags }))
                .mode(if j.update { vk::BuildAccelerationStructureModeKHR::UPDATE } else { vk::BuildAccelerationStructureModeKHR::BUILD })
                .dst_acceleration_structure(j.shadow.accel)
                .geometries(geoms)
                .scratch_data(vk::DeviceOrHostAddressKHR { device_address: at });
            if j.update {
                info = info.src_acceleration_structure(j.shadow.accel);
            }
            infos.push(info);
            ranges.push(counts.iter().map(|&n| vk::AccelerationStructureBuildRangeInfoKHR::default().primitive_count(n)).collect());
            at += j.scratch;
        }
        let range_refs: Vec<&[vk::AccelerationStructureBuildRangeInfoKHR]> = ranges.iter().map(Vec::as_slice).collect();
        // SAFETY: recording into `cb`; every structure, scratch range and
        // input lives until the GPU has run this ([`retire`]).
        unsafe { rt.accel.cmd_build_acceleration_structures(cb, &infos, &range_refs) };
        barrier(gpu, cb);
        i = end;
    }
    // The compacted sizes: each new structure built to be compacted gets a
    // query, and each of the title's asks a copy of its result.
    let asks: Vec<usize> = (0..jobs.len()).filter(|&j| jobs[j].new && jobs[j].flags & ALLOW_COMPACTION != 0).collect();
    let mut queried: HashMap<usize, u64> = HashMap::new();
    if !asks.is_empty() {
        let n = asks.len() as u64;
        let (first, slot) = queries(ready, n);
        let structures: Vec<vk::AccelerationStructureKHR> = asks.iter().map(|&j| jobs[j].shadow.accel).collect();
        // SAFETY: recording into `cb`; the pool is ours, the structures
        // were built above (behind the barrier).
        unsafe {
            gpu.device.cmd_reset_query_pool(cb, ready.queries, slot, n as u32);
            rt.accel.cmd_write_acceleration_structures_properties(cb, &structures, vk::QueryType::ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, ready.queries, slot);
        }
        let mut answered = 0;
        for (k, &j) in asks.iter().enumerate() {
            queried.insert(j, first + k as u64);
            for &dst in &jobs[j].posts {
                for (buffer, offset) in place.targets(dst, 8) {
                    // SAFETY: recording into `cb`; 8 bytes of title memory
                    // the title gave for the answer.
                    unsafe {
                        gpu.device.cmd_copy_query_pool_results(cb, ready.queries, slot + k as u32, 1, buffer, offset, 8, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT);
                    }
                }
                answered += 1;
            }
        }
        count(C_POSTS, answered);
        barrier(gpu, cb);
    }
    // The map: what was built stands at its destination.
    for (k, mut j) in jobs.into_iter().enumerate() {
        if let Some(live) = j.live.take() {
            let old = j.shadow.live.lock().unwrap_or_else(|e| e.into_inner()).replace(live);
            if let Some(old) = old {
                retire(move || drop(old));
            }
        }
        count(
            match (rehydrate, j.top, j.update) {
                (true, ..) => C_REHYDRATED,
                (_, true, _) => C_TOPS,
                (_, _, true) => C_UPDATES,
                _ => C_BOTTOMS,
            },
            1,
        );
        if j.new {
            match Arc::try_unwrap(j.shadow) {
                Ok(mut s) => {
                    s.query = queried.get(&k).copied();
                    st.put(j.dest, Arc::new(s));
                }
                Err(s) => st.put(j.dest, s),
            }
        }
    }
    drop(st);
    retire(move || {
        if let Ok(gpu) = xl_vk::gpu() {
            for c in std::iter::once(device).chain(host) {
                give_chunk(gpu, c);
            }
        }
    });
}

/// The compacted size query `n` holds, if the GPU wrote it and the ring
/// has not come round to its slot again.
fn compacted_size(gpu: &Gpu, ready: &Ready, n: u64) -> Option<u64> {
    if ready.next_query.load(Ordering::Relaxed).saturating_sub(n) >= QUERIES {
        return None;
    }
    let mut out = [0u64; 1];
    // SAFETY: a read of one result of our pool, without waiting.
    let got = unsafe { gpu.device.get_query_pool_results(ready.queries, (n % QUERIES) as u32, &mut out, vk::QueryResultFlags::TYPE_64) };
    got.ok().map(|()| out[0]).filter(|&s| s > 0)
}

fn copy(gpu: &Gpu, rt: &xl_vk::RayTracing, ready: &Ready, cb: vk::CommandBuffer, dest: u64, source: u64, mode: u32) {
    let mut st = state();
    let Some(from) = st.map.get(&source).cloned() else {
        count(C_COPY_WITHOUT, 1);
        st.end(dest);
        return;
    };
    let compact = if mode == 1 { from.query.and_then(|q| compacted_size(gpu, ready, q)) } else { None };
    let size = compact.unwrap_or(from.mem.len);
    let Some(mut to) = new_shadow(gpu, rt, from.top, size, from.flags, from.signature) else {
        count(C_NO_MEMORY, 1);
        st.end(dest);
        return;
    };
    // A clone keeps the source's compacted size; a compacted copy is not
    // compacted again.
    to.query = if compact.is_some() { None } else { from.query };
    *to.live.lock().unwrap_or_else(|e| e.into_inner()) = from.live.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let how = if compact.is_some() { vk::CopyAccelerationStructureModeKHR::COMPACT } else { vk::CopyAccelerationStructureModeKHR::CLONE };
    // SAFETY: recording into `cb` between full barriers; both structures
    // live until the GPU has run it ([`retire`]).
    unsafe { rt.accel.cmd_copy_acceleration_structure(cb, &vk::CopyAccelerationStructureInfoKHR::default().src(from.accel).dst(to.accel).mode(how)) };
    barrier(gpu, cb);
    count(if compact.is_some() { C_COMPACTED } else { C_CLONED }, 1);
    st.put(dest, Arc::new(to));
}

/// A line of what was built, every 10 s at most while it changes.
fn report() {
    static LAST: Mutex<Option<(std::time::Instant, u64)>> = Mutex::new(None);
    let total: u64 = C.iter().map(|c| c.load(Ordering::Relaxed)).sum();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if last.is_some_and(|(at, n)| at.elapsed() < std::time::Duration::from_secs(10) || n == total) {
        return;
    }
    *last = Some((std::time::Instant::now(), total));
    drop(last);
    let c = |i: usize| C[i].load(Ordering::Relaxed);
    let refused: Vec<String> = Refusal::ALL.iter().filter(|r| c(C_REFUSED + r.index()) > 0).map(|r| format!("{} {}", r.name(), c(C_REFUSED + r.index()))).collect();
    let misses = READY.get().and_then(Option::as_ref).map_or((0, 0), |r| {
        // SAFETY: the counters' mapping, two dwords the pass adds to.
        unsafe { (std::ptr::read_volatile(r.counts.ptr.cast::<u32>()), std::ptr::read_volatile(r.counts.ptr.cast::<u32>().add(1))) }
    });
    let (shadows, tops) = {
        let s = state();
        (s.map.len(), s.map.values().filter(|s| s.top).count())
    };
    let bound = super::bind::counts();
    tracing::info!(
        calls = format_args!("{} builds, {} rehydrates, {} copies", c(C_CALL_BUILDS), c(C_CALL_REHYDRATES), c(C_CALL_COPIES)),
        built = format_args!("{} bottom, {} top, {} updates ({} made full builds), {} rehydrated, {} compacted, {} cloned", c(C_BOTTOMS), c(C_TOPS), c(C_UPDATES), c(C_UPDATE_AS_BUILD), c(C_REHYDRATED), c(C_COMPACTED), c(C_CLONED)),
        decoded = format_args!("{} packed index buffers, {} quantised position sets", c(C_PACKED), c(C_QUANTISED)),
        instances = format_args!("{} named, {} naming no structure", misses.1, misses.0),
        alive = format_args!("{shadows} structures ({tops} top), {} MiB", BYTES.load(Ordering::Relaxed) >> 20),
        not_built = format_args!("refused {:?}, not in GPU memory {}, no memory {}, vertex format {}, copies without source {}", refused, c(C_NO_GPU_MEMORY), c(C_NO_MEMORY), c(C_FORMAT), c(C_COPY_WITHOUT)),
        posts = format_args!("{} answered, {} of other types", c(C_POSTS), c(C_POSTS_OTHER)),
        freed = c(C_FREED),
        queried = format_args!("{} views bound to a host top level, {} to the empty one, {} to none", bound.0, bound.1, bound.2),
        "host ray tracing"
    );
}
