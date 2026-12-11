//! Work that goes ahead of the next submission: texture clears and
//! uploads, recorded whenever they are asked for (often in the middle of
//! recording a submission, from a descriptor write) into one command
//! buffer that is submitted in front of the next submission's, in the
//! same `vkQueueSubmit`. Nothing waits for the GPU: the staging buffers are
//! freed once the timeline passes the submission that read them.
//!
//! This replaced a submission and a fence wait per clear and per upload,
//! which drained the queue (every submission in flight) each time.

use std::collections::VecDeque;
use std::sync::Mutex;

use xl_vk::ash::vk;
use xl_vk::{Gpu, HostBuffer};

use anyhow::Result;

/// A command buffer being recorded, its pool, and what it reads from:
/// staging buffers of its own, and chunks of the shared staging (with the
/// bytes of the last one used).
struct Batch {
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    keep: Vec<HostBuffer>,
    chunks: Vec<HostBuffer>,
    used: u64,
    /// The staging fills handed to the worker threads ([`upload_later`]):
    /// all done before the batch is submitted ([`take`]).
    fills: std::sync::Arc<super::workers::Group>,
    /// With `XEL_VK_PROFILE`, in its frame: the batch's GPU time.
    marks: Option<(super::profile::Marks, u32)>,
    /// Bytes of staging its uploads took (the profile's label).
    bytes: u64,
    /// What its work reads besides its own staging (textures prepared
    /// ahead, [`record_holding`]): let go of once it has run.
    held: Vec<Box<dyn Send>>,
}

/// Staging is handed out of chunks this big (an upload over it gets a
/// buffer of its own): allocating a buffer per upload made the driver's
/// address allocator the cost of loading (thousands of live allocations).
const CHUNK: u64 = 32 << 20;
/// Where in a chunk an upload starts (any texel block, any copy).
const ALIGN: u64 = 256;

/// Free staging chunks kept for reuse, at most: `XEL_VK_STAGING_KEEP_MB`
/// (256 MiB; 64 in the low-memory mode, `crate::lowmem`) over [`CHUNK`].
fn keep_chunks() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| keep_of(crate::lowmem::current().staging_keep))
}

/// Chunks of [`CHUNK`] in `bytes` (at least one: a chunk per batch).
fn keep_of(bytes: u64) -> usize {
    (bytes / CHUNK).max(1) as usize
}

/// Chunks free for batches to take.
static CHUNKS: Mutex<Vec<Chunk>> = Mutex::new(Vec::new());
struct Chunk(HostBuffer);
// SAFETY: a mapping and handles used by whoever holds the chunk only.
unsafe impl Send for Chunk {}

// SAFETY: the handles and mappings are used under the mutexes below only.
unsafe impl Send for Batch {}

static PENDING: Mutex<Option<Batch>> = Mutex::new(None);
/// Batches submitted, with the timeline value after which they are free.
static RETIRED: Mutex<VecDeque<(u64, Batch)>> = Mutex::new(VecDeque::new());
static FREE: Mutex<Vec<Batch>> = Mutex::new(Vec::new());

/// Records `work` ahead of the next submission; `keep` (what it reads) is
/// freed when that has run.
pub(crate) fn record(gpu: &Gpu, work: impl FnOnce(vk::CommandBuffer), keep: Option<HostBuffer>) -> Result<()> {
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    if pending.is_none() {
        *pending = Some(batch(gpu)?);
    }
    let b = pending.as_mut().expect("pending");
    work(b.cb);
    b.keep.extend(keep);
    Ok(())
}

/// [`record`], `hold` (staging of another's that `work` reads: a texture
/// prepared ahead, `super::texahead`) kept until that has run.
pub(crate) fn record_holding(gpu: &Gpu, work: impl FnOnce(vk::CommandBuffer), hold: Box<dyn Send>) -> Result<()> {
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    if pending.is_none() {
        *pending = Some(batch(gpu)?);
    }
    let b = pending.as_mut().expect("pending");
    work(b.cb);
    b.held.push(hold);
    Ok(())
}

/// A staging chunk of [`CHUNK`] bytes for another's use (textures prepared
/// ahead): a free one, or a new one. [`give_back`] returns it.
pub(crate) fn chunk(gpu: &Gpu) -> Result<HostBuffer> {
    match CHUNKS.lock().unwrap_or_else(|e| e.into_inner()).pop() {
        Some(c) => Ok(c.0),
        None => gpu.host_buffer(CHUNK, vk::BufferUsageFlags::TRANSFER_SRC),
    }
}

/// A chunk of [`chunk`]'s back among the free ones (no work reads it).
pub(crate) fn give_back(h: HostBuffer) {
    CHUNKS.lock().unwrap_or_else(|e| e.into_inner()).push(Chunk(h));
}

/// Bytes of a staging chunk.
pub(crate) const CHUNK_BYTES: u64 = CHUNK;

/// Stages `size` bytes ahead of the next submission: `fill` writes them
/// (and says what to copy, or `None`: nothing), then `record` records the
/// copy from (buffer, offset of the bytes in it). The bytes live until
/// that submission has run.
pub(crate) fn upload<T>(
    gpu: &Gpu,
    size: u64,
    fill: impl FnOnce(&mut [u8]) -> Option<T>,
    record: impl FnOnce(vk::CommandBuffer, vk::Buffer, u64, T),
) -> Result<()> {
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    if pending.is_none() {
        *pending = Some(batch(gpu)?);
    }
    let b = pending.as_mut().expect("pending");
    let (buffer, offset, ptr) = reserve(gpu, b, size)?;
    // SAFETY: `size` bytes of our mapping, this upload's alone.
    let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, size as usize) };
    if let Some(what) = fill(bytes) {
        record(b.cb, buffer, offset, what);
    }
    Ok(())
}

/// `size` bytes of `b`'s staging: (buffer, offset in it, mapping).
fn reserve(gpu: &Gpu, b: &mut Batch, size: u64) -> Result<(vk::Buffer, u64, *mut u8)> {
    b.bytes += size;
    if size > CHUNK {
        let host = gpu.host_buffer(size, vk::BufferUsageFlags::TRANSFER_SRC)?;
        let at = (host.buffer, 0, host.ptr);
        b.keep.push(host);
        return Ok(at);
    }
    let at = b.used.next_multiple_of(ALIGN);
    if b.chunks.is_empty() || at + size > CHUNK {
        let chunk = match CHUNKS.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            Some(c) => c.0,
            None => gpu.host_buffer(CHUNK, vk::BufferUsageFlags::TRANSFER_SRC)?,
        };
        b.chunks.push(chunk);
        b.used = 0;
    }
    let at = b.used.next_multiple_of(ALIGN);
    b.used = at + size;
    let chunk = b.chunks.last().expect("a chunk");
    // SAFETY: inside the chunk's mapping (at + size <= CHUNK).
    Ok((chunk.buffer, at, unsafe { chunk.ptr.add(at as usize) }))
}

/// Staging bytes a worker thread fills.
struct Staging(*mut u8, usize);
// SAFETY: the bytes of one upload, written by its fill alone; the mapping
// lives until the batch has run on the GPU, which is after the fill
// ([`take`] waits for it).
unsafe impl Send for Staging {}

/// [`upload`], the bytes written by a worker thread: `record` records the
/// copy now (from (buffer, offset of the bytes in it)), `fill` writes the
/// bytes some time before the submission ([`take`] waits for it). The
/// caller says now what is copied, so `fill` must write all of it.
pub(crate) fn upload_later(
    gpu: &Gpu,
    size: u64,
    record: impl FnOnce(vk::CommandBuffer, vk::Buffer, u64),
    fill: impl FnOnce(&mut [u8]) + Send + 'static,
) -> Result<()> {
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    if pending.is_none() {
        *pending = Some(batch(gpu)?);
    }
    let b = pending.as_mut().expect("pending");
    let (buffer, offset, ptr) = reserve(gpu, b, size)?;
    record(b.cb, buffer, offset);
    let staging = Staging(ptr, size as usize);
    super::workers::spawn(&b.fills, move || {
        let staging = staging;
        // SAFETY: see [`Staging`].
        fill(unsafe { std::slice::from_raw_parts_mut(staging.0, staging.1) });
    });
    Ok(())
}

/// Whether work is recorded ahead of the next submission and not yet
/// submitted (what it writes and reads must live until that has run);
/// `None` while a batch taken by a thread ([`take`]) is not submitted yet.
/// Such a batch goes in that thread's submission, not in the next one
/// whatever thread makes it, so no timeline value is known by which it
/// has run: what it may use is let go of at a later look.
pub(crate) fn pending() -> Option<bool> {
    let pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    // (Taken under the same lock: none is between the two.)
    if !TAKEN.lock().unwrap_or_else(|e| e.into_inner()).1.is_empty() {
        return None;
    }
    Some(pending.is_some())
}

/// Waits for the fills of the pending batch (what [`take`] does before a
/// submission).
pub(crate) fn wait_fills() {
    let fills = PENDING.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|b| b.fills.clone());
    if let Some(f) = fills
        && f.left() > 0
    {
        super::timing::part(super::timing::Part::UploadWait, || super::workers::wait(&f));
    }
}

thread_local! {
    /// [`Fills`] alive on this thread.
    static FILLS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// While one lives on a thread, the uploads that thread asks for may have
/// their bytes written by the worker threads ([`upload_later`]); when the
/// last is dropped, the bytes are all in staging. A heap sync or a texture
/// recheck asks for hundreds of uploads while a scene streams in: the
/// title's memory is read during the same call as before, by several
/// threads, while the caller goes on with the slots.
pub(crate) struct Fills(());

pub(crate) fn fills() -> Fills {
    FILLS.with(|n| n.set(n.get() + 1));
    Fills(())
}

/// Whether a [`Fills`] lives on this thread.
pub(crate) fn filling() -> bool {
    FILLS.with(std::cell::Cell::get) > 0
}

impl Drop for Fills {
    fn drop(&mut self) {
        let left = FILLS.with(|n| {
            n.set(n.get() - 1);
            n.get()
        });
        if left == 0 {
            wait_fills();
        }
    }
}

/// The pending command buffer, ended, if anything was recorded: the caller
/// submits it in front of its own (and then calls [`submitted`]).
pub(crate) fn take(gpu: &Gpu) -> Option<Taken> {
    let (mut b, ticket) = {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let b = pending.take()?;
        // Numbered under the lock: in the order the batches were recorded.
        (b, Ticket::new())
    };
    // Its uploads on the transfer queue go now, and the graphics queue
    // waits for them just before this batch (`super::transfer`).
    if let Some(retire) = super::transfer::flush(gpu) {
        b.held.push(retire);
    }
    // What it copies is all in staging before it is submitted.
    if b.fills.left() > 0 {
        super::timing::part(super::timing::Part::UploadWait, || super::workers::wait(&b.fills));
    }
    if let Some((m, at)) = &mut b.marks {
        m.end(gpu, b.cb, *at, format!("{} MB of staging", b.bytes >> 20), "ahead");
    }
    // SAFETY: our command buffer, recorded under the lock and done with.
    if let Err(e) = unsafe { gpu.device.end_command_buffer(b.cb) } {
        tracing::error!("vulkan: ending the work ahead of a submission failed: {e}");
        std::process::exit(3);
    }
    Some(Taken(b, ticket))
}

/// Batches taken ([`take`]) and not yet submitted, by number, and the
/// next number. Between the two a batch is in no one's sight: the taker
/// waits for its staging to fill, then submits it in front of its own
/// work. [`taken_submitted`] waits for them.
static TAKEN: Mutex<(u64, std::collections::BTreeSet<u64>)> = Mutex::new((0, std::collections::BTreeSet::new()));
static TAKEN_GONE: std::sync::Condvar = std::sync::Condvar::new();

/// A taken batch's number, out of [`TAKEN`] when it is submitted (or, on
/// an error, given up).
struct Ticket(u64);

impl Ticket {
    fn new() -> Ticket {
        let mut t = TAKEN.lock().unwrap_or_else(|e| e.into_inner());
        let n = t.0;
        t.0 += 1;
        t.1.insert(n);
        Ticket(n)
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        TAKEN.lock().unwrap_or_else(|e| e.into_inner()).1.remove(&self.0);
        TAKEN_GONE.notify_all();
    }
}

/// Waits until every batch taken before now ([`take`], by any thread) is
/// submitted: a submission made after this runs behind them. Without it
/// [`super::record::flush_ahead`] found nothing pending while another
/// thread still held the uploads and layout changes recorded before it,
/// and work it then ran alone (a copy back) came before them.
/// Whether there were any (the caller then waits for them to run).
pub(crate) fn taken_submitted() -> bool {
    let mut t = TAKEN.lock().unwrap_or_else(|e| e.into_inner());
    let before = t.0;
    let some = t.1.first().is_some_and(|&n| n < before);
    while t.1.first().is_some_and(|&n| n < before) {
        t = TAKEN_GONE.wait(t).unwrap_or_else(|e| e.into_inner());
    }
    some
}

/// The work ahead of a submission, taken.
pub(crate) struct Taken(Batch, Ticket);

impl Taken {
    pub(crate) fn cb(&self) -> vk::CommandBuffer {
        self.0.cb
    }

    /// Submitted with timeline `value`: freed once that is reached.
    pub(crate) fn submitted(self, value: u64) {
        let Taken(mut b, ticket) = self;
        if let Some((m, _)) = b.marks.take() {
            // (The profiled frame waits for each of its submissions.)
            super::record::wait_for(gpu_of(), value);
            m.read(gpu_of());
        }
        RETIRED.lock().unwrap_or_else(|e| e.into_inner()).push_back((value, b));
        drop(ticket);
    }
}

/// A batch to record into: a free one (its staging buffers freed, its
/// pool reset), or a new one.
fn batch(gpu: &Gpu) -> Result<Batch> {
    let done = super::record::completed(gpu);
    {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        let mut free = FREE.lock().unwrap_or_else(|e| e.into_inner());
        while retired.front().is_some_and(|(v, _)| *v <= done) {
            let (_, mut b) = retired.pop_front().expect("front");
            // (Before the chunks are locked: what is held may give one back.)
            b.held.clear();
            for h in b.keep.drain(..) {
                h.destroy(gpu);
            }
            let mut chunks = CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
            chunks.extend(b.chunks.drain(..).map(Chunk));
            // Kept for reuse up to a cap; the rest freed (a loading burst
            // left every chunk it took mapped for good: system RAM).
            let keep = keep_chunks().min(chunks.len());
            for c in chunks.drain(keep..) {
                c.0.destroy(gpu);
            }
            drop(chunks);
            b.used = 0;
            b.bytes = 0;
            // SAFETY: the pool's command buffer has run (its value reached).
            unsafe { gpu.device.reset_command_pool(b.pool, vk::CommandPoolResetFlags::empty())? };
            free.push(b);
        }
    }
    let b = match FREE.lock().unwrap_or_else(|e| e.into_inner()).pop() {
        Some(b) => b,
        None => {
            let d = &gpu.device;
            // SAFETY: plain object creation on our device.
            unsafe {
                let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family), None)?;
                let cb = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))?[0];
                Batch { pool, cb, keep: Vec::new(), chunks: Vec::new(), used: 0, fills: super::workers::Group::new(), marks: None, bytes: 0, held: Vec::new() }
            }
        }
    };
    // SAFETY: a reset (or new) command buffer of ours.
    unsafe { gpu.device.begin_command_buffer(b.cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))? };
    // After everything submitted before.
    super::record::full_barrier(gpu, b.cb);
    let mut b = b;
    if super::profile::on()
        && let Some(mut m) = super::profile::Marks::new(gpu, b.cb)
        && let Some(at) = m.begin(gpu, b.cb)
    {
        b.marks = Some((m, at));
    }
    Ok(b)
}

/// The device (a batch exists only once there is one).
fn gpu_of() -> &'static Gpu {
    xl_vk::gpu().expect("device")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The staging kept for reuse: whole chunks, at least one.
    #[test]
    fn staging_kept_is_whole_chunks() {
        assert_eq!(keep_of(256 << 20), 8);
        assert_eq!(keep_of(64 << 20), 2);
        assert_eq!(keep_of(0), 1);
        assert_eq!(keep_of(CHUNK + 1), 1);
    }
}
