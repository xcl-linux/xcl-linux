//! Texture uploads on a transfer-only queue (`XEL_VK_TRANSFER_QUEUE=1`,
//! off by default): RADV's SDMA engines (`RADV_EXPERIMENTAL=transfer_queue`,
//! asked for by `xl_vk`), which copy while the graphics queue draws. The
//! idea is LarpCity's (`LARP_RADV_TRANSFER_QUEUE`, docs/troubleshooting-
//! and-crashes.md §4, larpcity/larp, GPL-3.0-or-later: ~2x frame time
//! reported on an RX 7900 XTX through vkd3d-proton); the code is ours.
//!
//! What goes there: the first upload of a texture prepared ahead
//! (`texahead`, [`super::images::prepare`]) whose copies cover every
//! subresource. Its image is new: nothing on the graphics queue has used
//! it, so the transfer queue needs to wait for nothing (no write after
//! read), and its zero clear (which a transfer queue cannot record) is
//! not needed. Anything else (later uploads into images the GPU may be
//! reading, partial ones) stays on the graphics queue, ahead of the next
//! submission ([`super::ahead`]).
//!
//! Order and ownership (the images are `EXCLUSIVE`, so they keep their
//! compression):
//! * transfer queue: `UNDEFINED` to `GENERAL`, the copies, a release to
//!   the graphics family; the batch signals our timeline semaphore;
//! * graphics queue, when the work ahead is taken for a submission
//!   ([`super::ahead::take`] calls [`flush`]): a command buffer that waits
//!   for that value and acquires every image of the batch, submitted just
//!   before the submission the work ahead goes with. What uses the images
//!   is recorded into that submission or a later one.
//! * The command buffers, and the staging the copies read (held by the
//!   work ahead), are let go of once the graphics timeline passes that
//!   submission, which waited for the transfer.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use anyhow::Result;
use xl_vk::Gpu;
use xl_vk::ash::vk;

use super::images::Image;

/// A command buffer and its pool.
#[derive(Clone, Copy)]
struct Cb {
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
}

/// The transfer work being recorded: its command buffer, the images it
/// hands to the graphics queue, and the staging bytes it copies.
struct Pending {
    cb: Cb,
    images: Vec<(vk::Image, vk::ImageSubresourceRange)>,
    bytes: u64,
}

// SAFETY: plain handles, used under the locks below.
unsafe impl Send for Pending {}
unsafe impl Send for Cb {}

static PENDING: Mutex<Option<Pending>> = Mutex::new(None);
/// Free command buffers of the transfer family, and of the graphics one.
static FREE: Mutex<(Vec<Cb>, Vec<Cb>)> = Mutex::new((Vec::new(), Vec::new()));
/// The value the transfer queue signalled last.
static SIGNALLED: AtomicU64 = AtomicU64::new(0);
/// Counts since the start: uploads, bytes, batches submitted.
pub(crate) static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Our timeline semaphore, signalled by the transfer queue.
fn semaphore(gpu: &Gpu) -> vk::Semaphore {
    static SEM: OnceLock<u64> = OnceLock::new();
    let raw = *SEM.get_or_init(|| {
        let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        // SAFETY: plain object creation on our device.
        let s = unsafe { gpu.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None) }.expect("a timeline semaphore");
        vk::Handle::as_raw(s)
    });
    vk::Handle::from_raw(raw)
}

/// A command buffer of `family` begun (`transfer`: the transfer family's).
fn begin(gpu: &Gpu, transfer: bool) -> Result<Cb> {
    let family = if transfer { gpu.transfer.as_ref().expect("a transfer queue").0 } else { gpu.family };
    let free = {
        let mut f = FREE.lock().unwrap_or_else(|e| e.into_inner());
        if transfer { f.0.pop() } else { f.1.pop() }
    };
    let d = &gpu.device;
    // SAFETY: plain object creation, a reset command buffer of ours.
    unsafe {
        let c = match free {
            Some(c) => c,
            None => {
                let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None)?;
                let cb = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))?[0];
                Cb { pool, cb }
            }
        };
        d.begin_command_buffer(c.cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
        Ok(c)
    }
}

/// Command buffers of a flushed batch: back among the free ones (reset)
/// when dropped, which the work ahead does once its submission has run.
struct Retire {
    transfer: Cb,
    graphics: Cb,
}

impl Drop for Retire {
    fn drop(&mut self) {
        let Ok(gpu) = xl_vk::gpu() else { return };
        // SAFETY: their submissions have run (the graphics timeline passed
        // the one that waited for the transfer).
        unsafe {
            let _ = gpu.device.reset_command_pool(self.transfer.pool, vk::CommandPoolResetFlags::empty());
            let _ = gpu.device.reset_command_pool(self.graphics.pool, vk::CommandPoolResetFlags::empty());
        }
        let mut f = FREE.lock().unwrap_or_else(|e| e.into_inner());
        f.0.push(self.transfer);
        f.1.push(self.graphics);
    }
}

/// Records the first upload of the new `image` on the transfer queue:
/// `copies` from `buffer` at `base` (each copy's offset from there), which
/// must cover all of it; `bytes` of staging. False (nothing recorded): no transfer queue, or
/// the image was made ready already; the caller records it as before.
///
/// Called with the work ahead's lock held ([`super::ahead::record_holding`],
/// which holds the staging), so the batch it lands in is flushed with
/// that work.
pub(crate) fn upload_fresh(gpu: &Gpu, image: &Image, buffer: vk::Buffer, base: u64, copies: &[vk::BufferImageCopy], bytes: u64) -> bool {
    let Some((family, _)) = gpu.transfer.as_ref() else { return false };
    if copies.is_empty() || image.ready.swap(true, Ordering::AcqRel) {
        return false;
    }
    let mut g = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    if g.is_none() {
        match begin(gpu, true) {
            Ok(cb) => *g = Some(Pending { cb, images: Vec::new(), bytes: 0 }),
            Err(e) => {
                tracing::warn!("vulkan: no transfer command buffer: {e}");
                image.ready.store(false, Ordering::Release);
                return false;
            }
        }
    }
    let p = g.as_mut().expect("pending");
    let range = image.range();
    let copies: Vec<vk::BufferImageCopy> = copies
        .iter()
        .map(|c| {
            let mut c = *c;
            c.buffer_offset += base;
            c
        })
        .collect();
    let first = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::NONE)
        .dst_stage_mask(vk::PipelineStageFlags2::COPY)
        .dst_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .old_layout(vk::ImageLayout::UNDEFINED)
        .new_layout(vk::ImageLayout::GENERAL)
        .image(image.image)
        .subresource_range(range)];
    let release = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COPY)
        .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::NONE)
        .old_layout(vk::ImageLayout::GENERAL)
        .new_layout(vk::ImageLayout::GENERAL)
        .src_queue_family_index(*family)
        .dst_queue_family_index(gpu.family)
        .image(image.image)
        .subresource_range(range)];
    let d = &gpu.device;
    // SAFETY: recording into our transfer command buffer; the image is
    // new and used nowhere else yet.
    unsafe {
        d.cmd_pipeline_barrier2(p.cb.cb, &vk::DependencyInfo::default().image_memory_barriers(&first));
        d.cmd_copy_buffer_to_image(p.cb.cb, buffer, image.image, vk::ImageLayout::GENERAL, &copies);
        d.cmd_pipeline_barrier2(p.cb.cb, &vk::DependencyInfo::default().image_memory_barriers(&release));
    }
    p.images.push((image.image, range));
    p.bytes += bytes;
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    COUNTS[1].fetch_add(bytes, Ordering::Relaxed);
    true
}

/// Submits the pending transfer batch, then on the graphics queue the
/// wait for it and the images' acquisition (from [`super::ahead::take`],
/// before its caller submits the work ahead): what to hold until that
/// submission has run, if anything was pending.
pub(crate) fn flush(gpu: &Gpu) -> Option<Box<dyn Send>> {
    let p = PENDING.lock().unwrap_or_else(|e| e.into_inner()).take()?;
    let (family, queue) = gpu.transfer.as_ref().expect("a transfer queue");
    let d = &gpu.device;
    let sem = semaphore(gpu);
    let graphics = match begin(gpu, false) {
        Ok(c) => c,
        Err(e) => fatal(&e.to_string()),
    };
    let acquire: Vec<vk::ImageMemoryBarrier2> = p
        .images
        .iter()
        .map(|&(image, range)| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
                .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
                .old_layout(vk::ImageLayout::GENERAL)
                .new_layout(vk::ImageLayout::GENERAL)
                .src_queue_family_index(*family)
                .dst_queue_family_index(gpu.family)
                .image(image)
                .subresource_range(range)
        })
        .collect();
    // SAFETY: our command buffers and queues (each under its lock), the
    // timeline's values in order under the transfer queue's lock.
    unsafe {
        if let Err(e) = d.end_command_buffer(p.cb.cb) {
            fatal(&e.to_string());
        }
        d.cmd_pipeline_barrier2(graphics.cb, &vk::DependencyInfo::default().image_memory_barriers(&acquire));
        if let Err(e) = d.end_command_buffer(graphics.cb) {
            fatal(&e.to_string());
        }
        let value = {
            let q = queue.lock().unwrap_or_else(|e| e.into_inner());
            let value = SIGNALLED.load(Ordering::Relaxed) + 1;
            let values = [value];
            let sems = [sem];
            let cbs = [p.cb.cb];
            let mut info = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&values);
            if let Err(e) = d.queue_submit(*q, &[vk::SubmitInfo::default().command_buffers(&cbs).signal_semaphores(&sems).push_next(&mut info)], vk::Fence::null()) {
                fatal(&e.to_string());
            }
            SIGNALLED.store(value, Ordering::Release);
            value
        };
        let q = gpu.queue.lock().unwrap_or_else(|e| e.into_inner());
        let values = [value];
        let sems = [sem];
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let cbs = [graphics.cb];
        let mut info = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&values);
        if let Err(e) = d.queue_submit(*q, &[vk::SubmitInfo::default().wait_semaphores(&sems).wait_dst_stage_mask(&stages).command_buffers(&cbs).push_next(&mut info)], vk::Fence::null()) {
            fatal(&e.to_string());
        }
    }
    COUNTS[2].fetch_add(1, Ordering::Relaxed);
    let _ = p.bytes;
    Some(Box::new(Retire { transfer: p.cb, graphics }))
}

fn fatal(e: &str) -> ! {
    tracing::error!("vulkan: the transfer queue's uploads failed: {e}");
    eprintln!("xel-linux: vulkan: the transfer queue's uploads failed: {e}");
    std::process::exit(3);
}

/// The counts, for the log (uploads, bytes, batches), since the last call.
pub(crate) fn counts_since() -> [u64; 3] {
    static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    std::array::from_fn(|k| {
        let now = COUNTS[k].load(Ordering::Relaxed);
        now - LAST[k].swap(now, Ordering::Relaxed)
    })
}
