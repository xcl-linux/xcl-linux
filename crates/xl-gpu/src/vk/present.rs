//! Presentation: the title's presented texture, scaled into a swapchain of
//! our window (made on first use, remade when the window's size changes).

use std::sync::Mutex;

use anyhow::{Result, anyhow};
use xl_vk::Gpu;
use xl_vk::ash::vk::{self, Handle};

use crate::object::This;

struct Chain {
    surface: vk::SurfaceKHR,
    swapchain: vk::SwapchainKHR,
    images: Vec<vk::Image>,
    extent: vk::Extent2D,
    format: vk::Format,
    pool: vk::CommandPool,
    cb: vk::CommandBuffer,
    acquired: vk::Semaphore,
    done: Vec<vk::Semaphore>,
    fence: vk::Fence,
    surface_fn: xl_vk::ash::khr::surface::Instance,
    swapchain_fn: xl_vk::ash::khr::swapchain::Device,
}

// SAFETY: used under its lock only.
unsafe impl Send for Chain {}

static CHAIN: Mutex<Option<Chain>> = Mutex::new(None);

fn present_mode(chain_modes: &[vk::PresentModeKHR]) -> vk::PresentModeKHR {
    // `XEL_VSYNC=1`: FIFO; else the lowest latency the surface has.
    if std::env::var_os("XEL_VSYNC").is_some() {
        return vk::PresentModeKHR::FIFO;
    }
    for m in [vk::PresentModeKHR::MAILBOX, vk::PresentModeKHR::IMMEDIATE] {
        if chain_modes.contains(&m) {
            return m;
        }
    }
    vk::PresentModeKHR::FIFO
}

fn make(gpu: &Gpu, old: Option<Chain>) -> Result<Chain> {
    let surface_fn = xl_vk::ash::khr::surface::Instance::new(&gpu.entry, &gpu.instance);
    let swapchain_fn = xl_vk::ash::khr::swapchain::Device::new(&gpu.instance, &gpu.device);
    let d = &gpu.device;
    // SAFETY: Vulkan objects of our device and window; the old chain's are
    // destroyed once the new one is made.
    unsafe {
        let surface = match &old {
            Some(o) => o.surface,
            None => {
                let raw = xl_window::vulkan_surface(gpu.instance.handle().as_raw() as usize).ok_or_else(|| anyhow!("no surface for the window"))?;
                vk::SurfaceKHR::from_raw(raw)
            }
        };
        if !surface_fn.get_physical_device_surface_support(gpu.physical, gpu.family, surface)? {
            anyhow::bail!("the queue cannot present to the window");
        }
        let caps = surface_fn.get_physical_device_surface_capabilities(gpu.physical, surface)?;
        let formats = surface_fn.get_physical_device_surface_formats(gpu.physical, surface)?;
        let modes = surface_fn.get_physical_device_surface_present_modes(gpu.physical, surface)?;
        let format = formats
            .iter()
            .find(|f| f.format == vk::Format::B8G8R8A8_UNORM || f.format == vk::Format::R8G8B8A8_UNORM)
            .or(formats.first())
            .copied()
            .ok_or_else(|| anyhow!("the surface has no formats"))?;
        let (w, h) = xl_window::size();
        let extent = if caps.current_extent.width != u32::MAX {
            caps.current_extent
        } else {
            vk::Extent2D {
                width: w.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
                height: h.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
            }
        };
        let count = (caps.min_image_count + 1).min(if caps.max_image_count == 0 { u32::MAX } else { caps.max_image_count });
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(count)
            .image_format(format.format)
            .image_color_space(format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(present_mode(&modes))
            .clipped(true)
            .old_swapchain(old.as_ref().map_or(vk::SwapchainKHR::null(), |o| o.swapchain));
        let swapchain = swapchain_fn.create_swapchain(&info, None)?;
        let images = swapchain_fn.get_swapchain_images(swapchain)?;
        let (pool, cb, acquired, fence) = match &old {
            Some(o) => (o.pool, o.cb, o.acquired, o.fence),
            None => {
                let pool = d.create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )?;
                let cb = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1))?[0];
                let acquired = d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?;
                let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
                (pool, cb, acquired, fence)
            }
        };
        if let Some(o) = &old {
            // The device's queues are the caller's to hold while it idles
            // (other threads submit and bind under this lock).
            {
                let _q = gpu.queue.lock().unwrap_or_else(|e| e.into_inner());
                d.device_wait_idle()?;
            }
            for s in &o.done {
                d.destroy_semaphore(*s, None);
            }
            swapchain_fn.destroy_swapchain(o.swapchain, None);
        }
        let mut done = Vec::new();
        for _ in &images {
            done.push(d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None)?);
        }
        tracing::info!(?extent, format = ?format.format, mode = ?present_mode(&modes), images = images.len(), "vulkan: swapchain");
        Ok(Chain { surface, swapchain, images, extent, format: format.format, pool, cb, acquired, done, fence, surface_fn, swapchain_fn })
    }
}

fn image_barrier(gpu: &Gpu, cb: vk::CommandBuffer, image: vk::Image, from: vk::ImageLayout, to: vk::ImageLayout) {
    let b = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)
        .dst_access_mask(vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE)
        .old_layout(from)
        .new_layout(to)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(1))];
    // SAFETY: recording into `cb`.
    unsafe { gpu.device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&b)) };
}

/// Shows texture resource `resource` in the window.
/// Whether a present's copy is waited for at the next present, not in its
/// own: only with `XEL_VK_PRESENT_WAIT=later` (not yet compared on screen;
/// by default it is waited for in its own present, as before).
///
/// The copy runs behind whatever the GPU still has of the frame: the
/// title's thread stood up to 10 ms in its present for it (a scene
/// change, run fps-tl6), with its next frame's lists not yet given. The
/// wait only frees the chain's command buffer and semaphores for the next
/// present, which now waits itself if it comes that early: the same copy
/// of the same image is shown.
fn wait_later() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // With `XEL_VK_OVERLAP=1` the GPU has the next frame's parts behind the
    // copy: waited for in the present, the title's thread would wait for
    // them (and only then write the value they wait for). Later there
    // unless `XEL_VK_PRESENT_WAIT` says otherwise.
    *ON.get_or_init(|| match std::env::var("XEL_VK_PRESENT_WAIT") {
        Ok(v) => v.trim() == "later",
        Err(_) => super::record::overlap(),
    })
}

/// A present's copy was submitted and not waited for yet ([`wait_later`]).
static COPYING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Waits for the last present's copy, if it was not waited for: before
/// the chain's command buffer, semaphores or images are used again or
/// destroyed.
fn settle(gpu: &Gpu, c: &Chain) -> Result<()> {
    if COPYING.swap(false, std::sync::atomic::Ordering::AcqRel) {
        // SAFETY: the chain's fence, given to the copy's submission.
        unsafe {
            gpu.device.wait_for_fences(&[c.fence], true, u64::MAX)?;
            gpu.device.reset_fences(&[c.fence])?;
        }
    }
    Ok(())
}

pub(crate) fn show(gpu: &Gpu, resource: This) -> Result<()> {
    if xl_window::window().is_null() {
        super::once("present-nowin", format_args!("present: no window yet"));
        return Ok(());
    }
    let Some(source) = super::images::of_resource(gpu, resource) else {
        super::once("present-noimg", format_args!("present: the presented resource {resource:?} has no image"));
        return Ok(());
    };
    let mut guard = CHAIN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(c) = guard.as_ref() {
        settle(gpu, c)?;
    }
    let (w, h) = xl_window::size();
    let stale = guard.as_ref().is_some_and(|c| c.extent.width != w || c.extent.height != h);
    if guard.is_none() || stale {
        let old = guard.take();
        *guard = Some(make(gpu, old)?);
    }
    let c = guard.as_mut().expect("chain");
    let d = &gpu.device;
    // SAFETY: our swapchain, command buffer and sync objects; one present at
    // a time under the lock, each waited for.
    unsafe {
        let acquired = super::timing::spotted(super::timing::Spot::Acquire, || c.swapchain_fn.acquire_next_image(c.swapchain, 1_000_000_000, c.acquired, vk::Fence::null()));
        let index = match acquired {
            Ok((i, _)) => i,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                let old = guard.take();
                *guard = Some(make(gpu, old)?);
                return Ok(());
            }
            Err(e) => {
                // A timeout here after a failed present means the chain
                // lost its images: remade.
                if e != vk::Result::TIMEOUT && e != vk::Result::NOT_READY || FAILED.load(std::sync::atomic::Ordering::Relaxed) {
                    failed(gpu, &mut guard, "acquiring an image", e);
                }
                return Err(e.into());
            }
        };
        let step = std::cell::Cell::new("recording the copy");
        let res = (|| -> std::result::Result<(), vk::Result> {
        super::timing::event("present: image acquired", u64::from(index), 0);
        let target = c.images[index as usize];
        d.reset_command_buffer(c.cb, vk::CommandBufferResetFlags::empty())?;
        d.begin_command_buffer(c.cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
        image_barrier(gpu, c.cb, target, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        let sub = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
        let src_end = vk::Offset3D { x: source.extent.width as i32, y: source.extent.height as i32, z: 1 };
        let dst_end = vk::Offset3D { x: c.extent.width as i32, y: c.extent.height as i32, z: 1 };
        let region = vk::ImageBlit::default()
            .src_subresource(sub)
            .src_offsets([vk::Offset3D::default(), src_end])
            .dst_subresource(sub)
            .dst_offsets([vk::Offset3D::default(), dst_end]);
        if source.aspect() == vk::ImageAspectFlags::COLOR {
            d.cmd_blit_image(c.cb, source.image, vk::ImageLayout::GENERAL, target, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region], vk::Filter::LINEAR);
        }
        image_barrier(gpu, c.cb, target, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::PRESENT_SRC_KHR);
        d.end_command_buffer(c.cb)?;
        let waits = [c.acquired];
        let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
        let cbs = [c.cb];
        let signals = [c.done[index as usize]];
        let submit = vk::SubmitInfo::default().wait_semaphores(&waits).wait_dst_stage_mask(&stages).command_buffers(&cbs).signal_semaphores(&signals);
        let q = gpu.queue.lock().unwrap_or_else(|e| e.into_inner());
        step.set("submitting the copy");
        d.queue_submit(*q, &[submit], c.fence)?;
        let swapchains = [c.swapchain];
        let indices = [index];
        step.set("presenting");
        let shown = c.swapchain_fn.queue_present(*q, &vk::PresentInfoKHR::default().wait_semaphores(&signals).swapchains(&swapchains).image_indices(&indices));
        drop(q);
        step.set("waiting for the copy");
        super::timing::event("present: queued", 0, 0);
        if wait_later() {
            COPYING.store(true, std::sync::atomic::Ordering::Release);
        } else {
            super::timing::spotted(super::timing::Spot::CopyWait, || d.wait_for_fences(&[c.fence], true, u64::MAX))?;
            super::timing::event("present: the GPU ran the copy", 0, 0);
            d.reset_fences(&[c.fence])?;
        }
        match shown {
            Ok(false) => Ok(()),
            Ok(true) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => Err(vk::Result::ERROR_OUT_OF_DATE_KHR),
            Err(e) => {
                step.set("presenting");
                Err(e)
            }
        }
        })();
        match res {
            Ok(()) => FAILED.store(false, std::sync::atomic::Ordering::Relaxed),
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) if step.get() == "waiting for the copy" => {
                settle(gpu, guard.as_ref().expect("chain"))?;
                let old = guard.take();
                *guard = Some(make(gpu, old)?);
            }
            Err(e) => {
                failed(gpu, &mut guard, step.get(), e);
                return Err(e.into());
            }
        }
    }
    Ok(())
}

/// A present failed since the last one that worked.
static FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// After a present step failed with an image acquired (or acquiring timed
/// out after such a failure): the image was never given back and the
/// acquire semaphore may stay signalled, so every later acquire waited its
/// full second (run 18:42, "a device memory allocation has failed" at a
/// loading screen, then 1 fps for good). The chain is remade with a new
/// acquire semaphore; each failure is logged.
fn failed(gpu: &Gpu, guard: &mut Option<Chain>, step: &str, e: vk::Result) {
    FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
    static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n <= 20 || n.is_power_of_two() {
        let free_mb = super::images::heap_free(gpu, 0).map(|b| b >> 20);
        let images_mb = super::images::live_bytes() >> 20;
        tracing::warn!(step, error = %e, failures = n, ?free_mb, images_mb, "vulkan: a present failed; the swapchain is remade");
    }
    let Some(mut c) = guard.take() else { return };
    COPYING.store(false, std::sync::atomic::Ordering::Release);
    let d = &gpu.device;
    // SAFETY: our chain's objects; the device is idle before they go.
    unsafe {
        {
            let _q = gpu.queue.lock().unwrap_or_else(|e| e.into_inner());
            let _ = d.device_wait_idle();
        }
        let _ = d.reset_fences(&[c.fence]);
        if let Ok(s) = d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) {
            d.destroy_semaphore(c.acquired, None);
            c.acquired = s;
        }
    }
    match make(gpu, Some(c)) {
        Ok(new) => *guard = Some(new),
        Err(e) => tracing::warn!(error = %e, "vulkan: the swapchain could not be remade; the next present tries again"),
    }
}

/// `XEL_VK_SHOT=<dir>`: the presented image of frames 64, 256, 1024 and
/// 2048 written as `<dir>/frame-<n>.ppm` (scaled to 1280 wide), for checking
/// the picture without a screen.
pub(crate) fn shot(gpu: &Gpu, resource: This, frame: u64) {
    // `XEL_CONTROL=<dir>`: a file `<dir>/shot` asks for the next presented
    // image, written as `<dir>/screen.ppm` (1280 wide), then the file goes.
    if let Some(dir) = std::env::var_os("XEL_CONTROL") {
        let ask = std::path::Path::new(&dir).join("shot");
        if ask.exists()
            && let Some(source) = super::images::of_resource(gpu, resource)
            && source.aspect() == vk::ImageAspectFlags::COLOR
        {
            let _ = std::fs::remove_file(&ask);
            let (w, h) = (1280u32, (1280 * source.extent.height / source.extent.width.max(1)).max(1));
            let out = std::path::Path::new(&dir).join("screen.ppm");
            let part = std::path::Path::new(&dir).join("screen.ppm.part");
            if write_shot(gpu, &source, w, h, &part).is_ok() {
                let _ = std::fs::rename(&part, &out);
            }
            tracing::info!(frame, "control: the screen written");
        }
    }
    let Some(dir) = std::env::var_os("XEL_VK_SHOT") else { return };
    let every: u64 = std::env::var("XEL_VK_SHOT_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    // `XEL_VK_SHOT_RANGE=<first>-<last>`: every frame of that range too.
    let ranged = std::env::var("XEL_VK_SHOT_RANGE").ok().and_then(|v| {
        let (a, b) = v.split_once('-')?;
        Some((a.trim().parse::<u64>().ok()?, b.trim().parse::<u64>().ok()?))
    });
    let in_range = ranged.is_some_and(|(a, b)| (a..=b).contains(&frame));
    if !in_range && !matches!(frame, 64 | 256 | 1024 | 2048 | 4096 | 8192) && !(every > 0 && frame % every == 0) {
        return;
    }
    let Some(source) = super::images::of_resource(gpu, resource) else { return };
    if source.aspect() != vk::ImageAspectFlags::COLOR {
        return;
    }
    let (w, h) = (1280u32, (1280 * source.extent.height / source.extent.width.max(1)).max(1));
    if std::env::var("XEL_VK_SHOT_ALL").is_ok_and(|v| v.split(',').any(|f| f.trim().parse::<u64>() == Ok(frame))) {
        let passes = super::record::PASSES.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default();
        for i in super::images::all_of_resources() {
            if i.aspect() != vk::ImageAspectFlags::COLOR || i.kind != vk::ImageType::TYPE_2D {
                continue;
            }
            let n = passes.get(&i.image.as_raw()).copied().unwrap_or(0);
            let (w, h) = (i.extent.width.min(640), (i.extent.height * i.extent.width.min(640) / i.extent.width.max(1)).max(1));
            for layer in 0..i.layers.min(4) {
                for mip in 0..i.mips.min(4) {
                    let path = std::path::Path::new(&dir).join(format!("f{frame}-img-{:x}-{}x{}-{:?}-p{n}-l{layer}-m{mip}.ppm", i.image.as_raw(), i.extent.width, i.extent.height, i.format));
                    let _ = write_shot_at(gpu, &i, w, h, &path, mip, layer);
                }
            }
        }
    }
    // `XEL_VK_RAW=<W>x<H>`: each image of that size's texels as they are
    // (mip 0, layer 0, four bytes a texel), in `f<frame>-raw-<image>-<format>.bin`.
    if let Some((rw, rh)) = std::env::var("XEL_VK_RAW").ok().and_then(|v| {
        let (a, b) = v.split_once('x')?;
        Some((a.trim().parse::<u32>().ok()?, b.trim().parse::<u32>().ok()?))
    }) {
        for i in super::images::all_of_resources() {
            if (i.extent.width, i.extent.height) != (rw, rh) || i.kind != vk::ImageType::TYPE_2D || i.aspect() != vk::ImageAspectFlags::COLOR {
                continue;
            }
            if let Ok(bytes) = raw_bytes(gpu, &i) {
                let path = std::path::Path::new(&dir).join(format!("f{frame}-raw-{:x}-{:?}.bin", i.image.as_raw(), i.format));
                let _ = std::fs::write(path, bytes);
            }
        }
    }
    let path = std::path::Path::new(&dir).join(format!("frame-{frame}.ppm"));
    if let Err(e) = write_shot(gpu, &source, w, h, &path) {
        tracing::warn!("vulkan: shot of frame {frame} failed: {e:#}");
    } else {
        let passes = super::record::PASSES.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default();
        let mine = passes.get(&source.image.as_raw()).copied().unwrap_or(0);
        let mut top: Vec<_> = passes.into_iter().collect();
        top.sort_by(|a, b| b.1.cmp(&a.1));
        top.truncate(8);
        let top: Vec<String> = top.iter().map(|(i, n)| format!("{i:x}:{n}")).collect();
        tracing::info!(path = %path.display(), format = ?source.format, written = source.written.load(std::sync::atomic::Ordering::Relaxed), image = format_args!("{:x}", source.image.as_raw()), extent = ?source.extent, passes = mine, ?top, "vulkan: presented image written");
    }
}

/// The image of `resource` at its own size, as a PPM at `path` (a
/// benchmark's last frame); its width and height.
pub(crate) fn shot_whole(gpu: &Gpu, resource: This, path: &std::path::Path) -> Result<(u32, u32)> {
    let source = super::images::of_resource(gpu, resource).ok_or_else(|| anyhow!("no image for the presented plane"))?;
    let (w, h) = (source.extent.width, source.extent.height);
    write_shot(gpu, &source, w, h, path)?;
    Ok((w, h))
}

fn write_shot(gpu: &Gpu, source: &super::images::Image, w: u32, h: u32, path: &std::path::Path) -> Result<()> {
    write_shot_at(gpu, source, w, h, path, 0, 0)
}

/// A checksum of `source` (mip 0, layer 0) read back at 160 pixels wide,
/// and that picture as a PPM (`XEL_VK_WRITER`).
pub(crate) fn image_sum(gpu: &Gpu, source: &super::images::Image) -> Option<(u64, Vec<u8>)> {
    let w = source.extent.width.min(160);
    let h = (source.extent.height * w / source.extent.width.max(1)).max(1);
    let bytes = shot_bytes(gpu, source, w, h, 0, 0).ok()?;
    let mut sum = 0xcbf29ce484222325u64;
    for b in &bytes {
        sum = (sum ^ u64::from(*b)).wrapping_mul(0x100000001b3);
    }
    Some((sum, bytes))
}

fn write_shot_at(gpu: &Gpu, source: &super::images::Image, w: u32, h: u32, path: &std::path::Path, mip: u32, layer: u32) -> Result<()> {
    std::fs::write(path, shot_bytes(gpu, source, w, h, mip, layer)?)?;
    Ok(())
}

/// Mip 0, layer 0 of `image` as its texels are (`XEL_VK_RAW`: diagnostics).
pub(crate) fn raw_bytes(gpu: &Gpu, image: &super::images::Image) -> Result<Vec<u8>> {
    let (w, h) = (image.extent.width, image.extent.height);
    use vk::Format as F;
    // Depth images: the stencil aspect if they have one (a byte a texel),
    // else the depth (diagnostics: which pixels a stencil marks).
    // `XEL_VK_SNAP_DEPTH=1`: the depth plane of those too.
    let depth_plane = std::env::var("XEL_VK_SNAP_DEPTH").is_ok_and(|v| v == "1");
    let (aspect, texel) = if super::formats::has_stencil(image.format) && depth_plane {
        (vk::ImageAspectFlags::DEPTH, if image.format == F::D16_UNORM_S8_UINT { 2 } else { 4 })
    } else if super::formats::has_stencil(image.format) {
        (vk::ImageAspectFlags::STENCIL, 1)
    } else if super::formats::is_depth(image.format) {
        (vk::ImageAspectFlags::DEPTH, if image.format == F::D16_UNORM { 2 } else { 4 })
    } else {
        (vk::ImageAspectFlags::COLOR, 0)
    };
    let texel: u64 = if texel != 0 { texel } else { match image.format {
        F::R16G16B16A16_SFLOAT | F::R16G16B16A16_UNORM | F::R16G16B16A16_UINT | F::R32G32_SFLOAT | F::R32G32_UINT => 8,
        F::R32G32B32A32_SFLOAT | F::R32G32B32A32_UINT => 16,
        F::R16_SFLOAT | F::R16_UNORM | F::R16_UINT | F::R8G8_UNORM => 2,
        F::R8_UNORM | F::R8_UINT => 1,
        _ => 4,
    } };
    // (A 3D image: every slice, one after the other.)
    let d = image.extent.depth.max(1);
    let bytes = u64::from(w) * u64::from(h) * u64::from(d) * texel;
    let host = gpu.host_buffer(bytes, vk::BufferUsageFlags::TRANSFER_DST)?;
    let copy = vk::BufferImageCopy::default()
        .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1))
        .image_extent(vk::Extent3D { width: w, height: h, depth: d });
    let ran = gpu.run_once(|cb| {
        super::record::full_barrier(gpu, cb);
        // SAFETY: a copy out of our image, in GENERAL layout.
        unsafe { gpu.device.cmd_copy_image_to_buffer(cb, image.image, vk::ImageLayout::GENERAL, host.buffer, &[copy]) };
        super::record::full_barrier(gpu, cb);
    });
    let out = ran.map(|()| host.bytes().to_vec());
    host.destroy(gpu);
    out
}

/// `source`'s mip and layer scaled to `w` x `h`, as a PPM.
pub(crate) fn shot_bytes(gpu: &Gpu, source: &super::images::Image, w: u32, h: u32, mip: u32, layer: u32) -> Result<Vec<u8>> {
    let d = &gpu.device;
    let host = gpu.host_buffer(u64::from(w * h * 4), vk::BufferUsageFlags::TRANSFER_DST)?;
    // SAFETY: a temporary image of ours, used by one waited-for submission.
    unsafe {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC);
        let image = d.create_image(&info, None)?;
        let req = d.get_image_memory_requirements(image);
        let ty = gpu.memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or_else(|| anyhow!("no memory type"))?;
        let memory = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty), None)?;
        d.bind_image_memory(image, memory, 0)?;
        gpu.run_once(|cb| {
            image_barrier(gpu, cb, image, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            let sub = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
            let src = sub.mip_level(mip).base_array_layer(layer);
            let region = vk::ImageBlit::default()
                .src_subresource(src)
                .src_offsets([vk::Offset3D::default(), vk::Offset3D { x: (source.extent.width >> mip).max(1) as i32, y: (source.extent.height >> mip).max(1) as i32, z: 1 }])
                .dst_subresource(sub)
                .dst_offsets([vk::Offset3D::default(), vk::Offset3D { x: w as i32, y: h as i32, z: 1 }]);
            d.cmd_blit_image(cb, source.image, vk::ImageLayout::GENERAL, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region], vk::Filter::LINEAR);
            image_barrier(gpu, cb, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            let copy = vk::BufferImageCopy::default().image_subresource(sub).image_extent(vk::Extent3D { width: w, height: h, depth: 1 });
            d.cmd_copy_image_to_buffer(cb, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, host.buffer, &[copy]);
        })?;
        let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
        out.extend(host.bytes().chunks(4).flat_map(|p| [p[0], p[1], p[2]]));
        d.destroy_image(image, None);
        d.free_memory(memory, None);
        host.destroy(gpu);
        Ok(out)
    }
}
