//! The title's memory on the Vulkan device: pool chunks are sealed memfds
//! imported into the space ([`xl_vk::space::Space`]; by udmabuf or as host
//! pointers, `XEL_HOST_MEMORY`), and every page the
//! title maps is bound there at `va - SPACE.0`, so a GPU address of the
//! console is the space's address plus that offset.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use xl_nt::um::{self, Event, GRANULE, SPACE};
use xl_vk::space::{Space, sealed_memfd};

struct Shared {
    space: Space,
    /// Pool chunk file → its index in the space.
    chunks: Mutex<HashMap<i32, usize>>,
}

static SHARED: OnceLock<Shared> = OnceLock::new();

// Title allocations are kept inside the GPU's pieces (`um::reserve`).
const _: () = assert!(um::GPU_PIECE as u64 == xl_vk::space::PIECE);

/// The space, once [`install`] made it.
pub fn space() -> Option<&'static Space> {
    SHARED.get().map(|s| &s.space)
}

/// The GPU address of the title's `va`.
/// Where the pool page at title address `va` lies on the GPU: the
/// space's index of its chunk, and its offset there.
pub(crate) fn page_on_gpu(va: usize) -> Option<(usize, u64)> {
    let s = SHARED.get()?;
    let (fd, offset) = um::page_place(um::page_at(va)?);
    let chunk = *s.chunks.lock().unwrap_or_else(|e| e.into_inner()).get(&fd)?;
    Some((chunk, offset as u64))
}

pub fn gpu_address(va: usize) -> Option<u64> {
    let s = space()?;
    (SPACE.0..SPACE.1).contains(&va).then(|| s.address + (va - SPACE.0) as u64)
}

struct Provider;

impl um::Provider for Provider {
    fn chunk(&self, index: usize, len: usize) -> Option<i32> {
        let s = SHARED.get()?;
        let fd = sealed_memfd(&format!("xel-pool-{index}"), len).ok()?;
        let gpu = xl_vk::gpu().ok()?;
        match s.space.import(gpu, fd, len as u64) {
            Ok(i) => {
                s.chunks.lock().unwrap_or_else(|e| e.into_inner()).insert(fd, i);
                Some(fd)
            }
            Err(e) => {
                tracing::error!("pool chunk {index} not imported into Vulkan: {e:#}");
                // SAFETY: our descriptor.
                unsafe { libc::close(fd) };
                None
            }
        }
    }

    /// The GPU holds the chunk's pages: they are zeroed in place.
    fn discard(&self, fd: i32, offset: usize, len: usize) {
        static ZEROS: [u8; 1 << 16] = [0; 1 << 16];
        let mut at = 0;
        while at < len {
            let n = (len - at).min(ZEROS.len());
            // SAFETY: a write into our own memfd.
            let w = unsafe { libc::pwrite(fd, ZEROS.as_ptr().cast(), n, (offset + at) as i64) };
            if w <= 0 {
                break;
            }
            at += w as usize;
        }
    }
}

fn listen(events: &[Event]) {
    let (Some(s), Ok(gpu)) = (SHARED.get(), xl_vk::gpu()) else { return };
    let chunks = s.chunks.lock().unwrap_or_else(|e| e.into_inner());
    let mut runs = Vec::with_capacity(events.len());
    for e in events {
        match *e {
            Event::Bind { va, len, page } => {
                let (fd, offset) = um::page_place(page);
                let Some(&chunk) = chunks.get(&fd) else {
                    tracing::error!(va = format_args!("{va:#x}"), "a page of a chunk not on the GPU");
                    continue;
                };
                runs.push(((va - SPACE.0) as u64, Some(chunk), offset as u64, len as u64));
            }
            Event::Unbind { va, len } => runs.push(((va - SPACE.0) as u64, None, 0, len as u64)),
        }
    }
    drop(chunks);
    let collected = COLLECT.with(|c| match c.borrow_mut().as_mut() {
        Some(all) => {
            all.extend_from_slice(&runs);
            true
        }
        None => false,
    });
    if !collected && let Err(e) = s.space.bind(gpu, &runs) {
        tracing::error!("binding title memory on the GPU: {e:#}");
    }
    // Card copies there are gone; pages shown again elsewhere give theirs up.
    let rebound: Vec<(u64, u64, Option<u32>)> = events
        .iter()
        .map(|e| match *e {
            Event::Bind { va, len, page } => (va as u64, len as u64, Some(page)),
            Event::Unbind { va, len } => (va as u64, len as u64, None),
        })
        .collect();
    crate::vk::cache::rebound(&rebound);
    // What was final there is final no more (`crate::texevents`).
    for &(va, len, _) in &rebound {
        crate::texevents::unmapped(va, len);
    }
}

/// A run of pages bound in the space: `(space offset, chunk, chunk offset,
/// bytes)`, no chunk to unbind ([`Space::bind`]).
pub(crate) type Run = (u64, Option<usize>, u64, u64);

thread_local! {
    /// The binds [`listen`] would make, collected instead ([`binds_of`]).
    static COLLECT: std::cell::RefCell<Option<Vec<Run>>> = const { std::cell::RefCell::new(None) };
}

/// Runs `f` (page moves of the title's, on this thread) with the GPU's
/// binds of what it maps collected instead of made and waited for: they
/// are returned, in order, for the caller to queue where they belong
/// (`record::bind_in_order`). The CPU's mappings change in `f` as ever.
pub(crate) fn binds_of<R>(f: impl FnOnce() -> R) -> (R, Vec<Run>) {
    let outer = COLLECT.with(|c| c.borrow_mut().replace(Vec::new()));
    let r = f();
    let runs = COLLECT.with(|c| std::mem::replace(&mut *c.borrow_mut(), outer)).unwrap_or_default();
    (r, runs)
}

/// Tells the translator what the host card is, as VIctoria does from its
/// device's wave widths: an AMD RDNA card (waves of 32 and 64) gets the
/// console's float instructions as the one host operation the driver makes
/// the same instruction of (`set_host_rdna`). `XEL_VK_HOST_RDNA=0`: the
/// generic forms. Before any shader is translated (the cache keys on it).
fn host_forms(gpu: &xl_vk::Gpu) {
    let (lo, hi) = gpu.subgroup;
    xl_shader::emit::set_host_max_wave(hi);
    let amd = gpu.properties.vendor_id == 0x1002;
    let on = amd && lo == 32 && hi == 64 && std::env::var("XEL_VK_HOST_RDNA").as_deref() != Ok("0");
    xl_shader::emit::set_host_rdna(on);
    tracing::info!(lo, hi, rdna = on, "host wave lanes");
}

/// Why the title's memory cannot be on the GPU though there is one: no way
/// to share it ([`xl_vk::space::host_memory`]). The title must not run.
static FATAL: OnceLock<String> = OnceLock::new();

/// Set when [`install`] found a GPU but no way to share the title's memory
/// with it: the run is to stop with this message.
pub fn fatal() -> Option<&'static str> {
    FATAL.get().map(String::as_str)
}

/// Puts the title's memory on the GPU, if there is one: call before the
/// title runs (before any pool memory exists).
pub fn install() -> bool {
    // Once per process (tests call it from many threads).
    static DONE: OnceLock<bool> = OnceLock::new();
    *DONE.get_or_init(install_once)
}

fn install_once() -> bool {
    // Before any shader is translated: heap indices clamp to the null slot.
    xl_shader::emit::set_view_heap_limit(crate::vk::heaps::NULL_SLOT);
    // And view picks go through the heaps' tables of slot indices (or not).
    xl_shader::emit::set_slot_index(crate::vk::heaps::slot_index_setting());
    // The title's descriptor table fills, detoured once it is loaded.
    crate::vk::tablefill::register();
    let gpu = match xl_vk::gpu() {
        Ok(g) => g,
        Err(e) => {
            tracing::warn!("no GPU for the title's memory: {e}");
            return false;
        }
    };
    host_forms(gpu);
    // How chunks are shared (udmabuf or host pointers): before the budgets,
    // which size chunks to udmabuf's limit only when it is used.
    if let Err(e) = xl_vk::space::host_memory(gpu) {
        let _ = FATAL.set(e);
        return false;
    }
    // Budgets by the PC's memory, the pool's limit and chunk size: before
    // the first chunk.
    crate::lowmem::check(gpu);
    let space = match Space::new(gpu, (SPACE.1 - SPACE.0) as u64) {
        Ok(s) => s,
        Err(e) => {
            tracing::warn!("no GPU space for the title's memory: {e:#}");
            return false;
        }
    };
    if GRANULE as u64 % space.block != 0 {
        tracing::warn!(block = space.block, "the GPU's sparse blocks are larger than a page");
        return false;
    }
    let _ = SHARED.set(Shared { space, chunks: Mutex::new(HashMap::new()) });
    if !um::set_provider(Box::new(Provider)) {
        // Title memory was handed out before: it is on memfds the GPU
        // never sees, and so would be all that follows.
        tracing::error!("title memory existed before it was put on the GPU: it stays off the GPU");
        return false;
    }
    um::set_listener(Box::new(listen));
    tracing::info!(address = format_args!("{:#x}", SHARED.get().unwrap().space.address), "title memory on the GPU");
    true
}

/// The test binary puts title memory on the GPU before any test runs, as
/// the title's run does before the title starts: a test that makes console
/// objects without the GPU (a list's upload memory) would otherwise fix the
/// pool on plain memfds first, and every GPU test after it would read
/// memory the GPU never wrote.
#[cfg(test)]
#[used]
#[unsafe(link_section = ".init_array")]
static INSTALL_BEFORE_TESTS: extern "C" fn() = {
    extern "C" fn install_before_tests() {
        // `--list` and the like need no GPU.
        if std::env::args().any(|a| a == "--list") {
            return;
        }
        install();
    }
    install_before_tests
};

#[cfg(test)]
mod tests {
    use super::*;
    use xl_vk::ash::vk;

    /// Memory the title commits is on the GPU at its address; released, it
    /// is gone from there (and reads as zero when committed again).
    #[test]
    fn committed_memory_is_on_the_gpu_at_its_address() {
        let gpu = match xl_vk::gpu() {
            Ok(g) => g,
            Err(e) => return xl_vk::skip_test("committed_memory_is_on_the_gpu_at_its_address", e),
        };
        if !install() {
            return xl_vk::skip_test("committed_memory_is_on_the_gpu_at_its_address", "no space");
        }
        let va = um::reserve(0, 4 * GRANULE, GRANULE, um::HIGH, SPACE.1, 0x04, um::Kind::Private).unwrap();
        assert!(um::commit(va, 4 * GRANULE, 0x04));
        // SAFETY: committed, read-write.
        unsafe { std::ptr::write_bytes((va + GRANULE) as *mut u8, 0x77, 256) };
        let out = gpu.host_buffer(256, vk::BufferUsageFlags::TRANSFER_DST).unwrap();
        let s = space().unwrap();
        let at = gpu_address(va + GRANULE).unwrap() - s.address;
        gpu.run_once(|cb| unsafe {
            let (b, o) = s.at(at);
            gpu.device.cmd_copy_buffer(cb, b, out.buffer, &[vk::BufferCopy { src_offset: o, dst_offset: 0, size: 256 }]);
            let (b, o) = s.at(at + 1024);
            gpu.device.cmd_fill_buffer(cb, b, o, 4, 0xfeed_f00d);
        })
        .unwrap();
        assert!(out.bytes().iter().all(|&b| b == 0x77));
        // SAFETY: as above.
        assert_eq!(unsafe { *((va + GRANULE + 1024) as *const u32) }, 0xfeed_f00d);
        assert!(um::decommit(va, 4 * GRANULE));
        assert!(um::commit(va, 4 * GRANULE, 0x04));
        // SAFETY: as above.
        assert_eq!(unsafe { *((va + GRANULE) as *const u8) }, 0, "a page given back reads as zero");
        out.destroy(gpu);
    }
}
