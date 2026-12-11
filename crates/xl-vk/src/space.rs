//! The title's address space on the GPU: sparse buffers of [`PIECE`] bytes
//! placed back to back (buffer device address capture and replay), so that
//! the GPU address of the title's `va` is `base + (va - start)` as if it
//! were one buffer, while no buffer is over `maxBufferSize` (4 GiB on RADV;
//! one 128 GiB buffer worked there, but outside the spec). RADV hands such
//! addresses out from the top of the address space down: the first piece
//! made is the highest, each next one is asked right below it. A driver
//! that cannot place them gets the one buffer, with a warning. The memory
//! behind it is the title's own: each pool chunk (a sealed memfd) is
//! imported, and pages are bound where the title maps them, many to one
//! `vkQueueBindSparse`. A chunk is imported one of two ways
//! ([`HostMemory`], `XEL_HOST_MEMORY`):
//!
//! - `udmabuf`: made a dma-buf by `/dev/udmabuf`
//!   (`VK_EXT_external_memory_dma_buf`); the only way tried on RADV for
//!   long;
//! - `host_pointer`: mapped once more by us and that mapping imported
//!   (`VK_EXT_external_memory_host`): no udmabuf, no dma-buf, for drivers
//!   where those are missing or untried (NVIDIA's).
//!
//! Either way the GPU holds the chunk's pages: a page given back must be
//! zeroed, not punched out of the file (the GPU would keep the old one).

use std::sync::Mutex;

use anyhow::{Context, Result, anyhow, bail};
use ash::vk;

use crate::Gpu;

/// `UDMABUF_CREATE`: `_IOW('u', 0x42, struct udmabuf_create)`.
const UDMABUF_CREATE: libc::c_ulong = 0x4018_7542;

#[repr(C)]
struct UdmabufCreate {
    memfd: u32,
    flags: u32,
    offset: u64,
    size: u64,
}

/// A memfd that udmabuf takes: sealing allowed, then its size sealed.
pub fn sealed_memfd(name: &str, len: usize) -> Result<i32> {
    let n = std::ffi::CString::new(name)?;
    // SAFETY: plain syscalls on a new descriptor.
    unsafe {
        let fd = libc::memfd_create(n.as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING);
        if fd < 0 {
            bail!("memfd_create: {}", std::io::Error::last_os_error());
        }
        if libc::ftruncate(fd, len as i64) != 0 || libc::fcntl(fd, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK | libc::F_SEAL_GROW) != 0 {
            let e = std::io::Error::last_os_error();
            libc::close(fd);
            bail!("memfd {name}: {e}");
        }
        Ok(fd)
    }
}

/// How pool chunks are shared with the GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostMemory {
    /// A dma-buf of udmabuf, imported.
    Udmabuf,
    /// A mapping of ours, its host pointer imported.
    HostPointer,
}

impl HostMemory {
    /// The handle type of the imported memory (and of the space's buffers).
    pub fn handle_type(self) -> vk::ExternalMemoryHandleTypeFlags {
        match self {
            HostMemory::Udmabuf => vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
            HostMemory::HostPointer => vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            HostMemory::Udmabuf => "udmabuf",
            HostMemory::HostPointer => "host_pointer",
        }
    }
}

/// What `XEL_HOST_MEMORY` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want {
    Auto,
    Force(HostMemory),
}

/// `XEL_HOST_MEMORY`'s value (unset or empty: `auto`).
pub fn parse_want(v: Option<&str>) -> std::result::Result<Want, String> {
    match v.map(str::trim).unwrap_or("") {
        "" | "auto" => Ok(Want::Auto),
        "udmabuf" | "dmabuf" | "dma_buf" => Ok(Want::Force(HostMemory::Udmabuf)),
        "host_pointer" | "host" | "hostptr" => Ok(Want::Force(HostMemory::HostPointer)),
        other => Err(format!("XEL_HOST_MEMORY={other}: expected udmabuf, host_pointer or auto")),
    }
}

/// The way for `want` on a driver (`radv`: Mesa's RADV), each way's probe
/// (`Err`: why it cannot be used): auto takes udmabuf on RADV when it
/// works, host pointers otherwise; a way asked for is taken only if its
/// probe passed. `Err`: neither can be used, and why.
pub fn decide(
    want: Want,
    radv: bool,
    udmabuf: &std::result::Result<(), String>,
    host: &std::result::Result<(), String>,
) -> std::result::Result<(HostMemory, String), String> {
    match want {
        Want::Force(m) => {
            let probe = if m == HostMemory::Udmabuf { udmabuf } else { host };
            match probe {
                Ok(()) => Ok((m, "asked for by XEL_HOST_MEMORY".into())),
                Err(e) => Err(format!("XEL_HOST_MEMORY={} asked for, but it cannot be used: {e}", m.name())),
            }
        }
        Want::Auto => match (radv, udmabuf, host) {
            (true, Ok(()), _) => Ok((HostMemory::Udmabuf, "auto: RADV and /dev/udmabuf works".into())),
            (true, Err(u), Ok(())) => Ok((HostMemory::HostPointer, format!("auto: RADV, but udmabuf cannot be used ({u})"))),
            (false, _, Ok(())) => Ok((HostMemory::HostPointer, "auto: not RADV (udmabuf is only tried on RADV)".into())),
            (false, Ok(()), Err(h)) => Err(format!(
                "host pointer import cannot be used ({h}), and udmabuf is not taken automatically on drivers other than RADV \
                 (XEL_HOST_MEMORY=udmabuf forces it)"
            )),
            (_, Err(u), Err(h)) => Err(format!("udmabuf cannot be used ({u}); host pointer import cannot be used ({h})")),
        },
    }
}

/// Whether the device says it can import memory of `ty` for the space's
/// sparse buffers (`vkGetPhysicalDeviceExternalBufferProperties`). If not,
/// a sparse buffer of that handle type is outside the spec
/// (VUID-VkBufferCreateInfo-pNext-00920), and binding imported memory to it
/// undefined: the automatic choice never does it; a way forced does, with a
/// warning.
pub fn sparse_importable(gpu: &Gpu, ty: vk::ExternalMemoryHandleTypeFlags) -> std::result::Result<(), String> {
    let info = vk::PhysicalDeviceExternalBufferInfo::default()
        .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY)
        .usage(USAGE)
        .handle_type(ty);
    let mut out = vk::ExternalBufferProperties::default();
    // SAFETY: a plain query.
    unsafe { gpu.instance.get_physical_device_external_buffer_properties(gpu.physical, &info, &mut out) };
    let f = out.external_memory_properties.external_memory_features;
    if f.contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE) {
        Ok(())
    } else {
        Err(format!("the driver cannot import {ty:?} memory for sparse buffers (features {f:?})"))
    }
}

/// Whether udmabuf works here: the extensions, the device and a small
/// dma-buf that Vulkan takes (for sparse buffers: [`sparse_importable`]).
pub fn probe_udmabuf(gpu: &Gpu) -> std::result::Result<(), String> {
    if !gpu.dma_buf_import {
        return Err("no VK_EXT_external_memory_dma_buf / VK_KHR_external_memory_fd".into());
    }
    let len = 1u64 << 20;
    let memfd = sealed_memfd("xel-probe-udmabuf", len as usize).map_err(|e| format!("{e:#}"))?;
    let r = dma_buf(memfd, 0, len).map_err(|e| format!("{e:#}")).and_then(|fd| {
        let mut props = vk::MemoryFdPropertiesKHR::default();
        // SAFETY: a dma-buf of ours, only asked about.
        let r = unsafe { gpu.dma_buf.get_memory_fd_properties(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT, fd, &mut props) };
        // SAFETY: ours.
        unsafe { libc::close(fd) };
        match r {
            Ok(()) if props.memory_type_bits != 0 => Ok(()),
            Ok(()) => Err("no memory type for a dma-buf of udmabuf".into()),
            Err(e) => Err(format!("vkGetMemoryFdPropertiesKHR: {e}")),
        }
    });
    // SAFETY: ours.
    unsafe { libc::close(memfd) };
    r
}

/// Whether host pointers of a memfd's mapping can be imported here: one is,
/// and freed. (RADV refuses: libdrm asks amdgpu for anonymous memory only,
/// and a memfd's is shmem.)
pub fn probe_host_pointer(gpu: &Gpu) -> std::result::Result<(), String> {
    let Some((_, align)) = &gpu.host_pointer else {
        return Err("no VK_EXT_external_memory_host".into());
    };
    let len = (1u64 << 20).next_multiple_of(*align);
    let memfd = sealed_memfd("xel-probe-host", len as usize).map_err(|e| format!("{e:#}"))?;
    let r = map_aligned(memfd, len as usize, *align as usize).map_err(|e| format!("{e:#}")).and_then(|ptr| {
        let r = match host_pointer_types(gpu, ptr) {
            Ok(0) => Err("no memory type for a host pointer of a memfd".to_string()),
            Ok(bits) => {
                let ty = gpu.memory_type(bits, vk::MemoryPropertyFlags::empty()).unwrap_or(0);
                let mut import = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT).host_pointer(ptr.cast());
                let info = vk::MemoryAllocateInfo::default().allocation_size(len).memory_type_index(ty).push_next(&mut import);
                // SAFETY: our mapping, outliving the memory freed right away.
                match unsafe { gpu.device.allocate_memory(&info, None) } {
                    Ok(m) => {
                        // SAFETY: ours, unused.
                        unsafe { gpu.device.free_memory(m, None) };
                        Ok(())
                    }
                    Err(e) => Err(format!("importing a host pointer of a memfd mapping: {e}")),
                }
            }
            Err(e) => Err(format!("{e:#}")),
        };
        // SAFETY: our mapping.
        unsafe { libc::munmap(ptr.cast(), len as usize) };
        r
    });
    // SAFETY: ours.
    unsafe { libc::close(memfd) };
    r
}

/// `vkGetMemoryHostPointerPropertiesEXT`'s memory types for `ptr`.
fn host_pointer_types(gpu: &Gpu, ptr: *mut u8) -> Result<u32> {
    let (host, _) = gpu.host_pointer.as_ref().ok_or_else(|| anyhow!("no VK_EXT_external_memory_host"))?;
    let mut props = vk::MemoryHostPointerPropertiesEXT::default();
    // SAFETY: a mapping of ours, only asked about.
    unsafe { (host.fp().get_memory_host_pointer_properties_ext)(host.device(), vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT, ptr.cast(), &mut props) }
        .result()
        .context("vkGetMemoryHostPointerPropertiesEXT")?;
    Ok(props.memory_type_bits)
}

/// `len` bytes of `memfd` mapped shared, read-write, at an address of
/// `align` (`minImportedHostPointerAlignment`).
fn map_aligned(memfd: i32, len: usize, align: usize) -> Result<*mut u8> {
    let page = 4096usize;
    let align = align.max(page);
    // SAFETY: new mappings of our own: a reservation, then the file over
    // its aligned part, the rest given back.
    unsafe {
        let room = len + align - page;
        let r = libc::mmap(std::ptr::null_mut(), room, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0);
        if r == libc::MAP_FAILED {
            bail!("mmap of {len:#x} bytes: {}", std::io::Error::last_os_error());
        }
        let start = r as usize;
        let at = start.next_multiple_of(align);
        let p = libc::mmap(at as *mut _, len, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_FIXED, memfd, 0);
        if p == libc::MAP_FAILED {
            let e = std::io::Error::last_os_error();
            libc::munmap(r, room);
            bail!("mmap of the chunk: {e}");
        }
        if at > start {
            libc::munmap(r, at - start);
        }
        if start + room > at + len {
            libc::munmap((at + len) as *mut _, start + room - at - len);
        }
        Ok(at as *mut u8)
    }
}

/// The way pool chunks are shared with the GPU in this process: chosen once
/// (`XEL_HOST_MEMORY`, the driver, the probes) and said on stderr with the
/// driver. `Err`: none can be used, and why.
pub fn host_memory(gpu: &Gpu) -> std::result::Result<HostMemory, String> {
    static CHOSEN: std::sync::OnceLock<std::result::Result<HostMemory, String>> = std::sync::OnceLock::new();
    CHOSEN
        .get_or_init(|| {
            let env = std::env::var("XEL_HOST_MEMORY").ok();
            let want = parse_want(env.as_deref())?;
            // Each way: whether it works at all, and whether the spec allows
            // it for sparse buffers.
            let works = [probe_udmabuf(gpu), probe_host_pointer(gpu)];
            let spec = [HostMemory::Udmabuf, HostMemory::HostPointer].map(|m| sparse_importable(gpu, m.handle_type()));
            let both = |i: usize| works[i].clone().and(spec[i].clone());
            let (udmabuf, host) = match want {
                Want::Auto => (both(0), both(1)),
                Want::Force(_) => (works[0].clone(), works[1].clone()),
            };
            let driver = gpu.driver_text();
            match decide(want, gpu.is_radv(), &udmabuf, &host) {
                Ok((m, why)) => {
                    let i = (m == HostMemory::HostPointer) as usize;
                    if let Err(e) = &spec[i] {
                        eprintln!("xel-linux: warning: XEL_HOST_MEMORY={} forced although {e}: outside the Vulkan spec, the driver may misbehave", m.name());
                    }
                    let (udmabuf, host) = (both(0), both(1));
                    eprintln!(
                        "xel-linux: title memory on the GPU: {} ({why}); driver {driver}; udmabuf: {}; host pointer: {}",
                        m.name(),
                        udmabuf.as_ref().map_or_else(|e| e.as_str(), |_| "usable"),
                        host.as_ref().map_or_else(|e| e.as_str(), |_| "usable"),
                    );
                    tracing::info!(mode = m.name(), why, driver, "title memory on the GPU");
                    Ok(m)
                }
                Err(e) => {
                    let e = format!("no way to share the title's memory with the GPU ({driver}): {e}");
                    tracing::error!("{e}");
                    Err(e)
                }
            }
        })
        .clone()
}

/// A dma-buf of `len` bytes of `memfd` from `offset`.
fn dma_buf(memfd: i32, offset: u64, len: u64) -> Result<i32> {
    // SAFETY: the udmabuf device and a sealed memfd.
    unsafe {
        let dev = libc::open(c"/dev/udmabuf".as_ptr(), libc::O_RDWR | libc::O_CLOEXEC);
        if dev < 0 {
            bail!("/dev/udmabuf: {}", std::io::Error::last_os_error());
        }
        let create = UdmabufCreate { memfd: memfd as u32, flags: 1, offset, size: len };
        let fd = libc::ioctl(dev, UDMABUF_CREATE, &create);
        let e = std::io::Error::last_os_error();
        libc::close(dev);
        if fd < 0 {
            bail!("UDMABUF_CREATE: {e}");
        }
        Ok(fd)
    }
}

/// Bytes of one piece of the space (a power of two, as the windows title
/// memory is read through by address, which then each lie in one piece).
pub const PIECE: u64 = 2 << 30;

pub struct Space {
    /// The pieces from the lowest address up, `piece` bytes each.
    pieces: Vec<vk::Buffer>,
    piece: u64,
    /// The GPU address of the space's first byte.
    pub address: u64,
    pub size: u64,
    /// Sparse block size: binds are in these.
    pub block: u64,
    chunks: Mutex<Vec<vk::DeviceMemory>>,
    /// How chunks are imported (the buffers declare its handle type).
    mode: HostMemory,
}

const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw()
        | vk::BufferUsageFlags::UNIFORM_BUFFER.as_raw()
        | vk::BufferUsageFlags::INDEX_BUFFER.as_raw()
        | vk::BufferUsageFlags::VERTEX_BUFFER.as_raw()
        | vk::BufferUsageFlags::INDIRECT_BUFFER.as_raw()
        | vk::BufferUsageFlags::TRANSFER_SRC.as_raw()
        | vk::BufferUsageFlags::TRANSFER_DST.as_raw()
        | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER.as_raw()
        | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER.as_raw()
        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw(),
);

/// A sparse buffer of the space (`opaque`: the replayed address asked
/// for, `None`: any), with its GPU address.
fn sparse(gpu: &Gpu, size: u64, opaque: Option<u64>, mode: HostMemory) -> Result<(vk::Buffer, u64)> {
    let d = &gpu.device;
    // Its pages are bound to imported memory ([`Space::import`]): the
    // buffer says so (VUID-VkSparseMemoryBind-memory-02731).
    let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(mode.handle_type());
    let mut at = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(opaque.unwrap_or(0));
    let mut flags = vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY;
    // The title's vertices, indices and instances are read in place by
    // the host's structure builds (`xl-gpu` `rt`) where it has them.
    let usage = if gpu.rt.is_some() { USAGE | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR } else { USAGE };
    let mut info = vk::BufferCreateInfo::default().size(size).usage(usage).push_next(&mut external);
    if opaque.is_some() {
        flags |= vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY;
        info = info.push_next(&mut at);
    }
    let info = info.flags(flags);
    // SAFETY: a sparse buffer on our device.
    unsafe {
        let buffer = d.create_buffer(&info, None).context("a sparse buffer of the space")?;
        let address = d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer));
        Ok((buffer, address))
    }
}

impl Space {
    /// The space, its chunks imported the way chosen for the process
    /// ([`host_memory`]).
    pub fn new(gpu: &Gpu, size: u64) -> Result<Space> {
        let mode = host_memory(gpu).map_err(|e| anyhow!(e))?;
        Self::with(gpu, size, mode)
    }

    /// The space, its chunks imported by `mode`.
    pub fn with(gpu: &Gpu, size: u64, mode: HostMemory) -> Result<Space> {
        let size = size.next_multiple_of(PIECE);
        // One space placed at a time: the driver hands replayed addresses
        // out from one region, and two spaces made at once ask for the same.
        static PLACING: Mutex<()> = Mutex::new(());
        let placing = PLACING.lock().unwrap_or_else(|e| e.into_inner());
        let placed = Self::placed(gpu, size, mode).or_else(|e| {
            tracing::info!("placing the space again: {e:#}");
            Self::placed(gpu, size, mode)
        });
        drop(placing);
        let (pieces, address) = match placed {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!("the space as one buffer (over maxBufferSize, outside the spec): {e:#}");
                let (b, a) = sparse(gpu, size, None, mode)?;
                (vec![b], a)
            }
        };
        let piece = if pieces.len() == 1 { size } else { PIECE };
        // SAFETY: our buffer.
        let block = unsafe { gpu.device.get_buffer_memory_requirements(pieces[0]) }.alignment;
        Ok(Space { pieces, piece, address, size, block, chunks: Mutex::new(Vec::new()), mode })
    }

    /// How chunks are imported.
    pub fn mode(&self) -> HostMemory {
        self.mode
    }

    /// [`PIECE`]-sized buffers back to back: from the lowest up, and the
    /// first one's address.
    fn placed(gpu: &Gpu, size: u64, mode: HostMemory) -> Result<(Vec<vk::Buffer>, u64)> {
        let n = size / PIECE;
        let destroy = |all: &[vk::Buffer]| {
            for &b in all {
                // SAFETY: ours, never used.
                unsafe { gpu.device.destroy_buffer(b, None) };
            }
        };
        // The highest first: an opaque address of RADV is its address.
        let (top, top_address) = sparse(gpu, PIECE, Some(0), mode)?;
        // SAFETY: our buffer.
        let opaque = unsafe { gpu.device.get_buffer_opaque_capture_address(&vk::BufferDeviceAddressInfo::default().buffer(top)) };
        let mut all = vec![top];
        for i in 1..n {
            let want = top_address.wrapping_sub(i * PIECE);
            match sparse(gpu, PIECE, Some(opaque.wrapping_sub(i * PIECE)), mode) {
                Ok((b, a)) if a == want => all.push(b),
                Ok((b, a)) => {
                    all.push(b);
                    destroy(&all);
                    bail!("piece {i} at {a:#x}, not {want:#x}");
                }
                Err(e) => {
                    destroy(&all);
                    return Err(e.context(format!("piece {i} at {want:#x}")));
                }
            }
        }
        all.reverse();
        Ok((all, top_address.wrapping_sub((n - 1) * PIECE)))
    }

    /// The piece holding space offset `at`, and `at` in it.
    pub fn at(&self, at: u64) -> (vk::Buffer, u64) {
        let i = ((at / self.piece) as usize).min(self.pieces.len() - 1);
        (self.pieces[i], at - i as u64 * self.piece)
    }

    /// `len` bytes from space offset `at` cut where pieces end: (piece,
    /// offset in it, offset in the range, bytes).
    pub fn parts(&self, at: u64, len: u64) -> Vec<(vk::Buffer, u64, u64, u64)> {
        let mut out = Vec::new();
        let mut done = 0;
        while done < len {
            let (b, off) = self.at(at + done);
            let n = (self.piece - off).min(len - done);
            out.push((b, off, done, n));
            done += n;
        }
        out
    }

    /// Whether `len` bytes from `at` lie in one piece (a binding of an
    /// index or vertex buffer or an image copy cannot be cut).
    pub fn in_one_piece(&self, at: u64, len: u64) -> bool {
        len == 0 || at / self.piece == (at + len - 1) / self.piece
    }

    /// The copies of `len` bytes from space offset `src` to `dst`, cut
    /// where either side's pieces end: (source piece, destination piece,
    /// region).
    pub fn copies(&self, src: u64, dst: u64, len: u64) -> Vec<(vk::Buffer, vk::Buffer, vk::BufferCopy)> {
        let mut out = Vec::new();
        let mut done = 0;
        while done < len {
            let (sb, so) = self.at(src + done);
            let (db, dof) = self.at(dst + done);
            let n = (self.piece - so).min(self.piece - dof).min(len - done);
            out.push((sb, db, vk::BufferCopy { src_offset: so, dst_offset: dof, size: n }));
            done += n;
        }
        out
    }

    /// The pieces (lowest first).
    pub fn pieces(&self) -> usize {
        self.pieces.len()
    }

    /// Memory types the space's pages may be bound to.
    pub fn memory_type_bits(&self, gpu: &Gpu) -> u32 {
        // SAFETY: our buffer.
        unsafe { gpu.device.get_buffer_memory_requirements(self.pieces[0]) }.memory_type_bits
    }

    /// Memory of ours (the card's, for copies of title pages) to bind
    /// pages to; its index for [`Self::bind`].
    pub fn add_memory(&self, memory: vk::DeviceMemory) -> usize {
        let mut c = self.chunks.lock().unwrap_or_else(|e| e.into_inner());
        c.push(memory);
        c.len() - 1
    }

    /// The memory of index `chunk` ([`Self::import`], [`Self::add_memory`]).
    pub fn memory(&self, chunk: usize) -> Option<vk::DeviceMemory> {
        self.chunks.lock().unwrap_or_else(|e| e.into_inner()).get(chunk).copied()
    }

    /// Imports `len` bytes of a sealed memfd (as [`Self::mode`] says); its
    /// index for [`Self::bind`].
    pub fn import(&self, gpu: &Gpu, memfd: i32, len: u64) -> Result<usize> {
        match self.mode {
            HostMemory::Udmabuf => self.import_dma_buf(gpu, memfd, len),
            HostMemory::HostPointer => self.import_host(gpu, memfd, len),
        }
    }

    /// Imports a mapping of ours of the memfd (kept for the process's life,
    /// as the memory is): `VK_EXT_external_memory_host`.
    fn import_host(&self, gpu: &Gpu, memfd: i32, len: u64) -> Result<usize> {
        let (_, align) = gpu.host_pointer.as_ref().ok_or_else(|| anyhow!("no VK_EXT_external_memory_host"))?;
        if len % align != 0 {
            bail!("a chunk of {len:#x} bytes, not in {align:#x} (minImportedHostPointerAlignment)");
        }
        let ptr = map_aligned(memfd, len as usize, *align as usize)?;
        // SAFETY: our mapping, never unmapped once imported.
        unsafe { self.import_pointer(gpu, ptr, len) }.inspect_err(|_| {
            // SAFETY: our mapping, not imported.
            unsafe { libc::munmap(ptr.cast(), len as usize) };
        })
    }

    /// Imports `len` bytes of host memory at `ptr` (aligned).
    ///
    /// # Safety
    /// The memory stays mapped while the space lives.
    unsafe fn import_pointer(&self, gpu: &Gpu, ptr: *mut u8, len: u64) -> Result<usize> {
        let types = host_pointer_types(gpu, ptr)?;
        let bits = types & self.memory_type_bits(gpu);
        let coherent = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let Some(ty) = gpu.memory_type(bits, coherent).or_else(|| gpu.memory_type(bits, vk::MemoryPropertyFlags::empty())) else {
            bail!("no memory type for the host pointer the space's pages may be bound to (host pointer {types:#x}, space {:#x})", self.memory_type_bits(gpu));
        };
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT).host_pointer(ptr.cast());
        let info = vk::MemoryAllocateInfo::default().allocation_size(len).memory_type_index(ty).push_next(&mut import);
        // SAFETY: the caller keeps the mapping while the memory lives.
        let memory = unsafe { gpu.device.allocate_memory(&info, None) }.map_err(|e| anyhow!("importing the chunk's host pointer: {e}"))?;
        let mut c = self.chunks.lock().unwrap_or_else(|e| e.into_inner());
        c.push(memory);
        Ok(c.len() - 1)
    }

    /// Imports a dma-buf of udmabuf of the memfd.
    fn import_dma_buf(&self, gpu: &Gpu, memfd: i32, len: u64) -> Result<usize> {
        let fd = dma_buf(memfd, 0, len)?;
        let ext = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
        let mut props = vk::MemoryFdPropertiesKHR::default();
        // SAFETY: a dma-buf we own; the import takes it over.
        unsafe {
            gpu.dma_buf.get_memory_fd_properties(ext, fd, &mut props).context("dma-buf properties")?;
            let ty = gpu.memory_type(props.memory_type_bits, vk::MemoryPropertyFlags::empty()).ok_or_else(|| anyhow!("no memory type for the dma-buf"))?;
            let mut import = vk::ImportMemoryFdInfoKHR::default().handle_type(ext).fd(fd);
            let info = vk::MemoryAllocateInfo::default().allocation_size(len).memory_type_index(ty).push_next(&mut import);
            let memory = match gpu.device.allocate_memory(&info, None) {
                Ok(m) => m,
                Err(e) => {
                    libc::close(fd);
                    bail!("importing the chunk: {e}");
                }
            };
            let mut c = self.chunks.lock().unwrap_or_else(|e| e.into_inner());
            c.push(memory);
            Ok(c.len() - 1)
        }
    }

    /// Binds runs of pages: `(space offset, chunk, chunk offset, bytes)`, or
    /// unbinds them when the chunk is `None`. All in one bind, waited for,
    /// behind a bind still waiting on the GPU for the work before it
    /// ([`gate`]).
    pub fn bind(&self, gpu: &Gpu, runs: &[(u64, Option<usize>, u64, u64)]) -> Result<()> {
        if runs.is_empty() {
            return Ok(());
        }
        let d = &gpu.device;
        // SAFETY: a fence of our device, waited for and destroyed here.
        unsafe {
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let bound = {
                let q = gpu.queue.lock().unwrap_or_else(|e| e.into_inner());
                let waits: Vec<(vk::Semaphore, u64)> = gate(gpu).into_iter().collect();
                self.bind_on(gpu, *q, runs, &waits, &[], fence)
            };
            let waited = bound.and_then(|_| d.wait_for_fences(&[fence], true, u64::MAX).context("a bind's fence"));
            d.destroy_fence(fence, None);
            waited
        }
    }

    /// Binds (or unbinds) `runs` on `queue`, which the caller holds locked,
    /// once each of the timeline semaphores in `waits` has its value,
    /// setting those in `signals` and `fence` (may be null) when done; does
    /// not wait. Also with no runs (the waits and signals alone).
    pub fn bind_on(
        &self,
        gpu: &Gpu,
        queue: vk::Queue,
        runs: &[(u64, Option<usize>, u64, u64)],
        waits: &[(vk::Semaphore, u64)],
        signals: &[(vk::Semaphore, u64)],
        fence: vk::Fence,
    ) -> Result<()> {
        let chunks = self.chunks.lock().unwrap_or_else(|e| e.into_inner());
        // By piece; a run over a piece's end is cut there.
        let mut binds: Vec<Vec<vk::SparseMemoryBind>> = vec![Vec::new(); self.pieces.len()];
        for &(at, chunk, offset, len) in runs {
            if at % self.block != 0 || len % self.block != 0 || offset % self.block != 0 || at + len > self.size {
                bail!("a bind not in {:#x} blocks: {at:#x}+{len:#x}", self.block);
            }
            let memory = match chunk {
                Some(c) => *chunks.get(c).ok_or_else(|| anyhow!("no chunk {c}"))?,
                None => vk::DeviceMemory::null(),
            };
            for (_, off, from, n) in self.parts(at, len) {
                let i = ((at + from) / self.piece) as usize;
                let memory_offset = if chunk.is_some() { offset + from } else { 0 };
                binds[i].push(vk::SparseMemoryBind::default().resource_offset(off).size(n).memory(memory).memory_offset(memory_offset));
            }
        }
        drop(chunks);
        let buffer_binds: Vec<vk::SparseBufferMemoryBindInfo> = binds
            .iter()
            .enumerate()
            .filter(|(_, b)| !b.is_empty())
            .map(|(i, b)| vk::SparseBufferMemoryBindInfo::default().buffer(self.pieces[i]).binds(b))
            .collect();
        let wait_sems: Vec<vk::Semaphore> = waits.iter().map(|w| w.0).collect();
        let wait_values: Vec<u64> = waits.iter().map(|w| w.1).collect();
        let signal_sems: Vec<vk::Semaphore> = signals.iter().map(|s| s.0).collect();
        let signal_values: Vec<u64> = signals.iter().map(|s| s.1).collect();
        let mut values = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_values).signal_semaphore_values(&signal_values);
        let mut info = vk::BindSparseInfo::default().buffer_binds(&buffer_binds);
        if !waits.is_empty() || !signals.is_empty() {
            info = info.wait_semaphores(&wait_sems).signal_semaphores(&signal_sems).push_next(&mut values);
        }
        // SAFETY: binds of our sparse buffers, on the queue the caller holds.
        unsafe { gpu.device.queue_bind_sparse(queue, &[info], fence) }.context("vkQueueBindSparse")?;
        Ok(())
    }
}

/// A bind queued behind the work before it and not known to have run yet:
/// the timeline semaphore it sets, and the value ([`set_gate`]).
static GATE: Mutex<Option<(vk::Semaphore, u64)>> = Mutex::new(None);

/// Says a bind of the space was queued (under the queue's lock) that sets
/// `semaphore` to `value` once done: what is submitted after it waits for
/// that ([`gate`]), so it sees the pages as the bind leaves them.
pub fn set_gate(semaphore: vk::Semaphore, value: u64) {
    let mut g = GATE.lock().unwrap_or_else(|e| e.into_inner());
    if g.is_none_or(|(s, v)| s != semaphore || v < value) {
        *g = Some((semaphore, value));
    }
}

/// The wait a submission made now (under the queue's lock) must have: a
/// bind queued before it and not yet run ([`set_gate`]); `None` once the
/// GPU has run it.
pub fn gate(gpu: &Gpu) -> Option<(vk::Semaphore, u64)> {
    let mut g = GATE.lock().unwrap_or_else(|e| e.into_inner());
    let (s, v) = (*g)?;
    // SAFETY: a semaphore of our device.
    let reached = unsafe { gpu.device.get_semaphore_counter_value(s) }.unwrap_or(0);
    if reached >= v {
        *g = None;
        return None;
    }
    Some((s, v))
}

impl Space {
    /// A small round trip through the space as the title's memory goes: a
    /// sealed memfd chunk imported the space's way, a page of it bound at
    /// two places, the CPU writing through another mapping of the file and
    /// the GPU reading it at both, the GPU writing and the CPU reading, a
    /// page zeroed through the file reading zero. For `xel-linux gpu-check`
    /// and the tests. The memfd chunk is not freed (nor its import).
    pub fn self_check(&self, gpu: &Gpu) -> Result<()> {
        let block = self.block;
        let len = (16 * block).next_multiple_of(gpu.host_pointer.as_ref().map_or(1, |h| h.1)).next_multiple_of(1 << 16);
        let fd = sealed_memfd("xel-gpu-check", len as usize)?;
        let chunk = self.import(gpu, fd, len).context("importing a chunk")?;
        // SAFETY: a shared view of the chunk (as the title's).
        let cpu = unsafe { libc::mmap(std::ptr::null_mut(), len as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) };
        if cpu == libc::MAP_FAILED {
            bail!("mmap: {}", std::io::Error::last_os_error());
        }
        let cpu = cpu as *mut u8;
        let (a, b) = (1u64 << 30, 5u64 << 30);
        self.bind(gpu, &[(a, Some(chunk), 3 * block, block), (a + block, Some(chunk), 4 * block, block), (b, Some(chunk), 3 * block, block)]).context("binding pages")?;
        // SAFETY: inside our mapping.
        unsafe {
            std::ptr::write_bytes(cpu.add(3 * block as usize), 0x5a, 64);
            std::ptr::write_bytes(cpu.add(4 * block as usize), 0x00, 64);
        }
        let out = gpu.host_buffer(128, vk::BufferUsageFlags::TRANSFER_DST)?;
        let r = (|| {
            gpu.run_once(|cb| unsafe {
                let (sb, so) = self.at(b);
                gpu.device.cmd_copy_buffer(cb, sb, out.buffer, &[vk::BufferCopy { src_offset: so, dst_offset: 0, size: 64 }]);
                let (fb, fo) = self.at(a + block);
                gpu.device.cmd_fill_buffer(cb, fb, fo, 64, 0x1122_3344);
            })?;
            if !out.bytes()[..64].iter().all(|&x| x == 0x5a) {
                bail!("the GPU does not read what the CPU wrote (at an alias)");
            }
            // SAFETY: inside our mapping.
            if unsafe { std::slice::from_raw_parts(cpu.add(4 * block as usize), 4) } != 0x1122_3344u32.to_le_bytes() {
                bail!("the CPU does not see what the GPU wrote");
            }
            // Page 3 given back: zeroed through the file, not the mapping.
            let zeros = [0u8; 64];
            // SAFETY: a write into our memfd.
            if unsafe { libc::pwrite(fd, zeros.as_ptr().cast(), 64, (3 * block) as i64) } != 64 {
                bail!("pwrite: {}", std::io::Error::last_os_error());
            }
            gpu.run_once(|cb| unsafe {
                let (sb, so) = self.at(a);
                gpu.device.cmd_copy_buffer(cb, sb, out.buffer, &[vk::BufferCopy { src_offset: so, dst_offset: 64, size: 64 }]);
            })?;
            if !out.bytes()[64..128].iter().all(|&x| x == 0) {
                bail!("a page zeroed through the file does not read as zero on the GPU");
            }
            Ok(())
        })();
        let unbound = self.bind(gpu, &[(a, None, 0, 2 * block), (b, None, 0, block)]);
        out.destroy(gpu);
        // SAFETY: our view.
        unsafe { libc::munmap(cpu.cast(), len as usize) };
        r.and(unbound)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{gpu, skip_test};

    /// What the CPU writes through the memfd the GPU reads at the space's
    /// address, and what the GPU writes the CPU sees, at two places that
    /// show the same page.
    #[test]
    fn the_title_and_the_gpu_share_pages() {
        share_pages("the_title_and_the_gpu_share_pages", None);
    }

    /// The same with the chunk imported as a host pointer (no udmabuf):
    /// and a page zeroed through the file (as a page given back is) reads
    /// as zero on the GPU.
    #[test]
    fn the_title_and_the_gpu_share_pages_by_host_pointer() {
        share_pages("the_title_and_the_gpu_share_pages_by_host_pointer", Some(HostMemory::HostPointer));
    }

    /// `mode`: `None`, the process's choice.
    fn share_pages(test: &str, mode: Option<HostMemory>) {
        let gpu = match gpu() {
            Ok(g) => g,
            Err(e) => return skip_test(test, e),
        };
        if let Some(m) = mode {
            let probe = if m == HostMemory::HostPointer { probe_host_pointer(gpu) } else { probe_udmabuf(gpu) };
            if let Err(e) = probe {
                return skip_test(test, &e);
            }
            // Outside the spec only when asked (`XEL_TEST_OUT_OF_SPEC=1`).
            if let Err(e) = sparse_importable(gpu, m.handle_type()) {
                if std::env::var("XEL_TEST_OUT_OF_SPEC").as_deref() != Ok("1") {
                    return skip_test(test, &e);
                }
                eprintln!("{test}: out of the spec: {e}");
            }
        }
        let space = match mode {
            Some(m) => Space::with(gpu, 1 << 36, m).unwrap(),
            None => match Space::new(gpu, 1 << 36) {
                Ok(s) => s,
                Err(e) => return skip_test(test, &format!("{e:#}")),
            },
        };
        if let Some(m) = mode {
            assert_eq!(space.mode(), m);
        }
        let block = space.block;
        let len = 16 * block;
        let fd = sealed_memfd("xl-vk-test", len as usize).unwrap();
        let chunk = match (space.import(gpu, fd, len), mode) {
            (Ok(c), _) => c,
            (Err(e), Some(HostMemory::HostPointer)) => panic!("host pointer import: {e:#}"),
            (Err(e), _) => return skip_test(test, &format!("{e:#}")),
        };
        // SAFETY: a shared view of the chunk.
        let cpu = unsafe { libc::mmap(std::ptr::null_mut(), len as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) } as *mut u8;
        // Page 3 of the chunk at 1 GiB and again at 5 GiB; page 4 at 1 GiB + one block.
        let (a, b) = (1u64 << 30, 5u64 << 30);
        space
            .bind(gpu, &[(a, Some(chunk), 3 * block, block), (a + block, Some(chunk), 4 * block, block), (b, Some(chunk), 3 * block, block)])
            .unwrap();
        // SAFETY: inside our mapping.
        unsafe {
            std::ptr::write_bytes(cpu.add(3 * block as usize), 0x5a, 64);
            std::ptr::write_bytes(cpu.add(4 * block as usize), 0x00, 64);
        }
        let out = gpu.host_buffer(128, vk::BufferUsageFlags::TRANSFER_DST).unwrap();
        gpu.run_once(|cb| unsafe {
            let (sb, so) = space.at(b);
            gpu.device.cmd_copy_buffer(cb, sb, out.buffer, &[vk::BufferCopy { src_offset: so, dst_offset: 0, size: 64 }]);
            let (fb, fo) = space.at(a + block);
            gpu.device.cmd_fill_buffer(cb, fb, fo, 64, 0x1122_3344);
        })
        .unwrap();
        assert!(out.bytes()[..64].iter().all(|&x| x == 0x5a), "the GPU reads what the CPU wrote, at an alias");
        // SAFETY: as above.
        let seen = unsafe { std::slice::from_raw_parts(cpu.add(4 * block as usize), 4) };
        assert_eq!(seen, &0x1122_3344u32.to_le_bytes(), "the CPU sees what the GPU wrote");
        // Page 3 given back: zeroed through the file, not the mapping.
        let zeros = vec![0u8; 64];
        // SAFETY: a write into our memfd.
        assert_eq!(unsafe { libc::pwrite(fd, zeros.as_ptr().cast(), 64, (3 * block) as i64) }, 64);
        gpu.run_once(|cb| unsafe {
            let (sb, so) = space.at(a);
            gpu.device.cmd_copy_buffer(cb, sb, out.buffer, &[vk::BufferCopy { src_offset: so, dst_offset: 64, size: 64 }]);
        })
        .unwrap();
        assert!(out.bytes()[64..128].iter().all(|&x| x == 0), "a page zeroed through the file reads as zero on the GPU");
        space.bind(gpu, &[(b, None, 0, block)]).unwrap();
        out.destroy(gpu);
    }

    /// A memfd chunk mapped and imported by host pointer, bound to a plain
    /// (not sparse) buffer: the GPU reads what the CPU wrote through
    /// another mapping of the file, and the CPU sees what the GPU wrote.
    #[test]
    fn a_memfd_chunk_imported_by_host_pointer_is_shared() {
        let test = "a_memfd_chunk_imported_by_host_pointer_is_shared";
        let gpu = match gpu() {
            Ok(g) => g,
            Err(e) => return skip_test(test, e),
        };
        if let Err(e) = probe_host_pointer(gpu) {
            return skip_test(test, &e);
        }
        let align = gpu.host_pointer.as_ref().unwrap().1;
        let len = (4u64 << 20).next_multiple_of(align);
        let fd = sealed_memfd("xl-vk-host", len as usize).unwrap();
        let ptr = map_aligned(fd, len as usize, align as usize).unwrap();
        assert_eq!(ptr as u64 % align, 0);
        // SAFETY: the title's own view of the file (another mapping).
        let cpu = unsafe { libc::mmap(std::ptr::null_mut(), len as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) } as *mut u8;
        let ty = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let d = &gpu.device;
        // SAFETY: objects of ours over our mapping, which outlives them.
        unsafe {
            let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(ty);
            let buffer = d.create_buffer(&vk::BufferCreateInfo::default().size(len).usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST).push_next(&mut external), None).unwrap();
            let bits = host_pointer_types(gpu, ptr).unwrap() & d.get_buffer_memory_requirements(buffer).memory_type_bits;
            let mt = gpu.memory_type(bits, vk::MemoryPropertyFlags::empty()).expect("a memory type for the buffer and the host pointer");
            let mut import = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(ty).host_pointer(ptr.cast());
            let memory = d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(len).memory_type_index(mt).push_next(&mut import), None).unwrap();
            d.bind_buffer_memory(buffer, memory, 0).unwrap();
            std::ptr::write_bytes(cpu.add(8192), 0x5a, 64);
            let out = gpu.host_buffer(64, vk::BufferUsageFlags::TRANSFER_DST).unwrap();
            gpu.run_once(|cb| {
                d.cmd_copy_buffer(cb, buffer, out.buffer, &[vk::BufferCopy { src_offset: 8192, dst_offset: 0, size: 64 }]);
                d.cmd_fill_buffer(cb, buffer, len - 4096, 4, 0x1122_3344);
            })
            .unwrap();
            assert!(out.bytes().iter().all(|&x| x == 0x5a), "the GPU reads what the CPU wrote");
            assert_eq!(std::slice::from_raw_parts(cpu.add(len as usize - 4096), 4), &0x1122_3344u32.to_le_bytes(), "the CPU sees what the GPU wrote");
            out.destroy(gpu);
            d.destroy_buffer(buffer, None);
            d.free_memory(memory, None);
            libc::munmap(ptr.cast(), len as usize);
            libc::munmap(cpu.cast(), len as usize);
            libc::close(fd);
        }
    }

    /// The space with chunks imported by host pointer, on the GPU: pages
    /// of host memory sparse-bound where the title maps them, read and
    /// written by the GPU. The memory is anonymous, not a memfd: amdgpu
    /// (RADV and AMD's own driver) imports anonymous memory only, so the
    /// memfd half of the way ([`map_aligned`]) is not tried here.
    #[test]
    fn host_pointer_memory_is_bound_into_the_space() {
        let test = "host_pointer_memory_is_bound_into_the_space";
        let gpu = match gpu() {
            Ok(g) => g,
            Err(e) => return skip_test(test, e),
        };
        let Some((_, align)) = &gpu.host_pointer else { return skip_test(test, "no VK_EXT_external_memory_host") };
        if let Err(e) = sparse_importable(gpu, vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT) {
            return skip_test(test, &e);
        }
        let space = Space::with(gpu, 1 << 36, HostMemory::HostPointer).unwrap();
        let block = space.block;
        let len = (16 * block).next_multiple_of(*align);
        // SAFETY: a new anonymous mapping, kept (as the space's memory is).
        let host = unsafe { libc::mmap(std::ptr::null_mut(), len as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) } as *mut u8;
        // SAFETY: as above.
        let chunk = unsafe { space.import_pointer(gpu, host, len) }.unwrap();
        let (a, b) = (1u64 << 30, (9u64 << 30) + 5 * block);
        space.bind(gpu, &[(a, Some(chunk), 3 * block, block), (b, Some(chunk), 3 * block, 2 * block)]).unwrap();
        // SAFETY: inside the mapping.
        unsafe { std::ptr::write_bytes(host.add(3 * block as usize), 0x6b, 64) };
        let out = gpu.host_buffer(64, vk::BufferUsageFlags::TRANSFER_DST).unwrap();
        gpu.run_once(|cb| unsafe {
            let (sb, so) = space.at(b);
            gpu.device.cmd_copy_buffer(cb, sb, out.buffer, &[vk::BufferCopy { src_offset: so, dst_offset: 0, size: 64 }]);
            let (fb, fo) = space.at(a + 256);
            gpu.device.cmd_fill_buffer(cb, fb, fo, 4, 0x0bad_cafe);
            let (fb, fo) = space.at(b + block);
            gpu.device.cmd_fill_buffer(cb, fb, fo, 4, 0x600d_f00d);
        })
        .unwrap();
        assert!(out.bytes().iter().all(|&x| x == 0x6b), "the GPU reads host memory at a bound place");
        // SAFETY: inside the mapping.
        unsafe {
            assert_eq!(*(host.add(3 * block as usize + 256) as *const u32), 0x0bad_cafe, "the CPU sees the GPU's write at the alias");
            assert_eq!(*(host.add(4 * block as usize) as *const u32), 0x600d_f00d, "the second page of a run");
        }
        space.bind(gpu, &[(a, None, 0, block), (b, None, 0, 2 * block)]).unwrap();
        out.destroy(gpu);
    }

    /// The round trip `xel-linux gpu-check` makes, the way chosen.
    #[test]
    fn the_self_check_passes() {
        let gpu = match gpu() {
            Ok(g) => g,
            Err(e) => return skip_test("the_self_check_passes", e),
        };
        let space = match Space::new(gpu, 1 << 36) {
            Ok(s) => s,
            Err(e) => return skip_test("the_self_check_passes", &format!("{e:#}")),
        };
        space.self_check(gpu).unwrap();
    }

    /// The way is chosen as the switch and the driver say.
    #[test]
    fn the_way_to_share_memory_is_chosen_by_switch_and_driver() {
        use HostMemory::*;
        let ok = Ok(());
        let no: std::result::Result<(), String> = Err("no".into());
        assert_eq!(parse_want(None), Ok(Want::Auto));
        assert_eq!(parse_want(Some("auto")), Ok(Want::Auto));
        assert_eq!(parse_want(Some(" host_pointer ")), Ok(Want::Force(HostPointer)));
        assert_eq!(parse_want(Some("udmabuf")), Ok(Want::Force(Udmabuf)));
        assert!(parse_want(Some("nvidia")).is_err());
        let way = |want, radv, u: &_, h: &_| decide(want, radv, u, h).map(|(m, _)| m);
        // Auto: udmabuf on RADV when it works, host pointers otherwise.
        assert_eq!(way(Want::Auto, true, &ok, &ok), Ok(Udmabuf));
        assert_eq!(way(Want::Auto, true, &no, &ok), Ok(HostPointer));
        assert_eq!(way(Want::Auto, false, &ok, &ok), Ok(HostPointer));
        assert_eq!(way(Want::Auto, false, &no, &ok), Ok(HostPointer));
        assert!(way(Want::Auto, false, &ok, &no).is_err(), "udmabuf only when forced off RADV");
        assert!(way(Want::Auto, true, &no, &no).is_err());
        // Forced: taken if it works, else a clear failure.
        assert_eq!(way(Want::Force(Udmabuf), false, &ok, &ok), Ok(Udmabuf));
        assert_eq!(way(Want::Force(HostPointer), true, &ok, &ok), Ok(HostPointer));
        assert!(way(Want::Force(HostPointer), true, &ok, &no).unwrap_err().contains("XEL_HOST_MEMORY=host_pointer"));
        assert!(way(Want::Force(Udmabuf), true, &no, &ok).is_err());
    }
}

#[cfg(test)]
mod split_tests {
    use super::*;
    use crate::{gpu, skip_test};

    /// Pieces cut ranges where they end, copies where either side's piece
    /// ends (arithmetic only).
    #[test]
    fn ranges_are_cut_where_pieces_end() {
        let space = Space { pieces: vec![vk::Buffer::null(); 4], piece: 100, address: 0, size: 400, block: 1, chunks: Mutex::new(Vec::new()), mode: HostMemory::Udmabuf };
        let parts: Vec<_> = space.parts(90, 120).into_iter().map(|(_, o, f, n)| (o, f, n)).collect();
        assert_eq!(parts, [(90, 0, 10), (0, 10, 100), (0, 110, 10)]);
        assert!(space.in_one_piece(100, 100));
        assert!(!space.in_one_piece(99, 2));
        let copies: Vec<_> = space.copies(95, 150, 60).into_iter().map(|(_, _, c)| (c.src_offset, c.dst_offset, c.size)).collect();
        assert_eq!(copies, [(95, 50, 5), (0, 55, 45), (45, 0, 10)]);
    }

    /// The space is pieces of 2 GiB back to back (none over maxBufferSize),
    /// and pages bound across a piece's end work on both sides: the GPU
    /// copies across it, and the CPU sees what the GPU wrote there.
    #[test]
    fn the_space_is_pieces_and_crossing_one_works() {
        let gpu = match gpu() {
            Ok(g) => g,
            Err(e) => return skip_test("the_space_is_pieces_and_crossing_one_works", e),
        };
        let space = match Space::new(gpu, 16 << 30) {
            Ok(s) => s,
            Err(e) => return skip_test("the_space_is_pieces_and_crossing_one_works", &format!("{e:#}")),
        };
        assert_eq!(space.pieces(), 8, "16 GiB in 2 GiB pieces");
        for i in 0..space.pieces() {
            // SAFETY: our buffer.
            let a = unsafe { gpu.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(space.pieces[i])) };
            assert_eq!(a, space.address + i as u64 * PIECE, "piece {i} right after the one before");
        }
        let block = space.block;
        let len = 8 * block;
        let fd = sealed_memfd("xl-vk-cross", len as usize).unwrap();
        let chunk = match space.import(gpu, fd, len) {
            Ok(c) => c,
            Err(e) => return skip_test("the_space_is_pieces_and_crossing_one_works", &format!("{e:#}")),
        };
        // SAFETY: a shared view of the chunk.
        let cpu = unsafe { libc::mmap(std::ptr::null_mut(), len as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) } as *mut u8;
        // Four blocks over the end of piece 2 (two on each side), in one run.
        let at = 3 * PIECE - 2 * block;
        space.bind(gpu, &[(at, Some(chunk), 0, 4 * block)]).unwrap();
        // SAFETY: inside our mapping.
        unsafe {
            for k in 0..(2 * block) as usize {
                *cpu.add(k) = (k % 251) as u8;
            }
        }
        // The first two blocks copied onto the last two: across the end.
        let copies = space.copies(at, at + 2 * block, 2 * block);
        assert!(copies.len() >= 1);
        gpu.run_once(|cb| unsafe {
            for (s, d, r) in &copies {
                gpu.device.cmd_copy_buffer(cb, *s, *d, &[*r]);
            }
            // Then a word on each side of the end (after the copy).
            let all = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::TRANSFER_READ).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
            gpu.device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &all, &[], &[]);
            let (b, o) = space.at(3 * PIECE - 4);
            gpu.device.cmd_fill_buffer(cb, b, o, 4, 0xaaaa_aaaa);
            let (b, o) = space.at(3 * PIECE);
            gpu.device.cmd_fill_buffer(cb, b, o, 4, 0xbbbb_bbbb);
        })
        .unwrap();
        // Chunk byte k is at space offset `at + k`; the piece ends at 2 blocks.
        let end = (2 * block) as usize;
        // SAFETY: inside our mapping.
        let mem = unsafe { std::slice::from_raw_parts(cpu, len as usize) };
        assert_eq!(&mem[end - 4..end], &[0xaa; 4], "the GPU's write just before the end");
        assert_eq!(&mem[end..end + 4], &[0xbb; 4], "the GPU's write just after it");
        for k in end + 4..2 * end {
            assert_eq!(mem[k], ((k - end) % 251) as u8, "byte {k}: copied across the end");
        }
        space.bind(gpu, &[(at, None, 0, 4 * block)]).unwrap();
    }
}
