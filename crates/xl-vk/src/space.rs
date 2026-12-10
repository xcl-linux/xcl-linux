//! The title's address space on the GPU: sparse buffers of [`PIECE`] bytes
//! placed back to back (buffer device address capture and replay), so that
//! the GPU address of the title's `va` is `base + (va - start)` as if it
//! were one buffer, while no buffer is over `maxBufferSize` (4 GiB on RADV;
//! one 128 GiB buffer worked there, but outside the spec). RADV hands such
//! addresses out from the top of the address space down: the first piece
//! made is the highest, each next one is asked right below it. A driver
//! that cannot place them gets the one buffer, with a warning. The memory
//! behind it is the title's own: each pool chunk (a sealed memfd) is made a
//! dma-buf by udmabuf and imported, and pages are bound where the title
//! maps them, many to one `vkQueueBindSparse`.
//!
//! udmabuf pins the chunk's pages: a page given back must be zeroed, not
//! punched out of the file (the GPU would keep the old one).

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
fn sparse(gpu: &Gpu, size: u64, opaque: Option<u64>) -> Result<(vk::Buffer, u64)> {
    let d = &gpu.device;
    // Its pages are bound to imported dma-bufs ([`Space::import`]): the
    // buffer says so (VUID-VkSparseMemoryBind-memory-02731).
    let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
    let mut at = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(opaque.unwrap_or(0));
    let mut flags = vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY;
    let mut info = vk::BufferCreateInfo::default().size(size).usage(USAGE).push_next(&mut external);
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
    pub fn new(gpu: &Gpu, size: u64) -> Result<Space> {
        let size = size.next_multiple_of(PIECE);
        // One space placed at a time: the driver hands replayed addresses
        // out from one region, and two spaces made at once ask for the same.
        static PLACING: Mutex<()> = Mutex::new(());
        let placing = PLACING.lock().unwrap_or_else(|e| e.into_inner());
        let placed = Self::placed(gpu, size).or_else(|e| {
            tracing::info!("placing the space again: {e:#}");
            Self::placed(gpu, size)
        });
        drop(placing);
        let (pieces, address) = match placed {
            Ok(p) => p,
            Err(e) => {
                tracing::warn!("the space as one buffer (over maxBufferSize, outside the spec): {e:#}");
                let (b, a) = sparse(gpu, size, None)?;
                (vec![b], a)
            }
        };
        let piece = if pieces.len() == 1 { size } else { PIECE };
        // SAFETY: our buffer.
        let block = unsafe { gpu.device.get_buffer_memory_requirements(pieces[0]) }.alignment;
        Ok(Space { pieces, piece, address, size, block, chunks: Mutex::new(Vec::new()) })
    }

    /// [`PIECE`]-sized buffers back to back: from the lowest up, and the
    /// first one's address.
    fn placed(gpu: &Gpu, size: u64) -> Result<(Vec<vk::Buffer>, u64)> {
        let n = size / PIECE;
        let destroy = |all: &[vk::Buffer]| {
            for &b in all {
                // SAFETY: ours, never used.
                unsafe { gpu.device.destroy_buffer(b, None) };
            }
        };
        // The highest first: an opaque address of RADV is its address.
        let (top, top_address) = sparse(gpu, PIECE, Some(0))?;
        // SAFETY: our buffer.
        let opaque = unsafe { gpu.device.get_buffer_opaque_capture_address(&vk::BufferDeviceAddressInfo::default().buffer(top)) };
        let mut all = vec![top];
        for i in 1..n {
            let want = top_address.wrapping_sub(i * PIECE);
            match sparse(gpu, PIECE, Some(opaque.wrapping_sub(i * PIECE))) {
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

    /// Imports `len` bytes of a sealed memfd; its index for [`Self::bind`].
    pub fn import(&self, gpu: &Gpu, memfd: i32, len: u64) -> Result<usize> {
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
    /// unbinds them when the chunk is `None`. All in one bind, waited for.
    pub fn bind(&self, gpu: &Gpu, runs: &[(u64, Option<usize>, u64, u64)]) -> Result<()> {
        if runs.is_empty() {
            return Ok(());
        }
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
        let info = vk::BindSparseInfo::default().buffer_binds(&buffer_binds);
        let d = &gpu.device;
        // SAFETY: binds of our sparse buffer, on the queue under its lock.
        unsafe {
            let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            {
                let q = gpu.queue.lock().unwrap_or_else(|e| e.into_inner());
                d.queue_bind_sparse(*q, &[info], fence).context("vkQueueBindSparse")?;
            }
            d.wait_for_fences(&[fence], true, u64::MAX)?;
            d.destroy_fence(fence, None);
        }
        Ok(())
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
        let gpu = match gpu() {
            Ok(g) => g,
            Err(e) => return skip_test("the_title_and_the_gpu_share_pages", e),
        };
        let space = Space::new(gpu, 1 << 36).unwrap();
        let block = space.block;
        let len = 16 * block;
        let fd = sealed_memfd("xl-vk-test", len as usize).unwrap();
        let chunk = match space.import(gpu, fd, len) {
            Ok(c) => c,
            Err(e) => return skip_test("the_title_and_the_gpu_share_pages", &format!("{e:#}")),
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
        space.bind(gpu, &[(b, None, 0, block)]).unwrap();
        out.destroy(gpu);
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
        let space = Space { pieces: vec![vk::Buffer::null(); 4], piece: 100, address: 0, size: 400, block: 1, chunks: Mutex::new(Vec::new()) };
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
        let space = Space::new(gpu, 16 << 30).unwrap();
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
