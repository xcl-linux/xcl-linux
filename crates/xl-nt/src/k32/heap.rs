//! Heaps and virtual memory.
//!
//! Heap blocks come from malloc with a 16-byte header holding the size (for
//! `HeapSize`), so they stay 16-aligned as on Windows. Virtual memory is
//! `mmap` with our own table of reservations, so queries answer from what we
//! know rather than from the kernel (the console's placeholders come later,
//! on the same table).

#![allow(non_snake_case)]


pub const PROCESS_HEAP: usize = 0x0050_0000_0000;
const HEAP_ZERO_MEMORY: u32 = 0x8;
const HEADER: usize = 16;

pub extern "win64" fn GetProcessHeap() -> usize {
    PROCESS_HEAP
}

pub extern "win64" fn HeapCreate(_opts: u32, _initial: usize, _max: usize) -> usize {
    PROCESS_HEAP
}

pub extern "win64" fn HeapDestroy(_h: usize) -> u32 {
    1
}

pub extern "win64" fn HeapValidate(_h: usize, _f: u32, _p: usize) -> u32 {
    1
}

pub extern "win64" fn HeapSetInformation(_h: usize, _class: u32, _info: usize, _len: usize) -> u32 {
    1
}

pub fn alloc(size: usize, zero: bool) -> usize {
    if !crate::space_heap::host() {
        return crate::space_heap::alloc(size, 16, zero);
    }
    // SAFETY: plain allocation.
    let p = unsafe {
        if zero {
            libc::calloc(1, size + HEADER)
        } else {
            libc::malloc(size + HEADER)
        }
    } as usize;
    if p == 0 {
        return 0;
    }
    // SAFETY: our header.
    unsafe { *(p as *mut usize) = size };
    p + HEADER
}

pub fn free(p: usize) {
    if crate::space_heap::owns(p) {
        crate::space_heap::free(p);
        return;
    }
    if p != 0 {
        // SAFETY: a block from `alloc`.
        unsafe { libc::free((p - HEADER) as *mut _) };
    }
}

pub fn size_of(p: usize) -> usize {
    if crate::space_heap::owns(p) {
        return crate::space_heap::size_of(p);
    }
    // SAFETY: a block from `alloc`.
    unsafe { *((p - HEADER) as *const usize) }
}

pub extern "win64" fn HeapAlloc(_h: usize, flags: u32, size: usize) -> usize {
    let p = alloc(size, flags & HEAP_ZERO_MEMORY != 0);
    if p == 0 {
        crate::teb::set_last_error(8);
    }
    p
}

pub extern "win64" fn HeapFree(_h: usize, _flags: u32, p: usize) -> u32 {
    free(p);
    1
}

pub extern "win64" fn HeapSize(_h: usize, _flags: u32, p: usize) -> usize {
    if p == 0 { usize::MAX } else { size_of(p) }
}

pub extern "win64" fn HeapReAlloc(_h: usize, flags: u32, p: usize, size: usize) -> usize {
    if p == 0 {
        return HeapAlloc(0, flags, size);
    }
    let old = size_of(p);
    if crate::space_heap::owns(p) {
        let q = crate::space_heap::realloc(p, size, 16);
        if q == 0 {
            crate::teb::set_last_error(8);
        } else if flags & HEAP_ZERO_MEMORY != 0 && size > old {
            // SAFETY: the grown tail of the new block.
            unsafe { std::ptr::write_bytes((q + old) as *mut u8, 0, size - old) };
        }
        return q;
    }
    // SAFETY: a block from `alloc`.
    let n = unsafe { libc::realloc((p - HEADER) as *mut _, size + HEADER) } as usize;
    if n == 0 {
        crate::teb::set_last_error(8);
        return 0;
    }
    // SAFETY: our header, then the grown tail.
    unsafe {
        *(n as *mut usize) = size;
        if flags & HEAP_ZERO_MEMORY != 0 && size > old {
            std::ptr::write_bytes((n + HEADER + old) as *mut u8, 0, size - old);
        }
    }
    n + HEADER
}

// --- Virtual memory ----------------------------------------------------------

pub const MEM_COMMIT: u32 = 0x1000;
pub const MEM_RESERVE: u32 = 0x2000;
pub const MEM_DECOMMIT: u32 = 0x4000;
pub const MEM_RELEASE: u32 = 0x8000;
pub const MEM_FREE: u32 = 0x10000;
pub const MEM_PRIVATE: u32 = 0x20000;

use crate::um;

pub use um::prot_to_linux;

pub const MEM_RESERVE_PLACEHOLDER: u32 = 0x4_0000;
pub const MEM_REPLACE_PLACEHOLDER: u32 = 0x4000;
pub const MEM_LARGE_PAGES: u32 = 0x2000_0000;

/// Where a reservation without an address goes: above 4 GiB in the shared
/// space, as on the console.
pub fn reserve(addr: usize, size: usize, prot: u32, kind: um::Kind) -> usize {
    um::reserve(addr, size, 0, um::HIGH, um::SPACE.1, prot, kind).unwrap_or(0)
}

pub extern "win64" fn VirtualAlloc(addr: usize, size: usize, kind: u32, prot: u32) -> usize {
    if size == 0 {
        crate::teb::set_last_error(87);
        return 0;
    }
    if kind & MEM_RESERVE != 0 || addr == 0 {
        let what = if kind & MEM_RESERVE_PLACEHOLDER != 0 { um::Kind::Physical } else { um::Kind::Private };
        let base = reserve(addr, size + (addr & (um::GRANULE - 1)), prot, what);
        if base == 0 {
            crate::teb::set_last_error(if addr != 0 { 487 } else { 8 });
            return 0;
        }
        um::note_origin(base, size, "VirtualAlloc", kind as u64, prot);
        let at = if addr != 0 { addr } else { base };
        if kind & MEM_COMMIT != 0 && !um::commit(at, size, prot) {
            um::release(base);
            crate::teb::set_last_error(8);
            return 0;
        }
        return at;
    }
    if !um::commit(addr, size, prot) {
        crate::teb::set_last_error(487);
        return 0;
    }
    addr
}

pub extern "win64" fn VirtualFree(addr: usize, size: usize, kind: u32) -> u32 {
    let ok = if kind & MEM_RELEASE != 0 {
        // Splitting or joining placeholders changes nothing here.
        kind & 0x3 != 0 || um::release(addr)
    } else {
        um::decommit(addr, size)
    };
    if !ok {
        crate::teb::set_last_error(487);
    }
    ok as u32
}

pub extern "win64" fn VirtualProtect(addr: usize, size: usize, prot: u32, old: *mut u32) -> u32 {
    let before = match um::protect(addr, size, prot) {
        Some(b) => b,
        None => {
            // Not a reservation of ours (an image): protect it all the same.
            let start = addr & !(um::PAGE - 1);
            let end = (addr + size).next_multiple_of(um::PAGE);
            // SAFETY: the title's pages.
            if unsafe { libc::mprotect(start as *mut _, end - start, prot_to_linux(prot)) } != 0 {
                crate::teb::set_last_error(487);
                return 0;
            }
            0x02
        }
    };
    if !old.is_null() {
        // SAFETY: the caller's out parameter.
        unsafe { *old = before };
    }
    1
}

/// `MEMORY_BASIC_INFORMATION` (x64).
#[repr(C)]
pub struct MemoryBasicInformation {
    pub BaseAddress: usize,
    pub AllocationBase: usize,
    pub AllocationProtect: u32,
    pub PartitionId: u16,
    pub RegionSize: usize,
    pub State: u32,
    pub Protect: u32,
    pub Type: u32,
}

pub extern "win64" fn VirtualQuery(addr: usize, out: *mut MemoryBasicInformation, len: usize) -> usize {
    if len < std::mem::size_of::<MemoryBasicInformation>() {
        return 0;
    }
    let page = addr & !(um::PAGE - 1);
    let info = match um::query(addr) {
        Some((base, alloc, size, committed, prot, alloc_prot)) => MemoryBasicInformation {
            BaseAddress: base,
            AllocationBase: alloc,
            AllocationProtect: alloc_prot,
            PartitionId: 0,
            RegionSize: size,
            State: if committed { MEM_COMMIT } else { MEM_RESERVE },
            Protect: prot,
            Type: MEM_PRIVATE,
        },
        None => match crate::image::image_at(addr) {
            Some(m) => MemoryBasicInformation {
                BaseAddress: page,
                AllocationBase: m.base,
                AllocationProtect: 0x80,
                PartitionId: 0,
                RegionSize: m.base + m.size - page,
                State: MEM_COMMIT,
                Protect: 0x02,
                Type: 0x100_0000,
            },
            None => MemoryBasicInformation {
                BaseAddress: page,
                AllocationBase: 0,
                AllocationProtect: 0,
                PartitionId: 0,
                RegionSize: um::PAGE,
                State: MEM_FREE,
                Protect: 0x01,
                Type: 0,
            },
        },
    };
    // SAFETY: the caller's buffer, size checked.
    unsafe { out.write(info) };
    std::mem::size_of::<MemoryBasicInformation>()
}
