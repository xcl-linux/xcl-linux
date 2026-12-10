//! The title's heap memory in the shared title space (`um`), where the GPU
//! reaches it at the same address, as on the console: blocks of a
//! power-of-two size class carved from 4 MiB reservations, bigger ones a
//! reservation each. `malloc` and `HeapAlloc` give these out; memory from
//! the host's heap is outside the space, and a title that hands such a
//! block to the GPU (the ray-tracing builder's build records, read by
//! address) gets zeros read and its stores dropped there.
//!
//! A block has 16 bytes in front of it: a tag with its class and its
//! distance from the slot's start, then the size asked for. [`owns`] tells
//! such a block from one of the host's heap (blocks given out before, or by
//! code that calls libc itself), which the callers hand back to libc.
//!
//! `XCL_HEAP_HOST=1`: the host's heap, as before.

use std::sync::Mutex;

use crate::um;

/// Bytes in front of a block.
pub const HEADER: usize = 16;
/// The tag's top bits.
const TAG: u64 = 0x5ace_u64 << 48;
const TAG_MASK: u64 = 0xffff_u64 << 48;
/// A reservation's size class: a block above [`CHUNK`] has its own.
const WHOLE: u64 = 0xff;
const CHUNK: usize = 4 << 20;
/// PAGE_READWRITE.
const READ_WRITE: u32 = 4;

/// Per class `1 << k`: free slots, and the rest of the current chunk.
static CLASSES: Mutex<Vec<(Vec<usize>, usize, usize)>> = Mutex::new(Vec::new());

/// Whether blocks come from the host's heap instead (`XCL_HEAP_HOST=1`).
pub fn host() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_HEAP_HOST").is_ok_and(|v| v == "1"))
}

fn reserve(len: usize) -> usize {
    let Some(at) = um::reserve(0, len, um::GRANULE, um::HIGH, um::SPACE.1, READ_WRITE, um::Kind::Private) else {
        return 0;
    };
    if !um::commit(at, len, READ_WRITE) {
        um::release(at);
        return 0;
    }
    at
}

/// `size` bytes aligned to `align` (a power of two; 16 at least), zeroed
/// with `zero`; 0 when the space is out.
pub fn alloc(size: usize, align: usize, zero: bool) -> usize {
    let align = align.max(HEADER);
    let Some(total) = size.max(1).checked_add(align) else { return 0 };
    let (slot, k) = if total <= CHUNK {
        let class = total.next_power_of_two().max(32);
        let k = class.trailing_zeros() as usize;
        let mut c = CLASSES.lock().unwrap_or_else(|e| e.into_inner());
        if c.len() <= k {
            c.resize_with(k + 1, || (Vec::new(), 0, 0));
        }
        let (free, next, end) = &mut c[k];
        let slot = match free.pop() {
            Some(s) => {
                if zero {
                    // SAFETY: a free slot of `class` bytes of ours.
                    unsafe { std::ptr::write_bytes(s as *mut u8, 0, class) };
                }
                s
            }
            None => {
                if *next == 0 || *next + class > *end {
                    let at = reserve(CHUNK);
                    if at == 0 {
                        return 0;
                    }
                    (*next, *end) = (at, at + CHUNK);
                }
                let s = *next;
                *next += class;
                s
            }
        };
        (slot, k as u64)
    } else {
        let at = reserve(total);
        if at == 0 {
            return 0;
        }
        (at, WHOLE)
    };
    // Slots are aligned to their class (a power of two above `align`),
    // reservations to 64 KiB: `slot + align` is aligned (alignments above
    // 64 KiB are met by the class only).
    let mut p = slot + align;
    if p % align != 0 {
        p = (slot + align).next_multiple_of(align);
    }
    let word = TAG | ((p - slot) as u64) << 8 | k;
    // SAFETY: the header lies in the block's alignment gap.
    unsafe { ((p - HEADER) as *mut [u64; 2]).write([word, size as u64]) };
    p
}

/// Whether `p` is a block of [`alloc`].
pub fn owns(p: usize) -> bool {
    if p < um::SPACE.0 + HEADER || p >= um::SPACE.1 || p % 16 != 0 || um::page_at(p - HEADER).is_none() {
        return false;
    }
    // SAFETY: committed title memory, in front of `p`.
    let word = unsafe { ((p - HEADER) as *const u64).read() };
    word & TAG_MASK == TAG
}

/// The size asked for of a block of ours.
pub fn size_of(p: usize) -> usize {
    // SAFETY: a block of ours (`owns`).
    unsafe { ((p - HEADER + 8) as *const u64).read() as usize }
}

/// Gives back a block of ours.
pub fn free(p: usize) {
    // SAFETY: a block of ours (`owns`).
    let word = unsafe { ((p - HEADER) as *const u64).read() };
    // The tag goes: a second free of the block is not taken for ours.
    // SAFETY: as above.
    unsafe { ((p - HEADER) as *mut u64).write(0) };
    let slot = p - ((word >> 8) & 0xffff_ffff) as usize;
    let k = word & 0xff;
    if k == WHOLE {
        um::release(slot);
        return;
    }
    let mut c = CLASSES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((free, _, _)) = c.get_mut(k as usize) {
        free.push(slot);
    }
}

/// A block of `size` with the first bytes of `p` (ours), `p` given back.
pub fn realloc(p: usize, size: usize, align: usize) -> usize {
    let q = alloc(size, align, false);
    if q != 0 {
        // SAFETY: both blocks hold at least the copied length.
        unsafe { std::ptr::copy_nonoverlapping(p as *const u8, q as *mut u8, size_of(p).min(size)) };
        free(p);
    }
    q
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_lie_in_the_space_and_come_back() {
        let sizes = [1usize, 15, 16, 100, 4000, 70_000, 5 << 20];
        let blocks: Vec<usize> = sizes.iter().map(|&n| alloc(n, 16, true)).collect();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (&p, &n) in blocks.iter().zip(&sizes) {
            assert!(p != 0 && p % 16 == 0 && owns(p), "{n}");
            assert!(um::page_at(p).is_some(), "GPU memory: {n}");
            assert_eq!(size_of(p), n);
            // SAFETY: the block holds `n` bytes, zeroed.
            unsafe {
                assert!(std::slice::from_raw_parts(p as *const u8, n).iter().all(|&b| b == 0));
                std::ptr::write_bytes(p as *mut u8, 7, n);
            }
            spans.push((p, p + n));
        }
        spans.sort_unstable();
        for w in spans.windows(2) {
            assert!(w[0].1 <= w[1].0);
        }
        let p = blocks[3];
        let q = realloc(p, 300, 16);
        // SAFETY: the copied bytes.
        assert!(unsafe { std::slice::from_raw_parts(q as *const u8, 100) }.iter().all(|&b| b == 7));
        assert!(!owns(p), "a freed block is no longer ours");
        for &b in blocks.iter().filter(|&&b| b != p) {
            free(b);
        }
        free(q);
        let a = alloc(64, 4096, false);
        assert!(a % 4096 == 0 && owns(a));
        free(a);
    }

    #[test]
    fn host_blocks_are_not_ours() {
        // SAFETY: plain allocation.
        let p = unsafe { libc::malloc(64) } as usize;
        assert!(!owns(p));
        // SAFETY: ours to free.
        unsafe { libc::free(p as *mut _) };
    }
}
