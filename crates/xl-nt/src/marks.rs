//! The descriptor slots the title writes, told by its own code (VIctoria's
//! renderer port #2, `victory-gpu/src/port_descriptors.rs`), instead of
//! looked for on the heap's pages.
//!
//! The title fills its shader-visible view heap (one placed heap of 1.2M
//! 32-byte slots, 38 MB) from a few places in its code
//! ([`crate::title_patch`] hooks them): six record stores, its 128-byte
//! table copy, two calls of its own `memcpy`; and through the C runtime's
//! `memcpy`, `memmove` and `memset` (wrapped at their import). Each marks
//! the slots it wrote in a map of slots and a map of 4 KiB chunks;
//! [`take`] hands them out. In VIctoria's 1440p bench (2026-12-05) this
//! told 91k slots a frame for 0.65 ms of taking, with no slot found by its
//! page fallback; our scan of the heap's pages before each submission cost
//! 24.5 ms a frame.
//!
//! The patched code reads [`MARKS`] (its layout is fixed: start, length,
//! map of slots, map of chunks): a length of 0 marks nothing.

use std::sync::atomic::{
    AtomicPtr, AtomicU8, AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};

/// What the patched code reads: the heap's first byte, its length (0:
/// none), the map of slots, the map of chunks of [`CHUNK`] slots.
#[repr(C)]
pub struct Marks {
    start: AtomicU64,
    len: AtomicU64,
    slots: AtomicPtr<AtomicU8>,
    chunks: AtomicPtr<AtomicU8>,
}

const _: () = assert!(size_of::<Marks>() == 32);

pub static MARKS: Marks = Marks {
    start: AtomicU64::new(0),
    len: AtomicU64::new(0),
    slots: AtomicPtr::new(std::ptr::null_mut()),
    chunks: AtomicPtr::new(std::ptr::null_mut()),
};

/// Slots a byte of the map of chunks stands for (4 KiB of records).
pub const CHUNK: usize = 128;

/// Bytes of a slot.
const SLOT: u64 = 32;

/// How many of the title's writers were hooked ([`crate::title_patch`]):
/// the marks stand for the heap's writes only if all were.
static HOOKED: AtomicUsize = AtomicUsize::new(0);
/// How many writers there are to hook.
pub const WRITERS: usize = 9;

/// Told by [`crate::title_patch`]: `n` writers hooked.
pub fn hooked(n: usize) {
    HOOKED.store(n, Relaxed);
}

/// Whether every writer of the title's was hooked, and the runtime's
/// `memcpy` and `memmove` wrapped ([`import`]).
pub fn working() -> bool {
    HOOKED.load(Relaxed) == WRITERS && REAL[0][0].load(Relaxed) != 0 && REAL[1][0].load(Relaxed) != 0 && !MISSED.load(Relaxed)
}

/// The heap whose slots are marked.
struct Adopted {
    start: u64,
    count: usize,
    slots: &'static [AtomicU8],
    chunks: &'static [AtomicU8],
    /// Runs of slots marked whole by long copies: first → end.
    spans: std::sync::Mutex<std::collections::BTreeMap<u32, u32>>,
}

static ADOPTED: std::sync::RwLock<Option<Adopted>> = std::sync::RwLock::new(None);

/// A shader-visible view heap of `count` slots at `start`: the first one
/// made while the writers are hooked is the one whose slots are marked.
/// Whether it is.
pub fn adopt(start: u64, count: u32) -> bool {
    working() && adopt_now(start, count)
}

/// [`adopt`] whether or not the writers were hooked (tests of the crates
/// that take the marks).
pub fn adopt_now(start: u64, count: u32) -> bool {
    let mut adopted = ADOPTED.write().unwrap_or_else(|e| e.into_inner());
    if adopted.is_some() {
        return false;
    }
    let count = count as usize;
    // Never freed: a store of the title's may be marking while the heap
    // goes (a few MB at most, once).
    let leak = |n: usize| -> &'static [AtomicU8] { Box::leak((0..n).map(|_| AtomicU8::new(0)).collect()) };
    let (slots, chunks) = (leak(count), leak(count.div_ceil(CHUNK)));
    MARKS.slots.store(slots.as_ptr().cast_mut(), Release);
    MARKS.chunks.store(chunks.as_ptr().cast_mut(), Release);
    MARKS.start.store(start, Release);
    // Last: code that sees a length sees the rest.
    MARKS.len.store(count as u64 * SLOT, Release);
    *adopted = Some(Adopted { start, count, slots, chunks, spans: Default::default() });
    true
}

/// The heap at `start` goes: nothing more is marked for it.
pub fn let_go(start: u64) {
    let mut adopted = ADOPTED.write().unwrap_or_else(|e| e.into_inner());
    if adopted.as_ref().is_some_and(|a| a.start == start) {
        MARKS.len.store(0, Release);
        *adopted = None;
    }
}

/// Whether the heap at `start` is the one whose slots are marked.
pub fn adopted(start: u64) -> bool {
    ADOPTED.read().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|a| a.start == start)
}

/// Marks the slot at `handle` (a record our own calls wrote), if it is in
/// the marked heap; whether it was.
#[inline]
pub fn mark(handle: u64) -> bool {
    let len = MARKS.len.load(Acquire);
    let at = handle.wrapping_sub(MARKS.start.load(Relaxed));
    if len == 0 || at >= len {
        return false;
    }
    let slot = (at / SLOT) as usize;
    // SAFETY: the maps are leaked and as long as the length says.
    unsafe {
        (*MARKS.slots.load(Relaxed).add(slot)).store(1, Release);
        (*MARKS.chunks.load(Relaxed).add(slot / CHUNK)).store(1, Release);
    }
    true
}

/// Marks every slot of the marked heap with a byte in `[to, to + n)`
/// (a slot made null by a copy must be made again too); how many.
pub fn mark_range(to: u64, n: u64) -> u64 {
    let len = MARKS.len.load(Acquire);
    if len == 0 || n == 0 {
        return 0;
    }
    let start = MARKS.start.load(Relaxed);
    let (lo, hi) = (to.max(start), to.saturating_add(n).min(start + len));
    if lo >= hi {
        return 0;
    }
    let adopted = ADOPTED.read().unwrap_or_else(|e| e.into_inner());
    let Some(a) = adopted.as_ref().filter(|a| a.start == start) else { return 0 };
    let first = ((lo - start) / SLOT) as usize;
    let end = ((hi - start).div_ceil(SLOT) as usize).min(a.count);
    if first >= end {
        return 0;
    }
    if end - first >= CHUNK {
        // Long: noted as a run, not slot by slot.
        let (mut lo, mut hi) = (first as u32, end as u32);
        let mut spans = a.spans.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((&s, &e)) = spans.range(..=lo).next_back()
            && e >= lo
        {
            if e >= hi {
                return (end - first) as u64;
            }
            spans.remove(&s);
            lo = s;
        }
        while let Some((&s, &e)) = spans.range(lo..=hi).next() {
            spans.remove(&s);
            hi = hi.max(e);
        }
        spans.insert(lo, hi);
        return (end - first) as u64;
    }
    for chunk in first / CHUNK..=(end - 1) / CHUNK {
        let (lo, hi) = ((chunk * CHUNK).max(first), ((chunk + 1) * CHUNK).min(end));
        for slot in &a.slots[lo..hi] {
            slot.store(1, Release);
        }
        a.chunks[chunk].store(1, Release);
    }
    (end - first) as u64
}

/// Whether `[to, to + n)` touches the marked heap.
pub fn touches(to: u64, n: u64) -> bool {
    let len = MARKS.len.load(Acquire);
    let start = MARKS.start.load(Relaxed);
    len != 0 && n != 0 && to < start + len && to.saturating_add(n) > start
}

/// The marked slots of the heap at `start`, each mark cleared, as runs
/// `(first, count)` in order; `None` if it is not the marked heap.
pub fn take(start: u64) -> Option<Vec<(u32, u32)>> {
    let adopted = ADOPTED.read().unwrap_or_else(|e| e.into_inner());
    let a = adopted.as_ref().filter(|a| a.start == start)?;
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for (c, chunk) in a.chunks.iter().enumerate() {
        if chunk.load(Relaxed) == 0 {
            continue;
        }
        // Cleared before its slots are read: a mark set meanwhile sets it again.
        chunk.swap(0, AcqRel);
        let first = c * CHUNK;
        for (i, slot) in a.slots[first..(first + CHUNK).min(a.count)].iter().enumerate() {
            if slot.load(Relaxed) == 0 || slot.swap(0, AcqRel) == 0 {
                continue;
            }
            let index = (first + i) as u32;
            match runs.last_mut() {
                Some((at, len)) if *at + *len == index => *len += 1,
                _ => runs.push((index, 1)),
            }
        }
    }
    let spans = std::mem::take(&mut *a.spans.lock().unwrap_or_else(|e| e.into_inner()));
    if !spans.is_empty() {
        runs.extend(spans.into_iter().map(|(first, end)| (first, end - first)));
        runs.sort_unstable();
        runs.dedup_by(|next, prev| {
            if next.0 > prev.0 + prev.1 {
                return false;
            }
            prev.1 = prev.1.max(next.0 + next.1 - prev.0);
            true
        });
    }
    let n: u64 = runs.iter().map(|&(_, n)| u64::from(n)).sum();
    TAKEN.fetch_add(n, Relaxed);
    Some(runs)
}

/// Clears the marks of slots `first..end` of the heap at `start` (their
/// chunks' stay set), for a caller about to read those slots itself (a
/// descriptor table mirrored as it is filled): a write after the clear
/// marks its slot again. Runs noted whole are left. How many were marked.
pub fn unmark(start: u64, first: u32, end: u32) -> u32 {
    let adopted = ADOPTED.read().unwrap_or_else(|e| e.into_inner());
    let Some(a) = adopted.as_ref().filter(|a| a.start == start) else { return 0 };
    let end = (end as usize).min(a.count);
    let mut n = 0;
    for slot in a.slots.get(first as usize..end).unwrap_or_default() {
        if slot.load(Relaxed) != 0 && slot.swap(0, AcqRel) != 0 {
            n += 1;
        }
    }
    n
}

/// The marked heap: its start and slots.
pub fn heap() -> Option<(u64, u32)> {
    ADOPTED.read().unwrap_or_else(|e| e.into_inner()).as_ref().map(|a| (a.start, a.count as u32))
}

/// The marked slots of the heap at `start` as runs `f(first, count)`,
/// marks left as they are (a look ahead of [`take`]: slots taken meanwhile
/// are not told of again). Whether it is the marked heap.
pub fn peek(start: u64, mut f: impl FnMut(u32, u32)) -> bool {
    let adopted = ADOPTED.read().unwrap_or_else(|e| e.into_inner());
    let Some(a) = adopted.as_ref().filter(|a| a.start == start) else { return false };
    for (c, chunk) in a.chunks.iter().enumerate() {
        if chunk.load(Relaxed) == 0 {
            continue;
        }
        let first = c * CHUNK;
        let mut run: Option<(u32, u32)> = None;
        for (i, slot) in a.slots[first..(first + CHUNK).min(a.count)].iter().enumerate() {
            if slot.load(Relaxed) == 0 {
                continue;
            }
            let index = (first + i) as u32;
            run = match run {
                Some((at, len)) if at + len == index => Some((at, len + 1)),
                Some((at, len)) => {
                    f(at, len);
                    Some((index, 1))
                }
                None => Some((index, 1)),
            };
        }
        if let Some((at, len)) = run {
            f(at, len);
        }
    }
    let spans: Vec<(u32, u32)> = a.spans.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|(&s, &e)| (s, e - s)).collect();
    for (s, n) in spans {
        f(s, n);
    }
    true
}

/// Pages of the marked heap made read-only to catch a writer no mark
/// tells of (`XEL_DESC_CATCH=1`, diagnostics): 0 is a free entry.
static CAUGHT: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
/// Pages caught so far (at most [`CATCH_MOST`]).
static CATCHES: AtomicUsize = AtomicUsize::new(0);
const CATCH_MOST: usize = 256;

/// `XEL_DESC_CATCH=1`: the next write to the page of `at` (a slot that
/// changed with no mark) is caught, and who wrote it is said.
pub fn catch_writer(at: u64) {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("XEL_DESC_CATCH").is_ok_and(|v| v == "1"));
    if !*ON || CATCHES.load(Relaxed) >= CATCH_MOST {
        return;
    }
    static ADDED: std::sync::Once = std::sync::Once::new();
    ADDED.call_once(|| {
        crate::except::AddVectoredExceptionHandler(1, caught as *const () as usize);
    });
    let page = at & !0xfff;
    if CAUGHT.iter().any(|c| c.load(Acquire) == page) {
        return;
    }
    let Some(free) = CAUGHT.iter().find(|c| c.compare_exchange(0, page, AcqRel, Relaxed).is_ok()) else { return };
    CATCHES.fetch_add(1, Relaxed);
    // SAFETY: a page of the title's heap, made writable again when caught.
    if unsafe { libc::mprotect(page as *mut _, 0x1000, libc::PROT_READ) } != 0 {
        free.store(0, Release);
    }
}

/// The vectored handler of [`catch_writer`]: a write to a caught page is
/// said (once a place), the page made writable, the write done again.
extern "win64" fn caught(p: *mut crate::abi::ExceptionPointers) -> i32 {
    // SAFETY: the dispatcher's pointers.
    let rec = unsafe { &*(*p).ExceptionRecord };
    if rec.ExceptionCode != 0xc000_0005 || rec.ExceptionInformation[0] != 1 {
        return crate::abi::EXCEPTION_CONTINUE_SEARCH;
    }
    let at = rec.ExceptionInformation[1];
    let page = at & !0xfff;
    let Some(c) = CAUGHT.iter().find(|c| c.load(Acquire) == page) else { return crate::abi::EXCEPTION_CONTINUE_SEARCH };
    // SAFETY: the page made read-only by `catch_writer`.
    unsafe { libc::mprotect(page as *mut _, 0x1000, libc::PROT_READ | libc::PROT_WRITE) };
    c.store(0, Release);
    static SAID: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
    let rip = rec.ExceptionAddress;
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !said.contains(&rip) {
        said.push(rip);
        let slot = at.wrapping_sub(MARKS.start.load(Relaxed)) / SLOT;
        // SAFETY: the dispatcher's context; the top of the writer's stack
        // (its return address when it is a leaf, as the runtime's copies).
        let back = unsafe { ((*(*p).ContextRecord).Rsp as *const u64).read() };
        let start = MARKS.start.load(Relaxed) as usize;
        eprintln!(
            "xel-linux: descriptor marks: slot {slot} written with no mark by {} (back to {}); there: {:?}; the heap: {:?}",
            crate::except::where_is(rip),
            crate::except::where_is(back),
            crate::um::describe(at as usize),
            crate::um::describe(start)
        );
    }
    crate::abi::EXCEPTION_CONTINUE_EXECUTION
}

/// Slots handed out by [`take`] since the start (diagnostics).
pub static TAKEN: AtomicU64 = AtomicU64::new(0);

type Copy = unsafe extern "win64" fn(*mut u8, *const u8, usize) -> *mut u8;
type Fill = unsafe extern "win64" fn(*mut u8, i32, usize) -> *mut u8;

/// Different functions each name may be bound to (the runtime's own and
/// ours, say), each with a wrapper of its own.
const TARGETS: usize = 4;

/// What `memcpy`, `memmove`, `memset` (by [`TARGETS`]) and the title's own
/// `memcpy` (`REAL[3][0]`) are, behind the functions their calls are bound to.
static REAL: [[AtomicUsize; TARGETS]; 4] = [const { [const { AtomicUsize::new(0) }; TARGETS] }; 4];

/// What the title's import of `name` (bound to `address`) is bound to:
/// `memcpy`, `memmove` and `memset` mark what they write into the heap
/// (VIctoria: 20k records a frame came this way), whichever DLL they come
/// from. Anything else as it was.
pub fn import(name: &str, address: usize) -> usize {
    let (which, ours): (usize, [usize; TARGETS]) = match name {
        "memcpy" => (0, [copy::<0, 0> as *const () as usize, copy::<0, 1> as *const () as usize, copy::<0, 2> as *const () as usize, copy::<0, 3> as *const () as usize]),
        "memmove" => (1, [copy::<1, 0> as *const () as usize, copy::<1, 1> as *const () as usize, copy::<1, 2> as *const () as usize, copy::<1, 3> as *const () as usize]),
        "memset" => (2, [fill::<0> as *const () as usize, fill::<1> as *const () as usize, fill::<2> as *const () as usize, fill::<3> as *const () as usize]),
        _ => return address,
    };
    for (k, real) in REAL[which].iter().enumerate() {
        match real.compare_exchange(0, address, AcqRel, Acquire) {
            Ok(_) => return ours[k],
            Err(now) if now == address => return ours[k],
            Err(_) => {}
        }
    }
    // More targets than wrappers: left alone, and the marks not trusted.
    MISSED.store(true, Relaxed);
    address
}

/// A `memcpy`, `memmove` or `memset` bound without a wrapper.
static MISSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The function the title's patched calls of its own `memcpy` (at `real`)
/// go to.
pub fn title_copy_hook(real: usize) -> usize {
    REAL[3][0].store(real, Relaxed);
    copy::<3, 0> as *const () as usize
}

/// `memcpy` (`F` 0), `memmove` (1), the title's `memcpy` (3), target `K`.
unsafe extern "win64" fn copy<const F: usize, const K: usize>(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
    // SAFETY: the function the title asked for, noted before it ran, with its arguments.
    let out = unsafe { std::mem::transmute::<usize, Copy>(REAL[F][K].load(Relaxed))(to, from, n) };
    mark_range(to as u64, n as u64);
    out
}

unsafe extern "win64" fn fill<const K: usize>(to: *mut u8, byte: i32, n: usize) -> *mut u8 {
    // SAFETY: as above.
    let out = unsafe { std::mem::transmute::<usize, Fill>(REAL[2][K].load(Relaxed))(to, byte, n) };
    mark_range(to as u64, n as u64);
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// One heap for every test of the process (the marks are global).
    pub(crate) fn heap() -> (u64, u32) {
        static HEAP: std::sync::OnceLock<(u64, u32)> = std::sync::OnceLock::new();
        *HEAP.get_or_init(|| {
            let count = 4 * CHUNK as u32;
            let bytes: &'static mut [u8] = Box::leak(vec![0u8; count as usize * 32].into_boxed_slice());
            let start = bytes.as_mut_ptr() as u64;
            assert!(adopt_now(start, count));
            (start, count)
        })
    }

    pub(crate) static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// A look at the marks tells the same runs as a take, and leaves them
    /// for the take.
    #[test]
    fn a_peek_leaves_the_marks_for_the_take() {
        let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let (start, _) = heap();
        let _ = take(start);
        assert!(mark(start + 3 * 32));
        assert!(mark(start + 4 * 32));
        assert!(mark(start + 200 * 32));
        assert_eq!(mark_range(start + 300 * 32, 200 * 32), 200);
        let mut seen = Vec::new();
        assert!(peek(start, |a, n| seen.push((a, n))));
        seen.sort_unstable();
        assert_eq!(seen, vec![(3, 2), (200, 1), (300, 200)]);
        assert_eq!(heap_of(), Some(start));
        assert_eq!(take(start), Some(vec![(3, 2), (200, 1), (300, 200)]), "still there for the take");
        let mut after = Vec::new();
        peek(start, |a, n| after.push((a, n)));
        assert!(after.is_empty(), "taken");
        assert!(!peek(start + 32, |_, _| {}), "not the marked heap");
    }

    fn heap_of() -> Option<u64> {
        super::heap().map(|h| h.0)
    }

    #[test]
    fn marks_are_taken_once_as_runs() {
        let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let (start, count) = heap();
        let _ = take(start);
        assert!(mark(start + 3 * 32));
        assert!(mark(start + 4 * 32 + 31));
        assert!(mark(start + 200 * 32));
        assert!(!mark(start - 1), "before the heap");
        assert!(!mark(start + u64::from(count) * 32), "past its end");
        assert_eq!(take(start), Some(vec![(3, 2), (200, 1)]));
        assert_eq!(take(start), Some(vec![]), "taken once");
        assert_eq!(take(start + 32), None, "not the marked heap");
    }

    #[test]
    fn ranges_mark_every_slot_they_touch() {
        let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let (start, count) = heap();
        let _ = take(start);
        // Bytes 40..72: slots 1 and 2.
        assert_eq!(mark_range(start + 40, 32), 2);
        // Over the heap's start: only what is in it.
        assert_eq!(mark_range(start - 64, 96), 1);
        assert_eq!(take(start), Some(vec![(0, 3)]));
        // Long copies are noted as runs and merged.
        assert_eq!(mark_range(start + 10 * 32, 200 * 32), 200);
        assert_eq!(mark_range(start + 150 * 32, 200 * 32), 200);
        assert!(mark(start + 400 * 32));
        assert_eq!(take(start), Some(vec![(10, 340), (400, 1)]));
        assert_eq!(mark_range(start + u64::from(count) * 32, 64), 0);
    }

    /// The runtime's functions, wrapped: they do what they did and mark
    /// what they wrote into the heap.
    #[test]
    fn wrapped_copies_mark_what_they_write() {
        let _s = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let (start, _) = heap();
        let _ = take(start);
        unsafe extern "win64" fn real_copy(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
            // SAFETY: the test's buffers.
            unsafe { std::ptr::copy(from, to, n) };
            to
        }
        unsafe extern "win64" fn real_fill(to: *mut u8, b: i32, n: usize) -> *mut u8 {
            // SAFETY: as above.
            unsafe { std::ptr::write_bytes(to, b as u8, n) };
            to
        }
        let c = import("memcpy", real_copy as *const () as usize);
        assert_eq!(import("memcpy", real_copy as *const () as usize), c, "the same target, the same wrapper");
        unsafe extern "win64" fn other_copy(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
            // Byte by byte, from the end (not folded into `real_copy`).
            for i in (0..n).rev() {
                // SAFETY: the test's buffers.
                unsafe { std::ptr::write_volatile(to.add(i), *from.add(i)) };
            }
            to
        }
        let c2 = import("memcpy", other_copy as *const () as usize);
        assert_ne!(c2, c, "another target, another wrapper");
        let f = import("memset", real_fill as *const () as usize);
        assert_eq!(import("strlen", 0x1234), 0x1234);
        let src = [7u8; 64];
        // SAFETY: the wrappers with buffers of ours (the test heap).
        unsafe {
            let c: Copy = std::mem::transmute(c);
            let f: Fill = std::mem::transmute(f);
            let to = (start + 5 * 32) as *mut u8;
            assert_eq!(c(to, src.as_ptr(), 64), to);
            assert_eq!(std::slice::from_raw_parts(to, 64), &src);
            f((start + 9 * 32) as *mut u8, 0, 32);
            let c2: Copy = std::mem::transmute(c2);
            c2((start + 12 * 32) as *mut u8, src.as_ptr(), 1);
            assert_eq!(*((start + 9 * 32) as *const u8), 0);
        }
        assert_eq!(take(start), Some(vec![(5, 2), (9, 1), (12, 1)]));
    }
}
