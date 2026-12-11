//! Title memory: one address space the CPU and the GPU share.
//!
//! Every reservation the title makes is placed in [`SPACE`] (or, failing
//! that, wherever Linux puts it). Committed pages in the space are 64 KiB
//! *pool pages*: slices of large file-backed chunks (memfds now; GPU memory
//! exported as a file later), mapped `MAP_SHARED` at the title's address.
//! The same pool page can be mapped at several addresses (the console's
//! physical pages), and the GPU side binds the same pages into one sparse
//! buffer at `address - SPACE.0` ([`set_listener`]), so a pointer means the
//! same bytes to both.
//!
//! Granularity: reservations are 64 KiB aligned, commits are 4 KiB pages
//! (a granule is backed by a pool page as soon as one of its pages is).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

pub const PAGE: usize = 4096;
pub const GRANULE: usize = 64 << 10;
/// The shared space: from 4 MiB to 128 GiB.
pub const SPACE: (usize, usize) = (4 << 20, 1 << 37);
/// The GPU sees the space as buffers of this many bytes each, from
/// `SPACE.0` on (`xl_vk::space::PIECE`): [`reserve`] keeps an allocation
/// that fits in one inside one, so nothing the title puts in it crosses
/// a buffer's end on the GPU.
pub const GPU_PIECE: usize = 2 << 30;
/// Where reservations without a 32-bit constraint start.
pub const HIGH: usize = 1 << 32;
const GRANULES: usize = (SPACE.1 - SPACE.0) / GRANULE;
const NONE: u32 = u32::MAX;

/// What the GPU side is told: a granule now shows a pool page, or nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Event {
    /// `len` bytes at `va` show pool pages from `page` on (consecutive).
    Bind { va: usize, len: usize, page: u32 },
    Unbind { va: usize, len: usize },
}

type Listener = Box<dyn Fn(&[Event]) + Send + Sync>;
static LISTENER: OnceLock<Listener> = OnceLock::new();

/// The GPU side's hook (set once, before the title runs).
pub fn set_listener(f: Listener) {
    let _ = LISTENER.set(f);
}

fn tell(events: &[Event]) {
    if let (Some(l), false) = (LISTENER.get(), events.is_empty()) {
        l(events);
    }
}

// --- The pool -------------------------------------------------------------------------

/// Where pool memory comes from: chunks of `CHUNK` bytes, each a file.
pub trait Provider: Send + Sync {
    /// A new chunk: a file descriptor that can be mapped `MAP_SHARED`.
    fn chunk(&self, index: usize, len: usize) -> Option<i32>;
    /// The pages `[first, first + n)` of a chunk are free again (their
    /// contents must read as zero when reused).
    fn discard(&self, fd: i32, offset: usize, len: usize) {
        // SAFETY: our own memfd.
        unsafe { libc::fallocate(fd, libc::FALLOC_FL_PUNCH_HOLE | libc::FALLOC_FL_KEEP_SIZE, offset as i64, len as i64) };
    }
}

/// Plain memfds: lazily backed by Linux, nothing on the GPU (stage 3).
struct Memfd;

impl Provider for Memfd {
    fn chunk(&self, index: usize, len: usize) -> Option<i32> {
        let name = std::ffi::CString::new(format!("xel-pool-{index}")).unwrap();
        // SAFETY: plain syscalls on a new fd.
        unsafe {
            let fd = libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC);
            if fd < 0 {
                return None;
            }
            if libc::ftruncate(fd, len as i64) != 0 {
                libc::close(fd);
                return None;
            }
            Some(fd)
        }
    }
}

static PROVIDER: OnceLock<Box<dyn Provider>> = OnceLock::new();

/// The GPU side's pool memory (set once, before the title runs). False
/// when too late: a pool page was handed out before, which fixed the pool
/// on plain memfds the GPU never sees.
pub fn set_provider(p: Box<dyn Provider>) -> bool {
    PROVIDER.set(p).is_ok()
}

fn provider() -> &'static dyn Provider {
    PROVIDER.get_or_init(|| Box::new(Memfd)).as_ref()
}

/// Bytes of a pool chunk, at most (the default): [`set_chunk_bytes`] may
/// make them smaller before the first one is made.
pub const CHUNK: usize = 1 << 30;

/// Pages of a pool chunk ([`set_chunk_bytes`]; [`CHUNK`] unless told).
static CHUNK_PAGES: AtomicU32 = AtomicU32::new((CHUNK / GRANULE) as u32);

fn per_chunk() -> u32 {
    CHUNK_PAGES.load(Ordering::Relaxed)
}

/// Bytes of a pool chunk now.
pub fn chunk_bytes() -> usize {
    per_chunk() as usize * GRANULE
}

/// Makes pool chunks `bytes` (whole granules, at most [`CHUNK`]): each is
/// imported into the GPU whole, which pins all of it (udmabuf), so the last
/// chunk's unused part is RAM nothing uses; and udmabuf refuses chunks
/// over its `size_limit_mb`. Only before the first chunk: false after.
pub fn set_chunk_bytes(bytes: usize) -> bool {
    let p = pool();
    if !p.fds.is_empty() || bytes < GRANULE || bytes > CHUNK {
        return false;
    }
    CHUNK_PAGES.store((bytes / GRANULE) as u32, Ordering::Relaxed);
    true
}

/// Bytes of chunks the pool may make in all (0: no limit). Chunks of the
/// GPU side are pinned: past what the PC can hold, the machine does not
/// swap, it stops; an allocation refused instead fails the title's call.
static LIMIT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Sets the pool's limit ([`LIMIT`]; 0: none).
pub fn set_pool_limit(bytes: usize) {
    LIMIT.store(bytes, Ordering::Relaxed);
}

/// The pool's limit (0: none).
pub fn pool_limit() -> usize {
    LIMIT.load(Ordering::Relaxed)
}

/// Bytes of the chunks made so far (all of them in memory, on the GPU side).
pub fn pool_chunk_bytes() -> usize {
    pool().fds.len() * chunk_bytes()
}

/// Pages an allocation can still get: those free, the rest of the last
/// chunk, and the chunks the limit leaves room for (`limit_chunks`: `None`,
/// no limit).
fn room(free: usize, bump: u32, chunks: usize, per_chunk: u32, limit_chunks: Option<usize>) -> u64 {
    let Some(limit) = limit_chunks else { return u64::MAX };
    let in_last = (chunks as u64 * u64::from(per_chunk)).saturating_sub(u64::from(bump));
    free as u64 + in_last + limit.saturating_sub(chunks) as u64 * u64::from(per_chunk)
}

struct Pool {
    fds: Vec<i32>,
    /// Never-used pages from here on (within the last chunk).
    bump: u32,
    free: Vec<u32>,
    /// How many addresses show each page (physical pages can be mapped at
    /// several).
    used: u64,
    /// Granules of the space showing each page ([`show`]); a page shown
    /// nowhere is absent.
    shown: Option<std::collections::HashMap<u32, u32>>,
    /// Pages the title holds ([`alloc_physical`] until [`free_physical`]):
    /// never given back while it does, whatever stops showing them.
    held: Option<std::collections::HashSet<u32>>,
}

static POOL: Mutex<Pool> = Mutex::new(Pool { fds: Vec::new(), bump: 0, free: Vec::new(), used: 0, shown: None, held: None });

fn pool() -> MutexGuard<'static, Pool> {
    POOL.lock().unwrap_or_else(|e| e.into_inner())
}

impl Pool {
    /// `n` pages as runs of consecutive pages `(first, count)`.
    fn alloc(&mut self, n: usize) -> Option<Vec<(u32, u32)>> {
        let limit = LIMIT.load(Ordering::Relaxed);
        if limit != 0 {
            let chunks = limit / chunk_bytes();
            if (n as u64) > room(self.free.len(), self.bump, self.fds.len(), per_chunk(), Some(chunks)) {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    eprintln!(
                        "xel-linux: memory: REFUSED {} MiB more title memory: the pool holds {} MiB of {} MiB allowed \
                         (memory the GPU uses is pinned and cannot be swapped; past this the machine would lock up). \
                         XEL_POOL_LIMIT_MB=<n> sets the limit, 0 removes it",
                        n * GRANULE >> 20,
                        self.fds.len() * chunk_bytes() >> 20,
                        limit >> 20
                    );
                });
                return None;
            }
        }
        let mut runs: Vec<(u32, u32)> = Vec::new();
        let mut left = n as u32;
        while left > 0 {
            if let Some(p) = self.free.pop() {
                match runs.last_mut() {
                    // A run never crosses chunks: each is its own file.
                    Some(r) if r.0 + r.1 == p && p % per_chunk() != 0 => r.1 += 1,
                    _ => runs.push((p, 1)),
                }
                left -= 1;
                continue;
            }
            let chunk_end = (self.fds.len() as u32) * per_chunk();
            if self.bump == chunk_end {
                let fd = provider().chunk(self.fds.len(), chunk_bytes())?;
                self.fds.push(fd);
                let made = self.fds.len();
                if made.is_power_of_two() || made % 4 == 0 {
                    eprintln!("xel-linux: memory: pool chunk {made} made: {} MiB of title memory (on the GPU side: pinned)", made * chunk_bytes() >> 20);
                }
            }
            let chunk_end = (self.fds.len() as u32) * per_chunk();
            let take = left.min(chunk_end - self.bump);
            match runs.last_mut() {
                Some(r) if r.0 + r.1 == self.bump && self.bump % per_chunk() != 0 => r.1 += take,
                _ => runs.push((self.bump, take)),
            }
            self.bump += take;
            left -= take;
        }
        self.used += n as u64;
        Some(runs)
    }

    fn release(&mut self, page: u32) {
        let fd = self.fds[(page / per_chunk()) as usize];
        provider().discard(fd, (page % per_chunk()) as usize * GRANULE, GRANULE);
        self.free.push(page);
        self.used -= 1;
    }

    /// One granule fewer shows `page`: given back once none does and the
    /// title does not hold it.
    fn unshow(&mut self, page: u32) {
        let shown = self.shown.get_or_insert_with(Default::default);
        let n = shown.get(&page).copied().unwrap_or(0);
        if n > 1 {
            shown.insert(page, n - 1);
            return;
        }
        shown.remove(&page);
        if !self.held.as_ref().is_some_and(|h| h.contains(&page)) {
            self.release(page);
        }
    }

    fn place(&self, page: u32) -> (i32, usize) {
        (self.fds[(page / per_chunk()) as usize], (page % per_chunk()) as usize * GRANULE)
    }
}

/// Pool bytes in use.
pub fn pool_used() -> usize {
    pool().used as usize * GRANULE
}

/// Our own view of a pool page (each chunk mapped once, outside the
/// space): for writing pages the title has not mapped anywhere.
pub fn page_ptr(page: u32) -> Option<*mut u8> {
    static VIEWS: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    let (fd, off) = {
        let p = pool();
        if (page / per_chunk()) as usize >= p.fds.len() {
            return None;
        }
        p.place(page)
    };
    let chunk = (page / per_chunk()) as usize;
    let mut v = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    while v.len() <= chunk {
        v.push(0);
    }
    if v[chunk] == 0 {
        // SAFETY: a new shared view of a pool chunk.
        let p = unsafe { libc::mmap(std::ptr::null_mut(), chunk_bytes(), libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0) };
        if p == libc::MAP_FAILED {
            return None;
        }
        v[chunk] = p as usize;
    }
    Some((v[chunk] + off) as *mut u8)
}

/// The file and offset of a pool page (for the GPU side).
pub fn page_place(page: u32) -> (i32, usize) {
    pool().place(page)
}

// --- The address space ----------------------------------------------------------------

/// What each granule of the space shows (a pool page or `NONE`).
fn table() -> &'static [AtomicU32] {
    static T: OnceLock<Box<[AtomicU32]>> = OnceLock::new();
    T.get_or_init(|| (0..GRANULES).map(|_| AtomicU32::new(NONE)).collect())
}

/// Granule `g` of the space shows `page` (or nothing) from now on. A page
/// goes back to the pool once no granule shows it and the title does not
/// hold it: a page of the title's moved by `CopyPageMappings` into memory
/// committed the usual way used to be given back with that memory while
/// the title still had it, then handed to the next commit (one page, two
/// owners: the title's streamed data over its other data).
fn show(g: usize, page: Option<u32>) {
    let old = table()[(g - SPACE.0) / GRANULE].swap(page.unwrap_or(NONE), Ordering::AcqRel);
    let mut p = pool();
    if let Some(n) = page {
        *p.shown.get_or_insert_with(Default::default).entry(n).or_default() += 1;
    }
    if old != NONE {
        p.unshow(old);
    }
}

/// Whether a page shown in `[va, va + len)` is shown at another address
/// too: writes through that other address leave no mark on this one's
/// page table entries, so the kernel's write tracking of this range misses
/// them (a video's frames written through an alias: green frames).
pub fn shown_elsewhere(va: usize, len: usize) -> bool {
    let start = va & !(GRANULE - 1);
    let pages: Vec<u32> = (start..va.saturating_add(len)).step_by(GRANULE).filter_map(page_at).collect();
    if pages.is_empty() {
        return false;
    }
    let p = pool();
    let Some(shown) = p.shown.as_ref() else { return false };
    pages.iter().any(|n| shown.get(n).is_some_and(|&c| c > 1))
}

/// The pool page at a granule of the space, if any.
pub fn page_at(va: usize) -> Option<u32> {
    if !(SPACE.0..SPACE.1).contains(&va) {
        return None;
    }
    match table()[(va - SPACE.0) / GRANULE].load(Ordering::Acquire) {
        NONE => None,
        p => Some(p),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Ordinary memory: committed pages get pool pages of their own.
    Private,
    /// Pages come only from `map_physical` (the console's 64 KiB page
    /// reservations, placeholders).
    Physical,
    /// Not ours (an image, something Linux put there): skipped by searches.
    Foreign,
}

struct Reservation {
    size: usize,
    prot: u32,
    kind: Kind,
    /// One bit per 4 KiB page: committed.
    committed: Vec<u64>,
    /// Whether it lies in the space (pool-backed) or is private anonymous.
    pooled: bool,
}

impl Reservation {
    fn bit(&self, i: usize) -> bool {
        self.committed[i / 64] >> (i % 64) & 1 != 0
    }
    fn set(&mut self, i: usize, on: bool) {
        if on {
            self.committed[i / 64] |= 1 << (i % 64);
        } else {
            self.committed[i / 64] &= !(1 << (i % 64));
        }
    }
}

static MAP: Mutex<BTreeMap<usize, Reservation>> = Mutex::new(BTreeMap::new());

fn map() -> MutexGuard<'static, BTreeMap<usize, Reservation>> {
    MAP.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn prot_to_linux(p: u32) -> i32 {
    match p & 0xff {
        0x02 => libc::PROT_READ,
        0x04 | 0x08 => libc::PROT_READ | libc::PROT_WRITE,
        0x10 => libc::PROT_EXEC,
        0x20 => libc::PROT_READ | libc::PROT_EXEC,
        0x40 | 0x80 => libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
        _ => libc::PROT_NONE,
    }
}

fn claim(at: usize, len: usize) -> bool {
    // SAFETY: a new inaccessible mapping where nothing is (NOREPLACE).
    let p = unsafe {
        libc::mmap(
            at as *mut _,
            len,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED_NOREPLACE,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        return false;
    }
    if p as usize != at {
        // An old kernel ignoring NOREPLACE.
        // SAFETY: the mapping we just made.
        unsafe { libc::munmap(p, len) };
        return false;
    }
    true
}

/// Finds and claims `len` bytes in `[lo, hi)` at `align`.
fn find(m: &mut BTreeMap<usize, Reservation>, len: usize, align: usize, lo: usize, hi: usize) -> Option<usize> {
    let align = align.max(GRANULE);
    let mut at = lo.next_multiple_of(align);
    loop {
        if at.checked_add(len)? > hi {
            return None;
        }
        // Inside one GPU piece if it fits in one.
        if len <= GPU_PIECE && at >= SPACE.0 {
            let piece_end = SPACE.0 + ((at - SPACE.0) / GPU_PIECE + 1) * GPU_PIECE;
            if at + len > piece_end {
                at = piece_end.next_multiple_of(align);
                continue;
            }
        }
        // The reservation at or before `at` that reaches past it.
        if let Some((&b, r)) = m.range(..=at).next_back()
            && b + r.size > at
        {
            at = (b + r.size).next_multiple_of(align);
            continue;
        }
        // The next reservation must start after our end.
        if let Some((&b, r)) = m.range(at..).next()
            && b < at + len
        {
            at = (b + r.size).next_multiple_of(align);
            continue;
        }
        if claim(at, len) {
            return Some(at);
        }
        // Something of Linux's is in the way: find it, note it, go past.
        let probe = |g: usize| {
            let free = claim(g, GRANULE);
            if free {
                // SAFETY: the granule the probe just claimed.
                unsafe { libc::munmap(g as *mut _, GRANULE) };
            }
            free
        };
        let mut o = at;
        while o < at + len && probe(o) {
            o += GRANULE;
        }
        let mut end = o + GRANULE;
        while end < at + len && !probe(end) {
            end += GRANULE;
        }
        m.insert(o, Reservation { size: end - o, prot: 0, kind: Kind::Foreign, committed: Vec::new(), pooled: false });
        at = end.next_multiple_of(align);
    }
}

/// Reserves `len` bytes (rounded to granules): at `at` if given, else in
/// `[lo, hi)` of the space at `align`, else anywhere.
pub fn reserve(at: usize, len: usize, align: usize, lo: usize, hi: usize, prot: u32, kind: Kind) -> Option<usize> {
    let len = len.next_multiple_of(GRANULE);
    let mut m = map();
    let base = if at != 0 {
        let base = at & !(GRANULE - 1);
        if !claim(base, len) {
            return None;
        }
        base
    } else {
        match find(&mut m, len, align, lo.max(SPACE.0), hi.min(SPACE.1)) {
            Some(b) => b,
            None => {
                // SAFETY: a new inaccessible mapping anywhere.
                let p = unsafe {
                    libc::mmap(std::ptr::null_mut(), len + GRANULE, libc::PROT_NONE,
                        libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE, -1, 0)
                };
                if p == libc::MAP_FAILED {
                    return None;
                }
                let b = (p as usize).next_multiple_of(GRANULE);
                // SAFETY: trimming our own mapping.
                unsafe {
                    if b > p as usize {
                        libc::munmap(p, b - p as usize);
                    }
                    let tail = p as usize + len + GRANULE - (b + len);
                    if tail > 0 {
                        libc::munmap((b + len) as *mut _, tail);
                    }
                }
                b
            }
        }
    };
    let pooled = base >= SPACE.0 && base + len <= SPACE.1;
    m.insert(base, Reservation { size: len, prot, kind, committed: vec![0; (len / PAGE).div_ceil(64)], pooled });
    Some(base)
}

fn owner(m: &BTreeMap<usize, Reservation>, va: usize) -> Option<usize> {
    let (&b, r) = m.range(..=va).next_back()?;
    (va < b + r.size && r.kind != Kind::Foreign).then_some(b)
}

/// Commits `[va, va + len)` (inside one reservation) with `prot`.
pub fn commit(va: usize, len: usize, prot: u32) -> bool {
    let start = va & !(PAGE - 1);
    let end = (va + len).next_multiple_of(PAGE);
    let mut m = map();
    let Some(base) = owner(&m, start) else { return false };
    let r = m.get_mut(&base).unwrap();
    if end > base + r.size {
        return false;
    }
    let mut events = Vec::new();
    if r.pooled && r.kind == Kind::Private {
        // Granules without a pool page get one, in runs.
        let g0 = start & !(GRANULE - 1);
        let mut g = g0;
        while g < end {
            let mut n = 0;
            while g + n * GRANULE < end && page_at(g + n * GRANULE).is_none() {
                n += 1;
            }
            if n == 0 {
                g += GRANULE;
                continue;
            }
            let Some(runs) = pool().alloc(n) else { return false };
            let mut at = g;
            for (first, count) in runs {
                let (fd, off) = pool().place(first);
                let bytes = count as usize * GRANULE;
                // SAFETY: inside our reservation; the pool chunk holds the run.
                let p = unsafe {
                    libc::mmap(at as *mut _, bytes, libc::PROT_NONE, libc::MAP_SHARED | libc::MAP_FIXED, fd, off as i64)
                };
                if p == libc::MAP_FAILED {
                    return false;
                }
                for i in 0..count as usize {
                    show(at + i * GRANULE, Some(first + i as u32));
                }
                events.push(Event::Bind { va: at, len: bytes, page: first });
                at += bytes;
            }
            g = at;
        }
    } else if r.kind == Kind::Physical {
        // Only pages with a physical page under them can be committed.
        if r.pooled && (start..end).step_by(GRANULE).any(|a| page_at(a).is_none()) {
            return false;
        }
    }
    // SAFETY: pages of our reservation, now backed.
    if unsafe { libc::mprotect(start as *mut _, end - start, prot_to_linux(prot)) } != 0 {
        return false;
    }
    for p in (start - base) / PAGE..(end - base) / PAGE {
        r.set(p, true);
    }
    r.prot = prot;
    drop(m);
    tell(&events);
    true
}

/// Unmaps a granule run back to an inaccessible reservation; pages shown
/// nowhere else that the title does not hold go back to the pool ([`show`]).
fn unback(va: usize, len: usize, events: &mut Vec<Event>) {
    let mut any = false;
    for g in (va..va + len).step_by(GRANULE) {
        if page_at(g).is_some() {
            show(g, None);
            any = true;
        }
    }
    // SAFETY: our reservation's pages, replaced by fresh inaccessible ones.
    unsafe {
        libc::mmap(va as *mut _, len, libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED, -1, 0);
    }
    if any {
        events.push(Event::Unbind { va, len });
    }
}

/// Decommits `[va, va + len)`; granules left with no committed page lose
/// their pool page.
pub fn decommit(va: usize, len: usize) -> bool {
    let start = va & !(PAGE - 1);
    let end = (va + len).next_multiple_of(PAGE);
    let mut m = map();
    let Some(base) = owner(&m, start) else { return false };
    let r = m.get_mut(&base).unwrap();
    let end = end.min(base + r.size);
    for p in (start - base) / PAGE..(end - base) / PAGE {
        r.set(p, false);
    }
    let mut events = Vec::new();
    if r.pooled && r.kind == Kind::Private {
        let mut g = start & !(GRANULE - 1);
        while g < end {
            let first = (g - base) / PAGE;
            let empty = (first..first + GRANULE / PAGE).all(|p| !r.bit(p));
            if empty {
                unback(g, GRANULE, &mut events);
            } else {
                // SAFETY: committed neighbours keep their protection.
                unsafe { libc::mprotect(start.max(g) as *mut _, end.min(g + GRANULE) - start.max(g), libc::PROT_NONE) };
            }
            g += GRANULE;
        }
    } else {
        // SAFETY: decommitted pages: zero and inaccessible.
        unsafe {
            if r.pooled {
                libc::mprotect(start as *mut _, end - start, libc::PROT_NONE);
            } else {
                libc::mmap(start as *mut _, end - start, libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE | libc::MAP_FIXED, -1, 0);
            }
        }
    }
    drop(m);
    tell(&events);
    true
}

/// Releases a whole reservation (`base` as returned by [`reserve`]).
pub fn release(base: usize) -> bool {
    let mut m = map();
    let Some(r) = m.get(&base) else { return false };
    if r.kind == Kind::Foreign {
        return false;
    }
    let r = m.remove(&base).unwrap();
    let mut events = Vec::new();
    if r.pooled {
        let mut g = base;
        while g < base + r.size {
            if page_at(g).is_some() {
                show(g, None);
            }
            g += GRANULE;
        }
        events.push(Event::Unbind { va: base, len: r.size });
    }
    // SAFETY: the whole reservation goes.
    unsafe { libc::munmap(base as *mut _, r.size) };
    drop(m);
    tell(&events);
    true
}

/// Changes protection of committed pages; returns the old protection.
pub fn protect(va: usize, len: usize, prot: u32) -> Option<u32> {
    let start = va & !(PAGE - 1);
    let end = (va + len).next_multiple_of(PAGE);
    let mut m = map();
    let base = owner(&m, start)?;
    let r = m.get_mut(&base).unwrap();
    let old = r.prot;
    // SAFETY: the title's committed pages.
    if unsafe { libc::mprotect(start as *mut _, end - start, prot_to_linux(prot)) } != 0 {
        return None;
    }
    r.prot = prot;
    Some(old)
}

/// What `VirtualQuery` says of `va`: base, allocation base, size of the run
/// of pages in the same state, committed, protection, allocation
/// protection. `None`: not ours.
pub fn query(va: usize) -> Option<(usize, usize, usize, bool, u32, u32)> {
    let m = map();
    let base = owner(&m, va)?;
    let r = &m[&base];
    let page = va & !(PAGE - 1);
    let i = (page - base) / PAGE;
    let state = r.bit(i);
    let mut j = i;
    while j < r.size / PAGE && r.bit(j) == state {
        j += 1;
    }
    Some((page, base, (j - i) * PAGE, state, if state { r.prot } else { 0 }, r.prot))
}

/// What holds `va`, for a crash report: its reservation (base, size,
/// kind), the pool page under it, how many granules show that page and
/// whether the title holds it. Does not wait for our locks (a crash may
/// have come while one was held).
pub fn describe(va: usize) -> Option<String> {
    if !(SPACE.0..SPACE.1).contains(&va) {
        return None;
    }
    let (base, size, kind) = {
        let m = MAP.try_lock().ok()?;
        let base = owner(&m, va)?;
        let r = &m[&base];
        (base, r.size, r.kind)
    };
    let page = page_at(va);
    let (shown, held) = match (page, POOL.try_lock()) {
        (Some(p), Ok(pool)) => (
            pool.shown.as_ref().and_then(|s| s.get(&p).copied()).unwrap_or(0),
            pool.held.as_ref().is_some_and(|h| h.contains(&p)),
        ),
        _ => (0, false),
    };
    // Every granule showing the page (a scan of the table: a crash only).
    let mut at = String::new();
    if let Some(p) = page.filter(|_| shown > 1) {
        for (i, e) in table().iter().enumerate() {
            if e.load(Ordering::Relaxed) == p {
                at += &format!(" {:#x}", SPACE.0 + i * GRANULE);
            }
        }
    }
    let origin = ORIGIN
        .try_lock()
        .ok()
        .and_then(|o| o.get(&base).map(|(api, flags, prot)| format!(", made by {api} flags {flags:#x} protect {prot:#x}")))
        .unwrap_or_default();
    Some(format!("{va:#x} in {kind:?} {base:#x}+{size:#x}{origin}, page {page:?} shown {shown} held {held}{}{at}", if at.is_empty() { "" } else { " at" }))
}

/// How each reservation was asked for, by its base: the call, its flags (the
/// XMem attributes, or the allocation type) and the page protection. For
/// crash reports: whether memory a GPU store reached was memory the console
/// maps for its GPU.
static ORIGIN: Mutex<std::collections::BTreeMap<usize, (&'static str, u64, u32)>> = Mutex::new(std::collections::BTreeMap::new());

/// Notes how the reservation at `base` was asked for (see [`ORIGIN`]); the
/// first of each kind of request is logged.
pub fn note_origin(base: usize, len: usize, api: &'static str, flags: u64, prot: u32) {
    static SEEN: Mutex<Option<std::collections::HashSet<(&'static str, u64, u32)>>> = Mutex::new(None);
    if SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert((api, flags, prot)) {
        eprintln!("xel-linux: memory: the first reservation asked for this way: {api} flags {flags:#x} protect {prot:#x} at {base:#x}+{len:#x}");
    }
    ORIGIN.lock().unwrap_or_else(|e| e.into_inner()).insert(base, (api, flags, prot));
    if api == "XMemVirtualAlloc" {
        XMEM.lock().unwrap_or_else(|e| e.into_inner()).insert(base, (base + len, flags));
    }
}

/// The XMem reservations by base: their end and XMem attributes. Never
/// emptied (a later one at the same base replaces an entry): for telling
/// which buffers lie in which kind of memory, where a stale answer costs
/// speed only.
static XMEM: Mutex<std::collections::BTreeMap<usize, (usize, u64)>> = Mutex::new(std::collections::BTreeMap::new());

/// The XMem reservation `[va, va + len)` lies in: `(base, end, its XMem
/// attributes)`.
pub fn xmem_of(va: usize, len: usize) -> Option<(usize, usize, u64)> {
    let x = XMEM.lock().unwrap_or_else(|e| e.into_inner());
    let (&base, &(end, flags)) = x.range(..=va).next_back()?;
    (va.saturating_add(len) <= end).then_some((base, end, flags))
}

/// The reservation containing `va`: `(base, size, kind)`.
pub fn reservation(va: usize) -> Option<(usize, usize, Kind)> {
    let m = map();
    let base = owner(&m, va)?;
    let r = &m[&base];
    Some((base, r.size, r.kind))
}

// --- Physical pages ---------------------------------------------------------------------

/// `n` pool pages for the title to map where it likes.
pub fn alloc_physical(n: usize) -> Option<Vec<u32>> {
    let mut p = pool();
    let runs = p.alloc(n)?;
    let pages: Vec<u32> = runs.into_iter().flat_map(|(f, c)| f..f + c).collect();
    p.held.get_or_insert_with(Default::default).extend(pages.iter().copied());
    Some(pages)
}

/// The title lets go of `pages`: each goes back to the pool once no granule
/// shows it ([`show`]).
pub fn free_physical(pages: &[u32]) {
    let mut p = pool();
    for &page in pages {
        if !p.held.get_or_insert_with(Default::default).remove(&page) {
            continue; // not the title's (freed twice): left alone
        }
        if !p.shown.as_ref().is_some_and(|s| s.contains_key(&page)) {
            p.release(page);
        }
    }
}

/// Maps `pages` (one per granule) at `va` with `prot`; `None` entries
/// unmap. The range must be in a reservation in the space.
pub fn map_physical(va: usize, pages: &[Option<u32>], prot: u32) -> bool {
    if va % GRANULE != 0 || va < SPACE.0 || va + pages.len() * GRANULE > SPACE.1 {
        return false;
    }
    let mut m = map();
    let Some(base) = owner(&m, va) else { return false };
    let r = m.get_mut(&base).unwrap();
    if va + pages.len() * GRANULE > base + r.size {
        return false;
    }
    let mut events = Vec::new();
    let mut i = 0;
    while i < pages.len() {
        let at = va + i * GRANULE;
        match pages[i] {
            None => {
                unback(at, GRANULE, &mut events);
                let first = (at - base) / PAGE;
                for p in first..first + GRANULE / PAGE {
                    r.set(p, false);
                }
                i += 1;
            }
            Some(first) => {
                // A run of consecutive pages maps in one call.
                let mut n = 1;
                while i + n < pages.len() && pages[i + n] == Some(first + n as u32) && (first + n as u32) % per_chunk() != 0 {
                    n += 1;
                }
                let (fd, off) = pool().place(first);
                // SAFETY: inside our reservation; the pool chunk holds the run.
                let p = unsafe {
                    libc::mmap(at as *mut _, n * GRANULE, prot_to_linux(prot), libc::MAP_SHARED | libc::MAP_FIXED, fd, off as i64)
                };
                if p == libc::MAP_FAILED {
                    return false;
                }
                for k in 0..n {
                    show(at + k * GRANULE, Some(first + k as u32));
                }
                let fp = (at - base) / PAGE;
                for p in fp..fp + n * GRANULE / PAGE {
                    r.set(p, true);
                }
                r.prot = prot;
                events.push(Event::Bind { va: at, len: n * GRANULE, page: first });
                i += n;
            }
        }
    }
    drop(m);
    tell(&events);
    true
}

#[cfg(test)]
mod tests {

    /// Allocations that fit in a GPU piece never cross one's end; a larger
    /// one is placed anyway.
    #[test]
    fn allocations_stay_inside_a_gpu_piece() {
        let piece = |a: usize| (a - SPACE.0) / GPU_PIECE;
        let mut got = Vec::new();
        for _ in 0..6 {
            let len = (3 << 30) / 2; // 1.5 GiB: two never fit in one piece
            let a = reserve(0, len, GRANULE, HIGH, SPACE.1, 0x04, Kind::Private).expect("room");
            assert_eq!(piece(a), piece(a + len - 1), "{a:#x}+{len:#x} inside one piece");
            got.push(a);
        }
        let big = reserve(0, 3 << 30, GRANULE, HIGH, SPACE.1, 0x04, Kind::Private).expect("a 3 GiB one");
        got.push(big);
        for a in got {
            assert!(release(a));
        }
    }

    use super::*;

    /// The pool's room under a limit: free pages, the rest of the last
    /// chunk, and whole chunks the limit allows; none past it.
    #[test]
    fn the_pool_limit_counts_free_pages_and_chunks_left() {
        assert_eq!(room(0, 0, 0, 16, None), u64::MAX, "no limit");
        assert_eq!(room(0, 0, 0, 16, Some(2)), 32, "two chunks to make");
        assert_eq!(room(3, 20, 2, 16, Some(2)), 3 + 12, "free pages and the last chunk's rest");
        assert_eq!(room(1, 32, 2, 16, Some(2)), 1, "full: only what was given back");
        assert_eq!(room(0, 48, 3, 16, Some(2)), 0, "over the limit (set late): nothing more");
    }

    #[test]
    fn runs_never_cross_a_chunk() {
        // A pool of its own, near the end of its first chunk (the second
        // chunk is a new, empty file).
        let mut p = Pool { fds: vec![-1], bump: per_chunk() - 2, free: Vec::new(), used: 0, shown: None, held: None };
        assert_eq!(p.alloc(4).unwrap(), vec![(per_chunk() - 2, 2), (per_chunk(), 2)]);
        let mut p = Pool { fds: vec![-1, -1], bump: 2 * per_chunk(), free: vec![per_chunk(), per_chunk() - 1], used: 2, shown: None, held: None };
        assert_eq!(p.alloc(2).unwrap(), vec![(per_chunk() - 1, 1), (per_chunk(), 1)]);
    }

    #[test]
    fn commit_decommit_release() {
        let b = reserve(0, 3 * GRANULE, 0, HIGH, SPACE.1, 4, Kind::Private).unwrap();
        assert!((HIGH..SPACE.1).contains(&b) && b % GRANULE == 0);
        assert!(commit(b + PAGE, PAGE, 4));
        // SAFETY: committed above.
        unsafe { *((b + PAGE) as *mut u32) = 7 };
        assert!(page_at(b).is_some() && page_at(b + GRANULE).is_none());
        assert_eq!(query(b + PAGE).map(|q| (q.2, q.3)), Some((PAGE, true)));
        assert_eq!(query(b).map(|q| (q.2, q.3)), Some((PAGE, false)));
        assert!(decommit(b + PAGE, PAGE));
        assert!(page_at(b).is_none());
        assert!(commit(b + PAGE, PAGE, 4));
        // SAFETY: committed again: a fresh page reads zero.
        assert_eq!(unsafe { *((b + PAGE) as *const u32) }, 0);
        assert!(release(b));
        assert!(query(b).is_none());
    }

    #[test]
    fn physical_pages_alias() {
        let pages = alloc_physical(2).unwrap();
        let a = reserve(0, 2 * GRANULE, 0, HIGH, SPACE.1, 4, Kind::Physical).unwrap();
        let b = reserve(0, GRANULE, 0, HIGH, SPACE.1, 4, Kind::Physical).unwrap();
        assert!(map_physical(a, &[Some(pages[0]), Some(pages[1])], 4));
        assert!(map_physical(b, &[Some(pages[1])], 4));
        // SAFETY: both mapped above.
        unsafe {
            *((a + GRANULE + 8) as *mut u64) = 0xfeed;
            assert_eq!(*((b + 8) as *const u64), 0xfeed);
        }
        assert!(map_physical(b, &[None], 4));
        assert!(page_at(b).is_none() && page_at(a + GRANULE) == Some(pages[1]));
        assert!(release(a) && release(b));
        free_physical(&pages);
    }

    /// A page of the title's shown in memory committed the usual way (as
    /// `CopyPageMappings` moves them) stays the title's when that memory
    /// goes: not handed to the next commit, its data intact; it goes back
    /// once the title lets go of it. A committed page shown at a second
    /// place too goes back only when both are gone.
    #[test]
    fn pages_go_back_only_when_nothing_shows_them_and_the_title_lets_go() {
        let free = |p: u32| pool().free.contains(&p);
        let pages = alloc_physical(1).unwrap();
        let title = reserve(0, GRANULE, 0, HIGH, SPACE.1, 4, Kind::Physical).unwrap();
        assert!(map_physical(title, &[Some(pages[0])], 4));
        // SAFETY: mapped above.
        unsafe { *((title + 16) as *mut u64) = 0x5eed };
        let heap = reserve(0, GRANULE, 0, HIGH, SPACE.1, 4, Kind::Private).unwrap();
        assert!(commit(heap, GRANULE, 4));
        let own = page_at(heap).unwrap();
        // The move: the title's page in place of the heap's own.
        assert!(map_physical(heap, &[Some(pages[0])], 4));
        assert!(free(own), "the heap's own page, shown nowhere now, went back");
        assert!(release(heap));
        assert!(!free(pages[0]), "still the title's");
        let other = reserve(0, GRANULE, 0, HIGH, SPACE.1, 4, Kind::Private).unwrap();
        assert!(commit(other, GRANULE, 4));
        assert_ne!(page_at(other), Some(pages[0]), "not handed to the next commit");
        // SAFETY: the title's mapping, still there.
        assert_eq!(unsafe { *((title + 16) as *const u64) }, 0x5eed);
        assert!(release(other));
        // The title lets go while it still shows the page: back once unshown.
        free_physical(&pages);
        assert!(!free(pages[0]));
        assert!(release(title));
        assert!(free(pages[0]));

        // A committed page shown at a second place.
        let a = reserve(0, GRANULE, 0, HIGH, SPACE.1, 4, Kind::Private).unwrap();
        assert!(commit(a, GRANULE, 4));
        let p = page_at(a).unwrap();
        let b = reserve(0, GRANULE, 0, HIGH, SPACE.1, 4, Kind::Physical).unwrap();
        assert!(map_physical(b, &[Some(p)], 4));
        assert!(decommit(a, GRANULE));
        assert!(!free(p), "still shown at b");
        assert!(release(a) && release(b));
        assert!(free(p));
    }

    #[test]
    fn low_reservations_stay_low_and_foreign_ranges_are_skipped() {
        let b = reserve(0, GRANULE, 0, SPACE.0, 1 << 32, 4, Kind::Private).unwrap();
        assert!(b < 1 << 32);
        // Something not ours in the way.
        let next = b + GRANULE;
        // SAFETY: probing a mapping of our own.
        let foreign = unsafe {
            libc::mmap(next as *mut _, GRANULE, libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE, -1, 0)
        } as usize;
        let c = reserve(0, GRANULE, 0, b, 1 << 32, 4, Kind::Private).unwrap();
        assert_ne!(c, b);
        if foreign == next {
            assert_ne!(c, next);
            // SAFETY: ours.
            unsafe { libc::munmap(next as *mut _, GRANULE) };
        }
        assert!(release(b) && release(c));
    }
}
