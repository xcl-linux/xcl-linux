//! Pages of title memory written since we last looked, from the kernel:
//! the range is registered with a userfaultfd in asynchronous
//! write-protect mode, so the kernel marks a page written (and lifts its
//! protection) at the first write to it, from the title or from the kernel
//! itself (a `pread` into it), without a fault reaching us; `PAGEMAP_SCAN`
//! then hands out the written pages and protects them again, in one call.
//!
//! This replaces reading the memory to see whether it changed (the 1.2M
//! descriptor slots compared at every submission, texture fingerprints).
//!
//! Unprivileged processes get a user-mode-only userfaultfd
//! (`vm.unprivileged_userfaultfd` = 0); in asynchronous mode that is
//! enough, as the kernel resolves write-protect faults before it would ask
//! the userfaultfd at all.
//!
//! A range mapped again (`mmap` over it, as decommit and commit may do)
//! loses its registration: the scan then fails (`PM_SCAN_CHECK_WPASYNC`),
//! the range is registered again and counts as written whole.

use std::collections::BTreeMap;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

const PAGE: u64 = 4096;
/// The least a span mapped again is split to (the title's allocation
/// granularity).
const LEAF: u64 = 64 << 10;

// linux/userfaultfd.h
const UFFD_USER_MODE_ONLY: libc::c_int = 1;
const UFFD_API: u64 = 0xaa;
const UFFD_FEATURE_WP_HUGETLBFS_SHMEM: u64 = 1 << 12;
const UFFD_FEATURE_WP_UNPOPULATED: u64 = 1 << 13;
const UFFD_FEATURE_WP_ASYNC: u64 = 1 << 15;
const UFFDIO_API: libc::c_ulong = 0xc018_aa3f;
const UFFDIO_REGISTER: libc::c_ulong = 0xc020_aa00;
const UFFDIO_REGISTER_MODE_WP: u64 = 1 << 1;
const UFFDIO_WRITEPROTECT: libc::c_ulong = 0xc018_aa06;
const UFFDIO_WRITEPROTECT_MODE_WP: u64 = 1;

// linux/fs.h
const PAGEMAP_SCAN: libc::c_ulong = 0xc060_6610;
const PM_SCAN_WP_MATCHING: u64 = 1 << 0;
const PM_SCAN_CHECK_WPASYNC: u64 = 1 << 1;
const PAGE_IS_WRITTEN: u64 = 1 << 1;

#[repr(C)]
struct Api {
    api: u64,
    features: u64,
    ioctls: u64,
}

#[repr(C)]
struct Range {
    start: u64,
    len: u64,
}

#[repr(C)]
struct Register {
    range: Range,
    mode: u64,
    ioctls: u64,
}

#[repr(C)]
struct WriteProtect {
    range: Range,
    mode: u64,
}

#[repr(C)]
struct ScanArg {
    size: u64,
    flags: u64,
    start: u64,
    end: u64,
    walk_end: u64,
    vec: u64,
    vec_len: u64,
    max_pages: u64,
    category_inverted: u64,
    category_mask: u64,
    category_anyof_mask: u64,
    return_mask: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Region {
    start: u64,
    end: u64,
    categories: u64,
}

/// The process's userfaultfd and `/proc/self/pagemap`, or why there are
/// none (then nothing is tracked and callers read memory as before).
struct Kernel {
    uffd: OwnedFd,
    pagemap: std::fs::File,
}

fn kernel() -> Result<&'static Kernel, &'static str> {
    static K: OnceLock<Result<Kernel, String>> = OnceLock::new();
    K.get_or_init(|| {
        if std::env::var("XEL_DIRTY").is_ok_and(|v| v == "0") {
            return Err("turned off (XEL_DIRTY=0)".into());
        }
        // SAFETY: plain system calls; the descriptor is ours.
        unsafe {
            let fd = libc::syscall(libc::SYS_userfaultfd, libc::O_CLOEXEC | libc::O_NONBLOCK | UFFD_USER_MODE_ONLY);
            if fd < 0 {
                return Err(format!("no userfaultfd: {}", std::io::Error::last_os_error()));
            }
            let uffd = OwnedFd::from_raw_fd(fd as i32);
            let mut api = Api { api: UFFD_API, features: UFFD_FEATURE_WP_ASYNC | UFFD_FEATURE_WP_UNPOPULATED | UFFD_FEATURE_WP_HUGETLBFS_SHMEM, ioctls: 0 };
            if libc::ioctl(uffd.as_raw_fd(), UFFDIO_API, &mut api) != 0 {
                return Err(format!("no asynchronous write-protect: {}", std::io::Error::last_os_error()));
            }
            let pagemap = std::fs::File::open("/proc/self/pagemap").map_err(|e| format!("no pagemap: {e}"))?;
            Ok(Kernel { uffd, pagemap })
        }
    })
    .as_ref()
    .map_err(|e| e.as_str())
}

/// Whether the kernel tracks writes for us (else why not).
pub(crate) fn available() -> Result<(), &'static str> {
    kernel().map(|_| ())
}

/// Write-protects `[start, end)` (pages) for tracking: its writes from
/// now on are marked.
fn protect(start: u64, end: u64) -> bool {
    let Ok(k) = kernel() else { return false };
    let range = || Range { start, len: end - start };
    let mut reg = Register { range: range(), mode: UFFDIO_REGISTER_MODE_WP, ioctls: 0 };
    let mut wp = WriteProtect { range: range(), mode: UFFDIO_WRITEPROTECT_MODE_WP };
    // SAFETY: ioctls on our userfaultfd over memory of ours.
    unsafe { libc::ioctl(k.uffd.as_raw_fd(), UFFDIO_REGISTER, &mut reg) == 0 && libc::ioctl(k.uffd.as_raw_fd(), UFFDIO_WRITEPROTECT, &mut wp) == 0 }
}

/// The written ranges of `[start, end)` since its last scan, protected
/// again (`wp`; else only read: they stay written, [`Watch::arm`] protects
/// them); `Err` if part of it is no longer tracked (mapped again).
fn scan(start: u64, end: u64, wp: bool) -> Result<Vec<(u64, u64)>, ()> {
    let Ok(k) = kernel() else { return Err(()) };
    let mut out: Vec<(u64, u64)> = Vec::new();
    let mut regions = [Region::default(); 256];
    let mut at = start;
    while at < end {
        let mut arg = ScanArg {
            size: size_of::<ScanArg>() as u64,
            flags: if wp { PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC } else { PM_SCAN_CHECK_WPASYNC },
            start: at,
            end,
            walk_end: 0,
            vec: regions.as_mut_ptr() as u64,
            vec_len: regions.len() as u64,
            max_pages: 0,
            category_inverted: 0,
            category_mask: PAGE_IS_WRITTEN,
            category_anyof_mask: 0,
            return_mask: PAGE_IS_WRITTEN,
        };
        // SAFETY: the kernel fills `regions` (its length given).
        let n = unsafe { libc::ioctl(k.pagemap.as_raw_fd(), PAGEMAP_SCAN, &mut arg) };
        if n < 0 {
            return Err(());
        }
        for r in &regions[..n as usize] {
            match out.last_mut() {
                Some(last) if last.1 == r.start => last.1 = r.end,
                _ => out.push((r.start, r.end)),
            }
        }
        if arg.walk_end <= at {
            break;
        }
        at = arg.walk_end;
    }
    Ok(out)
}

/// A range whose writes are wanted: what [`poll`] finds written in it is
/// noted here, however many other watches share its pages.
pub(crate) struct Watch {
    start: u64,
    end: u64,
    written: Mutex<Vec<(u64, u64)>>,
    generation: AtomicU64,
    /// In [`CHANGED`] already.
    queued: std::sync::atomic::AtomicBool,
    /// Made by [`watch_eager`] (descriptor heaps): left out of [`written`].
    eager: std::sync::atomic::AtomicBool,
    /// Made by [`watch_lazy`] (textures): its pages are protected again by
    /// the reader of its bytes ([`Watch::arm`]), not by every poll.
    lazy: bool,
    /// Lazy, noted written and not armed since: its pages are left out of
    /// the polls (their writes need not be seen again before it is read).
    pending: std::sync::atomic::AtomicBool,
}

/// Watches written to since the last [`changed`]: what to look at, rather
/// than every watch (tens of thousands of textures).
static CHANGED: Mutex<Vec<Weak<Watch>>> = Mutex::new(Vec::new());

/// Writes we know of without the kernel (the GPU's copies into title
/// memory): handed to the watches over them as if the kernel saw them,
/// except the [`watch_eager`] ones (descriptor heaps: scanned before each
/// submission and swept on their own; only textures need these).
pub(crate) fn written(ranges: &[(u64, u64)]) {
    REGISTRY.lock().unwrap_or_else(|e| e.into_inner()).hand_out_to(ranges, false, 0);
}

/// The watches noted written since the last call, each once.
pub(crate) fn changed() -> Vec<Arc<Watch>> {
    let all = std::mem::take(&mut *CHANGED.lock().unwrap_or_else(|e| e.into_inner()));
    all.iter()
        .filter_map(Weak::upgrade)
        .inspect(|w| w.queued.store(false, Ordering::Release))
        .collect()
}

impl Watch {
    /// The written ranges noted since the last take (clipped to the
    /// watch), in the order found.
    pub(crate) fn take(&self) -> Vec<(u64, u64)> {
        std::mem::take(&mut *self.written.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// The written ranges noted since the last take, left noted.
    pub(crate) fn peek(&self) -> Vec<(u64, u64)> {
        self.written.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Grows each time a write to the range is noted (starts at 1).
    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// The id of the watch, for maps of what it covers.
    pub(crate) fn id(&self) -> usize {
        std::ptr::from_ref(self) as usize
    }

    /// Before its bytes are read (an upload): a lazy watch noted written has
    /// its pages protected again (the writes found on them handed to the
    /// other watches over them, not to this one: the read sees them), so
    /// the writes from now on are seen by the next poll. A poll only reads
    /// the marks of a lazy watch's pages: re-protecting every page written
    /// in a frame there (a TLB flush for each 64 KiB mapping) was most of
    /// its cost while a scene streams in, on the way of the lane's first
    /// submission after a present. Nothing to do for a watch not noted.
    pub(crate) fn arm(&self) {
        if !self.lazy || !self.pending.load(Ordering::Acquire) {
            return;
        }
        let mut r = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
        if !self.pending.load(Ordering::Acquire) {
            return;
        }
        let (first, last) = (self.start & !(PAGE - 1), self.end.next_multiple_of(PAGE));
        r.scan_or_split(first, last, true, self.id());
        self.pending.store(false, Ordering::Release);
        add_span(&mut r.lazy_spans, first, last);
    }

    /// Notes a write in `[a, b)`; whether it touched the watch's range.
    fn note(&self, a: u64, b: u64) -> bool {
        let (a, b) = (a.max(self.start), b.min(self.end));
        if a < b {
            let mut w = self.written.lock().unwrap_or_else(|e| e.into_inner());
            // Nobody taking them (textures go by the generation): keep it
            // bounded, as the whole range.
            if w.len() >= 4096 {
                w.clear();
                w.push((self.start, self.end));
            }
            w.push((a, b));
            self.generation.fetch_add(1, Ordering::Release);
            return true;
        }
        false
    }
}

/// Every watch, and the protected spans under them (pages, merged where
/// they touch): one scan of each span hands its writes to all the watches
/// over it.
struct Registry {
    /// Under the watches not [`watch_lazy`]: scanned and protected again.
    spans: BTreeMap<u64, u64>,
    /// Under the lazy watches not pending ([`Watch::arm`]): their marks
    /// only read.
    lazy_spans: BTreeMap<u64, u64>,
    /// A lazy watch went pending since `lazy_spans` were last worked out.
    stale: std::sync::atomic::AtomicBool,
    /// Ranges [`poll_eager`] scans (start → end, pages).
    eager: BTreeMap<u64, u64>,
    watches: BTreeMap<(u64, usize), (u64, Weak<Watch>)>,
    longest: u64,
}

static REGISTRY: Mutex<Registry> = Mutex::new(Registry { spans: BTreeMap::new(), lazy_spans: BTreeMap::new(), stale: std::sync::atomic::AtomicBool::new(false), eager: BTreeMap::new(), watches: BTreeMap::new(), longest: 0 });

impl Registry {
    /// [`hand_out`](Self::hand_out), to the [`watch_eager`] ones too or not,
    /// to all but the watch `skip` (an id; 0: none).
    fn hand_out_to(&self, written: &[(u64, u64)], eager: bool, skip: usize) {
        for &(a, b) in written {
            let from = (a.saturating_sub(self.longest), 0);
            for (&(_, id), (end, w)) in self.watches.range(from..(b, 0)) {
                if *end > a
                    && id != skip
                    && let Some(w) = w.upgrade()
                    && (eager || !w.eager.load(Ordering::Relaxed))
                    && w.note(a, b)
                {
                    if w.lazy && !w.pending.swap(true, Ordering::AcqRel) {
                        self.stale.store(true, Ordering::Release);
                    }
                    if !w.queued.swap(true, Ordering::AcqRel) {
                        CHANGED.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&w));
                    }
                }
            }
        }
    }

    /// The lazy spans again, without the pending watches'
    /// ([`Watch::pending`]), if any went pending.
    fn restale(&mut self) {
        if self.stale.swap(false, Ordering::AcqRel) {
            self.lazy_spans = self.lazy_spans_now();
        }
    }

    fn lazy_spans_now(&self) -> BTreeMap<u64, u64> {
        spans_of(self.watches.iter().filter_map(|(&(start, _), (end, w))| w.upgrade().filter(|w| w.lazy && !w.pending.load(Ordering::Acquire)).map(|_| (start, *end))))
    }

    /// Hands out the writes in `[a, b)`. A part mapped again since (no
    /// longer tracked) is found by halves, down to [`LEAF`], tracked again
    /// and handed out whole, so a decommit costs its own pages, not the
    /// span's.
    /// (Protected again if `wp`; handed to all watches but `skip`.)
    fn scan_or_split(&self, a: u64, b: u64, wp: bool, skip: usize) {
        match scan(a, b, wp) {
            Ok(w) => self.hand_out_to(&w, true, skip),
            Err(()) if b - a <= LEAF => {
                protect(a, b);
                self.hand_out_to(&[(a, b)], true, skip);
            }
            Err(()) => {
                let mid = (a + (b - a) / 2).next_multiple_of(LEAF).clamp(a + PAGE, b - PAGE);
                self.scan_or_split(a, mid, wp, skip);
                self.scan_or_split(mid, b, wp, skip);
            }
        }
    }

    /// The spans' parts in `[a, b)` (the lazy ones too).
    fn spans_in(&self, a: u64, b: u64) -> Vec<(u64, u64)> {
        let mut out = spans_in(&self.spans, a, b);
        out.extend(spans_in(&self.lazy_spans, a, b));
        out
    }
}

/// The parts of `spans` in `[a, b)`.
fn spans_in(spans: &BTreeMap<u64, u64>, a: u64, b: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    if let Some((_, &e)) = spans.range(..a).next_back()
        && e > a
    {
        out.push((a, e.min(b)));
    }
    for (&s, &e) in spans.range(a..b) {
        out.push((s, e.min(b)));
    }
    out
}

fn add_span(spans: &mut BTreeMap<u64, u64>, mut a: u64, mut b: u64) {
    // Merge with every span touching it.
    let touching: Vec<u64> = spans.range(..=b).rev().take_while(|(_, e)| **e >= a).map(|(s, _)| *s).collect();
    for s in touching {
        let e = spans.remove(&s).unwrap_or(s);
        a = a.min(s);
        b = b.max(e);
    }
    spans.insert(a, b);
}

/// `XEL_DIRTY_LAZY=0`: texture watches are protected again by every poll
/// that finds them written, as before ([`Watch::arm`]).
pub(crate) fn lazy_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_DIRTY_LAZY").map_or(true, |v| v.trim() != "0"))
}

/// Starts watching `[start, start + len)`: writes to it from now on are
/// noted at the next [`poll`] (with those of the watch's pages already
/// written for other watches). `None` if the kernel will not track it.
pub(crate) fn watch(start: u64, len: u64) -> Option<Arc<Watch>> {
    watch_as(start, len, false)
}

/// [`watch`] of a texture's memory, armed ([`Watch::arm`]) by the reader of
/// its bytes when [`lazy_on`]: a poll only reads the marks of its pages.
pub(crate) fn watch_lazy(start: u64, len: u64) -> Option<Arc<Watch>> {
    watch_as(start, len, lazy_on())
}

fn watch_as(start: u64, len: u64, lazy: bool) -> Option<Arc<Watch>> {
    kernel().ok()?;
    if len == 0 {
        return None;
    }
    let (first, last) = (start & !(PAGE - 1), (start + len).next_multiple_of(PAGE));
    let mut r = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    // Protecting pages already tracked clears their marks: hand those out.
    for (a, b) in r.spans_in(first, last) {
        r.scan_or_split(a, b, true, 0);
    }
    if !protect(first, last) {
        return None;
    }
    add_span(if lazy { &mut r.lazy_spans } else { &mut r.spans }, first, last);
    // Each watch counts from its own base: one made again over a range
    // (its old one let go of, [`prune`]) never gives a generation an image
    // loaded under the old one, so that image is loaded again.
    static BASE: AtomicU64 = AtomicU64::new(0);
    let base = BASE.fetch_add(1 << 32, Ordering::Relaxed);
    let w = Arc::new(Watch { start, end: start + len, written: Mutex::new(Vec::new()), generation: AtomicU64::new(1 + base), queued: false.into(), eager: false.into(), lazy, pending: false.into() });
    r.watches.insert((start, Arc::as_ptr(&w) as usize), (start + len, Arc::downgrade(&w)));
    r.longest = r.longest.max(len);
    Some(w)
}

/// [`watch`], and scanned by [`poll_eager`] too: memory that must be seen
/// written before every submission (descriptor heaps), not only once a
/// frame.
pub(crate) fn watch_eager(start: u64, len: u64) -> Option<Arc<Watch>> {
    let w = watch(start, len)?;
    w.eager.store(true, Ordering::Relaxed);
    let (first, last) = (start & !(PAGE - 1), (start + len).next_multiple_of(PAGE));
    let mut r = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    let end = r.eager.entry(first).or_insert(last);
    *end = (*end).max(last);
    Some(w)
}

/// Bytes of a span scanned in one call, and the threads of a [`poll`].
const SCAN_PIECE: u64 = 64 << 20;
const SCAN_THREADS: usize = 4;

/// [`poll`] of the [`watch_eager`] ranges only (writes found in them are
/// handed to every watch over them).
pub(crate) fn poll_eager() {
    let _t = crate::vk::timing::part_guard(crate::vk::timing::Part::PollEager);
    let r = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    for (&a, &b) in &r.eager {
        for (a, b) in r.spans_in(a, b) {
            r.scan_or_split(a, b, true, 0);
        }
    }
}

/// Scans every tracked span once and hands what was written to the
/// watches over it. A span mapped again (no longer tracked) is tracked
/// again and counts as written whole.
pub(crate) fn poll() {
    #[cfg(not(windows))]
    let _t = crate::vk::timing::part_guard(crate::vk::timing::Part::Poll);
    let mut r = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    // In pieces, on a few threads when there is much (the kernel walks
    // every page of a span: ~28 ms a frame for the world's textures on one
    // thread).
    // (The lazy spans' marks only read: [`Watch::arm`].)
    let pieces_of = |spans: &BTreeMap<u64, u64>, wp: bool| -> Vec<(u64, u64, bool)> {
        spans.iter().flat_map(|(&a, &b)| (a..b).step_by(SCAN_PIECE as usize).map(move |at| (at, (at + SCAN_PIECE).min(b), wp))).collect()
    };
    let mut pieces = pieces_of(&r.spans, true);
    pieces.extend(pieces_of(&r.lazy_spans, false));
    if pieces.len() < 2 * SCAN_THREADS {
        for &(a, b, wp) in &pieces {
            r.scan_or_split(a, b, wp, 0);
        }
    } else {
        let (registry, pieces) = (&*r, &pieces);
        std::thread::scope(|s| {
            for k in 0..SCAN_THREADS {
                s.spawn(move || {
                    for &(a, b, wp) in pieces.iter().skip(k).step_by(SCAN_THREADS) {
                        registry.scan_or_split(a, b, wp, 0);
                    }
                });
            }
        });
    }
    // Pending watches' pages out of the next polls.
    r.restale();
    // Watches gone: let go of them now and then.
    static POLLS: AtomicU64 = AtomicU64::new(0);
    if POLLS.fetch_add(1, Ordering::Relaxed) % 1024 == 0 {
        r.watches.retain(|_, (_, w)| w.strong_count() > 0);
    }
}

/// Lets go of the watches gone and of the spans no watch is over any
/// more, so [`poll`] scans only what is watched: the spans only grew
/// before, every page a texture ever stood on scanned at each poll (run
/// play4: 5.6 ms a frame of scans at 08:57, 26 ms at 09:08). The pages
/// left keep their marks; a watch over them later protects them again.
/// Returns the spans' pages before and after.
pub(crate) fn prune() -> (u64, u64) {
    let mut r = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    let pages = |spans: &BTreeMap<u64, u64>| spans.iter().map(|(a, b)| (b - a) / PAGE).sum::<u64>();
    let before = pages(&r.spans) + pages(&r.lazy_spans);
    r.watches.retain(|_, (_, w)| w.strong_count() > 0);
    r.spans = spans_of(r.watches.iter().filter(|(_, (_, w))| w.upgrade().is_some_and(|w| !w.lazy)).map(|(&(start, _), &(end, _))| (start, end)));
    r.stale.store(false, Ordering::Release);
    r.lazy_spans = r.lazy_spans_now();
    (before, pages(&r.spans) + pages(&r.lazy_spans))
}

/// The spans (pages, merged where they touch) under ranges given in order
/// of their start.
fn spans_of(ranges: impl Iterator<Item = (u64, u64)>) -> BTreeMap<u64, u64> {
    let mut spans = BTreeMap::new();
    let mut open: Option<(u64, u64)> = None;
    for (start, end) in ranges {
        let (a, b) = (start & !(PAGE - 1), end.next_multiple_of(PAGE));
        open = match open {
            Some((s, e)) if a <= e => Some((s, e.max(b))),
            Some((s, e)) => {
                spans.insert(s, e);
                Some((a, b))
            }
            None => Some((a, b)),
        };
    }
    if let Some((s, e)) = open {
        spans.insert(s, e);
    }
    spans
}

/// Whether a [`poll_later`] is asked for and not done yet.
static PENDING: Mutex<bool> = Mutex::new(false);
static PENDING_CHANGED: std::sync::Condvar = std::sync::Condvar::new();

/// [`poll`] on a thread of ours, so the title's thread goes on (its
/// present: ~25 ms a frame of scans of texture memory in the world
/// scene); [`settle`] waits for it before what it finds is used.
/// `XEL_VK_POLL_BEHIND=0`: [`poll`] here and now.
pub(crate) fn poll_later() {
    static BEHIND: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("XEL_VK_POLL_BEHIND").map_or(true, |v| v.trim() != "0"));
    if !*BEHIND {
        return poll();
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        std::thread::Builder::new()
            .name("xel-poll".into())
            .spawn(|| loop {
                {
                    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
                    while !*p {
                        p = PENDING_CHANGED.wait(p).unwrap_or_else(|e| e.into_inner());
                    }
                }
                poll();
                *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = false;
                PENDING_CHANGED.notify_all();
            })
            .expect("the poll's thread");
    });
    *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = true;
    PENDING_CHANGED.notify_all();
}

/// Waits for a [`poll_later`] asked for to be done.
pub(crate) fn settle() {
    let mut p = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    while *p {
        p = PENDING_CHANGED.wait(p).unwrap_or_else(|e| e.into_inner());
    }
}

/// Tracked spans (diagnostics).
pub(crate) fn spans() -> usize {
    let r = REGISTRY.lock().unwrap_or_else(|e| e.into_inner());
    r.spans.len() + r.lazy_spans.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Shared memory, as the title's (a memfd mapped shared), `pages` pages.
    /// (Placed on its own 64 KiB pieces, a free piece on each side, so the
    /// tests running at once never share a [`LEAF`].)
    fn shared(pages: u64) -> u64 {
        let len = (pages * PAGE).next_multiple_of(LEAF);
        // SAFETY: fresh mappings, ours alone; the reserve is never unmapped.
        unsafe {
            let reserve = libc::mmap(std::ptr::null_mut(), (len + 4 * LEAF) as usize, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0);
            assert_ne!(reserve, libc::MAP_FAILED);
            let at = (reserve as u64 + LEAF).next_multiple_of(LEAF) + LEAF;
            let fd = libc::memfd_create(c"dirty-test".as_ptr(), libc::MFD_CLOEXEC);
            assert!(fd >= 0);
            assert_eq!(libc::ftruncate(fd, len as i64), 0);
            let p = libc::mmap(at as *mut _, len as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED | libc::MAP_FIXED, fd, 0);
            libc::close(fd);
            assert_eq!(p as u64, at);
            at
        }
    }

    /// The spans under watches: pages, merged where they touch or overlap,
    /// apart where they do not.
    #[test]
    fn spans_are_the_pages_under_the_watches() {
        let got: Vec<(u64, u64)> = spans_of([(0x1000, 0x1800), (0x1800, 0x2000), (0x2000, 0x2100), (0x5000, 0x9000), (0x6000, 0x7000), (0xa001, 0xa002)].into_iter()).into_iter().collect();
        assert_eq!(got, [(0x1000, 0x3000), (0x5000, 0x9000), (0xa000, 0xb000)]);
        assert!(spans_of(std::iter::empty()).is_empty());
    }

    /// A watch let go of no longer keeps its pages scanned; one made again
    /// over the same range has another generation.
    #[test]
    fn watches_gone_take_their_spans_with_them() {
        let name = "watches_gone_take_their_spans_with_them";
        let base = shared(32);
        let Some(first) = watched(name, base, 16 * PAGE) else { return };
        let kept = watch(base + 16 * PAGE, 16 * PAGE).expect("watched");
        let g = first.generation();
        let covered = |a: u64| {
            let r = REGISTRY.lock().unwrap();
            r.spans.range(..=a).next_back().is_some_and(|(_, &e)| e > a)
        };
        assert!(covered(base) && covered(base + 20 * PAGE));
        drop(first);
        prune();
        assert!(!covered(base), "nothing watches it any more");
        assert!(covered(base + 20 * PAGE), "the other still is");
        let again = watch(base, 16 * PAGE).expect("watched again");
        assert!(covered(base), "scanned again");
        assert_ne!(again.generation(), g, "another generation");
        // Written: seen by the new watch.
        let g = again.generation();
        // SAFETY: our own mapping.
        unsafe { *(base as *mut u8) = 1 };
        poll();
        assert!(again.generation() > g, "the write is seen");
        drop(kept);
    }

    fn watched(name: &str, base: u64, len: u64) -> Option<Arc<Watch>> {
        if let Err(why) = available() {
            eprintln!("SKIPPED {name}: {why}");
            return None;
        }
        Some(watch(base, len).expect("watched"))
    }

    /// What a watch took, as merged runs (tests running at once may poll
    /// between two writes of one test, and hand a run out in parts).
    fn runs(mut v: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
        v.sort();
        let mut out: Vec<(u64, u64)> = Vec::new();
        for (a, b) in v {
            match out.last_mut() {
                Some(l) if a <= l.1 => l.1 = l.1.max(b),
                _ => out.push((a, b)),
            }
        }
        out
    }

    fn poke(at: u64) {
        // SAFETY: our mappings.
        unsafe { std::ptr::write_volatile(at as *mut u8, 1) };
    }

    /// Only pages written are handed out, merged into runs, once each; a
    /// page touched by a read is not; the next take sees only new writes.
    /// Writes known without the kernel reach the plain watches over them,
    /// not the eager ones (descriptor heaps) nor those elsewhere.
    #[test]
    fn writes_we_know_of_reach_plain_watches_only() {
        let base = shared(32);
        let Some(texture) = watched("writes_we_know_of_reach_plain_watches_only", base, 4 * PAGE) else { return };
        let heap = watch_eager(base, 4 * PAGE).expect("watched");
        let elsewhere = watch(base + 16 * PAGE, 4 * PAGE).expect("watched");
        let (t, h, e) = (texture.generation(), heap.generation(), elsewhere.generation());
        written(&[(base + 0x100, base + 0x200)]);
        assert!(texture.generation() > t, "the texture over it");
        assert_eq!(runs(texture.take()), [(base + 0x100, base + 0x200)]);
        assert_eq!(heap.generation(), h, "not the heap");
        assert_eq!(elsewhere.generation(), e, "not a watch elsewhere");
    }

    /// A write made before [`poll_later`] is seen once [`settle`] returns.
    #[test]
    fn a_poll_behind_is_seen_once_settled() {
        let base = shared(4);
        let Some(w) = watched("a_poll_behind_is_seen_once_settled", base, 4 * PAGE) else { return };
        poll();
        let g = w.generation();
        poke(base + 2 * PAGE + 9);
        poll_later();
        settle();
        assert!(w.generation() > g, "the write is seen");
        assert!(!*PENDING.lock().unwrap(), "nothing pending");
    }

    #[test]
    fn an_eager_poll_sees_eager_watches_only() {
        let (a, b) = (shared(4), shared(4));
        let eager = watch_eager(a, 4 * PAGE).expect("tracked");
        let lazy = watch(b, 4 * PAGE).expect("tracked");
        // SAFETY: our own mappings.
        unsafe {
            *(a as *mut u8) = 1;
            *(b as *mut u8) = 1;
        }
        // Only the eager range is scanned by the eager poll (other tests'
        // full polls may hand out the lazy write at any time).
        {
            let r = REGISTRY.lock().unwrap();
            assert_eq!(r.eager.get(&a), Some(&(a + 4 * PAGE)));
            assert!(r.eager.range(..b + 4 * PAGE).all(|(&s, &e)| e <= b || s >= b + 4 * PAGE));
        }
        poll_eager();
        assert_eq!(runs(eager.take()), vec![(a, a + PAGE)]);
        poll();
        assert_eq!(runs(lazy.take()), vec![(b, b + PAGE)]);
    }

    #[test]
    fn writes_are_handed_out_once_by_page() {
        let base = shared(16);
        // SAFETY: our mapping.
        unsafe { std::ptr::write_bytes(base as *mut u8, 1, (4 * PAGE) as usize) };
        let Some(t) = watched("writes_are_handed_out_once_by_page", base, 16 * PAGE) else { return };
        poll();
        assert_eq!(runs(t.take()), [], "nothing written yet");
        let g = t.generation();
        // SAFETY: our mapping.
        unsafe {
            *((base + 2 * PAGE + 8) as *mut u32) = 5;
            *((base + 9 * PAGE) as *mut u8) = 1;
            *((base + 10 * PAGE + 4095) as *mut u8) = 1;
            let _ = std::ptr::read_volatile((base + 12 * PAGE) as *const u8);
        }
        poll();
        assert_eq!(runs(t.take()), [(base + 2 * PAGE, base + 3 * PAGE), (base + 9 * PAGE, base + 11 * PAGE)]);
        assert!(t.generation() > g);
        poll();
        assert_eq!(runs(t.take()), [], "handed out once");
        poke(base + 2 * PAGE);
        poll();
        assert_eq!(runs(t.take()), [(base + 2 * PAGE, base + 3 * PAGE)], "protected again after the scan");
        // SAFETY: our mapping.
        assert_eq!(unsafe { *((base + 2 * PAGE + 8) as *const u32) }, 5);
    }

    /// Watches sharing pages (textures packed in a page, one inside
    /// another) each get the writes in their own range, however the
    /// watches were added around the writes.
    #[test]
    fn watches_sharing_pages_each_see_their_writes() {
        let base = shared(16);
        let Some(a) = watched("watches_sharing_pages_each_see_their_writes", base + 100, 3 * PAGE) else { return };
        poke(base + 2 * PAGE + 10);
        // Added after that write, over the same page: the write is kept
        // for the first one.
        let b = watch(base + 2 * PAGE, 4 * PAGE).expect("b");
        let inner = watch(base + 2 * PAGE + 2000, 100).expect("inner");
        poll();
        assert_eq!(runs(a.take()), [(base + 2 * PAGE, base + 3 * PAGE)]);
        assert_eq!(runs(b.take()), [], "b was not there for it");
        poke(base + 2 * PAGE + 3000);
        poke(base + 5 * PAGE);
        poll();
        assert_eq!(runs(a.take()), [(base + 2 * PAGE, base + 3 * PAGE)]);
        assert_eq!(runs(b.take()), [(base + 2 * PAGE, base + 3 * PAGE), (base + 5 * PAGE, base + 6 * PAGE)]);
        assert_eq!(runs(inner.take()), [(base + 2 * PAGE + 2000, base + 2 * PAGE + 2100)], "clipped to the watch");
    }

    /// The watches written to are handed out by [`changed`], each once
    /// however often it was written, and not again until written again.
    #[test]
    fn watches_written_are_handed_out_once() {
        let base = shared(32);
        let Some(a) = watched("watches_written_are_handed_out_once", base, 4 * PAGE) else { return };
        let b = watch(base + 16 * PAGE, 4 * PAGE).expect("b");
        let mine = |all: Vec<Arc<Watch>>| all.iter().filter(|w| w.id() == a.id() || w.id() == b.id()).map(|w| w.id()).collect::<Vec<_>>();
        poll();
        let _ = mine(changed());
        poke(base + PAGE);
        poll();
        poke(base + 2 * PAGE);
        poll();
        assert_eq!(mine(changed()), [a.id()], "a, once; b was not written");
        poll();
        assert_eq!(mine(changed()), Vec::<usize>::new());
        poke(base + 17 * PAGE);
        poll();
        assert_eq!(mine(changed()), [b.id()]);
    }

    /// A lazy watch (a texture's) is seen written once; its pages are left
    /// alone by the polls until it is armed (before its bytes are read);
    /// writes from then on are seen again. Writes found by the arming go
    /// to the other watches over those pages, not to it.
    #[test]
    fn a_lazy_watch_is_armed_by_its_reader() {
        let base = shared(16);
        if let Err(why) = available() {
            return eprintln!("SKIPPED a_lazy_watch_is_armed_by_its_reader: {why}");
        }
        let t = watch_as(base, 8 * PAGE, true).expect("watched");
        let other = watch_as(base + 4 * PAGE, 8 * PAGE, true).expect("watched");
        let g = t.generation();
        poke(base + PAGE);
        poll();
        let g1 = t.generation();
        assert!(g1 > g, "seen written");
        assert!(t.pending.load(Ordering::Relaxed));
        poke(base + 2 * PAGE);
        poll();
        assert_eq!(t.generation(), g1, "not looked at until armed (it is read after)");
        t.arm();
        assert_eq!(t.generation(), g1, "what the arming found is not its own");
        assert!(!t.pending.load(Ordering::Relaxed));
        poke(base + 3 * PAGE);
        poll();
        assert!(t.generation() > g1, "armed: seen again");
        assert_eq!(runs(t.take()).last(), Some(&(base + 3 * PAGE, base + 4 * PAGE)));
        // A shared page written while one is pending: the arming hands it
        // to the other, armed, one (if no poll did first).
        let _ = runs(other.take());
        poll();
        let _ = other.take();
        let o = other.generation();
        poke(base + 5 * PAGE);
        poll();
        assert!(t.generation() > g1 && other.generation() > o, "both noted");
        other.arm();
        // (Its arming handed page 5, written again since, to `t`: pending.)
        // (Whether `t` is handed page 6 depends on the polls of the tests
        // running at once: one between the write and the arming hands it
        // to both.)
        let go = other.generation();
        let _ = other.take();
        poke(base + 6 * PAGE);
        t.arm();
        assert!(!t.pending.load(Ordering::Relaxed) || t.generation() > g1);
        assert!(other.generation() > go, "to the other one, armed before that write");
        assert_eq!(runs(other.take()), [(base + 6 * PAGE, base + 7 * PAGE)]);
    }

    /// A lazy watch's pages left written while it is pending are not lost
    /// for an armed (strict) watch over them: a poll protects those again.
    #[test]
    fn a_strict_watch_over_a_lazy_ones_pages_sees_every_write() {
        let base = shared(8);
        if let Err(why) = available() {
            return eprintln!("SKIPPED a_strict_watch_over_a_lazy_ones_pages_sees_every_write: {why}");
        }
        let lazy = watch_as(base, 4 * PAGE, true).expect("watched");
        let strict = watch(base, 4 * PAGE).expect("watched");
        for k in 0..3 {
            let g = strict.generation();
            poke(base + PAGE + k);
            poll();
            assert!(strict.generation() > g, "write {k} seen");
        }
        assert!(lazy.pending.load(Ordering::Relaxed));
    }

    /// The kernel's own writes count (a file read into the memory, and
    /// `process_vm_writev` as the texture write-back uses), and they work.
    #[test]
    fn kernel_writes_count_and_succeed() {
        let base = shared(8);
        let Some(t) = watched("kernel_writes_count_and_succeed", base, 8 * PAGE) else { return };
        let mut pipe = [0; 2];
        // SAFETY: plain calls on our own pipe and mapping.
        unsafe {
            assert_eq!(libc::pipe(pipe.as_mut_ptr()), 0);
            assert_eq!(libc::write(pipe[1], b"hello".as_ptr().cast(), 5), 5);
            assert_eq!(libc::read(pipe[0], (base + 3 * PAGE) as *mut _, 5), 5, "a read into tracked memory works");
            libc::close(pipe[0]);
            libc::close(pipe[1]);
        }
        assert!(crate::host::write_from((base + 6 * PAGE + 100) as *mut u8, &[7; 8]));
        poll();
        assert_eq!(runs(t.take()), [(base + 3 * PAGE, base + 4 * PAGE), (base + 6 * PAGE, base + 7 * PAGE)]);
        // SAFETY: our mapping.
        unsafe {
            assert_eq!(std::slice::from_raw_parts((base + 3 * PAGE) as *const u8, 5), b"hello");
            assert_eq!(*((base + 6 * PAGE + 100) as *const u8), 7);
        }
    }

    /// Memory mapped again over a tracked range (as a decommit and commit
    /// may) is not lost: the next poll hands out the 64 KiB piece around
    /// it whole, and tracking goes on from there.
    #[test]
    fn a_range_mapped_again_counts_as_written_whole() {
        let base = shared(8);
        let Some(t) = watched("a_range_mapped_again_counts_as_written_whole", base, 8 * PAGE) else { return };
        // SAFETY: replacing pages of our own mapping.
        unsafe {
            let p = libc::mmap((base + 2 * PAGE) as *mut _, (2 * PAGE) as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED, -1, 0);
            assert_eq!(p as u64, base + 2 * PAGE);
        }
        poll();
        // The 64 KiB piece mapped again, whole (clipped to the watch).
        assert_eq!(runs(t.take()), [(base, base + 8 * PAGE)]);
        poll();
        assert_eq!(runs(t.take()), [], "tracked again");
        poke(base + 3 * PAGE);
        poll();
        assert_eq!(runs(t.take()), [(base + 3 * PAGE, base + 4 * PAGE)]);
    }
}

#[cfg(test)]
mod bench {
    use super::*;

    /// What a frame's poll of texture memory costs while a scene streams
    /// in (`--nocapture` prints it): ~1 GiB watched as textures of the
    /// world's sizes, each 64 KiB mapped apart (as the title's physical
    /// pages are), some of them written whole before each poll; strict (as
    /// before, `XEL_DIRTY_LAZY=0`) and lazy (armed by the uploads reading
    /// them, on their threads).
    #[test]
    #[ignore = "a benchmark: cargo test --release -p xl-gpu --lib -- --ignored write_scan_frame_cost --nocapture"]
    fn write_scan_frame_cost() {
        let name = "write_scan_frame_cost";
        if let Err(why) = available() {
            return eprintln!("SKIPPED {name}: {why}");
        }
        let len: u64 = 1 << 30;
        let sizes = {
            let mut v = vec![64u64 << 10; 30];
            v.extend([16 << 10, 32 << 10, 128 << 10, 128 << 10, 256 << 10, 256 << 10, 352 << 10, 1400 << 10, 5600 << 10]);
            v
        };
        let mut results = Vec::new();
        for lazy in [false, true] {
            // SAFETY: a fresh shared mapping of our own, never unmapped (the
            // test process ends).
            let base = unsafe {
                let fd = libc::memfd_create(c"bench".as_ptr(), libc::MFD_CLOEXEC);
                assert_eq!(libc::ftruncate(fd, len as i64), 0);
                let p = libc::mmap(std::ptr::null_mut(), len as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, fd, 0);
                libc::close(fd);
                std::ptr::write_bytes(p.cast::<u8>(), 0, len as usize);
                // Every 64 KiB a mapping of its own.
                let mut at = p as u64;
                let mut flip = false;
                while at < p as u64 + len {
                    libc::madvise(at as *mut _, LEAF as usize, if flip { libc::MADV_RANDOM } else { libc::MADV_SEQUENTIAL });
                    flip = !flip;
                    at += LEAF;
                }
                p as u64
            };
            let mut ws = Vec::new();
            let mut at = base;
            let mut k = 0usize;
            while at < base + len {
                let n = sizes[(k * 7919) % sizes.len()].min(base + len - at);
                ws.push((at, n, watch_as(at, n, lazy).expect("watched")));
                at += n;
                k += 1;
            }
            poll();
            let _ = changed();
            for share in [0u64, 5, 20] {
                let (mut polls, mut arms, frames) = (0.0f64, 0.0f64, 4);
                for f in 0..frames {
                    // `share`% of the memory written, whole textures.
                    let mut bytes = 0;
                    let mut j = 1 + f as usize * 7;
                    while bytes * 100 < len * share {
                        let (a, n, _) = &ws[(j * 2654435761) % ws.len()];
                        // SAFETY: our mapping.
                        unsafe { std::ptr::write_bytes(*a as *mut u8, j as u8, *n as usize) };
                        bytes += n;
                        j += 1;
                    }
                    let t = std::time::Instant::now();
                    poll();
                    polls += t.elapsed().as_secs_f64() * 1e3;
                    // The uploads of those written: armed before the read.
                    let written = changed();
                    let t = std::time::Instant::now();
                    for w in &written {
                        w.arm();
                    }
                    arms += t.elapsed().as_secs_f64() * 1e3;
                }
                let f = f64::from(frames);
                eprintln!("{name}: {} {share:>2}% written: poll {:.2} ms a frame (the lane waits for it), arming {:.2} ms (upload threads)", if lazy { "lazy  " } else { "strict" }, polls / f, arms / f);
                results.push(polls / f);
            }
            drop(ws);
            prune();
        }
        assert!(results[5] < results[2], "lazy: the poll costs less while much is written");
    }
}
