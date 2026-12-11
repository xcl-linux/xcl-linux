//! Textures prepared ahead of the lane (`XEL_VK_TEX_AHEAD`; `=0` turns it
//! off, as before).
//!
//! While a scene streams in, the lane spent 10-25 ms a frame making the
//! images of new placed textures at their first slot write: the image
//! made and bound, its memory watched (under the write tracking's lock,
//! which the poll holds for its whole scan), the GPU's copies into it
//! waited for, staging taken, the copy recorded, the view made; the bytes
//! were read and detiled by the worker threads, but the sync waited for
//! them at its end.
//!
//! Here a thread of ours (`xel-texlook`) looks at the slots the title
//! marked (`xl_nt::marks`, before the lane takes them) every millisecond
//! and hands each placed texture view's memory that no image stands for
//! yet to threads of its own (`xel-texahead*`), which do all of that
//! ahead: the image made and bound, its memory watched and its write
//! generation taken, the GPU's copies into it waited for, read and
//! detiled into staging of its own, its clear and copy recorded ahead of
//! the next submission. The lane's look-up of that memory
//! ([`super::images::of_placed`]) then takes the image as one it made, into
//! the maps from then on (its view is made then, as for any image). One
//! not taken within [`KEEP`] frames goes (it was never in the maps:
//! nothing else holds it).
//!
//! The same as the lane's own, or the lane's own:
//! * The lane takes one only where it would make one (nothing stands for
//!   that memory and shape in the maps), in the same order of things.
//! * One still being prepared is waited for a while (`XEL_VK_TEX_AHEAD_WAIT_US`,
//!   200); one not begun, or not done by then, is dropped and the lane
//!   makes its own.
//! * Written again since it was read (its kernel write generation moved,
//!   or its sampled fingerprint, taken before the read, changed), its
//!   bytes are not used: the lane loads it as one it made.
//! * Images prepared are in no map, so nothing evicts them; they count as
//!   live, and none is prepared past the image budget or [`cap`].

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicI8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use xl_vk::ash::vk;
use xl_vk::{Gpu, HostBuffer};

use crate::resource::ResourceDesc;

use super::images::Image;

/// An image's key in the maps: (address, shape).
pub(crate) type Key = (u64, [u32; 6]);

/// Frames a prepared image waits to be taken.
const KEEP: u64 = 8;

/// -1: not read yet; else 0 or 1 (tests set it). Off in tests but for
/// those that hold `heaps::tests::hold_ahead`: the prepared textures and
/// their counts are one table for the process, and with it on for all,
/// any test's views and heaps offered textures into what those tests
/// count.
static MODE: AtomicI8 = AtomicI8::new(if cfg!(test) { 0 } else { -1 });

/// `XEL_VK_TEX_AHEAD` (on unless `0`).
pub(crate) fn on() -> bool {
    match MODE.load(Ordering::Relaxed) {
        -1 => {
            let on = std::env::var("XEL_VK_TEX_AHEAD").map_or(true, |v| v.trim() != "0");
            MODE.store(i8::from(on), Ordering::Relaxed);
            on
        }
        v => v == 1,
    }
}

/// Tests that count textures prepared ahead, or the images in the maps,
/// one at a time (the mode and the counts are global): those of
/// `heaps`, and those of other modules that prepare or make textures
/// while those run.
#[cfg(test)]
pub(crate) static TEST_LOCK: Mutex<()> = Mutex::new(());

/// Whether `key` is queued, being prepared or prepared (tests).
#[cfg(test)]
pub(crate) fn holds(key: &Key) -> bool {
    table().as_ref().is_some_and(|t| t.map.contains_key(key))
}

#[cfg(test)]
pub(crate) fn set_for_test(on: bool) {
    MODE.store(i8::from(on), Ordering::Relaxed);
}

/// Bytes images being prepared or ready may hold, device and staging each:
/// `XEL_VK_TEX_AHEAD_MB` (512).
fn cap() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("XEL_VK_TEX_AHEAD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(512) << 20)
}

/// Threads preparing: `XEL_VK_TEX_AHEAD_THREADS` (6).
fn threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::env::var("XEL_VK_TEX_AHEAD_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(6).clamp(1, 16))
}

/// How long the lane waits for a texture being prepared before it makes
/// its own: `XEL_VK_TEX_AHEAD_WAIT_US` (200).
fn wait_most() -> std::time::Duration {
    static N: OnceLock<u64> = OnceLock::new();
    std::time::Duration::from_micros(*N.get_or_init(|| std::env::var("XEL_VK_TEX_AHEAD_WAIT_US").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(200)))
}

/// Staging of a prepared texture: a share of a chunk (its own buffer when
/// larger), freed once nothing holds the chunk.
pub(crate) struct Staged {
    pub buffer: vk::Buffer,
    pub offset: u64,
    pub bytes: u64,
    pub ptr: *mut u8,
    pub hold: Arc<Chunk>,
}

// SAFETY: a share of a mapping written by its preparer alone, then read by
// the GPU.
unsafe impl Send for Staged {}

/// A staging buffer shared by the textures prepared in it.
pub(crate) struct Chunk {
    buffer: Option<HostBuffer>,
    /// Its own (not one of `ahead`'s chunks): destroyed, not given back.
    own: bool,
}

// SAFETY: the mapping's shares are written by one thread each.
unsafe impl Send for Chunk {}
unsafe impl Sync for Chunk {}

impl Drop for Chunk {
    fn drop(&mut self) {
        let Some(b) = self.buffer.take() else { return };
        if self.own {
            if let Ok(gpu) = xl_vk::gpu() {
                b.destroy(gpu);
            }
        } else {
            super::ahead::give_back(b);
        }
    }
}

/// A texture prepared: its image (made, cleared ahead, watched), and the
/// bytes to copy into it with the write generation and sampled
/// fingerprint they were read under.
pub(crate) struct Prepared {
    pub image: Image,
    pub upload: Option<Upload>,
}

pub(crate) struct Upload {
    pub generation: u64,
    pub print: u64,
    /// Title memory read (the timing's "uploaded").
    pub read: u64,
}

enum State {
    /// Waiting for a thread (since that frame).
    Queued(u64),
    Working,
    /// Prepared in that frame.
    Ready(Box<Prepared>, u64),
}

#[derive(Default)]
struct Table {
    map: HashMap<Key, State>,
    /// Bytes (device) of the images queued, being prepared or ready.
    bytes: u64,
    sizes: HashMap<Key, u64>,
    queue: VecDeque<(Key, u64, ResourceDesc)>,
}

static TABLE: Mutex<Option<Table>> = Mutex::new(None);
/// A state changed (prepared, or a job queued).
static CHANGED: Condvar = Condvar::new();

/// Counts since the start: offered, prepared, taken, taken written again
/// (bytes not used), dropped untaken, not offered (budget), given up on by
/// the lane (not prepared in time).
pub(crate) static COUNTS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
const OFFERED: usize = 0;
const PREPARED: usize = 1;
const TAKEN: usize = 2;
const STALE: usize = 3;
const DROPPED: usize = 4;
const OVER: usize = 5;
const ABANDONED: usize = 6;

fn table() -> std::sync::MutexGuard<'static, Option<Table>> {
    TABLE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Offers the memory a placed texture view names (`address`, `desc`) to be
/// prepared, unless an image stands for it, it is prepared already, or
/// the budget is near.
pub(crate) fn offer(gpu: &'static Gpu, address: u64, desc: &ResourceDesc) {
    offer_counted(gpu, address, desc);
}

/// [`offer`]; whether it was queued now.
pub(crate) fn offer_counted(gpu: &'static Gpu, address: u64, desc: &ResourceDesc) -> bool {
    if !on() {
        return false;
    }
    let Some((key, bytes)) = super::images::preparable(gpu, address, desc) else { return false };
    let mut t = table();
    let t = t.get_or_insert_with(Table::default);
    if t.map.contains_key(&key) {
        return false;
    }
    if t.bytes + bytes > cap() || super::images::live_bytes() + t.bytes + bytes > super::images::image_budget(gpu) {
        COUNTS[OVER].fetch_add(1, Ordering::Relaxed);
        return false;
    }
    COUNTS[OFFERED].fetch_add(1, Ordering::Relaxed);
    t.bytes += bytes;
    t.sizes.insert(key, bytes);
    t.map.insert(key, State::Queued(crate::queue::frames_now()));
    t.queue.push_back((key, address, *desc));
    start_threads(gpu);
    CHANGED.notify_all();
    true
}

fn forget(t: &mut Table, key: &Key) {
    t.map.remove(key);
    if let Some(b) = t.sizes.remove(key) {
        t.bytes -= b;
    }
}

/// The image prepared for `key`, if one is (waited for a while,
/// [`wait_most`], while it is being prepared); one queued and not begun,
/// or not prepared in time, is dropped (the lane makes its own).
pub(crate) fn take(key: &Key) -> Option<Box<Prepared>> {
    if MODE.load(Ordering::Relaxed) == 0 {
        return None;
    }
    let mut g = table();
    let deadline = std::time::Instant::now() + wait_most();
    loop {
        let t = g.as_mut()?;
        match t.map.get(key) {
            None => return None,
            Some(State::Queued(_)) => {
                forget(t, key);
                return None;
            }
            Some(State::Working) => {
                let now = std::time::Instant::now();
                if now >= deadline {
                    // Left to its thread, which drops it when done.
                    forget(t, key);
                    COUNTS[ABANDONED].fetch_add(1, Ordering::Relaxed);
                    return None;
                }
                g = CHANGED.wait_timeout(g, deadline - now).unwrap_or_else(|e| e.into_inner()).0;
            }
            Some(State::Ready(..)) => {
                let Some(State::Ready(p, _)) = t.map.remove(key) else { unreachable!() };
                if let Some(b) = t.sizes.remove(key) {
                    t.bytes -= b;
                }
                COUNTS[TAKEN].fetch_add(1, Ordering::Relaxed);
                return Some(p);
            }
        }
    }
}

/// Counts one taken whose bytes were written again since they were read.
pub(crate) fn stale() {
    COUNTS[STALE].fetch_add(1, Ordering::Relaxed);
}

fn start_threads(gpu: &'static Gpu) {
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        for k in 0..threads() {
            std::thread::Builder::new().name(format!("xel-texahead{k}")).spawn(move || work(gpu)).expect("a texture thread");
        }
    });
}

fn work(gpu: &'static Gpu) {
    loop {
        let (key, address, desc) = {
            let mut g = table();
            loop {
                let t = g.get_or_insert_with(Table::default);
                // The newest first: the lane comes to the oldest first, and
                // makes one not begun itself; with no lead the two meet
                // halfway instead of the lane waiting for each in turn.
                if let Some(job) = t.queue.pop_back() {
                    // Dropped meanwhile (taken by the lane, expired): skip.
                    if matches!(t.map.get(&job.0), Some(State::Queued(_))) {
                        t.map.insert(job.0, State::Working);
                        break job;
                    }
                    continue;
                }
                g = CHANGED.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        };
        let p = super::timing::part(super::timing::Part::AheadPrepared, || super::images::prepare(gpu, address, &desc));
        let mut g = table();
        let t = g.get_or_insert_with(Table::default);
        // (Unless the lane gave up on it meanwhile and made its own.)
        let mine = matches!(t.map.get(&key), Some(State::Working));
        let late = match p {
            Some(p) if mine => {
                COUNTS[PREPARED].fetch_add(1, Ordering::Relaxed);
                t.map.insert(key, State::Ready(Box::new(p), crate::queue::frames_now()));
                None
            }
            p => {
                if mine {
                    forget(t, &key);
                }
                p
            }
        };
        drop(g);
        CHANGED.notify_all();
        // (Out of the lock: an image let go of takes the images' lock.)
        drop(late);
    }
}

/// Drops what was queued or prepared more than [`KEEP`] frames ago and not
/// taken (the slot was written again before the lane came to it).
pub(crate) fn expire(now: u64) {
    let mut gone = Vec::new();
    {
        let mut g = table();
        let Some(t) = g.as_mut() else { return };
        let old: Vec<Key> = t
            .map
            .iter()
            .filter(|(_, s)| match s {
                State::Queued(f) | State::Ready(_, f) => now.saturating_sub(*f) > KEEP,
                State::Working => false,
            })
            .map(|(k, _)| *k)
            .collect();
        for k in old {
            if let Some(State::Ready(p, _)) = t.map.remove(&k) {
                gone.push(p);
            }
            if let Some(b) = t.sizes.remove(&k) {
                t.bytes -= b;
            }
        }
    }
    COUNTS[DROPPED].fetch_add(gone.len() as u64, Ordering::Relaxed);
    // (Out of the lock: an image let go of takes the images' lock.)
    drop(gone);
}

/// Drops what was queued or prepared for memory in `[a, b)`: the title
/// gave it back (`crate::mips`). One being prepared is left to its thread.
pub(crate) fn forget_over(a: u64, b: u64) {
    let mut gone = Vec::new();
    {
        let mut g = table();
        let Some(t) = g.as_mut() else { return };
        let over: Vec<Key> = t.map.iter().filter(|(k, s)| k.0 >= a && k.0 < b && !matches!(s, State::Working)).map(|(k, _)| *k).collect();
        for k in over {
            if let Some(State::Ready(p, _)) = t.map.remove(&k) {
                gone.push(p);
            }
            if let Some(n) = t.sizes.remove(&k) {
                t.bytes -= n;
            }
        }
    }
    COUNTS[DROPPED].fetch_add(gone.len() as u64, Ordering::Relaxed);
    // (Out of the lock: an image let go of takes the images' lock.)
    drop(gone);
}

/// Staging for `bytes` of a prepared texture (filled by the caller).
pub(crate) fn stage(gpu: &Gpu, bytes: u64) -> Option<Staged> {
    const ALIGN: u64 = 256;
    if bytes > super::ahead::CHUNK_BYTES {
        let b = gpu.host_buffer(bytes, vk::BufferUsageFlags::TRANSFER_SRC).ok()?;
        let (buffer, ptr) = (b.buffer, b.ptr);
        return Some(Staged { buffer, offset: 0, bytes, ptr, hold: Arc::new(Chunk { buffer: Some(b), own: true }) });
    }
    static NOW: Mutex<Option<(Arc<Chunk>, u64)>> = Mutex::new(None);
    let mut now = NOW.lock().unwrap_or_else(|e| e.into_inner());
    if now.as_ref().is_none_or(|(_, used)| used.next_multiple_of(ALIGN) + bytes > super::ahead::CHUNK_BYTES) {
        let b = super::ahead::chunk(gpu).ok()?;
        *now = Some((Arc::new(Chunk { buffer: Some(b), own: false }), 0));
    }
    let (chunk, used) = now.as_mut().expect("a chunk");
    let at = used.next_multiple_of(ALIGN);
    *used = at + bytes;
    let b = chunk.buffer.as_ref().expect("a buffer");
    // SAFETY: inside the chunk's mapping (at + bytes <= its size).
    Some(Staged { buffer: b.buffer, offset: at, bytes, ptr: unsafe { b.ptr.add(at as usize) }, hold: chunk.clone() })
}

/// The slots the title marked, looked at ahead of the lane: each slot's
/// record as last looked at, and the records offered lately.
struct Look {
    start: u64,
    seen: Vec<[u32; 3]>,
    offered: HashSet<[u32; 3]>,
}

static LOOK: Mutex<Option<Look>> = Mutex::new(None);

/// Most slots looked at in one go.
const LOOK_MOST: u32 = 1 << 18;

/// Starts the thread that looks at the marked slots (with a marked heap).
pub(crate) fn start_looking(gpu: &'static Gpu) {
    if !on() {
        return;
    }
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        std::thread::Builder::new()
            .name("xel-texlook".into())
            .spawn(move || {
                let mut last = u64::MAX;
                loop {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                    // The slots are read under the marks' lock: the heap's
                    // memory goes only after it is let go of there.
                    #[cfg(not(windows))]
                    if let Some((start, count)) = xl_nt::marks::heap() {
                        look_at(gpu, start, count, |visit| {
                            xl_nt::marks::peek(start, |a, n| visit(a, n));
                        });
                    }
                    let now = crate::queue::frames_now();
                    if now != last {
                        last = now;
                        expire(now);
                    }
                }
            })
            .expect("the texture look thread");
    });
}

/// Looks at the slots `each` hands to its visitor as runs (first, count)
/// of the heap of `count` slots at `start`: each placed texture view newly
/// there is offered.
pub(crate) fn look_at(gpu: &'static Gpu, start: u64, count: u32, each: impl FnOnce(&mut dyn FnMut(u32, u32))) {
    let mut g = LOOK.lock().unwrap_or_else(|e| e.into_inner());
    if g.as_ref().is_none_or(|l| l.start != start || l.seen.len() != count as usize) {
        *g = Some(Look { start, seen: vec![[0; 3]; count as usize], offered: HashSet::new() });
    }
    let l = g.as_mut().expect("a look");
    if l.offered.len() > 1 << 18 {
        l.offered.clear();
    }
    let mut fresh = Vec::new();
    let mut n = 0u32;
    each(&mut |a: u32, len: u32| {
        let b = a.saturating_add(len.min(LOOK_MOST.saturating_sub(n))).min(count);
        n += b.saturating_sub(a);
        for i in a..b {
            // SAFETY: a slot of the heap (committed while it lives).
            let words = unsafe { ((start + 32 * u64::from(i)) as *const [u32; 3]).read_unaligned() };
            if l.seen[i as usize] == words {
                continue;
            }
            l.seen[i as usize] = words;
            if crate::descriptor::placed_record(words) && l.offered.insert(words) {
                fresh.push(words);
            }
        }
    });
    drop(g);
    if fresh.is_empty() {
        return;
    }
    let mut views = Vec::with_capacity(fresh.len());
    #[cfg(not(windows))]
    crate::descriptor::views_of(&fresh, &mut views);
    #[cfg(windows)]
    views.extend(fresh.iter().map(|&w| crate::descriptor::view_of(w)));
    for v in views.iter().flatten() {
        offer_view(gpu, v);
    }
}

/// Offers what a placed shader view (not unordered access) names.
pub(crate) fn offer_view(gpu: &'static Gpu, v: &crate::descriptor::View) {
    if let crate::descriptor::View::Placed(false, rd, d) = v {
        let desc = ResourceDesc::from_words(rd);
        if desc.dimension() < 2 {
            return;
        }
        let address = u64::from(d[10]) | u64::from(d[11]) << 32;
        offer(gpu, address, &desc);
    }
}

/// The counts, for the log (offered, prepared, taken, stale, dropped,
/// over budget, given up on), since the last call.
pub(crate) fn counts_since() -> [u64; 7] {
    static LAST: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
    std::array::from_fn(|k| {
        let now = COUNTS[k].load(Ordering::Relaxed);
        now - LAST[k].swap(now, Ordering::Relaxed)
    })
}

/// Waits until nothing is queued or being prepared (tests, benchmarks).
#[cfg(test)]
pub(crate) fn settle() {
    let mut g = table();
    while g.as_ref().is_some_and(|t| t.map.values().any(|s| !matches!(s, State::Ready(..)))) {
        g = CHANGED.wait(g).unwrap_or_else(|e| e.into_inner());
    }
}
