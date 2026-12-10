//! Descriptor tables captured whole as the title fills them, on the filling
//! threads at once (`XEL_VK_TABLE_FILLS=1`), with no lock the threads share.
//!
//! After LarpCity `crates/larp-gpu/src/tablefill.rs` and
//! `descriptor/stage.rs` (larpcity/larp, GPL-3.0-or-later): a host view is
//! made once per record, and a table filled whole is not mirrored slot by
//! slot by the submission. Here a filled table's slots are each given the
//! id of what was made of their record ([`super::Index`]) by the thread that
//! filled it, as the title's own fill returns:
//!
//! - what was made of each record is kept in a cache of many shards
//!   ([`Cache`]), each its own lock, and each thread keeps what it found
//!   last in a small cache of its own ([`Front`], read with no lock): the
//!   heap's mirror was one lock that 86-91% of the tables found busy
//!   (Stage B, `table_fill_cost`);
//! - the table's slots are written by the filler alone: the slots' state
//!   (shadow, image held, arrays shown, let-go bits) under a lock of their
//!   64-slot page, ids and the strides table as single stores, after every
//!   slot's record is looked up (the tables are write-combined memory);
//! - a sync claims the pages it reads ([`VkHeap::claim`]): a fill in one
//!   leaves its table marked, to the next sync, as before; so a sync and a
//!   fill never write the same slot's state;
//! - what has to see no fill under way (a sweep of the ids, the let-go
//!   pass, a heap read whole) shuts the [`Gate`]: fills meanwhile leave
//!   their tables to the sync, and an id a fill took is named by a slot or
//!   kept in the cache before a sweep looks.
//!
//! A record's image is checked and shown once a sync interval
//! (`super::SYNCS`, as [`super::VkHeap::write_to`] once a sync); texture
//! views are made by one fill thread at a time ([`MAKE`]): those are the
//! rare ones (most of a frame's records were made before).

use super::{Finished, Mix, NULL_SLOT, VkHeap};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, Weak};

type Image = super::super::images::Image;

/// Shards of each of the [`Cache`]'s maps.
const SHARDS: usize = 64;

/// Entries of each generation of a shard (as [`super::MADE`] spread over the
/// shards, twice).
const SHARD_ENTRIES: usize = 2 * super::MADE / SHARDS;

/// Slots of a page of a heap's slot state ([`VkHeap::pages`], claims): a
/// multiple of 64, so no two pages share a word of the let-go bits.
pub(super) const PAGE: u32 = 64;

/// What was made of a record, for fills.
struct Entry {
    id: u32,
    sets: u16,
    stride: (u32, u64),
    image: Option<(Weak<Image>, bool)>,
    /// The sync interval in which its image was last checked and shown.
    checked: u64,
}

impl Entry {
    fn of(f: &Finished) -> Entry {
        Entry { id: f.id, sets: f.sets, stride: f.stride, image: f.image.clone(), checked: f.checked }
    }
}

#[derive(Default)]
struct Shard {
    now: HashMap<u64, Entry, std::hash::BuildHasherDefault<Mix>>,
    before: HashMap<u64, Entry, std::hash::BuildHasherDefault<Mix>>,
    /// Whether the title's memory was on the device when they were made
    /// (as [`super::Made::spaced`]).
    spaced: bool,
}

impl Shard {
    /// The entry of `key`, brought to the newer generation.
    fn get(&mut self, key: u64, spaced: bool) -> Option<&mut Entry> {
        if spaced != self.spaced {
            *self = Shard { spaced, ..Shard::default() };
            return None;
        }
        if !self.now.contains_key(&key) {
            let e = self.before.remove(&key)?;
            self.insert(key, e);
        }
        self.now.get_mut(&key)
    }

    fn insert(&mut self, key: u64, e: Entry) {
        if self.now.len() >= SHARD_ENTRIES {
            super::super::timing::counted("table fills: a generation turned", 0);
            let now = std::mem::replace(&mut self.now, HashMap::with_capacity_and_hasher(SHARD_ENTRIES, Default::default()));
            self.before = now;
        }
        self.now.insert(key, e);
    }
}

#[repr(align(128))]
struct Padded<T>(T);

/// What fills made of records, in shards ([`SHARDS`]) of their own locks;
/// constant buffer views (new addresses every frame) apart from the rest,
/// so they do not turn the others' generations.
pub(super) struct Cache {
    views: Box<[Padded<Mutex<Shard>>]>,
    constants: Box<[Padded<Mutex<Shard>>]>,
}

impl Cache {
    pub(super) fn new() -> Cache {
        let shards = || (0..SHARDS).map(|_| Padded(Mutex::new(Shard::default()))).collect();
        Cache { views: shards(), constants: shards() }
    }

    fn shard(&self, constant: bool, key: u64) -> &Mutex<Shard> {
        let h = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let at = (h >> 58) as usize % SHARDS;
        let shards = if constant { &self.constants } else { &self.views };
        &shards[at].0
    }

    /// Every id an entry holds (a sweep's: the gate shut).
    pub(super) fn each_id(&self, mut f: impl FnMut(u32)) {
        for s in self.views.iter().chain(self.constants.iter()) {
            let s = s.0.lock().unwrap_or_else(|e| e.into_inner());
            for e in s.now.values().chain(s.before.values()) {
                f(e.id);
            }
        }
    }

    /// Entries kept (tests).
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.views.iter().chain(self.constants.iter()).map(|s| {
            let s = s.0.lock().unwrap();
            s.now.len() + s.before.len()
        }).sum()
    }
}

/// Reader shards of a [`Gate`].
const READERS: usize = 16;

/// Many fills in at once, or one sweep (let-go pass, heap read whole)
/// alone: fills count themselves in on a counter of their own thread's
/// shard (no word all fill threads write) and back out when the gate is
/// shut; whoever shuts it waits for the fills in to finish (a table:
/// microseconds).
pub(super) struct Gate {
    shut: AtomicBool,
    /// The thread that has it shut ([`me`]; 0: none): it may shut it
    /// again inside (a sweep of the ids within a sync).
    owner: std::sync::atomic::AtomicUsize,
    readers: [Padded<AtomicU32>; READERS],
    syncs: Mutex<()>,
}

pub(super) struct In<'g>(&'g AtomicU32);

impl Drop for In<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

pub(super) struct Shut<'g> {
    gate: &'g Gate,
    /// None: shut already by this thread (nothing to open).
    one: Option<std::sync::MutexGuard<'g, ()>>,
}

impl Drop for Shut<'_> {
    fn drop(&mut self) {
        if self.one.is_some() {
            self.gate.owner.store(0, Ordering::Relaxed);
            self.gate.shut.store(false, Ordering::SeqCst);
        }
    }
}

/// This thread, as a number not 0.
fn me() -> usize {
    thread_local! {
        static ME: u8 = const { 0 };
    }
    ME.with(|m| m as *const u8 as usize)
}

thread_local! {
    static READER: usize = {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        NEXT.fetch_add(1, Ordering::Relaxed) % READERS
    };
}

impl Gate {
    pub(super) fn new() -> Gate {
        Gate { shut: AtomicBool::new(false), owner: std::sync::atomic::AtomicUsize::new(0), readers: std::array::from_fn(|_| Padded(AtomicU32::new(0))), syncs: Mutex::new(()) }
    }

    /// In, unless a sync has shut the gate.
    pub(super) fn enter(&self) -> Option<In<'_>> {
        let r = &self.readers[READER.with(|r| *r)].0;
        // (Dekker: the count before the look at `shut`; `shut` before the
        // sync's look at the counts.)
        r.fetch_add(1, Ordering::SeqCst);
        if self.shut.load(Ordering::SeqCst) {
            r.fetch_sub(1, Ordering::Release);
            return None;
        }
        Some(In(r))
    }

    /// Shut until the guard goes; the fills in have finished when it
    /// returns. (Taken before the heap's locks, as every sync does.)
    pub(super) fn shut(&self) -> Shut<'_> {
        if self.owner.load(Ordering::Relaxed) == me() {
            return Shut { gate: self, one: None };
        }
        let one = self.syncs.lock().unwrap_or_else(|e| e.into_inner());
        self.shut_with(one)
    }

    /// [`Gate::shut`] unless another sync has it shut.
    pub(super) fn try_shut(&self) -> Option<Shut<'_>> {
        if self.owner.load(Ordering::Relaxed) == me() {
            return Some(Shut { gate: self, one: None });
        }
        let one = self.syncs.try_lock().ok()?;
        Some(self.shut_with(one))
    }

    fn shut_with<'g>(&'g self, one: std::sync::MutexGuard<'g, ()>) -> Shut<'g> {
        self.owner.store(me(), Ordering::Relaxed);
        self.shut.store(true, Ordering::SeqCst);
        for r in &self.readers {
            let mut spins = 0u32;
            while r.0.load(Ordering::SeqCst) != 0 {
                spins += 1;
                if spins < 64 {
                    std::hint::spin_loop();
                } else {
                    std::thread::yield_now();
                }
            }
        }
        Shut { gate: self, one: Some(one) }
    }
}

/// Texture views made by fills, one at a time (the sync makes them on one
/// thread too; looked up and shown again they are by many, as the lane's
/// recording does).
static MAKE: Mutex<()> = Mutex::new(());

thread_local! {
    /// A fill's records and views, kept for the next.
    static SCRATCH: std::cell::RefCell<(Vec<(u32, [u32; 3])>, Vec<[u32; 3]>, Vec<Option<crate::descriptor::View>>, Vec<Put>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new())) };
    /// [`VkHeap::make_in`] found no id free.
    pub(super) static NO_ID: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Fills left to the sync: the gate shut (a sweep of the ids, the let-go
/// pass, a heap read whole), a page a sync reads.
pub(crate) static LEFT: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What a fill did: slots read and changed, or left to the sync.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Filled {
    pub read: u32,
    pub changed: u32,
}

impl VkHeap {
    /// Captures slots `first..end`, a table the title has just filled whole,
    /// on this thread; `None` when it is left to the sync (marked, as
    /// before): a sampler heap, no table of slot indices, a heap not read
    /// whole yet, or a sync under way. (A heap not marked finds the table's
    /// pages written at its next sync, and their slots as captured.)
    pub(crate) fn fill(&self, gpu: &super::Gpu, first: u32, end: u32) -> Option<Filled> {
        let end = end.min(self.count);
        if self.samplers || first >= end || self.fresh.load(Ordering::Relaxed) {
            return None;
        }
        let x = self.index.as_ref()?;
        let Some(_in) = self.gate.enter() else {
            LEFT[0].fetch_add(1, Ordering::Relaxed);
            super::super::timing::counted("table fill: a sync under way", 0);
            return None;
        };
        // Pages a sync is reading ([`VkHeap::claim`]): left to the next
        // sync, as their marks tell it.
        if (first / PAGE..=(end - 1) / PAGE).any(|p| self.claims[p as usize].load(Ordering::Acquire) != 0) {
            LEFT[1].fetch_add(1, Ordering::Relaxed);
            super::super::timing::counted("table fill: a sync reads its page", 0);
            return None;
        }
        let pages: Vec<std::sync::MutexGuard<'_, ()>> = (first / PAGE..=(end - 1) / PAGE).map(|p| self.pages[p as usize].lock().unwrap_or_else(|e| e.into_inner())).collect();
        // (Again under the locks: a sync claims a page, then takes its lock.)
        if (first / PAGE..=(end - 1) / PAGE).any(|p| self.claims[p as usize].load(Ordering::Acquire) != 0) {
            LEFT[1].fetch_add(1, Ordering::Relaxed);
            return None;
        }
        // Read now: their marks cleared first (a write after this marks its
        // slot again, for the sync).
        if self.marked {
            xl_nt::marks::unmark(self.start, first, end);
        }
        let raw = &self.raw;
        let mut out = Filled::default();
        let mut release: Vec<Arc<Image>> = Vec::new();
        SCRATCH.with_borrow_mut(|(at, records, views, puts)| {
            at.clear();
            for i in first..end {
                out.read += 1;
                let p = self.start + u64::from(i) * self.step;
                // SAFETY: the heap's memory (committed while the heap lives).
                let words = unsafe { (p as *const [u32; 3]).read_unaligned() };
                // SAFETY: slot `i` is below the count, its page locked, the
                // gate open (no sync); its let-go word is in that page.
                let (shadow, gone) = unsafe { (&mut *raw.shadow.add(i as usize), &mut *raw.gone.add(i as usize / 64)) };
                let bit = 1u64 << (i % 64);
                if *shadow == words && *gone & bit == 0 {
                    continue;
                }
                *gone &= !bit;
                *shadow = words;
                at.push((i, words));
            }
            if at.is_empty() {
                return;
            }
            records.clear();
            records.extend(at.iter().map(|&(_, w)| w));
            #[cfg(not(windows))]
            crate::descriptor::views_of(records, views);
            #[cfg(windows)]
            {
                views.clear();
                views.extend(records.iter().map(|&w| crate::descriptor::view_of(w)));
            }
            let epoch = super::SYNCS.load(Ordering::Relaxed);
            let spaced = crate::vk_memory::space().is_some();
            let tag = (x.serial, x.sweeps.load(Ordering::Relaxed) >> 32, spaced);
            let mut ahead = None;
            // The descriptors made: charged once a table (a shared count).
            let mut got = (0, 0);
            // What each slot gets, found first (locks and reference counts
            // taken), then put all at once, then the images held: the index
            // and strides tables are write-combined memory, which an atomic
            // operation between their writes waits to drain
            // ([`super::puts_later`]).
            puts.clear();
            for (&(i, words), view) in at.iter().zip(views.iter()) {
                out.changed += 1;
                let put = match view {
                    None => Some(Put { slot: i, id: NULL_SLOT, sets: 0, stride: (0, 0), hold: Hold::Set(None) }),
                    Some(v) => self.fill_slot(gpu, i, words, v, (epoch, spaced, tag), &mut ahead, &mut got),
                };
                match put {
                    Some(p) => puts.push(p),
                    None => {
                        // No id free: left to the sync, which sweeps first.
                        *shadow_of(raw, i) = [u32::MAX; 3];
                        xl_nt::marks::mark_range(self.start + u64::from(i) * self.step, 32);
                    }
                }
            }
            for p in puts.iter() {
                self.put_stride_word(p.slot, p.stride);
                x.put(p.slot, p.id);
            }
            if got.1 > 0 {
                super::super::timing::part_add(super::super::timing::Part::GetDescriptor, std::time::Duration::from_nanos(got.0), got.1);
            }
            for p in puts.drain(..) {
                // SAFETY: as above.
                let (held, shown) = unsafe { (&mut *raw.held.add(p.slot as usize), &mut *raw.shown.add(p.slot as usize)) };
                *shown = p.sets;
                if let Hold::Set(image) = p.hold
                    && (held.is_some() || image.is_some())
                {
                    release.extend(super::swap_held(held, image));
                }
            }
        });
        drop(pages);
        drop(_in);
        drop(release);
        Some(out)
    }

    /// What the slot `i` of a fill whose record names `v` gets: what was
    /// made of the record (made now if need be). None if no id was free.
    #[allow(clippy::too_many_arguments)]
    fn fill_slot(&self, gpu: &super::Gpu, i: u32, words: [u32; 3], v: &crate::descriptor::View, (epoch, spaced, tag): (u64, bool, Tag), ahead: &mut Option<super::super::ahead::Fills>, got: &mut (u64, u64)) -> Option<Put> {
        // SAFETY: slot `i` is the caller's (its page locked, the gate open).
        let held = unsafe { &*self.raw.held.add(i as usize) };
        let put = |id: u32, sets: u16, stride: (u32, u64), hold: Hold| Some(Put { slot: i, id, sets, stride, hold });
        // A writable buffer view tells the card copies each time (as
        // `write_to`).
        if super::super::cache::on()
            && let Some(b) = super::buffer_view(v)
            && b.unordered
        {
            super::super::cache::unordered_seen(b.address, b.bytes);
            if b.counter != 0 {
                super::super::cache::unordered_seen(b.counter, 4);
            }
        }
        let key = super::Made::key(words);
        // Seen by this thread in this sync interval: no lock, no shared
        // count touched when the slot holds its image already.
        let front = FRONT.with_borrow_mut(|f| {
            let e = f.get(key, tag)?;
            match &e.image {
                None => put(e.id, e.sets, e.stride, Hold::Set(None)),
                Some(_) if e.checked != epoch => None,
                Some(w) if held.as_ref().is_some_and(|h| std::ptr::eq(Arc::as_ptr(h), w.as_ptr())) => put(e.id, e.sets, e.stride, Hold::Keep),
                Some(w) => put(e.id, e.sets, e.stride, Hold::Set(Some(w.upgrade()?))),
            }
        });
        if front.is_some() {
            return front;
        }
        let remember = |id: u32, sets: u16, stride: (u32, u64), image: Option<Weak<Image>>| {
            FRONT.with_borrow_mut(|f| f.put(tag, Front1 { key, id, sets, stride, image, checked: epoch }));
        };
        let constant = super::constant_record(words);
        let shard = self.fills.shard(constant, key);
        // What was made before, its image to be checked if not in this
        // sync interval.
        let check = {
            let mut s = shard.lock().unwrap_or_else(|e| e.into_inner());
            match s.get(key, spaced) {
                None => None,
                Some(e) => match &e.image {
                    None => {
                        remember(e.id, e.sets, e.stride, None);
                        return put(e.id, e.sets, e.stride, Hold::Set(None));
                    }
                    Some((w, unordered)) => {
                        if e.checked == epoch {
                            if held.as_ref().is_some_and(|h| std::ptr::eq(Arc::as_ptr(h), w.as_ptr())) {
                                remember(e.id, e.sets, e.stride, Some(w.clone()));
                                return put(e.id, e.sets, e.stride, Hold::Keep);
                            }
                            if let Some(image) = w.upgrade() {
                                remember(e.id, e.sets, e.stride, Some(w.clone()));
                                return put(e.id, e.sets, e.stride, Hold::Set(Some(image)));
                            }
                            None
                        } else {
                            Some((w.clone(), *unordered, e.id, e.sets, e.stride))
                        }
                    }
                },
            }
        };
        let texture = !matches!(v, crate::descriptor::View::Constant(..)) && super::buffer_view(v).is_none();
        if texture && ahead.is_none() {
            *ahead = Some(super::super::ahead::fills());
        }
        // Made before: its image looked up and shown, unless it went or
        // another image stands for the view now (then made anew).
        if let Some((w, unordered, id, sets, stride)) = check {
            let image = w.upgrade().filter(|im| super::super::record::texture_image(gpu, v).is_none_or(|(now, _, _)| Arc::ptr_eq(&now, im)));
            if let Some(image) = image {
                super::super::images::shown(gpu, &image, unordered);
                if let Some(e) = shard.lock().unwrap_or_else(|e| e.into_inner()).now.get_mut(&key)
                    && e.id == id
                {
                    e.checked = epoch;
                }
                remember(id, sets, stride, Some(w));
                return put(id, sets, stride, Hold::Set(Some(image)));
            }
            super::super::timing::counted("table fills: made again, image gone", 0);
        }
        let _one = texture.then(|| MAKE.lock().unwrap_or_else(|e| e.into_inner()));
        NO_ID.set(false);
        let (mut f, image, keep) = self.make_in(gpu, Some(v), got, true);
        if NO_ID.replace(false) {
            return None;
        }
        f.checked = epoch;
        if keep {
            let mut s = shard.lock().unwrap_or_else(|e| e.into_inner());
            if s.spaced == spaced {
                // (Another fill's, made meanwhile, is as good.)
                if s.now.get(&key).is_none_or(|e| e.id != f.id) {
                    s.insert(key, Entry::of(&f));
                }
            }
        }
        if keep {
            remember(f.id, f.sets, f.stride, f.image.as_ref().map(|(w, _)| w.clone()));
        }
        put(f.id, f.sets, f.stride, Hold::Set(image))
    }
}

/// What a slot of a fill gets.
pub(super) struct Put {
    slot: u32,
    id: u32,
    sets: u16,
    stride: (u32, u64),
    hold: Hold,
}

/// The image a slot of a fill holds: the one it holds, or this.
pub(super) enum Hold {
    Keep,
    Set(Option<Arc<Image>>),
}

/// Slot `i`'s shadow.
fn shadow_of(raw: &super::Raw, i: u32) -> &mut [u32; 3] {
    // SAFETY: the caller's slot: below the count, its page locked, the
    // gate open.
    unsafe { &mut *raw.shadow.add(i as usize) }
}

impl VkHeap {
    /// The pages of `ranges` are a sync's until [`VkHeap::unclaim`]: fills
    /// leave tables in them to the next sync. A fill holding a page's lock
    /// as it is claimed is waited for (its table is done then); one that
    /// takes the lock after sees the claim.
    pub(super) fn claim(&self, ranges: &[(u32, u32)], claimed: &mut Vec<u32>) {
        for &(a, b) in ranges {
            let b = b.min(self.count);
            if a >= b {
                continue;
            }
            for p in a / PAGE..=(b - 1) / PAGE {
                if let Some(c) = self.claims.get(p as usize)
                    && c.swap(1, Ordering::SeqCst) == 0
                {
                    claimed.push(p);
                    drop(self.pages[p as usize].lock().unwrap_or_else(|e| e.into_inner()));
                }
            }
        }
    }

    /// The sync is done with the pages it claimed.
    pub(super) fn unclaim(&self, claimed: &[u32]) {
        for &p in claimed {
            self.claims[p as usize].store(0, Ordering::Release);
        }
    }
}

/// What a thread's [`Front`] entries hold for: the table of slot indices
/// (its serial), its sweeps (a sweep may free an id the cache let go of)
/// and whether the title's memory was on the device.
type Tag = (u64, u64, bool);

/// Entries of a thread's [`Front`].
const FRONT_ENTRIES: usize = 4096;

/// What a thread last found in the [`Cache`] for a record: read again with
/// no lock (most slots of a frame are a few records again and again, and
/// threads filling at once met at the hot records' shards).
struct Front1 {
    key: u64,
    id: u32,
    sets: u16,
    stride: (u32, u64),
    image: Option<Weak<Image>>,
    /// The sync interval its image was checked in.
    checked: u64,
}

#[derive(Default)]
struct Front {
    tag: Option<Tag>,
    entries: Vec<Option<Front1>>,
}

impl Front {
    fn at(key: u64) -> usize {
        (key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 52) as usize % FRONT_ENTRIES
    }

    fn get(&mut self, key: u64, tag: Tag) -> Option<&Front1> {
        if self.tag != Some(tag) {
            return None;
        }
        self.entries.get(Self::at(key))?.as_ref().filter(|e| e.key == key)
    }

    fn put(&mut self, tag: Tag, e: Front1) {
        if self.tag != Some(tag) {
            self.entries.clear();
            self.entries.resize_with(FRONT_ENTRIES, || None);
            self.tag = Some(tag);
        }
        let at = Self::at(e.key);
        self.entries[at] = Some(e);
    }
}

thread_local! {
    static FRONT: std::cell::RefCell<Front> = std::cell::RefCell::new(Front::default());
}
