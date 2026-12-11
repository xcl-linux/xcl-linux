//! Decoded BCPack results kept across runs (`XEL_BCPACK_STORE=1`, off by
//! default), after LarpCity `crates/larp-hle/src/modules/dstorage/store.rs`
//! (larpcity/larp, GPL-3.0-or-later): a BCPack request (with or without
//! zlib in front) whose result is in the store is a read and a copy, with
//! no inflate and no BCPack decode.
//!
//! Keyed by content, not by file: an entry's key is the BLAKE3 of the
//! store's identity (its format, the BCPack decoder's source and built-in
//! tables), the request's decoding options, its intermediate and
//! destination sizes, and the compressed source bytes themselves. The same
//! bytes decode the same wherever they come from; a changed package or a
//! changed decoder only misses.
//!
//! One file per entry, `<dir>/<2 hex>/<64 hex>`: a magic, the key, the
//! decoded length and the BLAKE3 of the decoded bytes, then the bytes. A
//! hit checks all four before it is served; one that fails (a torn or
//! damaged file) is deleted, counted, and decoded again. Files are written
//! by one thread (at most [`QUEUE_BYTES`] waiting; more are not stored) to
//! a temporary name and renamed, so a killed run leaves no half entry.
//!
//! The store holds at most `XEL_BCPACK_STORE_GB` (32) of files: a new
//! entry that would pass it first deletes the entries used longest ago (a
//! hit marks its file's modification time). The files are listed at the
//! start, on the writer's thread.
//!
//! Its folder: `bcpack` beside the shader cache, or `XEL_BCPACK_STORE_DIR`.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock};
#[cfg(test)]
use std::time::Duration;
use std::time::SystemTime;

const MAGIC: &[u8; 8] = b"XELBCP01";
/// Magic, key, decoded length, decoded bytes' BLAKE3.
pub(crate) const HEAD: usize = 8 + 32 + 8 + 32;
/// Decoded bytes waiting for the writer, at most.
const QUEUE_BYTES: u64 = 256 << 20;
const DEFAULT_CAP_GB: u64 = 32;

pub(crate) type Key = [u8; 32];

/// What decides an entry's bytes besides the request: the store's format,
/// the decoder and its tables.
fn identity() -> &'static [u8; 32] {
    static ID: OnceLock<[u8; 32]> = OnceLock::new();
    ID.get_or_init(|| {
        let mut h = blake3::Hasher::new();
        h.update(MAGIC);
        h.update(include_bytes!("../../../xl-formats/src/bcpack.rs"));
        h.update(include_bytes!("../../../xl-formats/src/bcpack-tables.bin"));
        *h.finalize().as_bytes()
    })
}

/// The key of a request's result: its decoding options (`options`, zlib
/// and BCPack bits only), sizes and compressed `source`.
pub(crate) fn key(options: u64, intermediate_size: u32, destination_size: u32, source: &[u8]) -> Key {
    let mut h = blake3::Hasher::new();
    h.update(identity());
    h.update(&options.to_le_bytes());
    h.update(&intermediate_size.to_le_bytes());
    h.update(&destination_size.to_le_bytes());
    h.update(&(source.len() as u64).to_le_bytes());
    h.update(source);
    *h.finalize().as_bytes()
}

/// Counts since the start: hits, hit bytes, misses, entries that failed
/// their check, stored, stored bytes, not stored (queue full or too
/// large), deleted for room.
pub(crate) static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
pub(crate) const HITS: usize = 0;
const HIT_BYTES: usize = 1;
const MISSES: usize = 2;
pub(crate) const BAD: usize = 3;
const STORED: usize = 4;
const STORED_BYTES: usize = 5;
const DROPPED: usize = 6;
const EVICTED: usize = 7;

/// The entries on disk by age (for room) and their sizes.
#[derive(Default)]
struct Index {
    by_age: BTreeMap<(SystemTime, Key), u64>,
    age: HashMap<Key, SystemTime>,
    total: u64,
    /// Listed at the start (until then a write does not know the total).
    listed: bool,
}

impl Index {
    fn insert(&mut self, key: Key, when: SystemTime, size: u64) {
        self.remove(&key);
        self.by_age.insert((when, key), size);
        self.age.insert(key, when);
        self.total += size;
    }

    fn remove(&mut self, key: &Key) -> Option<u64> {
        let when = self.age.remove(key)?;
        let size = self.by_age.remove(&(when, *key)).unwrap_or(0);
        self.total -= size;
        Some(size)
    }

    fn touch(&mut self, key: &Key, when: SystemTime) {
        if let Some(size) = self.remove(key) {
            self.insert(*key, when, size);
        }
    }
}

pub(crate) struct Store {
    dir: PathBuf,
    cap: u64,
    index: Mutex<Index>,
    queue: Mutex<(VecDeque<(Key, Vec<u8>)>, u64)>,
    wake: Condvar,
    /// Writes done (tests wait for them).
    pub(crate) written: AtomicU64,
}

fn hex(key: &Key) -> String {
    key.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(name: &str) -> Option<Key> {
    if name.len() != 64 {
        return None;
    }
    let mut k = [0u8; 32];
    for (i, b) in k.iter_mut().enumerate() {
        *b = u8::from_str_radix(name.get(2 * i..2 * i + 2)?, 16).ok()?;
    }
    Some(k)
}

impl Store {
    /// A store in `dir` of at most `cap` bytes; its writer thread lists
    /// the files there first.
    pub(crate) fn open(dir: PathBuf, cap: u64) -> &'static Store {
        let store: &'static Store = Box::leak(Box::new(Store {
            dir,
            cap,
            index: Mutex::new(Index::default()),
            queue: Mutex::new((VecDeque::new(), 0)),
            wake: Condvar::new(),
            written: AtomicU64::new(0),
        }));
        let _ = std::fs::create_dir_all(&store.dir);
        std::thread::Builder::new()
            .name("xel-bcpack-store".into())
            .spawn(move || store.write_loop())
            .expect("the BCPack store's thread");
        store
    }

    pub(crate) fn path(&self, key: &Key) -> PathBuf {
        let h = hex(key);
        self.dir.join(&h[..2]).join(h)
    }

    /// The decoded bytes of `key`, `len` of them, if stored and whole.
    pub(crate) fn get(&self, key: &Key, len: usize) -> Option<Vec<u8>> {
        let path = self.path(key);
        let Ok(bytes) = std::fs::read(&path) else {
            COUNTS[MISSES].fetch_add(1, Relaxed);
            return None;
        };
        let whole = bytes.len() >= HEAD
            && &bytes[..8] == MAGIC
            && bytes[8..40] == key[..]
            && u64::from_le_bytes(bytes[40..48].try_into().expect("8 bytes")) == (bytes.len() - HEAD) as u64
            && blake3::hash(&bytes[HEAD..]).as_bytes()[..] == bytes[48..80];
        if whole && bytes.len() != HEAD + len {
            // Sound, of another length than asked for: not this result.
            COUNTS[MISSES].fetch_add(1, Relaxed);
            return None;
        }
        if !whole {
            COUNTS[BAD].fetch_add(1, Relaxed);
            tracing::warn!(path = %path.display(), "dstorage: a stored BCPack result failed its check: deleted, decoded again");
            let _ = std::fs::remove_file(&path);
            self.index.lock().unwrap_or_else(|e| e.into_inner()).remove(key);
            return None;
        }
        COUNTS[HITS].fetch_add(1, Relaxed);
        COUNTS[HIT_BYTES].fetch_add(len as u64, Relaxed);
        // Used now: the last to go for room.
        let now = SystemTime::now();
        if let Ok(f) = std::fs::File::options().write(true).open(&path) {
            let _ = f.set_modified(now);
        }
        self.index.lock().unwrap_or_else(|e| e.into_inner()).touch(key, now);
        let mut bytes = bytes;
        bytes.drain(..HEAD);
        Some(bytes)
    }

    /// Stores `decoded` as `key`'s result (by the writer thread, later);
    /// not if too much waits already.
    pub(crate) fn put(&self, key: Key, decoded: Vec<u8>) {
        let n = decoded.len() as u64;
        let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        if q.1 + n > QUEUE_BYTES || n + HEAD as u64 > self.cap {
            COUNTS[DROPPED].fetch_add(1, Relaxed);
            return;
        }
        q.1 += n;
        q.0.push_back((key, decoded));
        self.wake.notify_one();
    }

    fn write_loop(&self) {
        self.list();
        let mut serial = 0u64;
        loop {
            let (key, bytes) = {
                let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(e) = q.0.pop_front() {
                        q.1 -= e.1.len() as u64;
                        break e;
                    }
                    q = self.wake.wait(q).unwrap_or_else(|e| e.into_inner());
                }
            };
            serial += 1;
            self.write(&key, &bytes, serial);
            self.written.fetch_add(1, Relaxed);
        }
    }

    /// Lists the entries on disk (and deletes temporary files a killed
    /// run left).
    fn list(&self) {
        let mut found = Vec::new();
        for sub in std::fs::read_dir(&self.dir).into_iter().flatten().flatten() {
            for f in std::fs::read_dir(sub.path()).into_iter().flatten().flatten() {
                let name = f.file_name().to_string_lossy().into_owned();
                let Ok(meta) = f.metadata() else { continue };
                match unhex(&name) {
                    Some(key) => found.push((key, meta.modified().unwrap_or(SystemTime::UNIX_EPOCH), meta.len())),
                    None if name.contains(".tmp") => {
                        let _ = std::fs::remove_file(f.path());
                    }
                    None => {}
                }
            }
        }
        let mut index = self.index.lock().unwrap_or_else(|e| e.into_inner());
        for (key, when, size) in found {
            // (A hit or a write since the start is newer.)
            if !index.age.contains_key(&key) {
                index.insert(key, when, size);
            }
        }
        index.listed = true;
        let entries = index.age.len();
        let total = index.total;
        drop(index);
        tracing::info!(dir = %self.dir.display(), entries, mb = total >> 20, cap_mb = self.cap >> 20, "dstorage: BCPack store");
        self.make_room(0);
    }

    /// Deletes the entries used longest ago until `more` bytes fit.
    fn make_room(&self, more: u64) {
        loop {
            let old = {
                let mut index = self.index.lock().unwrap_or_else(|e| e.into_inner());
                if index.total + more <= self.cap {
                    return;
                }
                let Some((&(_, key), _)) = index.by_age.iter().next() else { return };
                index.remove(&key);
                key
            };
            let _ = std::fs::remove_file(self.path(&old));
            COUNTS[EVICTED].fetch_add(1, Relaxed);
        }
    }

    fn write(&self, key: &Key, bytes: &[u8], serial: u64) {
        let path = self.path(key);
        if path.exists() {
            return;
        }
        let size = (HEAD + bytes.len()) as u64;
        self.make_room(size);
        let mut head = Vec::with_capacity(HEAD);
        head.extend_from_slice(MAGIC);
        head.extend_from_slice(key);
        head.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        head.extend_from_slice(blake3::hash(bytes).as_bytes());
        let Some(parent) = path.parent() else { return };
        let _ = std::fs::create_dir_all(parent);
        let tmp = parent.join(format!("{}.tmp{}-{serial}", hex(key), std::process::id()));
        let done = (|| {
            use std::io::Write;
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(&head)?;
            f.write_all(bytes)?;
            drop(f);
            std::fs::rename(&tmp, &path)
        })();
        match done {
            Ok(()) => {
                self.index.lock().unwrap_or_else(|e| e.into_inner()).insert(*key, SystemTime::now(), size);
                COUNTS[STORED].fetch_add(1, Relaxed);
                COUNTS[STORED_BYTES].fetch_add(bytes.len() as u64, Relaxed);
            }
            Err(e) => {
                let _ = std::fs::remove_file(&tmp);
                COUNTS[DROPPED].fetch_add(1, Relaxed);
                tracing::debug!(error = %e, "dstorage: a BCPack result not stored");
            }
        }
    }

    /// Waits until `n` writes are done (tests).
    #[cfg(test)]
    pub(crate) fn wait_written(&self, n: u64) {
        let end = std::time::Instant::now() + Duration::from_secs(10);
        while self.written.load(Relaxed) < n {
            assert!(std::time::Instant::now() < end, "not written in 10 s");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Waits until `key` is on disk (tests).
    #[cfg(test)]
    pub(crate) fn wait_stored(&self, key: &Key) {
        let end = std::time::Instant::now() + Duration::from_secs(10);
        while !self.path(key).exists() {
            assert!(std::time::Instant::now() < end, "not stored in 10 s");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Bytes of the entries on disk.
    #[cfg(test)]
    fn total(&self) -> u64 {
        self.index.lock().unwrap_or_else(|e| e.into_inner()).total
    }
}

static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Keeps the store in `dir` (`XEL_BCPACK_STORE_DIR` comes first): call
/// before the title runs.
pub fn use_dir(dir: PathBuf) {
    let _ = DIR.set(dir);
}

/// `XEL_BCPACK_STORE=1`: the store, opened at first use.
pub(crate) fn store() -> Option<&'static Store> {
    #[cfg(test)]
    if let Some(s) = TEST_STORE.get() {
        return Some(s);
    }
    static STORE: OnceLock<Option<&'static Store>> = OnceLock::new();
    *STORE.get_or_init(|| {
        if std::env::var("XEL_BCPACK_STORE").map_or(true, |v| v.trim() != "1") {
            return None;
        }
        let dir = std::env::var_os("XEL_BCPACK_STORE_DIR").map(PathBuf::from).or_else(|| DIR.get().cloned())?;
        let cap = std::env::var("XEL_BCPACK_STORE_GB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(DEFAULT_CAP_GB) << 30;
        eprintln!("xel-linux: XEL_BCPACK_STORE=1: decoded BCPack results kept in {} (at most {} GiB)", dir.display(), cap >> 30);
        Some(Store::open(dir, cap))
    })
}

/// A store for the tests of the module that uses it, in a folder of its own.
#[cfg(test)]
static TEST_STORE: OnceLock<&'static Store> = OnceLock::new();

#[cfg(test)]
pub(crate) fn for_test() -> &'static Store {
    TEST_STORE.get_or_init(|| Store::open(tempfile::tempdir().expect("a folder").keep(), 1 << 30))
}

/// The counts since the last call, for the streaming line: hits, hit MB,
/// misses, bad, stored, stored MB, not stored, deleted for room.
pub(crate) fn counts_since() -> [u64; 8] {
    static LAST: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
    std::array::from_fn(|k| {
        let now = COUNTS[k].load(Relaxed);
        now - LAST[k].swap(now, Relaxed)
    })
}


#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(n: usize, seed: u8) -> Vec<u8> {
        (0..n).map(|i| (i as u8).wrapping_mul(31).wrapping_add(seed)).collect()
    }

    #[test]
    fn a_stored_result_is_served_and_others_miss() {
        let dir = tempfile::tempdir().unwrap();
        let s = Store::open(dir.path().to_path_buf(), 1 << 30);
        let k = key(8, 0, 4096, b"source");
        assert_eq!(s.get(&k, 4096), None, "a miss");
        s.put(k, bytes(4096, 1));
        s.wait_written(1);
        assert_eq!(s.get(&k, 4096), Some(bytes(4096, 1)), "a hit");
        // Another length, other options, other source bytes: not this entry
        // (and the entry kept).
        assert_eq!(s.get(&k, 4095), None);
        assert!(s.path(&k).exists());
        assert_ne!(key(8, 0, 4096, b"source"), key(10, 0, 4096, b"source"));
        assert_ne!(key(8, 0, 4096, b"source"), key(8, 0, 4096, b"sourcf"));
        assert_ne!(key(8, 0, 4096, b"source"), key(8, 1, 4096, b"source"));
        // Opened again (another run): served from disk.
        let again = Store::open(dir.path().to_path_buf(), 1 << 30);
        assert_eq!(again.get(&k, 4096), Some(bytes(4096, 1)));
    }

    #[test]
    fn a_damaged_entry_is_found_and_deleted() {
        let dir = tempfile::tempdir().unwrap();
        let s = Store::open(dir.path().to_path_buf(), 1 << 30);
        let (a, b, c) = (key(8, 0, 64, b"a"), key(8, 0, 64, b"b"), key(8, 0, 64, b"c"));
        s.put(a, bytes(64, 1));
        s.put(b, bytes(64, 2));
        s.put(c, bytes(64, 3));
        s.wait_written(3);
        let bad = COUNTS[BAD].load(Relaxed);
        // A flipped byte in the decoded bytes.
        let mut f = std::fs::read(s.path(&a)).unwrap();
        f[HEAD + 5] ^= 1;
        std::fs::write(s.path(&a), f).unwrap();
        assert_eq!(s.get(&a, 64), None);
        assert!(!s.path(&a).exists(), "deleted");
        // Torn (a run killed while writing a file in place).
        let f = std::fs::read(s.path(&b)).unwrap();
        std::fs::write(s.path(&b), &f[..f.len() - 1]).unwrap();
        assert_eq!(s.get(&b, 64), None);
        // Another entry's file under this one's name.
        std::fs::copy(s.path(&c), s.path(&b)).unwrap();
        assert_eq!(s.get(&b, 64), None);
        assert!(COUNTS[BAD].load(Relaxed) >= bad + 3);
        assert_eq!(s.get(&c, 64), Some(bytes(64, 3)), "the others served");
    }

    #[test]
    fn the_cap_is_kept_by_deleting_the_least_used() {
        let dir = tempfile::tempdir().unwrap();
        let entry = (HEAD + 1000) as u64;
        let s = Store::open(dir.path().to_path_buf(), 3 * entry);
        let keys: Vec<Key> = (0..5u8).map(|i| key(8, 0, 1000, &[i])).collect();
        for (n, k) in keys[..3].iter().enumerate() {
            s.put(*k, bytes(1000, n as u8));
            s.wait_written(n as u64 + 1);
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(s.total(), 3 * entry);
        // The first used again: the second is now the least used.
        assert!(s.get(&keys[0], 1000).is_some());
        s.put(keys[3], bytes(1000, 3));
        s.wait_written(4);
        assert!(s.total() <= 3 * entry);
        assert!(!s.path(&keys[1]).exists(), "the least used went");
        assert!(s.path(&keys[0]).exists() && s.path(&keys[2]).exists() && s.path(&keys[3]).exists());
        // Too large for the store at all: not stored. (3000 bytes and the
        // head fit in the cap of three entries: queued, and written after
        // the check, behind the next store's listing, whose trim never
        // saw it.)
        s.put(keys[4], bytes(4000, 4));
        assert!(!s.path(&keys[4]).exists());
        // Opened again with a smaller cap: trimmed at the start.
        let small = Store::open(dir.path().to_path_buf(), entry);
        // (The index lets go of an entry before its file is deleted.)
        let on_disk = || -> u64 { keys.iter().filter_map(|k| std::fs::metadata(small.path(k)).ok()).map(|m| m.len()).sum() };
        let end = std::time::Instant::now() + Duration::from_secs(10);
        while !small.index.lock().unwrap().listed || small.total() > entry || on_disk() > entry {
            assert!(std::time::Instant::now() < end, "trimmed to {} in 10 s", on_disk());
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}
