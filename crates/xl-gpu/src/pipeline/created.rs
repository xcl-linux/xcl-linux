//! Every pipeline the title creates, kept on disk with the containers of its
//! shaders, so that the next start makes the Vulkan pipeline of each before
//! the title creates it, or draws with it (Vulkan backend).
//!
//! The title creates its whole set while it loads, the same in every run:
//! some 60,000 before its menu and some 23,500 after the start is pressed,
//! about 23 s before the world's first frame, then tens in play. It never
//! says which a place in the world draws with: every permutation is
//! created and what is needed is bound. `pipeline::used` remembers only
//! the ~12,000 earlier runs drew with, so a new area compiled its pipelines
//! during play (draws left out meanwhile, or waiting: `wait`).
//!
//! After LarpCity (GPL-3.0, `larp-gpu/src/pipeline/created.rs`), which
//! records each creation with its shaders' containers, replays the list at
//! the next start and makes them on worker threads while the menu shows.
//! What differs here:
//!
//! - **One file**, `created-pipelines.bin` beside the shader cache: a tag,
//!   then entries, each a kind byte and a length: `S` a shader container
//!   (its stage and whole BLAKE3, then its bytes), `P` a creation (below,
//!   behind a check of its own). A container is written before the first
//!   creation naming it; one writer thread appends, so a kill cuts at most
//!   the last entry, and the next run writes over a cut entry.
//! - **A creation** is its key across runs (`used::key`), its shaders by
//!   stage and whole hash, the description it came from as the title gave
//!   it (the `D3D12_GRAPHICS_PIPELINE_STATE_DESC` bytes `Fixed::from_pc`
//!   reads, with the declared target formats; or the console's render
//!   state; nothing for compute) and its input layout. Replayed, the state
//!   goes through the same reading as the title's call, and a record whose
//!   key then differs (the reading changed) is passed over.
//! - **Targets.** A Vulkan graphics pipeline needs its target formats. The
//!   descriptions declare them; console (0x1c8) pipelines do not, and get
//!   those `used` saw them drawn with in earlier runs, or are not made.
//! - **Memory.** A pipeline earlier runs drew with is kept until the title
//!   creates it ([`take`]), as `used`'s are. Every other one is made and let
//!   go: what stays is the driver's on-disk cache (and our SPIR-V cache), so
//!   its first draw in play takes a cache hit, not a compile. LarpCity
//!   kept every pipeline resident at first and reached 65 GiB. Shaders
//!   are translated for the build and not kept (unless the run has the
//!   translation already). The containers are kept, as the title's
//!   creations keep them (it creates all of them while it loads). Measured
//!   on a file of the title's size (`the_title_s_record_at_its_size`):
//!   84,000 creations and 42,000 containers of 12 KiB are 521 MB on disk,
//!   26 MB of it records; scanned in about 0.1 s (from the page cache),
//!   37 MB held while they are made.
//! - **Input is not held.** LarpCity holds the title's input until all are
//!   made; here the progress is in the window's title and the log, and
//!   draws wait for their pipeline while the title loads (`wait`).
//!
//! `XEL_VK_WARM=0`: nothing is made at startup (the record is still kept).
//! `XEL_VK_WARM_THREADS=<n>`: the threads making them (half the cores, 2
//! to 8; below normal priority).

use std::collections::{HashMap, HashSet};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use xl_vk::ash::vk;

use super::{Pipeline, Shader, used};
use crate::vk::pipes::{Fixed, Input, Pipe, Targets};

const FILE: &str = "created-pipelines.bin";
const TAG: &[u8; 8] = b"XELPSO01";
/// The stages a record names, by their number in it.
const STAGES: [&str; 8] = ["vertex", "pixel", "domain", "hull", "geometry", "compute", "amplification", "mesh"];
/// The bytes of a description kept: blend, rasterizer, depth-stencil and
/// the declared formats (`Fixed::from_pc`'s and [`declared`]'s).
const PC_FROM: usize = 128;
const PC_TO: usize = 624;
/// Within them, the input layout's pointer and what follows it up to the
/// target count: not kept (zero).
const PC_GAP: std::ops::Range<usize> = 556..584;
/// A container larger than this is not taken from the file.
const MAX_CONTAINER: usize = 64 << 20;

/// What a creation came from.
pub(crate) enum Source {
    Compute,
    /// A graphics pipeline with no description that reads.
    Plain,
    /// The `D3D12_GRAPHICS_PIPELINE_STATE_DESC` bytes (also what a stream
    /// is turned into).
    Pc(Box<[u8; 664]>),
    /// A 0x1c8 pipeline's render state.
    Console(xl_shader::native::RenderState),
}

/// A creation as recorded.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Record {
    pub key: u64,
    /// Stage number ([`STAGES`]) and whole hash of each shader.
    pub shaders: Vec<(u8, [u8; 32])>,
    pub state: State,
    pub inputs: Vec<Input>,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum State {
    Compute,
    Plain,
    /// `desc[PC_FROM..PC_TO]`.
    Pc(Vec<u8>),
    Console([u32; 20]),
}

fn console_words(s: &xl_shader::native::RenderState) -> [u32; 20] {
    let mut w = [0u32; 20];
    w[..8].copy_from_slice(&s.blend);
    w[8..12].copy_from_slice(&[s.color_control, s.target_mask, s.clip_cntl, s.mode_cntl]);
    w[12..15].copy_from_slice(&s.poly_offset);
    w[15..19].copy_from_slice(&[s.depth_control, s.stencil_control, s.stencil_ref_mask, s.stencil_ref_mask_bf]);
    w
}

fn console_state(w: &[u32; 20]) -> xl_shader::native::RenderState {
    xl_shader::native::RenderState {
        blend: w[..8].try_into().expect("8 words"),
        color_control: w[8],
        target_mask: w[9],
        clip_cntl: w[10],
        mode_cntl: w[11],
        poly_offset: [w[12], w[13], w[14]],
        depth_control: w[15],
        stencil_control: w[16],
        stencil_ref_mask: w[17],
        stencil_ref_mask_bf: w[18],
    }
}

impl State {
    fn of(source: &Source) -> State {
        match source {
            Source::Compute => State::Compute,
            Source::Plain => State::Plain,
            Source::Pc(d) => {
                let mut kept = d[PC_FROM..PC_TO].to_vec();
                kept[PC_GAP.start - PC_FROM..PC_GAP.end - PC_FROM].fill(0);
                State::Pc(kept)
            }
            Source::Console(s) => State::Console(console_words(s)),
        }
    }

    /// The whole description again (zero where not kept).
    fn desc(kept: &[u8]) -> [u8; 664] {
        let mut d = [0u8; 664];
        d[PC_FROM..PC_FROM + kept.len().min(PC_TO - PC_FROM)].copy_from_slice(&kept[..kept.len().min(PC_TO - PC_FROM)]);
        d
    }

    /// The pipeline's fixed-function state, as at its creation.
    pub(crate) fn fixed(&self) -> Option<Fixed> {
        match self {
            State::Compute | State::Plain => None,
            State::Pc(kept) => Some(Fixed::from_pc(&State::desc(kept))),
            State::Console(w) => Some(Fixed::from_console(&console_state(w))),
        }
    }

    /// The targets the description declares, if it has a description.
    pub(crate) fn declared(&self) -> Option<Targets> {
        let State::Pc(kept) = self else { return None };
        Some(declared(&State::desc(kept)))
    }
}

/// The target formats a description declares: `NumRenderTargets` at +584,
/// `RTVFormats` at +588, `DSVFormat` at +620 (the console's description is
/// 8 bytes longer before them than the PC's).
pub(crate) fn declared(d: &[u8; 664]) -> Targets {
    let u = |o: usize| u32::from_le_bytes(d[o..o + 4].try_into().expect("4 bytes"));
    let n = u(584).min(8) as usize;
    let colors = (0..n).map(|t| crate::vk::formats::vk(u(588 + 4 * t))).collect();
    let dsv = u(620);
    let depth = if dsv == 0 { vk::Format::UNDEFINED } else { crate::vk::formats::vk(dsv) };
    Targets { colors, depth, rects: false, quad: false }
}

// --- encoding ---------------------------------------------------------

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let s = self.b.get(self.at..self.at.checked_add(n)?)?;
        self.at += n;
        Some(s)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
}

fn check(body: &[u8]) -> [u8; 4] {
    blake3::hash(body).as_bytes()[..4].try_into().expect("4 bytes")
}

/// A record's entry body: the record, then its check.
pub(crate) fn encode(r: &Record) -> Vec<u8> {
    let mut b = Vec::with_capacity(96);
    b.extend_from_slice(&r.key.to_le_bytes());
    b.push(r.shaders.len() as u8);
    for (stage, full) in &r.shaders {
        b.push(*stage);
        b.extend_from_slice(full);
    }
    match &r.state {
        State::Compute => b.push(0),
        State::Plain => b.push(1),
        State::Pc(kept) => {
            b.push(2);
            b.extend_from_slice(&(kept.len() as u32).to_le_bytes());
            b.extend_from_slice(kept);
        }
        State::Console(w) => {
            b.push(3);
            for x in w {
                b.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
    b.push(r.inputs.len().min(255) as u8);
    for i in r.inputs.iter().take(255) {
        let name = &i.semantic.as_bytes()[..i.semantic.len().min(255)];
        b.push(name.len() as u8);
        b.extend_from_slice(name);
        for x in [i.index, i.format, i.slot, i.offset] {
            b.extend_from_slice(&x.to_le_bytes());
        }
        b.push(u8::from(i.instance));
    }
    let c = check(&b);
    b.extend_from_slice(&c);
    b
}

pub(crate) fn decode(body: &[u8]) -> Option<Record> {
    let (b, c) = body.split_at(body.len().checked_sub(4)?);
    if check(b) != c {
        return None;
    }
    let mut r = Reader { b, at: 0 };
    let key = r.u64()?;
    let n = r.u8()?;
    let mut shaders = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let stage = r.u8()?;
        if stage as usize >= STAGES.len() {
            return None;
        }
        shaders.push((stage, r.take(32)?.try_into().ok()?));
    }
    let state = match r.u8()? {
        0 => State::Compute,
        1 => State::Plain,
        2 => {
            let len = r.u32()? as usize;
            if len > PC_TO - PC_FROM {
                return None;
            }
            State::Pc(r.take(len)?.to_vec())
        }
        3 => {
            let mut w = [0u32; 20];
            for x in &mut w {
                *x = r.u32()?;
            }
            State::Console(w)
        }
        _ => return None,
    };
    let n = r.u8()?;
    let mut inputs = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let len = r.u8()? as usize;
        let semantic = String::from_utf8_lossy(r.take(len)?).into_owned();
        let (index, format, slot, offset) = (r.u32()?, r.u32()?, r.u32()?, r.u32()?);
        let instance = r.u8()? != 0;
        inputs.push(Input { semantic, index, format, slot, offset, instance });
    }
    (r.at == b.len()).then_some(Record { key, shaders, state, inputs })
}

/// A container's entry body: stage, whole hash, bytes.
fn shader_body(stage: u8, full: &[u8; 32], container: &[u8]) -> Vec<u8> {
    let mut b = Vec::with_capacity(33 + container.len());
    b.push(stage);
    b.extend_from_slice(full);
    b.extend_from_slice(container);
    b
}

fn entry(kind: u8, body: &[u8]) -> Vec<u8> {
    let mut e = Vec::with_capacity(5 + body.len());
    e.push(kind);
    e.extend_from_slice(&(body.len() as u32).to_le_bytes());
    e.extend_from_slice(body);
    e
}

/// What a file holds, read without the containers' bytes.
#[derive(Default)]
pub(crate) struct Scan {
    pub records: Vec<Record>,
    /// Each container: stage, whole hash, where its bytes are and how many.
    pub shaders: Vec<(u8, [u8; 32], u64, u32)>,
    /// Where the entries that read end (a cut entry after them is written
    /// over).
    pub good: u64,
    /// Records that did not read.
    pub bad: u64,
}

/// Reads the file at `path`; `None` if it is missing or not ours.
pub(crate) fn scan(path: &Path) -> Option<Scan> {
    let file = std::fs::File::open(path).ok()?;
    let len = file.metadata().ok()?.len();
    let mut f = BufReader::with_capacity(1 << 20, file);
    let mut tag = [0u8; 8];
    f.read_exact(&mut tag).ok()?;
    if &tag != TAG {
        return None;
    }
    let mut s = Scan { good: 8, ..Scan::default() };
    let mut at = 8u64;
    let mut head = [0u8; 5];
    let mut body = Vec::new();
    while at + 5 <= len {
        if f.read_exact(&mut head).is_err() {
            break;
        }
        let n = u32::from_le_bytes(head[1..5].try_into().expect("4 bytes")) as u64;
        if at + 5 + n > len {
            break;
        }
        match head[0] {
            b'S' if (33..MAX_CONTAINER as u64 + 33).contains(&n) => {
                let mut id = [0u8; 33];
                if f.read_exact(&mut id).is_err() {
                    break;
                }
                if f.seek_relative(n as i64 - 33).is_err() {
                    break;
                }
                s.shaders.push((id[0], id[1..].try_into().expect("32 bytes"), at + 5 + 33, (n - 33) as u32));
            }
            b'P' if n <= 1 << 16 => {
                body.resize(n as usize, 0);
                if f.read_exact(&mut body).is_err() {
                    break;
                }
                match decode(&body) {
                    Some(r) => s.records.push(r),
                    None => s.bad += 1,
                }
            }
            _ => break,
        }
        at += 5 + n;
        s.good = at;
    }
    Some(s)
}

/// Appends entries to the file at `path` on a thread of its own, flushed a
/// second after the last; a cut entry at its end is written over first.
fn writer(path: PathBuf, good: Option<u64>) -> Option<std::sync::mpsc::Sender<Vec<u8>>> {
    let mut file = std::fs::OpenOptions::new().create(true).truncate(false).read(true).write(true).open(&path).ok()?;
    match good {
        Some(good) => {
            file.set_len(good).ok()?;
            file.seek(SeekFrom::Start(good)).ok()?;
        }
        None => {
            file.set_len(0).ok()?;
            file.write_all(TAG).ok()?;
        }
    }
    let (tx, rx) = std::sync::mpsc::channel::<Vec<u8>>();
    std::thread::Builder::new()
        .name("xel-pipes-record".into())
        .spawn(move || {
            let mut out = BufWriter::with_capacity(1 << 20, file);
            loop {
                match rx.recv_timeout(Duration::from_secs(1)) {
                    Ok(e) => {
                        if out.write_all(&e).is_err() {
                            return;
                        }
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                        let _ = out.flush();
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                        let _ = out.flush();
                        return;
                    }
                }
            }
        })
        .ok()?;
    Some(tx)
}

// --- the run's record ---------------------------------------------------

struct Disk {
    tx: Option<std::sync::mpsc::Sender<Vec<u8>>>,
    /// Creations in the file or written this run.
    keys: HashSet<u64>,
    /// Containers in the file or written this run.
    shaders: HashSet<[u8; 32]>,
    /// Keys the title created this run.
    seen: HashSet<u64>,
    /// Pipelines made at startup for a creation not seen yet, kept for it
    /// ([`take`]).
    premade: HashMap<u64, Vec<(Option<Targets>, Arc<Pipe>)>>,
}

fn path() -> Option<PathBuf> {
    crate::shader_cache::used_file().map(|f| f.with_file_name(FILE))
}

fn disk() -> &'static Mutex<Disk> {
    static DISK: OnceLock<Mutex<Disk>> = OnceLock::new();
    DISK.get_or_init(|| {
        let mut d = Disk { tx: None, keys: HashSet::new(), shaders: HashSet::new(), seen: HashSet::new(), premade: HashMap::new() };
        let Some(path) = path() else { return Mutex::new(d) };
        let started = Instant::now();
        let found = scan(&path);
        if let Some(s) = &found {
            d.keys.extend(s.records.iter().map(|r| r.key));
            d.shaders.extend(s.shaders.iter().map(|s| s.1));
            tracing::info!(
                pipelines = s.records.len(),
                shaders = s.shaders.len(),
                unread = s.bad,
                mb = s.good >> 20,
                ms = started.elapsed().as_millis() as u64,
                "pipelines: the record of every pipeline the title created in earlier runs"
            );
        }
        d.tx = writer(path.clone(), found.as_ref().map(|s| s.good));
        if let Some(s) = found {
            start(path, s);
        }
        Mutex::new(d)
    })
}

/// The title created pipeline `p` (`key`): recorded if the file does not
/// have it.
pub(super) fn note(key: u64, p: &Pipeline, source: &Source) {
    let mut d = disk().lock().unwrap_or_else(|e| e.into_inner());
    d.seen.insert(key);
    if d.tx.is_none() || !d.keys.insert(key) {
        return;
    }
    let mut shaders = Vec::with_capacity(p.shaders.len());
    for s in &p.shaders {
        let Some(stage) = STAGES.iter().position(|&n| n == s.stage) else { return };
        if d.shaders.insert(s.full) {
            send(&d, entry(b'S', &shader_body(stage as u8, &s.full, &s.container)));
        }
        shaders.push((stage as u8, s.full));
    }
    let r = Record { key, shaders, state: State::of(source), inputs: p.vk_inputs.clone() };
    send(&d, entry(b'P', &encode(&r)));
}

fn send(d: &Disk, e: Vec<u8>) {
    if let Some(tx) = &d.tx {
        let _ = tx.send(e);
    }
}

/// The Vulkan pipelines made at startup for creation `key`, now the title's.
pub(crate) fn take(key: u64) -> Vec<(Option<Targets>, Arc<Pipe>)> {
    let mut d = disk().lock().unwrap_or_else(|e| e.into_inner());
    d.premade.remove(&key).unwrap_or_default()
}

// --- making them at startup ---------------------------------------------

static WARMING: AtomicBool = AtomicBool::new(false);
/// Builds to do, done, kept for the title, let go, failed; records passed
/// over (already created, a container missing, stale, no targets known).
static COUNTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Whether the recorded pipelines are being made (the title is loading;
/// its watchdog is fed meanwhile).
pub(crate) fn warming() -> bool {
    WARMING.load(Relaxed)
}

fn warm_on() -> bool {
    std::env::var("XEL_VK_WARM").map_or(true, |v| v != "0")
}

fn threads() -> usize {
    std::env::var("XEL_VK_WARM_THREADS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| (n.get() / 2).clamp(2, 8)))
}

/// The targets to make record `r` for: those earlier runs drew it with
/// (kept for the title), then the ones its description declares (made
/// and let go).
pub(crate) fn targets_of(r: &Record) -> Vec<(Option<Targets>, bool)> {
    if r.state == State::Compute {
        return vec![(None, !used::of(r.key).is_empty())];
    }
    let mut out: Vec<(Option<Targets>, bool)> = used::of(r.key).into_iter().filter(Option::is_some).map(|t| (t, true)).collect();
    if let Some(d) = r.state.declared()
        && !out.iter().any(|(t, _)| t.as_ref() == Some(&d))
    {
        out.push((Some(d), false));
    }
    out
}

/// Starts making the recorded pipelines on worker threads below normal
/// priority, in the order the title created them.
fn start(path: PathBuf, scan: Scan) {
    if !warm_on() || scan.records.is_empty() {
        if !warm_on() {
            tracing::info!("pipelines: XEL_VK_WARM=0, the recorded pipelines are not made at startup");
        }
        return;
    }
    WARMING.store(true, Relaxed);
    super::wait::feeder();
    let spawned = std::thread::Builder::new().name("xel-warm".into()).spawn(move || warm(path, scan));
    if spawned.is_err() {
        WARMING.store(false, Relaxed);
    }
}

fn lower_priority() {
    // SAFETY: plain system calls on this thread.
    unsafe {
        let tid = libc::syscall(libc::SYS_gettid) as libc::id_t;
        libc::setpriority(libc::PRIO_PROCESS, tid, 10);
    }
}

fn warm(path: PathBuf, scan: Scan) {
    lower_priority();
    let started = Instant::now();
    // The device: made by the title shortly after its start.
    let gpu = loop {
        if let Some(g) = crate::vk::gpu() {
            break g;
        }
        if started.elapsed() > Duration::from_secs(120) {
            tracing::warn!("pipelines: no Vulkan device; the recorded pipelines are not made");
            WARMING.store(false, Relaxed);
            return;
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    // The containers, shared with the title's creations (`pipeline::shader`).
    let mut shaders: HashMap<[u8; 32], Arc<Shader>> = HashMap::with_capacity(scan.shaders.len());
    if let Ok(mut f) = std::fs::File::open(&path) {
        let mut bytes = Vec::new();
        for &(stage, full, at, n) in &scan.shaders {
            bytes.resize(n as usize, 0);
            if f.seek(SeekFrom::Start(at)).is_err() || f.read_exact(&mut bytes).is_err() {
                continue;
            }
            if blake3::hash(&bytes).as_bytes() != &full {
                continue;
            }
            shaders.insert(full, super::shader(STAGES[stage as usize], &bytes));
        }
    }
    let jobs: Vec<(usize, Option<Targets>, bool)> = scan
        .records
        .iter()
        .enumerate()
        .flat_map(|(i, r)| {
            let t = targets_of(r);
            if t.is_empty() {
                COUNTS[5].fetch_add(1, Relaxed);
            }
            t.into_iter().map(move |(t, keep)| (i, t, keep))
        })
        .collect();
    COUNTS[0].store(jobs.len() as u64, Relaxed);
    tracing::info!(
        pipelines = scan.records.len(),
        builds = jobs.len(),
        shaders = shaders.len(),
        threads = threads(),
        ms = started.elapsed().as_millis() as u64,
        "pipelines: making every recorded pipeline at startup (XEL_VK_WARM=0: not)"
    );
    let records = Arc::new(scan.records);
    let shaders = Arc::new(shaders);
    let jobs = Arc::new(jobs);
    let next = Arc::new(AtomicUsize::new(0));
    let mut workers = Vec::new();
    for w in 0..threads() {
        let (records, shaders, jobs, next) = (records.clone(), shaders.clone(), jobs.clone(), next.clone());
        let spawned = std::thread::Builder::new().name(format!("xel-warm-{w}")).spawn(move || {
            lower_priority();
            loop {
                let i = next.fetch_add(1, Relaxed);
                let Some((r, t, keep)) = jobs.get(i) else { return };
                warm_one(gpu, &records[*r], &shaders, t.as_ref(), *keep);
                COUNTS[1].fetch_add(1, Relaxed);
            }
        });
        workers.extend(spawned.ok());
    }
    // Progress, in the log and the window's title.
    let mut said = Instant::now();
    while workers.iter().any(|w| !w.is_finished()) {
        std::thread::sleep(Duration::from_millis(250));
        let (total, done) = (COUNTS[0].load(Relaxed), COUNTS[1].load(Relaxed));
        xl_window::set_status(Some(format!("making pipelines {done} / {total}")));
        if said.elapsed() >= Duration::from_secs(5) {
            said = Instant::now();
            tracing::info!(done, of = total, s = started.elapsed().as_secs(), "pipelines: making the recorded pipelines");
        }
    }
    for w in workers {
        let _ = w.join();
    }
    WARMING.store(false, Relaxed);
    xl_window::set_status(None);
    let c: Vec<u64> = COUNTS.iter().map(|c| c.load(Relaxed)).collect();
    let (waits, waited_ms, longest_ms) = super::wait::counts();
    tracing::info!(
        builds = c[0],
        kept = c[2],
        let_go = c[3],
        failed = c[4],
        passed_over = c[5],
        s = started.elapsed().as_secs(),
        draws_that_waited = waits,
        waited_ms,
        longest_ms,
        "pipelines: the recorded pipelines are made"
    );
}

/// Makes record `r`'s Vulkan pipeline for `targets`: kept for the title if
/// earlier runs drew with it (`keep`), else let go once made.
fn warm_one(gpu: &'static xl_vk::Gpu, r: &Record, shaders: &HashMap<[u8; 32], Arc<Shader>>, targets: Option<&Targets>, keep: bool) {
    let passed = || {
        COUNTS[5].fetch_add(1, Relaxed);
    };
    if keep && disk().lock().unwrap_or_else(|e| e.into_inner()).seen.contains(&r.key) {
        // The title created it: its own creation makes the ones earlier
        // runs drew with (`prebuild`). The others are still made and let
        // go: the title creates its first 60,000 faster than they are made.
        return passed();
    }
    let Some(ss): Option<Vec<&Arc<Shader>>> = r.shaders.iter().map(|(_, full)| shaders.get(full)).collect() else { return passed() };
    let fixed = r.state.fixed();
    let names: Vec<(&str, &str)> = ss.iter().map(|s| (s.stage, s.hash.as_str())).collect();
    if used::key_of(&names, fixed.as_ref(), &r.inputs) != r.key {
        // Read differently now: the title's creation will not match it.
        return passed();
    }
    let name = ss.first().map_or(String::new(), |s| s.hash.clone());
    let made = (|| -> anyhow::Result<Pipe> {
        // The translation the run keeps if there is one; else one for
        // this build only (from the shader cache), not kept: kept for
        // every container it would add as much memory again.
        let host = |s: &Shader| -> anyhow::Result<Arc<xl_shader::emit::HostShader>> {
            match s.vk_host.get() {
                Some(Some(h)) => Ok(h.clone()),
                Some(None) => anyhow::bail!("{} {} does not translate", s.stage, s.hash),
                None => crate::shader_cache::host_shader(&s.container).map(Arc::new).map_err(|e| anyhow::anyhow!("{} {} does not translate: {e}", s.stage, s.hash)),
            }
        };
        match targets {
            None => {
                let c = ss.iter().find(|s| s.stage == "compute").ok_or_else(|| anyhow::anyhow!("no compute shader"))?;
                crate::vk::pipes::compute(gpu, &host(c)?, &name)
            }
            Some(t) => {
                let v = ss.iter().find(|s| s.stage == "vertex" || s.stage == "mesh").ok_or_else(|| anyhow::anyhow!("no vertex shader"))?;
                let ps = ss.iter().find(|s| s.stage == "pixel").map(|s| host(s)).transpose()?;
                let state = fixed.unwrap_or_else(Fixed::plain);
                crate::vk::pipes::graphics(gpu, &host(v)?, ps.as_ref(), &state, t, &r.inputs, &name)
            }
        }
    })();
    let pipe = match made {
        Ok(p) => p,
        Err(e) => {
            COUNTS[4].fetch_add(1, Relaxed);
            tracing::debug!(name, error = %e, "pipelines: a recorded pipeline is not made");
            return;
        }
    };
    if keep {
        let mut d = disk().lock().unwrap_or_else(|e| e.into_inner());
        if !d.seen.contains(&r.key) {
            d.premade.entry(r.key).or_default().push((targets.cloned(), Arc::new(pipe)));
            COUNTS[2].fetch_add(1, Relaxed);
            return;
        }
    }
    pipe.destroy(gpu);
    COUNTS[3].fetch_add(1, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(i: u64) -> Record {
        let mut pc = vec![0u8; PC_TO - PC_FROM];
        let at = (i as usize) % pc.len();
        pc[at] = i as u8;
        Record {
            key: i,
            shaders: vec![(0, *blake3::hash(&(i % 42_000).to_le_bytes()).as_bytes()), (1, [i as u8; 32])],
            state: match i % 3 {
                0 => State::Pc(pc),
                1 => State::Console([i as u32; 20]),
                _ => State::Compute,
            },
            inputs: (0..(i % 5) as u32)
                .map(|k| Input { semantic: "TEXCOORD".into(), index: k, format: 2, slot: 0, offset: u32::MAX, instance: false })
                .collect(),
        }
    }

    #[test]
    fn records_read_back_as_written_and_damage_is_refused() {
        for i in 0..30 {
            let r = record(i);
            let b = encode(&r);
            assert_eq!(decode(&b), Some(r));
            let mut bad = b.clone();
            bad[3] ^= 1;
            assert_eq!(decode(&bad), None);
            assert_eq!(decode(&b[..b.len() - 1]), None);
        }
    }

    #[test]
    fn a_console_state_comes_back_whole() {
        let w: [u32; 20] = std::array::from_fn(|i| i as u32 * 7 + 1);
        let mut w19 = w;
        w19[19] = 0;
        assert_eq!(console_words(&console_state(&w)), w19, "19 words used, the last kept zero");
    }

    #[test]
    fn declared_formats_are_read_where_the_description_has_them() {
        let mut d = [0u8; 664];
        d[584..588].copy_from_slice(&2u32.to_le_bytes());
        d[588..592].copy_from_slice(&28u32.to_le_bytes()); // R8G8B8A8_UNORM
        d[592..596].copy_from_slice(&10u32.to_le_bytes()); // R16G16B16A16_FLOAT
        d[620..624].copy_from_slice(&40u32.to_le_bytes()); // D32_FLOAT
        let t = declared(&d);
        assert_eq!(t.colors, vec![crate::vk::formats::vk(28), crate::vk::formats::vk(10)]);
        assert_eq!(t.depth, crate::vk::formats::vk(40));
        assert!(!t.rects);
        // Kept and read back through a record.
        let s = State::of(&Source::Pc(Box::new(d)));
        assert_eq!(s.declared(), Some(t));
    }

    /// A file of `n` creations, about as the title's: two shaders each,
    /// shared by several pipelines.
    fn write_file(dir: &Path, n: u64, container: usize) -> PathBuf {
        let path = dir.join(FILE);
        let mut f = BufWriter::new(std::fs::File::create(&path).unwrap());
        f.write_all(TAG).unwrap();
        let mut seen = HashSet::new();
        for i in 0..n {
            let r = record(i);
            for (stage, full) in &r.shaders {
                if seen.insert(*full) && (i % 2 == 0 || *stage == 0) {
                    f.write_all(&entry(b'S', &shader_body(*stage, full, &vec![i as u8; container]))).unwrap();
                }
            }
            f.write_all(&entry(b'P', &encode(&r))).unwrap();
        }
        f.flush().unwrap();
        path
    }

    #[test]
    fn a_cut_entry_ends_the_file_and_is_written_over() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_file(dir.path(), 50, 100);
        let whole = scan(&path).unwrap();
        assert_eq!(whole.records.len(), 50);
        let len = std::fs::metadata(&path).unwrap().len();
        assert_eq!(whole.good, len);
        // A kill in the middle of the last entry.
        let f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        f.set_len(len - 7).unwrap();
        let cut = scan(&path).unwrap();
        assert_eq!(cut.records.len(), 49);
        assert!(cut.good < len - 7);
        // The next run appends after the last whole entry.
        let tx = writer(path.clone(), Some(cut.good)).unwrap();
        tx.send(entry(b'P', &encode(&record(77)))).unwrap();
        drop(tx);
        std::thread::sleep(Duration::from_millis(300));
        let again = scan(&path).unwrap();
        assert_eq!(again.records.len(), 50);
        assert_eq!(again.records.last().unwrap().key, 77);
    }

    #[test]
    fn compute_records_are_made_once_and_graphics_for_their_declared_targets() {
        let c = Record { key: 0xdead_0001, shaders: vec![], state: State::Compute, inputs: vec![] };
        assert_eq!(targets_of(&c), vec![(None, false)]);
        let console = Record { key: 0xdead_0002, shaders: vec![], state: State::Console([0; 20]), inputs: vec![] };
        assert!(targets_of(&console).is_empty(), "a console pipeline declares no formats");
        let mut d = [0u8; 664];
        d[584..588].copy_from_slice(&1u32.to_le_bytes());
        d[588..592].copy_from_slice(&28u32.to_le_bytes());
        let pc = Record { key: 0xdead_0003, shaders: vec![], state: State::of(&Source::Pc(Box::new(d))), inputs: vec![] };
        assert_eq!(targets_of(&pc), vec![(Some(declared(&d)), false)]);
    }

    /// The record at the title's size: 84,000 creations (60,000 before its
    /// menu, 23,500 after the start), some 42,000 containers of 12 KiB (the average
    /// size of those a run bound).
    /// `cargo test -p xl-gpu --release created::tests::the_title_s_record -- --ignored --nocapture`
    #[test]
    #[ignore = "a measurement"]
    fn the_title_s_record_at_its_size() {
        let dir = tempfile::tempdir().unwrap();
        let t = Instant::now();
        let path = write_file(dir.path(), 84_000, 12 << 10);
        let wrote = t.elapsed();
        let bytes = std::fs::metadata(&path).unwrap().len();
        let t = Instant::now();
        let s = scan(&path).unwrap();
        let read = t.elapsed();
        let record_bytes: usize = s.records.iter().map(|r| encode(r).len()).sum();
        let held: usize = s.records.iter().map(|r| std::mem::size_of::<Record>() + r.shaders.len() * 33 + r.inputs.len() * 48 + if let State::Pc(k) = &r.state { k.len() } else { 0 }).sum();
        println!(
            "84,000 creations, {} containers: file {} MB, records {} MB, held {} MB after the scan; written in {:?}, scanned in {:?}",
            s.shaders.len(),
            bytes >> 20,
            record_bytes >> 20,
            held >> 20,
            wrote,
            read
        );
        assert_eq!(s.records.len(), 84_000);
    }
}
