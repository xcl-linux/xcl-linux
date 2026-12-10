//! Pipeline states. Both descriptions start as on PC: the root signature,
//! then the shader stages (five for graphics, one for compute); streams
//! carry the rest of the graphics state as subobjects of the standard
//! types.
//!
//! Host pipelines are made on a pipeline's first draw, not at creation:
//! The title creates some 60,000 pipelines in its first 20
//! seconds and draws with a few dozen (decision 0007, step 3). Shader
//! containers are shared by content hash and translated once, on first
//! use (decision 0003).
//!
//! shortcut: only vertex plus pixel pipelines from streams and compute
//! pipelines get host pipelines; mesh, tessellation and geometry stages,
//! and the plain graphics description, keep their containers only. The 32-byte
//! packet after the header stays zero: titles only copy it inline, which
//! our null command-list limits keep from running.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::mem::offset_of;
use std::sync::{Arc, Mutex, OnceLock};

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, PIPELINE, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

const PIPELINE_IIDS: [Iid; 4] = [
    guid(
        0x765a30f3,
        0xf624,
        0x4c6f,
        [0xa8, 0x28, 0xac, 0xe9, 0x48, 0x62, 0x24, 0x45],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
pub(crate) struct Bytecode {
    code: *const u8,
    size: usize,
}

#[repr(C)]
pub(crate) struct GraphicsHead {
    root: This,
    /// Vertex, pixel, domain, hull, geometry.
    stages: [Bytecode; 5],
}

#[repr(C)]
pub(crate) struct ComputeHead {
    root: This,
    stage: Bytecode,
}

/// A shader container a title passed, shared by every pipeline with the
/// same bytes.
pub(crate) struct Shader {
    pub(crate) stage: &'static str,
    /// The first 8 bytes of its BLAKE3, as logged.
    pub(crate) hash: String,
    /// Its whole BLAKE3 (`created`'s records name containers by it).
    #[cfg_attr(windows, allow(dead_code))]
    pub(crate) full: [u8; 32],
    #[cfg(windows)]
    pub(crate) material_fields: Option<&'static [u32]>,
    container: Vec<u8>,
    /// Its part in the stand-in for the indirect light.
    #[cfg(windows)]
    pub(crate) ambient: Option<crate::ambient::Role>,
    /// Its part in the light probe (`crate::lightprobe`).
    #[cfg(windows)]
    pub(crate) probe: Option<crate::lightprobe::Role>,
    #[cfg(windows)]
    pub(crate) bake: bool,
    #[cfg(windows)]
    translated: OnceLock<Option<Translated>>,
    /// The translation (Vulkan backend), made on first use.
    #[cfg(not(windows))]
    vk_host: OnceLock<Option<Arc<xl_shader::emit::HostShader>>>,
}

impl std::fmt::Debug for Shader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} {}", self.stage, self.hash)
    }
}

/// Every container seen, by full content hash.
static SHADERS: Mutex<Option<HashMap<[u8; 32], Arc<Shader>>>> = Mutex::new(None);

/// For the memory lines: containers kept and their bytes, translations
/// kept and the bytes of their host code. None of them is ever let go.
static KEPT: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// What the shader table and the pipeline library keep in memory:
/// containers and their bytes, translations and their bytes, the bytes of
/// the library's file (kept whole while the library lives) and what its
/// last save wrote.
#[cfg(windows)]
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(crate) fn kept() -> [u64; 7] {
    use std::sync::atomic::Ordering::Relaxed;
    [
        KEPT[0].load(Relaxed),
        KEPT[1].load(Relaxed),
        KEPT[2].load(Relaxed),
        KEPT[3].load(Relaxed),
        library::BLOB.load(Relaxed),
        library::SAVED.load(Relaxed),
        library::TRIMMED_BYTES.load(Relaxed),
    ]
}

/// The shared container for `bytes`.
fn shader(stage: &'static str, bytes: &[u8]) -> Arc<Shader> {
    let full = blake3::hash(bytes);
    let mut shaders = SHADERS.lock().unwrap_or_else(|e| e.into_inner());
    shaders
        .get_or_insert_with(HashMap::new)
        .entry(*full.as_bytes())
        .or_insert_with(|| {
            KEPT[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            KEPT[1].fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::Relaxed);
            Arc::new(Shader {
                stage,
                hash: full.to_hex()[..16].to_owned(),
                full: *full.as_bytes(),
                #[cfg(windows)]
                material_fields: (stage == "pixel")
                    .then(|| crate::material_demand::fields(&full.to_hex()[..16]))
                    .flatten(),
                container: bytes.to_vec(),
                #[cfg(windows)]
                ambient: (stage == "compute")
                    .then(|| crate::ambient::role(bytes))
                    .flatten(),
                #[cfg(windows)]
                probe: crate::lightprobe::on()
                    .then(|| crate::lightprobe::role(bytes))
                    .flatten(),
                #[cfg(windows)]
                bake: stage == "pixel"
                    && crate::draw::BAKE_PIXEL_SHADERS.contains(&&full.to_hex()[..16]),
                #[cfg(windows)]
                translated: OnceLock::new(),
                #[cfg(not(windows))]
                vk_host: OnceLock::new(),
            })
        })
        .clone()
}

#[cfg(not(windows))]
impl Shader {
    /// The translation, made on first use; one that fails is logged once.
    pub(crate) fn host(&self) -> Option<&Arc<xl_shader::emit::HostShader>> {
        self.vk_host
            .get_or_init(|| {
                // `XEL_SHADER_SAVE=<dir>`: each shader as the title gave it, by the hash logs name.
                if let Some(dir) = std::env::var_os("XEL_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let _ = std::fs::write(dir.join(format!("{}.{}.cdxil", self.hash, self.stage)), &self.container);
                }
                let done = crate::shader_cache::host_shader(&self.container);
                match done {
                    Ok(h) => {
                        tracing::debug!(stage = self.stage, hash = %self.hash, "shader translated");
                        Some(Arc::new(h))
                    }
                    Err(e) => {
                        tracing::warn!(stage = self.stage, hash = %self.hash, error = %e, "shader does not translate; its work is dropped");
                        None
                    }
                }
            })
            .as_ref()
    }
}

/// Vulkan pipelines of a title pipeline: compute, or one per set of target
/// formats.
#[cfg(not(windows))]
type VkPipes = Mutex<Vec<(Option<crate::vk::pipes::Targets>, Made)>>;

/// A Vulkan pipeline of a title pipeline, for some targets.
#[cfg(not(windows))]
enum Made {
    /// Queued for a builder thread ([`build_later`]) or being made.
    Building {
        /// A builder or a caller that waits ([`Wait::Made`]) makes it now;
        /// not yet, a caller that must have it makes it itself.
        taken: bool,
        /// A caller already waited for it in vain (the next ones do not
        /// wait again: a dispatch after dispatch of it waiting would hold
        /// the submissions for seconds), unless they must ([`Wait::Made`]).
        waited: bool,
    },
    /// Made, or `None`: it cannot be.
    Done(Option<Arc<crate::vk::pipes::Pipe>>),
}

/// How long a caller of [`vk_pipe`] waits for a pipeline not made yet.
#[cfg(not(windows))]
#[derive(Clone, Copy, Debug)]
pub(crate) enum Wait {
    /// Up to this long (zero: not at all), once per pipeline.
    Up(std::time::Duration),
    /// Until it is made, however long (made here if no builder has taken
    /// it): the title's work with it would be lost for good (`wait`).
    Made,
}

/// Wakes those waiting for a build ([`vk_pipe`] with a wait).
#[cfg(not(windows))]
static BUILT: std::sync::Condvar = std::sync::Condvar::new();

/// The Vulkan pipeline of title pipeline `this` (for `targets`, a graphics
/// one), or `None` if it cannot be made, or is not made yet.
///
/// Pipelines are made on builder threads: translating a shader can take
/// seconds (a few take tens), and doing it while submitting held up the
/// title until its watchdog ended it. A draw whose pipeline is not made
/// yet is left out; a caller that cannot leave its work out (a dispatch:
/// titles wait for what compute writes) waits up to `wait` for it, and one
/// whose work would be lost for good ([`wait`]) waits until it is made,
/// with the title's watchdog fed.
/// `XEL_VK_PIPES=sync` makes them on first use instead, as before.
#[cfg(not(windows))]
pub(crate) fn vk_pipe(this: This, targets: Option<&crate::vk::pipes::Targets>, wait: Wait) -> Option<Arc<crate::vk::pipes::Pipe>> {
    let p = pipeline(this);
    let mut made = p.vk.lock().unwrap_or_else(|e| e.into_inner());
    let must = matches!(wait, Wait::Made);
    match made.iter().find(|(t, _)| t.as_ref() == targets) {
        Some((_, Made::Done(pipe))) => return pipe.clone(),
        Some((_, Made::Building { waited: true, .. })) if !must => return None,
        Some(_) => {}
        None if sync_builds() => {
            let pipe = build(p, targets);
            made.push((targets.cloned(), Made::Done(pipe.clone())));
            return pipe;
        }
        None if must => made.push((targets.cloned(), Made::Building { taken: false, waited: false })),
        None => {
            made.push((targets.cloned(), Made::Building { taken: false, waited: false }));
            build_later(this, targets.cloned());
        }
    }
    let wait = match wait {
        Wait::Up(d) => d,
        Wait::Made => {
            let _scope = wait::scope();
            // Not taken by a builder yet: made here, not behind the queue.
            if let Some((_, Made::Building { taken, .. })) = made.iter_mut().find(|(t, _)| t.as_ref() == targets)
                && !*taken
            {
                *taken = true;
                drop(made);
                let pipe = build(p, targets);
                let mut made = p.vk.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(slot) = made.iter_mut().find(|(t, _)| t.as_ref() == targets) {
                    slot.1 = Made::Done(pipe.clone());
                }
                drop(made);
                BUILT.notify_all();
                return pipe;
            }
            let started = std::time::Instant::now();
            let mut say = std::time::Duration::from_secs(60);
            loop {
                if let Some((_, Made::Done(pipe))) = made.iter().find(|(t, _)| t.as_ref() == targets) {
                    return pipe.clone();
                }
                made = BUILT.wait_timeout(made, std::time::Duration::from_secs(1)).unwrap_or_else(|e| e.into_inner()).0;
                if started.elapsed() >= say {
                    say *= 2;
                    tracing::warn!(s = started.elapsed().as_secs(), name = %describe(this), "pipelines: a draw or dispatch is still waiting for its pipeline");
                }
            }
        }
    };
    let deadline = std::time::Instant::now() + wait;
    loop {
        if let Some((_, Made::Done(pipe))) = made.iter().find(|(t, _)| t.as_ref() == targets) {
            return pipe.clone();
        }
        let now = std::time::Instant::now();
        if now >= deadline {
            if !wait.is_zero()
                && let Some((_, Made::Building { waited, .. })) = made.iter_mut().find(|(t, _)| t.as_ref() == targets)
            {
                *waited = true;
            }
            return None;
        }
        made = BUILT.wait_timeout(made, deadline - now).unwrap_or_else(|e| e.into_inner()).0;
    }
}

/// Whether the Vulkan pipeline of `this` for `targets` is made (or cannot be).
#[cfg(not(windows))]
pub(crate) fn vk_pipe_made(this: This, targets: Option<&crate::vk::pipes::Targets>) -> bool {
    let made = pipeline(this).vk.lock().unwrap_or_else(|e| e.into_inner());
    matches!(made.iter().find(|(t, _)| t.as_ref() == targets), Some((_, Made::Done(_))))
}

/// Whether the title pipeline `this` draws a one-time pass (`wait`).
#[cfg(not(windows))]
pub(crate) fn is_once(this: This) -> bool {
    !this.is_null() && pipeline(this).shaders.iter().any(|s| wait::is_once(&s.hash))
}

#[cfg(not(windows))]
fn sync_builds() -> bool {
    static SYNC: OnceLock<bool> = OnceLock::new();
    *SYNC.get_or_init(|| std::env::var("XEL_VK_PIPES").is_ok_and(|v| v == "sync"))
}

/// Pipelines being built or waiting for a builder (diagnostics).
#[cfg(not(windows))]
pub(crate) static BUILDING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Makes the pipeline on a builder thread, unless a caller that must have
/// it took it first; the title's pipeline is kept alive until then.
#[cfg(not(windows))]
fn build_later(this: This, targets: Option<crate::vk::pipes::Targets>) {
    type Job = (usize, Option<crate::vk::pipes::Targets>);
    static QUEUE: OnceLock<std::sync::mpsc::Sender<Job>> = OnceLock::new();
    let tx = QUEUE.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let rx = Arc::new(Mutex::new(rx));
        let n = std::thread::available_parallelism().map_or(4, |n| (n.get() / 2).clamp(2, 8));
        for i in 0..n {
            let rx = rx.clone();
            std::thread::Builder::new()
                .name(format!("xel-pipes-{i}"))
                .spawn(move || {
                    loop {
                        let Ok((this, targets)) = rx.lock().unwrap_or_else(|e| e.into_inner()).recv() else { return };
                        let this = this as This;
                        let p = pipeline(this);
                        let mine = {
                            let mut made = p.vk.lock().unwrap_or_else(|e| e.into_inner());
                            match made.iter_mut().find(|(t, _)| *t == targets) {
                                Some((_, Made::Building { taken, .. })) if !*taken => {
                                    *taken = true;
                                    true
                                }
                                _ => false,
                            }
                        };
                        if mine {
                            let pipe = build(p, targets.as_ref());
                            {
                                let mut made = p.vk.lock().unwrap_or_else(|e| e.into_inner());
                                if let Some(slot) = made.iter_mut().find(|(t, _)| *t == targets) {
                                    slot.1 = Made::Done(pipe);
                                }
                            }
                            BUILT.notify_all();
                        }
                        BUILDING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                        release(this);
                    }
                })
                .expect("a pipeline builder");
        }
        tx
    });
    // Kept alive for the builder (released by it).
    object::add_ref(this);
    BUILDING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let _ = tx.send((this as usize, targets));
}

/// The pipelines runs have built, kept beside the shader cache, and built
/// again as soon as the title creates them in a later run, as VIctoria's
/// `known.rs`: the title creates some 84,000 pipelines while it loads and
/// draws with a few thousand; built at first use, each draw waited for the
/// driver's compiler (draws went without them meanwhile: parts of the
/// picture stayed black, run 40). One line a build: the pipeline's key,
/// then its targets (`-`: compute).
#[cfg(not(windows))]
pub(crate) mod used {
    use std::collections::{HashMap, HashSet};
    use std::io::Write;
    use std::sync::{Mutex, OnceLock};

    use xl_vk::ash::vk;

    use crate::vk::pipes::Targets;

    /// The key of a pipeline across runs: its shaders, state and inputs.
    pub(crate) fn key(p: &super::Pipeline) -> u64 {
        let shaders: Vec<(&str, &str)> = p.shaders.iter().map(|s| (s.stage, s.hash.as_str())).collect();
        key_of(&shaders, p.vk_state.as_ref(), &p.vk_inputs)
    }

    /// [`key`] from the parts (a recorded creation, `created`).
    pub(crate) fn key_of(shaders: &[(&str, &str)], state: Option<&crate::vk::pipes::Fixed>, inputs: &[crate::vk::pipes::Input]) -> u64 {
        let text = format!("{shaders:?}|{:?}|{:?}", state.copied(), inputs);
        u64::from_le_bytes(blake3::hash(text.as_bytes()).as_bytes()[..8].try_into().expect("8 bytes"))
    }

    pub(crate) fn line(key: u64, targets: Option<&Targets>) -> String {
        match targets {
            None => format!("{key:016x} -"),
            Some(t) => {
                let colors: Vec<String> = t.colors.iter().map(|f| f.as_raw().to_string()).collect();
                // A quad mask variant (`vk::quad`): ` q` after the targets
                // (earlier builds read the line without it).
                format!(
                    "{key:016x} {} {} {}{}",
                    if colors.is_empty() { ".".to_owned() } else { colors.join(",") },
                    t.depth.as_raw(),
                    u8::from(t.rects),
                    if t.quad { " q" } else { "" }
                )
            }
        }
    }

    pub(crate) fn parse(line: &str) -> Option<(u64, Option<Targets>)> {
        let mut w = line.split_whitespace();
        let key = u64::from_str_radix(w.next()?, 16).ok()?;
        let colors = w.next()?;
        if colors == "-" {
            return Some((key, None));
        }
        let colors = if colors == "." {
            Vec::new()
        } else {
            colors.split(',').map(|c| c.parse().ok().map(vk::Format::from_raw)).collect::<Option<Vec<_>>>()?
        };
        let depth = vk::Format::from_raw(w.next()?.parse().ok()?);
        let rects = w.next()? == "1";
        let quad = w.next() == Some("q");
        Some((key, Some(Targets { colors, depth, rects, quad })))
    }

    struct Used {
        by_key: HashMap<u64, Vec<Option<Targets>>>,
        seen: HashSet<String>,
    }

    fn used() -> &'static Mutex<Used> {
        static USED: OnceLock<Mutex<Used>> = OnceLock::new();
        USED.get_or_init(|| {
            let mut u = Used { by_key: HashMap::new(), seen: HashSet::new() };
            if std::env::var("XEL_VK_PREBUILD").is_ok_and(|v| v == "0") {
                return Mutex::new(u);
            }
            if let Some(text) = crate::shader_cache::used_file().and_then(|f| std::fs::read_to_string(f).ok()) {
                for l in text.lines() {
                    if let Some((key, t)) = parse(l)
                        && u.seen.insert(l.to_owned())
                    {
                        u.by_key.entry(key).or_default().push(t);
                    }
                }
                tracing::info!(pipelines = u.seen.len(), "vulkan: pipelines earlier runs built, built again as the title creates them");
            }
            Mutex::new(u)
        })
    }

    /// The targets earlier runs built pipeline `key` for.
    pub(crate) fn of(key: u64) -> Vec<Option<Targets>> {
        used().lock().unwrap_or_else(|e| e.into_inner()).by_key.get(&key).cloned().unwrap_or_default()
    }

    /// Pipeline `key` was built for `targets`: kept for later runs.
    pub(crate) fn note(key: u64, targets: Option<&Targets>) {
        let l = line(key, targets);
        let mut u = used().lock().unwrap_or_else(|e| e.into_inner());
        if !u.seen.insert(l.clone()) {
            return;
        }
        u.by_key.entry(key).or_default().push(targets.cloned());
        if let Some(f) = crate::shader_cache::used_file()
            && let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(f)
        {
            let _ = writeln!(file, "{l}");
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn a_line_reads_back_as_written() {
            let t = Targets { colors: vec![vk::Format::R8G8B8A8_UNORM, vk::Format::R16G16B16A16_SFLOAT], depth: vk::Format::D32_SFLOAT, rects: true, quad: false };
            assert_eq!(parse(&line(0xabc, Some(&t))), Some((0xabc, Some(t.clone()))));
            let q = Targets { quad: true, ..t.clone() };
            assert!(line(0xabc, Some(&q)).ends_with(" 1 q"));
            assert_eq!(parse(&line(0xabc, Some(&q))), Some((0xabc, Some(q))));
            let none = Targets { colors: Vec::new(), depth: vk::Format::UNDEFINED, rects: false, quad: false };
            assert_eq!(parse(&line(7, Some(&none))), Some((7, Some(none))));
            assert_eq!(parse(&line(u64::MAX, None)), Some((u64::MAX, None)));
            assert_eq!(parse("zz -"), None);
            assert_eq!(parse("12 1,2"), None, "a torn line");
        }
    }
}

/// A pipeline the title just created: it is recorded for later runs
/// (`created`), takes the Vulkan pipelines made for it at startup from that
/// record, and those earlier runs built are built now, on the builder
/// threads, for the targets they were built for.
#[cfg(not(windows))]
fn prebuild(this: This, source: created::Source) {
    wait::created_one();
    let p = pipeline(this);
    let key = used::key(p);
    created::note(key, p, &source);
    let premade = created::take(key);
    let want = used::of(key);
    if want.is_empty() && premade.is_empty() {
        return;
    }
    let mut made = p.vk.lock().unwrap_or_else(|e| e.into_inner());
    for (t, pipe) in premade {
        if !made.iter().any(|(m, _)| *m == t) {
            made.push((t, Made::Done(Some(pipe))));
        }
    }
    for t in want {
        if made.iter().any(|(m, _)| *m == t) {
            continue;
        }
        made.push((t.clone(), Made::Building { taken: false, waited: false }));
        build_later(this, t);
    }
}

#[cfg(not(windows))]
fn build(p: &Pipeline, targets: Option<&crate::vk::pipes::Targets>) -> Option<Arc<crate::vk::pipes::Pipe>> {
    let gpu = crate::vk::gpu()?;
    let name = p.shaders.first().map_or(String::new(), |s| s.hash.clone());
    let result = (|| -> anyhow::Result<crate::vk::pipes::Pipe> {
        let host = |s: &Shader| s.host().cloned().ok_or_else(|| anyhow::anyhow!("{} {} does not translate", s.stage, s.hash));
        match targets {
            None => {
                let c = p.shaders.iter().find(|s| s.stage == "compute").ok_or_else(|| anyhow::anyhow!("no compute shader"))?;
                crate::vk::pipes::compute(gpu, &host(c)?, &name)
            }
            Some(t) => {
                let v = p.shaders.iter().find(|s| s.stage == "vertex" || s.stage == "mesh").ok_or_else(|| anyhow::anyhow!("no vertex shader"))?;
                let ps = p.shaders.iter().find(|s| s.stage == "pixel").map(|s| host(s)).transpose()?;
                let state = p.vk_state.unwrap_or_else(crate::vk::pipes::Fixed::plain);
                crate::vk::pipes::graphics(gpu, &host(v)?, ps.as_ref(), &state, t, &p.vk_inputs, &name)
            }
        }
    })();
    match result {
        Ok(pipe) => {
            used::note(used::key(p), targets);
            Some(Arc::new(pipe))
        }
        Err(e) => {
            crate::vk::once(&format!("pipe {name}"), format_args!("pipeline {name} not made: {e:#}"));
            None
        }
    }
}

/// A translated shader and the console resources its code reads.
#[cfg(windows)]
pub(crate) struct Translated {
    pub(crate) host: xl_shader::emit::HostShader,
    /// A compute program's threads in a group.
    pub(crate) threads: Option<[u32; 3]>,
    pub(crate) used: Vec<xl_shader::UsedResource>,
    pub(crate) tables: crate::draw::TablePlan,
    /// Whether the shader's code can store to buffer memory ([`stores`]);
    /// true when its code is not known.
    pub(crate) stores: bool,
    /// Whether it can store through raw addresses ([`stores_by_address`]).
    pub(crate) stores_by_address: bool,
}

#[cfg(windows)]
impl Shader {
    /// The translation, made on first use; a shader that does not
    /// translate is logged once.
    pub(crate) fn translated(&self) -> Option<&Translated> {
        self.translated
            .get_or_init(|| {
                let done = {
                    let _translation = crate::timeline::span("pipeline: translate a shader");
                    translate(&self.container)
                };
                // `VICTORY_SHADER_SAVE=<dir>`: each shader as the title gave it (`.cdxil`) and as
                // translated (`.dxil`), by the hash crash reports name it with
                if let Some(dir) = std::env::var_os("VICTORY_SHADER_SAVE") {
                    let dir = std::path::PathBuf::from(dir);
                    let _ = std::fs::create_dir_all(&dir);
                    let stem = format!("{}.{}", self.hash, self.stage);
                    let _ = std::fs::write(dir.join(format!("{stem}.cdxil")), &self.container);
                    if let Ok(t) = &done {
                        let _ = std::fs::write(dir.join(format!("{stem}.dxil")), &t.host.dxil);
                    }
                }
                if let Ok(t) = &done {
                    KEPT[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    KEPT[3].fetch_add(
                        t.host.dxil.len() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                }
                match &done {
                    Ok(t) => tracing::info!(
                        stage = self.stage,
                        hash = %self.hash,
                        user_data = t.host.user_data.len(),
                        samplers = t.host.samplers.len(),
                        "shader translated"
                    ),
                    Err(e) => tracing::warn!(
                        stage = self.stage,
                        hash = %self.hash,
                        error = %e,
                        "shader does not translate; its pipelines' draws are dropped"
                    ),
                }
                done.ok()
            })
            .as_ref()
    }
}

#[cfg(windows)]
impl Shader {}

#[cfg(windows)]
fn translate(container: &[u8]) -> Result<Translated, String> {
    use xl_shader::{Container, FourCC, HwStage};
    // The translation depends on it (a view index past a capped heap).
    crate::descriptor::host::probe_view_limit();
    let c = Container::parse(container).map_err(|e| e.to_string())?;
    let programs = match c.part(FourCC::DXIL).or(c.part(FourCC::ACCC)) {
        Some(part) => xl_shader::native_programs(part.data).map_err(|e| e.to_string())?,
        None => Vec::new(),
    };
    let host = crate::shader_cache::host_shader(container)?;
    let stores = programs.is_empty() || programs.iter().any(stores);
    let threads = programs.iter().find_map(|p| match &p.io {
        xl_shader::native::StageIo::Cs(cs) if cs.threads.iter().all(|&n| n > 0) => {
            Some(cs.threads)
        }
        _ => None,
    });
    let stores_by_address = programs.is_empty() || programs.iter().any(stores_by_address);
    let used = programs
        .into_iter()
        .find(|p| {
            matches!(
                p.stage,
                HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
            )
        })
        .map(|p| p.used)
        .unwrap_or_default();
    let tables = crate::draw::TablePlan::new(&used, &host.root_indexed_views);
    Ok(Translated {
        host,
        threads,
        used,
        tables,
        stores,
        stores_by_address,
    })
}

/// The compute pipelines of the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`; its programs are the ones with a spilled
/// user-data table) run **all or none**. Its stages feed each other
/// through memory: a stage that runs on what a dropped stage never wrote
/// computes its store offsets from garbage. The structures lie in plain
/// title memory, between the title's own objects, and a root view has no
/// size, so those stores land on the neighbours (run 98, with 14 of 35
/// stages translated: the title died within a second of the first builder
/// submission, on pointers that had become bounding-box bit patterns).
///
/// So a builder dispatch runs only while every builder pipeline the title
/// has created has a host pipeline; the first builder dispatch makes them
/// all on the spot instead of over the next frames (a stage "still being
/// made" would be a dropped stage). While one cannot be made the builder
/// is off; it is looked at again when the title creates another. A stage
/// that could not be bound stops the stages after it for the rest of that
/// frame and the next ([`builder_rests`]); it turned the builder off for the
/// rest of the run at first.
///
/// shortcut: and only with `VICTORY_BVH_BUILDER=1`, until a run has shown
/// the whole builder and the host side of title memory by address
/// (`memory.rs`) working on a card; nothing reads the structures before
/// the programs that walk them translate.
#[cfg(windows)]
struct Builder {
    pipelines: Vec<Arc<make::Pending>>,
    /// Every one of `pipelines` has a host pipeline.
    whole: bool,
    /// One could not be made, of so many (0: none).
    off: usize,
    /// No stage runs before this frame.
    rests: u64,
}

#[cfg(windows)]
static BUILDER: Mutex<Builder> = Mutex::new(Builder {
    pipelines: Vec::new(),
    whole: false,
    off: 0,
    rests: 0,
});

/// The thread-group size (`numthreads`) of compute pipeline `this`, as its
/// console program declares it: what a dispatch counted in threads is
/// divided by. Cached by shader.
#[cfg(not(windows))]
pub(crate) fn group_size(this: This) -> Option<[u32; 3]> {
    use xl_shader::{Container, FourCC};
    static SIZES: Mutex<Option<std::collections::HashMap<String, Option<[u32; 3]>>>> = Mutex::new(None);
    if this.is_null() {
        return None;
    }
    let [shader] = &pipeline(this).shaders[..] else { return None };
    if shader.stage != "compute" {
        return None;
    }
    let mut sizes = SIZES.lock().unwrap_or_else(|e| e.into_inner());
    *sizes.get_or_insert_with(Default::default).entry(shader.hash.clone()).or_insert_with(|| {
        let c = Container::parse(&shader.container).ok()?;
        let part = c.part(FourCC::DXIL).or_else(|| c.part(FourCC::ACCC))?;
        let programs = xl_shader::native_programs(part.data).ok()?;
        match programs.first()?.io {
            xl_shader::native::StageIo::Cs(cs) => Some(cs.threads),
            _ => None,
        }
    })
}

/// Whether `shaders` are a pipeline of the structure builder.
fn of_builder(shaders: &[Arc<Shader>]) -> bool {
    use xl_shader::{Container, FourCC};
    let [shader] = shaders else { return false };
    if shader.stage != "compute" {
        return false;
    }
    let Ok(c) = Container::parse(&shader.container) else {
        return false;
    };
    c.part(FourCC::DXIL)
        .and_then(|part| xl_shader::native_programs(part.data).ok())
        .is_some_and(|programs| programs.iter().any(xl_shader::spill::is_spilled))
}

/// `VICTORY_BVH_QUARANTINE=1`: what the structure builder's stages store
/// stays in the host's copies and is not copied back into title memory. A
/// check for a first run of the whole builder: a stage that stores where
/// it should not can then not reach the title's own objects (run 98), and
/// the programs that walk the structures read the host's copies anyway.
/// shortcut: not a way to run: the title also reads results back (sizes,
/// counters) and gets none, and a copy's pages are overwritten from title
/// memory when the title writes them.
#[cfg(windows)]
pub(crate) fn builder_quarantined(this: This) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    is_builder(this)
        && *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_QUARANTINE").is_some_and(|v| v == "1"))
}

/// Whether the title's pipeline `this` is one of the structure builder's.
#[cfg(windows)]
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// A stage of the builder was dropped after all: none runs for the rest of
/// this frame and the next (what it fed is not there).
#[cfg(windows)]
pub(crate) fn builder_rests(why: &'static str) {
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    b.rests = crate::frame::current() + 2;
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
        tracing::warn!(
            why,
            "the ray-tracing structure builder rests for this frame and the next: its stages run all or none"
        );
    }
}

/// Whether the title's pipeline `this` is one of the structure builder's.
#[cfg(not(windows))]
pub(crate) fn is_builder(this: This) -> bool {
    !this.is_null() && pipeline(this).builder
}

/// At a dispatch of a builder pipeline (Vulkan backend): whether it runs.
/// Off unless `XEL_BVH_BUILDER=1`, as VIctoria's `VICTORY_BVH_BUILDER`:
/// its stages store by address into title memory, and run as they are they
/// wrote float bounds (+inf/-inf, half floats) over the title's objects
/// once the world streamed in (crashes at about frame 1450, runs 21-36).
/// Nothing reads the structures before the programs that walk them
/// translate.
///
/// Its stages feed each other through memory, so they run **all or none**
/// (see the Windows `Builder`): a stage left out because its Vulkan
/// pipeline is still being made leaves the next stage computing its store
/// addresses from garbage, and as title memory is on the GPU at its own
/// addresses those stores land on the title's objects: the title died on
/// pointers that had become `-inf` bounds (`ff800000ff800000`) at the
/// builder's first frame. And no build may be left out either: a later
/// build updates or points at what an earlier one made (skipping the first
/// frames' builds gave the same `-inf` pointers). So each builder pipeline
/// is made from its creation (long before the first build), the first
/// builder dispatch waits for any still being made, the decision is taken
/// once per frame (a pipeline done in the middle of a frame cannot split
/// one build), and a stage dropped all the same rests the builder for this
/// frame and the next.
#[cfg(not(windows))]
pub(crate) fn builder_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("XEL_BVH_BUILDER").is_some_and(|v| v == "1")) {
        return false;
    }
    let frame = crate::queue::frames_now();
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if frame < b.rests {
        return false;
    }
    if b.decided == Some(frame) {
        return b.runs;
    }
    b.decided = Some(frame);
    if !b.whole && !b.pipelines.is_empty() {
        // Waited for, not left out: a later build updates or points at what
        // an earlier one made, so the first builds count as much as any.
        let start = std::time::Instant::now();
        let missing = b
            .pipelines
            .iter()
            .filter(|&&p| vk_pipe(p as This, None, Wait::Up(std::time::Duration::from_secs(20))).is_none())
            .count();
        if start.elapsed() > std::time::Duration::from_millis(50) {
            tracing::info!(ms = start.elapsed().as_millis() as u64, "the ray-tracing structure builder waited for its pipelines");
        }
        b.whole = missing == 0;
        if b.whole {
            tracing::info!(pipelines = b.pipelines.len(), frame, "the ray-tracing structure builder runs: all of its pipelines are made");
        } else if missing != b.missing {
            tracing::info!(missing, of = b.pipelines.len(), frame, "the ray-tracing structure builder waits: not all of its pipelines are made, and its stages run all or none");
        }
        b.missing = missing;
    }
    b.runs = b.whole;
    b.runs
}

/// A builder stage was dropped while the builder runs: none runs for the
/// rest of this frame and the next.
#[cfg(not(windows))]
pub(crate) fn builder_rests(why: &'static str) {
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    b.rests = crate::queue::frames_now() + 2;
    b.runs = false;
    static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 20 {
        tracing::warn!(why, "the ray-tracing structure builder rests for this frame and the next: its stages run all or none");
    }
}

#[cfg(not(windows))]
struct Builder {
    /// The builder's pipelines (title objects) alive.
    pipelines: Vec<usize>,
    /// Every one has its Vulkan pipeline.
    whole: bool,
    /// The frame `runs` was decided for.
    decided: Option<u64>,
    runs: bool,
    /// No stage runs before this frame.
    rests: u64,
    /// Pipelines missing at the last look (for the log).
    missing: usize,
}

#[cfg(not(windows))]
static BUILDER: Mutex<Builder> = Mutex::new(Builder { pipelines: Vec::new(), whole: false, decided: None, runs: false, rests: 0, missing: 0 });

/// At a dispatch of a builder pipeline: whether the builder runs (see
/// [`Builder`]).
#[cfg(windows)]
pub(crate) fn builder_runs() -> bool {
    static ALLOWED: OnceLock<bool> = OnceLock::new();
    if !*ALLOWED.get_or_init(|| std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1")) {
        return false;
    }
    let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
    if b.off == b.pipelines.len() || crate::frame::current() < b.rests {
        return false;
    }
    if b.whole {
        return true;
    }
    let missing: Vec<String> = b
        .pipelines
        .iter()
        .filter(|p| !make::now(p))
        .map(|p| make::hashes(p))
        .collect();
    if !missing.is_empty() {
        b.off = b.pipelines.len();
        tracing::warn!(
            missing = missing.len(),
            of = b.pipelines.len(),
            which = ?missing,
            "the ray-tracing structure builder stays off: not all of its programs have a host pipeline, and its stages run all or none"
        );
        return false;
    }
    b.off = 0;
    tracing::info!(
        pipelines = b.pipelines.len(),
        "the ray-tracing structure builder runs: all of its programs have host pipelines"
    );
    b.whole = true;
    true
}

/// Whether a console program can store to buffer memory: it has a buffer,
/// typed-buffer, scalar-memory, flat or global store or atomic, or code
/// that is not all known (an instruction of those kinds outside our table,
/// an indirect jump, code that does not decode). Stores to textures
/// (image instructions) and to the program's own scratch memory do not
/// count: neither reaches a buffer's host copy. After upstream #413,
/// which leaves scalar-memory stores out and counts image stores.
#[cfg(windows)]
fn stores(program: &xl_shader::NativeProgram) -> bool {
    use xl_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        let name = i.name();
        match i.encoding {
            Encoding::Mubuf
            | Encoding::Mtbuf
            | Encoding::Smem
            | Encoding::Flat
            | Encoding::Global => name.is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            }),
            Encoding::Sop1 => name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")),
            _ => false,
        }
    })
}

/// Whether a console program can store to memory through raw addresses
/// (`crate::memory`): a flat or global store or atomic, or code that does
/// not decode. The programs that only walk ray-tracing structures do not,
/// whatever they store through views.
#[cfg(windows)]
fn stores_by_address(program: &xl_shader::NativeProgram) -> bool {
    use xl_shader::gfx10::{Encoding, decode};
    let Ok(code) = decode(&program.code) else {
        return true;
    };
    code.iter().any(|i| {
        matches!(i.encoding, Encoding::Flat | Encoding::Global)
            && i.name().is_none_or(|n| {
                (n.contains("store") || n.contains("atomic")) && !n.contains("scratch")
            })
    })
}

#[repr(C)]
struct Pipeline {
    object: Object,
    packet: [u32; 8],
    /// Each used stage's container.
    shaders: Vec<Arc<Shader>>,
    /// Whether a list has bound it yet (its shaders are logged then).
    bound: std::sync::atomic::AtomicBool,
    /// What its host pipeline is made from, and the host pipeline once made
    /// (by a worker: the title may release the pipeline meanwhile).
    #[cfg(windows)]
    host: Arc<make::Pending>,
    /// One of the ray-tracing structure builder's ([`Builder`]).
    builder: bool,
    #[cfg(windows)]
    native: Option<Box<NativeGraphics>>,
    /// The console's render state (0x1c8 pipelines), and the Vulkan
    /// pipelines made.
    #[cfg(not(windows))]
    vk_state: Option<crate::vk::pipes::Fixed>,
    #[cfg(not(windows))]
    vk_inputs: Vec<crate::vk::pipes::Input>,
    #[cfg(not(windows))]
    vk: VkPipes,
}
const _: () = assert!(offset_of!(Pipeline, packet) == 0x10);

#[cfg(windows)]
struct NativeGraphics {
    key: u64,
    state: xl_shader::native::RenderState,
    fixed_triangle: bool,
    variants: OnceLock<Box<NativeVariant>>,
}

// Each cell belongs to the title pipeline. A command list can borrow one
// variant while another list adds or compiles a different target layout.
#[cfg(windows)]
struct NativeVariant {
    bound: host::Bound,
    made: Result<Arc<make::Pending>, &'static str>,
    next: OnceLock<Box<NativeVariant>>,
}

/// Stage names, in description order.
const GRAPHICS_STAGES: [&str; 5] = ["vertex", "pixel", "domain", "hull", "geometry"];

fn pipeline<'a>(this: This) -> &'a Pipeline {
    // SAFETY: the title passes one of our pipelines.
    unsafe { &*this.cast::<Pipeline>() }
}

/// A pipeline's shaders, `stage:hash` each (diagnostics).
pub(crate) fn describe(this: This) -> String {
    if this.is_null() {
        return "-".into();
    }
    pipeline(this).shaders.iter().map(|s| format!("{}:{}", s.stage, s.hash)).collect::<Vec<_>>().join("+")
}

/// List method: logs each pipeline's shaders the first time a list binds
/// it, so a run lists the shaders its frames need first.
pub(crate) fn bound(this: This) {
    if this.is_null() {
        return;
    }
    let p = pipeline(this);
    if p.bound.swap(true, std::sync::atomic::Ordering::Relaxed) {
        return;
    }
    let frame = crate::frame::current();
    for shader in &p.shaders {
        tracing::info!(pipeline = ?this, frame, stage = shader.stage, size = shader.container.len(), hash = %shader.hash, "first bind");
    }
}

/// The host pipeline of a title pipeline; `None` if one of its shaders does
/// not translate, the host refuses it, or it is still being made (its first
/// use starts that, see [`make`]).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn host_pipeline<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    if let Some(n) = &p.native {
        return make::ready(n.variants.get()?.made.as_ref().ok()?);
    }
    make::ready(&p.host)
}

#[cfg(windows)]
pub(crate) fn host_pipeline_for_dispatch<'a>(this: This) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    make::ready_for_dispatch(&pipeline(this).host)
}

#[cfg(windows)]
pub(crate) fn create_native_graphics(
    key: u64,
    vertex: &[u8],
    pixel: Option<&[u8]>,
    state: xl_shader::native::RenderState,
    fixed_triangle: bool,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let mut shaders = vec![shader("vertex", vertex)];
    shaders.extend(pixel.map(|ps| shader("pixel", ps)));
    let translates = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        shaders.iter().all(|s| s.translated().is_some())
    }));
    if !matches!(translates, Ok(true)) {
        return crate::object::E_NOTIMPL;
    }
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        host: Arc::new(make::Pending::without_host()),
        builder: false,
        native: Some(Box::new(NativeGraphics {
            key,
            state,
            fixed_triangle,
            variants: OnceLock::new(),
        })),
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out)
}

#[cfg(windows)]
pub(crate) fn fixed_triangle(this: This) -> bool {
    !this.is_null()
        && pipeline(this)
            .native
            .as_ref()
            .is_some_and(|n| n.fixed_triangle)
}

#[cfg(windows)]
pub(crate) fn host_pipeline_for_draw<'a>(
    this: This,
    bound: &host::Bound,
) -> Option<&'a host::HostPipeline> {
    if this.is_null() {
        return None;
    }
    let p = pipeline(this);
    let Some(n) = &p.native else {
        return make::ready(&p.host);
    };
    let variant = n.variant(&p.shaders, bound);
    make::ready(variant.made.as_ref().ok()?)
}

#[cfg(windows)]
impl NativeGraphics {
    fn variant(&self, shaders: &[Arc<Shader>], bound: &host::Bound) -> &NativeVariant {
        let mut cell = &self.variants;
        loop {
            let variant = cell.get_or_init(|| {
                Box::new(NativeVariant {
                    bound: bound.clone(),
                    made: self.make_variant(shaders, bound),
                    next: OnceLock::new(),
                })
            });
            if variant.bound == *bound {
                return variant;
            }
            cell = &variant.next;
        }
    }

    fn make_variant(
        &self,
        shaders: &[Arc<Shader>],
        bound: &host::Bound,
    ) -> Result<Arc<make::Pending>, &'static str> {
        use std::sync::atomic::Ordering;
        let state =
            host::GraphicsState::from_render_state(&self.state, bound).inspect_err(|why| {
                crate::device::NATIVE_GRAPHICS[1].fetch_add(1, Ordering::Relaxed);
                static SEEN: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                if !seen.contains(why) {
                    seen.push(*why);
                    tracing::warn!(
                        key = format_args!("{:016x}", self.key),
                        "0x1c8 target state refused: {why}"
                    );
                }
            })?;
        let pending = Arc::new(make::Pending::new(shaders.to_vec(), Some(Box::new(state))));
        make::early(&pending, false);
        crate::device::NATIVE_GRAPHICS[0].fetch_add(1, Ordering::Relaxed);
        tracing::info!(
            key = format_args!("{:016x}", self.key),
            ?bound,
            "queued native graphics variant"
        );
        Ok(pending)
    }
}

/// Host pipelines queued and not made yet.
#[cfg(windows)]
pub(crate) fn making() -> u64 {
    make::waiting()
}

/// Draws and dispatches dropped since the last [`take_drops`], by reason
/// (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
static DROPS: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);

/// Shader hashes as printed in the pipeline diagnostics.
#[cfg(all(windows, feature = "diagnostics"))]
fn parse_skip_hashes(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(str::trim)
        .filter(|hash| !hash.is_empty())
        .filter_map(|hash| {
            if hash.len() == 16 && hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
                Some(hash.to_ascii_lowercase())
            } else {
                tracing::warn!(
                    hash,
                    "VICTORY_SKIP_PIPELINES expects 16-digit shader hashes"
                );
                None
            }
        })
        .collect()
}

#[cfg(all(windows, feature = "diagnostics"))]
fn skipped_shader(p: &Pipeline) -> Option<&str> {
    static HASHES: OnceLock<Vec<String>> = OnceLock::new();
    let hashes = HASHES.get_or_init(|| {
        let value = std::env::var("VICTORY_SKIP_PIPELINES").unwrap_or_default();
        parse_skip_hashes(&value)
    });
    if hashes.is_empty() {
        return None;
    }
    p.shaders
        .iter()
        .find(|shader| hashes.contains(&shader.hash))
        .map(|shader| shader.hash.as_str())
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn is_skipped(this: This) -> bool {
    !this.is_null() && skipped_shader(pipeline(this)).is_some()
}

/// Counts a draw or dispatch of `this` intentionally skipped or dropped
/// for want of a host pipeline (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_drop(this: This) {
    let why = if this.is_null() {
        Some("no pipeline set".to_owned())
    } else {
        let p = pipeline(this);
        skipped_shader(p)
            .map(|hash| format!("skipped shader {hash}"))
            .or_else(|| make::missing(&p.host))
    };
    if let Some(why) = why {
        note_why(why);
    }
}

/// Counts a draw or dispatch dropped for `why` (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn note_why(why: String) {
    crate::capture::op(0, || format!("DROPPED {why}"));
    let mut drops = DROPS.lock().unwrap_or_else(|e| e.into_inner());
    *drops
        .get_or_insert_with(HashMap::new)
        .entry(why)
        .or_default() += 1;
}

/// The drops counted since the last call, most first (diagnostics).
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn take_drops() -> Vec<(String, u64)> {
    let drops = DROPS.lock().unwrap_or_else(|e| e.into_inner()).take();
    let mut drops: Vec<(String, u64)> = drops.into_iter().flatten().collect();
    // Frame reports only show the first 40 reasons. Keep ties ordered so
    // a HashMap iteration order change cannot change which reasons appear.
    drops.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    drops
}

/// The stage's container, if it has one.
fn copy(stage: &'static str, code: &Bytecode) -> Option<Arc<Shader>> {
    if code.code.is_null() || code.size == 0 {
        return None;
    }
    // SAFETY: the title passes `size` bytes of shader code.
    Some(shader(stage, unsafe {
        std::slice::from_raw_parts(code.code, code.size)
    }))
}

fn hand_out(
    shaders: Vec<Arc<Shader>>,
    #[cfg(windows)] graphics: Option<Box<host::GraphicsState>>,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::trace!(?shaders, "pipeline state");
    #[cfg(windows)]
    let host = Arc::new(make::Pending::new(shaders.clone(), graphics));
    #[cfg(windows)]
    {
        known::note(host.key(), &shaders, host.graphics.as_deref());
        if let Some(g) = host.graphics.as_deref()
            && let Some(state) = variants::alternate(
                g,
                shaders.len() == 2 && shaders[0].stage == "mesh" && shaders[1].stage == "pixel",
            )
        {
            let v = make::Pending::new(shaders.clone(), Some(Box::new(state)));
            known::note(v.key(), &shaders, v.graphics.as_deref());
        }
    }
    let builder = of_builder(&shaders);
    if builder {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        tracing::info!(n, hash = %shaders[0].hash, "a pipeline of the ray-tracing structure builder (off unless XEL_BVH_BUILDER=1)");
    }
    #[cfg(windows)]
    make::early(
        &host,
        !builder && shaders.len() == 1 && shaders[0].stage == "compute",
    );
    #[cfg(windows)]
    if builder {
        // Another stage: the group is looked at again at its next dispatch.
        let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
        b.pipelines.push(host.clone());
        b.whole = false;
    }
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        #[cfg(windows)]
        host,
        builder,
        #[cfg(windows)]
        native: None,
        #[cfg(not(windows))]
        vk_state: None,
        vk_inputs: Vec::new(),
        #[cfg(not(windows))]
        vk: Mutex::new(Vec::new()),
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    let hr = object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out);
    #[cfg(not(windows))]
    if builder && hr >= 0 && !out.is_null() {
        // SAFETY: just handed out.
        let this = unsafe { *out } as usize;
        let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
        b.pipelines.push(this);
        b.whole = false;
        drop(b);
        // Made from now (the title makes them long before its first build):
        // no build may be left out, not even the first.
        let _ = vk_pipe(this as This, None, Wait::Up(std::time::Duration::ZERO));
    }
    hr
}

/// Whether every stage of a console pipeline translates. A console
/// pipeline is said yes to only then: told no (E_NOTIMPL), the title makes
/// the same pipeline through the standard D3D12 path instead, while a yes
/// whose stages fail later would drop all of its work.
#[cfg(not(windows))]
fn all_translate(shaders: &[Arc<Shader>]) -> bool {
    let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| shaders.iter().all(|s| s.host().is_some())));
    let ok = matches!(ok, Ok(true));
    if !ok {
        DECLINED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let n = DECLINED.load(std::sync::atomic::Ordering::Relaxed);
        if n <= 4 || n.is_power_of_two() {
            let stages: Vec<&str> = shaders.iter().map(|s| s.stage).collect();
            tracing::info!(n, ?stages, "a console pipeline declined: a stage does not translate (the title falls back to its D3D12 pipeline)");
        }
    }
    ok
}

#[cfg(not(windows))]
static DECLINED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A 0x1c8 pipeline (Vulkan backend): its stages and render state.
#[cfg(not(windows))]
pub(crate) fn create_native_graphics(
    _key: u64,
    vertex: &[u8],
    pixel: Option<&[u8]>,
    state: xl_shader::native::RenderState,
    _fixed_triangle: bool,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let mut shaders = vec![shader("vertex", vertex)];
    shaders.extend(pixel.map(|ps| shader("pixel", ps)));
    if !all_translate(&shaders) {
        return crate::object::E_NOTIMPL;
    }
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        builder: false,
        vk_state: Some(crate::vk::pipes::Fixed::from_console(&state)),
        vk_inputs: Vec::new(),
        vk: Mutex::new(Vec::new()),
        shaders,
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    let hr = object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out);
    if hr >= 0 && !out.is_null() {
        // SAFETY: just handed out.
        prebuild(unsafe { *out }, created::Source::Console(state));
    }
    hr
}

/// Device method.
pub(crate) extern "win64" fn create_graphics(
    _: This,
    desc: *const GraphicsHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let stages = GRAPHICS_STAGES.iter().zip(&desc.stages);
    let shaders = stages.filter_map(|(s, c)| copy(s, c)).collect();
    #[cfg(not(windows))]
    let fixed = {
        let mut bytes = [0u8; 664];
        let ok = crate::host::read_into((desc as *const GraphicsHead).cast(), &mut bytes);
        if ok && std::env::var_os("XEL_VK_PIPES").is_some() {
            let words: Vec<String> = bytes.chunks(8).map(|c| format!("{:x}", u64::from_le_bytes(c.try_into().unwrap_or_default()))).collect();
            tracing::info!("vulkan: a PC graphics description (u64s): {}", words.join(" "));
        }
        ok.then_some(bytes)
    };
    #[cfg(not(windows))]
    let (fixed, desc_bytes) = (fixed.map(|b| crate::vk::pipes::Fixed::from_pc(&b)), fixed);
    #[cfg(not(windows))]
    let inputs = crate::vk::pipes::Input::read_layout((desc as *const GraphicsHead).cast::<u8>().wrapping_add(560));
    let hr = hand_out(
        shaders,
        #[cfg(windows)]
        None,
        iid,
        out,
    );
    #[cfg(not(windows))]
    if hr >= 0 && !out.is_null() {
        // SAFETY: just handed out: one of our pipelines, not yet shared.
        unsafe {
            let p = &mut *(*out).cast_mut().cast::<Pipeline>();
            p.vk_state = fixed;
            p.vk_inputs = inputs;
        }
        let source = desc_bytes.map_or(created::Source::Plain, |b| created::Source::Pc(Box::new(b)));
        // SAFETY: as above.
        prebuild(unsafe { *out }, source);
    }
    hr
}

/// Device method.
pub(crate) extern "win64" fn create_compute(
    _: This,
    desc: *const ComputeHead,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    let hr = hand_out(
        copy("compute", &desc.stage).into_iter().collect(),
        #[cfg(windows)]
        None,
        iid,
        out,
    );
    #[cfg(not(windows))]
    if hr >= 0 && !out.is_null() {
        // SAFETY: just handed out.
        prebuild(unsafe { *out }, created::Source::Compute);
    }
    hr
}

pub(crate) fn create_compute_from(container: &[u8], iid: *const Iid, out: *mut This) -> HRESULT {
    let shaders = vec![shader("compute", container)];
    #[cfg(not(windows))]
    if !all_translate(&shaders) {
        return crate::object::E_NOTIMPL;
    }
    let hr = hand_out(
        shaders,
        #[cfg(windows)]
        None,
        iid,
        out,
    );
    #[cfg(not(windows))]
    if hr >= 0 && !out.is_null() {
        // SAFETY: just handed out.
        prebuild(unsafe { *out }, created::Source::Compute);
    }
    hr
}

#[cfg(windows)]
pub(crate) fn create_probe(key: u64, iid: *const Iid, out: *mut This) -> HRESULT {
    let pipeline = Box::new(Pipeline {
        object: Object::new(&FUNCTIONS),
        packet: [0; 8],
        host: Arc::new(make::Pending::without_host()),
        builder: false,
        native: None,
        shaders: Vec::new(),
        bound: std::sync::atomic::AtomicBool::new(false),
    });
    let hr = object::hand_out(PIPELINE, pipeline, iid, &PIPELINE_IIDS, out);
    if hr >= 0 && !out.is_null() {
        let made = unsafe { *out } as usize;
        PROBES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(made, (key, Vec::new()));
        ANY_PROBE.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    hr
}

#[cfg(windows)]
static PROBES: std::sync::Mutex<std::collections::BTreeMap<usize, (u64, Vec<String>)>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());
#[cfg(windows)]
static ANY_PROBE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(windows)]
pub(crate) fn is_probe(this: This) -> bool {
    ANY_PROBE.load(std::sync::atomic::Ordering::Relaxed)
        && PROBES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&(this as usize))
}

#[cfg(windows)]
pub(crate) fn probe_note(this: This, state: impl FnOnce() -> String) {
    let mut probes = PROBES.lock().unwrap_or_else(|e| e.into_inner());
    let Some((key, seen)) = probes.get_mut(&(this as usize)) else {
        return;
    };
    if seen.len() >= 4 {
        return;
    }
    let state = state();
    if seen.contains(&state) {
        return;
    }
    tracing::info!("P.4 probe 1c8_{key:016x}: {state}");
    seen.push(state);
}

/// Device method 0x1f0: the plain compute description plus console
/// extensions `(desc, extension count, extensions, iid, out)`.
/// shortcut: the extensions (console shader settings) are ignored, as is
/// the rest of the description.
pub(crate) extern "win64" fn create_compute_x(
    this: This,
    desc: *const ComputeHead,
    _extensions: u32,
    _extended: *const u8,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    create_compute(this, desc, iid, out)
}

/// A pipeline described as a stream: its size and the subobjects, each a
/// type then its data, padded to 8 bytes.
#[repr(C)]
pub(crate) struct StreamDesc {
    size: usize,
    stream: *const u8,
}

/// A subobject type's size (type included), and the stage it is if it is a
/// shader. The console numbers amplification and mesh shaders 23 and 24
/// (PC: 24 and 25); its own types from 25 on are not sized yet.
fn subobject(kind: u32) -> Option<(usize, Option<&'static str>)> {
    let stage = |name| Some((24, Some(name)));
    match kind {
        1 => stage("vertex"),
        2 => stage("pixel"),
        3 => stage("domain"),
        4 => stage("hull"),
        5 => stage("geometry"),
        6 => stage("compute"),
        23 => stage("amplification"),
        24 => stage("mesh"),
        0 => Some((16, None)),
        12 | 19 => Some((24, None)),
        7 | 15 => Some((40, None)),
        8 => Some((336, None)),
        10 => Some((48, None)),
        11 => Some((56, None)),
        17 => Some((16, None)),
        21 => Some((64, None)),
        22 => Some((32, None)),
        9 | 13 | 14 | 16 | 18 | 20 => Some((8, None)),
        _ => None,
    }
}

/// Device method: a pipeline from a stream; the shaders are kept, and the
/// graphics state for the host pipeline.
pub(crate) extern "win64" fn create_stream(
    _: This,
    desc: *const StreamDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if desc.stream.is_null() {
        return E_INVALIDARG;
    }
    let mut shaders = Vec::new();
    #[cfg(windows)]
    let mut graphics = host::GraphicsState::default();
    // The graphics state as a `D3D12_GRAPHICS_PIPELINE_STATE_DESC`'s bytes
    // (what `Fixed::from_pc` reads), from D3D12's defaults.
    #[cfg(not(windows))]
    let mut pc = {
        let mut d = [0u8; 664];
        fn put(d: &mut [u8], o: usize, v: u32) {
            d[o..o + 4].copy_from_slice(&v.to_le_bytes());
        }
        for t in 0..8 {
            let at = 136 + 40 * t;
            for (k, v) in [(8, 2), (12, 1), (16, 1), (20, 2), (24, 1), (28, 1), (32, 4)] {
                put(&mut d, at + k, v);
            }
            d[at + 36] = 15;
        }
        put(&mut d, 460, 3); // solid
        put(&mut d, 464, 3); // cull back
        put(&mut d, 484, 1); // depth clip
        put(&mut d, 504, 1); // depth on
        put(&mut d, 508, 1); // writes all
        put(&mut d, 512, 2); // less
        d[520] = 0xff;
        d[521] = 0xff;
        for face in [524, 540] {
            for k in 0..3 {
                put(&mut d, face + 4 * k, 1);
            }
            put(&mut d, face + 12, 8);
        }
        d
    };
    #[cfg(not(windows))]
    let mut layout_at: Option<[u8; 16]> = None;
    let mut at = 0;
    while at + 8 <= desc.size {
        // SAFETY: inside the stream the title passes.
        let kind = unsafe { desc.stream.add(at).cast::<u32>().read_unaligned() };
        let Some((size, stage)) = subobject(kind) else {
            tracing::warn!(
                kind,
                at,
                "pipeline subobject of unknown size; the rest is ignored"
            );
            break;
        };
        if let Some(stage) = stage {
            // SAFETY: a shader subobject has its bytecode at +8.
            let code = unsafe { &*desc.stream.add(at + 8).cast::<Bytecode>() };
            shaders.extend(copy(stage, code));
        }
        #[cfg(windows)]
        // SAFETY: a whole subobject of this kind lies at `at`.
        unsafe {
            graphics.read(kind, desc.stream.add(at))
        };
        #[cfg(not(windows))]
        {
            // SAFETY: a whole subobject of this kind lies at `at`.
            let sub = unsafe { std::slice::from_raw_parts(desc.stream.add(at), size) };
            match kind {
                8 => pc[128..128 + 328].copy_from_slice(&sub[4..332]),
                10 => pc[460..460 + 44].copy_from_slice(&sub[4..48]),
                11 => pc[504..504 + 52].copy_from_slice(&sub[4..56]),
                21 => pc[504..504 + 52].copy_from_slice(&sub[4..56]),
                12 => layout_at = sub[8..24].try_into().ok(),
                // The declared target formats, where a description has
                // them (`created` builds for them before the first draw).
                15 => {
                    // D3D12_RT_FORMAT_ARRAY: the formats, then their count.
                    pc[588..620].copy_from_slice(&sub[4..36]);
                    pc[584..588].copy_from_slice(&sub[36..40]);
                }
                16 => pc[620..624].copy_from_slice(&sub[4..8]),
                _ => {}
            }
        }
        at += size;
    }
    #[cfg(not(windows))]
    let inputs = layout_at.map_or_else(Vec::new, |l| crate::vk::pipes::Input::read_layout(l.as_ptr()));
    let hr = hand_out(
        shaders,
        #[cfg(windows)]
        Some(Box::new(graphics)),
        iid,
        out,
    );
    #[cfg(not(windows))]
    if hr >= 0 && !out.is_null() {
        // SAFETY: just handed out: one of our pipelines, not yet shared.
        unsafe {
            let p = &mut *(*out).cast_mut().cast::<Pipeline>();
            p.vk_state = Some(crate::vk::pipes::Fixed::from_pc(&pc));
            p.vk_inputs = inputs;
        }
        // SAFETY: as above.
        prebuild(unsafe { *out }, created::Source::Pc(Box::new(pc)));
    }
    hr
}

extern "win64" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &PIPELINE_IIDS).then_some(this);
    object::answer(PIPELINE, iid, found, out)
}
extern "win64" fn release(this: This) -> u32 {
    #[cfg(not(windows))]
    let builder = !this.is_null() && pipeline(this).builder;
    let left = object::release_boxed::<Pipeline>(this);
    #[cfg(not(windows))]
    if builder && left == 0 {
        let mut b = BUILDER.lock().unwrap_or_else(|e| e.into_inner());
        b.pipelines.retain(|&p| p != this as usize);
    }
    #[cfg(windows)]
    if left == 0 && ANY_PROBE.load(std::sync::atomic::Ordering::Relaxed) {
        PROBES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&(this as usize));
    }
    left
}

/// IUnknown 3, object 4, device child 1, pipeline 3.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<PIPELINE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};

#[cfg(any(windows, test))]
mod flush;
#[cfg(not(windows))]
pub(crate) mod created;
#[cfg(not(windows))]
pub(crate) mod wait;
#[cfg(windows)]
pub(crate) mod host;
#[cfg(windows)]
pub mod known;
#[cfg(windows)]
mod library;
#[cfg(windows)]
mod make;
#[cfg(windows)]
mod prepared;
#[cfg(windows)]
mod variants;

/// Lets the pipeline library's mapped file go from memory when no pipeline
/// has loaded for a while (`library::trim`); called by the host's sweep.
#[cfg(windows)]
pub(crate) fn trim_library() {
    library::trim();
}

/// The pipeline library's part of the report when the host device is
/// removed (`library::removal_note`).
#[cfg(windows)]
pub(crate) fn library_removal_note() -> String {
    library::removal_note()
}

/// Keeps compiled host pipelines, and the list of title pipelines to start
/// early, in `dir` (a folder of the cache) across runs.
#[cfg(windows)]
pub fn use_pipeline_cache(dir: std::path::PathBuf) {
    library::use_pipeline_cache(dir);
}

/// Saves the pipeline cache now if anything was added (at the end of a run).
#[cfg(windows)]
pub fn save_pipeline_cache() {
    library::save(true);
    known::flush();
}

#[cfg(test)]
mod tests {
    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn skip_hashes_accepts_full_hashes_only() {
        assert!(super::parse_skip_hashes(" , ").is_empty());
        assert_eq!(
            super::parse_skip_hashes(" 0123456789ABCDEF, 0123456789abcde, xyz, 0011223344556677,"),
            ["0123456789abcdef", "0011223344556677"]
        );
    }

    use super::*;
    use crate::object::{S_OK, slot};

    fn shaders(p: This) -> Vec<(&'static str, Vec<u8>)> {
        pipeline(p)
            .shaders
            .iter()
            .map(|s| (s.stage, s.container.clone()))
            .collect()
    }

    #[test]
    fn pipelines_keep_their_shaders() {
        let (vs, ps) = ([1u8, 2, 3], [4u8; 5]);
        let none = || Bytecode {
            code: std::ptr::null(),
            size: 0,
        };
        let desc = GraphicsHead {
            root: std::ptr::null(),
            stages: [
                Bytecode {
                    code: vs.as_ptr(),
                    size: vs.len(),
                },
                Bytecode {
                    code: ps.as_ptr(),
                    size: ps.len(),
                },
                none(),
                none(),
                none(),
            ],
        };
        let mut p = std::ptr::null();
        assert_eq!(
            create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p),
            S_OK
        );
        assert_eq!(
            shaders(p),
            [("vertex", vs.to_vec()), ("pixel", ps.to_vec())]
        );
        // A second pipeline with the same pixel shader shares its container.
        let mut q = std::ptr::null();
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut q);
        assert!(Arc::ptr_eq(
            &pipeline(p).shaders[1],
            &pipeline(q).shaders[1]
        ));
        assert_eq!(slot::<extern "win64" fn(This) -> u32>(p, 0x10)(p), 0);
    }

    /// The stream layout the title builds (title+0x86f090): root
    /// signature, five shader slots (the first a mesh shader), blend, sample
    /// mask, rasterizer, depth-stencil 1, sample description, input layout,
    /// topology, render target and depth formats: 0x2b0 bytes.
    #[test]
    fn streams_yield_their_shaders() {
        let (ms, ps) = ([9u8; 7], [4u8; 5]);
        let mut stream = vec![0u8; 0x2b0];
        let mut put = |at: usize, v: u64| stream[at..at + 8].copy_from_slice(&v.to_le_bytes());
        for (at, kind) in [
            (0x10, 24),
            (0x28, 2),
            (0x40, 3),
            (0x58, 4),
            (0x70, 5),
            (0x88, 8),
            (0x1d8, 9),
            (0x1e0, 10),
            (0x210, 21),
            (0x250, 17),
            (0x260, 12),
            (0x278, 14),
            (0x280, 15),
            (0x2a8, 16),
        ] {
            put(at, kind);
        }
        put(0x18, ms.as_ptr() as u64);
        put(0x20, ms.len() as u64);
        put(0x30, ps.as_ptr() as u64);
        put(0x38, ps.len() as u64);
        // Topology type 3 (triangles), one render target of format 28.
        put(0x278, 14 | 3 << 32);
        put(0x280, 15 | 28 << 32);
        put(0x2a0, 1 << 32);
        let desc = StreamDesc {
            size: stream.len(),
            stream: stream.as_ptr(),
        };
        let mut p = std::ptr::null();
        let hr = create_stream(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut p);
        assert_eq!(hr, S_OK);
        assert_eq!(shaders(p), [("mesh", ms.to_vec()), ("pixel", ps.to_vec())]);
        #[cfg(windows)]
        {
            let g = pipeline(p).host.graphics.as_deref().unwrap();
            assert_eq!(g.topology.0, 3);
            assert_eq!(
                (g.targets.NumRenderTargets, g.targets.RTFormats[0].0),
                (1, 28)
            );
        }
    }
}
