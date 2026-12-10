//! `xel-linux shaders <game folder>`: every console shader of a title through
//! `xl-shader` (GFX10 → DXIL) and `xl-spirv` (DXIL → SPIR-V), each module
//! checked with `spirv-val --target-env vulkan1.3`, and what failed where
//! counted by reason.
//!
//! The corpus is found as VIctoria's `victory translate` finds it: every file
//! of the folder up to 2 GiB, the SGD5 records in it (`shaders.rpf`) and any
//! DXBC container stored as is (the executable); containers whose code is
//! the same are translated once.

mod sgd5;

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Result, bail};
use xl_shader::emit::{self, HostShader, ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use xl_shader::{Container, FourCC, HwStage, NativeProgram, ShaderError, io, native_programs, resource, structure};
use xl_spirv::{HeapMapper, Options, ResourceClass};

/// Files above this size are skipped (read whole), as in VIctoria.
pub(crate) const MAX_FILE: u64 = 2 << 30;

#[derive(clap::Args)]
pub struct Args {
    /// The title's folder.
    game: PathBuf,
    /// Stop after this many distinct containers.
    #[arg(long)]
    limit: Option<usize>,
    /// Write each SPIR-V module here (`<hash>_<stage>.spv`; with the DXIL
    /// next to it when spirv-val refuses it). Game-derived: keep it out of
    /// any repository.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Worker threads (default: all cores).
    #[arg(long)]
    jobs: Option<usize>,
    /// The host's largest subgroup (wave) size; the smallest is 32.
    #[arg(long, default_value_t = 64)]
    max_wave: u32,
    /// Translate as for AMD RDNA hardware (VIctoria's `VICTORY_HOST_RDNA=1`).
    #[arg(long)]
    rdna: bool,
    /// Skip spirv-val.
    #[arg(long)]
    no_validate: bool,
    /// Example shaders listed per failure group.
    #[arg(long, default_value_t = 1)]
    examples: usize,
    /// Only write each container here as `<hash>.cdxil` (the hash the logs
    /// name), translating nothing. Game-derived: keep it out of any
    /// repository.
    #[arg(long)]
    save: Option<PathBuf>,
    /// Translate as the Vulkan runtime does: view indices clamped to its
    /// heaps' null slot, and with `--slot-index`, views picked through its
    /// heaps' tables of slot indices (`XEL_VK_SLOT_INDEX`).
    #[arg(long)]
    vulkan_heaps: bool,
    /// See `--vulkan-heaps`.
    #[arg(long)]
    slot_index: bool,
}

/// A container in a file: as is, or packed in an SGD5 record.
pub(crate) enum Source<'a> {
    Raw { offset: usize, data: &'a [u8] },
    Packed(sgd5::Record<'a>),
}

impl Source<'_> {
    pub(crate) fn bytes(&self) -> Option<Cow<'_, [u8]>> {
        match self {
            Source::Raw { data, .. } => Some(Cow::Borrowed(data)),
            Source::Packed(r) => r.unpack().map(Cow::Owned),
        }
    }

    fn label(&self) -> String {
        match self {
            Source::Raw { offset, .. } => format!("@{offset:#x}"),
            Source::Packed(r) => format!("@{:#x} {}", r.offset, r.name.unwrap_or("?")),
        }
    }
}

pub(crate) fn sources(data: &[u8]) -> Vec<Source<'_>> {
    let mut out: Vec<Source<'_>> = Vec::new();
    if sgd5::is_sgd5(data) {
        out.extend(sgd5::records(data).map(Source::Packed));
    }
    out.extend(
        memchr::memmem::find_iter(data, b"DXBC")
            .filter(|&offset| Container::parse(&data[offset..]).is_ok())
            .map(|offset| Source::Raw {
                offset,
                data: &data[offset..],
            }),
    );
    out
}

/// Failures of one kind: how many, and the first few.
#[derive(Default)]
struct Group {
    n: usize,
    examples: Vec<String>,
}

#[derive(Default)]
struct Tally {
    containers: usize,
    duplicates: usize,
    programs: usize,
    /// Per stage: programs reaching emission, emitted to DXIL, to SPIR-V,
    /// passing spirv-val.
    stages: BTreeMap<String, [usize; 4]>,
    /// Translator refusals (GFX10 → DXIL), dxil-spirv failures, spirv-val
    /// failures, by reason.
    refused: BTreeMap<String, Group>,
    spirv_failed: BTreeMap<String, Group>,
    val_failed: BTreeMap<String, Group>,
    /// Modules with a required wave size, by size.
    waves: BTreeMap<String, usize>,
    words: usize,
}

impl Tally {
    fn add(map: &mut BTreeMap<String, Group>, reason: String, example: impl FnOnce() -> String, keep: usize) {
        let g = map.entry(reason).or_default();
        g.n += 1;
        if g.examples.len() < keep {
            g.examples.push(example());
        }
    }

    fn merge(&mut self, o: Tally, keep: usize) {
        self.containers += o.containers;
        self.duplicates += o.duplicates;
        self.programs += o.programs;
        self.words += o.words;
        for (k, v) in o.stages {
            let s = self.stages.entry(k).or_default();
            for i in 0..4 {
                s[i] += v[i];
            }
        }
        for (k, v) in o.waves {
            *self.waves.entry(k).or_default() += v;
        }
        for (mine, theirs) in [
            (&mut self.refused, o.refused),
            (&mut self.spirv_failed, o.spirv_failed),
            (&mut self.val_failed, o.val_failed),
        ] {
            for (k, g) in theirs {
                let m = mine.entry(k).or_default();
                m.n += g.n;
                for e in g.examples {
                    if m.examples.len() < keep {
                        m.examples.push(e);
                    }
                }
            }
        }
    }
}

struct Run<'a> {
    args: &'a Args,
    opts: Options,
    seen: Mutex<HashSet<blake3::Hash>>,
    taken: AtomicUsize,
}

pub fn run(args: Args) -> Result<()> {
    if let Some(out) = &args.out {
        refuse_inside_repo(out)?;
        std::fs::create_dir_all(out)?;
    }
    if !args.no_validate {
        // Fails here, not once per shader, when spirv-val is missing.
        if xl_spirv::validate(&[], &Options::default())?.is_none() {
            bail!("spirv-val not found (set SPIRV_VAL or pass --no-validate)");
        }
    }
    emit::set_host_max_wave(args.max_wave);
    emit::set_host_rdna(args.rdna);
    if args.vulkan_heaps || args.slot_index {
        // As `xl_gpu`'s Vulkan heaps: the null slot last, the table's view
        // before it.
        emit::set_view_heap_limit(emit::VIEW_SLOTS_MAX - 1);
        emit::set_slot_index(if args.slot_index { emit::VIEW_SLOTS_MAX - 2 } else { 0 });
    }
    let r = Run {
        args: &args,
        opts: Options {
            subgroup_min: 32.min(args.max_wave),
            subgroup_max: args.max_wave,
            ..Options::default()
        },
        seen: Mutex::new(HashSet::new()),
        taken: AtomicUsize::new(0),
    };
    let threads = args
        .jobs
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let keep = args.examples;
    let total = Mutex::new(Tally::default());
    let started = std::time::Instant::now();
    let mut files = 0usize;
    'walk: for entry in walkdir::WalkDir::new(&args.game).sort_by_file_name() {
        let Ok(entry) = entry else { continue };
        if !entry.file_type().is_file() || entry.metadata().map_or(0, |m| m.len()) > MAX_FILE {
            continue;
        }
        let Ok(data) = std::fs::read(entry.path()) else {
            continue;
        };
        files += 1;
        let jobs = sources(&data);
        if jobs.is_empty() {
            continue;
        }
        eprintln!("{}: {} containers", entry.path().display(), jobs.len());
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..threads.min(jobs.len()) {
                s.spawn(|| {
                    let mut t = Tally::default();
                    while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        if !r.container(job, entry.path(), &mut t) {
                            break;
                        }
                    }
                    lock(&total).merge(t, keep);
                });
            }
        });
        if args.limit.is_some_and(|l| r.taken.load(Ordering::Relaxed) >= l) {
            break 'walk;
        }
    }
    let t = total.into_inner().unwrap_or_else(|e| e.into_inner());
    report(&t, files, started.elapsed());
    Ok(())
}

impl Run<'_> {
    /// One container; `false` once the limit is reached.
    fn container(&self, source: &Source, path: &Path, t: &mut Tally) -> bool {
        let keep = self.args.examples;
        let Some(bytes) = source.bytes() else {
            Tally::add(&mut t.refused, "corrupt record".into(), || format!("{}{}", path.display(), source.label()), keep);
            return true;
        };
        let hash = blake3::hash(&bytes).to_hex()[..16].to_owned();
        if let Some(dir) = &self.args.save {
            // Cut to the size the header gives, as `warm` does: the bytes the
            // title hands over, which the logs' hash names.
            let size = bytes.get(24..28).map_or(bytes.len(), |s| u32::from_le_bytes(s.try_into().unwrap()) as usize);
            let exact = bytes.get(..size).unwrap_or(&bytes);
            let hash = blake3::hash(exact).to_hex()[..16].to_owned();
            let _ = std::fs::create_dir_all(dir);
            let _ = std::fs::write(dir.join(format!("{hash}.cdxil")), exact);
            t.containers += 1;
            return true;
        }
        let Ok(container) = Container::parse(&bytes) else {
            t.containers += 1;
            Tally::add(&mut t.refused, "no DXIL part (SM5 or older)".into(), || format!("{} #{hash}", source.label()), keep);
            return true;
        };
        let Some(dxil) = container.part(FourCC::DXIL).or(container.part(FourCC::ACCC)).map(|p| p.data) else {
            t.containers += 1;
            Tally::add(&mut t.refused, "no DXIL part (SM5 or older)".into(), || format!("{} #{hash}", source.label()), keep);
            return true;
        };
        if !lock(&self.seen).insert(blake3::hash(dxil)) {
            t.containers += 1;
            t.duplicates += 1;
            return true;
        }
        if let Some(limit) = self.args.limit
            && self.taken.fetch_add(1, Ordering::Relaxed) >= limit
        {
            return false;
        }
        t.containers += 1;
        let example = || format!("{} #{hash}", source.label());
        let programs = match native_programs(dxil) {
            Ok(p) => p,
            Err(e) => {
                Tally::add(&mut t.refused, e.to_string(), example, keep);
                return true;
            }
        };
        for p in programs {
            t.programs += 1;
            let stage = format!("{:?}", p.stage);
            let label = || format!("{} {stage}", example());
            let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| to_dxil(&container, &p)));
            let shader = match caught {
                Ok(Ok(Some(s))) => s,
                // Stages VIctoria does not emit on their own (merged
                // geometry/tessellation halves).
                Ok(Ok(None)) => continue,
                Ok(Err((emitting, reason))) => {
                    if emitting {
                        t.stages.entry(stage.clone()).or_default()[0] += 1;
                    }
                    Tally::add(&mut t.refused, reason, label, keep);
                    continue;
                }
                Err(panic) => {
                    let msg = panic
                        .downcast_ref::<String>()
                        .map(String::as_str)
                        .or_else(|| panic.downcast_ref::<&str>().copied())
                        .unwrap_or("?");
                    Tally::add(&mut t.refused, format!("translator panicked: {}", first_line(msg)), label, keep);
                    continue;
                }
            };
            let counts = t.stages.entry(stage.clone()).or_default();
            counts[0] += 1;
            counts[1] += 1;
            self.spirv(&shader, &hash, &stage, t, &label);
        }
        true
    }

    fn spirv(&self, shader: &HostShader, hash: &str, stage: &str, t: &mut Tally, label: &dyn Fn() -> String) {
        let keep = self.args.examples;
        let (mapper, opts) = mapping(shader, &self.opts, hash);
        let s = match xl_spirv::translate(&shader.dxil, &opts, &mapper) {
            Ok(s) => s,
            Err(e) => {
                Tally::add(&mut t.spirv_failed, normalize(first_line(&e)), label, keep);
                return;
            }
        };
        t.stages.entry(stage.to_owned()).or_default()[2] += 1;
        t.words += s.words.len();
        if let Some((lo, hi)) = s.wave_size {
            let k = if lo == hi { format!("{lo}") } else { format!("{lo}-{hi}") };
            *t.waves.entry(k).or_default() += 1;
        }
        let name = format!("{hash}_{stage}");
        if let Some(out) = &self.args.out {
            let bytes: Vec<u8> = s.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let _ = std::fs::write(out.join(format!("{name}.spv")), bytes);
        }
        if self.args.no_validate {
            return;
        }
        match xl_spirv::validate(&s.words, &opts) {
            Ok(Some(Ok(()))) => t.stages.entry(stage.to_owned()).or_default()[3] += 1,
            Ok(Some(Err(text))) => {
                let first = text
                    .lines()
                    .find(|l| l.starts_with("error"))
                    .unwrap_or_else(|| text.lines().next().unwrap_or("(no output)"));
                Tally::add(&mut t.val_failed, normalize(first), label, keep);
                if let Some(out) = &self.args.out {
                    let _ = std::fs::write(out.join(format!("{name}.dxil")), &shader.dxil);
                    let _ = std::fs::write(out.join(format!("{name}.val.txt")), &text);
                }
            }
            Ok(None) => Tally::add(&mut t.val_failed, "spirv-val not found".into(), label, keep),
            Err(e) => Tally::add(&mut t.val_failed, format!("running spirv-val: {e}"), label, keep),
        }
    }
}

/// One console program to DXIL, the stages as VIctoria's `translate` runs
/// them. `Ok(None)`: a stage it does not emit; `Err((reached emission,
/// reason))`.
fn to_dxil(container: &Container, p: &NativeProgram) -> Result<Option<HostShader>, (bool, String)> {
    let program = xl_shader::spill::build(p).map_err(|e| {
        (
            false,
            match e {
                ShaderError::Unsupported { what, .. } => format!("unsupported: {what}"),
                e => e.to_string(),
            },
        )
    })?;
    let structured = structure::structure(&program);
    let res = resource::track(&program, &p.layout, p.stage, structured.as_ref().ok()).map_err(|e| {
        (
            false,
            match e {
                ShaderError::Unsupported { what, .. } => format!("resources: {what}"),
                e => e.to_string(),
            },
        )
    })?;
    if !matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms) {
        return Ok(None);
    }
    let raised = io::raise(&program, p).map_err(|e| {
        (
            false,
            match e {
                ShaderError::Unsupported { what, .. } => format!("I/O: {what}"),
                e => e.to_string(),
            },
        )
    })?;
    let st = structured.map_err(|e| {
        (
            false,
            match e {
                ShaderError::Unsupported { what, .. } => format!("structure: {what}"),
                ShaderError::Isa { reason, .. } => format!("structure: {reason}"),
                e => e.to_string(),
            },
        )
    })?;
    emit::emit_with_retries(container, p, &program, &st, &raised, &res)
        .map(Some)
        .map_err(|e| {
            (
                true,
                match e {
                    ShaderError::Unsupported { what, .. } => format!("emit: {what}"),
                    e => format!("emit: {e}"),
                },
            )
        })
}

/// Where the shader's resources go (the binding scheme of `xl_shader::emit`):
/// user data at `b0, space 0` in the root constants, root CBV/SRV/UAVs in
/// [`ROOT_CBV_SPACE`] as addresses, immediate samplers as static samplers,
/// everything else through the descriptor heaps. Any other register binding
/// goes to the fallback sets (counted nowhere: the module still validates).
fn mapping(shader: &HostShader, base: &Options, hash: &str) -> (HeapMapper, Options) {
    let mut roots = Vec::new();
    for (class, list) in [
        (ResourceClass::Cbv, &shader.root_cbvs),
        (ResourceClass::Srv, &shader.root_srvs),
        (ResourceClass::Uav, &shader.root_uavs),
    ] {
        roots.extend(list.iter().map(|&i| (class, ROOT_CBV_SPACE, u32::from(i))));
    }
    let opts = Options {
        root_constant_words: shader.user_data_dwords(),
        root_descriptors: roots.len() as u32,
        source_name: Some(format!("{hash}.dxil")),
        ..base.clone()
    };
    let mapper = HeapMapper {
        root_descriptors: roots,
        push_constants: vec![(USER_DATA_SPACE, 0, 0)],
        static_sampler_space: Some(SAMPLER_SPACE),
        static_sampler_base: 0,
        fallback: true,
    };
    (mapper, opts)
}

fn first_line(s: &str) -> &str {
    s.lines().next().unwrap_or("")
}

/// A message with its numbers (ids, line numbers, offsets) made `N`, so the
/// same failure in different modules groups together.
fn normalize(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_number = false;
    for c in s.chars() {
        if c.is_ascii_digit() {
            if !in_number {
                out.push('N');
            }
            in_number = true;
        } else {
            in_number = false;
            out.push(c);
        }
    }
    out.chars().take(200).collect()
}

fn refuse_inside_repo(dir: &Path) -> Result<()> {
    let abs = std::path::absolute(dir)?;
    // A build folder is ignored by git; anything else in a work tree is not.
    if abs.components().any(|c| c.as_os_str() == "target") {
        return Ok(());
    }
    for a in abs.ancestors() {
        if a.join(".git").exists() || a.join("Cargo.lock").exists() {
            bail!("{} is inside a repository ({}): shaders are game data", dir.display(), a.display());
        }
    }
    Ok(())
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn report(t: &Tally, files: usize, took: std::time::Duration) {
    let sum = |k: usize| t.stages.values().map(|v| v[k]).sum::<usize>();
    println!("files read     {files} ({:.0} s)", took.as_secs_f64());
    println!("containers     {} ({} duplicates skipped)", t.containers, t.duplicates);
    println!("programs       {}", t.programs);
    println!("stage          reached emit / DXIL / SPIR-V / spirv-val ok");
    for (stage, v) in &t.stages {
        println!("  {stage:<12} {:>7} / {:>7} / {:>7} / {:>7}", v[0], v[1], v[2], v[3]);
    }
    println!(
        "  {:<12} {:>7} / {:>7} / {:>7} / {:>7}",
        "total",
        sum(0),
        sum(1),
        sum(2),
        sum(3)
    );
    println!("SPIR-V words   {}", t.words);
    if !t.waves.is_empty() {
        println!("required waves {:?}", t.waves);
    }
    for (title, map) in [
        ("refused by the translator (GFX10 -> DXIL)", &t.refused),
        ("refused by dxil-spirv (DXIL -> SPIR-V)", &t.spirv_failed),
        ("refused by spirv-val", &t.val_failed),
    ] {
        let n: usize = map.values().map(|g| g.n).sum();
        println!("{title}: {n}");
        let mut groups: Vec<_> = map.iter().collect();
        groups.sort_by_key(|(_, g)| std::cmp::Reverse(g.n));
        for (reason, g) in groups {
            println!("  {:>7}  {reason}", g.n);
            for e in &g.examples {
                println!("             e.g. {e}");
            }
        }
    }
}
