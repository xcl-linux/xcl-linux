//! `xel-linux`: runs a title's PE natively; lists what its imports bind to.

mod shaders;
mod warm;

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Runs a PE executable natively.
    Run {
        exe: PathBuf,
        /// Arguments for the title.
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Lists every import of the executables and DLLs given (or of every
    /// PE in a folder) as ours, the title's own, or missing.
    Census {
        paths: Vec<PathBuf>,
        /// Print every missing import, not only the counts.
        #[arg(long)]
        missing: bool,
    },
    /// Translates every shader of a title to SPIR-V and counts what failed.
    Shaders(shaders::Args),
    /// Translates every shader of a title into the cache runs read.
    Warm(warm::Args),
    /// Says the GPU, its driver and how the title's memory would be shared
    /// with it (`XEL_HOST_MEMORY`), without running a title.
    GpuCheck {
        /// Also a small round trip through the GPU that way (binds pages
        /// as a run does).
        #[arg(long)]
        round_trip: bool,
    },
}

fn pe_files(paths: &[PathBuf]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for p in paths {
        if p.is_dir() {
            let mut v: Vec<_> = std::fs::read_dir(p)
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.path())
                .filter(|f| f.extension().is_some_and(|e| e.eq_ignore_ascii_case("exe") || e.eq_ignore_ascii_case("dll")))
                .collect();
            v.sort();
            out.extend(v);
        } else {
            out.push(p.clone());
        }
    }
    out
}

fn census(paths: &[PathBuf], show_missing: bool) -> Result<()> {
    let files = pe_files(paths);
    let own: Vec<String> = files.iter().filter_map(|f| Some(f.file_name()?.to_str()?.to_ascii_lowercase())).collect();
    let mut missing: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let (mut ours, mut titles, mut absent) = (0, 0, 0);
    for f in &files {
        let imports = xl_nt::image::imports_of(f).map_err(anyhow::Error::msg)?;
        for (dll, sym) in imports {
            let name = match &sym {
                xl_pe::ImportSymbol::Name { name, .. } => name.clone(),
                xl_pe::ImportSymbol::Ordinal(o) => format!("#{o}"),
            };
            if xl_nt::exports::lookup(&dll, &name).is_some() {
                ours += 1;
            } else if own.contains(&dll.to_ascii_lowercase()) {
                titles += 1;
            } else {
                absent += 1;
                missing.entry(xl_nt::exports::family_of(&dll)).or_default().push(name);
            }
        }
    }
    println!("{} files: {ours} imports ours, {titles} the title's own, {absent} missing", files.len());
    for (fam, mut names) in missing {
        names.sort();
        names.dedup();
        println!("  {fam}: {} missing", names.len());
        if show_missing {
            for n in names {
                println!("    {n}");
            }
        }
    }
    Ok(())
}

/// Where a title's translated shaders are kept across runs:
/// `XEL_SHADER_CACHE`, or `$XDG_CACHE_HOME/xel-linux/<title>/shaders`.
pub(crate) fn shader_cache_dir(title: &str) -> PathBuf {
    if let Some(d) = std::env::var_os("XEL_SHADER_CACHE") {
        return PathBuf::from(d);
    }
    let base = std::env::var_os("XDG_CACHE_HOME").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(std::env::var_os("HOME").unwrap_or_else(|| "/tmp".into())).join(".cache")
    });
    xl_nt::vfs::renamed(base.join("xel-linux"), base.join("xcl-linux")).join(title).join("shaders")
}

/// The project was called xcl-linux: every `XCL_*` setting still works,
/// as the `XEL_*` of the same name when that is not set.
fn take_old_settings() -> usize {
    let old: Vec<(String, std::ffi::OsString)> = std::env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v)))
        .filter_map(|(k, v)| Some((format!("XEL_{}", k.strip_prefix("XCL_")?), v)))
        .filter(|(k, _)| std::env::var_os(k).is_none())
        .collect();
    for (k, v) in &old {
        // SAFETY: first thing in main, before any other thread exists.
        unsafe { std::env::set_var(k, v) };
    }
    old.len()
}

fn main() -> Result<()> {
    let old_settings = take_old_settings();
    xl_core::logging::init("warn");
    if old_settings > 0 {
        tracing::info!(old_settings, "XCL_* settings taken as XEL_* (the project's old name)");
    }
    xl_crt::register();
    xl_hle::register();
    xl_net::register();
    match Cli::parse().command {
        Command::Run { exe, args } => {
            // The console and the output size (XEL_CONSOLE, XEL_RESOLUTION),
            // said in the log, before the GPU's memory is planned for them.
            xl_hle::gpu::output::start();
            xl_hle::install_gpu();
            // A GPU but no way to share the title's memory with it: stop
            // here, not later in the title with no memory on the GPU.
            if let Some(e) = xl_hle::gpu_fatal() {
                eprintln!("xel-linux: error: {e}");
                eprintln!("xel-linux: XEL_HOST_MEMORY=udmabuf|host_pointer|auto chooses the way (see README)");
                std::process::exit(2);
            }
            // The title's saves and storage live in its data folder (the
            // same one `run` gives the VFS): without it the game's saves
            // fail and nothing it sets up (first-start settings, accepted
            // terms) is kept.
            if let Ok(full) = exe.canonicalize() {
                let stem = full.file_stem().map_or("title".into(), |s| s.to_string_lossy().into_owned());
                let title = xl_hle::runtime::Title::for_exe(&full, &xl_nt::vfs::default_data_root(&stem));
                xl_hle::runtime::set_title(title);
                xl_hle::gpu::shader_cache::use_shader_cache(shader_cache_dir(&stem));
                xl_hle::modules::dstorage_store::use_dir(shader_cache_dir(&stem).with_file_name("bcpack"));
            }
            let code = xl_nt::run::run(&exe, &args).map_err(anyhow::Error::msg)?;
            xl_nt::k32::process::flush_and_exit(code as i32)
        }
        Command::Census { paths, missing } => census(&paths, missing),
        Command::Shaders(args) => shaders::run(args),
        Command::Warm(args) => warm::run(args),
        Command::GpuCheck { round_trip } => xl_hle::gpu_check(round_trip).map_err(anyhow::Error::msg),
    }
}
