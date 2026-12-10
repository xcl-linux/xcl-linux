//! `xcl-linux warm <game folder>`: every shader container of a title
//! translated into the shader cache a run reads (`xl_gpu::shader_cache`),
//! so that no pipeline waits for a translation in the game. The corpus is
//! found as `shaders` finds it; a container already in the cache costs a
//! read. Game-derived: the cache stays out of any repository.

use std::collections::{BTreeMap, HashSet};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::Result;

use crate::shaders::{MAX_FILE, sources};

#[derive(clap::Args)]
pub struct Args {
    /// The title's folder.
    game: PathBuf,
    /// The title's executable name without extension, which names its
    /// cache folder (as `run` names it); the default is the largest `.exe`.
    #[arg(long)]
    title: Option<String>,
    /// Worker threads (default: all cores).
    #[arg(long)]
    jobs: Option<usize>,
}

/// The container a source starts with, cut to the size its header gives
/// (a container stored in a file runs on into what follows it).
fn exact(bytes: &[u8]) -> Option<&[u8]> {
    let size = u32::from_le_bytes(bytes.get(24..28)?.try_into().ok()?) as usize;
    bytes.get(..size)
}

fn title_of(game: &std::path::Path) -> Option<String> {
    let mut best: Option<(u64, String)> = None;
    for e in std::fs::read_dir(game).ok()?.flatten() {
        let p = e.path();
        if p.extension().is_some_and(|x| x.eq_ignore_ascii_case("exe")) {
            let len = e.metadata().map_or(0, |m| m.len());
            if best.as_ref().is_none_or(|b| len > b.0) {
                best = Some((len, p.file_stem()?.to_string_lossy().into_owned()));
            }
        }
    }
    best.map(|b| b.1)
}

pub fn run(args: Args) -> Result<()> {
    let Some(title) = args.title.clone().or_else(|| title_of(&args.game)) else {
        anyhow::bail!("no executable in {} (pass --title)", args.game.display());
    };
    let dir = crate::shader_cache_dir(&title);
    eprintln!("shader cache: {}", dir.display());
    xl_hle::gpu::shader_cache::use_shader_cache(dir);
    let threads = args.jobs.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()));
    let seen = Mutex::new(HashSet::new());
    let (there, made) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let failed: Mutex<BTreeMap<String, usize>> = Mutex::new(BTreeMap::new());
    let started = std::time::Instant::now();
    for entry in walkdir::WalkDir::new(&args.game).sort_by_file_name() {
        let Ok(entry) = entry else { continue };
        if !entry.file_type().is_file() || entry.metadata().map_or(0, |m| m.len()) > MAX_FILE {
            continue;
        }
        let Ok(data) = std::fs::read(entry.path()) else { continue };
        let jobs = sources(&data);
        if jobs.is_empty() {
            continue;
        }
        eprintln!("{}: {} containers", entry.path().display(), jobs.len());
        let next = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..threads.min(jobs.len()) {
                s.spawn(|| {
                    while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let Some(bytes) = job.bytes() else { continue };
                        let Some(c) = exact(&bytes) else { continue };
                        if !seen.lock().unwrap_or_else(|e| e.into_inner()).insert(blake3::hash(c)) {
                            continue;
                        }
                        match xl_hle::gpu::shader_cache::precompile(c) {
                            Ok(true) => there.fetch_add(1, Ordering::Relaxed),
                            Ok(false) => made.fetch_add(1, Ordering::Relaxed),
                            Err(e) => {
                                let why = e.lines().next().unwrap_or("").chars().take(100).collect::<String>();
                                *failed.lock().unwrap_or_else(|e| e.into_inner()).entry(why).or_default() += 1;
                                0
                            }
                        };
                        let n = there.load(Ordering::Relaxed) + made.load(Ordering::Relaxed);
                        if made.load(Ordering::Relaxed) > 0 && n % 500 == 0 {
                            eprintln!("  {n} in the cache ({} translated now), {:.0} s", made.load(Ordering::Relaxed), started.elapsed().as_secs_f64());
                        }
                    }
                });
            }
        });
    }
    let failed = failed.into_inner().unwrap_or_else(|e| e.into_inner());
    println!(
        "{} containers: {} already in the cache, {} translated now, {} do not translate ({:.0} s)",
        seen.lock().unwrap_or_else(|e| e.into_inner()).len(),
        there.into_inner(),
        made.into_inner(),
        failed.values().sum::<usize>(),
        started.elapsed().as_secs_f64()
    );
    let mut reasons: Vec<_> = failed.into_iter().collect();
    reasons.sort_by(|a, b| b.1.cmp(&a.1));
    for (why, n) in reasons.iter().take(10) {
        println!("  {n:6}  {why}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_container_is_cut_to_its_header_size() {
        let mut c = b"DXBC".to_vec();
        c.resize(24, 0);
        c.extend(40u32.to_le_bytes());
        c.resize(40, 7);
        let mut file = c.clone();
        file.extend(b"what follows");
        assert_eq!(exact(&file), Some(c.as_slice()));
        assert_eq!(exact(&file[..30]), None);
    }
}
