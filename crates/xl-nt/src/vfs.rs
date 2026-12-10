//! The title's file system: console drives, case-insensitive names and a
//! copy-on-write overlay over the game folder.
//!
//! The decisions are XCL's (`vfs.rs`): `G:`/`GAME:`/`D:` are the package,
//! `T:` the title's temp, `S:` its persistent local storage, and `Z:` the
//! Linux root (as under Wine). A path that ends up in the game folder,
//! whichever way it was named, is read from the overlay first and the
//! package second, and written only to the overlay: the package is never
//! changed. Deleting a package file records a whiteout.
//!
//! Paths inside are Windows paths (`\`) until they become Linux paths.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, RwLock};

pub struct Vfs {
    game_root: PathBuf,
    data_root: PathBuf,
    /// `(lower-case prefix with the colon, Linux target)`, longest first.
    mounts: RwLock<Vec<(String, PathBuf)>>,
    cwd: RwLock<String>,
    whiteouts: Mutex<HashSet<String>>,
}

static VFS: OnceLock<Vfs> = OnceLock::new();

/// Where a title path leads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Target {
    /// In the game folder: the path relative to it, `/`-separated, as named.
    Game(String),
    /// Elsewhere on Linux (absolute, as named; case still to be resolved).
    Host(PathBuf),
    /// `NUL` and the like.
    Null,
    /// A drive we do not have.
    Unmapped,
}

/// The default data folder of a title: `$XEL_DATA`, or
/// `$XDG_DATA_HOME/xel-linux/<name>` (`~/.local/share/...`).
pub fn default_data_root(name: &str) -> PathBuf {
    if let Some(d) = std::env::var_os("XEL_DATA") {
        return PathBuf::from(d);
    }
    let base = std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(std::env::var_os("HOME").unwrap_or_else(|| "/tmp".into())).join(".local/share")
    });
    renamed(base.join("xel-linux"), base.join("xcl-linux")).join(name)
}

/// `new`, unless only the folder of the project's old name (`xcl-linux`)
/// exists: then that one, so saves and caches made before the rename are
/// still found.
pub fn renamed(new: PathBuf, old: PathBuf) -> PathBuf {
    if !new.exists() && old.exists() { old } else { new }
}

/// Sets up the file system for a title whose package is `game_root`.
pub fn init(game_root: &Path, data_root: &Path) -> &'static Vfs {
    VFS.get_or_init(|| Vfs::new(game_root, data_root))
}

/// The file system; before `init`, the working directory is the package.
pub fn get() -> &'static Vfs {
    VFS.get_or_init(|| {
        let cwd = std::env::current_dir().unwrap_or_else(|_| "/".into());
        Vfs::new(&cwd, &default_data_root("default"))
    })
}

fn lower(s: &str) -> String {
    s.to_lowercase()
}

impl Vfs {
    pub fn new(game_root: &Path, data_root: &Path) -> Vfs {
        let game_root = game_root.canonicalize().unwrap_or_else(|_| game_root.to_path_buf());
        let _ = std::fs::create_dir_all(data_root.join("overlay"));
        let _ = std::fs::create_dir_all(data_root.join("temp"));
        let _ = std::fs::create_dir_all(data_root.join("pls"));
        let data_root = data_root.canonicalize().unwrap_or_else(|_| data_root.to_path_buf());
        let mut mounts = vec![
            ("game:".to_string(), game_root.clone()),
            ("g:".to_string(), game_root.clone()),
            ("d:".to_string(), game_root.clone()),
            ("t:".to_string(), data_root.join("temp")),
            ("s:".to_string(), data_root.join("pls")),
            ("z:".to_string(), PathBuf::from("/")),
        ];
        if let Ok(extra) = std::env::var("XEL_MOUNTS") {
            // "X:=/path;Y:=/other"
            for m in extra.split(';').filter(|m| !m.is_empty()) {
                if let Some((k, v)) = m.split_once('=') {
                    mounts.retain(|(p, _)| *p != lower(k));
                    mounts.push((lower(k), PathBuf::from(v)));
                }
            }
        }
        mounts.sort_by_key(|m| std::cmp::Reverse(m.0.len()));
        let whiteouts = std::fs::read_to_string(data_root.join("whiteouts.txt"))
            .map(|s| s.lines().map(str::to_string).collect())
            .unwrap_or_default();
        Vfs {
            game_root,
            data_root,
            mounts: RwLock::new(mounts),
            cwd: RwLock::new("G:\\".into()),
            whiteouts: Mutex::new(whiteouts),
        }
    }

    /// Mounts a Linux folder on the first free drive letter from `P:`
    /// (storage the title asks for at run time); the same folder keeps
    /// its letter.
    pub fn mount(&self, dir: &Path) -> Option<char> {
        let mut m = self.mounts.write().unwrap();
        if let Some((p, _)) = m.iter().find(|(p, t)| t == dir && p.len() == 2) {
            return p.chars().next().map(|c| c.to_ascii_uppercase());
        }
        let letter = ('p'..='y').find(|c| !m.iter().any(|(p, _)| *p == format!("{c}:")))?;
        m.push((format!("{letter}:"), dir.to_path_buf()));
        m.sort_by_key(|x| std::cmp::Reverse(x.0.len()));
        Some(letter.to_ascii_uppercase())
    }

    pub fn game_root(&self) -> &Path {
        &self.game_root
    }

    pub fn data_root(&self) -> &Path {
        &self.data_root
    }

    pub fn overlay_root(&self) -> PathBuf {
        self.data_root.join("overlay")
    }

    pub fn cwd(&self) -> String {
        self.cwd.read().unwrap().clone()
    }

    pub fn set_cwd(&self, p: &str) -> Result<(), u32> {
        let full = self.full_path(p);
        match self.classify(&full) {
            t @ (Target::Game(_) | Target::Host(_)) if self.is_dir(&t) => {
                let mut f = full;
                if !f.ends_with('\\') {
                    f.push('\\');
                }
                *self.cwd.write().unwrap() = f;
                Ok(())
            }
            _ => Err(3),
        }
    }

    /// `GetFullPathName`: absolute, `\`-separated, `.` and `..` folded.
    pub fn full_path(&self, p: &str) -> String {
        let p = p.replace('/', "\\");
        let p = p.strip_prefix("\\\\?\\").or_else(|| p.strip_prefix("\\??\\")).unwrap_or(&p).to_string();
        let lp = lower(&p);
        // A console mount anywhere ("<dir>\GAME:\x": some runtimes treat
        // "GAME:\x" as relative): from the mount on.
        let mut p = p.clone();
        for (prefix, _) in self.mounts.read().unwrap().iter() {
            if prefix.len() > 2
                && let Some(i) = lp.find(&format!("\\{prefix}"))
            {
                p = p[i + 1..].to_string();
                break;
            }
        }
        let (root, rest) = if let Some(i) = p.find(':').filter(|&i| i > 0 && !p[..i].contains('\\')) {
            // "X:\rest", "X:rest" (relative to the drive root here), "GAME:\rest".
            (p[..=i].to_string(), p[i + 1..].to_string())
        } else if p.starts_with('\\') {
            let cwd = self.cwd();
            (cwd[..cwd.find(':').map_or(0, |i| i + 1)].to_string(), p.clone())
        } else {
            let cwd = self.cwd();
            let i = cwd.find(':').map_or(0, |i| i + 1);
            (cwd[..i].to_string(), format!("{}\\{}", &cwd[i..], p))
        };
        let mut parts: Vec<&str> = Vec::new();
        for c in rest.split('\\') {
            match c {
                "" | "." => {}
                ".." => {
                    parts.pop();
                }
                c => parts.push(c),
            }
        }
        let mut out = root.to_ascii_uppercase();
        out.push('\\');
        out.push_str(&parts.join("\\"));
        // Windows drops trailing dots and spaces of the last component.
        while out.len() > root.len() + 1 && (out.ends_with('.') || out.ends_with(' ')) {
            out.pop();
        }
        out
    }

    /// Where a title path leads.
    pub fn classify(&self, p: &str) -> Target {
        if p.is_empty() {
            return Target::Unmapped;
        }
        let low = lower(p);
        let name = low.rsplit(['\\', '/']).next().unwrap_or("");
        let stem = name.split('.').next().unwrap_or("");
        if low.starts_with("\\\\.\\") || matches!(stem, "nul" | "con" | "conin$" | "conout$") && !name.contains(['*', '?']) {
            return Target::Null;
        }
        let full = self.full_path(p);
        let lf = lower(&full);
        let mounts = self.mounts.read().unwrap();
        let Some((prefix, target)) = mounts.iter().find(|(m, _)| lf.starts_with(m.as_str())) else {
            return Target::Unmapped;
        };
        let rest = full[prefix.len()..].trim_start_matches('\\').replace('\\', "/");
        let host = if rest.is_empty() { target.clone() } else { target.join(&rest) };
        self.host_target(host)
    }

    /// A Linux path as a target: in the game folder or not.
    pub fn host_target(&self, host: PathBuf) -> Target {
        let hs = host.to_string_lossy();
        let gs = self.game_root.to_string_lossy();
        let (hl, gl) = (lower(&hs), lower(&gs));
        if let Some(rest) = hl.strip_prefix(gl.as_str())
            && (rest.is_empty() || rest.starts_with('/'))
        {
            return Target::Game(hs[gs.len()..].trim_start_matches('/').to_string());
        }
        Target::Host(host)
    }

    fn whiteout_key(rel: &str) -> String {
        lower(rel.trim_matches('/'))
    }

    fn is_whiteout(&self, rel: &str) -> bool {
        let w = self.whiteouts.lock().unwrap();
        if w.is_empty() {
            return false;
        }
        let k = Self::whiteout_key(rel);
        // The path or a folder above it.
        let mut at = k.as_str();
        loop {
            if w.contains(at) {
                return true;
            }
            match at.rfind('/') {
                Some(i) => at = &at[..i],
                None => return false,
            }
        }
    }

    fn set_whiteout(&self, rel: &str, on: bool) {
        let mut w = self.whiteouts.lock().unwrap();
        let k = Self::whiteout_key(rel);
        let changed = if on { w.insert(k) } else { w.remove(&k) };
        if changed {
            let mut v: Vec<_> = w.iter().cloned().collect();
            v.sort();
            let _ = std::fs::write(self.data_root.join("whiteouts.txt"), v.join("\n"));
        }
    }

    /// The existing file a target names (overlay first), if any.
    pub fn existing(&self, t: &Target) -> Option<PathBuf> {
        match t {
            Target::Game(rel) => {
                if let Some(p) = resolve_ci(&self.overlay_root(), rel) {
                    return Some(p);
                }
                if self.is_whiteout(rel) {
                    return None;
                }
                resolve_ci(&self.game_root, rel)
            }
            Target::Host(p) => resolve_ci(Path::new("/"), p.to_string_lossy().trim_start_matches('/')),
            Target::Null => Some(PathBuf::from("/dev/null")),
            Target::Unmapped => None,
        }
    }

    pub fn is_dir(&self, t: &Target) -> bool {
        self.existing(t).is_some_and(|p| p.is_dir())
    }

    /// The path to write a target at. For the game folder: in the overlay,
    /// with its folders made, and (with `keep`) the package's file copied
    /// first so that the write changes a copy.
    pub fn for_write(&self, t: &Target, keep: bool) -> Result<PathBuf, u32> {
        match t {
            Target::Game(rel) => {
                let over = self.overlay_root();
                if let Some(p) = resolve_ci(&over, rel) {
                    return Ok(p);
                }
                let parent_rel = rel.rsplit_once('/').map_or("", |(d, _)| d);
                // The folder must exist in the package or the overlay.
                if !parent_rel.is_empty() && self.existing(&Target::Game(parent_rel.into())).is_none_or(|p| !p.is_dir()) {
                    return Err(3);
                }
                let dest = create_ci(&over, rel);
                if let Some(parent) = dest.parent() {
                    std::fs::create_dir_all(parent).map_err(|e| crate::k32::file::errno_to_win(e.raw_os_error().unwrap_or(0)))?;
                }
                if keep
                    && !self.is_whiteout(rel)
                    && let Some(orig) = resolve_ci(&self.game_root, rel)
                    && orig.is_file()
                {
                    std::fs::copy(&orig, &dest).map_err(|e| crate::k32::file::errno_to_win(e.raw_os_error().unwrap_or(0)))?;
                }
                self.set_whiteout(rel, false);
                Ok(dest)
            }
            Target::Host(p) => Ok(create_ci(Path::new("/"), p.to_string_lossy().trim_start_matches('/'))),
            Target::Null => Ok(PathBuf::from("/dev/null")),
            Target::Unmapped => Err(3),
        }
    }

    /// Deletes a file (`dir` false) or an empty folder.
    pub fn remove(&self, t: &Target, dir: bool) -> Result<(), u32> {
        let err = |e: std::io::Error| crate::k32::file::errno_to_win(e.raw_os_error().unwrap_or(0));
        match t {
            Target::Game(rel) => {
                let Some(p) = self.existing(t) else { return Err(2) };
                if p.is_dir() != dir {
                    return Err(if dir { 267 } else { 5 });
                }
                if dir && !self.list(t).iter().all(|e| e.name == "." || e.name == "..") {
                    return Err(145);
                }
                if let Some(o) = resolve_ci(&self.overlay_root(), rel) {
                    if dir { std::fs::remove_dir(&o) } else { std::fs::remove_file(&o) }.map_err(err)?;
                }
                if resolve_ci(&self.game_root, rel).is_some() {
                    self.set_whiteout(rel, true);
                }
                Ok(())
            }
            Target::Host(_) => {
                let Some(p) = self.existing(t) else { return Err(2) };
                if dir { std::fs::remove_dir(&p) } else { std::fs::remove_file(&p) }.map_err(err)
            }
            _ => Err(2),
        }
    }

    pub fn mkdir(&self, t: &Target) -> Result<(), u32> {
        if self.existing(t).is_some() {
            return Err(183);
        }
        let p = self.for_write(t, false)?;
        std::fs::create_dir(&p).map_err(|e| crate::k32::file::errno_to_win(e.raw_os_error().unwrap_or(0)))
    }

    /// Renames (moves) a file or folder; `replace` allows an existing
    /// destination file.
    pub fn rename(&self, from: &Target, to: &Target, replace: bool) -> Result<(), u32> {
        let err = |e: std::io::Error| crate::k32::file::errno_to_win(e.raw_os_error().unwrap_or(0));
        let Some(src) = self.existing(from) else { return Err(2) };
        if let Some(d) = self.existing(to) {
            if !replace || d.is_dir() {
                return Err(183);
            }
        }
        let dest = self.for_write(to, false)?;
        let in_overlay = src.starts_with(self.overlay_root()) || !matches!(from, Target::Game(_));
        if in_overlay {
            std::fs::rename(&src, &dest).map_err(err)?;
        } else if src.is_dir() {
            copy_tree(&src, &dest).map_err(err)?;
        } else {
            std::fs::copy(&src, &dest).map_err(err)?;
        }
        if let Target::Game(rel) = from
            && resolve_ci(&self.game_root, rel).is_some()
        {
            self.set_whiteout(rel, true);
        }
        Ok(())
    }

    /// A folder's entries (with `.` and `..` below a drive's root), the
    /// overlay's over the package's.
    pub fn list(&self, t: &Target) -> Vec<DirEntry> {
        let mut out: Vec<DirEntry> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        let mut add = |dir: &Path, filter: &dyn Fn(&str) -> bool| {
            let Ok(rd) = std::fs::read_dir(dir) else { return };
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if !filter(&name) || !seen.insert(lower(&name)) {
                    continue;
                }
                if let Ok(md) = std::fs::metadata(e.path()) {
                    out.push(DirEntry { name, meta: md });
                }
            }
        };
        let root = match t {
            Target::Game(rel) => {
                if let Some(o) = resolve_ci(&self.overlay_root(), rel) {
                    add(&o, &|_| true);
                }
                if !self.is_whiteout(rel)
                    && let Some(g) = resolve_ci(&self.game_root, rel)
                {
                    let rel = rel.clone();
                    add(&g, &|n| !self.is_whiteout(&format!("{rel}/{n}")));
                }
                rel.is_empty()
            }
            Target::Host(_) => {
                if let Some(p) = self.existing(t) {
                    add(&p, &|_| true);
                }
                false
            }
            _ => true,
        };
        out.sort_by(|a, b| lower(&a.name).cmp(&lower(&b.name)));
        if !root && let Some(p) = self.existing(t) && let Ok(md) = std::fs::metadata(&p) {
            out.insert(0, DirEntry { name: "..".into(), meta: md.clone() });
            out.insert(0, DirEntry { name: ".".into(), meta: md });
        }
        out
    }
}

pub struct DirEntry {
    pub name: String,
    pub meta: std::fs::Metadata,
}

fn copy_tree(src: &Path, dest: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dest)?;
    for e in std::fs::read_dir(src)?.flatten() {
        let to = dest.join(e.file_name());
        if e.path().is_dir() {
            copy_tree(&e.path(), &to)?;
        } else {
            std::fs::copy(e.path(), to)?;
        }
    }
    Ok(())
}

static CI_CACHE: OnceLock<Mutex<std::collections::HashMap<PathBuf, Vec<String>>>> = OnceLock::new();

/// The entry of `dir` named `name` regardless of case.
fn find_entry(dir: &Path, name: &str) -> Option<String> {
    if dir.join(name).symlink_metadata().is_ok() {
        return Some(name.to_string());
    }
    let ln = lower(name);
    // Listings are cached only for a hit: a miss rereads (the folder may
    // have changed since).
    let cache = CI_CACHE.get_or_init(Default::default);
    if let Some(names) = cache.lock().unwrap().get(dir)
        && let Some(n) = names.iter().find(|n| lower(n) == ln)
        && dir.join(n).symlink_metadata().is_ok()
    {
        return Some(n.clone());
    }
    let names: Vec<String> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
    let hit = names.iter().find(|n| lower(n) == ln).cloned();
    cache.lock().unwrap().insert(dir.to_path_buf(), names);
    hit
}

/// `root/rel` with each component matched regardless of case, if it exists.
pub fn resolve_ci(root: &Path, rel: &str) -> Option<PathBuf> {
    let mut p = root.to_path_buf();
    for c in rel.split('/').filter(|c| !c.is_empty()) {
        let n = find_entry(&p, c)?;
        p.push(n);
    }
    Some(p)
}

/// `root/rel` with the components that exist matched regardless of case and
/// the rest as named.
pub fn create_ci(root: &Path, rel: &str) -> PathBuf {
    let mut p = root.to_path_buf();
    let mut found = true;
    for c in rel.split('/').filter(|c| !c.is_empty()) {
        if found && let Some(n) = find_entry(&p, c) {
            p.push(n);
            continue;
        }
        found = false;
        p.push(c);
    }
    p
}

/// Windows wildcard match (`*`, `?`), regardless of case; `*.*` is `*`.
pub fn wildcard(pattern: &str, name: &str) -> bool {
    let pat: Vec<char> = lower(pattern).chars().collect();
    let pat: Vec<char> = if pat == ['*', '.', '*'] { vec!['*'] } else { pat };
    let s: Vec<char> = lower(name).chars().collect();
    fn m(p: &[char], s: &[char]) -> bool {
        match p.first() {
            None => s.is_empty(),
            Some('*') => (0..=s.len()).any(|i| m(&p[1..], &s[i..])),
            Some('?') => !s.is_empty() && m(&p[1..], &s[1..]),
            // "name.*" also matches "name" (no extension).
            Some('.') if p.len() == 2 && p[1] == '*' && s.is_empty() => true,
            Some(c) => s.first() == Some(c) && m(&p[1..], &s[1..]),
        }
    }
    m(&pat, &s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(tag: &str) -> (PathBuf, Vfs) {
        let base = std::env::temp_dir().join(format!("xl-vfs-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let game = base.join("game");
        std::fs::create_dir_all(game.join("Data/Sub")).unwrap();
        std::fs::write(game.join("Data/Hello.TXT"), "package").unwrap();
        let v = Vfs::new(&game, &base.join("data"));
        (base, v)
    }

    #[test]
    fn full_paths_and_drives() {
        let (base, v) = fixture("full");
        assert_eq!(v.full_path("data\\x.txt"), "G:\\data\\x.txt");
        assert_eq!(v.full_path("g:/a/./b/../c"), "G:\\a\\c");
        assert_eq!(v.full_path("\\\\?\\T:\\x"), "T:\\x");
        assert_eq!(v.full_path("C:\\somewhere\\GAME:\\data"), "GAME:\\data");
        assert_eq!(v.full_path("G:\\.."), "G:\\");
        assert_eq!(v.classify("G:\\Data\\hello.txt"), Target::Game("Data/hello.txt".into()));
        assert_eq!(v.classify("game:\\"), Target::Game(String::new()));
        let gz = format!("Z:{}\\data", v.game_root().display()).replace('/', "\\");
        assert_eq!(v.classify(&gz), Target::Game("data".into()));
        assert_eq!(v.classify("NUL"), Target::Null);
        assert_eq!(v.classify("Q:\\x"), Target::Unmapped);
        assert!(matches!(v.classify("T:\\x.bin"), Target::Host(p) if p.ends_with("temp/x.bin")));
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn case_insensitive_reads_and_copy_on_write() {
        let (base, v) = fixture("cow");
        let t = v.classify("G:\\DATA\\hello.txt");
        let orig = v.existing(&t).unwrap();
        assert!(orig.ends_with("Data/Hello.TXT"));
        let w = v.for_write(&t, true).unwrap();
        assert!(w.starts_with(v.overlay_root()));
        assert_eq!(std::fs::read_to_string(&w).unwrap(), "package");
        std::fs::write(&w, "changed").unwrap();
        assert_eq!(std::fs::read_to_string(v.existing(&t).unwrap()).unwrap(), "changed");
        assert_eq!(std::fs::read_to_string(&orig).unwrap(), "package", "the package is never written");
        // Deleting hides the package's file too.
        v.remove(&t, false).unwrap();
        assert!(v.existing(&t).is_none());
        assert!(orig.exists());
        let names: Vec<_> = v.list(&v.classify("G:\\data")).into_iter().map(|e| e.name).collect();
        assert_eq!(names, [".", "..", "Sub"]);
        // A new file in a package folder.
        let n = v.classify("g:\\data\\sub\\new.bin");
        std::fs::write(v.for_write(&n, false).unwrap(), "x").unwrap();
        assert!(v.existing(&n).is_some());
        assert_eq!(v.for_write(&v.classify("G:\\nope\\x"), false), Err(3));
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn wildcards() {
        assert!(wildcard("*", "a.b"));
        assert!(wildcard("*.*", "noext"));
        assert!(wildcard("*.TXT", "x.txt"));
        assert!(wildcard("a?c", "ABC"));
        assert!(!wildcard("*.rpf", "x.txt"));
        assert!(wildcard("x.*", "x"));
    }
}
