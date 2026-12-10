//! What we export to the title: functions by DLL family and name.
//!
//! A DLL name is folded into a *family*: `kernel32`, `kernelbase`, `ntdll`
//! and the `api-ms-win-core-*` API sets are all `kernel32`; the UCRT's
//! `api-ms-win-crt-*` sets are `ucrtbase`. Each family is one name space.
//! A family also has a pseudo module handle, so that `GetModuleHandle` /
//! `LoadLibrary` + `GetProcAddress` (how the C runtime looks up optional
//! functions) find the same table.

use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

/// One export: its name and address (an `extern "win64"` function, or data).
pub type Export = (&'static str, usize);

/// A table of exports for one family, registered once at start.
pub struct Family {
    pub name: &'static str,
    pub exports: Vec<Export>,
}

struct Registry {
    /// family -> name -> address
    families: HashMap<&'static str, HashMap<&'static str, usize>>,
}

static REGISTRY: OnceLock<RwLock<Registry>> = OnceLock::new();

fn registry() -> &'static RwLock<Registry> {
    REGISTRY.get_or_init(|| {
        let mut r = Registry { families: HashMap::new() };
        for f in crate::k32::families() {
            let t = r.families.entry(f.name).or_default();
            for (n, a) in f.exports {
                t.insert(n, a);
            }
        }
        RwLock::new(r)
    })
}

/// Adds exports to `family` (for crates layered on this one: the C runtime,
/// the console APIs).
pub fn register(family: &'static str, exports: Vec<Export>) {
    let mut r = registry().write().unwrap();
    let t = r.families.entry(family).or_default();
    for (n, a) in exports {
        t.insert(n, a);
    }
}

/// The family a DLL name belongs to: lower case, no `.dll`, API sets folded.
pub fn family_of(dll: &str) -> String {
    let lower = dll.to_ascii_lowercase();
    let name = lower.strip_suffix(".dll").unwrap_or(&lower);
    if name.starts_with("api-ms-win-crt-") || name == "ucrtbase" || name == "ucrtbased" {
        return "ucrtbase".into();
    }
    if name.starts_with("api-ms-win-core-")
        || name.starts_with("api-ms-win-eventing-")
        || name.starts_with("api-ms-win-security-")
        || name.starts_with("api-ms-win-downlevel-")
        || name.starts_with("ext-ms-win-kernel")
        || matches!(name, "kernel32" | "kernelbase" | "ntdll" | "kernelx" | "advapi32")
    {
        return "kernel32".into();
    }
    if name.starts_with("ext-ms-win-rtcore-ntuser-") || name.starts_with("api-ms-win-ntuser-") || name == "user32" {
        return "user32".into();
    }
    name.to_string()
}

/// The address of `family!name`, if we export it.
pub fn lookup(dll: &str, name: &str) -> Option<usize> {
    let fam = family_of(dll);
    let r = registry().read().unwrap();
    r.families.get(fam.as_str())?.get(name).copied()
}

/// Whether we have a family for `dll` at all.
pub fn has_family(dll: &str) -> bool {
    let fam = family_of(dll);
    registry().read().unwrap().families.contains_key(fam.as_str())
}

/// Pseudo module handles: one small reserved page per family, so that a
/// handle is never mistaken for an image and `GetProcAddress` can tell.
static PSEUDO: OnceLock<RwLock<(usize, Vec<String>)>> = OnceLock::new();
const PSEUDO_FAMILIES: usize = 256;

fn pseudo() -> &'static RwLock<(usize, Vec<String>)> {
    PSEUDO.get_or_init(|| {
        // SAFETY: an inaccessible reservation; only its addresses are used.
        let base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                PSEUDO_FAMILIES * 16,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
                -1,
                0,
            )
        } as usize;
        RwLock::new((base, Vec::new()))
    })
}

/// The pseudo module handle of `dll`'s family (`None` if we have none).
pub fn module_handle(dll: &str) -> Option<usize> {
    if !has_family(dll) {
        return None;
    }
    let fam = family_of(dll);
    {
        let p = pseudo().read().unwrap();
        if let Some(i) = p.1.iter().position(|f| *f == fam) {
            return Some(p.0 + 16 * i);
        }
    }
    let mut p = pseudo().write().unwrap();
    if let Some(i) = p.1.iter().position(|f| *f == fam) {
        return Some(p.0 + 16 * i);
    }
    if p.1.len() == PSEUDO_FAMILIES {
        return None;
    }
    p.1.push(fam);
    Some(p.0 + 16 * (p.1.len() - 1))
}

/// The family of a pseudo module handle.
pub fn family_of_handle(h: usize) -> Option<String> {
    let p = pseudo().read().unwrap();
    if h < p.0 || (h - p.0) % 16 != 0 {
        return None;
    }
    p.1.get((h - p.0) / 16).cloned()
}

pub fn lookup_in_family(family: &str, name: &str) -> Option<usize> {
    registry().read().unwrap().families.get(family)?.get(name).copied()
}

/// Defines a family's export list: `exports!("kernel32": f1, f2, ...)`.
#[macro_export]
macro_rules! exports {
    ($fam:literal : $($f:ident),* $(,)?) => {
        $crate::exports::Family {
            name: $fam,
            exports: vec![$((stringify!($f), $f as *const () as usize)),*],
        }
    };
}
