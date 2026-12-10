//! Mapping PE images into the process: sections, relocations, imports,
//! protections; the table of mapped images (for module queries and the
//! unwinder's `.pdata` lookups); static TLS.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use xl_pe::{ImageInfo, ImportSymbol};

use crate::abi::RuntimeFunction;

const PAGE: usize = 4096;

/// A static TLS template of an image.
#[derive(Debug, Clone, Copy)]
pub struct TlsTemplate {
    pub start: usize,
    pub end: usize,
    pub zero_fill: usize,
    /// The slot this image's block takes in every thread's array.
    pub slot: usize,
}

#[derive(Debug)]
pub struct Image {
    /// File name as the title would name it (`game.exe`, `vcruntime140.dll`).
    pub name: String,
    pub path: PathBuf,
    pub base: usize,
    pub size: usize,
    pub entry: usize,
    pub is_dll: bool,
    pub stack_reserve: usize,
    /// `.pdata`: address and number of entries.
    pub pdata: (usize, usize),
    pub exports: HashMap<String, usize>,
    pub ordinals: HashMap<u16, usize>,
    pub tls: Option<TlsTemplate>,
    pub tls_callbacks: Vec<usize>,
}

impl Image {
    pub fn contains(&self, addr: usize) -> bool {
        addr >= self.base && addr < self.base + self.size
    }

    /// The `.pdata` entry covering `pc`.
    pub fn function_entry(&self, pc: usize) -> Option<*const RuntimeFunction> {
        let (at, n) = self.pdata;
        if n == 0 || !self.contains(pc) {
            return None;
        }
        let rva = (pc - self.base) as u32;
        // SAFETY: the image's own `.pdata`, mapped as long as the image.
        let table = unsafe { std::slice::from_raw_parts(at as *const RuntimeFunction, n) };
        let i = table.partition_point(|f| f.BeginAddress <= rva);
        let f = table.get(i.checked_sub(1)?)?;
        (rva < f.EndAddress).then_some(f as *const _)
    }

    pub fn export(&self, sym: &ImportSymbol) -> Option<usize> {
        match sym {
            ImportSymbol::Name { name, .. } => self.exports.get(name).copied(),
            ImportSymbol::Ordinal(o) => self.ordinals.get(o).copied(),
        }
    }
}

/// Mapped images, sorted by base.
static IMAGES: RwLock<Vec<Arc<Image>>> = RwLock::new(Vec::new());

/// Ranges of title code (images, import stubs, registered tables), for the
/// signal handler: `try_read` only there.
pub static IMAGES_FOR_SIGNALS: RwLock<Vec<(usize, usize)>> = RwLock::new(Vec::new());

pub fn add_signal_range(start: usize, len: usize) {
    IMAGES_FOR_SIGNALS.write().unwrap().push((start, len));
}

pub fn images() -> Vec<Arc<Image>> {
    IMAGES.read().unwrap().clone()
}

/// The image containing `addr`.
pub fn image_at(addr: usize) -> Option<Arc<Image>> {
    let list = IMAGES.read().unwrap();
    let i = list.partition_point(|m| m.base <= addr);
    let m = list.get(i.checked_sub(1)?)?;
    m.contains(addr).then(|| m.clone())
}

/// The image named `name` (case-insensitive, `.dll` optional).
pub fn image_named(name: &str) -> Option<Arc<Image>> {
    let want = name.to_ascii_lowercase();
    let want = want.rsplit(['\\', '/']).next().unwrap_or(&want).to_string();
    let list = IMAGES.read().unwrap();
    list.iter()
        .find(|m| {
            let n = m.name.to_ascii_lowercase();
            n == want || n.strip_suffix(".dll") == Some(&want) || n.strip_suffix(".exe") == Some(&want)
        })
        .cloned()
}

/// The main executable (the first image loaded).
static MAIN: OnceLock<Arc<Image>> = OnceLock::new();

pub fn main_image() -> Option<Arc<Image>> {
    MAIN.get().cloned()
}

fn round_up(n: usize, to: usize) -> usize {
    n.div_ceil(to) * to
}

fn read_u16(d: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(d[at..at + 2].try_into().unwrap())
}
fn read_u32(d: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(d[at..at + 4].try_into().unwrap())
}

/// Where unresolved imports go: a stub per import that names it when called.
struct Missing {
    names: Vec<String>,
    area: usize,
    used: usize,
}
static MISSING: Mutex<Missing> = Mutex::new(Missing { names: Vec::new(), area: 0, used: 0 });
const STUB_SIZE: usize = 32;
const STUB_AREA: usize = 4 << 20;

extern "win64" fn missing_called(index: usize) -> ! {
    let name = MISSING.lock().map(|m| m.names.get(index).cloned()).ok().flatten();
    eprintln!(
        "xcl-linux: the title called {}, which is not implemented",
        name.as_deref().unwrap_or("an unknown import")
    );
    crate::k32::process::flush_and_exit(0xC000_0139u32 as i32);
}

/// A stub for `dll!sym` that reports the call.
pub fn missing_stub(dll: &str, sym: &ImportSymbol) -> usize {
    let mut m = MISSING.lock().unwrap();
    if m.area == 0 {
        // SAFETY: a fresh mapping for generated code.
        let a = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                STUB_AREA,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(a, libc::MAP_FAILED);
        m.area = a as usize;
        add_signal_range(m.area, STUB_AREA);
    }
    if (m.used + 1) * STUB_SIZE > STUB_AREA {
        return missing_called as *const () as usize;
    }
    let index = m.names.len();
    m.names.push(format!("{dll}!{sym}"));
    let at = m.area + m.used * STUB_SIZE;
    m.used += 1;
    let mut code = Vec::with_capacity(STUB_SIZE);
    code.extend_from_slice(&[0x48, 0xB9]); // mov rcx, imm64
    code.extend_from_slice(&(index as u64).to_le_bytes());
    code.extend_from_slice(&[0x48, 0xB8]); // mov rax, imm64
    code.extend_from_slice(&(missing_called as *const () as u64).to_le_bytes());
    code.extend_from_slice(&[0xFF, 0xE0]); // jmp rax
    // SAFETY: our RWX stub area.
    unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len()) };
    at
}

/// Imports traced by `XCL_TRACE` (comma-separated parts of `dll!name`,
/// or `*`): a thunk that prints the call, then jumps to the function.
static TRACED: Mutex<(Vec<String>, usize, usize)> = Mutex::new((Vec::new(), 0, 0));
const TRACE_SIZE: usize = 160;

extern "win64" fn traced_call(index: usize, rcx: usize, rdx: usize, ret: usize) {
    let name = TRACED.lock().map(|t| t.0.get(index).cloned()).ok().flatten().unwrap_or_default();
    eprintln!("xcl-trace [{}] {name}({rcx:#x}, {rdx:#x}) from {}", crate::thread::current_tid(), crate::except::where_is(ret as u64));
}

fn trace_wanted(dll: &str, name: &str) -> bool {
    static WANT: OnceLock<Vec<String>> = OnceLock::new();
    let want = WANT.get_or_init(|| {
        std::env::var("XCL_TRACE").map(|v| v.split(',').map(|p| p.trim().to_ascii_lowercase()).filter(|p| !p.is_empty()).collect()).unwrap_or_default()
    });
    if want.is_empty() {
        return false;
    }
    let full = format!("{}!{}", dll.to_ascii_lowercase(), name.to_ascii_lowercase());
    want.iter().any(|w| w == "*" || full.contains(w.as_str()))
}

fn trace_stub(dll: &str, name: &str, target: usize) -> usize {
    let mut t = TRACED.lock().unwrap();
    if t.1 == 0 {
        // SAFETY: a fresh mapping for generated code.
        let a = unsafe {
            libc::mmap(std::ptr::null_mut(), STUB_AREA, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0)
        };
        assert_ne!(a, libc::MAP_FAILED);
        t.1 = a as usize;
        add_signal_range(t.1, STUB_AREA);
    }
    if (t.2 + 1) * TRACE_SIZE > STUB_AREA {
        return target;
    }
    let index = t.0.len();
    t.0.push(format!("{dll}!{name}"));
    let at = t.1 + t.2 * TRACE_SIZE;
    t.2 += 1;
    let mut c: Vec<u8> = Vec::with_capacity(TRACE_SIZE);
    c.extend_from_slice(&[0x48, 0x81, 0xEC, 0x88, 0, 0, 0]); // sub rsp, 0x88
    c.extend_from_slice(&[0x48, 0x89, 0x4C, 0x24, 0x20, 0x48, 0x89, 0x54, 0x24, 0x28]); // save rcx, rdx
    c.extend_from_slice(&[0x4C, 0x89, 0x44, 0x24, 0x30, 0x4C, 0x89, 0x4C, 0x24, 0x38]); // save r8, r9
    for (r, off) in [(0x44u8, 0x40u8), (0x4C, 0x50), (0x54, 0x60), (0x5C, 0x70)] {
        c.extend_from_slice(&[0xF3, 0x0F, 0x7F, r, 0x24, off]); // movdqu [rsp+off], xmmN
    }
    c.extend_from_slice(&[0x4C, 0x8B, 0x8C, 0x24, 0x88, 0, 0, 0]); // mov r9, [rsp+0x88] (the return address)
    c.extend_from_slice(&[0x49, 0x89, 0xD0]); // mov r8, rdx
    c.extend_from_slice(&[0x48, 0x89, 0xCA]); // mov rdx, rcx
    c.extend_from_slice(&[0x48, 0xB9]); // mov rcx, index
    c.extend_from_slice(&(index as u64).to_le_bytes());
    c.extend_from_slice(&[0x48, 0xB8]); // mov rax, traced_call
    c.extend_from_slice(&(traced_call as *const () as u64).to_le_bytes());
    c.extend_from_slice(&[0xFF, 0xD0]); // call rax
    c.extend_from_slice(&[0x48, 0x8B, 0x4C, 0x24, 0x20, 0x48, 0x8B, 0x54, 0x24, 0x28]);
    c.extend_from_slice(&[0x4C, 0x8B, 0x44, 0x24, 0x30, 0x4C, 0x8B, 0x4C, 0x24, 0x38]);
    for (r, off) in [(0x44u8, 0x40u8), (0x4C, 0x50), (0x54, 0x60), (0x5C, 0x70)] {
        c.extend_from_slice(&[0xF3, 0x0F, 0x6F, r, 0x24, off]);
    }
    c.extend_from_slice(&[0x48, 0x81, 0xC4, 0x88, 0, 0, 0]); // add rsp, 0x88
    c.extend_from_slice(&[0x48, 0xB8]);
    c.extend_from_slice(&(target as u64).to_le_bytes());
    c.extend_from_slice(&[0xFF, 0xE0]); // jmp rax
    assert!(c.len() <= TRACE_SIZE);
    // SAFETY: our RWX stub area.
    unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), at as *mut u8, c.len()) };
    at
}

/// Rebinds an import of a title DLL's export (`dll`, name, address) to
/// another address (the Bink movie skipping of `xl-hle`).
pub static TITLE_IMPORT: std::sync::OnceLock<fn(&str, &str, usize) -> usize> = std::sync::OnceLock::new();

/// How imports are bound: our exports, then images already mapped (or
/// mapped now from the importer's folder), else a stub.
pub fn bind(dll: &str, sym: &ImportSymbol, folder: &Path) -> Option<usize> {
    let found = match sym {
        ImportSymbol::Name { name, .. } => crate::exports::lookup(dll, name),
        // Ordinal imports are registered as `#n`.
        ImportSymbol::Ordinal(n) => crate::exports::lookup(dll, &format!("#{n}")),
    };
    if let Some(a) = found {
        if trace_wanted(dll, &sym.to_string()) {
            return Some(trace_stub(dll, &sym.to_string(), a));
        }
        let m = marked(sym, a);
        // `XCL_CALL_TIMES=1`: timed (not the runtime's copies marks wraps).
        let name = sym.to_string();
        if m == a && crate::calltimes::on() && !crate::calltimes::unwrapped(&name) {
            return Some(crate::calltimes::wrap(&name, a));
        }
        return Some(m);
    }
    if crate::exports::has_family(dll) {
        return None;
    }
    let image = match image_named(dll) {
        Some(m) => m,
        None => {
            let file = find_file(folder, dll)?;
            load(&file).ok()?
        }
    };
    let address = image.export(sym)?;
    let address = marked(sym, address);
    match (sym, TITLE_IMPORT.get()) {
        (ImportSymbol::Name { name, .. }, Some(hook)) => Some(hook(dll, name, address)),
        _ => Some(address),
    }
}

/// The runtime's `memcpy`, `memmove` and `memset`, whichever DLL they come
/// from, mark what they write into the descriptor heap ([`crate::marks`]).
fn marked(sym: &ImportSymbol, address: usize) -> usize {
    match sym {
        ImportSymbol::Name { name, .. } if crate::title_patch::marks_wanted() => crate::marks::import(name, address),
        _ => address,
    }
}

/// `folder/dll`, matching the name without regard to case.
pub fn find_file(folder: &Path, dll: &str) -> Option<PathBuf> {
    let want = dll.to_ascii_lowercase();
    let want = if want.contains('.') { want } else { format!("{want}.dll") };
    std::fs::read_dir(folder)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .find(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.to_ascii_lowercase() == want))
}

/// Imports that were bound to stubs, per image (for the census and logs).
pub static UNRESOLVED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Maps the image at `path`, its dependencies first.
pub fn load(path: &Path) -> Result<Arc<Image>, String> {
    let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let info = ImageInfo::parse(&data).map_err(|e| format!("{}: {e}", path.display()))?;
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("?").to_string();
    let size = round_up(info.size_of_image as usize, PAGE);

    // SAFETY: a new mapping, at the preferred base if that is free.
    let mut base = unsafe {
        libc::mmap(
            info.image_base as *mut _,
            size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
            -1,
            0,
        )
    };
    if base == libc::MAP_FAILED || base as u64 != info.image_base {
        if base != libc::MAP_FAILED {
            // SAFETY: the mapping just made.
            unsafe { libc::munmap(base, size) };
        }
        // SAFETY: anywhere.
        base = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if base == libc::MAP_FAILED {
            return Err(format!("{name}: no room for {size:#x} bytes"));
        }
    }
    let base = base as usize;
    // SAFETY (until the end): the mapping is ours and `size` long.
    let mem = unsafe { std::slice::from_raw_parts_mut(base as *mut u8, size) };

    let opt = xl_pe::layout::optional_header_offset(&data).ok_or("no optional header")?;
    let headers = (read_u32(&data, opt + 0x3c) as usize).min(data.len()).min(size);
    mem[..headers].copy_from_slice(&data[..headers]);
    for s in &info.sections {
        let len = (s.file_size as usize).min(if s.virtual_size == 0 { usize::MAX } else { s.virtual_size as usize });
        let from = s.file_offset as usize;
        let to = s.rva as usize;
        if len == 0 || from >= data.len() || to >= size {
            continue;
        }
        let len = len.min(data.len() - from).min(size - to);
        mem[to..to + len].copy_from_slice(&data[from..from + len]);
    }

    // Relocations.
    let delta = (base as u64).wrapping_sub(info.image_base);
    if delta != 0 {
        let dd = xl_pe::layout::data_directory_offset(&data, 5).ok_or("no relocation directory")?;
        let (rva, len) = (read_u32(&data, dd) as usize, read_u32(&data, dd + 4) as usize);
        if rva == 0 || len == 0 {
            return Err(format!("{name}: cannot go to {base:#x} without relocations"));
        }
        let mut at = rva;
        while at + 8 <= rva + len {
            let page = u32::from_le_bytes(mem[at..at + 4].try_into().unwrap()) as usize;
            let block = u32::from_le_bytes(mem[at + 4..at + 8].try_into().unwrap()) as usize;
            if block < 8 {
                break;
            }
            for e in (at + 8..at + block).step_by(2) {
                let v = u16::from_le_bytes(mem[e..e + 2].try_into().unwrap());
                let (kind, off) = (v >> 12, (v & 0xfff) as usize);
                let p = page + off;
                match kind {
                    0 => {}
                    10 => {
                        let old = u64::from_le_bytes(mem[p..p + 8].try_into().unwrap());
                        mem[p..p + 8].copy_from_slice(&old.wrapping_add(delta).to_le_bytes());
                    }
                    3 => {
                        let old = u32::from_le_bytes(mem[p..p + 4].try_into().unwrap());
                        mem[p..p + 4].copy_from_slice(&old.wrapping_add(delta as u32).to_le_bytes());
                    }
                    k => return Err(format!("{name}: relocation type {k}")),
                }
            }
            at += block;
        }
    }

    let (pdata_rva, pdata_len) = xl_pe::layout::data_directory_offset(&data, 3)
        .map(|dd| (read_u32(&data, dd) as usize, read_u32(&data, dd + 4) as usize))
        .unwrap_or((0, 0));
    let mut exports = HashMap::new();
    let mut ordinals = HashMap::new();
    for e in &info.exports {
        let addr = match (&e.rva, &e.forward) {
            (Some(rva), _) => base + *rva as usize,
            (None, Some(fwd)) => match resolve_forward(fwd, path.parent().unwrap_or(Path::new("."))) {
                Some(a) => a,
                None => continue,
            },
            _ => continue,
        };
        if let Some(n) = &e.name {
            exports.insert(n.clone(), addr);
        }
        ordinals.insert(e.ordinal, addr);
    }

    // Static TLS.
    let (tls, tls_callbacks) = match &info.tls {
        Some(t) => {
            let d = base + t.directory_rva as usize;
            // SAFETY: the TLS directory, inside the image.
            let (start, end, index, callbacks, zero) = unsafe {
                (
                    *(d as *const u64) as usize,
                    *((d + 8) as *const u64) as usize,
                    *((d + 16) as *const u64) as usize,
                    *((d + 24) as *const u64) as usize,
                    *((d + 32) as *const u32) as usize,
                )
            };
            let slot = NEXT_TLS_SLOT.fetch_add(1, Ordering::Relaxed);
            if index != 0 {
                // SAFETY: `_tls_index`, inside the image (still writable).
                unsafe { *(index as *mut u32) = slot as u32 };
            }
            let mut cbs = Vec::new();
            if callbacks != 0 {
                let mut p = callbacks;
                // SAFETY: the null-terminated callback array, inside the image.
                while let Some(cb) = Some(unsafe { *(p as *const u64) } as usize).filter(|&c| c != 0) {
                    cbs.push(cb);
                    p += 8;
                }
            }
            (Some(TlsTemplate { start, end, zero_fill: zero, slot }), cbs)
        }
        None => (None, Vec::new()),
    };

    let image = Arc::new(Image {
        name: name.clone(),
        path: path.to_path_buf(),
        base,
        size,
        entry: if info.entry_rva != 0 { base + info.entry_rva as usize } else { 0 },
        is_dll: info.is_dll(),
        stack_reserve: info.stack_reserve as usize,
        pdata: (base + pdata_rva, pdata_len / 12),
        exports,
        ordinals,
        tls,
        tls_callbacks,
    });
    {
        let mut list = IMAGES.write().unwrap();
        let i = list.partition_point(|m| m.base < base);
        list.insert(i, image.clone());
    }
    add_signal_range(base, size);
    if !image.is_dll {
        let _ = MAIN.set(image.clone());
        // SAFETY: the PEB's image base field.
        unsafe { *((crate::teb::peb() + crate::teb::PEB_IMAGE_BASE) as *mut u64) = base as u64 };
    }
    if let Some(t) = image.tls {
        add_tls_to_threads(t);
    }

    // Imports (after registering: a dependency may import from us).
    let folder = path.parent().unwrap_or(Path::new(".")).to_path_buf();
    for module in &info.imports {
        for entry in &module.entries {
            let addr = bind(&module.dll, &entry.symbol, &folder).unwrap_or_else(|| {
                UNRESOLVED.lock().unwrap().push(format!("{name}: {}!{}", module.dll, entry.symbol));
                missing_stub(&module.dll, &entry.symbol)
            });
            let slot = entry.iat_slot_rva as usize;
            mem[slot..slot + 8].copy_from_slice(&(addr as u64).to_le_bytes());
        }
    }

    // Protections, last.
    // SAFETY: our mapping.
    unsafe { libc::mprotect(base as *mut _, round_up(headers.max(1), PAGE), libc::PROT_READ) };
    for s in &info.sections {
        let c = s.characteristics;
        let mut prot = 0;
        if c & 0x4000_0000 != 0 {
            prot |= libc::PROT_READ;
        }
        if c & 0x8000_0000 != 0 {
            prot |= libc::PROT_READ | libc::PROT_WRITE;
        }
        if c & 0x2000_0000 != 0 {
            prot |= libc::PROT_READ | libc::PROT_EXEC;
        }
        let start = s.rva as usize & !(PAGE - 1);
        let end = round_up(s.rva as usize + (s.virtual_size.max(s.file_size) as usize), PAGE).min(size);
        if end > start {
            // SAFETY: inside our mapping.
            unsafe { libc::mprotect((base + start) as *mut _, end - start, prot) };
        }
    }
    Ok(image)
}

fn resolve_forward(fwd: &str, folder: &Path) -> Option<usize> {
    let (dll, what) = fwd.split_once('.')?;
    let sym = match what.strip_prefix('#') {
        Some(n) => ImportSymbol::Ordinal(n.parse().ok()?),
        None => ImportSymbol::Name { hint: 0, name: what.to_string() },
    };
    bind(&format!("{dll}.dll"), &sym, folder)
}

// --- Static TLS ------------------------------------------------------------

static NEXT_TLS_SLOT: AtomicUsize = AtomicUsize::new(0);
const TLS_ARRAY_SLOTS: usize = 128;

/// TEBs of live title threads, for TLS of images loaded later.
static TEBS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

fn tls_block(t: &TlsTemplate) -> usize {
    let len = t.end - t.start;
    let total = (len + t.zero_fill).max(16);
    // SAFETY: a fresh zeroed block, 16-aligned; never freed while the thread
    // lives (freed with the thread, see `thread_tls_exit`). In the host's
    // heap: in the shared space (`space_heap`) a thread's block was found
    // zeroed, its static-init epoch gone, and the title divided by a static
    // not yet set (the title executable, +0x1c88d3e).
    let b = unsafe { libc::calloc(1, total + 64) } as usize;
    let b = (b + 63) & !63;
    // SAFETY: the template, inside the image.
    unsafe { std::ptr::copy_nonoverlapping(t.start as *const u8, b as *mut u8, len) };
    b
}

/// Gives the calling thread's TEB its TLS array and every image's block.
pub fn thread_tls_init(teb: usize) {
    // SAFETY: an array we own for the thread's life.
    let array = unsafe { libc::calloc(TLS_ARRAY_SLOTS, 8) } as *mut usize;
    for m in images() {
        if let Some(t) = m.tls
            && t.slot < TLS_ARRAY_SLOTS
        {
            // SAFETY: inside the array.
            unsafe { *array.add(t.slot) = tls_block(&t) };
        }
    }
    // SAFETY: the TEB is ours.
    unsafe { crate::teb::write(teb, crate::teb::TEB_TLS_POINTER, array as u64) };
    TEBS.lock().unwrap().push(teb);
}

pub fn thread_tls_exit(teb: usize) {
    TEBS.lock().unwrap().retain(|&t| t != teb);
}

fn add_tls_to_threads(t: TlsTemplate) {
    for &teb in TEBS.lock().unwrap().iter() {
        // SAFETY: a live title thread's TEB and array.
        unsafe {
            let array = crate::teb::read::<u64>(teb, crate::teb::TEB_TLS_POINTER) as *mut usize;
            if !array.is_null() && t.slot < TLS_ARRAY_SLOTS {
                *array.add(t.slot) = tls_block(&t);
            }
        }
    }
}

/// Runs `image`'s TLS callbacks with `reason` (1 attach, 2 thread attach,
/// 3 thread detach, 0 detach).
pub fn run_tls_callbacks(image: &Image, reason: u32) {
    for &cb in &image.tls_callbacks {
        // SAFETY: a TLS callback of the image, `PIMAGE_TLS_CALLBACK`.
        let f: extern "win64" fn(usize, u32, usize) = unsafe { std::mem::transmute(cb) };
        f(image.base, reason, 0);
    }
}

/// Calls a DLL's entry point with `reason`.
pub fn call_dll_main(image: &Image, reason: u32) -> bool {
    if !image.is_dll || image.entry == 0 {
        return true;
    }
    // SAFETY: `DllMain`.
    let f: extern "win64" fn(usize, u32, usize) -> i32 = unsafe { std::mem::transmute(image.entry) };
    f(image.base, reason, 0) != 0
}

/// Parses the import table only (for the census).
pub fn imports_of(path: &Path) -> Result<Vec<(String, ImportSymbol)>, String> {
    let data = std::fs::read(path).map_err(|e| e.to_string())?;
    let info = ImageInfo::parse(&data).map_err(|e| e.to_string())?;
    let _ = read_u16;
    Ok(info
        .imports
        .iter()
        .flat_map(|m| m.entries.iter().map(move |e| (m.dll.clone(), e.symbol.clone())))
        .collect())
}
