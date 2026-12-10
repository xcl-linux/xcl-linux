//! Path-based file APIs on the title's file system ([`crate::vfs`]):
//! opening, attributes, folders, finding files, the current directory.

#![allow(non_snake_case, clippy::too_many_arguments)]

use std::os::unix::fs::MetadataExt;
use std::sync::{Arc, Mutex};

use super::file::{errno_to_win, File};
use super::{astr, put_ansi, put_wide, wstr};
use crate::handles::{self, Object, INVALID_HANDLE_VALUE};
use crate::teb::set_last_error;
use crate::vfs::{self, DirEntry, Target};

fn last_errno() -> i32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

fn fail<T>(e: u32, v: T) -> T {
    set_last_error(e);
    v
}

pub const GENERIC_READ: u32 = 0x8000_0000;
pub const GENERIC_WRITE: u32 = 0x4000_0000;
pub const GENERIC_ALL: u32 = 0x1000_0000;

/// An open file: a descriptor, the Linux path, whether it existed before.
pub struct Opened {
    pub fd: i32,
    pub path: String,
    pub existed: bool,
}

/// Opens a title path with Windows semantics (`disposition`: 1 create new,
/// 2 create always, 3 open existing, 4 open always, 5 truncate existing).
pub fn open_fd(path: &str, read: bool, write: bool, disposition: u32) -> Result<Opened, u32> {
    let r = open_fd_inner(path, read, write, disposition);
    static LOG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *LOG.get_or_init(|| std::env::var_os("XEL_LOG_FILES").is_some()) {
        match &r {
            Ok(o) => eprintln!("xel-linux: open {path} (r{} w{} d{disposition}) -> {}", read as u8, write as u8, o.path),
            Err(e) => eprintln!("xel-linux: open {path} (r{} w{} d{disposition}) failed: {e}", read as u8, write as u8),
        }
    }
    r
}

fn open_fd_inner(path: &str, read: bool, write: bool, disposition: u32) -> Result<Opened, u32> {
    let v = vfs::get();
    let t = v.classify(path);
    if t == Target::Unmapped {
        return Err(3);
    }
    let existing = v.existing(&t);
    let existed = existing.is_some();
    match disposition {
        1 if existed => return Err(80),
        3 | 5 if !existed => return Err(2),
        1..=5 => {}
        _ => return Err(87),
    }
    let is_dir = existing.as_ref().is_some_and(|p| p.is_dir());
    let creates = !existed && matches!(disposition, 1 | 2 | 4);
    let truncates = existed && matches!(disposition, 2 | 5);
    let lp = if is_dir {
        existing.unwrap()
    } else if write || creates || truncates {
        v.for_write(&t, !truncates)?
    } else {
        existing.unwrap()
    };
    let mut flags = libc::O_CLOEXEC;
    if is_dir {
        flags |= libc::O_RDONLY | libc::O_DIRECTORY;
    } else {
        flags |= match (read, write) {
            (_, false) => libc::O_RDONLY,
            (false, true) => libc::O_WRONLY,
            (true, true) => libc::O_RDWR,
        };
        if creates {
            flags |= libc::O_CREAT;
        }
        if truncates {
            flags |= libc::O_TRUNC;
        }
    }
    let c = std::ffi::CString::new(lp.to_string_lossy().as_bytes()).map_err(|_| 123u32)?;
    // SAFETY: open(2).
    let fd = unsafe { libc::open(c.as_ptr(), flags, 0o644) };
    if fd < 0 {
        return Err(errno_to_win(last_errno()));
    }
    Ok(Opened { fd, path: lp.to_string_lossy().into_owned(), existed })
}

pub fn open(path: &str, access: u32, disposition: u32) -> Result<usize, u32> {
    let read = access & (GENERIC_READ | GENERIC_ALL | 1) != 0;
    let write = access & (GENERIC_WRITE | GENERIC_ALL | 2 | 4 | 0x10000) != 0;
    let o = open_fd(path, read, write, disposition)?;
    let h = handles::insert(Object::File(Arc::new(File::new(o.fd, o.path))));
    set_last_error(if o.existed && matches!(disposition, 2 | 4) { 183 } else { 0 });
    Ok(h)
}

pub unsafe extern "win64" fn CreateFileW(name: *const u16, access: u32, _share: u32, _sa: usize, disp: u32, _flags: u32, _t: usize) -> usize {
    // SAFETY: the title's string.
    let n = unsafe { wstr(name) };
    open(&n, access, disp).unwrap_or_else(|e| fail(e, INVALID_HANDLE_VALUE))
}

pub unsafe extern "win64" fn CreateFileA(name: *const u8, access: u32, _share: u32, _sa: usize, disp: u32, _flags: u32, _t: usize) -> usize {
    // SAFETY: the title's string.
    let n = unsafe { astr(name) };
    open(&n, access, disp).unwrap_or_else(|e| fail(e, INVALID_HANDLE_VALUE))
}

pub unsafe extern "win64" fn CreateFile2(name: *const u16, access: u32, _share: u32, disp: u32, _params: usize) -> usize {
    // SAFETY: the title's string.
    let n = unsafe { wstr(name) };
    open(&n, access, disp).unwrap_or_else(|e| fail(e, INVALID_HANDLE_VALUE))
}

fn file(h: usize) -> Option<Arc<File>> {
    match &*handles::get(h)? {
        Object::File(f) => Some(f.clone()),
        _ => None,
    }
}

fn fstat(fd: i32) -> Option<libc::stat> {
    // SAFETY: fstat(2) into a zeroed buffer.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    (unsafe { libc::fstat(fd, &mut st) } == 0).then_some(st)
}

pub unsafe extern "win64" fn GetFileSizeEx(h: usize, size: *mut i64) -> u32 {
    let Some(st) = file(h).and_then(|f| fstat(f.fd)) else { return fail(6, 0) };
    // SAFETY: out parameter.
    unsafe { *size = st.st_size };
    1
}

pub unsafe extern "win64" fn GetFileSize(h: usize, hi: *mut u32) -> u32 {
    let Some(st) = file(h).and_then(|f| fstat(f.fd)) else { return fail(6, u32::MAX) };
    if !hi.is_null() {
        // SAFETY: out parameter.
        unsafe { *hi = (st.st_size as u64 >> 32) as u32 };
    }
    st.st_size as u32
}

pub extern "win64" fn SetEndOfFile(h: usize) -> u32 {
    let Some(f) = file(h) else { return fail(6, 0) };
    // SAFETY: on our descriptor.
    let ok = unsafe {
        let at = libc::lseek(f.fd, 0, libc::SEEK_CUR);
        libc::ftruncate(f.fd, at) == 0
    };
    u32::from(ok)
}

// --- Attributes and times ---------------------------------------------------

pub const FILE_ATTRIBUTE_READONLY: u32 = 0x1;
pub const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x10;
pub const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;

fn attributes_of(dir: bool) -> u32 {
    if dir { FILE_ATTRIBUTE_DIRECTORY } else { FILE_ATTRIBUTE_NORMAL }
}

pub fn filetime(sec: i64, nsec: i64) -> u64 {
    ((sec + 11_644_473_600).max(0) as u64) * 10_000_000 + (nsec as u64) / 100
}

/// `(attributes, created, accessed, written, size)` of a title path.
pub fn stat_path(path: &str) -> Result<(u32, u64, u64, u64, u64), u32> {
    let v = vfs::get();
    let t = v.classify(path);
    if t == Target::Unmapped {
        return Err(3);
    }
    let Some(p) = v.existing(&t) else {
        // Not found: the file, or a folder on the way.
        let parent = path.trim_end_matches(['\\', '/']).rsplit_once(['\\', '/']).map(|(d, _)| d.to_string());
        return Err(match parent {
            Some(d) if !d.is_empty() && !d.ends_with(':') && !v.is_dir(&v.classify(&d)) => 3,
            _ => 2,
        });
    };
    let md = std::fs::metadata(&p).map_err(|e| errno_to_win(e.raw_os_error().unwrap_or(0)))?;
    Ok(info_of(&md))
}

fn info_of(md: &std::fs::Metadata) -> (u32, u64, u64, u64, u64) {
    (
        attributes_of(md.is_dir()),
        filetime(md.ctime(), md.ctime_nsec()),
        filetime(md.atime(), md.atime_nsec()),
        filetime(md.mtime(), md.mtime_nsec()),
        if md.is_dir() { 0 } else { md.len() },
    )
}

pub unsafe extern "win64" fn GetFileAttributesW(name: *const u16) -> u32 {
    // SAFETY: the title's string.
    stat_path(&unsafe { wstr(name) }).map_or_else(|e| fail(e, u32::MAX), |s| s.0)
}

pub unsafe extern "win64" fn GetFileAttributesA(name: *const u8) -> u32 {
    // SAFETY: the title's string.
    stat_path(&unsafe { astr(name) }).map_or_else(|e| fail(e, u32::MAX), |s| s.0)
}

unsafe fn put_attribute_data(s: (u32, u64, u64, u64, u64), out: *mut u8) {
    // SAFETY: `WIN32_FILE_ATTRIBUTE_DATA`, 36 bytes (by the caller).
    unsafe {
        (out as *mut u32).write_unaligned(s.0);
        (out.add(4) as *mut u64).write_unaligned(s.1);
        (out.add(12) as *mut u64).write_unaligned(s.2);
        (out.add(20) as *mut u64).write_unaligned(s.3);
        (out.add(28) as *mut u32).write_unaligned((s.4 >> 32) as u32);
        (out.add(32) as *mut u32).write_unaligned(s.4 as u32);
    }
}

pub unsafe extern "win64" fn GetFileAttributesExW(name: *const u16, _level: u32, out: *mut u8) -> u32 {
    // SAFETY: the title's string.
    match stat_path(&unsafe { wstr(name) }) {
        Ok(s) => {
            // SAFETY: the caller's buffer.
            unsafe { put_attribute_data(s, out) };
            1
        }
        Err(e) => fail(e, 0),
    }
}

pub unsafe extern "win64" fn GetFileAttributesExA(name: *const u8, _level: u32, out: *mut u8) -> u32 {
    // SAFETY: the title's string.
    match stat_path(&unsafe { astr(name) }) {
        Ok(s) => {
            // SAFETY: the caller's buffer.
            unsafe { put_attribute_data(s, out) };
            1
        }
        Err(e) => fail(e, 0),
    }
}

pub unsafe extern "win64" fn SetFileAttributesW(name: *const u16, _attrs: u32) -> u32 {
    // SAFETY: the title's string.
    match stat_path(&unsafe { wstr(name) }) {
        Ok(_) => 1,
        Err(e) => fail(e, 0),
    }
}

pub unsafe extern "win64" fn GetFileInformationByHandle(h: usize, out: *mut u8) -> u32 {
    let Some(f) = file(h) else { return fail(6, 0) };
    let Some(st) = fstat(f.fd) else { return fail(6, 0) };
    let dir = st.st_mode & libc::S_IFMT == libc::S_IFDIR;
    // SAFETY: `BY_HANDLE_FILE_INFORMATION`, 52 bytes.
    unsafe {
        std::ptr::write_bytes(out, 0, 52);
        (out as *mut u32).write_unaligned(attributes_of(dir));
        (out.add(4) as *mut u64).write_unaligned(filetime(st.st_ctime, st.st_ctime_nsec));
        (out.add(12) as *mut u64).write_unaligned(filetime(st.st_atime, st.st_atime_nsec));
        (out.add(20) as *mut u64).write_unaligned(filetime(st.st_mtime, st.st_mtime_nsec));
        (out.add(28) as *mut u32).write_unaligned(st.st_dev as u32);
        (out.add(32) as *mut u32).write_unaligned((st.st_size as u64 >> 32) as u32);
        (out.add(36) as *mut u32).write_unaligned(st.st_size as u32);
        (out.add(40) as *mut u32).write_unaligned(st.st_nlink as u32);
        (out.add(44) as *mut u32).write_unaligned((st.st_ino >> 32) as u32);
        (out.add(48) as *mut u32).write_unaligned(st.st_ino as u32);
    }
    1
}

pub unsafe extern "win64" fn GetFileTime(h: usize, created: *mut u64, accessed: *mut u64, written: *mut u64) -> u32 {
    let Some(st) = file(h).and_then(|f| fstat(f.fd)) else { return fail(6, 0) };
    // SAFETY: the caller's optional out parameters.
    unsafe {
        for (p, t) in [
            (created, filetime(st.st_ctime, st.st_ctime_nsec)),
            (accessed, filetime(st.st_atime, st.st_atime_nsec)),
            (written, filetime(st.st_mtime, st.st_mtime_nsec)),
        ] {
            if !p.is_null() {
                p.write_unaligned(t);
            }
        }
    }
    1
}

pub unsafe extern "win64" fn SetFileTime(h: usize, _c: *const u64, accessed: *const u64, written: *const u64) -> u32 {
    let Some(f) = file(h) else { return fail(6, 0) };
    let ts = |p: *const u64| {
        if p.is_null() {
            libc::timespec { tv_sec: 0, tv_nsec: libc::UTIME_OMIT }
        } else {
            // SAFETY: the caller's FILETIME.
            let t = unsafe { p.read_unaligned() };
            let ns = t as i128 * 100 - 11_644_473_600i128 * 1_000_000_000;
            libc::timespec { tv_sec: (ns / 1_000_000_000) as i64, tv_nsec: (ns % 1_000_000_000) as i64 }
        }
    };
    let times = [ts(accessed), ts(written)];
    // SAFETY: futimens(2) on our descriptor.
    u32::from(unsafe { libc::futimens(f.fd, times.as_ptr()) } == 0)
}

// --- Folders, deleting, moving ---------------------------------------------

fn with_path(path: String, f: impl FnOnce(&vfs::Vfs, Target) -> Result<(), u32>) -> u32 {
    let v = vfs::get();
    let t = v.classify(&path);
    match f(v, t) {
        Ok(()) => 1,
        Err(e) => fail(e, 0),
    }
}

pub unsafe extern "win64" fn DeleteFileW(name: *const u16) -> u32 {
    // SAFETY: the title's string.
    with_path(unsafe { wstr(name) }, |v, t| v.remove(&t, false))
}

pub unsafe extern "win64" fn DeleteFileA(name: *const u8) -> u32 {
    // SAFETY: the title's string.
    with_path(unsafe { astr(name) }, |v, t| v.remove(&t, false))
}

pub unsafe extern "win64" fn CreateDirectoryW(name: *const u16, _sa: usize) -> u32 {
    // SAFETY: the title's string.
    with_path(unsafe { wstr(name) }, |v, t| v.mkdir(&t))
}

pub unsafe extern "win64" fn CreateDirectoryA(name: *const u8, _sa: usize) -> u32 {
    // SAFETY: the title's string.
    with_path(unsafe { astr(name) }, |v, t| v.mkdir(&t))
}

pub unsafe extern "win64" fn RemoveDirectoryW(name: *const u16) -> u32 {
    // SAFETY: the title's string.
    with_path(unsafe { wstr(name) }, |v, t| v.remove(&t, true))
}

pub unsafe extern "win64" fn MoveFileExW(from: *const u16, to: *const u16, flags: u32) -> u32 {
    // SAFETY: the title's strings.
    let (a, b) = unsafe { (wstr(from), wstr(to)) };
    if to.is_null() {
        return with_path(a, |v, t| v.remove(&t, false));
    }
    let v = vfs::get();
    match v.rename(&v.classify(&a), &v.classify(&b), flags & 1 != 0) {
        Ok(()) => 1,
        Err(e) => fail(e, 0),
    }
}

pub unsafe extern "win64" fn MoveFileW(from: *const u16, to: *const u16) -> u32 {
    // SAFETY: as above.
    unsafe { MoveFileExW(from, to, 0) }
}

fn copy_file(a: &str, b: &str, fail_if_exists: bool) -> Result<(), u32> {
    let v = vfs::get();
    let src = v.existing(&v.classify(a)).ok_or(2u32)?;
    let to = v.classify(b);
    if fail_if_exists && v.existing(&to).is_some() {
        return Err(80);
    }
    let dest = v.for_write(&to, false)?;
    std::fs::copy(src, dest).map(|_| ()).map_err(|e| errno_to_win(e.raw_os_error().unwrap_or(0)))
}

pub unsafe extern "win64" fn CopyFileW(from: *const u16, to: *const u16, fail_if_exists: u32) -> u32 {
    // SAFETY: the title's strings.
    let (a, b) = unsafe { (wstr(from), wstr(to)) };
    match copy_file(&a, &b, fail_if_exists != 0) {
        Ok(()) => 1,
        Err(e) => fail(e, 0),
    }
}

/// `CopyFile2` returns an HRESULT; the extended parameters' first flag
/// word says whether an existing destination fails it.
pub unsafe extern "win64" fn CopyFile2(from: *const u16, to: *const u16, params: *const u32) -> u32 {
    // SAFETY: the title's strings and optional COPYFILE2_EXTENDED_PARAMETERS.
    let (a, b, flags) = unsafe { (wstr(from), wstr(to), if params.is_null() { 0 } else { *params.add(1) }) };
    match copy_file(&a, &b, flags & 1 != 0) {
        Ok(()) => 0,
        Err(e) => 0x8007_0000 | e,
    }
}

pub extern "win64" fn CreateHardLinkW(_new: *const u16, _existing: *const u16, _sa: usize) -> u32 {
    fail(50, 0)
}

pub extern "win64" fn CreateSymbolicLinkW(_link: *const u16, _target: *const u16, _flags: u32) -> u32 {
    fail(50, 0)
}

// --- Finding files ---------------------------------------------------------

pub struct Find {
    entries: Vec<DirEntry>,
    next: usize,
}

fn find_first(spec: &str) -> Result<Mutex<Find>, u32> {
    let v = vfs::get();
    let spec = spec.replace('/', "\\");
    let (dir, pat) = match spec.rsplit_once('\\') {
        Some((d, p)) => (if d.is_empty() || d.ends_with(':') { format!("{d}\\") } else { d.to_string() }, p.to_string()),
        None => (".".to_string(), spec.clone()),
    };
    if pat.is_empty() {
        return Err(2);
    }
    let dt = v.classify(&dir);
    if !v.is_dir(&dt) {
        return Err(3);
    }
    let entries: Vec<DirEntry> = if pat.contains(['*', '?']) {
        v.list(&dt).into_iter().filter(|e| vfs::wildcard(&pat, &e.name)).collect()
    } else {
        v.list(&dt).into_iter().filter(|e| e.name.eq_ignore_ascii_case(&pat)).collect()
    };
    if entries.is_empty() {
        return Err(2);
    }
    Ok(Mutex::new(Find { entries, next: 0 }))
}

/// Writes the next entry as `WIN32_FIND_DATAW` (`wide`) or `A`.
fn put_find_data(e: &DirEntry, out: *mut u8, wide: bool) {
    let s = info_of(&e.meta);
    // SAFETY: the caller's WIN32_FIND_DATA (592 bytes wide, 320 narrow).
    unsafe {
        std::ptr::write_bytes(out, 0, if wide { 592 } else { 320 });
        put_attribute_data(s, out);
        if wide {
            put_wide(&e.name, out.add(44) as *mut u16, 260);
        } else {
            put_ansi(&e.name, out.add(44), 260);
        }
    }
}

fn find_next(h: usize, out: *mut u8, wide: bool) -> u32 {
    let Some(o) = handles::get(h) else { return fail(6, 0) };
    let Object::Find(f) = &*o else { return fail(6, 0) };
    let mut f = f.lock().unwrap();
    let Some(e) = f.entries.get(f.next) else { return fail(18, 0) };
    put_find_data(e, out, wide);
    f.next += 1;
    1
}

fn find_open(spec: String, out: *mut u8, wide: bool) -> usize {
    match find_first(&spec) {
        Ok(f) => {
            let h = handles::insert(Object::Find(f));
            find_next(h, out, wide);
            set_last_error(0);
            h
        }
        Err(e) => fail(e, INVALID_HANDLE_VALUE),
    }
}

pub unsafe extern "win64" fn FindFirstFileW(name: *const u16, out: *mut u8) -> usize {
    // SAFETY: the title's string.
    find_open(unsafe { wstr(name) }, out, true)
}

pub unsafe extern "win64" fn FindFirstFileA(name: *const u8, out: *mut u8) -> usize {
    // SAFETY: the title's string.
    find_open(unsafe { astr(name) }, out, false)
}

pub unsafe extern "win64" fn FindFirstFileExW(name: *const u16, _l: u32, out: *mut u8, _o: u32, _f: usize, _x: u32) -> usize {
    // SAFETY: the title's string.
    find_open(unsafe { wstr(name) }, out, true)
}

pub unsafe extern "win64" fn FindFirstFileExA(name: *const u8, _l: u32, out: *mut u8, _o: u32, _f: usize, _x: u32) -> usize {
    // SAFETY: the title's string.
    find_open(unsafe { astr(name) }, out, false)
}

pub extern "win64" fn FindNextFileW(h: usize, out: *mut u8) -> u32 {
    find_next(h, out, true)
}

pub extern "win64" fn FindNextFileA(h: usize, out: *mut u8) -> u32 {
    find_next(h, out, false)
}

pub extern "win64" fn FindClose(h: usize) -> u32 {
    u32::from(handles::close(h))
}

// --- Current folder, full paths, temp, free space ----------------------------

pub unsafe extern "win64" fn GetFullPathNameW(name: *const u16, size: u32, buf: *mut u16, part: *mut usize) -> u32 {
    // SAFETY: the title's string.
    let full = vfs::get().full_path(&unsafe { wstr(name) });
    // SAFETY: the title's buffer.
    let (n, fits) = unsafe { put_wide(&full, buf, size as usize) };
    if !part.is_null() {
        let at = full.rfind('\\').map_or(0, |i| i + 1);
        // SAFETY: out parameter; the file part points into `buf`.
        unsafe { *part = if fits && at < full.len() { buf.add(full[..at].encode_utf16().count()) as usize } else { 0 } };
    }
    n as u32
}

pub unsafe extern "win64" fn GetFullPathNameA(name: *const u8, size: u32, buf: *mut u8, part: *mut usize) -> u32 {
    // SAFETY: the title's string.
    let full = vfs::get().full_path(&unsafe { astr(name) });
    // SAFETY: the title's buffer.
    let (n, fits) = unsafe { put_ansi(&full, buf, size as usize) };
    if !part.is_null() {
        let at = full.rfind('\\').map_or(0, |i| i + 1);
        // SAFETY: out parameter.
        unsafe { *part = if fits && at < full.len() { buf.add(at) as usize } else { 0 } };
    }
    n as u32
}

fn cwd_no_slash() -> String {
    let c = vfs::get().cwd();
    // "G:\" keeps its separator; "G:\x\" does not.
    if c.len() > 3 { c.trim_end_matches('\\').to_string() } else { c }
}

pub unsafe extern "win64" fn GetCurrentDirectoryW(size: u32, buf: *mut u16) -> u32 {
    // SAFETY: the title's buffer.
    unsafe { put_wide(&cwd_no_slash(), buf, size as usize) }.0 as u32
}

pub unsafe extern "win64" fn GetCurrentDirectoryA(size: u32, buf: *mut u8) -> u32 {
    // SAFETY: the title's buffer.
    unsafe { put_ansi(&cwd_no_slash(), buf, size as usize) }.0 as u32
}

pub unsafe extern "win64" fn SetCurrentDirectoryW(name: *const u16) -> u32 {
    // SAFETY: the title's string.
    match vfs::get().set_cwd(&unsafe { wstr(name) }) {
        Ok(()) => 1,
        Err(e) => fail(e, 0),
    }
}

pub unsafe extern "win64" fn SetCurrentDirectoryA(name: *const u8) -> u32 {
    // SAFETY: the title's string.
    match vfs::get().set_cwd(&unsafe { astr(name) }) {
        Ok(()) => 1,
        Err(e) => fail(e, 0),
    }
}

pub unsafe extern "win64" fn GetTempPathW(size: u32, buf: *mut u16) -> u32 {
    // SAFETY: the title's buffer.
    unsafe { put_wide("T:\\", buf, size as usize) }.0 as u32
}

pub unsafe extern "win64" fn GetTempPathA(size: u32, buf: *mut u8) -> u32 {
    // SAFETY: the title's buffer.
    unsafe { put_ansi("T:\\", buf, size as usize) }.0 as u32
}

pub unsafe extern "win64" fn GetDiskFreeSpaceExW(name: *const u16, avail: *mut u64, total: *mut u64, free: *mut u64) -> u32 {
    let v = vfs::get();
    // SAFETY: the title's optional string.
    let path = if name.is_null() { v.cwd() } else { unsafe { wstr(name) } };
    let dir = match v.classify(&path) {
        Target::Game(_) => v.data_root().to_path_buf(),
        t => match v.existing(&t) {
            Some(p) => p,
            None => return fail(3, 0),
        },
    };
    let c = std::ffi::CString::new(dir.to_string_lossy().as_bytes()).unwrap_or_default();
    // SAFETY: statvfs(3).
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c.as_ptr(), &mut s) } != 0 {
        return fail(errno_to_win(last_errno()), 0);
    }
    let bs = s.f_frsize;
    // SAFETY: the caller's optional out parameters.
    unsafe {
        if !avail.is_null() {
            *avail = s.f_bavail * bs;
        }
        if !total.is_null() {
            *total = s.f_blocks * bs;
        }
        if !free.is_null() {
            *free = s.f_bfree * bs;
        }
    }
    1
}

pub extern "win64" fn SetNamedPipeHandleState(_h: usize, _mode: usize, _max: usize, _timeout: usize) -> u32 {
    fail(1, 0)
}

pub extern "win64" fn WaitNamedPipeW(_name: *const u16, _ms: u32) -> u32 {
    fail(2, 0)
}

#[cfg(test)]
mod tests {
    #[test]
    fn find_data_layout() {
        // WIN32_FIND_DATAW: cFileName at 44, 592 bytes in all.
        let mut buf = vec![0u8; 592];
        let e = super::DirEntry { name: "x.txt".into(), meta: std::fs::metadata("/").unwrap() };
        super::put_find_data(&e, buf.as_mut_ptr(), true);
        assert_eq!(u32::from_le_bytes(buf[..4].try_into().unwrap()), 0x10);
        assert_eq!(&buf[44..54], &[b'x', 0, b'.', 0, b't', 0, b'x', 0, b't', 0]);
    }
}
