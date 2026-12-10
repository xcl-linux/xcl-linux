//! Files and the console. Paths: `Z:\x` is `/x` (as under Wine) and relative
//! paths are the working directory's; the console's drives come with the
//! file system layer (stage 2).

#![allow(non_snake_case)]

use std::sync::{Arc, OnceLock};


use crate::handles::{self, Object, INVALID_HANDLE_VALUE};
use crate::teb::set_last_error;

pub struct File {
    pub fd: i32,
    pub path: String,
    close: bool,
}

impl File {
    pub fn new(fd: i32, path: String) -> File {
        File { fd, path, close: true }
    }
}

impl Drop for File {
    fn drop(&mut self) {
        if self.close {
            // SAFETY: our descriptor.
            unsafe { libc::close(self.fd) };
        }
    }
}

fn file(h: usize) -> Option<Arc<File>> {
    match &*handles::get(h)? {
        Object::File(f) => Some(f.clone()),
        _ => None,
    }
}

static STD: OnceLock<std::sync::Mutex<[usize; 3]>> = OnceLock::new();

fn std_handles() -> &'static std::sync::Mutex<[usize; 3]> {
    STD.get_or_init(|| {
        let mk = |fd: i32, name: &str| handles::insert(Object::File(Arc::new(File { fd, path: name.into(), close: false })));
        std::sync::Mutex::new([mk(0, "stdin"), mk(1, "stdout"), mk(2, "stderr")])
    })
}

pub extern "win64" fn GetStdHandle(which: u32) -> usize {
    let i = match which as i32 {
        -10 => 0,
        -11 => 1,
        -12 => 2,
        _ => return INVALID_HANDLE_VALUE,
    };
    std_handles().lock().unwrap()[i]
}

pub extern "win64" fn SetStdHandle(which: u32, h: usize) -> u32 {
    let i = match which as i32 {
        -10 => 0,
        -11 => 1,
        -12 => 2,
        _ => return 0,
    };
    std_handles().lock().unwrap()[i] = h;
    1
}

pub fn errno_to_win(e: i32) -> u32 {
    match e {
        libc::ENOENT => 2,
        libc::ENOTDIR => 3,
        libc::EACCES | libc::EPERM => 5,
        libc::EBADF => 6,
        libc::ENOMEM => 8,
        libc::EEXIST => 80,
        libc::ENOSPC => 112,
        libc::EINVAL => 87,
        libc::ENOTEMPTY => 145,
        libc::EISDIR => 5,
        _ => 31,
    }
}

fn last_errno() -> i32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

/// `OVERLAPPED`: status, bytes, offset, event.
#[repr(C)]
pub struct Overlapped {
    pub internal: u64,
    pub internal_high: u64,
    pub offset: u32,
    pub offset_high: u32,
    pub event: usize,
}

/// One read or write: at the file position, or at the offset an
/// `OVERLAPPED` names (done at once; the structure and its event say so,
/// as a request that completed right away).
unsafe fn transfer(h: usize, buf: usize, n: u32, done_out: *mut u32, ov: *mut Overlapped, write: bool) -> u32 {
    let Some(f) = file(h) else {
        set_last_error(6);
        return 0;
    };
    // SAFETY: the caller's optional OVERLAPPED.
    let at = unsafe { ov.as_ref() }.map(|o| (o.offset_high as i64) << 32 | o.offset as i64);
    let mut done = 0usize;
    let mut failed = 0;
    while done < n as usize {
        let (p, len) = (buf + done, n as usize - done);
        // SAFETY: the title's buffer of `n` bytes; our descriptor.
        let r = unsafe {
            match (write, at) {
                (false, None) => libc::read(f.fd, p as *mut _, len),
                (false, Some(o)) => libc::pread(f.fd, p as *mut _, len, o + done as i64),
                (true, None) => libc::write(f.fd, p as *const _, len),
                (true, Some(o)) => libc::pwrite(f.fd, p as *const _, len, o + done as i64),
            }
        };
        if r < 0 {
            if last_errno() == libc::EINTR {
                continue;
            }
            failed = errno_to_win(last_errno());
            break;
        }
        if r == 0 {
            break;
        }
        done += r as usize;
        // A plain read stops at what is there (a pipe, a console).
        if !write && at.is_none() {
            break;
        }
    }
    if failed != 0 && done == 0 {
        set_last_error(failed);
        return 0;
    }
    if !done_out.is_null() {
        // SAFETY: the caller's out parameter.
        unsafe { *done_out = done as u32 };
    }
    // SAFETY: as above.
    if let Some(o) = unsafe { ov.as_mut() } {
        // A read at or past the end: STATUS_END_OF_FILE, ERROR_HANDLE_EOF.
        if !write && done == 0 && n > 0 {
            o.internal = 0xC000_0011;
            o.internal_high = 0;
            set_last_error(38);
            return 0;
        }
        o.internal = 0;
        o.internal_high = done as u64;
        if o.event != 0 {
            super::sync::signalling_as(crate::handles::Source::Io, || super::sync::SetEvent(o.event & !1));
        }
    }
    1
}

pub unsafe extern "win64" fn WriteFile(h: usize, buf: *const u8, n: u32, written: *mut u32, ov: *mut Overlapped) -> u32 {
    // SAFETY: the title's arguments.
    unsafe { transfer(h, buf as usize, n, written, ov, true) }
}

pub unsafe extern "win64" fn ReadFile(h: usize, buf: *mut u8, n: u32, read: *mut u32, ov: *mut Overlapped) -> u32 {
    // SAFETY: the title's arguments.
    unsafe { transfer(h, buf as usize, n, read, ov, false) }
}

/// The result of a request: ours always completed at once.
pub unsafe extern "win64" fn GetOverlappedResult(_h: usize, ov: *const Overlapped, done: *mut u32, _wait: u32) -> u32 {
    // SAFETY: the title's OVERLAPPED and out parameter.
    unsafe {
        let Some(o) = ov.as_ref() else { return 0 };
        if !done.is_null() {
            *done = o.internal_high as u32;
        }
        if o.internal != 0 {
            set_last_error(if o.internal == 0xC000_0011 { 38 } else { 31 });
            return 0;
        }
    }
    1
}

pub unsafe extern "win64" fn GetOverlappedResultEx(h: usize, ov: *const Overlapped, done: *mut u32, _ms: u32, _alertable: u32) -> u32 {
    // SAFETY: as above.
    unsafe { GetOverlappedResult(h, ov, done, 1) }
}

pub extern "win64" fn CancelIo(_h: usize) -> u32 {
    1
}

pub extern "win64" fn CancelIoEx(_h: usize, _ov: usize) -> u32 {
    set_last_error(1168);
    0
}

pub extern "win64" fn GetFileType(h: usize) -> u32 {
    let Some(f) = file(h) else {
        set_last_error(6);
        return 0;
    };
    // SAFETY: fstat on our descriptor.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(f.fd, &mut st) } != 0 {
        return 0;
    }
    match st.st_mode & libc::S_IFMT {
        libc::S_IFCHR => 2,
        libc::S_IFIFO | libc::S_IFSOCK => 3,
        _ => 1,
    }
}

pub extern "win64" fn GetConsoleMode(h: usize, mode: *mut u32) -> u32 {
    match file(h) {
        // SAFETY: plain query.
        Some(f) if unsafe { libc::isatty(f.fd) } == 1 => {
            if !mode.is_null() {
                // SAFETY: out parameter.
                unsafe { *mode = 3 };
            }
            1
        }
        _ => {
            set_last_error(6);
            0
        }
    }
}

pub unsafe extern "win64" fn WriteConsoleW(h: usize, buf: *const u16, n: u32, written: *mut u32, _r: usize) -> u32 {
    // SAFETY: the title's buffer of `n` u16s.
    let s = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(buf, n as usize) });
    let mut w = 0;
    // SAFETY: our own bytes.
    let ok = unsafe { WriteFile(h, s.as_ptr(), s.len() as u32, &mut w, std::ptr::null_mut()) };
    if ok != 0 && !written.is_null() {
        // SAFETY: out parameter.
        unsafe { *written = n };
    }
    ok
}

pub extern "win64" fn GetConsoleCP() -> u32 {
    65001
}

pub extern "win64" fn GetConsoleOutputCP() -> u32 {
    65001
}

pub extern "win64" fn FlushFileBuffers(h: usize) -> u32 {
    match file(h) {
        Some(_) => 1,
        None => {
            set_last_error(6);
            0
        }
    }
}

pub unsafe extern "win64" fn SetFilePointerEx(h: usize, dist: i64, new: *mut i64, method: u32) -> u32 {
    let Some(f) = file(h) else {
        set_last_error(6);
        return 0;
    };
    let whence = match method {
        0 => libc::SEEK_SET,
        1 => libc::SEEK_CUR,
        _ => libc::SEEK_END,
    };
    // SAFETY: lseek on our descriptor.
    let r = unsafe { libc::lseek(f.fd, dist, whence) };
    if r < 0 {
        set_last_error(errno_to_win(last_errno()));
        return 0;
    }
    if !new.is_null() {
        // SAFETY: out parameter.
        unsafe { *new = r };
    }
    1
}

pub unsafe extern "win64" fn SetFilePointer(h: usize, lo: i32, hi: *mut i32, method: u32) -> u32 {
    // SAFETY: the caller's optional high part.
    let dist = if hi.is_null() { lo as i64 } else { ((unsafe { *hi } as i64) << 32) | (lo as u32 as i64) };
    let mut new = 0i64;
    // SAFETY: as above.
    if unsafe { SetFilePointerEx(h, dist, &mut new, method) } == 0 {
        return u32::MAX;
    }
    if !hi.is_null() {
        // SAFETY: out parameter.
        unsafe { *hi = (new >> 32) as i32 };
    }
    new as u32
}

