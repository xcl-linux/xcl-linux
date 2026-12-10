//! stdio: low-level I/O on descriptors (`_open`, `_read` ...) with the CRT's
//! text mode (CRLF on disk, LF in the program), `FILE` streams over it,
//! the `__stdio_common_*` entry points every printf/scanf goes through,
//! and the path functions (`_wstat64`, `_wremove` ...).
//!
//! CRT descriptors are Linux descriptors. Paths go through the title's
//! file system (`xl_nt::vfs`), like `CreateFile`.

use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::sync::{Condvar, Mutex, OnceLock};

use crate::rt::{invalid, set_errno, EBADF, EINVAL, ERANGE};
use crate::va::VaList;

pub const O_WRONLY: i32 = 0x1;
pub const O_RDWR: i32 = 0x2;
pub const O_APPEND: i32 = 0x8;
pub const O_CREAT: i32 = 0x100;
pub const O_TRUNC: i32 = 0x200;
pub const O_EXCL: i32 = 0x400;
pub const O_TEXT: i32 = 0x4000;
pub const O_BINARY: i32 = 0x8000;
pub const O_WTEXT: i32 = 0x10000;
pub const O_U16TEXT: i32 = 0x20000;
pub const O_U8TEXT: i32 = 0x40000;

/// A Windows error as errno.
pub fn errno_from_win(e: u32) -> i32 {
    match e {
        2 | 3 | 15 | 18 | 53 | 161 => crate::rt::ENOENT,
        4 => crate::rt::EMFILE,
        5 | 19 | 32 | 33 | 82 => crate::rt::EACCES,
        6 => EBADF,
        8 | 14 => crate::rt::ENOMEM,
        80 | 183 => crate::rt::EEXIST,
        145 => 41,
        _ => EINVAL,
    }
}

fn os_errno() -> i32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

// --- Low-level I/O -------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct FdInfo {
    text: bool,
    append: bool,
    /// A byte read ahead after a CR at the end of a text-mode read on an
    /// unseekable descriptor.
    pending: Option<u8>,
}

static FDS: Mutex<Option<HashMap<i32, FdInfo>>> = Mutex::new(None);

fn with_fds<R>(f: impl FnOnce(&mut HashMap<i32, FdInfo>) -> R) -> R {
    let mut g = FDS.lock().unwrap();
    let m = g.get_or_insert_with(|| {
        let mut m = HashMap::new();
        for fd in 0..3 {
            m.insert(fd, FdInfo { text: true, ..Default::default() });
        }
        m
    });
    f(m)
}

fn fd_info(fd: i32) -> Option<FdInfo> {
    with_fds(|m| m.get(&fd).copied())
}

fn text_mode(oflag: i32) -> bool {
    if oflag & O_BINARY != 0 {
        false
    } else if oflag & (O_TEXT | O_WTEXT | O_U16TEXT | O_U8TEXT) != 0 {
        true
    } else {
        crate::startup::fmode() & O_BINARY == 0
    }
}

/// Opens a title path: the descriptor, or errno.
pub fn open_path(path: &str, oflag: i32) -> Result<i32, i32> {
    let (read, write) = match oflag & 3 {
        0 => (true, false),
        1 => (false, true),
        _ => (true, true),
    };
    let disp = match (oflag & O_CREAT != 0, oflag & O_EXCL != 0, oflag & O_TRUNC != 0) {
        (true, true, _) => 1,
        (true, false, true) => 2,
        (true, false, false) => 4,
        (false, _, true) => 5,
        _ => 3,
    };
    let o = xl_nt::k32::fs::open_fd(path, read, write, disp).map_err(errno_from_win)?;
    with_fds(|m| m.insert(o.fd, FdInfo { text: text_mode(oflag), append: oflag & O_APPEND != 0, pending: None }));
    Ok(o.fd)
}

pub unsafe extern "win64" fn _open(path: *const u8, oflag: i32, _pmode: i32) -> i32 {
    // SAFETY: the title's string.
    match open_path(&unsafe { xl_nt::k32::astr(path) }, oflag) {
        Ok(fd) => fd,
        Err(e) => {
            set_errno(e);
            -1
        }
    }
}

pub unsafe extern "win64" fn _wopen(path: *const u16, oflag: i32, _pmode: i32) -> i32 {
    // SAFETY: the title's string.
    match open_path(&unsafe { xl_nt::k32::wstr(path) }, oflag) {
        Ok(fd) => fd,
        Err(e) => {
            set_errno(e);
            -1
        }
    }
}

pub unsafe extern "win64" fn _sopen_s(out: *mut i32, path: *const u8, oflag: i32, _share: i32, _pmode: i32) -> i32 {
    // SAFETY: the title's string and out parameter.
    unsafe {
        *out = -1;
        match open_path(&xl_nt::k32::astr(path), oflag) {
            Ok(fd) => {
                *out = fd;
                0
            }
            Err(e) => {
                set_errno(e);
                e
            }
        }
    }
}

pub unsafe extern "win64" fn _wsopen_s(out: *mut i32, path: *const u16, oflag: i32, _share: i32, _pmode: i32) -> i32 {
    // SAFETY: the title's string and out parameter.
    unsafe {
        *out = -1;
        match open_path(&xl_nt::k32::wstr(path), oflag) {
            Ok(fd) => {
                *out = fd;
                0
            }
            Err(e) => {
                set_errno(e);
                e
            }
        }
    }
}

pub extern "win64" fn _close(fd: i32) -> i32 {
    if with_fds(|m| m.remove(&fd)).is_none() {
        set_errno(EBADF);
        return -1;
    }
    // SAFETY: the title's descriptor.
    if unsafe { libc::close(fd) } != 0 {
        crate::rt::set_errno_from_os();
        return -1;
    }
    0
}

fn raw_read(fd: i32, buf: &mut [u8]) -> isize {
    loop {
        // SAFETY: our buffer.
        let r = unsafe { libc::read(fd, buf.as_mut_ptr() as *mut _, buf.len()) };
        if r < 0 && os_errno() == libc::EINTR {
            continue;
        }
        return r;
    }
}

fn raw_write(fd: i32, mut b: &[u8]) -> bool {
    while !b.is_empty() {
        // SAFETY: our bytes.
        let r = unsafe { libc::write(fd, b.as_ptr() as *const _, b.len()) };
        if r < 0 {
            if os_errno() == libc::EINTR {
                continue;
            }
            return false;
        }
        b = &b[r as usize..];
    }
    true
}

/// Text-mode read: CRLF → LF. Returns the bytes for the program.
fn read_text(fd: i32, info: &mut FdInfo, max: usize) -> Result<Vec<u8>, i32> {
    let mut raw = vec![0u8; max.max(1)];
    let mut n = 0;
    if let Some(p) = info.pending.take() {
        raw[0] = p;
        n = 1;
    }
    if n < raw.len() {
        let r = raw_read(fd, &mut raw[n..]);
        if r < 0 {
            return Err(crate::rt::errno_from_linux(os_errno()));
        }
        n += r as usize;
    }
    raw.truncate(n);
    let mut out = Vec::with_capacity(n);
    let mut i = 0;
    while i < raw.len() {
        let c = raw[i];
        if c == b'\r' {
            if i + 1 < raw.len() {
                if raw[i + 1] == b'\n' {
                    out.push(b'\n');
                    i += 2;
                } else {
                    out.push(b'\r');
                    i += 1;
                }
                continue;
            }
            // A CR at the end: look at the next byte.
            let mut one = [0u8];
            if raw_read(fd, &mut one) == 1 {
                if one[0] == b'\n' {
                    out.push(b'\n');
                } else {
                    out.push(b'\r');
                    // SAFETY: lseek on the title's descriptor.
                    if unsafe { libc::lseek(fd, -1, libc::SEEK_CUR) } < 0 {
                        info.pending = Some(one[0]);
                    }
                }
            } else {
                out.push(b'\r');
            }
            i += 1;
            continue;
        }
        out.push(c);
        i += 1;
    }
    Ok(out)
}

pub unsafe extern "win64" fn _read(fd: i32, buf: *mut u8, n: u32) -> i32 {
    let Some(mut info) = fd_info(fd) else {
        set_errno(EBADF);
        return -1;
    };
    if n == 0 {
        return 0;
    }
    // SAFETY: the title's buffer of `n`.
    let dst = unsafe { std::slice::from_raw_parts_mut(buf, n as usize) };
    if !info.text {
        let r = raw_read(fd, dst);
        if r < 0 {
            crate::rt::set_errno_from_os();
            return -1;
        }
        return r as i32;
    }
    // Text mode can shrink a read to nothing (a lone CRLF is one byte), so
    // read until something arrives or the file ends.
    let r = read_text(fd, &mut info, n as usize);
    with_fds(|m| {
        if let Some(i) = m.get_mut(&fd) {
            i.pending = info.pending;
        }
    });
    match r {
        Ok(v) => {
            dst[..v.len()].copy_from_slice(&v);
            v.len() as i32
        }
        Err(e) => {
            set_errno(e);
            -1
        }
    }
}

/// Text-mode write: LF → CRLF.
fn to_crlf(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(b.len() + b.len() / 16);
    for &c in b {
        if c == b'\n' {
            out.push(b'\r');
        }
        out.push(c);
    }
    out
}

pub fn write_fd(fd: i32, b: &[u8]) -> Result<(), i32> {
    let Some(info) = fd_info(fd) else { return Err(EBADF) };
    if info.append {
        // SAFETY: lseek on the title's descriptor.
        unsafe { libc::lseek(fd, 0, libc::SEEK_END) };
    }
    let ok = if info.text { raw_write(fd, &to_crlf(b)) } else { raw_write(fd, b) };
    if ok { Ok(()) } else { Err(crate::rt::errno_from_linux(os_errno())) }
}

pub unsafe extern "win64" fn _write(fd: i32, buf: *const u8, n: u32) -> i32 {
    // SAFETY: the title's buffer.
    let b = unsafe { std::slice::from_raw_parts(buf, n as usize) };
    match write_fd(fd, b) {
        Ok(()) => n as i32,
        Err(e) => {
            set_errno(e);
            -1
        }
    }
}

pub extern "win64" fn _lseeki64(fd: i32, off: i64, whence: i32) -> i64 {
    if fd_info(fd).is_none() {
        set_errno(EBADF);
        return -1;
    }
    with_fds(|m| {
        if let Some(i) = m.get_mut(&fd) {
            i.pending = None;
        }
    });
    // SAFETY: lseek on the title's descriptor (SEEK_* match).
    let r = unsafe { libc::lseek(fd, off, whence) };
    if r < 0 {
        crate::rt::set_errno_from_os();
    }
    r
}

pub extern "win64" fn _lseek(fd: i32, off: i32, whence: i32) -> i32 {
    let r = _lseeki64(fd, off as i64, whence);
    if r > i32::MAX as i64 {
        set_errno(EINVAL);
        return -1;
    }
    r as i32
}

pub extern "win64" fn _telli64(fd: i32) -> i64 {
    _lseeki64(fd, 0, libc::SEEK_CUR)
}

pub extern "win64" fn _tell(fd: i32) -> i32 {
    _lseek(fd, 0, libc::SEEK_CUR)
}

pub extern "win64" fn _filelengthi64(fd: i32) -> i64 {
    // SAFETY: fstat into a zeroed buffer.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(fd, &mut st) } != 0 {
        set_errno(EBADF);
        return -1;
    }
    st.st_size
}

pub extern "win64" fn _filelength(fd: i32) -> i32 {
    _filelengthi64(fd) as i32
}

pub extern "win64" fn _eof(fd: i32) -> i32 {
    let cur = _telli64(fd);
    if cur < 0 {
        return -1;
    }
    i32::from(cur >= _filelengthi64(fd))
}

pub extern "win64" fn _setmode(fd: i32, mode: i32) -> i32 {
    with_fds(|m| match m.get_mut(&fd) {
        Some(i) => {
            let old = if i.text { O_TEXT } else { O_BINARY };
            i.text = mode & O_BINARY == 0;
            old
        }
        None => {
            set_errno(EBADF);
            -1
        }
    })
}

pub extern "win64" fn _isatty(fd: i32) -> i32 {
    // SAFETY: plain query.
    i32::from(unsafe { libc::isatty(fd) } == 1)
}

pub extern "win64" fn _commit(fd: i32) -> i32 {
    // SAFETY: fsync on the title's descriptor.
    if unsafe { libc::fsync(fd) } != 0 { -1 } else { 0 }
}

pub extern "win64" fn _dup(fd: i32) -> i32 {
    let Some(info) = fd_info(fd) else {
        set_errno(EBADF);
        return -1;
    };
    // SAFETY: dup(2).
    let n = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3) };
    if n < 0 {
        crate::rt::set_errno_from_os();
        return -1;
    }
    with_fds(|m| m.insert(n, info));
    n
}

pub extern "win64" fn _dup2(fd: i32, to: i32) -> i32 {
    let Some(info) = fd_info(fd) else {
        set_errno(EBADF);
        return -1;
    };
    // SAFETY: dup2(2).
    if unsafe { libc::dup2(fd, to) } < 0 {
        crate::rt::set_errno_from_os();
        return -1;
    }
    with_fds(|m| m.insert(to, info));
    0
}

/// A kernel32 handle for a descriptor (the same file, not closed with it).
pub extern "win64" fn _get_osfhandle(fd: i32) -> usize {
    if fd_info(fd).is_none() {
        set_errno(EBADF);
        return usize::MAX;
    }
    if (0..3).contains(&fd) {
        return xl_nt::k32::file::GetStdHandle((-10 - fd) as u32);
    }
    // SAFETY: a duplicate the handle owns.
    let d = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3) };
    xl_nt::handles::insert(xl_nt::handles::Object::File(std::sync::Arc::new(xl_nt::k32::file::File::new(d, format!("fd {fd}")))))
}

pub extern "win64" fn _open_osfhandle(h: usize, flags: i32) -> i32 {
    let Some(o) = xl_nt::handles::get(h) else {
        set_errno(EBADF);
        return -1;
    };
    let xl_nt::handles::Object::File(f) = &*o else {
        set_errno(EBADF);
        return -1;
    };
    // SAFETY: dup(2) of the handle's descriptor.
    let n = unsafe { libc::fcntl(f.fd, libc::F_DUPFD_CLOEXEC, 3) };
    if n < 0 {
        crate::rt::set_errno_from_os();
        return -1;
    }
    with_fds(|m| m.insert(n, FdInfo { text: text_mode(flags), append: flags & O_APPEND != 0, pending: None }));
    n
}

// --- Streams ------------------------------------------------------------------------

/// A lock the same thread may take again (`_lock_file` nests).
struct RLock {
    m: Mutex<(i32, u32)>,
    cv: Condvar,
}

impl RLock {
    fn new() -> Self {
        RLock { m: Mutex::new((0, 0)), cv: Condvar::new() }
    }
    fn lock(&self) {
        // SAFETY: plain syscall.
        let me = unsafe { libc::gettid() };
        let mut g = self.m.lock().unwrap();
        while g.1 > 0 && g.0 != me {
            g = self.cv.wait(g).unwrap();
        }
        g.0 = me;
        g.1 += 1;
    }
    fn unlock(&self) {
        let mut g = self.m.lock().unwrap();
        if g.1 > 0 {
            g.1 -= 1;
            if g.1 == 0 {
                self.cv.notify_one();
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Buffering {
    Full,
    Line,
    None,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LastOp {
    None,
    Read,
    Write,
}

struct State {
    fd: i32,
    read: bool,
    write: bool,
    text: bool,
    append: bool,
    eof: bool,
    err: bool,
    buffering: Buffering,
    /// Bytes written, not yet on the descriptor (program form: LF).
    wbuf: Vec<u8>,
    /// Raw bytes read from the descriptor, `rpos` consumed.
    rbuf: Vec<u8>,
    rpos: usize,
    /// `ungetc`'d bytes, last pushed first out.
    ungot: Vec<u8>,
    last: LastOp,
    closed: bool,
}

pub struct Stream {
    lock: RLock,
    state: UnsafeCell<State>,
}
// SAFETY: `state` is only touched with `lock` held.
unsafe impl Sync for Stream {}
// SAFETY: as above.
unsafe impl Send for Stream {}

/// `FILE`: the UCRT's public fields (msvcp140's `basic_filebuf` points its
/// get and put areas at `_base`/`_ptr`/`_cnt`; we keep them empty so it
/// always calls us), then ours.
#[repr(C)]
pub struct File {
    ptr: usize,
    base: usize,
    cnt: i32,
    flags: i32,
    file: i32,
    charbuf: i32,
    bufsiz: i32,
    tmpfname: usize,
    stream: *const Stream,
}

impl File {
    fn new(fd: i32, read: bool, write: bool, text: bool, append: bool, buffering: Buffering) -> Box<File> {
        let stream = Box::leak(Box::new(Stream {
            lock: RLock::new(),
            state: UnsafeCell::new(State {
                fd,
                read,
                write,
                text,
                append,
                eof: false,
                err: false,
                buffering,
                wbuf: Vec::new(),
                rbuf: Vec::new(),
                rpos: 0,
                ungot: Vec::new(),
                last: LastOp::None,
                closed: false,
            }),
        }));
        Box::new(File { ptr: 0, base: 0, cnt: 0, flags: 0, file: fd, charbuf: 0, bufsiz: 0, tmpfname: 0, stream })
    }
}

/// Every stream, for flushing at exit.
static OPEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());
static STD: OnceLock<[usize; 3]> = OnceLock::new();

fn std_files() -> &'static [usize; 3] {
    STD.get_or_init(|| {
        // SAFETY: plain query.
        let tty = unsafe { libc::isatty(1) } == 1;
        let files = [
            File::new(0, true, false, true, false, Buffering::Full),
            File::new(1, false, true, true, false, if tty { Buffering::Line } else { Buffering::Full }),
            File::new(2, false, true, true, false, Buffering::None),
        ];
        let ptrs = files.map(|f| Box::into_raw(f) as usize);
        OPEN.lock().unwrap().extend_from_slice(&ptrs);
        ptrs
    })
}

pub extern "win64" fn __acrt_iob_func(i: u32) -> usize {
    std_files().get(i as usize).copied().unwrap_or(0)
}

pub extern "win64" fn __iob_func() -> usize {
    std_files()[0]
}

/// Runs `f` on a stream's state with its lock held; `None` for a bad
/// stream.
fn with<R>(fp: usize, f: impl FnOnce(&mut State) -> R) -> Option<R> {
    if fp == 0 {
        invalid(EINVAL);
        return None;
    }
    // SAFETY: a FILE of ours.
    let s = unsafe { &*(*(fp as *const File)).stream };
    s.lock.lock();
    // SAFETY: lock held.
    let st = unsafe { &mut *s.state.get() };
    let r = if st.closed { None } else { Some(f(st)) };
    s.lock.unlock();
    r
}

impl State {
    fn flush(&mut self) -> bool {
        if self.wbuf.is_empty() {
            return true;
        }
        let data = std::mem::take(&mut self.wbuf);
        if self.append {
            // SAFETY: lseek on our descriptor.
            unsafe { libc::lseek(self.fd, 0, libc::SEEK_END) };
        }
        let ok = if self.text { raw_write(self.fd, &to_crlf(&data)) } else { raw_write(self.fd, &data) };
        if !ok {
            self.err = true;
        }
        ok
    }

    /// Before writing: drop what was read ahead (and move back over it).
    fn start_write(&mut self) -> bool {
        if !self.write {
            self.err = true;
            set_errno(EBADF);
            return false;
        }
        if self.last == LastOp::Read {
            self.sync_read_position();
        }
        self.last = LastOp::Write;
        true
    }

    fn start_read(&mut self) -> bool {
        if !self.read {
            self.err = true;
            set_errno(EBADF);
            return false;
        }
        if self.last == LastOp::Write {
            self.flush();
        }
        self.last = LastOp::Read;
        true
    }

    /// Puts the descriptor where the program is (unread bytes given back).
    fn sync_read_position(&mut self) {
        let unread = self.rbuf.len() - self.rpos;
        if unread > 0 {
            // SAFETY: lseek on our descriptor.
            unsafe { libc::lseek(self.fd, -(unread as i64), libc::SEEK_CUR) };
        }
        self.rbuf.clear();
        self.rpos = 0;
        self.ungot.clear();
    }

    fn put(&mut self, b: &[u8]) -> bool {
        if !self.start_write() {
            return false;
        }
        self.wbuf.extend_from_slice(b);
        let flush = match self.buffering {
            Buffering::None => true,
            Buffering::Line => b.contains(&b'\n'),
            Buffering::Full => self.wbuf.len() >= 4096,
        };
        if flush { self.flush() } else { true }
    }

    fn fill(&mut self) -> bool {
        if self.rpos < self.rbuf.len() {
            return true;
        }
        // Reading stdin flushes stdout, as the CRT does for consoles.
        if self.fd == 0 {
            flush_stream(std_files()[1]);
        }
        self.rbuf.resize(4096, 0);
        self.rpos = 0;
        let r = raw_read(self.fd, &mut self.rbuf);
        if r <= 0 {
            self.rbuf.clear();
            if r < 0 {
                self.err = true;
            } else {
                self.eof = true;
            }
            return false;
        }
        self.rbuf.truncate(r as usize);
        true
    }

    fn get_raw(&mut self) -> Option<u8> {
        if !self.fill() {
            return None;
        }
        let c = self.rbuf[self.rpos];
        self.rpos += 1;
        Some(c)
    }

    /// The next byte as the program sees it.
    fn get(&mut self) -> Option<u8> {
        if let Some(c) = self.ungot.pop() {
            return Some(c);
        }
        let c = self.get_raw()?;
        if self.text && c == b'\r' {
            match self.get_raw() {
                Some(b'\n') => return Some(b'\n'),
                Some(_) => self.rpos -= 1,
                None => {}
            }
        }
        Some(c)
    }

    /// The program's position.
    fn tell(&mut self) -> i64 {
        if self.last == LastOp::Write {
            self.flush();
        }
        // SAFETY: lseek on our descriptor.
        let pos = unsafe { libc::lseek(self.fd, 0, libc::SEEK_CUR) };
        if pos < 0 {
            return -1;
        }
        let unread = (self.rbuf.len() - self.rpos) as i64;
        // ungetc'd bytes stand for the ones just read (text-mode LF from
        // CRLF counts as one; good enough for put-back-what-you-read).
        pos - unread - self.ungot.len() as i64
    }

    fn seek(&mut self, off: i64, whence: i32) -> bool {
        self.flush();
        if whence == libc::SEEK_CUR {
            let at = self.tell();
            self.rbuf.clear();
            self.rpos = 0;
            self.ungot.clear();
            // SAFETY: lseek on our descriptor.
            let r = unsafe { libc::lseek(self.fd, at + off, libc::SEEK_SET) };
            self.eof = false;
            self.last = LastOp::None;
            return r >= 0;
        }
        self.rbuf.clear();
        self.rpos = 0;
        self.ungot.clear();
        // SAFETY: lseek on our descriptor.
        let r = unsafe { libc::lseek(self.fd, off, whence) };
        self.eof = false;
        self.last = LastOp::None;
        r >= 0
    }
}

pub fn flush_stream(fp: usize) -> bool {
    with(fp, |s| s.flush()).unwrap_or(false)
}

/// Flushes every stream (at exit, `_flushall`, `fflush(NULL)`).
pub fn flush_all() {
    let all = OPEN.lock().unwrap().clone();
    for fp in all {
        flush_stream(fp);
    }
}

/// `fopen` modes: `(read, write, append, text, disposition, oflag)`.
fn parse_mode(mode: &str) -> Option<(bool, bool, bool, bool, u32)> {
    let mut chars = mode.trim_start().chars();
    let (mut read, mut write, mut append, mut disp) = match chars.next()? {
        'r' => (true, false, false, 3),
        'w' => (false, true, false, 2),
        'a' => (false, true, true, 4),
        _ => return None,
    };
    let mut text = crate::startup::fmode() & O_BINARY == 0;
    let rest: String = chars.collect();
    let (flags, _ccs) = rest.split_once(',').map_or((rest.as_str(), ""), |(a, b)| (a, b));
    for c in flags.chars() {
        match c {
            '+' => {
                read = true;
                write = true;
            }
            'b' => text = false,
            't' => text = true,
            'x' => disp = 1,
            'c' | 'n' | 'S' | 'R' | 'T' | 'D' | 'N' | ' ' => {}
            _ => return None,
        }
    }
    if append {
        write = true;
    }
    let _ = &mut append;
    Some((read, write, append, text, disp))
}

pub fn fopen_path(path: &str, mode: &str) -> usize {
    let Some((read, write, append, text, disp)) = parse_mode(mode) else {
        invalid(EINVAL);
        return 0;
    };
    let o = match xl_nt::k32::fs::open_fd(path, read, write, disp) {
        Ok(o) => o,
        Err(e) => {
            set_errno(errno_from_win(e));
            return 0;
        }
    };
    if o.path.ends_with('/') || std::path::Path::new(&o.path).is_dir() {
        // SAFETY: our descriptor.
        unsafe { libc::close(o.fd) };
        set_errno(crate::rt::EACCES);
        return 0;
    }
    with_fds(|m| m.insert(o.fd, FdInfo { text, append, pending: None }));
    let fp = Box::into_raw(File::new(o.fd, read, write, text, append, Buffering::Full)) as usize;
    OPEN.lock().unwrap().push(fp);
    fp
}

pub unsafe extern "win64" fn fopen(path: *const u8, mode: *const u8) -> usize {
    // SAFETY: the title's strings.
    unsafe { fopen_path(&xl_nt::k32::astr(path), &xl_nt::k32::astr(mode)) }
}

pub unsafe extern "win64" fn _wfopen(path: *const u16, mode: *const u16) -> usize {
    // SAFETY: the title's strings.
    unsafe { fopen_path(&xl_nt::k32::wstr(path), &xl_nt::k32::wstr(mode)) }
}

pub unsafe extern "win64" fn _fsopen(path: *const u8, mode: *const u8, _share: i32) -> usize {
    // SAFETY: as above.
    unsafe { fopen(path, mode) }
}

pub unsafe extern "win64" fn _wfsopen(path: *const u16, mode: *const u16, _share: i32) -> usize {
    // SAFETY: as above.
    unsafe { _wfopen(path, mode) }
}

pub unsafe extern "win64" fn fopen_s(out: *mut usize, path: *const u8, mode: *const u8) -> i32 {
    if out.is_null() {
        return invalid(EINVAL);
    }
    // SAFETY: the title's strings and out parameter.
    unsafe {
        *out = fopen(path, mode);
        if *out == 0 { crate::rt::errno() } else { 0 }
    }
}

pub unsafe extern "win64" fn _wfopen_s(out: *mut usize, path: *const u16, mode: *const u16) -> i32 {
    if out.is_null() {
        return invalid(EINVAL);
    }
    // SAFETY: as above.
    unsafe {
        *out = _wfopen(path, mode);
        if *out == 0 { crate::rt::errno() } else { 0 }
    }
}

pub extern "win64" fn _fdopen(fd: i32, mode: *const u8) -> usize {
    // SAFETY: the title's string.
    let m = unsafe { xl_nt::k32::astr(mode) };
    let Some((read, write, append, text, _)) = parse_mode(&m) else {
        invalid(EINVAL);
        return 0;
    };
    if fd_info(fd).is_none() {
        set_errno(EBADF);
        return 0;
    }
    let fp = Box::into_raw(File::new(fd, read, write, text, append, Buffering::Full)) as usize;
    OPEN.lock().unwrap().push(fp);
    fp
}

pub extern "win64" fn fclose(fp: usize) -> i32 {
    let Some(ok) = with(fp, |s| {
        let ok = s.flush();
        s.closed = true;
        ok
    }) else {
        return -1;
    };
    // SAFETY: a FILE of ours.
    let fd = unsafe { (*(fp as *const File)).file };
    let is_std = std_files().contains(&fp);
    if !is_std {
        OPEN.lock().unwrap().retain(|&f| f != fp);
    }
    let closed = _close(fd) == 0;
    // The FILE and its stream stay allocated: a title that uses a closed
    // FILE gets an error, not freed memory.
    if ok && closed { 0 } else { -1 }
}

pub extern "win64" fn _fcloseall() -> i32 {
    let all: Vec<usize> = OPEN.lock().unwrap().iter().copied().filter(|f| !std_files().contains(f)).collect();
    for fp in &all {
        fclose(*fp);
    }
    all.len() as i32
}

pub extern "win64" fn fflush(fp: usize) -> i32 {
    if fp == 0 {
        flush_all();
        return 0;
    }
    if with(fp, |s| s.flush()).unwrap_or(false) { 0 } else { -1 }
}

pub extern "win64" fn _flushall() -> i32 {
    flush_all();
    OPEN.lock().unwrap().len() as i32
}

pub extern "win64" fn _fflush_nolock(fp: usize) -> i32 {
    fflush(fp)
}

pub extern "win64" fn _lock_file(fp: usize) {
    if fp != 0 {
        // SAFETY: a FILE of ours.
        unsafe { (*(*(fp as *const File)).stream).lock.lock() };
    }
}

pub extern "win64" fn _unlock_file(fp: usize) {
    if fp != 0 {
        // SAFETY: a FILE of ours.
        unsafe { (*(*(fp as *const File)).stream).lock.unlock() };
    }
}

/// Where msvcp140's stream buffer looks for buffered bytes: always empty.
pub unsafe extern "win64" fn _get_stream_buffer_pointers(fp: usize, base: *mut usize, ptr: *mut usize, cnt: *mut usize) -> i32 {
    if fp == 0 {
        return invalid(EINVAL);
    }
    let f = fp as *mut File;
    // SAFETY: a FILE of ours; the caller's out parameters.
    unsafe {
        if !base.is_null() {
            *base = &raw mut (*f).base as usize;
        }
        if !ptr.is_null() {
            *ptr = &raw mut (*f).ptr as usize;
        }
        if !cnt.is_null() {
            *cnt = &raw mut (*f).cnt as usize;
        }
    }
    0
}

pub extern "win64" fn _fileno(fp: usize) -> i32 {
    if fp == 0 {
        invalid(EINVAL);
        return -1;
    }
    // SAFETY: a FILE of ours.
    unsafe { (*(fp as *const File)).file }
}

pub extern "win64" fn fputc(c: i32, fp: usize) -> i32 {
    with(fp, |s| if s.put(&[c as u8]) { c & 0xff } else { -1 }).unwrap_or(-1)
}

pub extern "win64" fn putc(c: i32, fp: usize) -> i32 {
    fputc(c, fp)
}

pub extern "win64" fn _fputc_nolock(c: i32, fp: usize) -> i32 {
    fputc(c, fp)
}

pub extern "win64" fn putchar(c: i32) -> i32 {
    fputc(c, std_files()[1])
}

pub extern "win64" fn fgetc(fp: usize) -> i32 {
    with(fp, |s| if s.start_read() { s.get().map_or(-1, |c| c as i32) } else { -1 }).unwrap_or(-1)
}

pub extern "win64" fn getc(fp: usize) -> i32 {
    fgetc(fp)
}

pub extern "win64" fn _fgetc_nolock(fp: usize) -> i32 {
    fgetc(fp)
}

pub extern "win64" fn getchar() -> i32 {
    fgetc(std_files()[0])
}

pub extern "win64" fn ungetc(c: i32, fp: usize) -> i32 {
    if c == -1 {
        return -1;
    }
    with(fp, |s| {
        if s.last == LastOp::Write {
            s.flush();
        }
        s.last = LastOp::Read;
        s.ungot.push(c as u8);
        s.eof = false;
        c & 0xff
    })
    .unwrap_or(-1)
}

pub extern "win64" fn _ungetc_nolock(c: i32, fp: usize) -> i32 {
    ungetc(c, fp)
}

pub unsafe extern "win64" fn fputs(s: *const u8, fp: usize) -> i32 {
    // SAFETY: the title's string.
    let b = unsafe { crate::string::bytes(s) };
    with(fp, |st| if st.put(b) { 0 } else { -1 }).unwrap_or(-1)
}

pub unsafe extern "win64" fn puts(s: *const u8) -> i32 {
    // SAFETY: the title's string.
    let mut b = unsafe { crate::string::bytes(s) }.to_vec();
    b.push(b'\n');
    with(std_files()[1], |st| if st.put(&b) { 0 } else { -1 }).unwrap_or(-1)
}

pub unsafe extern "win64" fn fgets(buf: *mut u8, n: i32, fp: usize) -> *mut u8 {
    if buf.is_null() || n <= 0 {
        invalid(EINVAL);
        return std::ptr::null_mut();
    }
    with(fp, |s| {
        if !s.start_read() {
            return std::ptr::null_mut();
        }
        let mut i = 0usize;
        while i + 1 < n as usize {
            match s.get() {
                Some(c) => {
                    // SAFETY: the title's buffer of `n`.
                    unsafe { *buf.add(i) = c };
                    i += 1;
                    if c == b'\n' {
                        break;
                    }
                }
                None => break,
            }
        }
        if i == 0 && n > 1 {
            return std::ptr::null_mut();
        }
        // SAFETY: i < n.
        unsafe { *buf.add(i) = 0 };
        buf
    })
    .unwrap_or(std::ptr::null_mut())
}

pub unsafe extern "win64" fn fwrite(p: *const u8, size: usize, n: usize, fp: usize) -> usize {
    let Some(total) = size.checked_mul(n) else { return 0 };
    if total == 0 {
        return 0;
    }
    // SAFETY: the title's buffer.
    let b = unsafe { std::slice::from_raw_parts(p, total) };
    with(fp, |s| if s.put(b) { n } else { 0 }).unwrap_or(0)
}

pub unsafe extern "win64" fn _fwrite_nolock(p: *const u8, size: usize, n: usize, fp: usize) -> usize {
    // SAFETY: as above.
    unsafe { fwrite(p, size, n, fp) }
}

pub unsafe extern "win64" fn fread(p: *mut u8, size: usize, n: usize, fp: usize) -> usize {
    let Some(total) = size.checked_mul(n) else { return 0 };
    if total == 0 {
        return 0;
    }
    // SAFETY: the title's buffer.
    let dst = unsafe { std::slice::from_raw_parts_mut(p, total) };
    with(fp, |s| {
        if !s.start_read() {
            return 0;
        }
        let mut got = 0;
        while got < total {
            if !s.ungot.is_empty() || s.text {
                match s.get() {
                    Some(c) => {
                        dst[got] = c;
                        got += 1;
                    }
                    None => break,
                }
                continue;
            }
            // Binary: straight from the buffer, or the descriptor for big reads.
            if s.rpos < s.rbuf.len() {
                let k = (s.rbuf.len() - s.rpos).min(total - got);
                dst[got..got + k].copy_from_slice(&s.rbuf[s.rpos..s.rpos + k]);
                s.rpos += k;
                got += k;
            } else if total - got >= 4096 {
                let r = raw_read(s.fd, &mut dst[got..]);
                if r <= 0 {
                    if r < 0 {
                        s.err = true;
                    } else {
                        s.eof = true;
                    }
                    break;
                }
                got += r as usize;
            } else if !s.fill() {
                break;
            }
        }
        got / size
    })
    .unwrap_or(0)
}

pub unsafe extern "win64" fn _fread_nolock(p: *mut u8, size: usize, n: usize, fp: usize) -> usize {
    // SAFETY: as above.
    unsafe { fread(p, size, n, fp) }
}

pub unsafe extern "win64" fn fread_s(p: *mut u8, cap: usize, size: usize, n: usize, fp: usize) -> usize {
    let Some(total) = size.checked_mul(n) else { return 0 };
    if total > cap {
        invalid(ERANGE);
        return 0;
    }
    // SAFETY: as above.
    unsafe { fread(p, size, n, fp) }
}

pub extern "win64" fn feof(fp: usize) -> i32 {
    with(fp, |s| i32::from(s.eof && s.ungot.is_empty())).unwrap_or(0)
}

pub extern "win64" fn ferror(fp: usize) -> i32 {
    with(fp, |s| i32::from(s.err)).unwrap_or(0)
}

pub extern "win64" fn clearerr(fp: usize) {
    with(fp, |s| {
        s.err = false;
        s.eof = false;
    });
}

pub extern "win64" fn _fseeki64(fp: usize, off: i64, whence: i32) -> i32 {
    if !(0..=2).contains(&whence) {
        return invalid(EINVAL);
    }
    with(fp, |s| if s.seek(off, whence) { 0 } else { -1 }).unwrap_or(-1)
}

pub extern "win64" fn fseek(fp: usize, off: i32, whence: i32) -> i32 {
    _fseeki64(fp, off as i64, whence)
}

pub extern "win64" fn _fseek_nolock(fp: usize, off: i32, whence: i32) -> i32 {
    fseek(fp, off, whence)
}

pub extern "win64" fn _fseeki64_nolock(fp: usize, off: i64, whence: i32) -> i32 {
    _fseeki64(fp, off, whence)
}

pub extern "win64" fn _ftelli64(fp: usize) -> i64 {
    with(fp, |s| s.tell()).unwrap_or(-1)
}

pub extern "win64" fn ftell(fp: usize) -> i32 {
    _ftelli64(fp) as i32
}

pub extern "win64" fn _ftell_nolock(fp: usize) -> i32 {
    ftell(fp)
}

pub extern "win64" fn _ftelli64_nolock(fp: usize) -> i64 {
    _ftelli64(fp)
}

pub extern "win64" fn rewind(fp: usize) {
    with(fp, |s| {
        s.seek(0, libc::SEEK_SET);
        s.err = false;
    });
}

pub unsafe extern "win64" fn fgetpos(fp: usize, pos: *mut i64) -> i32 {
    let p = _ftelli64(fp);
    if p < 0 {
        return -1;
    }
    // SAFETY: the caller's fpos_t.
    unsafe { *pos = p };
    0
}

pub unsafe extern "win64" fn fsetpos(fp: usize, pos: *const i64) -> i32 {
    // SAFETY: the caller's fpos_t.
    _fseeki64(fp, unsafe { *pos }, libc::SEEK_SET)
}

pub extern "win64" fn setvbuf(fp: usize, _buf: usize, mode: i32, _size: usize) -> i32 {
    let b = match mode {
        0 => Buffering::Full,
        0x40 => Buffering::Line,
        4 => Buffering::None,
        _ => return invalid(EINVAL),
    };
    with(fp, |s| {
        s.flush();
        s.buffering = b;
        0
    })
    .unwrap_or(-1)
}

pub extern "win64" fn setbuf(fp: usize, buf: usize) {
    setvbuf(fp, buf, if buf == 0 { 4 } else { 0 }, 512);
}

// Wide characters on byte streams: through the locale's code page.

pub extern "win64" fn fputwc(c: u16, fp: usize) -> u16 {
    let Some(b) = crate::locale::narrow(&[c]) else {
        set_errno(crate::rt::EILSEQ);
        return 0xFFFF;
    };
    with(fp, |s| if s.put(&b) { c } else { 0xFFFF }).unwrap_or(0xFFFF)
}

pub extern "win64" fn putwc(c: u16, fp: usize) -> u16 {
    fputwc(c, fp)
}

pub extern "win64" fn fgetwc(fp: usize) -> u16 {
    with(fp, |s| {
        if !s.start_read() {
            return 0xFFFF;
        }
        let Some(c) = s.get() else { return 0xFFFF };
        if !crate::locale::utf8() || c < 0x80 {
            return c as u16;
        }
        let len = match c {
            0xC0..=0xDF => 2,
            0xE0..=0xEF => 3,
            _ => 4,
        };
        let mut b = vec![c];
        for _ in 1..len {
            match s.get() {
                Some(x) => b.push(x),
                None => break,
            }
        }
        String::from_utf8_lossy(&b).encode_utf16().next().unwrap_or(0xFFFD)
    })
    .unwrap_or(0xFFFF)
}

pub extern "win64" fn getwc(fp: usize) -> u16 {
    fgetwc(fp)
}

pub extern "win64" fn ungetwc(c: u16, fp: usize) -> u16 {
    if c == 0xFFFF {
        return c;
    }
    let Some(b) = crate::locale::narrow(&[c]) else { return 0xFFFF };
    with(fp, |s| {
        if s.last == LastOp::Write {
            s.flush();
        }
        s.last = LastOp::Read;
        for &x in b.iter().rev() {
            s.ungot.push(x);
        }
        s.eof = false;
        c
    })
    .unwrap_or(0xFFFF)
}

pub unsafe extern "win64" fn fputws(s: *const u16, fp: usize) -> i32 {
    // SAFETY: the title's string.
    let Some(b) = crate::locale::narrow(unsafe { crate::string::units(s) }) else {
        set_errno(crate::rt::EILSEQ);
        return -1;
    };
    with(fp, |st| if st.put(&b) { 0 } else { -1 }).unwrap_or(-1)
}

pub unsafe extern "win64" fn fgetws(buf: *mut u16, n: i32, fp: usize) -> *mut u16 {
    if buf.is_null() || n <= 0 {
        invalid(EINVAL);
        return std::ptr::null_mut();
    }
    let mut i = 0usize;
    while i + 1 < n as usize {
        let c = fgetwc(fp);
        if c == 0xFFFF {
            break;
        }
        // SAFETY: the title's buffer of `n`.
        unsafe { *buf.add(i) = c };
        i += 1;
        if c == '\n' as u16 {
            break;
        }
    }
    if i == 0 {
        return std::ptr::null_mut();
    }
    // SAFETY: i < n.
    unsafe { *buf.add(i) = 0 };
    buf
}

// --- printf and scanf entry points ------------------------------------------------------

const PRINTF_STANDARD_SNPRINTF: u64 = 0x2;
const TRUNCATE: usize = usize::MAX;

/// Writes `out` into a buffer of `count` units by the rules of the
/// non-`_s` `vsprintf` family.
unsafe fn put_sprintf<T: Copy + Default>(opts: u64, buf: *mut T, count: usize, out: &[T]) -> i32 {
    let len = out.len();
    if buf.is_null() {
        if count == 0 {
            return len as i32;
        }
        invalid(EINVAL);
        return -1;
    }
    // SAFETY: the title's buffer of `count` units.
    unsafe {
        if len < count {
            std::ptr::copy_nonoverlapping(out.as_ptr(), buf, len);
            *buf.add(len) = T::default();
            return len as i32;
        }
        if opts & PRINTF_STANDARD_SNPRINTF != 0 {
            if count > 0 {
                std::ptr::copy_nonoverlapping(out.as_ptr(), buf, count - 1);
                *buf.add(count - 1) = T::default();
            }
            return len as i32;
        }
        std::ptr::copy_nonoverlapping(out.as_ptr(), buf, count);
        if len == count {
            return len as i32;
        }
        if opts & 1 != 0 && count > 0 {
            *buf.add(count - 1) = T::default();
        }
        -1
    }
}

unsafe fn put_sprintf_s<T: Copy + Default>(buf: *mut T, size: usize, out: &[T]) -> i32 {
    if buf.is_null() || size == 0 {
        invalid(EINVAL);
        return -1;
    }
    // SAFETY: the title's buffer of `size`.
    unsafe {
        if out.len() < size {
            std::ptr::copy_nonoverlapping(out.as_ptr(), buf, out.len());
            *buf.add(out.len()) = T::default();
            return out.len() as i32;
        }
        *buf = T::default();
    }
    invalid(ERANGE);
    -1
}

unsafe fn put_snprintf_s<T: Copy + Default>(buf: *mut T, size: usize, count: usize, out: &[T]) -> i32 {
    if count == 0 && buf.is_null() && size == 0 {
        return 0;
    }
    if buf.is_null() || size == 0 {
        invalid(EINVAL);
        return -1;
    }
    let limit = if count == TRUNCATE { size - 1 } else { count.min(size - 1) };
    // SAFETY: the title's buffer of `size`.
    unsafe {
        if out.len() <= limit {
            std::ptr::copy_nonoverlapping(out.as_ptr(), buf, out.len());
            *buf.add(out.len()) = T::default();
            return out.len() as i32;
        }
        if count == TRUNCATE || count < size {
            std::ptr::copy_nonoverlapping(out.as_ptr(), buf, limit);
            *buf.add(limit) = T::default();
            return -1;
        }
        *buf = T::default();
    }
    invalid(ERANGE);
    -1
}

pub unsafe extern "win64" fn __stdio_common_vsprintf(opts: u64, buf: *mut u8, count: usize, fmt: *const u8, _l: usize, va: *const u64) -> i32 {
    if fmt.is_null() {
        return invalid(EINVAL).min(-1);
    }
    // SAFETY: the title's format and arguments.
    let out = unsafe { crate::fmt::format_narrow(crate::string::bytes(fmt), &mut VaList(va), opts) };
    log_printf(&String::from_utf8_lossy(&out));
    // SAFETY: the title's buffer.
    unsafe { put_sprintf(opts, buf, count, &out) }
}

/// `XCL_LOG_PRINTF`: every string the title formats goes to stderr too
/// (titles format their diagnostics before deciding where they go).
fn log_printf(s: &str) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *ON.get_or_init(|| std::env::var_os("XCL_LOG_PRINTF").is_some()) {
        eprintln!("xcl-printf: {}", s.trim_end());
    }
}

pub unsafe extern "win64" fn __stdio_common_vswprintf(opts: u64, buf: *mut u16, count: usize, fmt: *const u16, _l: usize, va: *const u64) -> i32 {
    if fmt.is_null() {
        return invalid(EINVAL).min(-1);
    }
    // SAFETY: as above.
    let out = unsafe { crate::fmt::format_wide(crate::string::units(fmt), &mut VaList(va), opts) };
    log_printf(&String::from_utf16_lossy(&out));
    // SAFETY: the title's buffer.
    unsafe { put_sprintf(opts, buf, count, &out) }
}

pub unsafe extern "win64" fn __stdio_common_vsprintf_s(opts: u64, buf: *mut u8, size: usize, fmt: *const u8, _l: usize, va: *const u64) -> i32 {
    if fmt.is_null() {
        return invalid(EINVAL).min(-1);
    }
    // SAFETY: as above.
    let out = unsafe { crate::fmt::format_narrow(crate::string::bytes(fmt), &mut VaList(va), opts) };
    // SAFETY: the title's buffer.
    unsafe { put_sprintf_s(buf, size, &out) }
}

pub unsafe extern "win64" fn __stdio_common_vswprintf_s(opts: u64, buf: *mut u16, size: usize, fmt: *const u16, _l: usize, va: *const u64) -> i32 {
    if fmt.is_null() {
        return invalid(EINVAL).min(-1);
    }
    // SAFETY: as above.
    let out = unsafe { crate::fmt::format_wide(crate::string::units(fmt), &mut VaList(va), opts) };
    // SAFETY: the title's buffer.
    unsafe { put_sprintf_s(buf, size, &out) }
}

pub unsafe extern "win64" fn __stdio_common_vsnprintf_s(opts: u64, buf: *mut u8, size: usize, count: usize, fmt: *const u8, _l: usize, va: *const u64) -> i32 {
    if fmt.is_null() {
        return invalid(EINVAL).min(-1);
    }
    // SAFETY: as above.
    let out = unsafe { crate::fmt::format_narrow(crate::string::bytes(fmt), &mut VaList(va), opts) };
    // SAFETY: the title's buffer.
    unsafe { put_snprintf_s(buf, size, count, &out) }
}

pub unsafe extern "win64" fn __stdio_common_vsnwprintf_s(opts: u64, buf: *mut u16, size: usize, count: usize, fmt: *const u16, _l: usize, va: *const u64) -> i32 {
    if fmt.is_null() {
        return invalid(EINVAL).min(-1);
    }
    // SAFETY: as above.
    let out = unsafe { crate::fmt::format_wide(crate::string::units(fmt), &mut VaList(va), opts) };
    // SAFETY: the title's buffer.
    unsafe { put_snprintf_s(buf, size, count, &out) }
}

pub unsafe extern "win64" fn __stdio_common_vfprintf(opts: u64, fp: usize, fmt: *const u8, _l: usize, va: *const u64) -> i32 {
    if fmt.is_null() {
        return invalid(EINVAL).min(-1);
    }
    // SAFETY: as above.
    let out = unsafe { crate::fmt::format_narrow(crate::string::bytes(fmt), &mut VaList(va), opts) };
    with(fp, |s| if s.put(&out) { out.len() as i32 } else { -1 }).unwrap_or(-1)
}

pub unsafe extern "win64" fn __stdio_common_vfprintf_s(opts: u64, fp: usize, fmt: *const u8, l: usize, va: *const u64) -> i32 {
    // SAFETY: as above.
    unsafe { __stdio_common_vfprintf(opts, fp, fmt, l, va) }
}

pub unsafe extern "win64" fn __stdio_common_vfwprintf(opts: u64, fp: usize, fmt: *const u16, _l: usize, va: *const u64) -> i32 {
    if fmt.is_null() {
        return invalid(EINVAL).min(-1);
    }
    // SAFETY: as above.
    let out = unsafe { crate::fmt::format_wide(crate::string::units(fmt), &mut VaList(va), opts) };
    let Some(b) = crate::locale::narrow(&out).or_else(|| Some(String::from_utf16_lossy(&out).into_bytes())) else { return -1 };
    with(fp, |s| if s.put(&b) { out.len() as i32 } else { -1 }).unwrap_or(-1)
}

pub unsafe extern "win64" fn __stdio_common_vfwprintf_s(opts: u64, fp: usize, fmt: *const u16, l: usize, va: *const u64) -> i32 {
    // SAFETY: as above.
    unsafe { __stdio_common_vfwprintf(opts, fp, fmt, l, va) }
}

pub unsafe extern "win64" fn __stdio_common_vsscanf(opts: u64, input: *const u8, len: usize, fmt: *const u8, _l: usize, va: *const u64) -> i32 {
    if input.is_null() || fmt.is_null() {
        return invalid(EINVAL).min(-1);
    }
    // SAFETY: the title's input (up to `len` or its NUL), format, pointers.
    unsafe {
        let n = libc::strnlen(input as *const _, len);
        crate::scan::scan_narrow(std::slice::from_raw_parts(input, n), crate::string::bytes(fmt), &mut VaList(va), opts)
    }
}

pub unsafe extern "win64" fn __stdio_common_vswscanf(opts: u64, input: *const u16, len: usize, fmt: *const u16, _l: usize, va: *const u64) -> i32 {
    if input.is_null() || fmt.is_null() {
        return invalid(EINVAL).min(-1);
    }
    // SAFETY: as above.
    unsafe {
        let mut n = 0;
        while n < len && *input.add(n) != 0 {
            n += 1;
        }
        crate::scan::scan_wide(std::slice::from_raw_parts(input, n), crate::string::units(fmt), &mut VaList(va), opts)
    }
}

/// `fscanf` on a stream: reads what is buffered plus a line at a time is
/// not how the CRT does it; titles use `sscanf`, so this reads one line.
pub unsafe extern "win64" fn __stdio_common_vfscanf(opts: u64, fp: usize, fmt: *const u8, _l: usize, va: *const u64) -> i32 {
    let mut line = vec![0u8; 4096];
    // SAFETY: our buffer.
    if unsafe { fgets(line.as_mut_ptr(), line.len() as i32, fp) }.is_null() {
        return -1;
    }
    let n = line.iter().position(|&c| c == 0).unwrap_or(line.len());
    // SAFETY: the title's format and pointers.
    unsafe { crate::scan::scan_narrow(&line[..n], crate::string::bytes(fmt), &mut VaList(va), opts) }
}

// --- Paths -----------------------------------------------------------------------------

fn path_result(ok: u32) -> i32 {
    if ok != 0 {
        0
    } else {
        set_errno(errno_from_win(xl_nt::teb::last_error()));
        -1
    }
}

pub unsafe extern "win64" fn remove(p: *const u8) -> i32 {
    // SAFETY: the title's string.
    path_result(unsafe { xl_nt::k32::fs::DeleteFileA(p) })
}

pub unsafe extern "win64" fn _wremove(p: *const u16) -> i32 {
    // SAFETY: the title's string.
    path_result(unsafe { xl_nt::k32::fs::DeleteFileW(p) })
}

pub unsafe extern "win64" fn _unlink(p: *const u8) -> i32 {
    // SAFETY: as above.
    unsafe { remove(p) }
}

pub unsafe extern "win64" fn _wunlink(p: *const u16) -> i32 {
    // SAFETY: as above.
    unsafe { _wremove(p) }
}

pub unsafe extern "win64" fn _wrename(a: *const u16, b: *const u16) -> i32 {
    // SAFETY: the title's strings.
    path_result(unsafe { xl_nt::k32::fs::MoveFileExW(a, b, 0) })
}

pub unsafe extern "win64" fn rename(a: *const u8, b: *const u8) -> i32 {
    // SAFETY: the title's strings.
    let (a, b) = unsafe { (xl_nt::k32::wide(&xl_nt::k32::astr(a)), xl_nt::k32::wide(&xl_nt::k32::astr(b))) };
    // SAFETY: our strings.
    unsafe { _wrename(a.as_ptr(), b.as_ptr()) }
}

pub unsafe extern "win64" fn _wrmdir(p: *const u16) -> i32 {
    // SAFETY: the title's string.
    path_result(unsafe { xl_nt::k32::fs::RemoveDirectoryW(p) })
}

pub unsafe extern "win64" fn _rmdir(p: *const u8) -> i32 {
    // SAFETY: the title's string.
    let w = xl_nt::k32::wide(&unsafe { xl_nt::k32::astr(p) });
    // SAFETY: our string.
    unsafe { _wrmdir(w.as_ptr()) }
}

pub unsafe extern "win64" fn _wmkdir(p: *const u16) -> i32 {
    // SAFETY: the title's string.
    path_result(unsafe { xl_nt::k32::fs::CreateDirectoryW(p, 0) })
}

pub unsafe extern "win64" fn _mkdir(p: *const u8) -> i32 {
    // SAFETY: the title's string.
    path_result(unsafe { xl_nt::k32::fs::CreateDirectoryA(p, 0) })
}

pub unsafe extern "win64" fn _wchdir(p: *const u16) -> i32 {
    // SAFETY: the title's string.
    path_result(unsafe { xl_nt::k32::fs::SetCurrentDirectoryW(p) })
}

pub unsafe extern "win64" fn _chdir(p: *const u8) -> i32 {
    // SAFETY: the title's string.
    path_result(unsafe { xl_nt::k32::fs::SetCurrentDirectoryA(p) })
}

fn cwd_string() -> String {
    let mut b = vec![0u16; 1024];
    // SAFETY: our buffer.
    let n = unsafe { xl_nt::k32::fs::GetCurrentDirectoryW(b.len() as u32, b.as_mut_ptr()) };
    String::from_utf16_lossy(&b[..n as usize])
}

pub unsafe extern "win64" fn _wgetcwd(buf: *mut u16, max: i32) -> *mut u16 {
    let w = xl_nt::k32::wide(&cwd_string());
    let (dst, cap) = if buf.is_null() {
        let n = (max.max(0) as usize).max(w.len());
        (crate::rt::malloc(n * 2) as *mut u16, n)
    } else {
        (buf, max.max(0) as usize)
    };
    if w.len() > cap {
        set_errno(ERANGE);
        return std::ptr::null_mut();
    }
    // SAFETY: fits.
    unsafe { std::ptr::copy_nonoverlapping(w.as_ptr(), dst, w.len()) };
    dst
}

pub unsafe extern "win64" fn _getcwd(buf: *mut u8, max: i32) -> *mut u8 {
    let mut s = cwd_string().into_bytes();
    s.push(0);
    let (dst, cap) = if buf.is_null() {
        let n = (max.max(0) as usize).max(s.len());
        (crate::rt::malloc(n) as *mut u8, n)
    } else {
        (buf, max.max(0) as usize)
    };
    if s.len() > cap {
        set_errno(ERANGE);
        return std::ptr::null_mut();
    }
    // SAFETY: fits.
    unsafe { std::ptr::copy_nonoverlapping(s.as_ptr(), dst, s.len()) };
    dst
}

/// `struct _stat64` (56 bytes).
#[repr(C)]
pub struct Stat64 {
    st_dev: u32,
    st_ino: u16,
    st_mode: u16,
    st_nlink: i16,
    st_uid: i16,
    st_gid: i16,
    st_rdev: u32,
    st_size: i64,
    st_atime: i64,
    st_mtime: i64,
    st_ctime: i64,
}

fn stat_of(path: &str) -> Result<Stat64, i32> {
    let v = xl_nt::vfs::get();
    let t = v.classify(path);
    let p = v.existing(&t).ok_or(crate::rt::ENOENT)?;
    let md = std::fs::metadata(&p).map_err(|e| crate::rt::errno_from_linux(e.raw_os_error().unwrap_or(0)))?;
    use std::os::unix::fs::MetadataExt;
    let dir = md.is_dir();
    let lower = path.to_ascii_lowercase();
    let exec = dir || [".exe", ".bat", ".cmd", ".com"].iter().any(|e| lower.ends_with(e));
    let mut mode: u16 = if dir { 0x4000 } else { 0x8000 };
    mode |= 0o444 | 0o222;
    if exec {
        mode |= 0o111;
    }
    let drive = path.as_bytes().first().filter(|_| path.as_bytes().get(1) == Some(&b':')).map_or(6, |c| (c.to_ascii_uppercase().wrapping_sub(b'A')) as u32);
    Ok(Stat64 {
        st_dev: drive,
        st_ino: 0,
        st_mode: mode,
        st_nlink: 1,
        st_uid: 0,
        st_gid: 0,
        st_rdev: drive,
        st_size: if dir { 0 } else { md.len() as i64 },
        st_atime: md.atime(),
        st_mtime: md.mtime(),
        st_ctime: md.ctime(),
    })
}

fn put_stat(path: String, out: *mut Stat64) -> i32 {
    match stat_of(&path) {
        Ok(s) => {
            // SAFETY: the caller's struct.
            unsafe { out.write_unaligned(s) };
            0
        }
        Err(e) => {
            set_errno(e);
            -1
        }
    }
}

pub unsafe extern "win64" fn _wstat64(p: *const u16, out: *mut Stat64) -> i32 {
    // SAFETY: the title's string.
    put_stat(unsafe { xl_nt::k32::wstr(p) }, out)
}

pub unsafe extern "win64" fn _stat64(p: *const u8, out: *mut Stat64) -> i32 {
    // SAFETY: the title's string.
    put_stat(unsafe { xl_nt::k32::astr(p) }, out)
}

pub unsafe extern "win64" fn _fstat64(fd: i32, out: *mut Stat64) -> i32 {
    // SAFETY: fstat into a zeroed buffer.
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(fd, &mut st) } != 0 {
        set_errno(EBADF);
        return -1;
    }
    let dir = st.st_mode & libc::S_IFMT == libc::S_IFDIR;
    let s = Stat64 {
        st_dev: 6,
        st_ino: 0,
        st_mode: if dir { 0x4000 | 0o777 } else { 0x8000 | 0o666 },
        st_nlink: 1,
        st_uid: 0,
        st_gid: 0,
        st_rdev: 6,
        st_size: st.st_size,
        st_atime: st.st_atime,
        st_mtime: st.st_mtime,
        st_ctime: st.st_ctime,
    };
    // SAFETY: the caller's struct.
    unsafe { out.write_unaligned(s) };
    0
}

pub unsafe extern "win64" fn _waccess(p: *const u16, mode: i32) -> i32 {
    // SAFETY: the title's string.
    match stat_of(&unsafe { xl_nt::k32::wstr(p) }) {
        Ok(_) if mode & !6 == 0 => 0,
        Ok(_) => invalid(EINVAL).min(-1),
        Err(e) => {
            set_errno(e);
            -1
        }
    }
}

pub unsafe extern "win64" fn _access(p: *const u8, mode: i32) -> i32 {
    // SAFETY: the title's string.
    let w = xl_nt::k32::wide(&unsafe { xl_nt::k32::astr(p) });
    // SAFETY: our string.
    unsafe { _waccess(w.as_ptr(), mode) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn modes() {
        assert_eq!(parse_mode("rb"), Some((true, false, false, false, 3)));
        assert_eq!(parse_mode("w+t"), Some((true, true, false, true, 2)));
        assert_eq!(parse_mode("ab"), Some((false, true, true, false, 4)));
        assert_eq!(parse_mode("wx"), Some((false, true, false, true, 1)));
        assert_eq!(parse_mode("r, ccs=UTF-8"), Some((true, false, false, true, 3)));
        assert_eq!(parse_mode("q"), None);
    }

    #[test]
    fn sprintf_rules() {
        let out = b"hello";
        let mut b = [0xAAu8; 8];
        // SAFETY: our buffers.
        unsafe {
            assert_eq!(put_sprintf(0, b.as_mut_ptr(), 8, out), 5);
            assert_eq!(&b[..6], b"hello\0");
            assert_eq!(put_sprintf(0, b.as_mut_ptr(), 3, out), -1);
            assert_eq!(put_sprintf(PRINTF_STANDARD_SNPRINTF, b.as_mut_ptr(), 3, out), 5);
            assert_eq!(&b[..3], b"he\0");
            assert_eq!(put_sprintf(0, std::ptr::null_mut::<u8>(), 0, out), 5);
            assert_eq!(put_snprintf_s(b.as_mut_ptr(), 4, TRUNCATE, out), -1);
            assert_eq!(&b[..4], b"hel\0");
            assert_eq!(put_snprintf_s(b.as_mut_ptr(), 8, 2, out), -1);
            assert_eq!(&b[..3], b"he\0");
        }
    }

    #[test]
    fn crlf() {
        assert_eq!(to_crlf(b"a\nb\n"), b"a\r\nb\r\n");
    }
}
