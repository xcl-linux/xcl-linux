//! errno, the invalid-parameter handler, the heap and the new handler.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

thread_local! {
    static ERRNO: Cell<i32> = const { Cell::new(0) };
    static DOSERRNO: Cell<u32> = const { Cell::new(0) };
}

pub const EPERM: i32 = 1;
pub const ENOENT: i32 = 2;
pub const EBADF: i32 = 9;
pub const ENOMEM: i32 = 12;
pub const EACCES: i32 = 13;
pub const EEXIST: i32 = 17;
pub const EINVAL: i32 = 22;
pub const EMFILE: i32 = 24;
pub const ERANGE: i32 = 34;
pub const EILSEQ: i32 = 42;
pub const STRUNCATE: i32 = 80;

pub fn set_errno(e: i32) {
    ERRNO.with(|c| c.set(e));
}

pub fn errno() -> i32 {
    ERRNO.with(|c| c.get())
}

/// A Linux errno as the CRT's.
pub fn errno_from_linux(e: i32) -> i32 {
    match e {
        libc::EDEADLK => 36,
        libc::ENAMETOOLONG => 38,
        libc::ENOLCK => 39,
        libc::ENOSYS => 40,
        libc::ENOTEMPTY => 41,
        libc::EILSEQ => EILSEQ,
        e if e <= 34 => e,
        _ => EINVAL,
    }
}

/// Sets errno from the last Linux error.
pub fn set_errno_from_os() {
    set_errno(errno_from_linux(std::io::Error::last_os_error().raw_os_error().unwrap_or(0)));
}

pub extern "win64" fn _errno() -> *mut i32 {
    ERRNO.with(|c| c.as_ptr())
}

pub extern "win64" fn __doserrno() -> *mut u32 {
    DOSERRNO.with(|c| c.as_ptr())
}

pub unsafe extern "win64" fn _get_errno(out: *mut i32) -> i32 {
    if out.is_null() {
        return EINVAL;
    }
    // SAFETY: the caller's out parameter.
    unsafe { *out = errno() };
    0
}

pub extern "win64" fn _set_errno(e: i32) -> i32 {
    set_errno(e);
    0
}

// --- Invalid parameters -------------------------------------------------------

static INVALID_PARAMETER: AtomicUsize = AtomicUsize::new(0);

pub extern "win64" fn _set_invalid_parameter_handler(h: usize) -> usize {
    INVALID_PARAMETER.swap(h, Ordering::AcqRel)
}

pub extern "win64" fn _get_invalid_parameter_handler() -> usize {
    INVALID_PARAMETER.load(Ordering::Acquire)
}

pub extern "win64" fn _set_thread_local_invalid_parameter_handler(h: usize) -> usize {
    _set_invalid_parameter_handler(h)
}

pub extern "win64" fn _get_thread_local_invalid_parameter_handler() -> usize {
    _get_invalid_parameter_handler()
}

/// A bad argument to a CRT function: the title's handler, or (as on
/// Windows when it has none) the end of the process.
pub fn invalid_parameter() {
    let h = INVALID_PARAMETER.load(Ordering::Acquire);
    if h != 0 {
        // SAFETY: the title's `_invalid_parameter_handler`.
        let f: extern "win64" fn(usize, usize, usize, u32, usize) = unsafe { std::mem::transmute(h) };
        f(0, 0, 0, 0, 0);
        return;
    }
    _invoke_watson(0, 0, 0, 0, 0);
}

pub extern "win64" fn _invalid_parameter_noinfo() {
    invalid_parameter();
}

pub extern "win64" fn _invalid_parameter_noinfo_noreturn() -> ! {
    invalid_parameter();
    _invoke_watson(0, 0, 0, 0, 0)
}

pub extern "win64" fn _invoke_watson(_e: usize, _f: usize, _file: usize, _line: u32, _r: usize) -> ! {
    eprintln!("xcl-linux: the title passed an invalid parameter to the C runtime (STATUS_INVALID_CRUNTIME_PARAMETER)");
    if std::env::var_os("XCL_CRT_BACKTRACE").is_some() {
        eprintln!("{}", std::backtrace::Backtrace::force_capture());
    }
    xl_nt::k32::process::flush_and_exit(0xC000_0417u32 as i32)
}

/// For the `_s` functions: report, then return `e`.
pub fn invalid(e: i32) -> i32 {
    set_errno(e);
    invalid_parameter();
    e
}

// --- Heap ---------------------------------------------------------------------

use xl_nt::space_heap;

pub extern "win64" fn malloc(n: usize) -> usize {
    // In the shared space, where the GPU reaches it (`space_heap`).
    let p = if space_heap::host() {
        // SAFETY: plain allocation.
        unsafe { libc::malloc(n.max(1)) as usize }
    } else {
        space_heap::alloc(n, 16, false)
    };
    if p == 0 {
        set_errno(ENOMEM);
    }
    p
}

pub extern "win64" fn _malloc_base(n: usize) -> usize {
    malloc(n)
}

pub extern "win64" fn calloc(n: usize, size: usize) -> usize {
    let Some(t) = n.checked_mul(size) else {
        set_errno(ENOMEM);
        return 0;
    };
    let p = if space_heap::host() {
        // SAFETY: plain allocation.
        unsafe { libc::calloc(1, t.max(1)) as usize }
    } else {
        space_heap::alloc(t, 16, true)
    };
    if p == 0 {
        set_errno(ENOMEM);
    }
    p
}

pub extern "win64" fn _calloc_base(n: usize, size: usize) -> usize {
    calloc(n, size)
}

pub extern "win64" fn realloc(p: usize, n: usize) -> usize {
    if p != 0 && n == 0 {
        free(p);
        return 0;
    }
    if p == 0 {
        return malloc(n);
    }
    if space_heap::owns(p) {
        let q = space_heap::realloc(p, n, 16);
        if q == 0 {
            set_errno(ENOMEM);
        }
        return q;
    }
    // SAFETY: a block of ours (or null).
    let q = unsafe { libc::realloc(p as *mut _, n) } as usize;
    if q == 0 {
        set_errno(ENOMEM);
    }
    q
}

pub extern "win64" fn _realloc_base(p: usize, n: usize) -> usize {
    realloc(p, n)
}

pub extern "win64" fn free(p: usize) {
    if space_heap::owns(p) {
        space_heap::free(p);
        return;
    }
    // SAFETY: a block of ours (or null).
    unsafe { libc::free(p as *mut _) };
}

pub extern "win64" fn _free_base(p: usize) {
    free(p)
}

pub extern "win64" fn _msize(p: usize) -> usize {
    if space_heap::owns(p) {
        return space_heap::size_of(p);
    }
    // SAFETY: a block of ours.
    unsafe { libc::malloc_usable_size(p as *mut _) }
}

pub extern "win64" fn _recalloc(p: usize, n: usize, size: usize) -> usize {
    let Some(t) = n.checked_mul(size) else {
        set_errno(ENOMEM);
        return 0;
    };
    let old = if p == 0 { 0 } else { _msize(p) };
    let q = realloc(p, t);
    if q != 0 && t > old {
        // SAFETY: the grown tail of the new block.
        unsafe { std::ptr::write_bytes((q + old) as *mut u8, 0, t - old) };
    }
    q
}

/// `_aligned_offset_malloc`: `p + offset` is aligned; the raw block is
/// stored in the 8 bytes below `p` rounded down to 8.
pub extern "win64" fn _aligned_offset_malloc(size: usize, align: usize, offset: usize) -> usize {
    if !align.is_power_of_two() || (offset != 0 && offset >= size) {
        invalid(EINVAL);
        return 0;
    }
    let align = align.max(8);
    let Some(total) = size.checked_add(align + 16 + offset) else {
        set_errno(ENOMEM);
        return 0;
    };
    let raw = malloc(total);
    if raw == 0 {
        return 0;
    }
    let p = ((raw + 16 + offset + align - 1) & !(align - 1)) - offset;
    // SAFETY: inside the block, below `p`.
    unsafe { (((p & !7) - 8) as *mut usize).write(raw) };
    p
}

pub extern "win64" fn _aligned_malloc(size: usize, align: usize) -> usize {
    _aligned_offset_malloc(size, align, 0)
}

pub extern "win64" fn _aligned_free(p: usize) {
    if p != 0 {
        // SAFETY: a block of `_aligned_offset_malloc`.
        free(unsafe { (((p & !7) - 8) as *const usize).read() });
    }
}

pub extern "win64" fn _aligned_realloc(p: usize, size: usize, align: usize) -> usize {
    if p == 0 {
        return _aligned_malloc(size, align);
    }
    if size == 0 {
        _aligned_free(p);
        return 0;
    }
    // SAFETY: a block of ours: its raw block's usable size bounds the copy.
    let raw = unsafe { (((p & !7) - 8) as *const usize).read() };
    let old = _msize(raw) - (p - raw);
    let q = _aligned_malloc(size, align);
    if q != 0 {
        // SAFETY: both blocks hold at least the copied length.
        unsafe { std::ptr::copy_nonoverlapping(p as *const u8, q as *mut u8, old.min(size)) };
        _aligned_free(p);
    }
    q
}

pub extern "win64" fn _aligned_msize(p: usize, _align: usize, _offset: usize) -> usize {
    // SAFETY: as above.
    let raw = unsafe { (((p & !7) - 8) as *const usize).read() };
    _msize(raw) - (p - raw)
}

static NEW_HANDLER: AtomicUsize = AtomicUsize::new(0);
static NEW_MODE: AtomicUsize = AtomicUsize::new(0);

pub extern "win64" fn _set_new_handler(h: usize) -> usize {
    NEW_HANDLER.swap(h, Ordering::AcqRel)
}

pub extern "win64" fn _query_new_handler() -> usize {
    NEW_HANDLER.load(Ordering::Acquire)
}

pub extern "win64" fn _set_new_mode(m: i32) -> i32 {
    NEW_MODE.swap(m as usize, Ordering::AcqRel) as i32
}

pub extern "win64" fn _query_new_mode() -> i32 {
    NEW_MODE.load(Ordering::Acquire) as i32
}

/// Calls the new handler; 1 if it says to retry.
pub extern "win64" fn _callnewh(size: usize) -> i32 {
    let h = NEW_HANDLER.load(Ordering::Acquire);
    if h == 0 {
        return 0;
    }
    // SAFETY: the title's `_PNH`.
    let f: extern "win64" fn(usize) -> i32 = unsafe { std::mem::transmute(h) };
    i32::from(f(size) != 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned_blocks() {
        for align in [1, 8, 16, 64, 4096] {
            for offset in [0, 3, 8, 24] {
                let p = _aligned_offset_malloc(100, align, offset);
                assert_ne!(p, 0);
                assert_eq!((p + offset) % align.max(8), 0, "align {align} offset {offset}");
                // SAFETY: writing the block we got.
                unsafe { std::ptr::write_bytes(p as *mut u8, 0xAB, 100) };
                _aligned_free(p);
            }
        }
        let p = _aligned_malloc(10, 32);
        let q = _aligned_realloc(p, 1000, 32);
        assert_eq!(q % 32, 0);
        _aligned_free(q);
    }
}
