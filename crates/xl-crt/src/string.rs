//! Strings, wide strings, character classes, number conversions, sorting
//! and random numbers. `long` is 32-bit and `wchar_t` UTF-16, as on
//! Windows.

use std::cell::Cell;

use crate::locale;
use crate::rt::{invalid, set_errno, EINVAL, EILSEQ, ERANGE, STRUNCATE};

/// # Safety
/// `p` points at a NUL-terminated string.
pub unsafe fn slen(p: *const u8) -> usize {
    // SAFETY: by the caller.
    unsafe { libc::strlen(p as *const _) }
}

/// # Safety
/// `p` points at a NUL-terminated wide string.
pub unsafe fn wlen(p: *const u16) -> usize {
    // SAFETY: by the caller.
    unsafe { xl_nt::k32::wlen(p) }
}

/// # Safety
/// `p` points at a NUL-terminated string.
pub unsafe fn bytes<'a>(p: *const u8) -> &'a [u8] {
    // SAFETY: by the caller.
    unsafe { std::slice::from_raw_parts(p, slen(p)) }
}

/// # Safety
/// `p` points at a NUL-terminated wide string.
pub unsafe fn units<'a>(p: *const u16) -> &'a [u16] {
    // SAFETY: by the caller.
    unsafe { std::slice::from_raw_parts(p, wlen(p)) }
}

// --- Narrow strings ------------------------------------------------------------

pub unsafe extern "win64" fn strlen(s: *const u8) -> usize {
    // SAFETY: the title's string.
    unsafe { slen(s) }
}

pub unsafe extern "win64" fn strnlen(s: *const u8, n: usize) -> usize {
    // SAFETY: the title's string of at most `n`.
    unsafe { libc::strnlen(s as *const _, n) }
}

pub unsafe extern "win64" fn __strncnt(s: *const u8, n: usize) -> usize {
    // SAFETY: as above.
    unsafe { strnlen(s, n) }
}

pub unsafe extern "win64" fn strcmp(a: *const u8, b: *const u8) -> i32 {
    // SAFETY: the title's strings.
    unsafe { libc::strcmp(a as *const _, b as *const _) }.signum()
}

pub unsafe extern "win64" fn strncmp(a: *const u8, b: *const u8, n: usize) -> i32 {
    // SAFETY: the title's strings.
    unsafe { libc::strncmp(a as *const _, b as *const _, n) }.signum()
}

pub unsafe extern "win64" fn strcpy(d: *mut u8, s: *const u8) -> *mut u8 {
    // SAFETY: the title's buffers.
    unsafe { libc::strcpy(d as *mut _, s as *const _) as *mut u8 }
}

pub unsafe extern "win64" fn strncpy(d: *mut u8, s: *const u8, n: usize) -> *mut u8 {
    // SAFETY: the title's buffers.
    unsafe { libc::strncpy(d as *mut _, s as *const _, n) as *mut u8 }
}

pub unsafe extern "win64" fn strcat(d: *mut u8, s: *const u8) -> *mut u8 {
    // SAFETY: the title's buffers.
    unsafe { libc::strcat(d as *mut _, s as *const _) as *mut u8 }
}

pub unsafe extern "win64" fn strncat(d: *mut u8, s: *const u8, n: usize) -> *mut u8 {
    // SAFETY: the title's buffers.
    unsafe { libc::strncat(d as *mut _, s as *const _, n) as *mut u8 }
}

pub unsafe extern "win64" fn strchr(s: *const u8, c: i32) -> *const u8 {
    // SAFETY: the title's string.
    unsafe { libc::strchr(s as *const _, c) as *const u8 }
}

pub unsafe extern "win64" fn strrchr(s: *const u8, c: i32) -> *const u8 {
    // SAFETY: the title's string.
    unsafe { libc::strrchr(s as *const _, c) as *const u8 }
}

pub unsafe extern "win64" fn strstr(s: *const u8, n: *const u8) -> *const u8 {
    // SAFETY: the title's strings.
    unsafe { libc::strstr(s as *const _, n as *const _) as *const u8 }
}

pub unsafe extern "win64" fn strcspn(s: *const u8, set: *const u8) -> usize {
    // SAFETY: the title's strings.
    unsafe { libc::strcspn(s as *const _, set as *const _) }
}

pub unsafe extern "win64" fn strspn(s: *const u8, set: *const u8) -> usize {
    // SAFETY: the title's strings.
    unsafe { libc::strspn(s as *const _, set as *const _) }
}

pub unsafe extern "win64" fn strpbrk(s: *const u8, set: *const u8) -> *const u8 {
    // SAFETY: the title's strings.
    unsafe { libc::strpbrk(s as *const _, set as *const _) as *const u8 }
}

thread_local! {
    static STRTOK: Cell<*mut u8> = const { Cell::new(std::ptr::null_mut()) };
    static WCSTOK: Cell<*mut u16> = const { Cell::new(std::ptr::null_mut()) };
}

pub unsafe extern "win64" fn strtok_s(s: *mut u8, delim: *const u8, ctx: *mut *mut u8) -> *mut u8 {
    if ctx.is_null() || delim.is_null() || (s.is_null() && unsafe { (*ctx).is_null() }) {
        invalid(EINVAL);
        return std::ptr::null_mut();
    }
    // SAFETY: the title's strings and context.
    unsafe { libc::strtok_r(s as *mut _, delim as *const _, ctx as *mut *mut _) as *mut u8 }
}

pub unsafe extern "win64" fn strtok(s: *mut u8, delim: *const u8) -> *mut u8 {
    STRTOK.with(|c| {
        let mut ctx = c.get();
        if s.is_null() && ctx.is_null() {
            return std::ptr::null_mut();
        }
        // SAFETY: the title's strings; our per-thread context.
        let r = unsafe { libc::strtok_r(s as *mut _, delim as *const _, &mut ctx as *mut *mut u8 as *mut *mut _) } as *mut u8;
        c.set(ctx);
        r
    })
}

fn lower(c: u8) -> u8 {
    c.to_ascii_lowercase()
}

pub unsafe extern "win64" fn _stricmp(a: *const u8, b: *const u8) -> i32 {
    // SAFETY: the title's strings.
    unsafe { _strnicmp(a, b, usize::MAX) }
}

pub unsafe extern "win64" fn _strnicmp(a: *const u8, b: *const u8, n: usize) -> i32 {
    let mut i = 0;
    while i < n {
        // SAFETY: the title's strings, up to their NUL.
        let (x, y) = unsafe { (lower(*a.add(i)), lower(*b.add(i))) };
        if x != y {
            return if x < y { -1 } else { 1 };
        }
        if x == 0 {
            return 0;
        }
        i += 1;
    }
    0
}

pub unsafe extern "win64" fn _strdup(s: *const u8) -> *mut u8 {
    if s.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: the title's string.
    let n = unsafe { slen(s) } + 1;
    let p = crate::rt::malloc(n) as *mut u8;
    if !p.is_null() {
        // SAFETY: fresh block of `n` bytes.
        unsafe { std::ptr::copy_nonoverlapping(s, p, n) };
    }
    p
}

/// The `_s` copy family: `src` (`n` units at most, `usize::MAX` for all,
/// `_TRUNCATE` = MAX-? handled by `truncate`) into `dst` of `size` units at
/// `at` (0 for copy, the current length for concatenation).
unsafe fn copy_s<T: Copy + Default + PartialEq>(dst: *mut T, size: usize, at: usize, src: *const T, n: usize, truncate: bool) -> i32 {
    if dst.is_null() || size == 0 {
        return invalid(EINVAL);
    }
    if src.is_null() {
        // SAFETY: inside `size`.
        unsafe { *dst = T::default() };
        return invalid(EINVAL);
    }
    if at >= size {
        // SAFETY: inside `size`.
        unsafe { *dst = T::default() };
        return invalid(EINVAL);
    }
    let mut i = 0;
    loop {
        if i == n {
            break;
        }
        // SAFETY: the title's source, up to its NUL or `n`.
        let c = unsafe { *src.add(i) };
        if c == T::default() {
            break;
        }
        if at + i + 1 >= size {
            if truncate {
                // SAFETY: the last unit of the buffer.
                unsafe { *dst.add(size - 1) = T::default() };
                return STRUNCATE;
            }
            // SAFETY: inside `size`.
            unsafe { *dst = T::default() };
            return invalid(ERANGE);
        }
        // SAFETY: inside `size`, checked above.
        unsafe { *dst.add(at + i) = c };
        i += 1;
    }
    // SAFETY: at + i < size.
    unsafe { *dst.add(at + i) = T::default() };
    0
}

const TRUNCATE: usize = usize::MAX;

pub unsafe extern "win64" fn strcpy_s(d: *mut u8, size: usize, s: *const u8) -> i32 {
    // SAFETY: the title's buffers.
    unsafe { copy_s(d, size, 0, s, usize::MAX - 1, false) }
}

pub unsafe extern "win64" fn strncpy_s(d: *mut u8, size: usize, s: *const u8, n: usize) -> i32 {
    if n == 0 && d.is_null() && size == 0 {
        return 0;
    }
    // SAFETY: the title's buffers.
    unsafe { copy_s(d, size, 0, s, if n == TRUNCATE { usize::MAX - 1 } else { n }, n == TRUNCATE) }
}

pub unsafe extern "win64" fn strcat_s(d: *mut u8, size: usize, s: *const u8) -> i32 {
    if d.is_null() || size == 0 {
        return invalid(EINVAL);
    }
    // SAFETY: the title's buffer of `size`.
    let at = unsafe { libc::strnlen(d as *const _, size) };
    // SAFETY: as above.
    unsafe { copy_s(d, size, at, s, usize::MAX - 1, false) }
}

pub unsafe extern "win64" fn strncat_s(d: *mut u8, size: usize, s: *const u8, n: usize) -> i32 {
    if d.is_null() || size == 0 {
        return invalid(EINVAL);
    }
    // SAFETY: the title's buffer of `size`.
    let at = unsafe { libc::strnlen(d as *const _, size) };
    // SAFETY: as above.
    unsafe { copy_s(d, size, at, s, if n == TRUNCATE { usize::MAX - 1 } else { n }, n == TRUNCATE) }
}

pub unsafe extern "win64" fn wcscpy_s(d: *mut u16, size: usize, s: *const u16) -> i32 {
    // SAFETY: the title's buffers.
    unsafe { copy_s(d, size, 0, s, usize::MAX - 1, false) }
}

pub unsafe extern "win64" fn wcsncpy_s(d: *mut u16, size: usize, s: *const u16, n: usize) -> i32 {
    if n == 0 && d.is_null() && size == 0 {
        return 0;
    }
    // SAFETY: the title's buffers.
    unsafe { copy_s(d, size, 0, s, if n == TRUNCATE { usize::MAX - 1 } else { n }, n == TRUNCATE) }
}

unsafe fn wcsnlen_raw(d: *const u16, max: usize) -> usize {
    let mut i = 0;
    // SAFETY: the title's buffer of `max`.
    while i < max && unsafe { *d.add(i) } != 0 {
        i += 1;
    }
    i
}

pub unsafe extern "win64" fn wcscat_s(d: *mut u16, size: usize, s: *const u16) -> i32 {
    if d.is_null() || size == 0 {
        return invalid(EINVAL);
    }
    // SAFETY: the title's buffer.
    unsafe { copy_s(d, size, wcsnlen_raw(d, size), s, usize::MAX - 1, false) }
}

pub unsafe extern "win64" fn wcsncat_s(d: *mut u16, size: usize, s: *const u16, n: usize) -> i32 {
    if d.is_null() || size == 0 {
        return invalid(EINVAL);
    }
    // SAFETY: the title's buffer.
    unsafe { copy_s(d, size, wcsnlen_raw(d, size), s, if n == TRUNCATE { usize::MAX - 1 } else { n }, n == TRUNCATE) }
}

thread_local! {
    static STRERROR: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn error_text(e: i32) -> String {
    match e {
        0 => "No error".into(),
        12 => "Not enough space".into(),
        36 => "Resource deadlock avoided".into(),
        38 => "Filename too long".into(),
        39 => "No locks available".into(),
        40 => "Function not implemented".into(),
        41 => "Directory not empty".into(),
        42 => "Illegal byte sequence".into(),
        80 => "String was truncated".into(),
        1..=34 => {
            // SAFETY: glibc's static message for a small errno.
            unsafe { std::ffi::CStr::from_ptr(libc::strerror(e)) }.to_string_lossy().into_owned()
        }
        _ => "Unknown error".into(),
    }
}

pub extern "win64" fn strerror(e: i32) -> *const u8 {
    STRERROR.with(|b| {
        let mut b = b.borrow_mut();
        b.clear();
        b.extend_from_slice(error_text(e).as_bytes());
        b.push(0);
        b.as_ptr()
    })
}

pub unsafe extern "win64" fn strerror_s(buf: *mut u8, size: usize, e: i32) -> i32 {
    let t = std::ffi::CString::new(error_text(e)).unwrap_or_default();
    // SAFETY: the title's buffer.
    unsafe { copy_s(buf, size, 0, t.as_ptr() as *const u8, usize::MAX - 1, true) };
    0
}

// --- Wide strings ----------------------------------------------------------------

pub unsafe extern "win64" fn wcslen(s: *const u16) -> usize {
    // SAFETY: the title's string.
    unsafe { wlen(s) }
}

pub unsafe extern "win64" fn wcsnlen(s: *const u16, n: usize) -> usize {
    // SAFETY: the title's string.
    unsafe { wcsnlen_raw(s, n) }
}

unsafe fn wcmp(a: *const u16, b: *const u16, n: usize, fold: bool) -> i32 {
    for i in 0..n {
        // SAFETY: the title's strings, up to their NUL.
        let (mut x, mut y) = unsafe { (*a.add(i), *b.add(i)) };
        if fold {
            x = fold_case(x);
            y = fold_case(y);
        }
        if x != y {
            return if x < y { -1 } else { 1 };
        }
        if x == 0 {
            return 0;
        }
    }
    0
}

fn fold_case(c: u16) -> u16 {
    if c < 0x80 {
        (c as u8).to_ascii_lowercase() as u16
    } else {
        char::from_u32(c as u32).and_then(|ch| ch.to_lowercase().next()).map_or(c, |l| if (l as u32) < 0x10000 { l as u16 } else { c })
    }
}

pub unsafe extern "win64" fn wcscmp(a: *const u16, b: *const u16) -> i32 {
    // SAFETY: the title's strings.
    unsafe { wcmp(a, b, usize::MAX, false) }
}

pub unsafe extern "win64" fn wcsncmp(a: *const u16, b: *const u16, n: usize) -> i32 {
    // SAFETY: the title's strings.
    unsafe { wcmp(a, b, n, false) }
}

pub unsafe extern "win64" fn _wcsicmp(a: *const u16, b: *const u16) -> i32 {
    // SAFETY: the title's strings.
    unsafe { wcmp(a, b, usize::MAX, true) }
}

pub unsafe extern "win64" fn _wcsnicmp(a: *const u16, b: *const u16, n: usize) -> i32 {
    // SAFETY: the title's strings.
    unsafe { wcmp(a, b, n, true) }
}

pub unsafe extern "win64" fn wcscoll(a: *const u16, b: *const u16) -> i32 {
    // SAFETY: the title's strings ("C" collation is ordinal).
    unsafe { wcmp(a, b, usize::MAX, false) }
}

pub unsafe extern "win64" fn _wcsicoll(a: *const u16, b: *const u16) -> i32 {
    // SAFETY: the title's strings.
    unsafe { wcmp(a, b, usize::MAX, true) }
}

pub unsafe extern "win64" fn wcsncpy(d: *mut u16, s: *const u16, n: usize) -> *mut u16 {
    let mut i = 0;
    // SAFETY: the title's buffers.
    unsafe {
        while i < n && *s.add(i) != 0 {
            *d.add(i) = *s.add(i);
            i += 1;
        }
        while i < n {
            *d.add(i) = 0;
            i += 1;
        }
    }
    d
}

pub unsafe extern "win64" fn wcscpy(d: *mut u16, s: *const u16) -> *mut u16 {
    // SAFETY: the title's buffers.
    unsafe {
        let n = wlen(s);
        std::ptr::copy(s, d, n + 1);
    }
    d
}

pub unsafe extern "win64" fn wcscat(d: *mut u16, s: *const u16) -> *mut u16 {
    // SAFETY: the title's buffers.
    unsafe {
        let at = wlen(d);
        let n = wlen(s);
        std::ptr::copy(s, d.add(at), n + 1);
    }
    d
}

pub unsafe extern "win64" fn wcschr(s: *const u16, c: u16) -> *const u16 {
    let mut p = s;
    loop {
        // SAFETY: the title's string, up to its NUL.
        let x = unsafe { *p };
        if x == c {
            return p;
        }
        if x == 0 {
            return std::ptr::null();
        }
        // SAFETY: as above.
        p = unsafe { p.add(1) };
    }
}

pub unsafe extern "win64" fn wcsrchr(s: *const u16, c: u16) -> *const u16 {
    // SAFETY: the title's string.
    let u = unsafe { std::slice::from_raw_parts(s, wlen(s) + 1) };
    u.iter().rposition(|&x| x == c).map_or(std::ptr::null(), |i| u[i..].as_ptr())
}

pub unsafe extern "win64" fn wcsstr(s: *const u16, n: *const u16) -> *const u16 {
    // SAFETY: the title's strings.
    let (h, nd) = unsafe { (units(s), units(n)) };
    if nd.is_empty() {
        return s;
    }
    h.windows(nd.len()).position(|w| w == nd).map_or(std::ptr::null(), |i| h[i..].as_ptr())
}

pub unsafe extern "win64" fn wcstok_s(s: *mut u16, delim: *const u16, ctx: *mut *mut u16) -> *mut u16 {
    if ctx.is_null() || delim.is_null() {
        invalid(EINVAL);
        return std::ptr::null_mut();
    }
    // SAFETY: the title's strings and context.
    unsafe {
        let d = units(delim);
        let mut p = if s.is_null() { *ctx } else { s };
        if p.is_null() {
            return std::ptr::null_mut();
        }
        while *p != 0 && d.contains(&*p) {
            p = p.add(1);
        }
        if *p == 0 {
            *ctx = p;
            return std::ptr::null_mut();
        }
        let tok = p;
        while *p != 0 && !d.contains(&*p) {
            p = p.add(1);
        }
        if *p != 0 {
            *p = 0;
            p = p.add(1);
        }
        *ctx = p;
        tok
    }
}

pub unsafe extern "win64" fn wcstok(s: *mut u16, delim: *const u16, ctx: *mut *mut u16) -> *mut u16 {
    if ctx.is_null() {
        return WCSTOK.with(|c| {
            let mut x = c.get();
            // SAFETY: as `wcstok_s`, with our per-thread context.
            let r = unsafe { wcstok_s(s, delim, &mut x) };
            c.set(x);
            r
        });
    }
    // SAFETY: as above.
    unsafe { wcstok_s(s, delim, ctx) }
}

pub unsafe extern "win64" fn _wcsdup(s: *const u16) -> *mut u16 {
    if s.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: the title's string.
    let n = unsafe { wlen(s) } + 1;
    let p = crate::rt::malloc(n * 2) as *mut u16;
    if !p.is_null() {
        // SAFETY: a fresh block of `n` units.
        unsafe { std::ptr::copy_nonoverlapping(s, p, n) };
    }
    p
}

pub unsafe extern "win64" fn wcspbrk(s: *const u16, set: *const u16) -> *const u16 {
    // SAFETY: the title's strings.
    let (h, st) = unsafe { (units(s), units(set)) };
    h.iter().position(|c| st.contains(c)).map_or(std::ptr::null(), |i| h[i..].as_ptr())
}

pub unsafe extern "win64" fn wcsspn(s: *const u16, set: *const u16) -> usize {
    // SAFETY: the title's strings.
    let (h, st) = unsafe { (units(s), units(set)) };
    h.iter().take_while(|c| st.contains(c)).count()
}

pub unsafe extern "win64" fn wcscspn(s: *const u16, set: *const u16) -> usize {
    // SAFETY: the title's strings.
    let (h, st) = unsafe { (units(s), units(set)) };
    h.iter().take_while(|c| !st.contains(c)).count()
}

// --- Character classes ------------------------------------------------------------

/// MSVC's ctype bits.
pub const UPPER: u16 = 0x1;
pub const LOWER: u16 = 0x2;
pub const DIGIT: u16 = 0x4;
pub const SPACE: u16 = 0x8;
pub const PUNCT: u16 = 0x10;
pub const CONTROL: u16 = 0x20;
pub const BLANK: u16 = 0x40;
pub const HEX: u16 = 0x80;
pub const ALPHA: u16 = 0x100;

const fn class(c: u8) -> u16 {
    let mut v = 0;
    if c.is_ascii_uppercase() {
        v |= UPPER | ALPHA;
    }
    if c.is_ascii_lowercase() {
        v |= LOWER | ALPHA;
    }
    if c.is_ascii_digit() {
        v |= DIGIT;
    }
    if c.is_ascii_hexdigit() {
        v |= HEX;
    }
    if matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r') {
        v |= SPACE;
    }
    if c == b' ' || c == b'\t' {
        v |= BLANK;
    }
    if c < 0x20 || c == 0x7f {
        v |= CONTROL;
    }
    if c.is_ascii_punctuation() {
        v |= PUNCT;
    }
    v
}

/// `_pctype`: index -1 (EOF) to 255.
static CTYPE: [u16; 257] = {
    let mut t = [0u16; 257];
    let mut i = 0;
    while i < 128 {
        t[i + 1] = class(i as u8);
        i += 1;
    }
    t
};

pub extern "win64" fn __pctype_func() -> *const u16 {
    CTYPE[1..].as_ptr()
}

pub extern "win64" fn _pctype() -> *const u16 {
    __pctype_func()
}

pub fn ctype(c: i32) -> u16 {
    if (-1..=255).contains(&c) { CTYPE[(c + 1) as usize] } else { 0 }
}

pub extern "win64" fn _isctype(c: i32, mask: i32) -> i32 {
    (ctype(c) & mask as u16) as i32
}

pub extern "win64" fn isalpha(c: i32) -> i32 {
    (ctype(c) & ALPHA) as i32
}

pub extern "win64" fn isupper(c: i32) -> i32 {
    (ctype(c) & UPPER) as i32
}

pub extern "win64" fn islower(c: i32) -> i32 {
    (ctype(c) & LOWER) as i32
}

pub extern "win64" fn isdigit(c: i32) -> i32 {
    (ctype(c) & DIGIT) as i32
}

pub extern "win64" fn isxdigit(c: i32) -> i32 {
    (ctype(c) & HEX) as i32
}

pub extern "win64" fn isspace(c: i32) -> i32 {
    (ctype(c) & SPACE) as i32
}

pub extern "win64" fn ispunct(c: i32) -> i32 {
    (ctype(c) & PUNCT) as i32
}

pub extern "win64" fn isalnum(c: i32) -> i32 {
    (ctype(c) & (ALPHA | DIGIT)) as i32
}

pub extern "win64" fn isprint(c: i32) -> i32 {
    i32::from((0x20..0x7f).contains(&c))
}

pub extern "win64" fn isgraph(c: i32) -> i32 {
    i32::from((0x21..0x7f).contains(&c))
}

pub extern "win64" fn iscntrl(c: i32) -> i32 {
    (ctype(c) & CONTROL) as i32
}

pub extern "win64" fn isblank(c: i32) -> i32 {
    (ctype(c) & BLANK) as i32
}

pub extern "win64" fn tolower(c: i32) -> i32 {
    if (b'A' as i32..=b'Z' as i32).contains(&c) { c + 32 } else { c }
}

pub extern "win64" fn toupper(c: i32) -> i32 {
    if (b'a' as i32..=b'z' as i32).contains(&c) { c - 32 } else { c }
}

pub extern "win64" fn _tolower(c: i32) -> i32 {
    c + 32
}

pub extern "win64" fn _toupper(c: i32) -> i32 {
    c - 32
}

fn wclass(c: u16) -> u16 {
    if c < 0x80 { class(c as u8) } else { xl_nt::k32::strings::ctype1(c) }
}

pub extern "win64" fn iswalpha(c: u16) -> i32 {
    (wclass(c) & ALPHA) as i32
}

pub extern "win64" fn iswdigit(c: u16) -> i32 {
    (wclass(c) & DIGIT) as i32
}

pub extern "win64" fn iswxdigit(c: u16) -> i32 {
    (wclass(c) & HEX) as i32
}

pub extern "win64" fn iswspace(c: u16) -> i32 {
    (wclass(c) & SPACE) as i32
}

pub extern "win64" fn iswalnum(c: u16) -> i32 {
    (wclass(c) & (ALPHA | DIGIT)) as i32
}

pub extern "win64" fn iswupper(c: u16) -> i32 {
    (wclass(c) & UPPER) as i32
}

pub extern "win64" fn iswlower(c: u16) -> i32 {
    (wclass(c) & LOWER) as i32
}

pub extern "win64" fn iswpunct(c: u16) -> i32 {
    (wclass(c) & PUNCT) as i32
}

pub extern "win64" fn iswctype(c: u16, mask: u16) -> i32 {
    (wclass(c) & mask) as i32
}

pub extern "win64" fn towlower(c: u16) -> u16 {
    char::from_u32(c as u32).and_then(|ch| ch.to_lowercase().next()).filter(|l| (*l as u32) < 0x10000).map_or(c, |l| l as u16)
}

pub extern "win64" fn towupper(c: u16) -> u16 {
    char::from_u32(c as u32).and_then(|ch| ch.to_uppercase().next()).filter(|l| (*l as u32) < 0x10000).map_or(c, |l| l as u16)
}

pub extern "win64" fn btowc(c: i32) -> u16 {
    if !(0..=255).contains(&c) || (locale::utf8() && c >= 0x80) {
        return 0xFFFF;
    }
    c as u16
}

pub extern "win64" fn wctob(c: u16) -> i32 {
    if c < 0x80 || (!locale::utf8() && c < 0x100) { c as i32 } else { -1 }
}

// --- Numbers ---------------------------------------------------------------------

/// Parses an integer the way `strtoull` does from `at(i)` (NUL ends):
/// `(negative, magnitude, overflowed u64, end index)`; end is 0 when no
/// digits were found.
pub fn parse_int(at: impl Fn(usize) -> u32, mut base: u32) -> (bool, u64, bool, usize) {
    let mut i = 0;
    while matches!(at(i), 0x20 | 0x09..=0x0d) {
        i += 1;
    }
    let mut neg = false;
    if at(i) == '-' as u32 || at(i) == '+' as u32 {
        neg = at(i) == '-' as u32;
        i += 1;
    }
    let hex_prefix = at(i) == '0' as u32 && (at(i + 1) | 0x20) == 'x' as u32 && digit(at(i + 2)).is_some_and(|d| d < 16);
    if (base == 0 || base == 16) && hex_prefix {
        base = 16;
        i += 2;
    } else if base == 0 {
        base = if at(i) == '0' as u32 { 8 } else { 10 };
    }
    if !(2..=36).contains(&base) {
        return (false, 0, false, 0);
    }
    let start = i;
    let (mut v, mut over) = (0u64, false);
    while let Some(d) = digit(at(i)).filter(|&d| d < base) {
        match v.checked_mul(base as u64).and_then(|x| x.checked_add(d as u64)) {
            Some(x) => v = x,
            None => over = true,
        }
        i += 1;
    }
    if i == start {
        // "0x" with nothing after it parsed the "0".
        return if hex_prefix { (false, 0, false, start - 1) } else { (false, 0, false, 0) };
    }
    (neg, v, over, i)
}

fn digit(c: u32) -> Option<u32> {
    match c {
        0x30..=0x39 => Some(c - 0x30),
        0x41..=0x5a => Some(c - 0x41 + 10),
        0x61..=0x7a => Some(c - 0x61 + 10),
        _ => None,
    }
}

/// A signed conversion clamped to `bits`.
fn to_signed(r: (bool, u64, bool, usize), bits: u32) -> i64 {
    let (neg, v, over, _) = r;
    let max = (1u64 << (bits - 1)) - 1;
    if neg {
        if over || v > max + 1 {
            set_errno(ERANGE);
            return -(max as i64) - 1;
        }
        (v as i64).wrapping_neg()
    } else {
        if over || v > max {
            set_errno(ERANGE);
            return max as i64;
        }
        v as i64
    }
}

/// An unsigned conversion of `bits` (negation wraps, as in C).
fn to_unsigned(r: (bool, u64, bool, usize), bits: u32) -> u64 {
    let (neg, v, over, _) = r;
    let max = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    if over || v > max {
        set_errno(ERANGE);
        return max;
    }
    if neg { v.wrapping_neg() & max } else { v }
}

unsafe fn narrow_at(s: *const u8) -> impl Fn(usize) -> u32 {
    // SAFETY: the caller's NUL-terminated string; parsing stops at NUL.
    move |i| unsafe { *s.add(i) as u32 }
}

unsafe fn wide_at(s: *const u16) -> impl Fn(usize) -> u32 {
    // SAFETY: as above.
    move |i| unsafe { *s.add(i) as u32 }
}

unsafe fn set_end<T>(end: *mut *const T, s: *const T, n: usize) {
    if !end.is_null() {
        // SAFETY: the caller's out parameter.
        unsafe { *end = s.add(n) };
    }
}

macro_rules! strto {
    ($name:ident, $ch:ty, $at:ident, $ret:ty, $conv:ident, $bits:expr) => {
        pub unsafe extern "win64" fn $name(s: *const $ch, end: *mut *const $ch, base: i32) -> $ret {
            if s.is_null() || base < 0 || base == 1 || base > 36 {
                invalid(EINVAL);
                return 0;
            }
            // SAFETY: the title's string.
            let r = parse_int(unsafe { $at(s) }, base as u32);
            // SAFETY: the caller's out parameter.
            unsafe { set_end(end, s, r.3) };
            $conv(r, $bits) as $ret
        }
    };
}

strto!(strtol, u8, narrow_at, i32, to_signed, 32);
strto!(strtoll, u8, narrow_at, i64, to_signed, 64);
strto!(_strtoi64, u8, narrow_at, i64, to_signed, 64);
strto!(strtoul, u8, narrow_at, u32, to_unsigned, 32);
strto!(strtoull, u8, narrow_at, u64, to_unsigned, 64);
strto!(_strtoui64, u8, narrow_at, u64, to_unsigned, 64);
strto!(wcstol, u16, wide_at, i32, to_signed, 32);
strto!(wcstoll, u16, wide_at, i64, to_signed, 64);
strto!(wcstoul, u16, wide_at, u32, to_unsigned, 32);
strto!(wcstoull, u16, wide_at, u64, to_unsigned, 64);
strto!(_wcstoi64, u16, wide_at, i64, to_signed, 64);
strto!(_wcstoui64, u16, wide_at, u64, to_unsigned, 64);

pub unsafe extern "win64" fn atoi(s: *const u8) -> i32 {
    // SAFETY: the title's string.
    to_signed(parse_int(unsafe { narrow_at(s) }, 10), 32) as i32
}

pub unsafe extern "win64" fn atol(s: *const u8) -> i32 {
    // SAFETY: as above.
    unsafe { atoi(s) }
}

pub unsafe extern "win64" fn atoll(s: *const u8) -> i64 {
    // SAFETY: the title's string.
    to_signed(parse_int(unsafe { narrow_at(s) }, 10), 64)
}

pub unsafe extern "win64" fn _atoi64(s: *const u8) -> i64 {
    // SAFETY: as above.
    unsafe { atoll(s) }
}

pub unsafe extern "win64" fn _wtoi(s: *const u16) -> i32 {
    // SAFETY: the title's string.
    to_signed(parse_int(unsafe { wide_at(s) }, 10), 32) as i32
}

pub unsafe extern "win64" fn _wtol(s: *const u16) -> i32 {
    // SAFETY: as above.
    unsafe { _wtoi(s) }
}

pub unsafe extern "win64" fn _wtoi64(s: *const u16) -> i64 {
    // SAFETY: the title's string.
    to_signed(parse_int(unsafe { wide_at(s) }, 10), 64)
}

/// `strtod` on a narrow string with glibc's parser ("C" locale, the same
/// grammar as MSVC's: hex floats, inf, nan).
pub fn parse_double(b: &[u8]) -> (f64, usize) {
    let c = std::ffi::CString::new(b.iter().copied().take_while(|&x| x != 0).collect::<Vec<u8>>()).unwrap_or_default();
    let mut end: *mut libc::c_char = std::ptr::null_mut();
    // SAFETY: our own C string; glibc's errno is our thread's.
    unsafe {
        *libc::__errno_location() = 0;
        let v = libc::strtod(c.as_ptr(), &mut end);
        if *libc::__errno_location() == libc::ERANGE {
            set_errno(ERANGE);
        }
        (v, end.offset_from(c.as_ptr()) as usize)
    }
}

pub unsafe extern "win64" fn strtod(s: *const u8, end: *mut *const u8) -> f64 {
    // SAFETY: the title's string.
    let (v, n) = parse_double(unsafe { bytes(s) });
    // SAFETY: the caller's out parameter.
    unsafe { set_end(end, s, n) };
    v
}

pub unsafe extern "win64" fn strtof(s: *const u8, end: *mut *const u8) -> f32 {
    // SAFETY: the title's string.
    let b = unsafe { bytes(s) };
    let c = std::ffi::CString::new(b.to_vec()).unwrap_or_default();
    let mut e: *mut libc::c_char = std::ptr::null_mut();
    // SAFETY: our own C string.
    unsafe {
        *libc::__errno_location() = 0;
        let v = libc::strtof(c.as_ptr(), &mut e);
        if *libc::__errno_location() == libc::ERANGE {
            set_errno(ERANGE);
        }
        set_end(end, s, e.offset_from(c.as_ptr()) as usize);
        v
    }
}

pub unsafe extern "win64" fn atof(s: *const u8) -> f64 {
    // SAFETY: the title's string.
    parse_double(unsafe { bytes(s) }).0
}

fn wide_to_ascii(w: &[u16]) -> Vec<u8> {
    w.iter().map(|&c| if c < 0x80 { c as u8 } else { 0xff }).collect()
}

pub unsafe extern "win64" fn wcstod(s: *const u16, end: *mut *const u16) -> f64 {
    // SAFETY: the title's string.
    let (v, n) = parse_double(&wide_to_ascii(unsafe { units(s) }));
    // SAFETY: the caller's out parameter.
    unsafe { set_end(end, s, n) };
    v
}

pub unsafe extern "win64" fn wcstof(s: *const u16, end: *mut *const u16) -> f32 {
    // SAFETY: as above.
    unsafe { wcstod(s, end) as f32 }
}

pub unsafe extern "win64" fn _wtof(s: *const u16) -> f64 {
    // SAFETY: the title's string.
    unsafe { wcstod(s, std::ptr::null_mut()) }
}

fn itoa_digits(v: u64, neg: bool, radix: u32) -> Vec<u8> {
    let mut d = Vec::new();
    let mut x = v;
    loop {
        let r = (x % radix as u64) as u8;
        d.push(if r < 10 { b'0' + r } else { b'a' + r - 10 });
        x /= radix as u64;
        if x == 0 {
            break;
        }
    }
    if neg {
        d.push(b'-');
    }
    d.reverse();
    d
}

/// Negative values have a sign in base 10 only (as MSVC's `_itoa`).
fn int_text(v: i64, bits: u32, radix: u32) -> Vec<u8> {
    if radix == 10 && v < 0 {
        itoa_digits(v.unsigned_abs(), true, radix)
    } else {
        let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        itoa_digits(v as u64 & mask, false, radix)
    }
}

pub unsafe extern "win64" fn _itoa(v: i32, buf: *mut u8, radix: i32) -> *mut u8 {
    let t = int_text(v as i64, 32, radix.clamp(2, 36) as u32);
    // SAFETY: the title's buffer (big enough, as `_itoa` assumes).
    unsafe {
        std::ptr::copy_nonoverlapping(t.as_ptr(), buf, t.len());
        *buf.add(t.len()) = 0;
    }
    buf
}

pub unsafe extern "win64" fn _i64toa(v: i64, buf: *mut u8, radix: i32) -> *mut u8 {
    let t = int_text(v, 64, radix.clamp(2, 36) as u32);
    // SAFETY: as above.
    unsafe {
        std::ptr::copy_nonoverlapping(t.as_ptr(), buf, t.len());
        *buf.add(t.len()) = 0;
    }
    buf
}

unsafe fn put_digits_s<T: From<u8> + Copy>(t: &[u8], buf: *mut T, size: usize) -> i32 {
    if buf.is_null() || size == 0 {
        return invalid(EINVAL);
    }
    if t.len() + 1 > size {
        // SAFETY: inside `size`.
        unsafe { *buf = T::from(0) };
        return invalid(ERANGE);
    }
    // SAFETY: fits.
    unsafe {
        for (i, &c) in t.iter().enumerate() {
            *buf.add(i) = T::from(c);
        }
        *buf.add(t.len()) = T::from(0);
    }
    0
}

pub unsafe extern "win64" fn _itoa_s(v: i32, buf: *mut u8, size: usize, radix: i32) -> i32 {
    if !(2..=36).contains(&radix) {
        return invalid(EINVAL);
    }
    // SAFETY: the title's buffer of `size`.
    unsafe { put_digits_s(&int_text(v as i64, 32, radix as u32), buf, size) }
}

pub unsafe extern "win64" fn _itow_s(v: i32, buf: *mut u16, size: usize, radix: i32) -> i32 {
    if !(2..=36).contains(&radix) {
        return invalid(EINVAL);
    }
    // SAFETY: the title's buffer of `size`.
    unsafe { put_digits_s(&int_text(v as i64, 32, radix as u32), buf, size) }
}

pub unsafe extern "win64" fn _i64toa_s(v: i64, buf: *mut u8, size: usize, radix: i32) -> i32 {
    if !(2..=36).contains(&radix) {
        return invalid(EINVAL);
    }
    // SAFETY: the title's buffer of `size`.
    unsafe { put_digits_s(&int_text(v, 64, radix as u32), buf, size) }
}

pub unsafe extern "win64" fn _ui64toa_s(v: u64, buf: *mut u8, size: usize, radix: i32) -> i32 {
    if !(2..=36).contains(&radix) {
        return invalid(EINVAL);
    }
    // SAFETY: the title's buffer of `size`.
    unsafe { put_digits_s(&itoa_digits(v, false, radix as u32), buf, size) }
}

// --- Multibyte ---------------------------------------------------------------------

/// `wcstombs`: the bytes written (or needed) without the NUL, or -1.
pub unsafe extern "win64" fn wcstombs(dst: *mut u8, src: *const u16, n: usize) -> usize {
    // SAFETY: the title's string.
    let Some(b) = locale::narrow(unsafe { units(src) }) else {
        set_errno(EILSEQ);
        return usize::MAX;
    };
    if dst.is_null() {
        return b.len();
    }
    let k = b.len().min(n);
    // SAFETY: the title's buffer of `n` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), dst, k);
        if k < n {
            *dst.add(k) = 0;
        }
    }
    k
}

pub unsafe extern "win64" fn wcstombs_s(ret: *mut usize, dst: *mut u8, size: usize, src: *const u16, count: usize) -> i32 {
    if src.is_null() || (dst.is_null() && size != 0) {
        return invalid(EINVAL);
    }
    // SAFETY: the title's string.
    let w = unsafe { units(src) };
    let w = if count == TRUNCATE { w } else { &w[..w.len().min(count)] };
    let Some(b) = locale::narrow(w) else {
        if !dst.is_null() {
            // SAFETY: size > 0.
            unsafe { *dst = 0 };
        }
        set_errno(EILSEQ);
        return EILSEQ;
    };
    if dst.is_null() {
        if !ret.is_null() {
            // SAFETY: out parameter.
            unsafe { *ret = b.len() + 1 };
        }
        return 0;
    }
    let (k, e) = if b.len() < size {
        (b.len(), 0)
    } else if count == TRUNCATE {
        (size - 1, STRUNCATE)
    } else {
        // SAFETY: size > 0.
        unsafe { *dst = 0 };
        return invalid(ERANGE);
    };
    // SAFETY: k < size.
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), dst, k);
        *dst.add(k) = 0;
        if !ret.is_null() {
            *ret = k + 1;
        }
    }
    e
}

pub unsafe extern "win64" fn mbstowcs(dst: *mut u16, src: *const u8, n: usize) -> usize {
    // SAFETY: the title's string.
    let w = locale::widen(unsafe { bytes(src) });
    if dst.is_null() {
        return w.len();
    }
    let k = w.len().min(n);
    // SAFETY: the title's buffer of `n` units.
    unsafe {
        std::ptr::copy_nonoverlapping(w.as_ptr(), dst, k);
        if k < n {
            *dst.add(k) = 0;
        }
    }
    k
}

pub unsafe extern "win64" fn mbstowcs_s(ret: *mut usize, dst: *mut u16, size: usize, src: *const u8, count: usize) -> i32 {
    if src.is_null() {
        return invalid(EINVAL);
    }
    // SAFETY: the title's string.
    let b = unsafe { bytes(src) };
    let b = if count == TRUNCATE { b } else { &b[..b.len().min(count)] };
    let w = locale::widen(b);
    if dst.is_null() {
        if !ret.is_null() {
            // SAFETY: out parameter.
            unsafe { *ret = w.len() + 1 };
        }
        return 0;
    }
    if w.len() >= size && count != TRUNCATE {
        if size > 0 {
            // SAFETY: size > 0.
            unsafe { *dst = 0 };
        }
        return invalid(ERANGE);
    }
    let k = w.len().min(size.saturating_sub(1));
    // SAFETY: k < size.
    unsafe {
        std::ptr::copy_nonoverlapping(w.as_ptr(), dst, k);
        *dst.add(k) = 0;
        if !ret.is_null() {
            *ret = k + 1;
        }
    }
    if k < w.len() { STRUNCATE } else { 0 }
}

// --- Sorting and searching ------------------------------------------------------------

type Cmp = extern "win64" fn(usize, usize) -> i32;
type CmpS = extern "win64" fn(usize, usize, usize) -> i32;

/// A stable merge sort of element indices with the title's comparison
/// (which need not be a total order: this never panics on it).
fn sort_indices(n: usize, less_eq: &mut dyn FnMut(usize, usize) -> bool) -> Vec<usize> {
    let mut a: Vec<usize> = (0..n).collect();
    let mut b = a.clone();
    let mut w = 1;
    while w < n {
        let mut i = 0;
        while i < n {
            let (mid, end) = ((i + w).min(n), (i + 2 * w).min(n));
            let (mut l, mut r, mut k) = (i, mid, i);
            while l < mid && r < end {
                if less_eq(a[l], a[r]) {
                    b[k] = a[l];
                    l += 1;
                } else {
                    b[k] = a[r];
                    r += 1;
                }
                k += 1;
            }
            b[k..k + mid - l].copy_from_slice(&a[l..mid]);
            k += mid - l;
            b[k..k + end - r].copy_from_slice(&a[r..end]);
            i = end;
        }
        std::mem::swap(&mut a, &mut b);
        w *= 2;
    }
    a
}

unsafe fn permute(base: usize, n: usize, width: usize, order: &[usize]) {
    let mut tmp = vec![0u8; n * width];
    for (k, &i) in order.iter().enumerate() {
        // SAFETY: elements of the title's array.
        unsafe { std::ptr::copy_nonoverlapping((base + i * width) as *const u8, tmp.as_mut_ptr().add(k * width), width) };
    }
    // SAFETY: back into the title's array.
    unsafe { std::ptr::copy_nonoverlapping(tmp.as_ptr(), base as *mut u8, n * width) };
}

pub unsafe extern "win64" fn qsort(base: usize, n: usize, width: usize, cmp: Cmp) {
    if n < 2 || width == 0 {
        return;
    }
    let order = sort_indices(n, &mut |i, j| cmp(base + i * width, base + j * width) <= 0);
    // SAFETY: the title's array.
    unsafe { permute(base, n, width, &order) };
}

pub unsafe extern "win64" fn qsort_s(base: usize, n: usize, width: usize, cmp: CmpS, ctx: usize) {
    if n < 2 || width == 0 {
        return;
    }
    let order = sort_indices(n, &mut |i, j| cmp(ctx, base + i * width, base + j * width) <= 0);
    // SAFETY: the title's array.
    unsafe { permute(base, n, width, &order) };
}

pub unsafe extern "win64" fn bsearch(key: usize, base: usize, n: usize, width: usize, cmp: Cmp) -> usize {
    let (mut lo, mut hi) = (0usize, n);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let p = base + mid * width;
        match cmp(key, p) {
            0 => return p,
            c if c < 0 => hi = mid,
            _ => lo = mid + 1,
        }
    }
    0
}

pub unsafe extern "win64" fn bsearch_s(key: usize, base: usize, n: usize, width: usize, cmp: CmpS, ctx: usize) -> usize {
    let (mut lo, mut hi) = (0usize, n);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let p = base + mid * width;
        match cmp(ctx, key, p) {
            0 => return p,
            c if c < 0 => hi = mid,
            _ => lo = mid + 1,
        }
    }
    0
}

// --- Random numbers ------------------------------------------------------------

thread_local! {
    static SEED: Cell<u32> = const { Cell::new(1) };
}

pub extern "win64" fn srand(s: u32) {
    SEED.with(|c| c.set(s));
}

/// MSVC's generator, so a seeded sequence is the title's own.
pub extern "win64" fn rand() -> i32 {
    SEED.with(|c| {
        let s = c.get().wrapping_mul(214_013).wrapping_add(2_531_011);
        c.set(s);
        ((s >> 16) & 0x7fff) as i32
    })
}

pub unsafe extern "win64" fn rand_s(out: *mut u32) -> i32 {
    if out.is_null() {
        return invalid(EINVAL);
    }
    let mut v = 0u32;
    // SAFETY: getrandom(2) into our u32.
    unsafe { libc::getrandom(&mut v as *mut u32 as *mut _, 4, 0) };
    // SAFETY: out parameter.
    unsafe { *out = v };
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn n(s: &str) -> std::ffi::CString {
        std::ffi::CString::new(s).unwrap()
    }

    #[test]
    fn integer_conversions_follow_msvc() {
        // SAFETY: our strings.
        unsafe {
            assert_eq!(strtol(n("  -42xyz").as_ptr() as _, std::ptr::null_mut(), 10), -42);
            assert_eq!(strtol(n("99999999999").as_ptr() as _, std::ptr::null_mut(), 10), i32::MAX);
            assert_eq!(strtoul(n("-1").as_ptr() as _, std::ptr::null_mut(), 10), u32::MAX);
            assert_eq!(strtoull(n("0x1F").as_ptr() as _, std::ptr::null_mut(), 0), 31);
            assert_eq!(strtol(n("017").as_ptr() as _, std::ptr::null_mut(), 0), 15);
            let s = n("0xz");
            let mut end = std::ptr::null();
            assert_eq!(strtol(s.as_ptr() as _, &mut end, 16), 0);
            assert_eq!(end.offset_from(s.as_ptr() as *const u8), 1);
            let s = n("abc");
            assert_eq!(strtol(s.as_ptr() as _, &mut end, 10), 0);
            assert_eq!(end, s.as_ptr() as *const u8);
            assert_eq!(atoi(n(" +7").as_ptr() as _), 7);
            assert_eq!(_strtoi64(n("-9223372036854775808").as_ptr() as _, std::ptr::null_mut(), 10), i64::MIN);
            let mut b = [0u8; 40];
            _itoa(-255, b.as_mut_ptr(), 16);
            assert_eq!(&b[..8], b"ffffff01");
            _itoa(-255, b.as_mut_ptr(), 10);
            assert_eq!(&b[..5], b"-255\0");
        }
    }

    #[test]
    fn secure_copies() {
        let mut b = [0xAAu8; 8];
        // SAFETY: our buffers.
        unsafe {
            assert_eq!(strncpy_s(b.as_mut_ptr(), 8, n("hello world").as_ptr() as _, TRUNCATE), STRUNCATE);
            assert_eq!(&b, b"hello w\0");
            assert_eq!(strcpy_s(b.as_mut_ptr(), 8, n("abc").as_ptr() as _), 0);
            assert_eq!(strcat_s(b.as_mut_ptr(), 8, n("def").as_ptr() as _), 0);
            assert_eq!(&b[..7], b"abcdef\0");
        }
    }

    #[test]
    fn msvc_rand_sequence() {
        srand(1);
        assert_eq!([rand(), rand(), rand()], [41, 18467, 6334]);
    }

    #[test]
    fn sorting_is_stable_and_total() {
        let mut v: Vec<(u32, u32)> = (0..100).map(|i| ((i * 7919) % 13, i)).collect();
        extern "win64" fn by_key(a: usize, b: usize) -> i32 {
            // SAFETY: elements of the test's array.
            let (x, y) = unsafe { (*(a as *const (u32, u32)), *(b as *const (u32, u32))) };
            x.0 as i32 - y.0 as i32
        }
        // SAFETY: our array.
        unsafe { qsort(v.as_mut_ptr() as usize, v.len(), 8, by_key) };
        for w in v.windows(2) {
            assert!(w[0].0 < w[1].0 || (w[0].0 == w[1].0 && w[0].1 < w[1].1));
        }
        // A comparison that is not an order must not crash us.
        extern "win64" fn liar(_a: usize, _b: usize) -> i32 {
            1
        }
        // SAFETY: our array.
        unsafe { qsort(v.as_mut_ptr() as usize, v.len(), 8, liar) };
    }

    #[test]
    fn ctype_table() {
        assert_eq!(ctype(b'A' as i32), UPPER | ALPHA | HEX);
        assert_eq!(ctype(b' ' as i32), SPACE | BLANK);
        assert_eq!(ctype(b'\t' as i32), SPACE | BLANK | CONTROL);
        assert_eq!(ctype(-1), 0);
        assert_eq!(ctype(200), 0);
    }
}

// --- Memory (ucrtbase exports these as well as vcruntime) -----------------------------------

pub unsafe extern "win64" fn memset(d: *mut u8, c: i32, n: usize) -> *mut u8 {
    // SAFETY: the title's buffer.
    unsafe { std::ptr::write_bytes(d, c as u8, n) };
    d
}

pub unsafe extern "win64" fn memcpy(d: *mut u8, s: *const u8, n: usize) -> *mut u8 {
    // SAFETY: the title's buffers (overlap allowed, as MSVC's memcpy is memmove).
    unsafe { std::ptr::copy(s, d, n) };
    d
}

pub unsafe extern "win64" fn memmove(d: *mut u8, s: *const u8, n: usize) -> *mut u8 {
    // SAFETY: the title's buffers.
    unsafe { std::ptr::copy(s, d, n) };
    d
}

pub unsafe extern "win64" fn memcmp(a: *const u8, b: *const u8, n: usize) -> i32 {
    // SAFETY: the title's buffers.
    unsafe { libc::memcmp(a as *const _, b as *const _, n) }.signum()
}

pub unsafe extern "win64" fn memchr(s: *const u8, c: i32, n: usize) -> *const u8 {
    // SAFETY: the title's buffer.
    unsafe { libc::memchr(s as *const _, c, n) as *const u8 }
}

pub unsafe extern "win64" fn memcpy_s(d: *mut u8, size: usize, s: *const u8, n: usize) -> i32 {
    if n == 0 {
        return 0;
    }
    if d.is_null() {
        return invalid(EINVAL);
    }
    if s.is_null() || size < n {
        // SAFETY: the title's buffer of `size`.
        unsafe { std::ptr::write_bytes(d, 0, size) };
        return invalid(if s.is_null() { EINVAL } else { ERANGE });
    }
    // SAFETY: fits.
    unsafe { std::ptr::copy(s, d, n) };
    0
}

pub unsafe extern "win64" fn memmove_s(d: *mut u8, size: usize, s: *const u8, n: usize) -> i32 {
    if n == 0 {
        return 0;
    }
    if d.is_null() || s.is_null() {
        return invalid(EINVAL);
    }
    if size < n {
        return invalid(ERANGE);
    }
    // SAFETY: fits.
    unsafe { std::ptr::copy(s, d, n) };
    0
}

pub unsafe extern "win64" fn wmemcpy_s(d: *mut u16, size: usize, s: *const u16, n: usize) -> i32 {
    // SAFETY: as memcpy_s, in units.
    unsafe { memcpy_s(d as *mut u8, size * 2, s as *const u8, n * 2) }
}
