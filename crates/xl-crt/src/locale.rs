//! Locales: "C", plus UTF-8 when the title asks for it (`.UTF-8`). That is
//! all a console title gets on the console as well.

use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};
use std::sync::Mutex;

/// 0 in the "C" locale (bytes are code points), 65001 for UTF-8.
static CODEPAGE: AtomicU32 = AtomicU32::new(0);
static THREAD_LOCALE: AtomicI32 = AtomicI32::new(2);
static NAME: Mutex<Vec<u8>> = Mutex::new(Vec::new());

pub fn codepage() -> u32 {
    CODEPAGE.load(Ordering::Relaxed)
}

pub fn utf8() -> bool {
    codepage() == 65001
}

/// Narrow text in the current locale as UTF-16.
pub fn widen(b: &[u8]) -> Vec<u16> {
    if utf8() {
        String::from_utf8_lossy(b).encode_utf16().collect()
    } else {
        b.iter().map(|&c| c as u16).collect()
    }
}

/// UTF-16 as narrow text in the current locale; `None` if a character has
/// no narrow form (EILSEQ).
pub fn narrow(w: &[u16]) -> Option<Vec<u8>> {
    if utf8() {
        let mut out = Vec::new();
        for c in char::decode_utf16(w.iter().copied()) {
            let c = c.ok()?;
            let mut b = [0; 4];
            out.extend_from_slice(c.encode_utf8(&mut b).as_bytes());
        }
        Some(out)
    } else {
        w.iter().map(|&c| u8::try_from(c).ok()).collect()
    }
}

/// `setlocale`: the name is kept; only the code page changes behaviour.
pub unsafe extern "win64" fn setlocale(_category: i32, locale: *const u8) -> *const u8 {
    let mut name = NAME.lock().unwrap();
    if name.is_empty() {
        name.extend_from_slice(b"C\0");
    }
    if !locale.is_null() {
        // SAFETY: the title's string.
        let l = unsafe { std::ffi::CStr::from_ptr(locale as *const _) }.to_bytes().to_vec();
        let lower = String::from_utf8_lossy(&l).to_ascii_lowercase();
        let new: Vec<u8> = if l.is_empty() || lower == "c" || lower == "posix" {
            CODEPAGE.store(0, Ordering::Relaxed);
            b"C".to_vec()
        } else if lower.contains("utf-8") || lower.contains("utf8") {
            CODEPAGE.store(65001, Ordering::Relaxed);
            l
        } else {
            CODEPAGE.store(0, Ordering::Relaxed);
            l
        };
        name.clear();
        name.extend_from_slice(&new);
        name.push(0);
    }
    // Leaked on purpose: the title keeps the pointer.
    Box::leak(name.clone().into_boxed_slice()).as_ptr()
}

pub unsafe extern "win64" fn _wsetlocale(category: i32, locale: *const u16) -> *const u16 {
    let narrow_name = if locale.is_null() {
        None
    } else {
        // SAFETY: the title's string.
        let s = unsafe { xl_nt::k32::wstr(locale) };
        Some(std::ffi::CString::new(s).unwrap_or_default())
    };
    // SAFETY: our own string.
    let r = unsafe { setlocale(category, narrow_name.as_ref().map_or(std::ptr::null(), |c| c.as_ptr() as *const u8)) };
    // SAFETY: the name we just made.
    let s = unsafe { std::ffi::CStr::from_ptr(r as *const _) }.to_string_lossy().into_owned();
    Box::leak(xl_nt::k32::wide(&s).into_boxed_slice()).as_ptr()
}

#[repr(C)]
pub struct Lconv {
    narrow: [*const u8; 10],
    chars: [u8; 8],
    wide: [*const u16; 8],
}
// SAFETY: points at static strings only.
unsafe impl Sync for Lconv {}

static EMPTY_W: [u16; 1] = [0];
static DOT_W: [u16; 2] = ['.' as u16, 0];
static LCONV: Lconv = Lconv {
    narrow: [
        c".".as_ptr() as *const u8,
        c"".as_ptr() as *const u8,
        c"".as_ptr() as *const u8,
        c"".as_ptr() as *const u8,
        c"".as_ptr() as *const u8,
        c"".as_ptr() as *const u8,
        c"".as_ptr() as *const u8,
        c"".as_ptr() as *const u8,
        c"".as_ptr() as *const u8,
        c"".as_ptr() as *const u8,
    ],
    chars: [127; 8],
    wide: [
        DOT_W.as_ptr(),
        EMPTY_W.as_ptr(),
        EMPTY_W.as_ptr(),
        EMPTY_W.as_ptr(),
        EMPTY_W.as_ptr(),
        EMPTY_W.as_ptr(),
        EMPTY_W.as_ptr(),
        EMPTY_W.as_ptr(),
    ],
};

pub extern "win64" fn localeconv() -> *const Lconv {
    &LCONV
}

pub extern "win64" fn ___lc_codepage_func() -> u32 {
    codepage()
}

pub extern "win64" fn ___lc_collate_cp_func() -> u32 {
    codepage()
}

static LOCALE_NAMES: [usize; 6] = [0; 6];

pub extern "win64" fn ___lc_locale_name_func() -> *const usize {
    LOCALE_NAMES.as_ptr()
}

pub extern "win64" fn ___mb_cur_max_func() -> i32 {
    if utf8() { 4 } else { 1 }
}

pub extern "win64" fn __mb_cur_max_func() -> i32 {
    ___mb_cur_max_func()
}

pub extern "win64" fn _lock_locales() {}

pub extern "win64" fn _unlock_locales() {}

pub extern "win64" fn _configthreadlocale(mode: i32) -> i32 {
    match mode {
        0 => THREAD_LOCALE.load(Ordering::Relaxed),
        1 | 2 => THREAD_LOCALE.swap(mode, Ordering::Relaxed),
        _ => {
            crate::rt::invalid(crate::rt::EINVAL);
            -1
        }
    }
}

/// `_create_locale` / `_free_locale`: one shared "C" locale object.
static LOCALE_OBJECT: [usize; 4] = [0; 4];

pub extern "win64" fn _create_locale(_category: i32, _name: *const u8) -> *const usize {
    LOCALE_OBJECT.as_ptr()
}

pub extern "win64" fn _wcreate_locale(_category: i32, _name: *const u16) -> *const usize {
    LOCALE_OBJECT.as_ptr()
}

pub extern "win64" fn _free_locale(_l: usize) {}

pub extern "win64" fn _get_current_locale() -> *const usize {
    LOCALE_OBJECT.as_ptr()
}
