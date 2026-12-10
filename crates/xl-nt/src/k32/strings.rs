//! Code pages, character types, case mapping, comparison, locale queries.
//! The title's narrow strings are UTF-8 (code page 65001, as Windows does
//! with the UTF-8 code page); 1252 and Latin-1 are handled where asked for.

#![allow(non_snake_case)]

use super::{put_wide, wstr};

const CP_UTF8: u32 = 65001;

pub extern "win64" fn GetACP() -> u32 {
    CP_UTF8
}

pub extern "win64" fn GetOEMCP() -> u32 {
    CP_UTF8
}

pub extern "win64" fn IsValidCodePage(cp: u32) -> u32 {
    u32::from(matches!(cp, 65001 | 1252 | 28591 | 437 | 20127))
}

fn latin1(cp: u32) -> bool {
    matches!(cp, 1252 | 28591 | 437 | 20127)
}

pub extern "win64" fn GetCPInfo(cp: u32, info: *mut u8) -> u32 {
    // SAFETY: `CPINFO`, 20 bytes.
    unsafe {
        std::ptr::write_bytes(info, 0, 20);
        *(info as *mut u32) = if latin1(cp) { 1 } else { 4 };
        *info.add(4) = b'?';
    }
    1
}

/// Input of a narrow/wide conversion: `len` -1 means NUL-terminated (the NUL
/// counts).
///
/// # Safety
/// `src` must hold `len` items, or be NUL-terminated if `len` is -1.
unsafe fn slice<'a, T: Copy + PartialEq + Default>(src: *const T, len: i32) -> &'a [T] {
    if len >= 0 {
        // SAFETY: by the caller.
        return unsafe { std::slice::from_raw_parts(src, len as usize) };
    }
    let mut n = 0;
    // SAFETY: by the caller.
    while unsafe { *src.add(n) } != T::default() {
        n += 1;
    }
    // SAFETY: including the NUL.
    unsafe { std::slice::from_raw_parts(src, n + 1) }
}

pub unsafe extern "win64" fn MultiByteToWideChar(cp: u32, _flags: u32, src: *const u8, len: i32, dst: *mut u16, cap: i32) -> i32 {
    if src.is_null() || len == 0 {
        crate::teb::set_last_error(87);
        return 0;
    }
    // SAFETY: the title's input.
    let bytes = unsafe { slice(src, len) };
    let wide: Vec<u16> = if latin1(cp) {
        bytes.iter().map(|&b| b as u16).collect()
    } else {
        String::from_utf8_lossy(bytes).encode_utf16().collect()
    };
    if cap == 0 {
        return wide.len() as i32;
    }
    if wide.len() > cap as usize {
        crate::teb::set_last_error(122);
        return 0;
    }
    // SAFETY: the title's output of `cap`.
    unsafe { std::ptr::copy_nonoverlapping(wide.as_ptr(), dst, wide.len()) };
    wide.len() as i32
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "win64" fn WideCharToMultiByte(
    cp: u32,
    _flags: u32,
    src: *const u16,
    len: i32,
    dst: *mut u8,
    cap: i32,
    _default: *const u8,
    used: *mut u32,
) -> i32 {
    if src.is_null() || len == 0 {
        crate::teb::set_last_error(87);
        return 0;
    }
    // SAFETY: the title's input.
    let wide = unsafe { slice(src, len) };
    let mut lossy = false;
    let bytes: Vec<u8> = if latin1(cp) {
        wide.iter()
            .map(|&c| {
                if c < 256 {
                    c as u8
                } else {
                    lossy = true;
                    b'?'
                }
            })
            .collect()
    } else {
        String::from_utf16_lossy(wide).into_bytes()
    };
    if !used.is_null() {
        // SAFETY: out parameter.
        unsafe { *used = u32::from(lossy) };
    }
    if cap == 0 {
        return bytes.len() as i32;
    }
    if bytes.len() > cap as usize {
        crate::teb::set_last_error(122);
        return 0;
    }
    // SAFETY: the title's output.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len()) };
    bytes.len() as i32
}

/// `CT_CTYPE1` bits of a UTF-16 unit.
pub fn ctype1(c: u16) -> u16 {
    const UPPER: u16 = 0x1;
    const LOWER: u16 = 0x2;
    const DIGIT: u16 = 0x4;
    const SPACE: u16 = 0x8;
    const PUNCT: u16 = 0x10;
    const CNTRL: u16 = 0x20;
    const BLANK: u16 = 0x40;
    const XDIGIT: u16 = 0x80;
    const ALPHA: u16 = 0x100;
    const DEFINED: u16 = 0x200;
    let Some(ch) = char::from_u32(c as u32) else { return DEFINED };
    let mut t = DEFINED;
    if ch.is_control() {
        t |= CNTRL;
    }
    if ch.is_whitespace() {
        t |= SPACE;
    }
    if ch == ' ' || ch == '\t' || ch == '\u{a0}' {
        t |= BLANK;
    }
    if ch.is_ascii_digit() {
        t |= DIGIT;
    }
    if ch.is_ascii_hexdigit() {
        t |= XDIGIT;
    }
    if ch.is_alphabetic() {
        t |= ALPHA;
        if ch.is_uppercase() {
            t |= UPPER;
        }
        if ch.is_lowercase() {
            t |= LOWER;
        }
    }
    if !ch.is_control() && !ch.is_whitespace() && !ch.is_alphanumeric() {
        t |= PUNCT;
    }
    t
}

pub unsafe extern "win64" fn GetStringTypeW(kind: u32, src: *const u16, len: i32, out: *mut u16) -> u32 {
    // SAFETY: the title's input.
    let s = unsafe { slice(src, len) };
    for (i, &c) in s.iter().enumerate() {
        let v = if kind == 1 { ctype1(c) } else { 0 };
        // SAFETY: one output per input.
        unsafe { *out.add(i) = v };
    }
    1
}

fn map_case(c: u16, flags: u32) -> u16 {
    let Some(ch) = char::from_u32(c as u32) else { return c };
    let m = if flags & 0x100 != 0 {
        ch.to_lowercase().next().unwrap_or(ch)
    } else if flags & 0x200 != 0 {
        ch.to_uppercase().next().unwrap_or(ch)
    } else {
        ch
    };
    if (m as u32) < 0x10000 { m as u16 } else { c }
}

unsafe fn lcmap(flags: u32, src: *const u16, n: i32, dst: *mut u16, cap: i32) -> i32 {
    // SAFETY: the title's input.
    let s = unsafe { slice(src, n) };
    if flags & 0x400 != 0 {
        // LCMAP_SORTKEY: bytes; the code units, big-endian, then a 0.
        let mut key: Vec<u8> = s.iter().take_while(|&&c| c != 0).flat_map(|&c| map_case(c, 0x200).to_be_bytes()).collect();
        key.push(0);
        if cap == 0 {
            return key.len() as i32;
        }
        let n = key.len().min(cap as usize);
        // SAFETY: the title's output (bytes).
        unsafe { std::ptr::copy_nonoverlapping(key.as_ptr(), dst as *mut u8, n) };
        return n as i32;
    }
    if cap == 0 {
        return s.len() as i32;
    }
    if s.len() > cap as usize {
        crate::teb::set_last_error(122);
        return 0;
    }
    for (i, &c) in s.iter().enumerate() {
        // SAFETY: inside `cap`.
        unsafe { *dst.add(i) = map_case(c, flags) };
    }
    s.len() as i32
}

pub unsafe extern "win64" fn LCMapStringW(_lcid: u32, flags: u32, src: *const u16, n: i32, dst: *mut u16, cap: i32) -> i32 {
    // SAFETY: as passed.
    unsafe { lcmap(flags, src, n, dst, cap) }
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "win64" fn LCMapStringEx(_name: usize, flags: u32, src: *const u16, n: i32, dst: *mut u16, cap: i32, _v: usize, _r: usize, _s: usize) -> i32 {
    // SAFETY: as passed.
    unsafe { lcmap(flags, src, n, dst, cap) }
}

unsafe fn compare(flags: u32, a: *const u16, na: i32, b: *const u16, nb: i32) -> i32 {
    // SAFETY: the title's strings.
    let (mut x, mut y) = unsafe { (slice(a, na).to_vec(), slice(b, nb).to_vec()) };
    if na < 0 {
        x.pop();
    }
    if nb < 0 {
        y.pop();
    }
    if flags & 1 != 0 {
        x = x.into_iter().map(|c| map_case(c, 0x100)).collect();
        y = y.into_iter().map(|c| map_case(c, 0x100)).collect();
    }
    match x.cmp(&y) {
        std::cmp::Ordering::Less => 1,
        std::cmp::Ordering::Equal => 2,
        std::cmp::Ordering::Greater => 3,
    }
}

pub unsafe extern "win64" fn CompareStringW(_lcid: u32, flags: u32, a: *const u16, na: i32, b: *const u16, nb: i32) -> i32 {
    // SAFETY: as passed.
    unsafe { compare(flags, a, na, b, nb) }
}

#[allow(clippy::too_many_arguments)]
pub unsafe extern "win64" fn CompareStringEx(_name: usize, flags: u32, a: *const u16, na: i32, b: *const u16, nb: i32, _v: usize, _r: usize, _p: usize) -> i32 {
    // SAFETY: as passed.
    unsafe { compare(flags, a, na, b, nb) }
}

pub unsafe extern "win64" fn CompareStringOrdinal(a: *const u16, na: i32, b: *const u16, nb: i32, ignore_case: u32) -> i32 {
    // SAFETY: as passed.
    unsafe { compare(u32::from(ignore_case != 0), a, na, b, nb) }
}

pub extern "win64" fn GetUserDefaultLCID() -> u32 {
    0x409
}

pub unsafe extern "win64" fn GetUserDefaultLocaleName(buf: *mut u16, cap: i32) -> i32 {
    // SAFETY: the title's buffer.
    unsafe { put_wide("en-US", buf, cap as usize) }.0 as i32 + 1
}

fn locale_value(kind: u32) -> &'static str {
    match kind & 0xffff {
        0x0E => ".",
        0x0F => ",",
        0x0B => "437",
        0x1004 => "65001",
        0x59 => "en",
        0x5a => "US",
        0x5c => "en-US",
        0x3 => "ENU",
        _ => "",
    }
}

unsafe fn locale_info(kind: u32, buf: *mut u16, cap: i32) -> i32 {
    let v = locale_value(kind);
    if kind & 0x2000_0000 != 0 {
        // LOCALE_RETURN_NUMBER: a u32 in the buffer.
        if cap >= 2 && !buf.is_null() {
            // SAFETY: room for two u16s.
            unsafe { (buf as *mut u32).write_unaligned(v.parse().unwrap_or(0)) };
        }
        return 2;
    }
    if cap == 0 {
        return v.len() as i32 + 1;
    }
    // SAFETY: the title's buffer.
    let (n, fits) = unsafe { put_wide(v, buf, cap as usize) };
    if fits { n as i32 + 1 } else { 0 }
}

pub unsafe extern "win64" fn GetLocaleInfoW(_lcid: u32, kind: u32, buf: *mut u16, cap: i32) -> i32 {
    // SAFETY: as passed.
    unsafe { locale_info(kind, buf, cap) }
}

pub unsafe extern "win64" fn GetLocaleInfoEx(_name: *const u16, kind: u32, buf: *mut u16, cap: i32) -> i32 {
    // SAFETY: as passed.
    unsafe { locale_info(kind, buf, cap) }
}

pub extern "win64" fn IsValidLocale(_lcid: u32, _flags: u32) -> u32 {
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctype_of_ascii_matches_windows() {
        assert_eq!(ctype1(b'A' as u16), 0x200 | 0x100 | 0x80 | 0x1);
        assert_eq!(ctype1(b'z' as u16), 0x200 | 0x100 | 0x2);
        assert_eq!(ctype1(b'7' as u16), 0x200 | 0x4 | 0x80);
        assert_eq!(ctype1(b' ' as u16), 0x200 | 0x8 | 0x40);
        assert_eq!(ctype1(b'\n' as u16), 0x200 | 0x8 | 0x20);
        assert_eq!(ctype1(b'!' as u16), 0x200 | 0x10);
    }

    #[test]
    fn round_trips_utf8() {
        let s = "héllo\0";
        let mut w = [0u16; 16];
        // SAFETY: local buffers.
        let n = unsafe { MultiByteToWideChar(CP_UTF8, 0, s.as_ptr(), -1, w.as_mut_ptr(), 16) };
        assert_eq!(n, 6);
        let mut b = [0u8; 16];
        // SAFETY: as above.
        let m = unsafe { WideCharToMultiByte(CP_UTF8, 0, w.as_ptr(), -1, b.as_mut_ptr(), 16, std::ptr::null(), std::ptr::null_mut()) };
        assert_eq!(&b[..m as usize], s.as_bytes());
    }
}

#[allow(dead_code)]
unsafe fn unused(p: *const u16) -> String {
    // SAFETY: by the caller.
    unsafe { wstr(p) }
}
