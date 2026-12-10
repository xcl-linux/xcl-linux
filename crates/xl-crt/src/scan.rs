//! The scanf engine (MSVC/UCRT semantics).
//!
//! [`scan_narrow`] and [`scan_wide`] parse `input` (which ends at its end or
//! at its first NUL) and store through the pointers in `va`. They return the
//! number of fields assigned, or -1 (EOF) when the input ends before the
//! first conversion completes. Notes:
//! - Sizes as in printf: `l` on integers is 32-bit, `ll`/`I64`/`j`/`z`/`t`/
//!   `I`/`L` 64-bit, `I32` 32-bit, `h` 16, `hh` 8; `%lf`/`%Lf` store a
//!   double, `%f` a float. Integer overflow wraps (the low bits are kept).
//! - `_CRT_INTERNAL_SCANF_SECURECRT` (0x1): `%s`, `%c`, `%[` take a buffer
//!   and then a size in elements (an int-sized slot). A buffer that is too
//!   small gets a NUL at `[0]` (if its size is not 0) and stops the scan.
//! - `_CRT_INTERNAL_SCANF_LEGACY_WIDE_SPECIFIERS` (0x2): in the wide engine
//!   `%s`/`%c`/`%[` store wide strings and `%S`/`%C` narrow ones; without it
//!   (ISO) `%s` is narrow and `%S`/`%ls` wide. 0x4 (msvcrt compatibility)
//!   is ignored.
//! - Strings stored in the other width are converted as UTF-8 (lossy
//!   narrow→wide; unpaired surrogates become `?` wide→narrow).
//! - `%c` that hits the end of the input before its width is an input
//!   failure (nothing stored). `%x`/`%i` take a `0x` prefix only when a hex
//!   digit follows it. Floats take the longest valid prefix and are
//!   converted by glibc's `strtod`/`strtof` (correctly rounded).

use crate::va::VaList;

const SECURECRT: u64 = 0x1;
const LEGACY_WIDE_SPECIFIERS: u64 = 0x2;

/// # Safety
/// `va` holds the pointers `fmt` asks for.
pub unsafe fn scan_narrow(input: &[u8], fmt: &[u8], va: &mut VaList, opts: u64) -> i32 {
    let input: Vec<u32> = input.iter().map(|&b| b as u32).collect();
    let fmt: Vec<u32> = fmt.iter().map(|&b| b as u32).collect();
    // SAFETY: by the caller.
    unsafe { scan_generic(&input, &fmt, va, opts, false) }
}

/// # Safety
/// As [`scan_narrow`].
pub unsafe fn scan_wide(input: &[u16], fmt: &[u16], va: &mut VaList, opts: u64) -> i32 {
    let input: Vec<u32> = input.iter().map(|&b| b as u32).collect();
    let fmt: Vec<u32> = fmt.iter().map(|&b| b as u32).collect();
    // SAFETY: by the caller.
    unsafe { scan_generic(&input, &fmt, va, opts, true) }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Size {
    None,
    Hh,
    H,
    L,
    Ll,
    BigL,
    W,
    I,
    I32,
    I64,
    J,
    Z,
    T,
}

fn is_space(c: u32) -> bool {
    c == 0x20 || (0x09..=0x0D).contains(&c)
}

fn at(s: &[u32], i: usize) -> u32 {
    s.get(i).copied().unwrap_or(0)
}

fn ascii_at(s: &[u32], i: usize) -> u8 {
    let c = at(s, i);
    if c < 0x80 { c as u8 } else { 0xFF }
}

/// Why a conversion failed.
enum Fail {
    /// The input ended.
    Input,
    /// The input did not match.
    Matching,
}

fn digit_val(c: u32) -> Option<u32> {
    char::from_u32(c).and_then(|c| if c.is_ascii() { c.to_digit(36) } else { None })
}

/// Parses an integer at `inp[pos..]`, at most `width` units; `base` 0 is
/// `%i` (prefix-detected). Returns the wrapped value and the units used.
fn parse_int(inp: &[u32], pos: usize, width: usize, base: u32) -> Result<(u64, usize), Fail> {
    let end = pos.saturating_add(width).min(inp.len());
    if pos >= end {
        return Err(Fail::Input);
    }
    let mut i = pos;
    let mut neg = false;
    if i < end && (inp[i] == b'+' as u32 || inp[i] == b'-' as u32) {
        neg = inp[i] == b'-' as u32;
        i += 1;
    }
    let mut base = base;
    let mut digits = false;
    if (base == 0 || base == 16) && i < end && inp[i] == b'0' as u32 {
        i += 1;
        digits = true;
        let x = i < end && (inp[i] | 0x20) == b'x' as u32;
        if x && i + 1 < end && digit_val(inp[i + 1]).is_some_and(|d| d < 16) {
            i += 1;
            digits = false;
            base = 16;
        } else if base == 0 {
            base = 8;
        }
    }
    if base == 0 {
        base = 10;
    }
    let mut v: u64 = 0;
    while i < end {
        match digit_val(inp[i]) {
            Some(d) if d < base => {
                v = v.wrapping_mul(base as u64).wrapping_add(d as u64);
                digits = true;
                i += 1;
            }
            _ => break,
        }
    }
    if !digits {
        return Err(if i >= inp.len() { Fail::Input } else { Fail::Matching });
    }
    Ok((if neg { v.wrapping_neg() } else { v }, i - pos))
}

fn eq_ci(s: &[u32], i: usize, word: &[u8]) -> bool {
    word.iter().enumerate().all(|(k, &w)| ascii_at(s, i + k).to_ascii_lowercase() == w)
}

fn is_digit(c: u32, hex: bool) -> bool {
    digit_val(c).is_some_and(|d| d < if hex { 16 } else { 10 })
}

/// The length of the longest valid floating-point prefix of `s`.
fn float_len(s: &[u32]) -> usize {
    let mut i = 0;
    if matches!(ascii_at(s, 0), b'+' | b'-') {
        i = 1;
    }
    let fits = |n: usize| n <= s.len();
    if eq_ci(s, i, b"infinity") && fits(i + 8) {
        return i + 8;
    }
    if eq_ci(s, i, b"inf") && fits(i + 3) {
        return i + 3;
    }
    if eq_ci(s, i, b"nan") && fits(i + 3) {
        let j = i + 3;
        if ascii_at(s, j) == b'(' {
            let mut k = j + 1;
            while k < s.len() && (ascii_at(s, k).is_ascii_alphanumeric() || ascii_at(s, k) == b'_') {
                k += 1;
            }
            if k < s.len() && ascii_at(s, k) == b')' {
                return k + 1;
            }
        }
        return j;
    }
    // Hex float.
    if ascii_at(s, i) == b'0' && (ascii_at(s, i + 1) | 0x20) == b'x' && fits(i + 2) {
        let mut j = i + 2;
        let mut nd = 0;
        while j < s.len() && is_digit(s[j], true) {
            j += 1;
            nd += 1;
        }
        if j < s.len() && s[j] == b'.' as u32 {
            let mut k = j + 1;
            let mut fd = 0;
            while k < s.len() && is_digit(s[k], true) {
                k += 1;
                fd += 1;
            }
            if nd + fd > 0 {
                j = k;
                nd += fd;
            }
        }
        if nd > 0 {
            return j + exponent_len(s, j, b'p');
        }
        // Just "0": the `x` is not part of the number.
        return i + 1;
    }
    let mut j = i;
    let mut nd = 0;
    while j < s.len() && is_digit(s[j], false) {
        j += 1;
        nd += 1;
    }
    if j < s.len() && s[j] == b'.' as u32 {
        let mut k = j + 1;
        let mut fd = 0;
        while k < s.len() && is_digit(s[k], false) {
            k += 1;
            fd += 1;
        }
        if nd + fd > 0 {
            j = k;
            nd += fd;
        }
    }
    if nd == 0 {
        return 0;
    }
    j + exponent_len(s, j, b'e')
}

/// The length of an exponent (`e`/`p`, sign, digits) at `s[j..]`, or 0.
fn exponent_len(s: &[u32], j: usize, letter: u8) -> usize {
    if j >= s.len() || ascii_at(s, j).to_ascii_lowercase() != letter {
        return 0;
    }
    let mut k = j + 1;
    if matches!(ascii_at(s, k), b'+' | b'-') {
        k += 1;
    }
    let start = k;
    while k < s.len() && is_digit(s[k], false) {
        k += 1;
    }
    if k > start { k - j } else { 0 }
}

/// Stores the low bits of `v` at `p` for an integer of `size`.
///
/// # Safety
/// `p` is valid for a write of that size.
unsafe fn store_int(p: *mut u8, size: Size, v: u64) {
    // SAFETY: by the caller.
    unsafe {
        match size {
            Size::Hh => p.write(v as u8),
            Size::H => p.cast::<u16>().write_unaligned(v as u16),
            Size::None | Size::L | Size::I32 | Size::W => p.cast::<u32>().write_unaligned(v as u32),
            Size::Ll | Size::BigL | Size::I | Size::I64 | Size::J | Size::Z | Size::T => {
                p.cast::<u64>().write_unaligned(v)
            }
        }
    }
}

/// Converts the engine units in `src` to the destination width.
fn convert(src: &[u32], engine_wide: bool, dest_wide: bool) -> Vec<u16> {
    match (engine_wide, dest_wide) {
        (false, false) | (true, true) => src.iter().map(|&c| c as u16).collect(),
        (false, true) => {
            let bytes: Vec<u8> = src.iter().map(|&c| c as u8).collect();
            String::from_utf8_lossy(&bytes).encode_utf16().collect()
        }
        (true, false) => {
            let units: Vec<u16> = src.iter().map(|&c| c as u16).collect();
            let mut out = Vec::with_capacity(units.len());
            for r in char::decode_utf16(units) {
                let mut b = [0u8; 4];
                for &x in r.unwrap_or('?').encode_utf8(&mut b).as_bytes() {
                    out.push(x as u16);
                }
            }
            out
        }
    }
}

/// Whether a `%s`/`%c`/`%[` destination is wide.
fn dest_is_wide(upper: bool, size: Size, engine_wide: bool, legacy_wide: bool) -> bool {
    match size {
        Size::H | Size::Hh => false,
        Size::L | Size::W => true,
        _ => {
            let natural = engine_wide && legacy_wide;
            if upper { !natural } else { natural }
        }
    }
}

/// A parsed `%[...]` set.
struct ScanSet {
    negate: bool,
    ranges: Vec<(u32, u32)>,
}

impl ScanSet {
    fn contains(&self, c: u32) -> bool {
        self.ranges.iter().any(|&(a, b)| a <= c && c <= b) != self.negate
    }
}

/// Parses a scanset starting just after `[`; returns it and the index just
/// past the closing `]`, or `None` if the format ends first.
fn parse_set(fmt: &[u32], mut i: usize) -> Option<(ScanSet, usize)> {
    let mut negate = false;
    if at(fmt, i) == b'^' as u32 && i < fmt.len() {
        negate = true;
        i += 1;
    }
    let mut ranges = Vec::new();
    let mut first = true;
    loop {
        if i >= fmt.len() {
            return None;
        }
        let c = fmt[i];
        if c == b']' as u32 && !first {
            return Some((ScanSet { negate, ranges }, i + 1));
        }
        first = false;
        if i + 2 < fmt.len() && fmt[i + 1] == b'-' as u32 && fmt[i + 2] != b']' as u32 {
            let d = fmt[i + 2];
            ranges.push((c.min(d), c.max(d)));
            i += 3;
        } else {
            ranges.push((c, c));
            i += 1;
        }
    }
}

unsafe fn scan_generic(input: &[u32], fmt: &[u32], va: &mut VaList, opts: u64, engine_wide: bool) -> i32 {
    let input = &input[..input.iter().position(|&c| c == 0).unwrap_or(input.len())];
    let secure = opts & SECURECRT != 0;
    let legacy_wide = opts & LEGACY_WIDE_SPECIFIERS != 0;
    let mut assigned: i32 = 0;
    let mut converted = false;
    let mut pos = 0usize;
    let mut i = 0usize;
    macro_rules! input_failure {
        () => {
            return if converted { assigned } else { -1 }
        };
    }
    macro_rules! skip_ws {
        () => {
            while pos < input.len() && is_space(input[pos]) {
                pos += 1;
            }
        };
    }
    while i < fmt.len() {
        let c = fmt[i];
        if is_space(c) {
            while i < fmt.len() && is_space(fmt[i]) {
                i += 1;
            }
            skip_ws!();
            continue;
        }
        if c != b'%' as u32 {
            if pos >= input.len() {
                input_failure!();
            }
            if input[pos] != c {
                return assigned;
            }
            pos += 1;
            i += 1;
            continue;
        }
        i += 1;
        let mut suppress = false;
        if ascii_at(fmt, i) == b'*' {
            suppress = true;
            i += 1;
        }
        let mut width = 0usize;
        while ascii_at(fmt, i).is_ascii_digit() {
            width = width.saturating_mul(10).saturating_add((ascii_at(fmt, i) - b'0') as usize);
            i += 1;
        }
        let width = if width == 0 { None } else { Some(width) };
        let (size, len) = match (ascii_at(fmt, i), ascii_at(fmt, i + 1), ascii_at(fmt, i + 2)) {
            (b'h', b'h', _) => (Size::Hh, 2),
            (b'h', _, _) => (Size::H, 1),
            (b'l', b'l', _) => (Size::Ll, 2),
            (b'l', _, _) => (Size::L, 1),
            (b'L', _, _) => (Size::BigL, 1),
            (b'w', _, _) => (Size::W, 1),
            (b'j', _, _) => (Size::J, 1),
            (b'z', _, _) => (Size::Z, 1),
            (b't', _, _) => (Size::T, 1),
            (b'I', b'3', b'2') => (Size::I32, 3),
            (b'I', b'6', b'4') => (Size::I64, 3),
            (b'I', _, _) => (Size::I, 1),
            _ => (Size::None, 0),
        };
        i += len;
        if i >= fmt.len() {
            return assigned;
        }
        let conv = ascii_at(fmt, i);
        i += 1;
        match conv {
            b'%' => {
                skip_ws!();
                if pos >= input.len() {
                    input_failure!();
                }
                if input[pos] != b'%' as u32 {
                    return assigned;
                }
                pos += 1;
            }
            b'n' => {
                if !suppress {
                    // SAFETY: by the caller.
                    let p = unsafe { va.next_ptr::<u8>() };
                    // SAFETY: by the caller.
                    unsafe { store_int(p, size, pos as u64) };
                }
            }
            b'd' | b'i' | b'u' | b'o' | b'x' | b'X' | b'p' => {
                skip_ws!();
                let base = match conv {
                    b'd' | b'u' => 10,
                    b'i' => 0,
                    b'o' => 8,
                    _ => 16,
                };
                match parse_int(input, pos, width.unwrap_or(usize::MAX), base) {
                    Err(Fail::Input) => input_failure!(),
                    Err(Fail::Matching) => return assigned,
                    Ok((v, used)) => {
                        pos += used;
                        converted = true;
                        if !suppress {
                            let size = if conv == b'p' { Size::I64 } else { size };
                            // SAFETY: by the caller.
                            let p = unsafe { va.next_ptr::<u8>() };
                            // SAFETY: by the caller.
                            unsafe { store_int(p, size, v) };
                            assigned += 1;
                        }
                    }
                }
            }
            b'e' | b'E' | b'f' | b'F' | b'g' | b'G' | b'a' | b'A' => {
                skip_ws!();
                if pos >= input.len() {
                    input_failure!();
                }
                let end = pos.saturating_add(width.unwrap_or(usize::MAX)).min(input.len());
                let n = float_len(&input[pos..end]);
                if n == 0 {
                    return assigned;
                }
                let mut text: Vec<u8> = input[pos..pos + n].iter().map(|&c| c as u8).collect();
                text.push(0);
                pos += n;
                converted = true;
                if !suppress {
                    // SAFETY: by the caller.
                    let p = unsafe { va.next_ptr::<u8>() };
                    if matches!(size, Size::L | Size::BigL | Size::Ll) {
                        // SAFETY: `text` is NUL-terminated.
                        let v = unsafe { libc::strtod(text.as_ptr().cast(), std::ptr::null_mut()) };
                        // SAFETY: by the caller.
                        unsafe { p.cast::<f64>().write_unaligned(v) };
                    } else {
                        // SAFETY: `text` is NUL-terminated.
                        let v = unsafe { libc::strtof(text.as_ptr().cast(), std::ptr::null_mut()) };
                        // SAFETY: by the caller.
                        unsafe { p.cast::<f32>().write_unaligned(v) };
                    }
                    assigned += 1;
                }
            }
            b's' | b'S' | b'c' | b'C' | b'[' => {
                let upper = conv == b'S' || conv == b'C';
                let set = if conv == b'[' {
                    match parse_set(fmt, i) {
                        Some((set, next)) => {
                            i = next;
                            Some(set)
                        }
                        None => return assigned,
                    }
                } else {
                    None
                };
                let is_char = conv == b'c' || conv == b'C';
                if !is_char && set.is_none() {
                    skip_ws!();
                }
                if pos >= input.len() {
                    input_failure!();
                }
                let start = pos;
                if is_char {
                    let w = width.unwrap_or(1);
                    if input.len() - pos < w {
                        input_failure!();
                    }
                    pos += w;
                } else {
                    let end = pos.saturating_add(width.unwrap_or(usize::MAX)).min(input.len());
                    while pos < end {
                        let ok = match &set {
                            Some(s) => s.contains(input[pos]),
                            None => !is_space(input[pos]),
                        };
                        if !ok {
                            break;
                        }
                        pos += 1;
                    }
                    if pos == start {
                        return assigned;
                    }
                }
                converted = true;
                if suppress {
                    continue;
                }
                let dest_wide = dest_is_wide(upper, size, engine_wide, legacy_wide);
                let units = convert(&input[start..pos], engine_wide, dest_wide);
                // SAFETY: by the caller.
                let p = unsafe { va.next_ptr::<u8>() };
                let need = units.len() + usize::from(!is_char);
                if secure {
                    // SAFETY: by the caller.
                    let cap = unsafe { va.next() } as u32 as usize;
                    if need > cap {
                        if cap > 0 {
                            // SAFETY: the caller's buffer holds `cap` elements.
                            unsafe {
                                if dest_wide {
                                    p.cast::<u16>().write_unaligned(0);
                                } else {
                                    p.write(0);
                                }
                            }
                        }
                        return assigned;
                    }
                }
                // SAFETY: the caller's buffer holds the field (checked above
                // in the secure variants).
                unsafe {
                    for (k, &u) in units.iter().enumerate() {
                        if dest_wide {
                            p.cast::<u16>().add(k).write_unaligned(u);
                        } else {
                            p.add(k).write(u as u8);
                        }
                    }
                    if !is_char {
                        if dest_wide {
                            p.cast::<u16>().add(units.len()).write_unaligned(0);
                        } else {
                            p.add(units.len()).write(0);
                        }
                    }
                }
                assigned += 1;
            }
            // Unknown conversion: stop.
            _ => return assigned,
        }
    }
    assigned
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::va::Args;

    fn ptr<T>(p: &mut T) -> u64 {
        p as *mut T as u64
    }

    fn sn(input: &str, fmt: &str, args: &[u64]) -> i32 {
        sn_opts(input, fmt, args, 0)
    }

    fn sn_opts(input: &str, fmt: &str, args: &[u64], opts: u64) -> i32 {
        let a = Args(args.to_vec());
        let mut va = a.va();
        unsafe { scan_narrow(input.as_bytes(), fmt.as_bytes(), &mut va, opts) }
    }

    fn sw(input: &str, fmt: &str, args: &[u64], opts: u64) -> i32 {
        let a = Args(args.to_vec());
        let mut va = a.va();
        let i: Vec<u16> = input.encode_utf16().collect();
        let f: Vec<u16> = fmt.encode_utf16().collect();
        unsafe { scan_wide(&i, &f, &mut va, opts) }
    }

    fn cstr(b: &[u8]) -> &str {
        std::str::from_utf8(&b[..b.iter().position(|&c| c == 0).unwrap()]).unwrap()
    }

    fn wstr(b: &[u16]) -> String {
        String::from_utf16(&b[..b.iter().position(|&c| c == 0).unwrap()]).unwrap()
    }

    #[test]
    fn int_string_float() {
        let mut d = 0i32;
        let mut s = [0u8; 16];
        let mut f = 0f32;
        assert_eq!(sn("42 hello 3.5", "%d %s %f", &[ptr(&mut d), s.as_mut_ptr() as u64, ptr(&mut f)]), 3);
        assert_eq!(d, 42);
        assert_eq!(cstr(&s), "hello");
        assert_eq!(f, 3.5);
        let mut g = 0f64;
        assert_eq!(sn("  -1.25e2", "%lf", &[ptr(&mut g)]), 1);
        assert_eq!(g, -125.0);
        assert_eq!(sn("0.1", "%Lf", &[ptr(&mut g)]), 1);
        assert_eq!(g, 0.1);
        assert_eq!(sn("0.1", "%f", &[ptr(&mut f)]), 1);
        assert_eq!(f, 0.1f32);
    }

    #[test]
    fn integers() {
        let mut d = 0i32;
        assert_eq!(sn("-17", "%d", &[ptr(&mut d)]), 1);
        assert_eq!(d, -17);
        assert_eq!(sn("+17", "%d", &[ptr(&mut d)]), 1);
        assert_eq!(d, 17);
        assert_eq!(sn("12345", "%3d", &[ptr(&mut d)]), 1);
        assert_eq!(d, 123);
        let mut x = 0u32;
        assert_eq!(sn("0x1F", "%x", &[ptr(&mut x)]), 1);
        assert_eq!(x, 0x1F);
        assert_eq!(sn("ff", "%X", &[ptr(&mut x)]), 1);
        assert_eq!(x, 0xFF);
        assert_eq!(sn("0xg", "%x", &[ptr(&mut x)]), 1);
        assert_eq!(x, 0);
        assert_eq!(sn("0x1F", "%i", &[ptr(&mut d)]), 1);
        assert_eq!(d, 31);
        assert_eq!(sn("017", "%i", &[ptr(&mut d)]), 1);
        assert_eq!(d, 15);
        assert_eq!(sn("-0x10", "%i", &[ptr(&mut d)]), 1);
        assert_eq!(d, -16);
        assert_eq!(sn("19", "%i", &[ptr(&mut d)]), 1);
        assert_eq!(d, 19);
        assert_eq!(sn("777", "%o", &[ptr(&mut x)]), 1);
        assert_eq!(x, 0o777);
        assert_eq!(sn("-1", "%u", &[ptr(&mut x)]), 1);
        assert_eq!(x, u32::MAX);
        // Overflow wraps.
        assert_eq!(sn("4294967297", "%d", &[ptr(&mut d)]), 1);
        assert_eq!(d, 1);
        // Sizes.
        let mut q = 0i64;
        assert_eq!(sn("-9223372036854775808", "%lld", &[ptr(&mut q)]), 1);
        assert_eq!(q, i64::MIN);
        assert_eq!(sn("18446744073709551615", "%I64u", &[ptr(&mut q)]), 1);
        assert_eq!(q as u64, u64::MAX);
        let mut l = [0x55u8; 8];
        assert_eq!(sn("-2", "%ld", &[l.as_mut_ptr() as u64]), 1);
        assert_eq!(l, [0xFE, 0xFF, 0xFF, 0xFF, 0x55, 0x55, 0x55, 0x55]);
        let mut h = [0x55u8; 4];
        assert_eq!(sn("65537", "%hd", &[h.as_mut_ptr() as u64]), 1);
        assert_eq!(h, [1, 0, 0x55, 0x55]);
        assert_eq!(sn("300", "%hhu", &[h.as_mut_ptr() as u64]), 1);
        assert_eq!(h[0], 44);
        assert_eq!(h[1], 0);
        let mut z = 0u64;
        assert_eq!(sn("123456789012", "%zu", &[ptr(&mut z)]), 1);
        assert_eq!(z, 123456789012);
        let mut p = 0u64;
        assert_eq!(sn("000000000012FF34", "%p", &[ptr(&mut p)]), 1);
        assert_eq!(p, 0x12FF34);
    }

    #[test]
    fn scansets_and_chars() {
        let mut a = [0u8; 16];
        let mut b = [0u8; 16];
        assert_eq!(sn("abc,def", "%[^,],%s", &[a.as_mut_ptr() as u64, b.as_mut_ptr() as u64]), 2);
        assert_eq!(cstr(&a), "abc");
        assert_eq!(cstr(&b), "def");
        assert_eq!(sn("abc123", "%[a-z]", &[a.as_mut_ptr() as u64]), 1);
        assert_eq!(cstr(&a), "abc");
        assert_eq!(sn("]]x", "%[]]", &[a.as_mut_ptr() as u64]), 1);
        assert_eq!(cstr(&a), "]]");
        assert_eq!(sn("a-b-c d", "%[-a-c]", &[a.as_mut_ptr() as u64]), 1);
        assert_eq!(cstr(&a), "a-b-c");
        assert_eq!(sn("abcdef", "%3[a-z]", &[a.as_mut_ptr() as u64]), 1);
        assert_eq!(cstr(&a), "abc");
        assert_eq!(sn("123", "%[a-z]", &[a.as_mut_ptr() as u64]), 0);
        let mut c = [b'.'; 5];
        assert_eq!(sn(" xyzw", "%3c", &[c.as_mut_ptr() as u64]), 1);
        assert_eq!(&c, b" xy..");
        assert_eq!(sn("q", "%c", &[c.as_mut_ptr() as u64]), 1);
        assert_eq!(c[0], b'q');
        assert_eq!(sn(" q", " %c", &[c.as_mut_ptr() as u64]), 1);
        assert_eq!(c[0], b'q');
        assert_eq!(sn("ab", "%3c", &[c.as_mut_ptr() as u64]), -1);
        assert_eq!(sn("abcdefgh", "%5s", &[a.as_mut_ptr() as u64]), 1);
        assert_eq!(cstr(&a), "abcde");
    }

    #[test]
    fn suppression_count_literals() {
        let mut d = 0i32;
        let mut n = 0i32;
        assert_eq!(sn("10 20", "%*d %d%n", &[ptr(&mut d), ptr(&mut n)]), 1);
        assert_eq!(d, 20);
        assert_eq!(n, 5);
        let mut n64 = 0i64;
        assert_eq!(sn("abc", "ab%lln", &[ptr(&mut n64)]), 0);
        assert_eq!(n64, 2);
        assert_eq!(sn("x=5", "x=%d", &[ptr(&mut d)]), 1);
        assert_eq!(d, 5);
        assert_eq!(sn("50%", "%d%%", &[ptr(&mut d)]), 1);
        assert_eq!(sn("y=5", "x=%d", &[ptr(&mut d)]), 0);
        // Suppressed conversions count as completed for the EOF rule.
        assert_eq!(sn("1", "%*d %d", &[ptr(&mut d)]), 0);
    }

    #[test]
    fn eof_and_partial() {
        let mut d = 0i32;
        let mut e = 0i32;
        assert_eq!(sn("", "%d", &[ptr(&mut d)]), -1);
        assert_eq!(sn("   ", "%d", &[ptr(&mut d)]), -1);
        assert_eq!(sn("", "abc", &[]), -1);
        assert_eq!(sn("abc", "%d", &[ptr(&mut d)]), 0);
        assert_eq!(sn("7", "%d %d", &[ptr(&mut d), ptr(&mut e)]), 1);
        assert_eq!(d, 7);
        e = 99;
        assert_eq!(sn("7 x", "%d %d", &[ptr(&mut d), ptr(&mut e)]), 1);
        assert_eq!(e, 99);
        assert_eq!(sn("-", "%d", &[ptr(&mut d)]), -1);
        assert_eq!(sn("-x", "%d", &[ptr(&mut d)]), 0);
        assert_eq!(sn("5", "", &[]), 0);
        // Input ends at a NUL.
        let a = Args(vec![ptr(&mut d), ptr(&mut e)]);
        let mut va = a.va();
        assert_eq!(unsafe { scan_narrow(b"3\0 4", b"%d %d", &mut va, 0) }, 1);
    }

    #[test]
    fn floats() {
        let mut g = 0f64;
        let mut s = [0u8; 8];
        assert_eq!(sn("1.5e+3x", "%lf%s", &[ptr(&mut g), s.as_mut_ptr() as u64]), 2);
        assert_eq!(g, 1500.0);
        assert_eq!(cstr(&s), "x");
        assert_eq!(sn("1e", "%lf%s", &[ptr(&mut g), s.as_mut_ptr() as u64]), 2);
        assert_eq!(g, 1.0);
        assert_eq!(cstr(&s), "e");
        assert_eq!(sn(".5", "%lf", &[ptr(&mut g)]), 1);
        assert_eq!(g, 0.5);
        assert_eq!(sn("5.", "%lf", &[ptr(&mut g)]), 1);
        assert_eq!(g, 5.0);
        assert_eq!(sn("0x1.8p3", "%lf", &[ptr(&mut g)]), 1);
        assert_eq!(g, 12.0);
        assert_eq!(sn("-inf", "%lf", &[ptr(&mut g)]), 1);
        assert_eq!(g, f64::NEG_INFINITY);
        assert_eq!(sn("INFINITY", "%lg", &[ptr(&mut g)]), 1);
        assert_eq!(g, f64::INFINITY);
        assert_eq!(sn("nan", "%le", &[ptr(&mut g)]), 1);
        assert!(g.is_nan());
        assert_eq!(sn("nan(123)z", "%la%s", &[ptr(&mut g), s.as_mut_ptr() as u64]), 2);
        assert!(g.is_nan());
        assert_eq!(cstr(&s), "z");
        assert_eq!(sn("123.456", "%4lf", &[ptr(&mut g)]), 1);
        assert_eq!(g, 123.0);
        assert_eq!(sn(".x", "%lf", &[ptr(&mut g)]), 0);
        assert_eq!(sn("", "%lf", &[ptr(&mut g)]), -1);
        assert_eq!(sn("2.2250738585072011e-308", "%lf", &[ptr(&mut g)]), 1);
        assert_eq!(g, 2.225_073_858_507_201e-308);
    }

    #[test]
    fn secure_variants() {
        let mut a = [0x55u8; 4];
        let mut b = [0x55u8; 8];
        // Fits: "abc" + NUL in 4.
        assert_eq!(sn_opts("abc", "%s", &[a.as_mut_ptr() as u64, 4], 1), 1);
        assert_eq!(cstr(&a), "abc");
        // Too small: NUL at [0], stop.
        a = [0x55; 4];
        let mut d = 0i32;
        assert_eq!(sn_opts("abcd 5", "%s %d", &[a.as_mut_ptr() as u64, 4, ptr(&mut d)], 1), 0);
        assert_eq!(a, [0, 0x55, 0x55, 0x55]);
        assert_eq!(d, 0);
        // Size 0: nothing written.
        a = [0x55; 4];
        assert_eq!(sn_opts("a", "%s", &[a.as_mut_ptr() as u64, 0], 1), 0);
        assert_eq!(a, [0x55; 4]);
        // %c and %[ take sizes too; suppressed fields take nothing.
        assert_eq!(
            sn_opts(
                "xy skip q,r",
                "%2c %*s %[^,],%d",
                &[b.as_mut_ptr() as u64, 2, a.as_mut_ptr() as u64, 4, ptr(&mut d)],
                1
            ),
            2
        );
        assert_eq!(&b[..2], b"xy");
        assert_eq!(cstr(&a), "q");
        assert_eq!(sn_opts("xyz", "%3c", &[b.as_mut_ptr() as u64, 2], 1), 0);
        assert_eq!(b[0], 0);
        // The size slot is int-sized: high bits are ignored.
        assert_eq!(sn_opts("ab", "%s", &[a.as_mut_ptr() as u64, 0xFFFF_FFFF_0000_0003], 1), 1);
        assert_eq!(cstr(&a), "ab");
        // Non-secure: no size slot.
        let mut n = 0i32;
        assert_eq!(sn("ab", "%s%n", &[a.as_mut_ptr() as u64, ptr(&mut n)]), 1);
        assert_eq!(n, 2);
    }

    #[test]
    fn cross_width_narrow() {
        let mut w = [0u16; 8];
        assert_eq!(sn("héllo", "%ls", &[w.as_mut_ptr() as u64]), 1);
        assert_eq!(wstr(&w), "héllo");
        assert_eq!(sn("ab", "%S", &[w.as_mut_ptr() as u64]), 1);
        assert_eq!(wstr(&w), "ab");
        let mut c = [0u16; 2];
        assert_eq!(sn("z", "%C", &[c.as_mut_ptr() as u64]), 1);
        assert_eq!(c[0], b'z' as u16);
        let mut n = [0u8; 8];
        assert_eq!(sn("ab", "%hs", &[n.as_mut_ptr() as u64]), 1);
        assert_eq!(cstr(&n), "ab");
    }

    #[test]
    fn wide_engine() {
        let mut d = 0i32;
        let mut ws = [0u16; 16];
        let mut f = 0f32;
        // Legacy: %s writes wide.
        assert_eq!(sw("42 wörd 2.5", "%d %s %f", &[ptr(&mut d), ws.as_mut_ptr() as u64, ptr(&mut f)], 2), 3);
        assert_eq!(d, 42);
        assert_eq!(wstr(&ws), "wörd");
        assert_eq!(f, 2.5);
        // ISO: %s writes narrow (UTF-8), %ls and %S wide.
        let mut ns = [0u8; 16];
        assert_eq!(sw("wörd", "%s", &[ns.as_mut_ptr() as u64], 0), 1);
        assert_eq!(cstr(&ns), "wörd");
        assert_eq!(sw("wörd", "%ls", &[ws.as_mut_ptr() as u64], 0), 1);
        assert_eq!(wstr(&ws), "wörd");
        assert_eq!(sw("abc", "%S", &[ws.as_mut_ptr() as u64], 0), 1);
        assert_eq!(wstr(&ws), "abc");
        // Legacy: %S narrow.
        assert_eq!(sw("abc", "%S", &[ns.as_mut_ptr() as u64], 2), 1);
        assert_eq!(cstr(&ns), "abc");
        // Scanset and %c, legacy wide.
        assert_eq!(sw("€x,y", "%[^,]", &[ws.as_mut_ptr() as u64], 2), 1);
        assert_eq!(wstr(&ws), "€x");
        let mut wc = [0u16; 2];
        assert_eq!(sw("€", "%c", &[wc.as_mut_ptr() as u64], 2), 1);
        assert_eq!(wc[0], 0x20AC);
        // Secure + legacy wide: size counts wide elements.
        assert_eq!(sw("abcd", "%s", &[ws.as_mut_ptr() as u64, 4], 3), 0);
        assert_eq!(ws[0], 0);
        assert_eq!(sw("abc", "%s", &[ws.as_mut_ptr() as u64, 4], 3), 1);
        assert_eq!(wstr(&ws), "abc");
        assert_eq!(sw("", "%d", &[ptr(&mut d)], 2), -1);
        let mut x = 0u32;
        assert_eq!(sw("0x1F", "%x", &[ptr(&mut x)], 2), 1);
        assert_eq!(x, 31);
        // Non-ASCII digits are not digits.
        assert_eq!(sw("\u{0661}", "%d", &[ptr(&mut d)], 2), 0);
    }
}
