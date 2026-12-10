//! The printf engine (MSVC/UCRT semantics).
//!
//! [`format_narrow`] and [`format_wide`] only format: buffer sizes,
//! truncation and return values are the caller's. Differences from ISO C
//! that are kept on purpose because MSVC has them:
//! - `l` on integers is 32-bit (`long` is 32-bit on Windows); `I`, `z`,
//!   `t`, `j`, `ll`, `L`, `I64` are 64-bit; `I32` is 32-bit.
//! - `%p` prints 16 uppercase hex digits, no `0x`.
//! - infinities print as `inf`, NaNs as `nan`, `-nan(ind)` (the x86
//!   "indefinite" NaN), `-nan` and `nan(snan)` (uppercase for `E F G A`).
//! - `%a` without a precision prints all 13 hex digits of the mantissa.
//! - The `0` flag pads strings and characters with zeros too (UCRT applies
//!   it to every conversion); it is ignored for integers with a precision
//!   and for infinities and NaNs (padded with spaces).
//! - `%n` is disabled in the UCRT (an invalid-parameter error): like any
//!   invalid conversion it stops the formatting, and the output so far is
//!   returned.
//! - In the wide engine with `_CRT_INTERNAL_PRINTF_LEGACY_WIDE_SPECIFIERS`
//!   (0x4) `%s`/`%c` take wide arguments and `%S`/`%C` narrow ones.
//!
//! String arguments of the other width are converted as UTF-8 (lossy
//! narrow→wide; unpaired surrogates become `?` wide→narrow).

use crate::va::VaList;

/// `_CRT_INTERNAL_PRINTF_LEGACY_WIDE_SPECIFIERS`.
const LEGACY_WIDE_SPECIFIERS: u64 = 0x4;
/// `_CRT_INTERNAL_PRINTF_LEGACY_THREE_DIGIT_EXPONENTS`.
const LEGACY_THREE_DIGIT_EXPONENTS: u64 = 0x10;

/// Formats `fmt` (narrow) with the arguments in `va`; `opts` are the UCRT
/// `_CRT_INTERNAL_PRINTF_*` option bits.
///
/// # Safety
/// `va` holds the arguments `fmt` asks for; string arguments are valid.
pub unsafe fn format_narrow(fmt: &[u8], va: &mut VaList, opts: u64) -> Vec<u8> {
    // SAFETY: by the caller.
    unsafe { format_generic(fmt, va, opts) }
}

/// # Safety
/// As [`format_narrow`].
pub unsafe fn format_wide(fmt: &[u16], va: &mut VaList, opts: u64) -> Vec<u16> {
    // SAFETY: by the caller.
    unsafe { format_generic(fmt, va, opts) }
}

/// A code unit of the output: `u8` (narrow) or `u16` (wide).
trait Unit: Copy + Eq + 'static {
    const WIDE: bool;
    fn to_u32(self) -> u32;
    fn from_ascii(b: u8) -> Self;
    fn from_narrow(s: &[u8]) -> Vec<Self>;
    fn from_wide(s: &[u16]) -> Vec<Self>;
    /// Cuts `v` to at most `n` units without splitting a character.
    fn truncate_chars(v: &mut Vec<Self>, n: usize);
}

impl Unit for u8 {
    const WIDE: bool = false;
    fn to_u32(self) -> u32 {
        self as u32
    }
    fn from_ascii(b: u8) -> Self {
        b
    }
    fn from_narrow(s: &[u8]) -> Vec<Self> {
        s.to_vec()
    }
    fn from_wide(s: &[u16]) -> Vec<Self> {
        wide_to_utf8(s)
    }
    fn truncate_chars(v: &mut Vec<Self>, n: usize) {
        if v.len() <= n {
            return;
        }
        let mut n = n;
        while n > 0 && (v[n] & 0xC0) == 0x80 {
            n -= 1;
        }
        v.truncate(n);
    }
}

impl Unit for u16 {
    const WIDE: bool = true;
    fn to_u32(self) -> u32 {
        self as u32
    }
    fn from_ascii(b: u8) -> Self {
        b as u16
    }
    fn from_narrow(s: &[u8]) -> Vec<Self> {
        String::from_utf8_lossy(s).encode_utf16().collect()
    }
    fn from_wide(s: &[u16]) -> Vec<Self> {
        s.to_vec()
    }
    fn truncate_chars(v: &mut Vec<Self>, n: usize) {
        if v.len() <= n {
            return;
        }
        let mut n = n;
        if n > 0 && (0xD800..0xDC00).contains(&v[n - 1]) && (0xDC00..0xE000).contains(&v[n]) {
            n -= 1;
        }
        v.truncate(n);
    }
}

/// UTF-16 to UTF-8; unpaired surrogates become `?`.
fn wide_to_utf8(s: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len());
    for r in char::decode_utf16(s.iter().copied()) {
        let c = r.unwrap_or('?');
        let mut b = [0u8; 4];
        out.extend_from_slice(c.encode_utf8(&mut b).as_bytes());
    }
    out
}

/// Reads a NUL-terminated string of `T` at `p`, stopping after `max` units.
///
/// # Safety
/// `p` points at a string terminated by NUL or at least `max` units long.
unsafe fn read_str<'a, T: Copy + Default + Eq>(p: *const T, max: usize) -> &'a [T] {
    let mut n = 0;
    // SAFETY: by the caller.
    while n < max && unsafe { p.add(n).read_unaligned() } != T::default() {
        n += 1;
    }
    // SAFETY: the first `n` units were just read.
    unsafe { std::slice::from_raw_parts(p, n) }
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

#[derive(Default, Clone, Copy)]
struct Spec {
    left: bool,
    plus: bool,
    space: bool,
    alt: bool,
    zero: bool,
    width: usize,
    prec: Option<usize>,
}

fn ascii<T: Unit>(s: &[u8]) -> Vec<T> {
    s.iter().map(|&b| T::from_ascii(b)).collect()
}

/// Writes `prefix` and `body` padded to the width.
fn emit<T: Unit>(out: &mut Vec<T>, prefix: &[T], body: &[T], sp: &Spec, zero: bool) {
    let len = prefix.len() + body.len();
    let pad = sp.width.saturating_sub(len);
    if sp.left {
        out.extend_from_slice(prefix);
        out.extend_from_slice(body);
        out.extend(std::iter::repeat_n(T::from_ascii(b' '), pad));
    } else if zero {
        out.extend_from_slice(prefix);
        out.extend(std::iter::repeat_n(T::from_ascii(b'0'), pad));
        out.extend_from_slice(body);
    } else {
        out.extend(std::iter::repeat_n(T::from_ascii(b' '), pad));
        out.extend_from_slice(prefix);
        out.extend_from_slice(body);
    }
}

/// The format unit at `i` as ASCII (0 past the end, 0xFF if not ASCII).
fn char_at<T: Unit>(fmt: &[T], i: usize) -> u8 {
    match fmt.get(i) {
        None => 0,
        Some(c) if c.to_u32() < 0x80 => c.to_u32() as u8,
        Some(_) => 0xFF,
    }
}

unsafe fn format_generic<T: Unit>(fmt: &[T], va: &mut VaList, opts: u64) -> Vec<T> {
    let mut out: Vec<T> = Vec::with_capacity(fmt.len() + 16);
    let mut i = 0;
    let legacy_wide = opts & LEGACY_WIDE_SPECIFIERS != 0;
    while i < fmt.len() {
        let c = fmt[i];
        if c.to_u32() != b'%' as u32 {
            out.push(c);
            i += 1;
            continue;
        }
        i += 1;
        let mut sp = Spec::default();
        // Flags.
        loop {
            match char_at(fmt, i) {
                b'-' => sp.left = true,
                b'+' => sp.plus = true,
                b' ' => sp.space = true,
                b'#' => sp.alt = true,
                b'0' => sp.zero = true,
                _ => break,
            }
            i += 1;
        }
        // Width.
        if char_at(fmt, i) == b'*' {
            i += 1;
            // SAFETY: by the caller.
            let w = unsafe { va.next() } as u32 as i32;
            if w < 0 {
                sp.left = true;
            }
            sp.width = w.unsigned_abs() as usize;
        } else {
            while char_at(fmt, i).is_ascii_digit() {
                sp.width = sp.width.saturating_mul(10).saturating_add((char_at(fmt, i) - b'0') as usize);
                i += 1;
            }
        }
        // Precision.
        if char_at(fmt, i) == b'.' {
            i += 1;
            if char_at(fmt, i) == b'*' {
                i += 1;
                // SAFETY: by the caller.
                let p = unsafe { va.next() } as u32 as i32;
                sp.prec = if p < 0 { None } else { Some(p as usize) };
            } else {
                let mut p = 0usize;
                while char_at(fmt, i).is_ascii_digit() {
                    p = p.saturating_mul(10).saturating_add((char_at(fmt, i) - b'0') as usize);
                    i += 1;
                }
                sp.prec = Some(p);
            }
        }
        // Size.
        let (size, len) = match (char_at(fmt, i), char_at(fmt, i + 1), char_at(fmt, i + 2)) {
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
            break;
        }
        let conv = char_at(fmt, i);
        i += 1;
        match conv {
            b'%' => out.push(T::from_ascii(b'%')),
            b'd' | b'i' | b'u' | b'o' | b'x' | b'X' => {
                // SAFETY: by the caller.
                let raw = unsafe { va.next() };
                fmt_int(&mut out, raw, size, conv, &sp);
            }
            b'p' => {
                // SAFETY: by the caller.
                let v = unsafe { va.next() };
                let body = ascii::<T>(format!("{v:016X}").as_bytes());
                emit(&mut out, &[], &body, &sp, sp.zero && !sp.left);
            }
            b'c' | b'C' => {
                let wide = arg_is_wide(conv == b'C', size, T::WIDE, legacy_wide);
                // SAFETY: by the caller.
                let raw = unsafe { va.next() };
                let body: Vec<T> = if wide {
                    T::from_wide(&[raw as u16])
                } else {
                    T::from_narrow(&[raw as u8])
                };
                emit(&mut out, &[], &body, &sp, sp.zero && !sp.left);
            }
            b's' | b'S' => {
                let wide = arg_is_wide(conv == b'S', size, T::WIDE, legacy_wide);
                // SAFETY: by the caller.
                let p = unsafe { va.next() } as usize;
                // SAFETY: by the caller (a valid string, or `p` is null).
                let body: Vec<T> = unsafe { string_arg::<T>(p, wide, sp.prec) };
                emit(&mut out, &[], &body, &sp, sp.zero && !sp.left);
            }
            b'e' | b'E' | b'f' | b'F' | b'g' | b'G' | b'a' | b'A' => {
                // SAFETY: by the caller.
                let v = unsafe { va.next_f64() };
                fmt_float(&mut out, v, conv, &sp, opts);
            }
            // `%n` (disabled in the UCRT) and anything unknown: stop.
            _ => break,
        }
    }
    out
}

/// The string at `p` (narrow or `wide`), converted to `T` and limited to
/// `prec` characters.
///
/// # Safety
/// `p` is null or a valid string (terminated, or `prec` units long).
unsafe fn string_arg<T: Unit>(p: usize, wide: bool, prec: Option<usize>) -> Vec<T> {
    if p == 0 {
        let mut v = ascii::<T>(b"(null)");
        if let Some(n) = prec {
            v.truncate(n);
        }
        return v;
    }
    if wide == T::WIDE {
        // Same width: the precision counts source units.
        let max = prec.unwrap_or(usize::MAX);
        return if wide {
            // SAFETY: by the caller.
            T::from_wide(unsafe { read_str(p as *const u16, max) })
        } else {
            // SAFETY: by the caller.
            T::from_narrow(unsafe { read_str(p as *const u8, max) })
        };
    }
    // Other width: convert, then cut to the precision (in output units).
    let max = prec.map_or(usize::MAX, |n| n.saturating_mul(4).saturating_add(4));
    let mut v = if wide {
        // SAFETY: by the caller.
        T::from_wide(unsafe { read_str(p as *const u16, max) })
    } else {
        // SAFETY: by the caller.
        T::from_narrow(unsafe { read_str(p as *const u8, max) })
    };
    if let Some(n) = prec {
        T::truncate_chars(&mut v, n);
    }
    v
}

/// Whether a `%s`/`%c` style argument is a wide string/character.
fn arg_is_wide(upper: bool, size: Size, engine_wide: bool, legacy_wide: bool) -> bool {
    match size {
        Size::H | Size::Hh => false,
        Size::L | Size::W => true,
        _ => {
            let natural = engine_wide && legacy_wide;
            if upper { !natural } else { natural }
        }
    }
}

fn int_bits(size: Size) -> u32 {
    match size {
        Size::Hh => 8,
        Size::H => 16,
        Size::None | Size::L | Size::I32 | Size::W => 32,
        Size::Ll | Size::BigL | Size::I | Size::I64 | Size::J | Size::Z | Size::T => 64,
    }
}

fn fmt_int<T: Unit>(out: &mut Vec<T>, raw: u64, size: Size, conv: u8, sp: &Spec) {
    let bits = int_bits(size);
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    let signed = conv == b'd' || conv == b'i';
    let (neg, mag) = if signed {
        let shift = 64 - bits;
        let v = ((raw << shift) as i64) >> shift;
        (v < 0, v.unsigned_abs())
    } else {
        (false, raw & mask)
    };
    let mut digits: Vec<u8> = match conv {
        b'o' => format!("{mag:o}").into_bytes(),
        b'x' => format!("{mag:x}").into_bytes(),
        b'X' => format!("{mag:X}").into_bytes(),
        _ => format!("{mag}").into_bytes(),
    };
    if let Some(p) = sp.prec {
        if p == 0 && mag == 0 {
            digits.clear();
        } else if digits.len() < p {
            let mut d = vec![b'0'; p - digits.len()];
            d.extend_from_slice(&digits);
            digits = d;
        }
    }
    let mut prefix: Vec<u8> = Vec::new();
    if signed {
        if neg {
            prefix.push(b'-');
        } else if sp.plus {
            prefix.push(b'+');
        } else if sp.space {
            prefix.push(b' ');
        }
    }
    if sp.alt {
        match conv {
            b'o' if digits.first() != Some(&b'0') => digits.insert(0, b'0'),
            b'x' if mag != 0 => prefix.extend_from_slice(b"0x"),
            b'X' if mag != 0 => prefix.extend_from_slice(b"0X"),
            _ => {}
        }
    }
    let zero = sp.zero && !sp.left && sp.prec.is_none();
    emit(out, &ascii::<T>(&prefix), &ascii::<T>(&digits), sp, zero);
}

/// Formats one finite double with glibc's `snprintf` (no width, no `0`/`-`).
fn c_format(v: f64, conv: u8, sp: &Spec) -> Vec<u8> {
    let mut spec = Vec::with_capacity(16);
    spec.push(b'%');
    if sp.plus {
        spec.push(b'+');
    }
    if sp.space {
        spec.push(b' ');
    }
    if sp.alt {
        spec.push(b'#');
    }
    let prec = match (sp.prec, conv) {
        (Some(p), _) => Some(p.min(100_000)),
        (None, b'a' | b'A') => Some(13),
        (None, _) => None,
    };
    if let Some(p) = prec {
        spec.extend_from_slice(format!(".{p}").as_bytes());
    }
    spec.push(conv);
    spec.push(0);
    let mut buf = vec![0u8; 512];
    loop {
        // SAFETY: `spec` is a NUL-terminated format taking one double;
        // `buf` holds `buf.len()` bytes.
        let n = unsafe { libc::snprintf(buf.as_mut_ptr().cast(), buf.len(), spec.as_ptr().cast(), v) };
        if n < 0 {
            return Vec::new();
        }
        let n = n as usize;
        if n < buf.len() {
            buf.truncate(n);
            return buf;
        }
        buf = vec![0u8; n + 1];
    }
}

fn fmt_float<T: Unit>(out: &mut Vec<T>, v: f64, conv: u8, sp: &Spec, opts: u64) {
    let upper = conv.is_ascii_uppercase();
    let bits = v.to_bits();
    let negative = bits >> 63 != 0;
    if !v.is_finite() {
        let sign: &[u8] = if negative {
            b"-"
        } else if sp.plus {
            b"+"
        } else if sp.space {
            b" "
        } else {
            b""
        };
        let mant = bits & ((1u64 << 52) - 1);
        let body: &[u8] = if mant == 0 {
            b"inf"
        } else if mant & (1u64 << 51) == 0 {
            b"nan(snan)"
        } else if negative && mant == 1u64 << 51 {
            b"nan(ind)"
        } else {
            b"nan"
        };
        let body: Vec<u8> = if upper { body.to_ascii_uppercase() } else { body.to_vec() };
        emit(out, &ascii::<T>(sign), &ascii::<T>(&body), sp, false);
        return;
    }
    let mut s = c_format(v, conv, sp);
    // Split off the sign (and `0x`) glibc wrote, for zero padding.
    let sign_len = usize::from(matches!(s.first(), Some(b'-' | b'+' | b' ')));
    let mut prefix: Vec<u8> = s.drain(..sign_len).collect();
    if matches!(conv, b'a' | b'A') && s.len() >= 2 && s[0] == b'0' && (s[1] | 0x20) == b'x' {
        prefix.extend(s.drain(..2));
    }
    if opts & LEGACY_THREE_DIGIT_EXPONENTS != 0
        && matches!(conv, b'e' | b'E' | b'g' | b'G')
        && let Some(e) = s.iter().position(|&b| b == b'e' || b == b'E')
    {
        // `e`, sign, digits.
        let digits_at = e + 2;
        if digits_at <= s.len() {
            let nd = s.len() - digits_at;
            for _ in nd..3 {
                s.insert(digits_at, b'0');
            }
        }
    }
    emit(out, &ascii::<T>(&prefix), &ascii::<T>(&s), sp, sp.zero && !sp.left);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::va::Args;

    fn n(fmt: &str, args: &[u64]) -> String {
        n_opts(fmt, args, 0)
    }

    fn n_opts(fmt: &str, args: &[u64], opts: u64) -> String {
        let a = Args(args.to_vec());
        let mut va = a.va();
        let out = unsafe { format_narrow(fmt.as_bytes(), &mut va, opts) };
        String::from_utf8(out).unwrap()
    }

    fn w(fmt: &str, args: &[u64], opts: u64) -> String {
        let a = Args(args.to_vec());
        let mut va = a.va();
        let f: Vec<u16> = fmt.encode_utf16().collect();
        let out = unsafe { format_wide(&f, &mut va, opts) };
        String::from_utf16(&out).unwrap()
    }

    fn f(x: f64) -> u64 {
        x.to_bits()
    }

    fn wz(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn literals_and_percent() {
        assert_eq!(n("hello", &[]), "hello");
        assert_eq!(n("100%%", &[]), "100%");
        assert_eq!(n("", &[]), "");
        assert_eq!(n("é%d", &[1]), "é1");
    }

    #[test]
    fn integers() {
        assert_eq!(n("%d", &[42]), "42");
        assert_eq!(n("%i", &[(-7i64) as u64]), "-7");
        assert_eq!(n("%+d", &[5]), "+5");
        assert_eq!(n("%+d", &[(-5i64) as u64]), "-5");
        assert_eq!(n("% d", &[5]), " 5");
        assert_eq!(n("%+ d", &[5]), "+5");
        assert_eq!(n("%+u", &[5]), "5");
        assert_eq!(n("%5d|", &[42]), "   42|");
        assert_eq!(n("%-5d|", &[42]), "42   |");
        assert_eq!(n("%05d", &[42]), "00042");
        assert_eq!(n("%05d", &[(-42i64) as u64]), "-0042");
        assert_eq!(n("%+05d", &[42]), "+0042");
        assert_eq!(n("%-05d|", &[42]), "42   |");
        assert_eq!(n("%.3d", &[7]), "007");
        assert_eq!(n("%08.3d", &[7]), "     007");
        assert_eq!(n("%.0d|", &[0]), "|");
        assert_eq!(n("%5.0d|", &[0]), "     |");
        assert_eq!(n("%*d", &[4, 1]), "   1");
        assert_eq!(n("%*d|", &[(-4i64) as u64, 1]), "1   |");
        assert_eq!(n("%.*d", &[3, 1]), "001");
        assert_eq!(n("%.*d", &[(-1i64) as u64, 1]), "1");
        assert_eq!(n("%u", &[0xFFFF_FFFF]), "4294967295");
        assert_eq!(n("%u", &[(-1i64) as u64]), "4294967295");
        assert_eq!(n("%d", &[0x1_0000_0005]), "5");
        assert_eq!(n("%d", &[0x8000_0000]), "-2147483648");
    }

    #[test]
    fn integer_sizes() {
        assert_eq!(n("%lld", &[i64::MIN as u64]), "-9223372036854775808");
        assert_eq!(n("%I64d", &[i64::MIN as u64]), "-9223372036854775808");
        assert_eq!(n("%ld", &[0xFFFF_FFFF_8000_0000]), "-2147483648");
        assert_eq!(n("%ld", &[0x1_0000_0001]), "1");
        assert_eq!(n("%lu", &[0x1_FFFF_FFFF]), "4294967295");
        assert_eq!(n("%I64u", &[u64::MAX]), "18446744073709551615");
        assert_eq!(n("%llu", &[u64::MAX]), "18446744073709551615");
        assert_eq!(n("%zu", &[u64::MAX]), "18446744073709551615");
        assert_eq!(n("%Iu", &[u64::MAX]), "18446744073709551615");
        assert_eq!(n("%I32u", &[u64::MAX]), "4294967295");
        assert_eq!(n("%I32d", &[u64::MAX]), "-1");
        assert_eq!(n("%jd", &[(-3i64) as u64]), "-3");
        assert_eq!(n("%td", &[(-3i64) as u64]), "-3");
        assert_eq!(n("%zd", &[(-3i64) as u64]), "-3");
        assert_eq!(n("%hd", &[0x18000]), "-32768");
        assert_eq!(n("%hu", &[0x1FFFF]), "65535");
        assert_eq!(n("%hhd", &[0x1FF]), "-1");
        assert_eq!(n("%hhu", &[0x1FF]), "255");
        assert_eq!(n("%hhx", &[0x1AB]), "ab");
    }

    #[test]
    fn bases() {
        assert_eq!(n("%x", &[255]), "ff");
        assert_eq!(n("%X", &[255]), "FF");
        assert_eq!(n("%#x", &[255]), "0xff");
        assert_eq!(n("%#X", &[255]), "0XFF");
        assert_eq!(n("%#x", &[0]), "0");
        assert_eq!(n("%#08x", &[255]), "0x0000ff");
        assert_eq!(n("%#8x|", &[255]), "    0xff|");
        assert_eq!(n("%#.4x", &[255]), "0x00ff");
        assert_eq!(n("%o", &[8]), "10");
        assert_eq!(n("%#o", &[8]), "010");
        assert_eq!(n("%#o", &[0]), "0");
        assert_eq!(n("%#.0o", &[0]), "0");
        assert_eq!(n("%#.3o", &[8]), "010");
        assert_eq!(n("%x", &[(-1i64) as u64]), "ffffffff");
        assert_eq!(n("%llx", &[(-1i64) as u64]), "ffffffffffffffff");
    }

    #[test]
    fn pointers() {
        assert_eq!(n("%p", &[0x12FF34]), "000000000012FF34");
        assert_eq!(n("%p", &[0]), "0000000000000000");
        assert_eq!(n("%20p|", &[0xABC]), "    0000000000000ABC|");
        assert_eq!(n("%-18p|", &[1]), "0000000000000001  |");
        assert_eq!(w("%p", &[0xdead_beef], 4), "00000000DEADBEEF");
    }

    #[test]
    fn chars() {
        assert_eq!(n("%c", &[b'A' as u64]), "A");
        assert_eq!(n("%c", &[0x141]), "A");
        assert_eq!(n("%3c|", &[b'A' as u64]), "  A|");
        assert_eq!(n("%-3c|", &[b'A' as u64]), "A  |");
        assert_eq!(n("%lc", &[0xE9]), "é");
        assert_eq!(n("%C", &[0x20AC]), "€");
        assert_eq!(n("%wc", &[0x20AC]), "€");
        assert_eq!(n("%hc", &[b'h' as u64]), "h");
        assert_eq!(n("%lc", &[0xD800]), "?");
        assert_eq!(w("%c", &[0x20AC], 4), "€");
        assert_eq!(w("%c", &[b'x' as u64], 0), "x");
        assert_eq!(w("%C", &[0x20AC], 0), "€");
        assert_eq!(w("%C", &[b'y' as u64], 4), "y");
        assert_eq!(w("%hc", &[b'z' as u64], 4), "z");
        assert_eq!(w("%lc", &[0x20AC], 0), "€");
        let a = Args(vec![0]);
        let mut va = a.va();
        assert_eq!(unsafe { format_narrow(b"a%cb", &mut va, 0) }, b"a\0b");
    }

    #[test]
    fn strings_narrow() {
        let s = b"hello\0";
        let p = s.as_ptr() as u64;
        assert_eq!(n("%s", &[p]), "hello");
        assert_eq!(n("%hs", &[p]), "hello");
        assert_eq!(n("%-8s|", &[p]), "hello   |");
        assert_eq!(n("%8s|", &[p]), "   hello|");
        assert_eq!(n("%.3s", &[p]), "hel");
        assert_eq!(n("%.*s", &[2, p]), "he");
        assert_eq!(n("%6.2s|", &[p]), "    he|");
        assert_eq!(n("%.0s|", &[p]), "|");
        assert_eq!(n("%s", &[0]), "(null)");
        assert_eq!(n("%ls", &[0]), "(null)");
        assert_eq!(n("%.3s", &[0]), "(nu");
        // Precision lets a non-terminated array be read.
        let arr = *b"abcdef";
        assert_eq!(n("%.4s", &[arr.as_ptr() as u64]), "abcd");
        let ws = wz("wïde €");
        let wp = ws.as_ptr() as u64;
        assert_eq!(n("%ls", &[wp]), "wïde €");
        assert_eq!(n("%ws", &[wp]), "wïde €");
        assert_eq!(n("%S", &[wp]), "wïde €");
        assert_eq!(n("%.2ls|", &[wp]), "w|"); // 'ï' is 2 bytes, not split
        assert_eq!(n("%.3ls|", &[wp]), "wï|");
        let bad = [0x41u16, 0xDC00, 0x42, 0];
        assert_eq!(n("%ls", &[bad.as_ptr() as u64]), "A?B");
        let pair = wz("a\u{1F600}");
        assert_eq!(n("%ls", &[pair.as_ptr() as u64]), "a\u{1F600}");
    }

    #[test]
    fn strings_wide() {
        let ns = "narrow é\0".as_bytes();
        let np = ns.as_ptr() as u64;
        let ws = wz("wide");
        let wp = ws.as_ptr() as u64;
        // Legacy (MSVC default): %s is wide, %S and %hs narrow.
        assert_eq!(w("%s", &[wp], 4), "wide");
        assert_eq!(w("%S", &[np], 4), "narrow é");
        assert_eq!(w("%hs", &[np], 4), "narrow é");
        assert_eq!(w("%ls", &[wp], 4), "wide");
        assert_eq!(w("%ws", &[wp], 4), "wide");
        assert_eq!(w("%-6s|", &[wp], 4), "wide  |");
        assert_eq!(w("%6s|", &[wp], 4), "  wide|");
        assert_eq!(w("%.2s", &[wp], 4), "wi");
        // ISO: %s narrow, %ls and %S wide.
        assert_eq!(w("%s", &[np], 0), "narrow é");
        assert_eq!(w("%ls", &[wp], 0), "wide");
        assert_eq!(w("%S", &[wp], 0), "wide");
        assert_eq!(w("%.8s|", &[np], 0), "narrow é|");
        assert_eq!(w("%.7s|", &[np], 0), "narrow |");
        assert_eq!(w("%s", &[0], 4), "(null)");
        let bad = b"a\xFFb\0";
        assert_eq!(w("%s", &[bad.as_ptr() as u64], 0), "a\u{FFFD}b");
        assert_eq!(w("x=%d %#x", &[5, 16], 4), "x=5 0x10");
        // Narrow -> wide with a precision does not split a surrogate pair.
        let emoji = "a\u{1F600}\0".as_bytes();
        assert_eq!(w("%.2s|", &[emoji.as_ptr() as u64], 0), "a|");
        assert_eq!(w("%.3s|", &[emoji.as_ptr() as u64], 0), "a\u{1F600}|");
    }

    #[test]
    fn floats_fixed() {
        assert_eq!(n("%f", &[f(1.5)]), "1.500000");
        assert_eq!(n("%5.2f", &[f(1.23456)]), " 1.23");
        assert_eq!(n("%.0f", &[f(2.5)]), "2");
        assert_eq!(n("%.0f", &[f(3.5)]), "4");
        assert_eq!(n("%#.0f", &[f(3.0)]), "3.");
        assert_eq!(n("%+.1f", &[f(2.0)]), "+2.0");
        assert_eq!(n("% .1f", &[f(2.0)]), " 2.0");
        assert_eq!(n("%08.2f", &[f(-3.5)]), "-0003.50");
        assert_eq!(n("%+08.2f", &[f(3.5)]), "+0003.50");
        assert_eq!(n("%-8.2f|", &[f(3.5)]), "3.50    |");
        assert_eq!(n("%F", &[f(1.0)]), "1.000000");
        assert_eq!(n("%f", &[f(-0.0)]), "-0.000000");
        assert_eq!(n("%.2f", &[f(0.125)]), "0.12");
        assert_eq!(n("%.20f", &[f(0.1)]), "0.10000000000000000555");
        assert_eq!(n("%f", &[f(1e300)]).len(), 301 + 7);
        assert_eq!(n("%Lf %lf", &[f(1.0), f(2.0)]), "1.000000 2.000000");
        assert_eq!(n("%*.*f", &[8, 1, f(1.25)]), "     1.2");
        assert_eq!(w("%5.2f", &[f(1.23456)], 4), " 1.23");
    }

    #[test]
    fn floats_exp_and_g() {
        assert_eq!(n("%e", &[f(12345.678)]), "1.234568e+04");
        assert_eq!(n("%E", &[f(0.000123)]), "1.230000E-04");
        assert_eq!(n("%08.3e", &[f(1.5)]), "1.500e+00");
        assert_eq!(n("%012.3e", &[f(-1.5)]), "-001.500e+00");
        assert_eq!(n("%.0e", &[f(5e10)]), "5e+10");
        assert_eq!(n("%#.0e", &[f(5e10)]), "5.e+10");
        assert_eq!(n("%e", &[f(1e100)]), "1.000000e+100");
        assert_eq!(n_opts("%e", &[f(1.5)], 0x10), "1.500000e+000");
        assert_eq!(n_opts("%E", &[f(1e-5)], 0x10), "1.000000E-005");
        assert_eq!(n_opts("%e", &[f(1e100)], 0x10), "1.000000e+100");
        assert_eq!(n_opts("%12.1e|", &[f(1.5)], 0x10), "    1.5e+000|");
        assert_eq!(n_opts("%g", &[f(1e20)], 0x10), "1e+020");
        assert_eq!(n_opts("%g", &[f(100.0)], 0x10), "100");
        assert_eq!(n("%g", &[f(100.0)]), "100");
        assert_eq!(n("%g", &[f(0.0001)]), "0.0001");
        assert_eq!(n("%g", &[f(0.00001)]), "1e-05");
        assert_eq!(n("%g", &[f(1.5)]), "1.5");
        assert_eq!(n("%g", &[f(1234567.0)]), "1.23457e+06");
        assert_eq!(n("%G", &[f(1e-10)]), "1E-10");
        assert_eq!(n("%#g", &[f(1.5)]), "1.50000");
        assert_eq!(n("%.3g", &[f(1.23456)]), "1.23");
        assert_eq!(n("%.0g", &[f(3.7)]), "4");
        assert_eq!(n("%10.4g|", &[f(1.23456)]), "     1.235|");
        assert_eq!(n("%g", &[f(0.0)]), "0");
    }

    #[test]
    fn floats_hex() {
        assert_eq!(n("%a", &[f(3.0)]), "0x1.8000000000000p+1");
        assert_eq!(n("%A", &[f(3.0)]), "0X1.8000000000000P+1");
        assert_eq!(n("%a", &[f(1.0)]), "0x1.0000000000000p+0");
        assert_eq!(n("%a", &[f(-0.5)]), "-0x1.0000000000000p-1");
        assert_eq!(n("%a", &[f(0.0)]), "0x0.0000000000000p+0");
        assert_eq!(n("%.1a", &[f(3.0)]), "0x1.8p+1");
        assert_eq!(n("%.0a", &[f(1.5)]), "0x2p+0");
        assert_eq!(n("%.2a", &[f(1.0 + 3.0 / 1024.0)]), "0x1.01p+0");
        assert_eq!(n("%012.1a", &[f(3.0)]), "0x00001.8p+1");
        assert_eq!(n("%+.1a", &[f(3.0)]), "+0x1.8p+1");
    }

    #[test]
    fn inf_nan() {
        assert_eq!(n("%f", &[f(f64::INFINITY)]), "inf");
        assert_eq!(n("%f", &[f(f64::NEG_INFINITY)]), "-inf");
        assert_eq!(n("%F", &[f(f64::INFINITY)]), "INF");
        assert_eq!(n("%E", &[f(f64::NEG_INFINITY)]), "-INF");
        assert_eq!(n("%+f", &[f(f64::INFINITY)]), "+inf");
        assert_eq!(n("%6f|", &[f(f64::INFINITY)]), "   inf|");
        assert_eq!(n("%06f|", &[f(f64::INFINITY)]), "   inf|");
        assert_eq!(n("%-6e|", &[f(f64::INFINITY)]), "inf   |");
        assert_eq!(n("%.2f", &[f(f64::INFINITY)]), "inf");
        assert_eq!(n("%f", &[0x7FF8_0000_0000_0000]), "nan");
        assert_eq!(n("%f", &[0xFFF8_0000_0000_0000]), "-nan(ind)");
        assert_eq!(n("%G", &[0xFFF8_0000_0000_0000]), "-NAN(IND)");
        assert_eq!(n("%e", &[0xFFF8_0000_0000_0001]), "-nan");
        assert_eq!(n("%f", &[0x7FF0_0000_0000_0001]), "nan(snan)");
        assert_eq!(n("%f", &[0xFFF0_0000_0000_0001]), "-nan(snan)");
        assert_eq!(n("%F", &[0x7FF4_0000_0000_0000]), "NAN(SNAN)");
        assert_eq!(n("%a", &[f(f64::INFINITY)]), "inf");
        assert_eq!(w("%f", &[0xFFF8_0000_0000_0000], 4), "-nan(ind)");
    }

    #[test]
    fn invalid_and_n_stop() {
        let mut count = 0i32;
        assert_eq!(n("ab%ncd", &[&mut count as *mut i32 as u64]), "ab");
        assert_eq!(count, 0);
        assert_eq!(n("x%qy", &[]), "x");
        assert_eq!(n("trailing %", &[]), "trailing ");
        assert_eq!(n("trailing %5l", &[]), "trailing ");
    }

    #[test]
    fn mixed() {
        let s = b"str\0";
        assert_eq!(
            n("[%d|%s|%.2f|%c|%x]", &[-1i64 as u64, s.as_ptr() as u64, f(2.346), b'q' as u64, 0xbeef]),
            "[-1|str|2.35|q|beef]"
        );
        assert_eq!(n("%05s|", &[s.as_ptr() as u64]), "00str|");
    }
}
