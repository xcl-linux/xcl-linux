//! Time: `time`, `gmtime`, `mktime`, `strftime` and the names msvcp140's
//! time facets ask for. The time zone is UTC (as the console's default).

use std::cell::Cell;

use crate::rt::{invalid, EINVAL};

/// `struct tm`.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Tm {
    pub sec: i32,
    pub min: i32,
    pub hour: i32,
    pub mday: i32,
    pub mon: i32,
    pub year: i32,
    pub wday: i32,
    pub yday: i32,
    pub isdst: i32,
}

fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

pub fn tm_of(t: i64) -> Tm {
    let days = t.div_euclid(86_400);
    let rem = t.rem_euclid(86_400);
    let (y, m, d) = civil_from_days(days);
    Tm {
        sec: (rem % 60) as i32,
        min: (rem / 60 % 60) as i32,
        hour: (rem / 3600) as i32,
        mday: d as i32,
        mon: m as i32 - 1,
        year: y as i32 - 1900,
        wday: (days + 4).rem_euclid(7) as i32,
        yday: (days - days_from_civil(y, 1, 1)) as i32,
        isdst: 0,
    }
}

/// Seconds since 1970 of a (possibly out-of-range) `tm`.
pub fn time_of(tm: &Tm) -> i64 {
    let mon = tm.mon as i64;
    let y = tm.year as i64 + 1900 + mon.div_euclid(12);
    let m = mon.rem_euclid(12) + 1;
    let days = days_from_civil(y, m, 1) + tm.mday as i64 - 1;
    days * 86_400 + tm.hour as i64 * 3600 + tm.min as i64 * 60 + tm.sec as i64
}

pub fn now() -> (i64, u32) {
    let d = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
    (d.as_secs() as i64, d.subsec_nanos())
}

pub unsafe extern "win64" fn _time64(out: *mut i64) -> i64 {
    let t = now().0;
    if !out.is_null() {
        // SAFETY: the caller's out parameter.
        unsafe { *out = t };
    }
    t
}

pub unsafe extern "win64" fn _time32(out: *mut i32) -> i32 {
    let t = now().0 as i32;
    if !out.is_null() {
        // SAFETY: the caller's out parameter.
        unsafe { *out = t };
    }
    t
}

thread_local! {
    static TM: Cell<Tm> = const { Cell::new(Tm { sec: 0, min: 0, hour: 0, mday: 0, mon: 0, year: 0, wday: 0, yday: 0, isdst: 0 }) };
}

fn valid_time(t: i64) -> bool {
    // 1970 to 3000-12-31 23:59:59, as the UCRT.
    (0..=32_535_215_999).contains(&t)
}

pub unsafe extern "win64" fn _gmtime64_s(out: *mut Tm, t: *const i64) -> i32 {
    if out.is_null() || t.is_null() {
        return invalid(EINVAL);
    }
    // SAFETY: the caller's pointers.
    let t = unsafe { *t };
    if !valid_time(t) {
        // SAFETY: as above.
        unsafe { *out = Tm { sec: -1, min: -1, hour: -1, mday: -1, mon: -1, year: -1, wday: -1, yday: -1, isdst: -1 } };
        return invalid(EINVAL);
    }
    // SAFETY: as above.
    unsafe { *out = tm_of(t) };
    0
}

pub unsafe extern "win64" fn _localtime64_s(out: *mut Tm, t: *const i64) -> i32 {
    // SAFETY: as above (UTC).
    unsafe { _gmtime64_s(out, t) }
}

pub unsafe extern "win64" fn _gmtime64(t: *const i64) -> *mut Tm {
    // SAFETY: the caller's time.
    if t.is_null() || !valid_time(unsafe { *t }) {
        return std::ptr::null_mut();
    }
    // SAFETY: as above.
    TM.with(|c| c.set(tm_of(unsafe { *t })));
    TM.with(|c| c.as_ptr())
}

pub unsafe extern "win64" fn _localtime64(t: *const i64) -> *mut Tm {
    // SAFETY: as above.
    unsafe { _gmtime64(t) }
}

pub unsafe extern "win64" fn _gmtime32_s(out: *mut Tm, t: *const i32) -> i32 {
    // SAFETY: the caller's time.
    let t64 = unsafe { *t } as i64;
    // SAFETY: as above.
    unsafe { _gmtime64_s(out, &t64) }
}

pub unsafe extern "win64" fn _localtime32_s(out: *mut Tm, t: *const i32) -> i32 {
    // SAFETY: as above.
    unsafe { _gmtime32_s(out, t) }
}

/// `mktime`/`_mkgmtime`: normalizes the fields and returns the time.
pub unsafe extern "win64" fn _mkgmtime64(tm: *mut Tm) -> i64 {
    if tm.is_null() {
        invalid(EINVAL);
        return -1;
    }
    // SAFETY: the caller's struct.
    let t = time_of(unsafe { &*tm });
    if !valid_time(t) {
        return -1;
    }
    // SAFETY: as above.
    unsafe { *tm = tm_of(t) };
    t
}

pub unsafe extern "win64" fn _mktime64(tm: *mut Tm) -> i64 {
    // SAFETY: as above (UTC).
    unsafe { _mkgmtime64(tm) }
}

pub unsafe extern "win64" fn _mktime32(tm: *mut Tm) -> i32 {
    // SAFETY: as above.
    let t = unsafe { _mkgmtime64(tm) };
    if t > i32::MAX as i64 { -1 } else { t as i32 }
}

pub extern "win64" fn _difftime64(a: i64, b: i64) -> f64 {
    (a - b) as f64
}

pub extern "win64" fn _difftime32(a: i32, b: i32) -> f64 {
    (a as i64 - b as i64) as f64
}

/// `struct __timeb64`.
#[repr(C)]
pub struct Timeb64 {
    time: i64,
    millitm: u16,
    timezone: i16,
    dstflag: i16,
}

pub unsafe extern "win64" fn _ftime64_s(out: *mut Timeb64) -> i32 {
    if out.is_null() {
        return invalid(EINVAL);
    }
    let (s, ns) = now();
    // SAFETY: the caller's struct.
    unsafe { out.write_unaligned(Timeb64 { time: s, millitm: (ns / 1_000_000) as u16, timezone: 0, dstflag: 0 }) };
    0
}

pub unsafe extern "win64" fn _ftime64(out: *mut Timeb64) {
    // SAFETY: as above.
    unsafe { _ftime64_s(out) };
}

/// `struct _timespec64`.
#[repr(C)]
pub struct Timespec64 {
    sec: i64,
    nsec: i32,
}

pub unsafe extern "win64" fn _timespec64_get(ts: *mut Timespec64, base: i32) -> i32 {
    if ts.is_null() || base != 1 {
        return 0;
    }
    let (s, ns) = now();
    // SAFETY: the caller's struct.
    unsafe { ts.write_unaligned(Timespec64 { sec: s, nsec: ns as i32 }) };
    base
}

pub unsafe extern "win64" fn timespec_get(ts: *mut Timespec64, base: i32) -> i32 {
    // SAFETY: as above.
    unsafe { _timespec64_get(ts, base) }
}

static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();

/// Starts `clock()` (at process start, as the CRT's).
pub fn start_clock() {
    START.get_or_init(std::time::Instant::now);
}

pub extern "win64" fn clock() -> i32 {
    START.get_or_init(std::time::Instant::now).elapsed().as_millis() as i32
}

static TIMEZONE: i32 = 0;
static DAYLIGHT: i32 = 0;
static DSTBIAS: i32 = 0;

pub extern "win64" fn _tzset() {}

pub unsafe extern "win64" fn _get_timezone(out: *mut i32) -> i32 {
    // SAFETY: the caller's out parameter.
    unsafe { *out = 0 };
    0
}

pub unsafe extern "win64" fn _get_daylight(out: *mut i32) -> i32 {
    // SAFETY: the caller's out parameter.
    unsafe { *out = 0 };
    0
}

pub unsafe extern "win64" fn _get_dstbias(out: *mut i32) -> i32 {
    // SAFETY: the caller's out parameter.
    unsafe { *out = 0 };
    0
}

pub extern "win64" fn __timezone() -> *const i32 {
    &TIMEZONE
}

pub extern "win64" fn __daylight() -> *const i32 {
    &DAYLIGHT
}

pub extern "win64" fn __dstbias() -> *const i32 {
    &DSTBIAS
}

// --- Names and strftime ----------------------------------------------------------------

const DAYS: [&str; 7] = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
const MONTHS: [&str; 12] =
    ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];

fn abbr(s: &str) -> &str {
    &s[..3]
}

/// `strftime` in the "C" locale.
pub fn strftime_text(fmt: &[u32], tm: &Tm) -> Vec<u32> {
    let mut out = String::new();
    let mut i = 0;
    let at = |i: usize| fmt.get(i).and_then(|&c| char::from_u32(c));
    while i < fmt.len() {
        let c = at(i).unwrap_or('?');
        if c != '%' {
            out.push(c);
            i += 1;
            continue;
        }
        i += 1;
        // `#`: no leading zeros (and long forms for %c %x).
        let alt = at(i) == Some('#');
        if alt {
            i += 1;
        }
        let Some(conv) = at(i) else { break };
        i += 1;
        let num = |v: i32, w: usize| if alt { v.to_string() } else { format!("{v:0w$}") };
        let wday = tm.wday.rem_euclid(7) as usize;
        let mon = tm.mon.rem_euclid(12) as usize;
        let year = tm.year as i64 + 1900;
        let hour12 = if tm.hour % 12 == 0 { 12 } else { tm.hour % 12 };
        // ISO 8601 week-based year and week.
        let iso = || {
            let wd = (tm.wday + 6).rem_euclid(7);
            let mut y = year;
            let mut w = (tm.yday - wd + 10) / 7;
            if w < 1 {
                y -= 1;
                let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
                let pyday = tm.yday + if leap { 366 } else { 365 };
                w = (pyday - wd + 10) / 7;
            } else {
                let leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
                if w > 52 && tm.yday - wd + 10 >= (if leap { 366 } else { 365 }) + 7 {
                    y += 1;
                    w = 1;
                }
            }
            (y, w)
        };
        match conv {
            'a' => out.push_str(abbr(DAYS[wday])),
            'A' => out.push_str(DAYS[wday]),
            'b' | 'h' => out.push_str(abbr(MONTHS[mon])),
            'B' => out.push_str(MONTHS[mon]),
            'c' => {
                if alt {
                    out.push_str(&format!("{}, {} {:02}, {} {:02}:{:02}:{:02}", DAYS[wday], MONTHS[mon], tm.mday, year, tm.hour, tm.min, tm.sec));
                } else {
                    out.push_str(&format!("{:02}/{:02}/{:02} {:02}:{:02}:{:02}", tm.mon + 1, tm.mday, year.rem_euclid(100), tm.hour, tm.min, tm.sec));
                }
            }
            'C' => out.push_str(&num((year / 100) as i32, 2)),
            'd' => out.push_str(&num(tm.mday, 2)),
            'D' => out.push_str(&format!("{:02}/{:02}/{:02}", tm.mon + 1, tm.mday, year.rem_euclid(100))),
            'e' => out.push_str(&format!("{:2}", tm.mday)),
            'F' => out.push_str(&format!("{year:04}-{:02}-{:02}", tm.mon + 1, tm.mday)),
            'g' => out.push_str(&num((iso().0 % 100) as i32, 2)),
            'G' => out.push_str(&iso().0.to_string()),
            'H' => out.push_str(&num(tm.hour, 2)),
            'I' => out.push_str(&num(hour12, 2)),
            'j' => out.push_str(&num(tm.yday + 1, 3)),
            'm' => out.push_str(&num(tm.mon + 1, 2)),
            'M' => out.push_str(&num(tm.min, 2)),
            'n' => out.push('\n'),
            'p' => out.push_str(if tm.hour < 12 { "AM" } else { "PM" }),
            'r' => out.push_str(&format!("{hour12:02}:{:02}:{:02} {}", tm.min, tm.sec, if tm.hour < 12 { "AM" } else { "PM" })),
            'R' => out.push_str(&format!("{:02}:{:02}", tm.hour, tm.min)),
            'S' => out.push_str(&num(tm.sec, 2)),
            't' => out.push('\t'),
            'T' | 'X' => out.push_str(&format!("{:02}:{:02}:{:02}", tm.hour, tm.min, tm.sec)),
            'u' => out.push_str(&(if wday == 0 { 7 } else { wday }).to_string()),
            'U' => out.push_str(&num((tm.yday + 7 - tm.wday) / 7, 2)),
            'V' => out.push_str(&num(iso().1, 2)),
            'w' => out.push_str(&wday.to_string()),
            'W' => out.push_str(&num((tm.yday + 7 - (tm.wday + 6) % 7) / 7, 2)),
            'x' => {
                if alt {
                    out.push_str(&format!("{}, {} {:02}, {}", DAYS[wday], MONTHS[mon], tm.mday, year));
                } else {
                    out.push_str(&format!("{:02}/{:02}/{:02}", tm.mon + 1, tm.mday, year.rem_euclid(100)));
                }
            }
            'y' => out.push_str(&num(year.rem_euclid(100) as i32, 2)),
            'Y' => out.push_str(&year.to_string()),
            'z' => out.push_str("+0000"),
            'Z' => out.push_str("UTC"),
            '%' => out.push('%'),
            other => {
                // Unknown: the CRT reports it; we keep the text.
                out.push('%');
                out.push(other);
            }
        }
    }
    out.chars().map(|c| c as u32).collect()
}

/// Writes the result into a buffer of `max` units: the count without the
/// NUL, or 0 when it does not fit.
unsafe fn put_ftime<T: Copy>(dst: *mut T, max: usize, text: &[T], nul: T) -> usize {
    if dst.is_null() || text.len() + 1 > max {
        if !dst.is_null() && max > 0 {
            // SAFETY: inside `max`.
            unsafe { *dst = nul };
        }
        return 0;
    }
    // SAFETY: fits.
    unsafe {
        std::ptr::copy_nonoverlapping(text.as_ptr(), dst, text.len());
        *dst.add(text.len()) = nul;
    }
    text.len()
}

pub unsafe extern "win64" fn strftime(dst: *mut u8, max: usize, fmt: *const u8, tm: *const Tm) -> usize {
    if fmt.is_null() || tm.is_null() {
        invalid(EINVAL);
        return 0;
    }
    // SAFETY: the title's format and struct.
    let f: Vec<u32> = unsafe { crate::string::bytes(fmt) }.iter().map(|&b| b as u32).collect();
    // SAFETY: as above.
    let s = String::from_iter(strftime_text(&f, unsafe { &*tm }).into_iter().filter_map(char::from_u32));
    let b = if crate::locale::utf8() { s.into_bytes() } else { s.chars().map(|c| if (c as u32) < 256 { c as u8 } else { b'?' }).collect() };
    // SAFETY: the title's buffer.
    unsafe { put_ftime(dst, max, &b, 0) }
}

pub unsafe extern "win64" fn _Strftime(dst: *mut u8, max: usize, fmt: *const u8, tm: *const Tm, _names: usize) -> usize {
    // SAFETY: as above.
    unsafe { strftime(dst, max, fmt, tm) }
}

pub unsafe extern "win64" fn wcsftime(dst: *mut u16, max: usize, fmt: *const u16, tm: *const Tm) -> usize {
    if fmt.is_null() || tm.is_null() {
        invalid(EINVAL);
        return 0;
    }
    // SAFETY: the title's format and struct.
    let f: Vec<u32> = unsafe { crate::string::units(fmt) }.iter().map(|&b| b as u32).collect();
    // SAFETY: as above.
    let s = String::from_iter(strftime_text(&f, unsafe { &*tm }).into_iter().filter_map(char::from_u32));
    let w: Vec<u16> = s.encode_utf16().collect();
    // SAFETY: the title's buffer.
    unsafe { put_ftime(dst, max, &w, 0) }
}

pub unsafe extern "win64" fn _Wcsftime(dst: *mut u16, max: usize, fmt: *const u16, tm: *const Tm, _names: usize) -> usize {
    // SAFETY: as above.
    unsafe { wcsftime(dst, max, fmt, tm) }
}

fn malloc_bytes(b: &[u8]) -> usize {
    let p = crate::rt::malloc(b.len());
    // SAFETY: a fresh block.
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), p as *mut u8, b.len()) };
    p
}

fn days_text() -> String {
    DAYS.iter().map(|d| format!(":{}:{d}", abbr(d))).collect()
}

fn months_text() -> String {
    MONTHS.iter().map(|m| format!(":{}:{m}", abbr(m))).collect()
}

pub extern "win64" fn _Getdays() -> usize {
    malloc_bytes(format!("{}\0", days_text()).as_bytes())
}

pub extern "win64" fn _Getmonths() -> usize {
    malloc_bytes(format!("{}\0", months_text()).as_bytes())
}

fn wide_bytes(s: &str) -> Vec<u8> {
    s.encode_utf16().chain([0]).flat_map(|u| u.to_le_bytes()).collect()
}

pub extern "win64" fn _W_Getdays() -> usize {
    malloc_bytes(&wide_bytes(&days_text()))
}

pub extern "win64" fn _W_Getmonths() -> usize {
    malloc_bytes(&wide_bytes(&months_text()))
}

/// `__crt_lc_time_data` for "C", in one block with its strings (freed
/// with `free` by the caller).
pub fn time_names() -> Vec<u8> {
    let mut strs: Vec<String> = Vec::new();
    strs.extend(DAYS.iter().map(|d| abbr(d).to_string()));
    strs.extend(DAYS.iter().map(|d| d.to_string()));
    strs.extend(MONTHS.iter().map(|m| abbr(m).to_string()));
    strs.extend(MONTHS.iter().map(|m| m.to_string()));
    strs.push("AM".into());
    strs.push("PM".into());
    strs.push("MM/dd/yy".into());
    strs.push("dddd, MMMM dd, yyyy".into());
    strs.push("HH:mm:ss".into());
    // 43 narrow pointers, caltype + refcount, 43 wide pointers + the
    // locale name.
    const HEAD: usize = 43 * 8 + 8 + 44 * 8;
    let mut block = vec![0u8; HEAD];
    let mut narrow_off = Vec::new();
    for s in &strs {
        narrow_off.push(block.len());
        block.extend_from_slice(s.as_bytes());
        block.push(0);
    }
    while block.len() % 2 != 0 {
        block.push(0);
    }
    let mut wide_off = Vec::new();
    for s in strs.iter().chain(std::iter::once(&String::new())) {
        wide_off.push(block.len());
        block.extend(wide_bytes(s));
    }
    // Offsets now; made into pointers by the caller once the block lives.
    for (i, o) in narrow_off.iter().enumerate() {
        block[i * 8..i * 8 + 8].copy_from_slice(&(*o as u64).to_le_bytes());
    }
    block[344..348].copy_from_slice(&1i32.to_le_bytes());
    for (i, o) in wide_off.iter().enumerate() {
        let at = 352 + i * 8;
        block[at..at + 8].copy_from_slice(&(*o as u64).to_le_bytes());
    }
    block
}

fn gettnames() -> usize {
    let block = time_names();
    let p = malloc_bytes(&block);
    // Offsets → pointers.
    for i in (0..43).chain(44..88) {
        let at = if i < 43 { i * 8 } else { 352 + (i - 44) * 8 };
        // SAFETY: inside the block we just made.
        unsafe {
            let slot = (p + at) as *mut u64;
            *slot += p as u64;
        }
    }
    p
}

pub extern "win64" fn _Gettnames() -> usize {
    gettnames()
}

pub extern "win64" fn _W_Gettnames() -> usize {
    gettnames()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calendar() {
        // 2026-12-04 13:45:06 UTC, a Friday, day 337 of the year.
        let t = 1_796_391_906;
        let tm = tm_of(t);
        assert_eq!((tm.year, tm.mon, tm.mday, tm.hour, tm.min, tm.sec, tm.wday, tm.yday), (126, 11, 4, 13, 45, 6, 5, 337));
        assert_eq!(time_of(&tm), t);
        // Out-of-range fields normalize.
        let mut x = Tm { mday: 32, mon: 11, year: 126, ..Default::default() };
        // SAFETY: our struct.
        unsafe { _mkgmtime64(&mut x) };
        assert_eq!((x.year, x.mon, x.mday), (127, 0, 1));
    }

    #[test]
    fn formats() {
        let tm = tm_of(1_796_391_906);
        let f = |s: &str| {
            let v: Vec<u32> = s.chars().map(|c| c as u32).collect();
            String::from_iter(strftime_text(&v, &tm).into_iter().filter_map(char::from_u32))
        };
        assert_eq!(f("%Y-%m-%d %H:%M:%S"), "2026-12-04 13:45:06");
        assert_eq!(f("%a %A %b %B %p %I %j %#d"), "Fri Friday Dec December PM 01 338 4");
        assert_eq!(f("%c|%x|%X"), "12/04/26 13:45:06|12/04/26|13:45:06");
        assert_eq!(f("%G-W%V-%u"), "2026-W49-5");
    }

    #[test]
    fn names_block() {
        let p = gettnames();
        // SAFETY: the block we just made.
        unsafe {
            let sun = *(p as *const *const u8);
            assert_eq!(std::ffi::CStr::from_ptr(sun as *const _).to_bytes(), b"Sun");
            let dec = *((p + 8 * (7 + 7 + 12 + 11)) as *const *const u8);
            assert_eq!(std::ffi::CStr::from_ptr(dec as *const _).to_bytes(), b"December");
            let wpm = *((p + 352 + 8 * 43) as *const *const u16);
            assert_eq!(*wpm, 0, "the wide locale name is empty");
        }
        crate::rt::free(p);
    }
}
