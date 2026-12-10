//! Time: performance counter at 10 MHz from `CLOCK_MONOTONIC`, file times
//! (100 ns since 1601), system time in UTC.

#![allow(non_snake_case)]

const EPOCH_DIFF: u64 = 11_644_473_600;

fn clock(id: libc::clockid_t) -> (u64, u64) {
    // SAFETY: plain clock read.
    let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
    unsafe { libc::clock_gettime(id, &mut ts) };
    (ts.tv_sec as u64, ts.tv_nsec as u64)
}

pub fn qpc() -> u64 {
    let (s, ns) = clock(libc::CLOCK_MONOTONIC);
    s * 10_000_000 + ns / 100
}

pub fn filetime_now() -> u64 {
    let (s, ns) = clock(libc::CLOCK_REALTIME);
    (s + EPOCH_DIFF) * 10_000_000 + ns / 100
}

pub extern "win64" fn QueryPerformanceCounter(out: *mut u64) -> u32 {
    // SAFETY: the caller's out parameter.
    unsafe { *out = qpc() };
    1
}

pub extern "win64" fn QueryPerformanceFrequency(out: *mut u64) -> u32 {
    // SAFETY: the caller's out parameter.
    unsafe { *out = 10_000_000 };
    1
}

pub extern "win64" fn GetSystemTimeAsFileTime(out: *mut u64) {
    // SAFETY: `FILETIME`, 8 bytes (4-aligned).
    unsafe { out.write_unaligned(filetime_now()) };
}

pub extern "win64" fn GetSystemTimePreciseAsFileTime(out: *mut u64) {
    GetSystemTimeAsFileTime(out)
}

pub extern "win64" fn GetTickCount64() -> u64 {
    let (s, ns) = clock(libc::CLOCK_MONOTONIC);
    s * 1000 + ns / 1_000_000
}

pub extern "win64" fn GetTickCount() -> u32 {
    GetTickCount64() as u32
}

/// `SYSTEMTIME` from a file time.
pub fn system_time(ft: u64) -> [u16; 8] {
    let ms_total = ft / 10_000;
    let secs = (ms_total / 1000) as i64 - EPOCH_DIFF as i64;
    let ms = (ms_total % 1000) as u16;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    // Civil from days (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    let dow = (days + 4).rem_euclid(7);
    [y as u16, m as u16, dow as u16, d as u16, (rem / 3600) as u16, (rem % 3600 / 60) as u16, (rem % 60) as u16, ms]
}

pub fn file_time(st: &[u16; 8]) -> u64 {
    let (y, m, d) = (st[0] as i64, st[1] as i64, st[3] as i64);
    let y2 = if m <= 2 { y - 1 } else { y };
    let era = y2.div_euclid(400);
    let yoe = y2 - era * 400;
    let mp = if m > 2 { m - 3 } else { m + 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    let secs = days * 86_400 + st[4] as i64 * 3600 + st[5] as i64 * 60 + st[6] as i64 + EPOCH_DIFF as i64;
    secs as u64 * 10_000_000 + st[7] as u64 * 10_000
}

pub extern "win64" fn GetSystemTime(out: *mut [u16; 8]) {
    // SAFETY: the caller's `SYSTEMTIME`.
    unsafe { out.write_unaligned(system_time(filetime_now())) };
}

pub extern "win64" fn GetLocalTime(out: *mut [u16; 8]) {
    GetSystemTime(out)
}

pub extern "win64" fn FileTimeToSystemTime(ft: *const u64, out: *mut [u16; 8]) -> u32 {
    // SAFETY: the caller's structures.
    unsafe { out.write_unaligned(system_time(ft.read_unaligned())) };
    1
}

pub extern "win64" fn SystemTimeToFileTime(st: *const [u16; 8], out: *mut u64) -> u32 {
    // SAFETY: the caller's structures.
    unsafe { out.write_unaligned(file_time(&st.read_unaligned())) };
    1
}

pub extern "win64" fn GetTimeZoneInformation(out: *mut u8) -> u32 {
    // SAFETY: `TIME_ZONE_INFORMATION`, 172 bytes: UTC.
    unsafe { std::ptr::write_bytes(out, 0, 172) };
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_time_round_trips() {
        // 2026-12-04 13:45:06.789 UTC, a Friday.
        let st = [2026, 12, 5, 4, 13, 45, 6, 789];
        let ft = file_time(&st);
        assert_eq!(system_time(ft), st);
        // The epoch of FILETIME.
        assert_eq!(system_time(0), [1601, 1, 1, 1, 0, 0, 0, 0]);
    }
}
