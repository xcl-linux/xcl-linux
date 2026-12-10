//! System information, debugging, pointer encoding, versions.

#![allow(non_snake_case)]

pub extern "win64" fn IsDebuggerPresent() -> u32 {
    0
}

pub extern "win64" fn DebugBreak() {
    // SAFETY: a breakpoint, as on Windows (raised as an exception).
    unsafe { core::arch::asm!("int3") };
}

pub extern "win64" fn IsProcessorFeaturePresent(f: u32) -> u32 {
    u32::from(match f {
        // PF_FASTFAIL_AVAILABLE, compare-exchange 128, SSE/SSE2/SSE3,
        // RDTSC, NX, XSAVE, SSSE3, SSE4.1/4.2.
        23 | 14 | 6 | 10 | 13 | 8 | 12 | 17 | 36 | 37 | 38 => true,
        39 => std::arch::is_x86_feature_detected!("avx"),
        40 => std::arch::is_x86_feature_detected!("avx2"),
        41 => std::arch::is_x86_feature_detected!("avx512f"),
        _ => false,
    })
}

static COOKIE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

fn cookie() -> usize {
    *COOKIE.get_or_init(|| {
        let t = super::time::qpc() as usize;
        (t ^ (t >> 17) ^ 0x5bd1_e995_9e37_79b9) | 1
    })
}

pub extern "win64" fn EncodePointer(p: usize) -> usize {
    (p ^ cookie()).rotate_right((cookie() & 63) as u32)
}

pub extern "win64" fn DecodePointer(p: usize) -> usize {
    p.rotate_left((cookie() & 63) as u32) ^ cookie()
}

pub unsafe extern "win64" fn OutputDebugStringA(s: *const u8) {
    if std::env::var_os("XEL_DEBUG_STRINGS").is_some() {
        // SAFETY: the title's string.
        eprintln!("[debug] {}", unsafe { super::astr(s) }.trim_end());
    }
}

pub unsafe extern "win64" fn OutputDebugStringW(s: *const u16) {
    if std::env::var_os("XEL_DEBUG_STRINGS").is_some() {
        // SAFETY: the title's string.
        eprintln!("[debug] {}", unsafe { super::wstr(s) }.trim_end());
    }
}

/// `SYSTEM_INFO`, 48 bytes.
pub extern "win64" fn GetSystemInfo(out: *mut u8) {
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get()) as u32;
    // SAFETY: the caller's structure.
    unsafe {
        std::ptr::write_bytes(out, 0, 48);
        *(out as *mut u16) = 9; // PROCESSOR_ARCHITECTURE_AMD64
        *(out.add(4) as *mut u32) = 4096;
        *(out.add(8) as *mut usize) = 0x10000;
        *(out.add(16) as *mut usize) = 0x7fff_fffe_ffff;
        *(out.add(24) as *mut usize) = if cpus >= 64 { usize::MAX } else { (1usize << cpus) - 1 };
        *(out.add(32) as *mut u32) = cpus;
        *(out.add(36) as *mut u32) = 8664;
        *(out.add(40) as *mut u32) = 0x10000;
        *(out.add(44) as *mut u16) = 6;
    }
}

pub extern "win64" fn GetNativeSystemInfo(out: *mut u8) {
    GetSystemInfo(out)
}

/// `MEMORYSTATUSEX`, 64 bytes.
pub extern "win64" fn GlobalMemoryStatusEx(out: *mut u64) -> u32 {
    // SAFETY: sysinfo(2), then the caller's structure.
    unsafe {
        let mut si: libc::sysinfo = std::mem::zeroed();
        libc::sysinfo(&mut si);
        let unit = si.mem_unit.max(1) as u64;
        let total = si.totalram as u64 * unit;
        let free = (si.freeram as u64 + si.bufferram as u64) * unit;
        *(out as *mut u32) = 64;
        *(out as *mut u32).add(1) = ((total - free) * 100 / total.max(1)) as u32;
        *out.add(1) = total;
        *out.add(2) = free;
        *out.add(3) = total + si.totalswap as u64 * unit;
        *out.add(4) = free + si.freeswap as u64 * unit;
        *out.add(5) = 0x7fff_fffe_0000;
        *out.add(6) = 0x7fff_0000_0000;
        *out.add(7) = 0;
    }
    1
}

/// Windows 10 22H2 as far as versions go.
fn fill_version(out: *mut u32) {
    // SAFETY: `OSVERSIONINFO(EX)W`: size, major, minor, build, platform.
    unsafe {
        *out.add(1) = 10;
        *out.add(2) = 0;
        *out.add(3) = 19045;
        *out.add(4) = 2;
    }
}

pub extern "win64" fn GetVersionExW(out: *mut u32) -> u32 {
    fill_version(out);
    1
}

pub extern "win64" fn RtlGetVersion(out: *mut u32) -> u32 {
    fill_version(out);
    0
}
