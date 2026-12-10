//! The PC's memory at startup, and smaller budgets when it is short.
//!
//! The title's memory is a pool of memfd chunks that udmabuf imports into
//! the GPU (`xl_vk::space`): udmabuf pins every page of a chunk, so the
//! title's whole memory (about 13.5 GiB on Series X, which the title takes
//! within seconds of starting) is RAM that cannot be swapped out. On a PC
//! with 16 GB that leaves the kernel nothing to reclaim, and the machine
//! stops instead of swapping (a tester's froze right after the shader
//! warm-up). So, before the title runs ([`check`], from
//! `vk_memory::install`):
//!
//! - `MemAvailable` (and half of `SwapFree`) from `/proc/meminfo` is
//!   compared with what the title and xel-linux need; short of it, the
//!   *low-memory mode* is on, with a warning (`XEL_LOW_MEMORY=1` forces it,
//!   `XEL_LOW_MEMORY=0` keeps it off);
//! - the pool gets a hard limit (`XEL_POOL_LIMIT_MB`, 0: none): RAM the
//!   machine keeps free whatever happens. Past it, the title's allocation
//!   fails (a crash with a message) instead of the machine locking up.
//!   Always set: in the low-memory mode to what is available, else to all
//!   of RAM but 2 GiB;
//! - pool chunks are smaller in the low-memory mode (256 MiB, not 1 GiB:
//!   the last chunk's unused part is pinned too), and never over udmabuf's
//!   `size_limit_mb` (64 by default: a 1 GiB chunk is refused there)
//!   (`XEL_POOL_CHUNK_MB`);
//! - images keep 25 % of the card's memory, not 40 % (spilled images go to
//!   system RAM) (`XEL_VK_IMAGE_MB` still overrides);
//! - staging chunks kept for reuse: 64 MiB, not 256 (`XEL_VK_STAGING_KEEP_MB`);
//! - descriptor heaps (about 330 MiB) go to the card's mappable memory
//!   when it has a large BAR (`XEL_VK_HEAPS=card` forces, any other value
//!   keeps them in system RAM).

use std::sync::OnceLock;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// What xel-linux holds itself besides the title's memory (estimate:
/// descriptor buffers 0.35 GiB, staging, the process's heap, the driver).
const OURS: u64 = 3 * GIB / 2;
/// What the desktop and the kernel keep (estimate).
const KEEP_FREE: u64 = 3 * GIB / 2;
/// The pool limit outside the low-memory mode: all of RAM but this.
const NEVER_PIN: u64 = 2 * GIB;
/// The smallest pool limit set automatically.
const LIMIT_FLOOR: u64 = 2 * GIB;

/// Bytes from `/proc/meminfo`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemInfo {
    pub total: u64,
    pub available: u64,
    pub swap_free: u64,
}

/// `/proc/meminfo`'s `MemTotal`, `MemAvailable` and `SwapFree` (kB).
pub fn parse_meminfo(text: &str) -> Option<MemInfo> {
    let field = |name: &str| {
        text.lines().find_map(|l| {
            let rest = l.strip_prefix(name)?.strip_prefix(':')?;
            rest.split_whitespace().next()?.parse::<u64>().ok().map(|kb| kb * 1024)
        })
    };
    Some(MemInfo { total: field("MemTotal")?, available: field("MemAvailable")?, swap_free: field("SwapFree").unwrap_or(0) })
}

/// The card's memory: its largest device-local heap, and the largest heap
/// the CPU can map that is the card's too (a large BAR: all of it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Heaps {
    pub vram: u64,
    pub bar: u64,
}

/// The budgets chosen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub low: bool,
    /// Bytes the pool may make in chunks (0: none).
    pub pool_limit: u64,
    pub chunk: u64,
    /// Of the card's largest heap, for images.
    pub image_percent: u64,
    pub staging_keep: u64,
    /// `None`: as `XEL_VK_HEAPS` says.
    pub heaps_on_card: Option<bool>,
    /// What was compared: available (with half the swap) against needed.
    pub available: u64,
    pub needed: u64,
}

impl Default for Plan {
    fn default() -> Plan {
        Plan { low: false, pool_limit: 0, chunk: xl_nt::um::CHUNK as u64, image_percent: 40, staging_keep: 256 * MIB, heaps_on_card: None, available: 0, needed: 0 }
    }
}

/// The largest power of two of MiB not over `limit_mb` (udmabuf's
/// `size_limit_mb`), at least 64 KiB.
fn chunk_under(chunk: u64, limit_mb: Option<u64>) -> u64 {
    match limit_mb {
        Some(mb) if mb > 0 && chunk > mb * MIB => (1u64 << (63 - mb.leading_zeros())) * MIB,
        _ => chunk,
    }
}

/// The budgets for `mem` and `heaps`, the title asking for `title` bytes;
/// `env` reads a switch.
pub fn plan(mem: &MemInfo, heaps: &Heaps, title: u64, udmabuf_limit_mb: Option<u64>, env: &dyn Fn(&str) -> Option<String>) -> Plan {
    let num = |name: &str| env(name).and_then(|v| v.trim().parse::<u64>().ok());
    let available = mem.available + mem.swap_free / 2;
    let needed = title + OURS + KEEP_FREE;
    let low = match env("XEL_LOW_MEMORY").as_deref().map(str::trim) {
        Some("1") => true,
        Some("0") => false,
        _ => mem.total != 0 && available < needed,
    };
    let auto_limit = if mem.total == 0 {
        0
    } else if low {
        available.saturating_sub(OURS + KEEP_FREE).max(LIMIT_FLOOR).min(mem.total.saturating_sub(NEVER_PIN))
    } else {
        mem.total.saturating_sub(NEVER_PIN)
    };
    let pool_limit = num("XEL_POOL_LIMIT_MB").map_or(auto_limit, |mb| mb * MIB);
    let chunk = num("XEL_POOL_CHUNK_MB").map_or(if low { 256 * MIB } else { xl_nt::um::CHUNK as u64 }, |mb| mb * MIB);
    let chunk = chunk_under(chunk, udmabuf_limit_mb).clamp(64 << 10, xl_nt::um::CHUNK as u64) & !((64 << 10) - 1);
    let staging_keep = num("XEL_VK_STAGING_KEEP_MB").map_or(if low { 64 * MIB } else { 256 * MIB }, |mb| mb * MIB);
    let heaps_on_card = match env("XEL_VK_HEAPS") {
        Some(v) => Some(v == "card"),
        None if low && heaps.bar >= 2 * GIB => Some(true),
        None => None,
    };
    Plan { low, pool_limit, chunk, image_percent: if low { 25 } else { 40 }, staging_keep, heaps_on_card, available, needed }
}

static PLAN: OnceLock<Plan> = OnceLock::new();

/// The plan [`check`] made (the default budgets before, and in tests).
pub fn current() -> Plan {
    PLAN.get().copied().unwrap_or_default()
}

/// Whether the low-memory mode is on.
pub fn low() -> bool {
    current().low
}

fn heaps_of(gpu: &xl_vk::Gpu) -> Heaps {
    use xl_vk::ash::vk;
    let m = &gpu.memory;
    let heaps = &m.memory_heaps[..m.memory_heap_count as usize];
    let vram = heaps.iter().filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)).map(|h| h.size).max().unwrap_or(0);
    let mappable = vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE;
    let bar = m.memory_types[..m.memory_type_count as usize]
        .iter()
        .filter(|t| t.property_flags.contains(mappable))
        .map(|t| heaps[t.heap_index as usize].size)
        .max()
        .unwrap_or(0);
    Heaps { vram, bar }
}

fn udmabuf_limit_mb() -> Option<u64> {
    std::fs::read_to_string("/sys/module/udmabuf/parameters/size_limit_mb").ok()?.trim().parse().ok()
}

/// Reads the PC's memory and the card's, chooses the budgets, sets the
/// pool's, and says so (a warning when memory is short). Once, before the
/// title's first allocation.
pub fn check(gpu: &xl_vk::Gpu) -> Plan {
    *PLAN.get_or_init(|| {
        let mem = std::fs::read_to_string("/proc/meminfo").ok().and_then(|t| parse_meminfo(&t)).unwrap_or_default();
        let heaps = heaps_of(gpu);
        let (a, b) = crate::console::current().title_memory();
        let title = (a + b) as u64;
        // udmabuf's limit only binds chunks imported by it.
        let by_udmabuf = xl_vk::space::host_memory(gpu).is_ok_and(|m| m == xl_vk::space::HostMemory::Udmabuf);
        let udmabuf = if by_udmabuf { udmabuf_limit_mb() } else { None };
        let plan = plan(&mem, &heaps, title, udmabuf, &|n| std::env::var(n).ok());
        let mb = |b: u64| b >> 20;
        if !xl_nt::um::set_chunk_bytes(plan.chunk as usize) {
            tracing::warn!(chunk_mb = mb(plan.chunk), "memory: pool chunk size not changed (chunks exist already)");
        }
        xl_nt::um::set_pool_limit(plan.pool_limit as usize);
        tracing::info!(
            total_mb = mb(mem.total),
            available_mb = mb(mem.available),
            swap_free_mb = mb(mem.swap_free),
            vram_mb = mb(heaps.vram),
            bar_mb = mb(heaps.bar),
            title_mb = mb(title),
            needed_mb = mb(plan.needed),
            udmabuf_limit_mb = ?udmabuf,
            low = plan.low,
            pool_limit_mb = mb(plan.pool_limit),
            chunk_mb = mb(xl_nt::um::chunk_bytes() as u64),
            image_percent = plan.image_percent,
            staging_keep_mb = mb(plan.staging_keep),
            heaps_on_card = ?plan.heaps_on_card,
            "memory: the PC's and the card's, and the budgets chosen"
        );
        if plan.low {
            tracing::warn!(
                "memory: LOW-MEMORY MODE: {} MiB available (with half the swap) and the title alone takes {} MiB of RAM that \
                 cannot be swapped out (it is shared with the GPU), {} MiB with xel-linux and the desktop. Budgets are smaller, \
                 and title memory stops at {} MiB: past that the title's allocations fail (it may crash) rather than the \
                 machine locking up. Close other programs, or set XEL_POOL_LIMIT_MB / XEL_LOW_MEMORY=0 at your own risk.",
                mb(plan.available),
                mb(title),
                mb(plan.needed),
                mb(plan.pool_limit)
            );
        }
        if let Some(l) = udmabuf
            && l * MIB < plan.chunk.min(xl_nt::um::CHUNK as u64)
        {
            tracing::warn!(size_limit_mb = l, "memory: udmabuf's size_limit_mb is small: pool chunks made smaller to fit");
        }
        plan
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MEMINFO_16: &str = "MemTotal:       16314560 kB\nMemFree:         9000000 kB\nMemAvailable:   12582912 kB\nBuffers:          100 kB\nSwapTotal:       4194304 kB\nSwapFree:        4194304 kB\n";

    fn none(_: &str) -> Option<String> {
        None
    }

    const TITLE: u64 = 27 * GIB / 2;

    #[test]
    fn meminfo_is_read_in_bytes() {
        let m = parse_meminfo(MEMINFO_16).unwrap();
        assert_eq!(m, MemInfo { total: 16314560 * 1024, available: 12 * GIB, swap_free: 4 * GIB });
        assert!(parse_meminfo("MemTotal: 5 kB\n").is_none(), "no MemAvailable");
        let m = parse_meminfo("MemTotal: 1 kB\nMemAvailable: 1 kB\n").unwrap();
        assert_eq!(m.swap_free, 0);
    }

    /// 16 GB: the low-memory mode, with smaller budgets and a pool limit
    /// under what the machine has.
    #[test]
    fn a_16_gb_machine_gets_the_low_memory_mode() {
        let m = parse_meminfo(MEMINFO_16).unwrap();
        let p = plan(&m, &Heaps { vram: 8 * GIB, bar: 256 * MIB }, TITLE, Some(2147483647), &none);
        assert!(p.low);
        assert_eq!(p.chunk, 256 * MIB);
        assert_eq!(p.image_percent, 25);
        assert_eq!(p.staging_keep, 64 * MIB);
        assert_eq!(p.heaps_on_card, None, "a small BAR: heaps stay where they were");
        // 12 GiB + 2 GiB of swap, less 3 GiB.
        assert_eq!(p.pool_limit, 11 * GIB);
        assert!(p.pool_limit < m.total - NEVER_PIN + 1);
        let rebar = plan(&m, &Heaps { vram: 16 * GIB, bar: 16 * GIB }, TITLE, None, &none);
        assert_eq!(rebar.heaps_on_card, Some(true), "a large BAR takes the descriptor heaps");
    }

    /// 64 GB: as before, the pool limit only a guard.
    #[test]
    fn a_large_machine_keeps_the_budgets() {
        let m = MemInfo { total: 64 * GIB, available: 50 * GIB, swap_free: 0 };
        let p = plan(&m, &Heaps { vram: 24 * GIB, bar: 24 * GIB }, TITLE, Some(2147483647), &none);
        assert!(!p.low);
        assert_eq!((p.chunk, p.image_percent, p.staging_keep, p.heaps_on_card), (GIB, 40, 256 * MIB, None));
        assert_eq!(p.pool_limit, 62 * GIB);
    }

    #[test]
    fn switches_override() {
        let m = MemInfo { total: 64 * GIB, available: 50 * GIB, swap_free: 0 };
        let h = Heaps { vram: 24 * GIB, bar: 24 * GIB };
        let env = |n: &str| match n {
            "XEL_LOW_MEMORY" => Some("1".into()),
            "XEL_POOL_LIMIT_MB" => Some("0".into()),
            "XEL_POOL_CHUNK_MB" => Some("128".into()),
            "XEL_VK_STAGING_KEEP_MB" => Some("32".into()),
            "XEL_VK_HEAPS" => Some("host".into()),
            _ => None,
        };
        let p = plan(&m, &h, TITLE, None, &env);
        assert!(p.low, "forced");
        assert_eq!((p.pool_limit, p.chunk, p.staging_keep, p.heaps_on_card), (0, 128 * MIB, 32 * MIB, Some(false)));
        let off = |n: &str| (n == "XEL_LOW_MEMORY").then(|| "0".to_string());
        let small = parse_meminfo(MEMINFO_16).unwrap();
        let p = plan(&small, &h, TITLE, None, &off);
        assert!(!p.low, "kept off");
        assert_eq!(p.pool_limit, small.total - NEVER_PIN, "the guard stays");
    }

    /// udmabuf's default limit (64 MiB) refuses 1 GiB chunks: they shrink.
    #[test]
    fn chunks_fit_udmabuf_limit() {
        let m = MemInfo { total: 64 * GIB, available: 50 * GIB, swap_free: 0 };
        let h = Heaps::default();
        assert_eq!(plan(&m, &h, TITLE, Some(64), &none).chunk, 64 * MIB);
        assert_eq!(plan(&m, &h, TITLE, Some(100), &none).chunk, 64 * MIB, "a power of two under it");
        assert_eq!(plan(&m, &h, TITLE, Some(4096), &none).chunk, GIB);
        assert_eq!(chunk_under(GIB, Some(0)), GIB);
    }

    #[test]
    fn no_meminfo_sets_no_limit() {
        let p = plan(&MemInfo::default(), &Heaps::default(), TITLE, None, &none);
        assert!(!p.low);
        assert_eq!(p.pool_limit, 0);
    }
}
