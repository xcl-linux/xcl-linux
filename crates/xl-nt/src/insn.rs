//! Instructions the console's CPU (Zen 2) has and this PC's may lack
//! (CLZERO, RDPRU, MONITORX/MWAITX, SSE4a, CLWB, RDPID), emulated when
//! they raise SIGILL; hot sites are patched (a `clzero` loop becomes plain
//! stores, waits become pauses). Ported from VIctoria's `console_insn.rs`
//! (itself XCL's `insn.rs` / `eh.rs`); the decoder is unchanged.

#[path = "insn_decode.rs"]
mod decode;

use decode::ConsoleOnly;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::abi::{Context, ExceptionRecord};

static EMULATED: AtomicU64 = AtomicU64::new(0);

/// What replaces the 3 bytes of a wait instruction.
fn wait_patch(what: ConsoleOnly) -> Option<[u8; 3]> {
    match what {
        ConsoleOnly::Monitorx => Some([0x0f, 0x1f, 0x00]),
        ConsoleOnly::Mwaitx => Some([0xf3, 0x90, 0x90]),
        _ => None,
    }
}

/// `jmp rel32` at `at` to `to`, if it reaches.
pub(crate) fn jump(at: usize, to: usize) -> Option<[u8; 5]> {
    let rel = i32::try_from(to as i64 - (at as i64 + 5)).ok()?;
    let [a, b, c, d] = rel.to_le_bytes();
    Some([0xe9, a, b, c, d])
}

/// The `clzero` loop of 12 bytes at `at` with plain stores, as code at `stub`: every register
/// and the flags come out as the loop leaves them. `cmp` is its `cmp rax, reg` (3 bytes, the
/// register not `rax`), `None` for another form. (The scratch register is saved on the stack
/// and back before the compare, whose register it may be.)
fn clzero_stub(at: usize, stub: usize, cmp: [u8; 3]) -> Option<Vec<u8>> {
    if !matches!(cmp[0], 0x48 | 0x4c)
        || cmp[1] != 0x39
        || cmp[2] & 0xc7 != 0xc0
        || (cmp[0] == 0x48 && cmp[2] == 0xc0)
    {
        return None;
    }
    let mut code = vec![
        0x51, // push rcx
        0x48, 0x89, 0xc1, // mov rcx, rax
        0x48, 0x83, 0xe1, 0xc0, // and rcx, -64
    ];
    for k in 0..8 {
        code.extend([0x48, 0xc7, 0x41, k * 8, 0, 0, 0, 0]); // mov qword [rcx + 8k], 0
    }
    code.push(0x59); // pop rcx
    code.extend([0x48, 0x83, 0xc0, 0x40]); // add rax, 0x40
    code.extend(cmp);
    let back = -(code.len() as i64 + 2);
    code.extend([0x72, i8::try_from(back).ok()? as u8]); // jb the start
    let end = stub + code.len();
    code.extend(jump(end, at + 12)?);
    Some(code)
}

/// The aligned 16 bytes `word` around address `at` with the bytes at `at` replaced; `None`
/// where they do not all lie in those 16. (16 and not 8: the title's busiest one lies over the
/// end of its 8 and took 28,000 exceptions a second, run cpu-6.)
fn with_patch(word: u128, at: usize, patch: &[u8]) -> Option<u128> {
    let offset = at & 15;
    if offset + patch.len() > 16 {
        return None;
    }
    let mut bytes = word.to_le_bytes();
    bytes[offset..offset + patch.len()].copy_from_slice(patch);
    Some(u128::from_le_bytes(bytes))
}

/// Room for [`clzero_stub`]s near the title's code: where and how much is used.
static STUBS: std::sync::Mutex<Option<(usize, usize)>> = std::sync::Mutex::new(None);
const STUBS_LEN: usize = 64 << 10;

/// Memory for code within reach of a `jmp rel32` at `at`.
fn near(at: usize) -> Option<usize> {
    let at = at & !0xffff;
    (0x10_0000..0x7000_0000usize)
        .step_by(0x10_0000)
        .flat_map(|d| [at.checked_sub(d), at.checked_add(d)])
        .flatten()
        .find_map(|place| {
            let got = crate::um::reserve(place, STUBS_LEN, 0x10000, place, place + STUBS_LEN, 0x40, crate::um::Kind::Private)?;
            if crate::um::commit(got, STUBS_LEN, 0x40) {
                crate::image::add_signal_range(got, STUBS_LEN);
                Some(got)
            } else {
                None
            }
        })
}

/// Replaces the `clzero` loop at `at` (its 12 bytes are `code`) with a jump
/// to plain stores.
unsafe fn patch_clzero(at: usize, code: &[u8]) -> bool {
    let &[a, b, c, d, e, _, _, x, y, z, 0x72, 0xf4] = code else {
        return false;
    };
    let mut stubs = STUBS.lock().unwrap_or_else(|e| e.into_inner());
    if stubs.is_none() {
        *stubs = near(at).map(|place| (place, 0));
    }
    let Some((place, used)) = stubs.as_mut() else {
        return false;
    };
    let stub = *place + *used;
    let (Some(body), Some(jump)) = (clzero_stub(at, stub, [x, y, z]), jump(at, stub)) else {
        return false;
    };
    if *used + body.len() > STUBS_LEN || (at & 15) + 5 > 16 {
        return false;
    }
    // SAFETY: the stub memory, then the title's code.
    unsafe {
        std::ptr::copy_nonoverlapping(body.as_ptr(), stub as *mut u8, body.len());
        *used += body.len().next_multiple_of(16);
        patch(at, [a, b, c, d, e], jump)
    }
}

static PATCHING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The protection of the page at `at` as `mprotect` flags, from our region
/// table (images are read-execute when not known).
pub(crate) fn page_prot(at: usize) -> i32 {
    match crate::um::query(at) {
        Some((_, _, _, true, prot, _)) if prot != 0 => win_to_prot(prot),
        _ => libc::PROT_READ | libc::PROT_EXEC,
    }
}

fn win_to_prot(p: u32) -> i32 {
    match p & 0xff {
        0x02 => libc::PROT_READ,
        0x04 | 0x08 => libc::PROT_READ | libc::PROT_WRITE,
        0x10 => libc::PROT_EXEC,
        0x20 => libc::PROT_READ | libc::PROT_EXEC,
        0x40 | 0x80 => libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
        _ => libc::PROT_READ | libc::PROT_EXEC,
    }
}

/// `lock cmpxchg16b`: the 16 bytes at `p` (aligned) that were there.
unsafe fn cas16(p: *mut u128, old: u128, new: u128) -> u128 {
    let (mut lo, mut hi) = (old as u64, (old >> 64) as u64);
    // SAFETY: the caller's aligned, writable 16 bytes; every x86-64 CPU
    // this runs on has the instruction. rbx is reserved, so swapped in.
    unsafe {
        std::arch::asm!(
            "xchg {nlo}, rbx",
            "lock cmpxchg16b [{p}]",
            "mov rbx, {nlo}",
            p = in(reg) p,
            nlo = inout(reg) new as u64 => _,
            in("rcx") (new >> 64) as u64,
            inout("rax") lo,
            inout("rdx") hi,
        );
    }
    (hi as u128) << 64 | lo as u128
}

/// Replaces `was` at `at` by `patch` in one 16-byte store other threads see whole.
unsafe fn patch<const N: usize>(at: usize, was: [u8; N], patch: [u8; N]) -> bool {
    if (at & 15) + N > 16 {
        return false;
    }
    let _one = PATCHING.lock().unwrap_or_else(|e| e.into_inner());
    let word = (at & !15) as *mut u128;
    let here = (at & 15)..(at & 15) + N;
    let page = at & !4095;
    let old = page_prot(at);
    // SAFETY: mapped code, made writable for the store and put back.
    unsafe {
        if libc::mprotect(page as *mut _, 4096, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC) != 0 {
            return false;
        }
        let mut now = cas16(word, 0, 0);
        let done = loop {
            let bytes = &now.to_le_bytes()[here.clone()];
            if bytes == patch {
                break true;
            }
            let Some(new) = (bytes == was).then(|| with_patch(now, at, &patch)).flatten() else {
                break false;
            };
            let there = cas16(word, now, new);
            if there == now {
                break true;
            }
            now = there;
        };
        libc::mprotect(page as *mut _, 4096, old);
        done
    }
}

/// `n` bytes at `va` copied from or zeroed in our own memory, failing
/// instead of faulting where it is not mapped that way.
fn probe_read(va: usize, buf: &mut [u8]) -> usize {
    let local = libc::iovec { iov_base: buf.as_mut_ptr().cast(), iov_len: buf.len() };
    let remote = libc::iovec { iov_base: va as *mut _, iov_len: buf.len() };
    // SAFETY: a read of our own memory that fails instead of faulting.
    let n = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
    n.max(0) as usize
}

/// Zeroes `[from, to)` as far as it is writable: where it stopped.
fn zero(from: usize, to: usize) -> usize {
    static ZEROS: [u8; 4096] = [0; 4096];
    let mut at = from;
    while at < to {
        let n = (to - at).min(4096 - (at & 4095));
        let local = libc::iovec { iov_base: ZEROS.as_ptr() as *mut _, iov_len: n };
        let remote = libc::iovec { iov_base: at as *mut _, iov_len: n };
        // SAFETY: a write to our own memory that fails where it is not writable.
        let w = unsafe { libc::process_vm_writev(libc::getpid(), &local, 1, &remote, 1, 0) };
        if w <= 0 {
            break;
        }
        at += w as usize;
    }
    at
}

fn cmp_flags(a: u64, b: u64) -> u32 {
    let r = a.wrapping_sub(b);
    u32::from(a < b)
        | u32::from((r as u8).count_ones().is_multiple_of(2)) << 2
        | (((a ^ b ^ r) >> 4) as u32 & 1) << 4
        | u32::from(r == 0) << 6
        | ((r >> 63) as u32) << 7
        | ((((a ^ b) & (a ^ r)) >> 63) as u32) << 11
}
const CMP_FLAGS: u32 = 0x8d5;

fn gpr(ctx: &mut Context, r: u8) -> &mut u64 {
    match r & 15 {
        0 => &mut ctx.Rax,
        1 => &mut ctx.Rcx,
        2 => &mut ctx.Rdx,
        3 => &mut ctx.Rbx,
        4 => &mut ctx.Rsp,
        5 => &mut ctx.Rbp,
        6 => &mut ctx.Rsi,
        7 => &mut ctx.Rdi,
        8 => &mut ctx.R8,
        9 => &mut ctx.R9,
        10 => &mut ctx.R10,
        11 => &mut ctx.R11,
        12 => &mut ctx.R12,
        13 => &mut ctx.R13,
        14 => &mut ctx.R14,
        _ => &mut ctx.R15,
    }
}

/// XMM register `i`'s low and high quadwords in the FXSAVE area.
fn xmm(ctx: &mut Context, i: u8) -> (&mut [u8], ()) {
    let at = 160 + 16 * (i as usize & 15);
    (&mut ctx.FltSave[at..at + 16], ())
}
fn xmm_get(ctx: &mut Context, i: u8) -> (u64, u64) {
    let x = xmm(ctx, i).0;
    (u64::from_le_bytes(x[..8].try_into().unwrap()), u64::from_le_bytes(x[8..].try_into().unwrap()))
}
fn xmm_set(ctx: &mut Context, i: u8, low: u64, high: u64) {
    let x = xmm(ctx, i).0;
    x[..8].copy_from_slice(&low.to_le_bytes());
    x[8..].copy_from_slice(&high.to_le_bytes());
}

/// The fast handler: an illegal instruction that is a console one is done
/// here and stepped over.
pub fn handler(rec: &mut ExceptionRecord, ctx: &mut Context) -> bool {
    if rec.ExceptionCode != 0xC000_001D {
        return false;
    }
    emulate(ctx)
}

pub fn emulate(ctx: &mut Context) -> bool {
    let rip = ctx.Rip as usize;
    let mut buf = [0u8; 16];
    let n = probe_read(rip, &mut buf);
    let code = &buf[..n];
    let Some((what, len)) = decode::decode(code) else {
        return false;
    };
    static SEEN: std::sync::Mutex<Vec<std::mem::Discriminant<ConsoleOnly>>> = std::sync::Mutex::new(Vec::new());
    if what != ConsoleOnly::Ud2
        && let Ok(mut seen) = SEEN.try_lock()
        && !seen.contains(&std::mem::discriminant(&what))
    {
        seen.push(std::mem::discriminant(&what));
        eprintln!("xel-linux: {what:?} at {rip:#x}: a console CPU instruction this CPU lacks, emulated (logged once)");
    }
    match what {
        ConsoleOnly::Ud2 => return false,
        ConsoleOnly::Clwb => {
            let _one = PATCHING.lock().unwrap_or_else(|e| e.into_inner());
            let page = rip & !4095;
            let old = page_prot(rip);
            // SAFETY: the instruction's own bytes, made writable for the patch and put back.
            unsafe {
                if (rip & 4095) + len <= 4096
                    && libc::mprotect(page as *mut _, 4096, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC) == 0
                {
                    std::slice::from_raw_parts_mut(rip as *mut u8, len).fill(0x90);
                    libc::mprotect(page as *mut _, 4096, old);
                }
            }
        }
        ConsoleOnly::Monitorx | ConsoleOnly::Mwaitx => {
            if len == 3
                && let Some(new) = wait_patch(what)
            {
                // SAFETY: the title's code, where the instruction just faulted.
                unsafe { patch(rip, [code[0], code[1], code[2]], new) };
            }
            std::hint::spin_loop();
        }
        ConsoleOnly::Clzero => {
            let a32 = code[..len - 3].contains(&0x67);
            let line = (if a32 { ctx.Rax & 0xFFFF_FFFF } else { ctx.Rax } as usize) & !63;
            if zero(line, line + 64) != line + 64 {
                return false;
            }
        }
        ConsoleOnly::ClzeroLoop { end_reg } => {
            if len == 12 {
                // SAFETY: the title's code, where the loop just faulted.
                unsafe { patch_clzero(rip, &code[..12]) };
            }
            let end = *gpr(ctx, end_reg) as usize;
            let start = ctx.Rax as usize;
            const MOST: usize = (2 << 30) / 64;
            let wanted = if end > start { (end - start).div_ceil(64) } else { 1 };
            let passes = wanted.min(MOST);
            let first = start & !63;
            let Some(stop) = first.checked_add(passes * 64) else {
                return false;
            };
            let at = zero(first, stop) & !63;
            let done = at.saturating_sub(first) / 64;
            if done == 0 {
                return false;
            }
            ctx.Rax = ctx.Rax.wrapping_add((done * 64) as u64);
            if done < wanted {
                return true;
            }
            ctx.EFlags = ctx.EFlags & !CMP_FLAGS | cmp_flags(ctx.Rax, end as u64);
        }
        ConsoleOnly::Rdpru => {
            let v = if ctx.Rcx as u32 <= 1 { crate::k32::time::qpc() } else { 0 };
            ctx.Rax = v & 0xFFFF_FFFF;
            ctx.Rdx = v >> 32;
        }
        ConsoleOnly::Rdpid(r) => {
            // SAFETY: no preconditions.
            let cpu = unsafe { libc::sched_getcpu() }.max(0) as u64;
            *gpr(ctx, r) = cpu;
        }
        ConsoleOnly::Extrq { dst, src, len, idx } => {
            let (len, idx) = match src {
                Some(s) => {
                    let c = xmm_get(ctx, s).0;
                    (c as u8, (c >> 8) as u8)
                }
                None => (len, idx),
            };
            let d = xmm_get(ctx, dst).0;
            xmm_set(ctx, dst, decode::extrq(d, len, idx), 0);
        }
        ConsoleOnly::Insertq { dst, src, reg, len, idx } => {
            let s = xmm_get(ctx, src);
            let (len, idx) = if reg { (s.1 as u8, (s.1 >> 8) as u8) } else { (len, idx) };
            let d = xmm_get(ctx, dst).0;
            xmm_set(ctx, dst, decode::insertq(d, s.0, len, idx), 0);
        }
    }
    ctx.Rip += len as u64;
    EMULATED.fetch_add(1, Relaxed);
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compare_flags_match_the_processor() {
        for (a, b) in [(1u64, 2u64), (5, 5), (u64::MAX, 0), (0x8000_0000_0000_0000, 1)] {
            let f: u64;
            // SAFETY: a compare and a flags read.
            unsafe { std::arch::asm!("cmp {a}, {b}", "pushfq", "pop {f}", a = in(reg) a, b = in(reg) b, f = out(reg) f) };
            assert_eq!(f as u32 & CMP_FLAGS, cmp_flags(a, b), "{a:#x} {b:#x}");
        }
    }

    #[test]
    fn cas16_swaps_only_what_matches() {
        let mut w: u128 = 0x1111_2222_3333_4444_5555_6666_7777_8888;
        let was = unsafe { cas16(&mut w, 1, 2) };
        assert_eq!((was, w), (0x1111_2222_3333_4444_5555_6666_7777_8888, 0x1111_2222_3333_4444_5555_6666_7777_8888));
        let new = 0xaaaa_bbbb_cccc_dddd_eeee_ffff_0000_1111;
        let was = unsafe { cas16(&mut w, w, new) };
        assert_eq!((was, w), (0x1111_2222_3333_4444_5555_6666_7777_8888, new));
    }

    #[test]
    fn zero_stops_where_memory_is_not_writable() {
        // SAFETY: two fresh pages, the second read-only.
        let p = unsafe { libc::mmap(std::ptr::null_mut(), 8192, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) } as usize;
        unsafe { std::ptr::write_bytes(p as *mut u8, 0xab, 8192) };
        unsafe { libc::mprotect((p + 4096) as *mut _, 4096, libc::PROT_READ) };
        assert_eq!(zero(p + 64, p + 8192), p + 4096);
        assert_eq!(unsafe { *((p + 64) as *const u8) }, 0);
        assert_eq!(unsafe { *((p + 63) as *const u8) }, 0xab);
        assert_eq!(unsafe { *((p + 4096) as *const u8) }, 0xab);
    }
}
