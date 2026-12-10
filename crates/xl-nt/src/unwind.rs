//! x64 unwinding over `.pdata`/`UNWIND_INFO`, as documented for the
//! Windows x64 ABI ("x64 exception handling"): `RtlLookupFunctionEntry`,
//! `RtlVirtualUnwind`, and the function tables registered at run time.

use std::sync::RwLock;

use crate::abi::*;

/// Function tables added at run time (`RtlAddFunctionTable`) and our own
/// trampolines': `(base, table, count)`.
static DYNAMIC: RwLock<Vec<(usize, usize, usize)>> = RwLock::new(Vec::new());

pub fn add_table(table: usize, count: usize, base: usize) {
    DYNAMIC.write().unwrap().push((base, table, count));
}

pub fn remove_table(table: usize) -> bool {
    let mut d = DYNAMIC.write().unwrap();
    let before = d.len();
    d.retain(|t| t.1 != table);
    d.len() != before
}

/// The function entry covering `pc` and the base its RVAs count from.
pub fn lookup(pc: usize) -> Option<(usize, *const RuntimeFunction)> {
    if let Some(m) = crate::image::image_at(pc) {
        return m.function_entry(pc).map(|f| (m.base, f));
    }
    for &(base, table, count) in DYNAMIC.read().unwrap().iter() {
        if pc < base {
            continue;
        }
        let rva = pc - base;
        if rva > u32::MAX as usize {
            continue;
        }
        let rva = rva as u32;
        // SAFETY: a table registered with its count.
        let t = unsafe { std::slice::from_raw_parts(table as *const RuntimeFunction, count) };
        if let Some(f) = t.iter().find(|f| f.BeginAddress <= rva && rva < f.EndAddress) {
            return Some((base, f as *const _));
        }
    }
    None
}

#[derive(Clone, Copy)]
struct Code {
    offset: u8,
    op: u8,
    info: u8,
}

/// The unwind info at `base + rva`.
#[allow(dead_code)]
struct Info {
    at: usize,
    version: u8,
    flags: u32,
    prolog: u8,
    count: u8,
    frame_reg: u8,
    frame_off: u8,
}

fn info_at(base: usize, rva: u32) -> Info {
    let at = base + rva as usize;
    // SAFETY: unwind info inside a mapped image or our tables.
    let b = unsafe { std::slice::from_raw_parts(at as *const u8, 4) };
    Info {
        at,
        version: b[0] & 7,
        flags: (b[0] >> 3) as u32,
        prolog: b[1],
        count: b[2],
        frame_reg: b[3] & 0xf,
        frame_off: b[3] >> 4,
    }
}

impl Info {
    fn code(&self, i: usize) -> Code {
        // SAFETY: inside the code array.
        let (o, x) = unsafe { (*((self.at + 4 + 2 * i) as *const u8), *((self.at + 5 + 2 * i) as *const u8)) };
        Code { offset: o, op: x & 0xf, info: x >> 4 }
    }
    fn u16_at(&self, i: usize) -> u16 {
        // SAFETY: inside the code array.
        unsafe { ((self.at + 4 + 2 * i) as *const u16).read_unaligned() }
    }
    fn u32_at(&self, i: usize) -> u32 {
        // SAFETY: inside the code array.
        unsafe { ((self.at + 4 + 2 * i) as *const u32).read_unaligned() }
    }
    /// What follows the (even-padded) codes: handler RVA or chained entry.
    fn tail(&self) -> usize {
        self.at + 4 + 2 * ((self.count as usize + 1) & !1)
    }
}

fn op_size(c: Code) -> usize {
    match c.op {
        1 => 2 + usize::from(c.info != 0),
        4 | 8 | 6 => 2,
        5 | 9 | 7 => 3,
        _ => 1,
    }
}

/// Whether `pc` sits in an epilog of `f`, and if so, unwinds it by
/// simulating it. The x64 ABI's rule: an epilog is `add rsp,imm` or
/// `lea rsp,[reg+imm]`, then pops, then `ret` or a jump out of the function.
fn epilog(ctx: &mut Context, base: usize, f: &RuntimeFunction) -> bool {
    let start = ctx.Rip as usize;
    // SAFETY: code bytes of a mapped function (read only).
    let byte = |p: usize| unsafe { *(p as *const u8) };
    let mut pc = start;
    let mut lea: Option<(u8, i64)> = None;
    let mut add = 0u64;
    if byte(pc) & 0xf8 == 0x48 {
        match byte(pc + 1) {
            0x81 if byte(pc) == 0x48 && byte(pc + 2) == 0xc4 => {
                // SAFETY: as above.
                add = unsafe { ((pc + 3) as *const i32).read_unaligned() } as i64 as u64;
                pc += 7;
            }
            0x83 if byte(pc) == 0x48 && byte(pc + 2) == 0xc4 => {
                add = byte(pc + 3) as i8 as i64 as u64;
                pc += 4;
            }
            0x8d => {
                let rex = byte(pc);
                let modrm = byte(pc + 2);
                if rex & 0x06 != 0 || (modrm >> 3) & 7 != 4 || modrm & 7 == 4 {
                    return false;
                }
                let reg = (modrm & 7) | ((rex & 1) << 3);
                match modrm >> 6 {
                    1 => {
                        lea = Some((reg, byte(pc + 3) as i8 as i64));
                        pc += 4;
                    }
                    2 => {
                        // SAFETY: as above.
                        lea = Some((reg, unsafe { ((pc + 3) as *const i32).read_unaligned() } as i64));
                        pc += 7;
                    }
                    _ => return false,
                }
            }
            _ => {}
        }
    }
    // Check that pops and a return follow, without changing anything yet.
    let mut p = pc;
    loop {
        if byte(p) & 0xf0 == 0x40 {
            p += 1;
        }
        match byte(p) {
            0x58..=0x5f => p += 1,
            0xc2 | 0xc3 => break,
            0xf3 if byte(p + 1) == 0xc3 => break,
            0xe9 => {
                // SAFETY: as above.
                let d = unsafe { ((p + 1) as *const i32).read_unaligned() } as isize;
                let to = (p as isize + 5 + d) as usize;
                if to - base >= f.BeginAddress as usize && to - base < f.EndAddress as usize {
                    p = to;
                    continue;
                }
                break;
            }
            0xeb => {
                let to = (p as isize + 2 + byte(p + 1) as i8 as isize) as usize;
                if to - base >= f.BeginAddress as usize && to - base < f.EndAddress as usize {
                    p = to;
                    continue;
                }
                break;
            }
            _ => return false,
        }
    }
    // It is an epilog: run it.
    if let Some((reg, off)) = lea {
        ctx.Rsp = ctx.reg(reg).wrapping_add(off as u64);
    } else {
        ctx.Rsp = ctx.Rsp.wrapping_add(add);
    }
    let mut p = pc;
    loop {
        let mut rex_b = 0;
        if byte(p) & 0xf0 == 0x40 {
            rex_b = (byte(p) & 1) << 3;
            p += 1;
        }
        match byte(p) {
            r @ 0x58..=0x5f => {
                // SAFETY: the stack of the frame being unwound.
                *ctx.reg_mut((r - 0x58) | rex_b) = unsafe { *(ctx.Rsp as *const u64) };
                ctx.Rsp += 8;
                p += 1;
            }
            0xe9 => {
                // SAFETY: as above.
                let d = unsafe { ((p + 1) as *const i32).read_unaligned() } as isize;
                p = (p as isize + 5 + d) as usize;
            }
            0xeb => p = (p as isize + 2 + byte(p + 1) as i8 as isize) as usize,
            0xc2 | 0xc3 | 0xf3 => {
                // SAFETY: the return address.
                ctx.Rip = unsafe { *(ctx.Rsp as *const u64) };
                ctx.Rsp += 8;
                if byte(p) == 0xc2 {
                    // SAFETY: as above.
                    ctx.Rsp += unsafe { ((p + 1) as *const u16).read_unaligned() } as u64;
                }
                return true;
            }
            _ => {
                // A jump out of the function (tail call): the return address
                // is on the stack.
                // SAFETY: as above.
                ctx.Rip = unsafe { *(ctx.Rsp as *const u64) };
                ctx.Rsp += 8;
                return true;
            }
        }
    }
}

/// `RtlVirtualUnwind`: unwinds `ctx` out of the function `f` (at `base`).
/// Returns the language handler for `kind` (`UNW_FLAG_EHANDLER` /
/// `UNW_FLAG_UHANDLER`), with its data, and the establisher frame.
pub fn virtual_unwind(kind: u32, base: usize, f: *const RuntimeFunction, ctx: &mut Context) -> (Option<usize>, usize, u64) {
    // SAFETY: a function entry from a table.
    let mut func = unsafe { *f };
    let pc = ctx.Rip as usize;
    let first = info_at(base, func.UnwindData);
    let prolog_offset = if pc >= base + func.BeginAddress as usize + first.prolog as usize {
        usize::MAX
    } else {
        pc - base - func.BeginAddress as usize
    };

    // Establisher frame: the frame register if the prolog has set it, else rsp.
    let mut frame = ctx.Rsp;
    if first.frame_reg != 0 {
        let setfp = (0..first.count as usize).map(|i| first.code(i)).find(|c| c.op == 3).map_or(0, |c| c.offset as usize);
        if prolog_offset == usize::MAX || prolog_offset >= setfp {
            frame = ctx.reg(first.frame_reg).wrapping_sub(first.frame_off as u64 * 16);
        }
    }

    if prolog_offset == usize::MAX && first.flags & UNW_FLAG_CHAININFO == 0 && epilog(ctx, base, &func) {
        return (None, 0, frame);
    }

    let mut machine = false;
    let mut info;
    loop {
        info = info_at(base, func.UnwindData);
        let po = if std::ptr::eq(info.at as *const u8, first.at as *const u8) { prolog_offset } else { usize::MAX };
        let mut i = 0;
        while i < info.count as usize {
            let c = info.code(i);
            let n = op_size(c);
            if po != usize::MAX && po < c.offset as usize {
                i += n;
                continue;
            }
            match c.op {
                0 => {
                    // SAFETY: the stack of the frame being unwound.
                    *ctx.reg_mut(c.info) = unsafe { *(ctx.Rsp as *const u64) };
                    ctx.Rsp += 8;
                }
                1 => {
                    ctx.Rsp += if c.info == 0 { info.u16_at(i + 1) as u64 * 8 } else { info.u32_at(i + 1) as u64 };
                }
                2 => ctx.Rsp += (c.info as u64 + 1) * 8,
                3 => ctx.Rsp = frame,
                4 => {
                    let at = frame + info.u16_at(i + 1) as u64 * 8;
                    // SAFETY: as above.
                    *ctx.reg_mut(c.info) = unsafe { *(at as *const u64) };
                }
                5 => {
                    let at = frame + info.u32_at(i + 1) as u64;
                    // SAFETY: as above.
                    *ctx.reg_mut(c.info) = unsafe { *(at as *const u64) };
                }
                8 => {
                    let at = frame + info.u16_at(i + 1) as u64 * 16;
                    // SAFETY: as above.
                    *ctx.xmm_mut(c.info) = unsafe { *(at as *const [u8; 16]) };
                }
                9 => {
                    let at = frame + info.u32_at(i + 1) as u64;
                    // SAFETY: as above.
                    *ctx.xmm_mut(c.info) = unsafe { *(at as *const [u8; 16]) };
                }
                10 => {
                    if c.info != 0 {
                        ctx.Rsp += 8;
                    }
                    // SAFETY: the machine frame on the stack.
                    unsafe {
                        ctx.Rip = *(ctx.Rsp as *const u64);
                        ctx.Rsp = *((ctx.Rsp + 24) as *const u64);
                    }
                    machine = true;
                }
                _ => {}
            }
            i += n;
        }
        if info.flags & UNW_FLAG_CHAININFO == 0 {
            break;
        }
        // SAFETY: the chained entry follows the codes.
        func = unsafe { *(info.tail() as *const RuntimeFunction) };
    }
    if !machine {
        // SAFETY: the return address.
        ctx.Rip = unsafe { *(ctx.Rsp as *const u64) };
        ctx.Rsp += 8;
    }
    if info.flags & kind == 0 || prolog_offset != usize::MAX {
        return (None, 0, frame);
    }
    let tail = info.tail();
    // SAFETY: the handler RVA, then its data.
    let handler = unsafe { *(tail as *const u32) } as usize;
    (Some(base + handler), tail + 4, frame)
}

/// One frame up when there is no function entry (a leaf): the return
/// address is at rsp.
pub fn leaf_unwind(ctx: &mut Context) {
    // SAFETY: the stack of the frame being unwound.
    ctx.Rip = unsafe { *(ctx.Rsp as *const u64) };
    ctx.Rsp += 8;
}
