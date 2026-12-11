//! Detours: code of ours in place of a title function, which stays
//! callable. After LarpCity `crates/larp-loader/src/detour.rs`
//! (larpcity/larp, GPL-3.0-or-later), ported from `VirtualProtect` to
//! `mprotect` and to our own memory near the image.
//!
//! ```text
//! function:  jmp relay              ; E9 rel32, over its first instructions
//! relay:     jmp [rip+0]; <hook>    ; FF 25 00000000, imm64
//! original:  <the instructions the jump displaced>
//!            jmp [rip+0]; <function + their length>
//! ```
//!
//! The relay and the copy lie in memory of ours within reach of a 32-bit
//! jump of the function; the hook may lie anywhere. The hook is Rust with
//! the Windows x64 ABI (`extern "win64"`): the title's code is, and every
//! register is as the title's caller left it when the hook starts (the
//! jumps touch none). Calling `original` runs the function as it was. The
//! copy has no unwind data: a walk of a thread caught in those few
//! instructions reads it as a leaf.
//!
//! There is no instruction decoder here (as LarpCity's). The caller names
//! the displaced bytes (whole instructions, five bytes or more, from the
//! disassembly of the one build the hook is for), and they are compared
//! with the image before anything is written, so another build is refused
//! and not broken. A moved instruction needs one thing changed, a
//! RIP-relative displacement, and the caller says where those lie.
//! Relative branches and calls cannot be displaced, nor can instructions
//! another branch of the function jumps to.
//!
//! **Hooks of the title** ([`TitleHook`], [`register`]): crates above this
//! one (the GPU's) name their hooks before the title is loaded;
//! [`crate::title_patch::apply`] places them once it is, before any of its
//! code runs. A group's hooks go in all or none: each entry's bytes are
//! compared first, and a group with one that differs is left alone, said
//! so. `XEL_TITLE_HOOKS=0` places none (and leaves the descriptor writers
//! alone too).

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// `jmp [rip+0]`, followed by the address.
const JUMP: [u8; 6] = [0xff, 0x25, 0, 0, 0, 0];
const JUMP_LEN: usize = JUMP.len() + 8;
/// The most bytes a detour displaces: a five-byte jump can end inside an
/// instruction of up to fifteen.
const MAX_DISPLACED: usize = 19;
/// One detour's room: the relay, the copy and the jump back.
const SLOT: usize = (JUMP_LEN + MAX_DISPLACED + JUMP_LEN).next_multiple_of(16);
/// Bytes of each block of ours near the title's code.
const BLOCK: usize = 64 << 10;
/// How far from a function a block may lie to serve it: a new block lies
/// within 1 GiB, and a 32-bit displacement reaches 2 GiB; the rest is for
/// what the displaced instructions address, elsewhere in the image.
const REACH: usize = 0x6000_0000;

/// Our blocks and how much of each is used.
static BLOCKS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// For tests: `len` bytes of fresh read-write-execute memory, a stand-in
/// for a title image, with nothing of anyone else's around it but other
/// stand-ins and their detours' blocks. Mapped where the kernel picks, a stand-in lands among the test
/// process's other mappings (thread stacks, the GPU's buffers, hundreds of
/// MB each), and with many tests running these can fill every place
/// [`new_block`] looks at near it: the detour then fails, no room. The
/// title's image lies in its own space, with room near it.
#[doc(hidden)]
pub fn test_image(len: usize) -> usize {
    // One after another from 16 TiB up (far from the title's space, the
    // heap and the kernel's mapping area), 64 MiB apart for the blocks:
    // within 2 GiB of each other, as an image's functions are.
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let len = len.next_multiple_of(0x1000);
    for _ in 0..64 {
        let place = (1usize << 44) + NEXT.fetch_add(len.next_multiple_of(64 << 20) + (64 << 20), Ordering::Relaxed);
        // SAFETY: a new mapping at a free place, or none.
        let got = unsafe {
            libc::mmap(place as *mut _, len, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE, -1, 0)
        };
        if got as usize == place {
            return place;
        }
        if got != libc::MAP_FAILED {
            // SAFETY: the mapping just made, elsewhere (an old kernel).
            unsafe { libc::munmap(got, len) };
        }
    }
    panic!("no free place for a test image");
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DetourError {
    /// A detour displaces 5 to 19 bytes, a patch as many as it replaces.
    Length(usize),
    /// A displacement offset not inside the displaced bytes.
    Displacement(usize),
    /// The code at the address is not the code the hook was written for.
    OtherCode(usize),
    /// No free memory near the address.
    NoRoom(usize),
    /// Out of reach of a 32-bit displacement.
    Reach(usize),
    /// The code could not be made writable.
    Protect(usize),
}

impl std::fmt::Display for DetourError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Length(n) => write!(f, "a detour displaces 5 to {MAX_DISPLACED} bytes and a patch as many as it replaces, not {n}"),
            Self::Displacement(at) => write!(f, "a displacement at {at} is not inside the displaced bytes"),
            Self::OtherCode(at) => write!(f, "the code at {at:#x} is not the code the hook was written for"),
            Self::NoRoom(at) => write!(f, "no free memory near {at:#x}"),
            Self::Reach(at) => write!(f, "{at:#x} is out of reach of a 32-bit displacement"),
            Self::Protect(at) => write!(f, "the code at {at:#x} cannot be made writable"),
        }
    }
}

/// A new block of read-write-execute memory of ours within 1 GiB of `at`,
/// never over anything mapped; its faults are the title's (as its code's).
fn new_block(at: usize) -> Option<usize> {
    let at = at & !0xffff;
    (0x10_0000..0x4000_0000usize).step_by(0x10_0000).flat_map(|d| [at.checked_sub(d), at.checked_add(d)]).flatten().find(|&place| {
        // SAFETY: a new mapping at a free place or none.
        let got = unsafe {
            libc::mmap(
                place as *mut _,
                BLOCK,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        if got == libc::MAP_FAILED {
            return false;
        }
        if got as usize != place {
            // SAFETY: the mapping just made, elsewhere (an old kernel).
            unsafe { libc::munmap(got, BLOCK) };
            return false;
        }
        crate::image::add_signal_range(place, BLOCK);
        true
    })
}

/// A slot of [`SLOT`] bytes near `target`; the block's use is counted only
/// by `commit` (so a failure leaves it free).
fn slot_near(blocks: &mut Vec<(usize, usize)>, target: usize) -> Result<(usize, usize), DetourError> {
    let serves = |&(block, used): &(usize, usize)| block.abs_diff(target) <= REACH && used + SLOT <= BLOCK;
    let index = match blocks.iter().position(serves) {
        Some(index) => index,
        None => {
            let block = new_block(target).ok_or(DetourError::NoRoom(target))?;
            blocks.push((block, 0));
            blocks.len() - 1
        }
    };
    let (block, used) = blocks[index];
    Ok((index, block + used))
}

/// The protection of the code page at `at` as `mprotect` flags.
fn code_prot(at: usize) -> i32 {
    crate::insn::page_prot(at)
}

/// Writes `new` over `at..at + new.len()` (code), made writable for it
/// and given its protection back.
///
/// # Safety
/// Mapped code that no thread is executing.
unsafe fn write_code(at: usize, new: &[u8]) -> Result<(), DetourError> {
    let page = at & !0xfff;
    let end = (at + new.len()).next_multiple_of(0x1000);
    let prot = code_prot(at);
    // SAFETY: by the caller.
    unsafe {
        if libc::mprotect(page as *mut _, end - page, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC) != 0 {
            return Err(DetourError::Protect(at));
        }
        std::ptr::copy_nonoverlapping(new.as_ptr(), at as *mut u8, new.len());
        libc::mprotect(page as *mut _, end - page, prot);
    }
    Ok(())
}

/// Puts `hook` in place of the function at `target`, whose first bytes are
/// `displaced`, and stores in `original` what to call for the function as
/// it was (same signature), before the first call can reach the hook.
/// `rip_relative` holds the offsets in `displaced` of the 32-bit
/// displacements of RIP-relative operands. On an error the function is as
/// it was.
///
/// # Safety
/// `target` is the start of a function in mapped code whose first
/// `displaced.len()` bytes are whole instructions that no branch targets and
/// that hold no relative branch; `hook` has the function's signature
/// (`extern "win64"`) and lives as long as the process; no thread is
/// executing those bytes (detours go in before the title runs).
pub unsafe fn detour(target: usize, displaced: &[u8], rip_relative: &[usize], hook: usize, original: &AtomicUsize) -> Result<(), DetourError> {
    let len = displaced.len();
    if !(5..=MAX_DISPLACED).contains(&len) {
        return Err(DetourError::Length(len));
    }
    if let Some(&at) = rip_relative.iter().find(|&&at| at + 4 > len) {
        return Err(DetourError::Displacement(at));
    }
    // SAFETY: mapped code, by contract.
    if unsafe { std::slice::from_raw_parts(target as *const u8, len) } != displaced {
        return Err(DetourError::OtherCode(target));
    }
    let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    let (index, relay) = slot_near(&mut blocks, target)?;
    let copy = relay + JUMP_LEN;

    let mut code = Vec::with_capacity(SLOT);
    code.extend_from_slice(&JUMP);
    code.extend_from_slice(&(hook as u64).to_le_bytes());
    code.extend_from_slice(displaced);
    for &at in rip_relative {
        // The operand is where it was; the instruction is not.
        let field = JUMP_LEN + at;
        let old = i32::from_le_bytes(code[field..field + 4].try_into().expect("four bytes"));
        let aimed = (target + at + 4).wrapping_add_signed(old as isize);
        let new = i32::try_from(aimed as i64 - (copy + at + 4) as i64).map_err(|_| DetourError::Reach(aimed))?;
        code[field..field + 4].copy_from_slice(&new.to_le_bytes());
    }
    code.extend_from_slice(&JUMP);
    code.extend_from_slice(&((target + len) as u64).to_le_bytes());
    let jump = i32::try_from(relay as i64 - (target + 5) as i64).map_err(|_| DetourError::Reach(relay))?;
    let mut entry = vec![0xcc; len];
    entry[0] = 0xe9;
    entry[1..5].copy_from_slice(&jump.to_le_bytes());

    // SAFETY: our block (read, write, execute; this slot is not in use);
    // then the function's first bytes, by contract.
    unsafe {
        std::ptr::copy_nonoverlapping(code.as_ptr(), relay as *mut u8, code.len());
        // `original` is published before the jump that can reach the hook.
        original.store(copy, Ordering::Release);
        if let Err(e) = write_code(target, &entry) {
            original.store(0, Ordering::Release);
            return Err(e);
        }
    }
    blocks[index].1 += SLOT;
    Ok(())
}

/// The 32-bit displacement that takes a five-byte jump or call at `target`
/// to `hook`: to the hook itself where it is in reach, else to a relay
/// (`jmp [rip+0]; <hook>`) near `target`.
fn reach(target: usize, hook: usize) -> Result<i32, DetourError> {
    let aim = |to: usize| i32::try_from(to as i64 - (target + 5) as i64).ok();
    if let Some(jump) = aim(hook) {
        return Ok(jump);
    }
    let mut blocks = BLOCKS.lock().unwrap_or_else(|e| e.into_inner());
    let (index, relay) = slot_near(&mut blocks, target)?;
    let jump = aim(relay).ok_or(DetourError::Reach(relay))?;
    let mut code = JUMP.to_vec();
    code.extend_from_slice(&(hook as u64).to_le_bytes());
    // SAFETY: our block, this slot not in use.
    unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), relay as *mut u8, code.len()) };
    blocks[index].1 += SLOT;
    Ok(jump)
}

/// Puts `hook` in place of the function at `target` for good: its entry
/// jumps to the hook and nothing that can run the function as it was is
/// kept. `entry` names the function's first bytes (whole instructions,
/// five bytes or more), compared with the image before anything is
/// written. On an error the function is as it was.
///
/// # Safety
/// `target` is the start of a function in mapped code whose first bytes
/// are `entry`; `hook` has the function's signature and does all the
/// function did that its callers rely on; no thread is executing those
/// bytes.
pub unsafe fn replace(target: usize, entry: &[u8], hook: usize) -> Result<(), DetourError> {
    let len = entry.len();
    if !(5..=MAX_DISPLACED).contains(&len) {
        return Err(DetourError::Length(len));
    }
    // SAFETY: mapped code, by contract.
    if unsafe { std::slice::from_raw_parts(target as *const u8, len) } != entry {
        return Err(DetourError::OtherCode(target));
    }
    let jump = reach(target, hook)?;
    let mut bytes = vec![0xcc; len];
    bytes[0] = 0xe9;
    bytes[1..5].copy_from_slice(&jump.to_le_bytes());
    // SAFETY: by contract.
    unsafe { write_code(target, &bytes) }
}

/// Makes the call at `target` (the five bytes `old`: `E8` and a 32-bit
/// displacement) call `hook` in place of the function it named, with the
/// instruction's arguments and return. On an error the code is as it was.
///
/// # Safety
/// `target` is a direct call in mapped code whose bytes are `old`; `hook`
/// may be called there and lives as long as the process; no thread is
/// executing those bytes.
pub unsafe fn call_site(target: usize, old: &[u8; 5], hook: usize) -> Result<(), DetourError> {
    if old[0] != 0xe8 {
        return Err(DetourError::OtherCode(target));
    }
    // SAFETY: mapped code, by contract.
    if unsafe { std::slice::from_raw_parts(target as *const u8, 5) } != old {
        return Err(DetourError::OtherCode(target));
    }
    let to = reach(target, hook)?;
    let mut new = [0xe8u8; 5];
    new[1..].copy_from_slice(&to.to_le_bytes());
    // SAFETY: by contract.
    unsafe { patch(target, old, &new) }
}

/// Writes `new` over the bytes `old` of code at `target` (whole
/// instructions of the same length). On an error the code is as it was.
///
/// # Safety
/// `target` is mapped code whose bytes `old` are whole instructions, `new`
/// may stand there, and no thread is executing them.
pub unsafe fn patch(target: usize, old: &[u8], new: &[u8]) -> Result<(), DetourError> {
    if old.is_empty() || new.len() != old.len() {
        return Err(DetourError::Length(new.len()));
    }
    // SAFETY: by contract.
    unsafe {
        if std::slice::from_raw_parts(target as *const u8, old.len()) != old {
            return Err(DetourError::OtherCode(target));
        }
        write_code(target, new)
    }
}

/// How a [`TitleHook`] goes in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// [`detour`]: the hook runs first and may call the function as it was
    /// (through its `original`).
    Detour,
    /// [`replace`]: the hook stands in for the function for good.
    Replace,
}

/// A title function to hook: where (offset in the title's exe), its first
/// bytes as the build it was found in has them, and what to run there.
#[derive(Debug)]
pub struct TitleHook {
    /// The title's name for it, for the log.
    pub name: &'static str,
    pub rva: usize,
    /// Whole instructions, 5 to 19 bytes: compared before anything is
    /// written, displaced by a detour.
    pub entry: &'static [u8],
    /// Offsets in `entry` of RIP-relative 32-bit displacements.
    pub rip_relative: &'static [usize],
    pub kind: Kind,
    /// An `extern "win64" fn` with the function's signature.
    pub hook: usize,
    /// Where a detour's way to the function as it was is stored.
    pub original: &'static AtomicUsize,
}

/// Hooks that go in all or none, in their order.
pub struct HookGroup {
    /// What they are for, for the log.
    pub what: &'static str,
    pub hooks: Vec<TitleHook>,
    /// Called with the image's base once every hook's bytes were found as
    /// expected, before any is placed (for the title's globals' addresses).
    pub before: Option<fn(usize)>,
    /// Set once every hook of the group is placed.
    pub placed: &'static AtomicBool,
}

static GROUPS: Mutex<Vec<HookGroup>> = Mutex::new(Vec::new());

/// Asks for `group` to be placed when the title is loaded (call before).
pub fn register(group: HookGroup) {
    GROUPS.lock().unwrap_or_else(|e| e.into_inner()).push(group);
}

/// `XEL_TITLE_HOOKS=0`: no hook of ours goes into the title's code.
pub fn hooks_wanted() -> bool {
    std::env::var("XEL_TITLE_HOOKS").map_or(true, |v| v.trim() != "0")
}

/// What became of a group.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Placed {
    All,
    /// The hook (index) whose bytes differ: none placed.
    Differs(usize),
    /// The hook (index) that failed, and why; those before it are placed.
    Failed(usize, DetourError),
}

/// Places `group` in the image at `base` of `size` bytes.
///
/// # Safety
/// `base..base + size` is the title's mapped image, for which the group's
/// hooks were written; no title code runs yet.
pub unsafe fn place_group(base: usize, size: usize, group: &HookGroup) -> Placed {
    for (i, h) in group.hooks.iter().enumerate() {
        let inside = h.rva.checked_add(h.entry.len()).is_some_and(|end| end <= size);
        // SAFETY: inside the mapped image (checked first).
        if !inside || unsafe { std::slice::from_raw_parts((base + h.rva) as *const u8, h.entry.len()) } != h.entry {
            return Placed::Differs(i);
        }
    }
    if let Some(before) = group.before {
        before(base);
    }
    for (i, h) in group.hooks.iter().enumerate() {
        // SAFETY: by the caller; the entry was compared above.
        let done = unsafe {
            match h.kind {
                Kind::Detour => detour(base + h.rva, h.entry, h.rip_relative, h.hook, h.original),
                Kind::Replace => replace(base + h.rva, h.entry, h.hook),
            }
        };
        if let Err(e) = done {
            return Placed::Failed(i, e);
        }
    }
    group.placed.store(true, Ordering::Release);
    Placed::All
}

/// Places every registered group in the title's image (from
/// [`crate::title_patch::apply`]); says what became of each.
pub(crate) fn apply(base: usize, size: usize) {
    let groups = std::mem::take(&mut *GROUPS.lock().unwrap_or_else(|e| e.into_inner()));
    if groups.is_empty() {
        return;
    }
    if !hooks_wanted() {
        let names: Vec<&str> = groups.iter().map(|g| g.what).collect();
        eprintln!("xel-linux: XEL_TITLE_HOOKS=0: title hooks not placed ({})", names.join(", "));
        return;
    }
    for g in &groups {
        // SAFETY: the title's image, loaded, before any of its code runs.
        match unsafe { place_group(base, size, g) } {
            Placed::All => {
                let names: Vec<String> = g.hooks.iter().map(|h| format!("{} +{:#x}", h.name, h.rva)).collect();
                eprintln!("xel-linux: title hooks ({}): {}", g.what, names.join(", "));
            }
            Placed::Differs(i) => {
                let h = &g.hooks[i];
                eprintln!("xel-linux: title hooks ({}): {} at +{:#x}: the code differs (another build?); none of the group placed", g.what, h.name, h.rva);
            }
            Placed::Failed(i, e) => {
                let h = &g.hooks[i];
                eprintln!("xel-linux: title hooks ({}): {} at +{:#x} not placed: {e}; the group is off", g.what, h.name, h.rva);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `code` in fresh executable memory of ours, its address.
    fn function(code: &[u8]) -> usize {
        // SAFETY: a new private mapping.
        let p = test_image(0x1000);
        // SAFETY: our new mapping.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), p as *mut u8, code.len()) };
        p
    }

    /// `mov eax, [rip+10] ; add eax, ecx ; ret`, 42 at +16: `x + 42`.
    fn rip_function() -> usize {
        let mut code = [0u8; 20];
        code[..6].copy_from_slice(&[0x8b, 0x05, 0x0a, 0x00, 0x00, 0x00]);
        code[6..9].copy_from_slice(&[0x01, 0xc8, 0xc3]);
        code[16..20].copy_from_slice(&42u32.to_le_bytes());
        function(&code)
    }

    type F = unsafe extern "win64" fn(u32) -> u32;

    /// A displaced RIP-relative load still reads what it read, through the
    /// copy, and the call goes through the hook.
    #[test]
    fn a_detour_runs_the_hook_and_the_original_still_works() {
        static ORIG: AtomicUsize = AtomicUsize::new(0);
        extern "win64" fn hook(x: u32) -> u32 {
            // SAFETY: the copy of the function, same signature.
            let orig: F = unsafe { std::mem::transmute(ORIG.load(Ordering::Acquire)) };
            // SAFETY: as above.
            unsafe { orig(x) + 100 }
        }
        let f = rip_function();
        // SAFETY: our function, which nothing runs.
        unsafe {
            let call: F = std::mem::transmute(f);
            assert_eq!(call(5), 47);
            detour(f, &[0x8b, 0x05, 0x0a, 0x00, 0x00, 0x00], &[2], hook as *const () as usize, &ORIG).unwrap();
            assert_eq!(*(f as *const u8), 0xe9);
            assert_eq!(*((f + 5) as *const u8), 0xcc, "a trap over the rest of the displaced instruction");
            assert_eq!(call(5), 147);
            let orig: F = std::mem::transmute(ORIG.load(Ordering::Acquire));
            assert_eq!(orig(7), 49);
        }
    }

    /// The release-map function's entry (five pushes): the callee-saved
    /// registers and the arguments come through the hook and the copy as
    /// the title's caller set them.
    #[test]
    fn a_detour_over_a_prologue_keeps_the_registers() {
        static ORIG: AtomicUsize = AtomicUsize::new(0);
        static SEEN: AtomicUsize = AtomicUsize::new(0);
        type G = unsafe extern "win64" fn(u64, u64, u64, u64) -> u64;
        extern "win64" fn hook(a: u64, b: u64, c: u64, d: u64) -> u64 {
            SEEN.store((a + b + c + d) as usize, Ordering::Relaxed);
            // SAFETY: the copy, same signature.
            let orig: G = unsafe { std::mem::transmute(ORIG.load(Ordering::Acquire)) };
            // SAFETY: as above.
            unsafe { orig(a, b, c, d) }
        }
        let entry = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53]; // push r15, r14, rsi, rdi, rbx
        let mut code = entry.to_vec();
        code.extend([0x48, 0x89, 0xc8]); // mov rax, rcx
        code.extend([0x48, 0x29, 0xd0]); // sub rax, rdx
        code.extend([0x4c, 0x01, 0xc0]); // add rax, r8
        code.extend([0x4c, 0x0f, 0xaf, 0xc8]); // imul r9, rax
        code.extend([0x4c, 0x89, 0xc8]); // mov rax, r9
        code.extend([0x5b, 0x5f, 0x5e, 0x41, 0x5e, 0x41, 0x5f, 0xc3]); // pops ; ret
        let f = function(&code);
        // SAFETY: our function.
        unsafe {
            let call: G = std::mem::transmute(f);
            assert_eq!(call(10, 3, 4, 2), 22);
            detour(f, &entry, &[], hook as *const () as usize, &ORIG).unwrap();
            assert_eq!(call(10, 3, 4, 2), 22);
            assert_eq!(SEEN.load(Ordering::Relaxed), 19);
        }
    }

    #[test]
    fn other_code_is_left_alone() {
        static ORIG: AtomicUsize = AtomicUsize::new(0);
        let f = rip_function();
        // SAFETY: our function.
        unsafe {
            let before = std::slice::from_raw_parts(f as *const u8, 20).to_vec();
            let wrong = [0x8b, 0x05, 0x0b, 0x00, 0x00, 0x00];
            assert_eq!(detour(f, &wrong, &[2], 1, &ORIG), Err(DetourError::OtherCode(f)));
            assert_eq!(replace(f, &wrong, 1), Err(DetourError::OtherCode(f)));
            assert_eq!(detour(f, &before[..4], &[], 1, &ORIG), Err(DetourError::Length(4)));
            assert_eq!(detour(f, &before[..6], &[3], 1, &ORIG), Err(DetourError::Displacement(3)));
            assert_eq!(std::slice::from_raw_parts(f as *const u8, 20), &before[..]);
            assert_eq!(ORIG.load(Ordering::Relaxed), 0);
        }
    }

    #[test]
    fn a_replacement_and_a_call_site_reach_the_hook() {
        extern "win64" fn hook(x: u32) -> u32 {
            x * 3
        }
        let f = rip_function();
        // SAFETY: our functions.
        unsafe {
            replace(f, &[0x8b, 0x05, 0x0a, 0x00, 0x00, 0x00], hook as *const () as usize).unwrap();
            let call: F = std::mem::transmute(f);
            assert_eq!(call(5), 15);
            // sub rsp, 28h ; call g ; add rsp, 28h ; ret (g: x + 42), the
            // call at +4 (the frame a win64 callee expects).
            let g = rip_function();
            let caller = function(&[0x48, 0x83, 0xec, 0x28, 0, 0, 0, 0, 0, 0x48, 0x83, 0xc4, 0x28, 0xc3]);
            let call = caller + 4;
            let rel = i32::try_from(g as i64 - (call as i64 + 5)).expect("two mappings within 2 GiB");
            let mut old = [0xe8u8; 5];
            old[1..].copy_from_slice(&rel.to_le_bytes());
            std::ptr::copy_nonoverlapping(old.as_ptr(), call as *mut u8, 5);
            let c: F = std::mem::transmute(caller);
            assert_eq!(c(1), 43);
            call_site(call, &old, hook as *const () as usize).unwrap();
            assert_eq!(c(1), 3);
        }
    }

    /// A group goes in all or none: one entry that differs leaves every
    /// hook out, and `before` is not called.
    #[test]
    fn a_group_goes_in_all_or_none() {
        static PLACED: AtomicBool = AtomicBool::new(false);
        static BEFORE: AtomicUsize = AtomicUsize::new(0);
        static O1: AtomicUsize = AtomicUsize::new(0);
        static O2: AtomicUsize = AtomicUsize::new(0);
        extern "win64" fn hook(x: u32) -> u32 {
            // SAFETY: the copy of the first function.
            unsafe { std::mem::transmute::<usize, F>(O1.load(Ordering::Acquire))(x) * 2 }
        }
        // One image of two functions, 0x100 apart.
        let image = function(&[]);
        let one = rip_function();
        // SAFETY: our memory.
        unsafe {
            std::ptr::copy_nonoverlapping(one as *const u8, image as *mut u8, 20);
            std::ptr::copy_nonoverlapping(one as *const u8, (image + 0x100) as *mut u8, 20);
        }
        let entry: &'static [u8] = &[0x8b, 0x05, 0x0a, 0x00, 0x00, 0x00];
        let h = |rva, entry, original| TitleHook { name: "f", rva, entry, rip_relative: &[2], kind: Kind::Detour, hook: hook as *const () as usize, original };
        let bad = HookGroup {
            what: "test",
            hooks: vec![h(0, entry, &O1), h(0x100, &[0x8b, 0x05, 0x0a, 0x00, 0x00, 0x01], &O2)],
            before: Some(|b| BEFORE.store(b, Ordering::Relaxed)),
            placed: &PLACED,
        };
        // SAFETY: our image.
        unsafe {
            assert_eq!(place_group(image, 0x1000, &bad), Placed::Differs(1));
            assert_eq!(*(image as *const u8), 0x8b, "nothing placed");
            assert_eq!(BEFORE.load(Ordering::Relaxed), 0);
            assert!(!PLACED.load(Ordering::Relaxed));
            let outside = HookGroup { what: "test", hooks: vec![h(0xffe, entry, &O1)], before: None, placed: &PLACED };
            assert_eq!(place_group(image, 0x1000, &outside), Placed::Differs(0));
            let good = HookGroup { what: "test", hooks: vec![h(0, entry, &O1)], before: Some(|b| BEFORE.store(b, Ordering::Relaxed)), placed: &PLACED };
            assert_eq!(place_group(image, 0x1000, &good), Placed::All);
            assert_eq!(BEFORE.load(Ordering::Relaxed), image);
            assert!(PLACED.load(Ordering::Relaxed));
            assert_eq!(std::mem::transmute::<usize, F>(image)(1), 86);
        }
    }
}
