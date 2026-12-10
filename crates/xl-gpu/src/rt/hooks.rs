//! The title's calls into `XboxBvhBuilder.dll`, and its structure
//! memory's two functions, hooked (`XEL_HOST_RT=1`). After LarpCity
//! `crates/larp-gpu/src/bvh.rs` and `apps/larp/src/{run,hooks}.rs`
//! (larpcity/larp, GPL-3.0-or-later).
//!
//! - **imports** ([`import`], from the loader's binding of the title's
//!   imports): `BuildRaytracingAccelerationStructureBatched2X`,
//!   `RehydrateRaytracingAccelerationStructureBatched2X` and
//!   `CopyRaytracingAccelerationStructure` are ours; each call is read
//!   ([`super::inputs`]) and written down on the title's list as one
//!   host operation ([`super::host::Op`]), and the DLL's function is not
//!   called (none of its builder programs runs). The DLL's prebuild,
//!   constructor, destructor and `Set64BitMortonCodes` run: the title
//!   sizes and allocates its structure memory as on the console.
//! - **detours** of `xmem_alloc_wc_256_or_break(size)` (+0x56abf90) and
//!   `xmem_free_bvh(memory)` (+0xbfafb0): the blocks the first hands out
//!   are noted with their size, and a free ends the host structures in
//!   what it gives back ([`super::host::freed`]); both functions then run
//!   as they were.
//!
//! The calls go to the host only while the detours are in place and the
//! device has ray tracing ([`usable`]); otherwise each goes to the DLL's
//! own function as before.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use xl_nt::detour::{HookGroup, Kind, TitleHook};

use super::host::{self, C_CALL_BUILDS, C_CALL_COPIES, C_CALL_REHYDRATES, C_POSTS_OTHER, Op, count};
use super::inputs::{self, Title};
use crate::object::This;

/// The DLL's functions as the title's imports were bound.
static BUILD: AtomicUsize = AtomicUsize::new(0);
static REHYDRATE: AtomicUsize = AtomicUsize::new(0);
static COPY: AtomicUsize = AtomicUsize::new(0);

/// The functions as they were (detours).
static ALLOC: AtomicUsize = AtomicUsize::new(0);
static FREE: AtomicUsize = AtomicUsize::new(0);
/// Both detours are placed.
static PLACED: AtomicBool = AtomicBool::new(false);

const DLL: &str = "xboxbvhbuilder";
const BUILD_NAME: &str = "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@";
const REHYDRATE_NAME: &str = "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@";
const COPY_NAME: &str = "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@";

/// Whether a bound import of `dll` named `name` is one of the three the
/// host answers: its slot for the DLL's function and our hook.
fn ours(dll: &str, name: &str) -> Option<(&'static AtomicUsize, usize)> {
    let d = dll.to_ascii_lowercase();
    if d.trim_end_matches(".dll") != DLL {
        return None;
    }
    if name.starts_with(BUILD_NAME) {
        Some((&BUILD, build as *const () as usize))
    } else if name.starts_with(REHYDRATE_NAME) {
        Some((&REHYDRATE, rehydrate as *const () as usize))
    } else if name.starts_with(COPY_NAME) {
        Some((&COPY, copy as *const () as usize))
    } else {
        None
    }
}

/// The address a title import of `dll`'s `name` is bound to: our hook for
/// the three calls the host answers (with `XEL_HOST_RT=1`), else
/// `address` as it was.
pub fn import(dll: &str, name: &str, address: usize) -> usize {
    if address == 0 || !super::on() {
        return address;
    }
    match ours(dll, name) {
        Some((slot, hook)) => {
            slot.store(address, Ordering::Release);
            tracing::info!(name, "host ray tracing: the title's import is ours");
            hook
        }
        None => address,
    }
}

/// Whether the calls go to the host now: the detours are placed and the
/// device has ray tracing.
fn usable() -> bool {
    PLACED.load(Ordering::Acquire) && crate::vk::gpu().is_some_and(|g| g.rt.is_some())
}

/// Writes `op` down on the title's list `list`.
fn record(list: This, op: Op) {
    crate::list::rec(list, crate::vk::record::Cmd::Rt(Arc::new(op)));
}

/// In place of `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X(list, count,
/// descs)` (80-byte descriptions).
extern "win64" fn build(this: usize, list: This, n: u32, descs: u64) {
    if !usable() {
        // SAFETY: the DLL's function as the import was bound, called as
        // the title calls it.
        let f: extern "win64" fn(usize, This, u32, u64) = unsafe { std::mem::transmute(BUILD.load(Ordering::Acquire)) };
        return f(this, list, n, descs);
    }
    count(C_CALL_BUILDS, 1);
    let (asked, other) = inputs::builds(&Title, n, descs);
    count(C_POSTS_OTHER, u64::from(other));
    if !asked.is_empty() {
        record(list, Op::Build { asked, rehydrate: false });
    }
}

/// In place of `RehydrateRaytracingAccelerationStructureBatched2X(list, count, descs, cpu)`
/// (48-byte D3D12 descriptions): full builds of the inputs (the
/// dehydrated bytes are not read). S_OK.
extern "win64" fn rehydrate(this: usize, list: This, n: u32, descs: u64, cpu: u64) -> i32 {
    if !usable() {
        // SAFETY: as [`build`]'s.
        let f: extern "win64" fn(usize, This, u32, u64, u64) -> i32 = unsafe { std::mem::transmute(REHYDRATE.load(Ordering::Acquire)) };
        return f(this, list, n, descs, cpu);
    }
    count(C_CALL_REHYDRATES, 1);
    let asked = inputs::rehydrates(&Title, n, descs);
    if !asked.is_empty() {
        record(list, Op::Build { asked, rehydrate: true });
    }
    0
}

/// In place of `CopyRaytracingAccelerationStructure(list, dest, source, mode)`.
extern "win64" fn copy(this: usize, list: This, dest: u64, source: u64, mode: u32) {
    if !usable() {
        // SAFETY: as [`build`]'s.
        let f: extern "win64" fn(usize, This, u64, u64, u32) = unsafe { std::mem::transmute(COPY.load(Ordering::Acquire)) };
        return f(this, list, dest, source, mode);
    }
    count(C_CALL_COPIES, 1);
    record(list, Op::Copy { dest, source, mode });
}

/// Blocks of structure memory the title's allocator handed out, by
/// address: their size.
static BLOCKS: Mutex<BTreeMap<u64, u64>> = Mutex::new(BTreeMap::new());

/// In place of `xmem_alloc_wc_256_or_break(size)`: the block it makes is
/// noted with its size.
extern "win64" fn alloc(size: u64) -> u64 {
    // SAFETY: the function as it was, which takes the size and returns
    // the address.
    let original: extern "win64" fn(u64) -> u64 = unsafe { std::mem::transmute(ALLOC.load(Ordering::Acquire)) };
    let at = original(size);
    if at != 0 {
        BLOCKS.lock().unwrap_or_else(|e| e.into_inner()).insert(at, size);
    }
    at
}

/// In place of `xmem_free_bvh(memory)`: the host structures in what is
/// given back end (a block's whole range, else the one structure at the
/// address: a range of the title's arena), then the function as it was
/// runs. Its `rax` is passed back (no caller reads it).
extern "win64" fn free(memory: u64) -> u64 {
    if memory != 0 {
        let len = BLOCKS.lock().unwrap_or_else(|e| e.into_inner()).remove(&memory).unwrap_or(0);
        host::freed(memory, len);
    }
    // SAFETY: the function as it was, which takes the address.
    let original: extern "win64" fn(u64) -> u64 = unsafe { std::mem::transmute(FREE.load(Ordering::Acquire)) };
    original(memory)
}

/// Asks for the two detours (with `XEL_HOST_RT=1`): call before the
/// title is loaded. Their entries are this build's (1.0.2.1); another
/// build's are left alone, and the calls then stay the DLL's.
pub fn register() {
    if !super::on() {
        return;
    }
    xl_nt::detour::register(HookGroup {
        what: "host ray tracing: the title's structure memory",
        hooks: vec![
            TitleHook {
                name: "xmem_alloc_wc_256_or_break",
                rva: 0x56a_bf90,
                // sub rsp, 28h ; mov dl, 1
                entry: &[0x48, 0x83, 0xec, 0x28, 0xb2, 0x01],
                rip_relative: &[],
                kind: Kind::Detour,
                hook: alloc as *const () as usize,
                original: &ALLOC,
            },
            TitleHook {
                name: "xmem_free_bvh",
                rva: 0xbf_afb0,
                // push rsi ; sub rsp, 20h
                entry: &[0x56, 0x48, 0x83, 0xec, 0x20],
                rip_relative: &[],
                kind: Kind::Detour,
                hook: free as *const () as usize,
                original: &FREE,
            },
        ],
        before: None,
        placed: &PLACED,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_three_calls_of_the_builder_are_ours() {
        let build = "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z";
        let rehydrate = "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z";
        let copy = "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z";
        let prebuild = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@QEAAXPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS@@PEBUD3D12XBOX_XDXR_STREAM_DESC@@PEAUD3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO@@@Z";
        assert!(std::ptr::eq(ours("XboxBvhBuilder.dll", build).unwrap().0, &BUILD));
        assert!(std::ptr::eq(ours("xboxbvhbuilder.DLL", rehydrate).unwrap().0, &REHYDRATE));
        assert!(std::ptr::eq(ours("XboxBvhBuilder", copy).unwrap().0, &COPY));
        assert!(ours("XboxBvhBuilder.dll", prebuild).is_none(), "the console's prebuild sizes the title's memory");
        assert!(ours("XboxBvhBuilder.dll", "??1XboxBvhBuilder@@QEAA@XZ").is_none());
        assert!(ours("d3d12_xs.dll", build).is_none());
    }
}
