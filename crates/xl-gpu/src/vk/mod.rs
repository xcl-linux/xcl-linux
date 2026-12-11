//! D3D12.X on Vulkan (stage 5). The portable layer records what the title
//! does; this runs it:
//!
//! * [`heaps`]: the title's shader-visible descriptor heaps as descriptor
//!   buffers, one array per descriptor type, in the title's slot order
//!   (what `xl-spirv`'s `HeapMapper` indexes);
//! * [`pipes`]: translated shaders → SPIR-V → pipelines, with one layout
//!   scheme for all: heaps in sets 0–8, static samplers in set 9, root
//!   descriptors (addresses) then user data in the push constants;
//! * [`record`]: list calls written down, then replayed into a Vulkan
//!   command buffer at submission.
//!
//! The title's memory is on the GPU at its own addresses
//! ([`crate::vk_memory`]): every buffer is an address in the space.

pub(crate) mod bench;
pub(crate) mod cache;
pub(crate) mod clamps;
pub(crate) mod formats;
pub(crate) mod heaps;
pub(crate) mod timing;
pub(crate) mod workers;
pub(crate) mod slotpool;
pub(crate) mod completion;
pub(crate) mod copyback;
pub(crate) mod depthtwin;
pub(crate) mod ahead;
pub(crate) mod lane;
pub(crate) mod merge;
pub(crate) mod images;
pub(crate) mod texahead;
mod transfer;
pub(crate) mod pipes;
pub(crate) mod quad;
pub(crate) mod present;
pub(crate) mod record;
pub(crate) mod profile;
pub(crate) mod samplers;
pub(crate) mod tablefill;

use xl_vk::Gpu;

/// The device, when the title's memory is on it (else nothing runs).
pub(crate) fn gpu() -> Option<&'static Gpu> {
    crate::vk_memory::space()?;
    xl_vk::gpu().ok()
}

/// The GPU address of title address `va` (0 stays 0: a null view).
pub(crate) fn address(va: u64) -> u64 {
    if va == 0 {
        return 0;
    }
    match crate::vk_memory::gpu_address(va as usize) {
        Some(a) => a,
        None => {
            static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            // (Read first: slot syncs on several threads come here at once.)
            if SEEN.load(std::sync::atomic::Ordering::Relaxed) < 32 && SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 32 {
                tracing::warn!("vulkan: title address {va:#x} is not in the GPU's space (given as 0) at frame {}", crate::queue::frames_now());
            }
            0
        }
    }
}

/// Logs `what` the first time a `key` is seen.
pub(crate) fn once(key: &str, what: std::fmt::Arguments) {
    let text = what.to_string();
    if text.contains("device has been lost") || text.contains("DEVICE_LOST") {
        // Nothing runs on a lost device: stop rather than limp on.
        eprintln!("xel-linux: vulkan: the device was lost ({text}) at frame {}; XEL_VK_EACH=<frame> names the draw", crate::queue::frames_now());
        std::process::exit(3);
    }
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<String>>> = std::sync::Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.get_or_insert_with(Default::default).insert(key.to_owned()) {
        tracing::warn!("vulkan: {what}");
    }
}
