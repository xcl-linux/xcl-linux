//! The console API surface: one module per area, each registered with the
//! PE environment under the DLL names the title imports.

pub mod gpu;
pub mod loader;
pub mod modules;
mod registry;
pub mod runtime;

pub use registry::{HleExport, HleModule, registry};

/// Registers every module's exports with `xl-nt` (once).
pub fn register() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        modules::wasapi::register();
        let _ = xl_nt::image::TITLE_IMPORT.set(|dll, name, address| xl_gpu::rt::import(dll, name, modules::bink::wrap(dll, name, address)));
        xl_gpu::rt::register();
        for m in registry() {
            for dll in m.dlls {
                let name = dll.trim_end_matches('*').trim_end_matches('-');
                let family: &'static str = Box::leak(xl_nt::exports::family_of(name).into_boxed_str());
                xl_nt::exports::register(family, m.exports.iter().map(|e| (e.name, e.address)).collect());
            }
        }
    });
}

/// Puts the title's memory on the Vulkan device (unless `XEL_NO_GPU`): call
/// before the title runs.
pub fn install_gpu() -> bool {
    if std::env::var_os("XEL_NO_GPU").is_some() {
        return false;
    }
    xl_vk::want_instance_extensions(xl_window::vulkan_extensions());
    xl_gpu::streamed::install();
    xl_gpu::mips::install();
    xl_gpu::fencewait::install();
    #[cfg(not(windows))]
    xl_gpu::heapfeed::install();
    xl_gpu::vk_memory::install()
}

/// Why the title cannot run on the GPU found ([`install_gpu`] found no way
/// to share the title's memory with it), if so.
pub fn gpu_fatal() -> Option<&'static str> {
    xl_gpu::vk_memory::fatal()
}

/// `xel-linux gpu-check`: the device, its driver and the way the title's
/// memory would be shared with it (`XEL_HOST_MEMORY`), without a title;
/// `round_trip`: also a small sparse-bound round trip through it.
pub fn gpu_check(round_trip: bool) -> Result<(), String> {
    xl_vk::want_instance_extensions(xl_window::vulkan_extensions());
    let gpu = xl_vk::gpu().map_err(|e| format!("no Vulkan device: {e}"))?;
    let mode = xl_vk::space::host_memory(gpu)?;
    if round_trip {
        eprintln!("xel-linux: gpu-check: a round trip through a 64 GiB sparse space by {}", mode.name());
        let space = xl_vk::space::Space::with(gpu, 1 << 36, mode).map_err(|e| format!("{e:#}"))?;
        space.self_check(gpu).map_err(|e| format!("{e:#}"))?;
        eprintln!("xel-linux: gpu-check: the round trip by {} worked", mode.name());
    }
    Ok(())
}
