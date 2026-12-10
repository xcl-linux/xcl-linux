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
        let _ = xl_nt::image::TITLE_IMPORT.set(modules::bink::wrap);
        for m in registry() {
            for dll in m.dlls {
                let name = dll.trim_end_matches('*').trim_end_matches('-');
                let family: &'static str = Box::leak(xl_nt::exports::family_of(name).into_boxed_str());
                xl_nt::exports::register(family, m.exports.iter().map(|e| (e.name, e.address)).collect());
            }
        }
    });
}

/// Puts the title's memory on the Vulkan device (unless `XCL_NO_GPU`): call
/// before the title runs.
pub fn install_gpu() -> bool {
    if std::env::var_os("XCL_NO_GPU").is_some() {
        return false;
    }
    xl_vk::want_instance_extensions(xl_window::vulkan_extensions());
    xl_gpu::vk_memory::install()
}
