//! `d3d12_xs.dll`: virtual memory setup, device creation, root signature
//! serialization. The device and everything it creates live in
//! `xl-gpu`.

use std::ffi::c_void;

use crate::gpu::device;
use crate::gpu::object::{HRESULT, Iid, Object};

use crate::{HleExport, HleModule};

/// Device creation; first hands the device the title's general allocator
/// (`XMemAlloc`, which honours the title's hooks) for resource memory.
extern "win64" fn create_device(
    adapter: *const c_void,
    parameters: *const u32,
    iid: *const Iid,
    out: *mut *const Object,
) -> HRESULT {
    // SAFETY: the same routines with pointer-typed signatures.
    crate::gpu::resource::use_allocator(unsafe { std::mem::transmute::<extern "win64" fn(usize, u64) -> usize, _>(super::xmem::XMemAlloc) }, unsafe { std::mem::transmute::<extern "win64" fn(usize, u64), _>(super::xmem::XMemFree) });
    crate::gpu::resource::use_page_planner(super::xmem::plan_aliases);
    #[cfg(windows)]
    crate::gpu::on_failure(host_gpu_failed);
    device::create(adapter, parameters, iid, out)
}

/// A host GPU failure ends the run like a crash: reported to the crash log,
/// then the process ends as the console ends a title.
#[cfg(windows)]
fn host_gpu_failed(what: &str) -> ! {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
    crate::loader::log_crash(&format!("VIctory: host GPU failure: {what}"));
    crate::gpu::pipeline::known::flush_on_gpu_failure();
    const DXGI_ERROR_DEVICE_REMOVED: u32 = 0x887A_0005;
    // SAFETY: ends our own process.
    unsafe { TerminateProcess(GetCurrentProcess(), DXGI_ERROR_DEVICE_REMOVED) };
    unreachable!("the process has ended")
}

/// Translates `container` into the cache ([`use_shader_cache`]) ahead of
/// any run: whether it was there already, or why it does not translate.
pub fn precompile(container: &[u8]) -> Result<bool, String> {
    crate::gpu::shader_cache::precompile(container)
}

/// Of the cached translations met since the start: those an earlier build
/// of the translator made, those translated again, and those that came out
/// different (`crate::gpu::shader_cache`).
pub fn stale_shaders() -> (u64, u64, u64) {
    crate::gpu::shader_cache::stale_counts()
}

/// The fork's offline warm-up (`victory translate --warm`), by
/// [`precompile`]: whether it was translated now.
pub fn warm_shader(container: &[u8]) -> Result<bool, String> {
    crate::gpu::shader_cache::precompile(container).map(|was_there| !was_there)
}

/// Keeps the host's translations of the title's shaders in `dir` (a
/// folder of the cache) across runs, and its compiled pipelines beside it
/// (`pipelines`).
pub fn use_shader_cache(dir: std::path::PathBuf) {
    #[cfg(windows)]
    crate::gpu::pipeline::use_pipeline_cache(dir.with_file_name("pipelines"));
    crate::gpu::shader_cache::use_shader_cache(dir);
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "d3d12x",
        dlls: &["d3d12_xs.dll"],
        exports: vec![
            HleExport {
                name: "D3D12ConfigureVirtualMemoryX",
                address: device::configure_virtual_memory as *const () as usize,
            },
            HleExport {
                name: "D3D12XboxCreateDevice",
                address: create_device as *const () as usize,
            },
            HleExport {
                name: "D3D12SerializeRootSignature",
                address: crate::gpu::root::serialize as *const () as usize,
            },
            HleExport {
                name: "D3D12SerializeVersionedRootSignature",
                address: crate::gpu::root::serialize_versioned as *const () as usize,
            },
            // The AMD upscaler's (Series S).
            HleExport {
                name: "D3D12CreateRootSignatureDeserializer",
                address: crate::gpu::root::create_deserializer as *const () as usize,
            },
            HleExport {
                name: "D3D12CreateVersionedRootSignatureDeserializer",
                address: crate::gpu::root::create_versioned_deserializer as *const () as usize,
            },
            // A data import: the title reads the id at this address.
            HleExport {
                name: "IID_ID3D12Device",
                address: (&raw const device::IID) as usize,
            },
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_interface_id_import_is_bound_to_data() {
        crate::register();
        let address = xl_nt::exports::lookup("d3d12_xs.dll", "IID_ID3D12Device").expect("bound");
        // SAFETY: our static interface id.
        assert_eq!(unsafe { *(address as *const [u8; 16]) }, device::IID);
    }
}
