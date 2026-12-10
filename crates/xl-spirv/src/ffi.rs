//! The parts of dxil-spirv's C API (`third_party/dxil-spirv/dxil_spirv_c.h`,
//! API 2.79) this crate calls. Layouts follow the header: C enums are 32
//! bits, `dxil_spv_bool` is one byte.

#![allow(non_camel_case_types, dead_code)]

use std::ffi::{c_char, c_uint, c_void};

pub type dxil_spv_bool = u8;
pub type dxil_spv_result = i32;
pub const DXIL_SPV_SUCCESS: dxil_spv_result = 0;

pub type dxil_spv_parsed_blob = *mut c_void;
pub type dxil_spv_converter = *mut c_void;

pub const LOG_DEBUG: u32 = 0;
pub const LOG_WARN: u32 = 1;
pub const LOG_ERROR: u32 = 2;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct dxil_spv_d3d_binding {
    pub stage: u32,
    pub kind: u32,
    pub resource_index: c_uint,
    pub register_space: c_uint,
    pub register_index: c_uint,
    pub range_size: c_uint,
    pub alignment: c_uint,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct dxil_spv_bindless {
    pub heap_root_offset: c_uint,
    pub use_heap: dxil_spv_bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct dxil_spv_vulkan_binding {
    pub set: c_uint,
    pub binding: c_uint,
    /// Union with `input_attachment_index`.
    pub root_constant_index: c_uint,
    pub bindless: dxil_spv_bindless,
    pub descriptor_type: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct dxil_spv_uav_d3d_binding {
    pub d3d_binding: dxil_spv_d3d_binding,
    pub has_counter: dxil_spv_bool,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct dxil_spv_srv_vulkan_binding {
    pub buffer_binding: dxil_spv_vulkan_binding,
    pub offset_binding: dxil_spv_vulkan_binding,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct dxil_spv_uav_vulkan_binding {
    pub buffer_binding: dxil_spv_vulkan_binding,
    pub counter_binding: dxil_spv_vulkan_binding,
    pub offset_binding: dxil_spv_vulkan_binding,
}

/// `dxil_spv_cbv_vulkan_binding`: a union of a Vulkan binding and a push
/// constant offset (its first word), then the flag choosing between them.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct dxil_spv_cbv_vulkan_binding {
    pub uniform_binding: dxil_spv_vulkan_binding,
    pub push_constant: dxil_spv_bool,
}

#[repr(C)]
pub struct dxil_spv_compiled_spirv {
    pub data: *const c_void,
    pub size: usize,
}

pub type srv_cb = unsafe extern "C" fn(
    *mut c_void,
    *const dxil_spv_d3d_binding,
    *mut dxil_spv_srv_vulkan_binding,
) -> dxil_spv_bool;
pub type sampler_cb = unsafe extern "C" fn(
    *mut c_void,
    *const dxil_spv_d3d_binding,
    *mut dxil_spv_vulkan_binding,
) -> dxil_spv_bool;
pub type uav_cb = unsafe extern "C" fn(
    *mut c_void,
    *const dxil_spv_uav_d3d_binding,
    *mut dxil_spv_uav_vulkan_binding,
) -> dxil_spv_bool;
pub type cbv_cb = unsafe extern "C" fn(
    *mut c_void,
    *const dxil_spv_d3d_binding,
    *mut dxil_spv_cbv_vulkan_binding,
) -> dxil_spv_bool;
pub type log_cb = unsafe extern "C" fn(*mut c_void, u32, *const c_char);

// Option ids (`dxil_spv_option`).
pub const OPTION_SHADER_DEMOTE_TO_HELPER: u32 = 1;
pub const OPTION_PHYSICAL_STORAGE_BUFFER: u32 = 7;
pub const OPTION_SBT_DESCRIPTOR_SIZE_LOG2: u32 = 8;
pub const OPTION_SSBO_ALIGNMENT: u32 = 9;
pub const OPTION_TYPED_UAV_READ_WITHOUT_FORMAT: u32 = 10;
pub const OPTION_SHADER_SOURCE_FILE: u32 = 11;
pub const OPTION_BINDLESS_OFFSET_BUFFER_LAYOUT: u32 = 13;
pub const OPTION_STORAGE_INPUT_OUTPUT_16BIT: u32 = 14;
pub const OPTION_SHADER_I8_DOT: u32 = 17;
pub const OPTION_SCALAR_BLOCK_LAYOUT: u32 = 20;
pub const OPTION_BARYCENTRIC_KHR: u32 = 21;
pub const OPTION_DENORM_PRESERVE_SUPPORT: u32 = 26;
pub const OPTION_PRECISE_CONTROL: u32 = 30;
pub const OPTION_SUBGROUP_PROPERTIES: u32 = 34;
pub const OPTION_QUAD_CONTROL_RECONVERGENCE: u32 = 37;
pub const OPTION_COMPUTE_SHADER_DERIVATIVES: u32 = 40;
pub const OPTION_FLOAT8_SUPPORT: u32 = 46;
pub const OPTION_FLOAT_CONTROLS_2: u32 = 54;

/// An option whose payload is booleans only (`supported`, `enabled`, ...).
#[repr(C)]
pub struct OptBools<const N: usize> {
    pub ty: u32,
    pub v: [dxil_spv_bool; N],
}

/// An option whose payload is 32-bit words only.
#[repr(C)]
pub struct OptWords<const N: usize> {
    pub ty: u32,
    pub v: [c_uint; N],
}

#[repr(C)]
pub struct OptString {
    pub ty: u32,
    pub name: *const c_char,
}

unsafe extern "C" {
    pub fn dxil_spv_get_version(major: *mut c_uint, minor: *mut c_uint, patch: *mut c_uint);
    pub fn dxil_spv_parse_dxil_blob(
        data: *const c_void,
        size: usize,
        blob: *mut dxil_spv_parsed_blob,
    ) -> dxil_spv_result;
    pub fn dxil_spv_parse_dxil(
        data: *const c_void,
        size: usize,
        blob: *mut dxil_spv_parsed_blob,
    ) -> dxil_spv_result;
    pub fn dxil_spv_parsed_blob_get_shader_stage(blob: dxil_spv_parsed_blob) -> u32;
    pub fn dxil_spv_parsed_blob_free(blob: dxil_spv_parsed_blob);
    pub fn dxil_spv_set_thread_log_callback(cb: Option<log_cb>, userdata: *mut c_void);

    pub fn dxil_spv_create_converter(
        blob: dxil_spv_parsed_blob,
        converter: *mut dxil_spv_converter,
    ) -> dxil_spv_result;
    pub fn dxil_spv_converter_free(converter: dxil_spv_converter);
    pub fn dxil_spv_converter_set_srv_remapper(c: dxil_spv_converter, cb: srv_cb, ud: *mut c_void);
    pub fn dxil_spv_converter_set_sampler_remapper(
        c: dxil_spv_converter,
        cb: sampler_cb,
        ud: *mut c_void,
    );
    pub fn dxil_spv_converter_set_uav_remapper(c: dxil_spv_converter, cb: uav_cb, ud: *mut c_void);
    pub fn dxil_spv_converter_set_cbv_remapper(c: dxil_spv_converter, cb: cbv_cb, ud: *mut c_void);
    pub fn dxil_spv_converter_set_root_constant_word_count(c: dxil_spv_converter, words: c_uint);
    pub fn dxil_spv_converter_set_root_descriptor_count(c: dxil_spv_converter, count: c_uint);
    pub fn dxil_spv_converter_add_option(
        c: dxil_spv_converter,
        option: *const c_void,
    ) -> dxil_spv_result;
    pub fn dxil_spv_converter_run(c: dxil_spv_converter) -> dxil_spv_result;
    pub fn dxil_spv_converter_get_compiled_spirv(
        c: dxil_spv_converter,
        compiled: *mut dxil_spv_compiled_spirv,
    ) -> dxil_spv_result;
    pub fn dxil_spv_converter_get_compiled_entry_point(
        c: dxil_spv_converter,
        entry: *mut *const c_char,
    ) -> dxil_spv_result;
    pub fn dxil_spv_converter_uses_subgroup_size(c: dxil_spv_converter) -> dxil_spv_bool;
    pub fn dxil_spv_converter_get_compute_workgroup_dimensions(
        c: dxil_spv_converter,
        x: *mut c_uint,
        y: *mut c_uint,
        z: *mut c_uint,
    ) -> dxil_spv_result;
    pub fn dxil_spv_converter_get_compute_wave_size_range(
        c: dxil_spv_converter,
        wave_size: *mut c_uint,
        wave_size_max: *mut c_uint,
        wave_size_preferred: *mut c_uint,
    ) -> dxil_spv_result;
}
