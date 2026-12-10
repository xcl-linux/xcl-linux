//! DXIL → SPIR-V, through dxil-spirv (vendored in `third_party/dxil-spirv`,
//! MIT, with the RADV BVH node-test patch; see `THIRD_PARTY.md`).
//!
//! [`dxil_to_spirv`] takes a DXIL container (DXBC with a `DXIL` part, as
//! `xl-shader` emits it) and returns SPIR-V words for Vulkan 1.3. The option
//! set is the one vkd3d-proton gives dxil-spirv for an SM 6.6 title on a
//! device with the matching features ([`Options`]; defaults describe a
//! current RADV device). Where each D3D12 resource goes in Vulkan is the
//! caller's choice ([`ResourceMapper`]): the Vulkan backend decides that;
//! [`HeapMapper`] is a default in the style of vkd3d-proton's bindless mode
//! (descriptor heaps as unsized arrays, one set per descriptor type; root
//! descriptors as buffer device addresses in push constants).

mod ffi;

use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char, c_uint, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Shader stage of a DXIL module (`dxil_spv_shader_stage`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Stage {
    Unknown,
    Vertex,
    Hull,
    Domain,
    Geometry,
    Pixel,
    Compute,
    Intersection,
    ClosestHit,
    Miss,
    AnyHit,
    RayGeneration,
    Callable,
    Amplification,
    Mesh,
}

impl Stage {
    fn from_raw(v: u32) -> Self {
        use Stage::*;
        [
            Unknown,
            Vertex,
            Hull,
            Domain,
            Geometry,
            Pixel,
            Compute,
            Intersection,
            ClosestHit,
            Miss,
            AnyHit,
            RayGeneration,
            Callable,
            Amplification,
            Mesh,
        ]
        .get(v as usize)
        .copied()
        .unwrap_or(Unknown)
    }
}

/// D3D12 resource class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceClass {
    Srv,
    Uav,
    Cbv,
    Sampler,
}

/// DXIL resource kinds (`dxil_spv_resource_kind`, the DXIL enum).
pub mod kind {
    pub const TEXTURE_1D: u32 = 1;
    pub const TEXTURE_2D: u32 = 2;
    pub const TEXTURE_2DMS: u32 = 3;
    pub const TEXTURE_3D: u32 = 4;
    pub const TEXTURE_CUBE: u32 = 5;
    pub const TEXTURE_1D_ARRAY: u32 = 6;
    pub const TEXTURE_2D_ARRAY: u32 = 7;
    pub const TEXTURE_2DMS_ARRAY: u32 = 8;
    pub const TEXTURE_CUBE_ARRAY: u32 = 9;
    pub const TYPED_BUFFER: u32 = 10;
    pub const RAW_BUFFER: u32 = 11;
    pub const STRUCTURED_BUFFER: u32 = 12;
    pub const CONSTANT_BUFFER: u32 = 13;
    pub const SAMPLER: u32 = 14;
    pub const TBUFFER: u32 = 15;
    pub const RT_ACCELERATION_STRUCTURE: u32 = 16;
}

/// A resource as the DXIL module declares it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct D3dBinding {
    pub stage: Stage,
    /// One of [`kind`].
    pub kind: u32,
    pub resource_index: u32,
    pub space: u32,
    pub register: u32,
    /// Descriptors in the range; `u32::MAX` unbounded.
    pub range_size: u32,
    /// 16 for raw buffers, the stride for structured buffers, else 0.
    pub alignment: u32,
}

impl D3dBinding {
    /// An SM 6.6 `ResourceDescriptorHeap[]` / `SamplerDescriptorHeap[]`
    /// access (dxil-spirv's marker: space, register and range all `!0`).
    pub fn is_heap(&self) -> bool {
        self.space == u32::MAX && self.register == u32::MAX && self.range_size == u32::MAX
    }

    fn from_raw(b: &ffi::dxil_spv_d3d_binding) -> Self {
        Self {
            stage: Stage::from_raw(b.stage),
            kind: b.kind,
            resource_index: b.resource_index,
            space: b.register_space,
            register: b.register_index,
            range_size: b.range_size,
            alignment: b.alignment,
        }
    }
}

/// How a Vulkan descriptor implements the resource
/// (`dxil_spv_vulkan_descriptor_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DescriptorType {
    /// The obvious type: image, sampler, texel buffer, UBO for CBVs.
    #[default]
    Identity,
    Ssbo,
    TexelBuffer,
    /// A 64-bit address in the push constants (root descriptor).
    BufferDeviceAddress,
    Ubo,
    SsboScalarAligned,
}

/// Where a resource lives in Vulkan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VkBinding {
    pub set: u32,
    pub binding: u32,
    /// Bindless: the push-constant word holding the table offset
    /// (`u32::MAX`: none). Buffer device address: the root descriptor index.
    pub root_constant_index: u32,
    /// Bindless: constant offset into the heap.
    pub heap_root_offset: u32,
    /// The binding is an unsized array indexed by heap index.
    pub use_heap: bool,
    pub descriptor_type: DescriptorType,
}

impl VkBinding {
    fn raw(&self) -> ffi::dxil_spv_vulkan_binding {
        ffi::dxil_spv_vulkan_binding {
            set: self.set,
            binding: self.binding,
            root_constant_index: self.root_constant_index,
            bindless: ffi::dxil_spv_bindless {
                heap_root_offset: self.heap_root_offset,
                use_heap: u8::from(self.use_heap),
            },
            descriptor_type: self.descriptor_type as u32,
        }
    }
}

/// A constant buffer: a descriptor, or a range of the push constants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CbvMapping {
    Binding(VkBinding),
    /// `offset_words` into the root constants (after the root descriptors'
    /// addresses, as dxil-spirv lays the push constants out).
    PushConstant { offset_words: u32 },
}

/// A UAV and its counter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UavMapping {
    pub buffer: VkBinding,
    pub counter: Option<VkBinding>,
}

/// Decides where each D3D12 resource a module uses goes in Vulkan. `None`
/// refuses the module (dxil-spirv then fails the translation).
pub trait ResourceMapper {
    fn srv(&self, b: &D3dBinding) -> Option<VkBinding>;
    fn sampler(&self, b: &D3dBinding) -> Option<VkBinding>;
    fn uav(&self, b: &D3dBinding, has_counter: bool) -> Option<UavMapping>;
    fn cbv(&self, b: &D3dBinding) -> Option<CbvMapping>;
}

/// [`HeapMapper`]'s descriptor sets.
pub mod sets {
    /// `SamplerDescriptorHeap[]`.
    pub const SAMPLER_HEAP: u32 = 0;
    /// CBVs of `ResourceDescriptorHeap[]`, as uniform buffers.
    pub const CBV_HEAP: u32 = 1;
    /// Textures (sampled images).
    pub const SRV_IMAGE_HEAP: u32 = 2;
    /// Typed buffer SRVs (uniform texel buffers).
    pub const SRV_TEXEL_HEAP: u32 = 3;
    /// Raw and structured buffers, SRV and UAV (storage buffers).
    pub const SSBO_HEAP: u32 = 4;
    /// Storage images.
    pub const UAV_IMAGE_HEAP: u32 = 5;
    /// Typed buffer UAVs (storage texel buffers).
    pub const UAV_TEXEL_HEAP: u32 = 6;
    /// Acceleration structures.
    pub const ACCELERATION_HEAP: u32 = 7;
    /// UAV counters (storage texel buffers).
    pub const UAV_COUNTER_HEAP: u32 = 8;
    /// Static samplers: binding = register.
    pub const STATIC_SAMPLERS: u32 = 9;
    /// [`super::HeapMapper::fallback`]: other register bindings, binding =
    /// register, one set per class from here (SRV, UAV, CBV, sampler).
    pub const FALLBACK_BASE: u32 = 10;
}

/// A default [`ResourceMapper`] in the style of vkd3d-proton's bindless
/// model, without its heap lowering: heap accesses index unsized arrays (one
/// set per descriptor type, [`sets`]), root descriptors are buffer device
/// addresses in the push constants, root constants are push constants.
#[derive(Debug, Clone, Default)]
pub struct HeapMapper {
    /// Root CBV/SRV/UAV descriptors (class, space, register), in push
    /// constant order; [`Options::root_descriptors`] must be their count.
    pub root_descriptors: Vec<(ResourceClass, u32, u32)>,
    /// Constant buffers read from root constants: (space, register, offset
    /// in words into the root constants).
    pub push_constants: Vec<(u32, u32, u32)>,
    /// Samplers in this space are static samplers, binding = register
    /// + [`HeapMapper::static_sampler_base`].
    pub static_sampler_space: Option<u32>,
    /// The first binding of this stage's static samplers (a pipeline's
    /// stages with different ones share set 9 one after the other).
    pub static_sampler_base: u32,
    /// Map any other register binding to [`sets::FALLBACK_BASE`] + class,
    /// binding = register (else refuse it).
    pub fallback: bool,
}

impl HeapMapper {
    fn heap(set: u32, descriptor_type: DescriptorType) -> VkBinding {
        VkBinding {
            set,
            binding: 0,
            root_constant_index: u32::MAX,
            heap_root_offset: 0,
            use_heap: true,
            descriptor_type,
        }
    }

    fn root(&self, class: ResourceClass, b: &D3dBinding) -> Option<VkBinding> {
        let index = self
            .root_descriptors
            .iter()
            .position(|&(c, s, r)| c == class && s == b.space && r == b.register)?;
        Some(VkBinding {
            root_constant_index: index as u32,
            descriptor_type: DescriptorType::BufferDeviceAddress,
            ..VkBinding::default()
        })
    }

    fn fallback(&self, class: ResourceClass, b: &D3dBinding) -> Option<VkBinding> {
        self.fallback.then(|| VkBinding {
            set: sets::FALLBACK_BASE + class as u32,
            binding: b.register,
            ..VkBinding::default()
        })
    }

    fn is_buffer(kind: u32) -> bool {
        matches!(kind, kind::RAW_BUFFER | kind::STRUCTURED_BUFFER)
    }
}

impl ResourceMapper for HeapMapper {
    fn srv(&self, b: &D3dBinding) -> Option<VkBinding> {
        if b.is_heap() {
            return Some(match b.kind {
                k if Self::is_buffer(k) => Self::heap(sets::SSBO_HEAP, DescriptorType::Ssbo),
                kind::TYPED_BUFFER => Self::heap(sets::SRV_TEXEL_HEAP, DescriptorType::Identity),
                kind::RT_ACCELERATION_STRUCTURE => {
                    Self::heap(sets::ACCELERATION_HEAP, DescriptorType::Identity)
                }
                _ => Self::heap(sets::SRV_IMAGE_HEAP, DescriptorType::Identity),
            });
        }
        self.root(ResourceClass::Srv, b)
            .or_else(|| self.fallback(ResourceClass::Srv, b))
    }

    fn sampler(&self, b: &D3dBinding) -> Option<VkBinding> {
        if b.is_heap() {
            return Some(Self::heap(sets::SAMPLER_HEAP, DescriptorType::Identity));
        }
        if self.static_sampler_space == Some(b.space) {
            return Some(VkBinding {
                set: sets::STATIC_SAMPLERS,
                binding: self.static_sampler_base + b.register,
                ..VkBinding::default()
            });
        }
        self.fallback(ResourceClass::Sampler, b)
    }

    fn uav(&self, b: &D3dBinding, has_counter: bool) -> Option<UavMapping> {
        if b.is_heap() {
            let buffer = match b.kind {
                k if Self::is_buffer(k) => Self::heap(sets::SSBO_HEAP, DescriptorType::Ssbo),
                kind::TYPED_BUFFER => Self::heap(sets::UAV_TEXEL_HEAP, DescriptorType::Identity),
                _ => Self::heap(sets::UAV_IMAGE_HEAP, DescriptorType::Identity),
            };
            let counter = has_counter
                .then(|| Self::heap(sets::UAV_COUNTER_HEAP, DescriptorType::TexelBuffer));
            return Some(UavMapping { buffer, counter });
        }
        let buffer = self
            .root(ResourceClass::Uav, b)
            .or_else(|| self.fallback(ResourceClass::Uav, b))?;
        // Root UAVs have no counter in D3D12.
        (!has_counter || buffer.descriptor_type != DescriptorType::BufferDeviceAddress).then_some(
            UavMapping {
                buffer,
                counter: None,
            },
        )
    }

    fn cbv(&self, b: &D3dBinding) -> Option<CbvMapping> {
        if b.is_heap() {
            return Some(CbvMapping::Binding(Self::heap(
                sets::CBV_HEAP,
                DescriptorType::Identity,
            )));
        }
        if let Some(&(_, _, offset_words)) = self
            .push_constants
            .iter()
            .find(|&&(s, r, _)| s == b.space && r == b.register)
        {
            return Some(CbvMapping::PushConstant { offset_words });
        }
        self.root(ResourceClass::Cbv, b)
            .or_else(|| self.fallback(ResourceClass::Cbv, b))
            .map(CbvMapping::Binding)
    }
}

/// What the target device supports and how the push constants are laid out.
/// Each field turns on the dxil-spirv option vkd3d-proton turns on for that
/// device feature.
#[derive(Debug, Clone)]
pub struct Options {
    /// `VkPhysicalDeviceSubgroupSizeControlProperties`: smallest and largest
    /// subgroup size (RADV: 32 and 64).
    pub subgroup_min: u32,
    pub subgroup_max: u32,
    /// Root constants in the push constants, in 32-bit words (after the root
    /// descriptors' addresses).
    pub root_constant_words: u32,
    /// Root descriptors (64-bit addresses at the start of the push
    /// constants).
    pub root_descriptors: u32,
    /// `bufferDeviceAddress`: root descriptors as physical pointers.
    pub physical_storage_buffer: bool,
    /// `scalarBlockLayout`.
    pub scalar_block_layout: bool,
    /// `shaderDemoteToHelperInvocation`.
    pub demote_to_helper: bool,
    /// `shaderStorageImageReadWithoutFormat`.
    pub typed_uav_read_without_format: bool,
    /// `shaderIntegerDotProduct`.
    pub i8_dot: bool,
    /// `fragmentShaderBarycentric` (KHR).
    pub barycentric_khr: bool,
    /// `VK_KHR_compute_shader_derivatives`.
    pub compute_shader_derivatives_khr: bool,
    /// `shaderDenormPreserveFloat16` / `...Float64`.
    pub denorm_preserve_f16: bool,
    pub denorm_preserve_f64: bool,
    /// `VK_KHR_shader_quad_control` / `VK_KHR_shader_maximal_reconvergence`.
    pub quad_control: bool,
    pub maximal_reconvergence: bool,
    /// `VK_KHR_shader_float_controls2`.
    pub float_controls2: bool,
    /// Byte alignment of storage buffer offsets dxil-spirv may assume; 1
    /// without an offset buffer, as vkd3d-proton does.
    pub ssbo_alignment: u32,
    /// Name in the module's debug source (vkd3d-proton: `<hash>.dxil`).
    pub source_name: Option<String>,
}

impl Default for Options {
    /// A current RADV device (RDNA2 and later, Mesa 25).
    fn default() -> Self {
        Self {
            subgroup_min: 32,
            subgroup_max: 64,
            root_constant_words: 0,
            root_descriptors: 0,
            physical_storage_buffer: true,
            scalar_block_layout: true,
            demote_to_helper: true,
            typed_uav_read_without_format: true,
            i8_dot: true,
            barycentric_khr: true,
            compute_shader_derivatives_khr: true,
            denorm_preserve_f16: true,
            denorm_preserve_f64: true,
            quad_control: true,
            maximal_reconvergence: true,
            float_controls2: true,
            ssbo_alignment: 1,
            source_name: None,
        }
    }
}

/// A translated module.
#[derive(Debug, Clone)]
pub struct Spirv {
    pub words: Vec<u32>,
    pub stage: Stage,
    pub entry_point: String,
    /// Compute, mesh, amplification: the thread-group size.
    pub workgroup: [u32; 3],
    /// The wave sizes the module accepts (`WaveSize`), smallest and
    /// largest (equal: `requiredSubgroupSize`); `None`: any.
    pub wave_size: Option<(u32, u32)>,
    /// Reads `SubgroupSize`: the pipeline needs
    /// `ALLOW_VARYING_SUBGROUP_SIZE` unless the size is required.
    pub uses_subgroup_size: bool,
}

/// [`translate`] with a default [`HeapMapper`], returning the words only.
pub fn dxil_to_spirv(dxil: &[u8], opts: &Options) -> Result<Vec<u32>, String> {
    translate(dxil, opts, &HeapMapper::default()).map(|s| s.words)
}

thread_local! {
    /// dxil-spirv's warnings and errors during this thread's translation.
    static LOG: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

unsafe extern "C" fn log_cb(_: *mut c_void, level: u32, msg: *const c_char) {
    if level < ffi::LOG_WARN || msg.is_null() {
        return;
    }
    // SAFETY: dxil-spirv passes a NUL-terminated message.
    let text = unsafe { CStr::from_ptr(msg) }.to_string_lossy();
    LOG.with(|l| l.borrow_mut().push(text.trim_end().to_owned()));
}

type Mapper<'a> = &'a dyn ResourceMapper;

/// Runs a mapper call from a C callback; a panic refuses the binding
/// instead of unwinding through C.
fn guarded(f: impl FnOnce() -> bool) -> u8 {
    u8::from(catch_unwind(AssertUnwindSafe(f)).unwrap_or(false))
}

unsafe extern "C" fn srv_cb(
    ud: *mut c_void,
    d3d: *const ffi::dxil_spv_d3d_binding,
    vk: *mut ffi::dxil_spv_srv_vulkan_binding,
) -> u8 {
    guarded(|| {
        // SAFETY: `ud` is the `&Mapper` `translate` registered, alive for
        // the run; `d3d` and `vk` are valid for the call.
        let (m, d3d, vk) = unsafe { (&*(ud as *const Mapper), &*d3d, &mut *vk) };
        match m.srv(&D3dBinding::from_raw(d3d)) {
            Some(b) => {
                *vk = ffi::dxil_spv_srv_vulkan_binding {
                    buffer_binding: b.raw(),
                    offset_binding: Default::default(),
                };
                true
            }
            None => false,
        }
    })
}

unsafe extern "C" fn sampler_cb(
    ud: *mut c_void,
    d3d: *const ffi::dxil_spv_d3d_binding,
    vk: *mut ffi::dxil_spv_vulkan_binding,
) -> u8 {
    guarded(|| {
        // SAFETY: as in `srv_cb`.
        let (m, d3d, vk) = unsafe { (&*(ud as *const Mapper), &*d3d, &mut *vk) };
        match m.sampler(&D3dBinding::from_raw(d3d)) {
            Some(b) => {
                *vk = b.raw();
                true
            }
            None => false,
        }
    })
}

unsafe extern "C" fn uav_cb(
    ud: *mut c_void,
    d3d: *const ffi::dxil_spv_uav_d3d_binding,
    vk: *mut ffi::dxil_spv_uav_vulkan_binding,
) -> u8 {
    guarded(|| {
        // SAFETY: as in `srv_cb`.
        let (m, d3d, vk) = unsafe { (&*(ud as *const Mapper), &*d3d, &mut *vk) };
        match m.uav(&D3dBinding::from_raw(&d3d.d3d_binding), d3d.has_counter != 0) {
            Some(u) => {
                *vk = ffi::dxil_spv_uav_vulkan_binding {
                    buffer_binding: u.buffer.raw(),
                    counter_binding: u.counter.map(|c| c.raw()).unwrap_or_default(),
                    offset_binding: Default::default(),
                };
                u.counter.is_some() || d3d.has_counter == 0
            }
            None => false,
        }
    })
}

unsafe extern "C" fn cbv_cb(
    ud: *mut c_void,
    d3d: *const ffi::dxil_spv_d3d_binding,
    vk: *mut ffi::dxil_spv_cbv_vulkan_binding,
) -> u8 {
    guarded(|| {
        // SAFETY: as in `srv_cb`.
        let (m, d3d, vk) = unsafe { (&*(ud as *const Mapper), &*d3d, &mut *vk) };
        match m.cbv(&D3dBinding::from_raw(d3d)) {
            Some(CbvMapping::Binding(b)) => {
                *vk = ffi::dxil_spv_cbv_vulkan_binding {
                    uniform_binding: b.raw(),
                    push_constant: 0,
                };
                true
            }
            Some(CbvMapping::PushConstant { offset_words }) => {
                *vk = ffi::dxil_spv_cbv_vulkan_binding {
                    uniform_binding: ffi::dxil_spv_vulkan_binding {
                        // The union's push-constant member: its first word.
                        set: offset_words,
                        ..Default::default()
                    },
                    push_constant: 1,
                };
                true
            }
            None => false,
        }
    })
}

/// Frees what dxil-spirv allocated, and clears the thread's log hook.
struct Handles {
    blob: ffi::dxil_spv_parsed_blob,
    converter: ffi::dxil_spv_converter,
}

impl Drop for Handles {
    fn drop(&mut self) {
        // SAFETY: each handle is null or was returned by dxil-spirv and is
        // freed once, here.
        unsafe {
            if !self.converter.is_null() {
                ffi::dxil_spv_converter_free(self.converter);
            }
            if !self.blob.is_null() {
                ffi::dxil_spv_parsed_blob_free(self.blob);
            }
            ffi::dxil_spv_set_thread_log_callback(None, std::ptr::null_mut());
        }
    }
}

/// The error for a failed step: the step and dxil-spirv's own messages.
fn failure(step: &str) -> String {
    let log = LOG.with(|l| std::mem::take(&mut *l.borrow_mut()));
    if log.is_empty() {
        step.to_owned()
    } else {
        format!("{step}: {}", log.join("; "))
    }
}

/// Translates a DXIL container to SPIR-V with `opts`, resources placed by
/// `mapper`.
pub fn translate(dxil: &[u8], opts: &Options, mapper: &dyn ResourceMapper) -> Result<Spirv, String> {
    LOG.with(|l| l.borrow_mut().clear());
    let mut h = Handles {
        blob: std::ptr::null_mut(),
        converter: std::ptr::null_mut(),
    };
    let mapper: Mapper = mapper;
    let ud = &mapper as *const Mapper as *mut c_void;
    let source = opts
        .source_name
        .as_deref()
        .map(|s| CString::new(s.replace('\0', "")).expect("no NUL left"));
    // SAFETY: plain calls into dxil-spirv's C API with valid pointers; the
    // handles are freed by `h`; `ud` (and `mapper`) outlive the converter.
    unsafe {
        ffi::dxil_spv_set_thread_log_callback(Some(log_cb), std::ptr::null_mut());
        if ffi::dxil_spv_parse_dxil_blob(dxil.as_ptr().cast(), dxil.len(), &mut h.blob)
            != ffi::DXIL_SPV_SUCCESS
        {
            h.blob = std::ptr::null_mut();
            return Err(failure("parse"));
        }
        let stage = Stage::from_raw(ffi::dxil_spv_parsed_blob_get_shader_stage(h.blob));
        if ffi::dxil_spv_create_converter(h.blob, &mut h.converter) != ffi::DXIL_SPV_SUCCESS {
            h.converter = std::ptr::null_mut();
            return Err(failure("create converter"));
        }
        let c = h.converter;
        let add = |what: &str, option: *const c_void| {
            if ffi::dxil_spv_converter_add_option(c, option) == ffi::DXIL_SPV_SUCCESS {
                Ok(())
            } else {
                Err(format!("dxil-spirv does not support option {what}"))
            }
        };
        let b = u8::from;
        add(
            "SSBO_ALIGNMENT",
            (&ffi::OptWords { ty: ffi::OPTION_SSBO_ALIGNMENT, v: [opts.ssbo_alignment] } as *const ffi::OptWords<1>).cast(),
        )?;
        if opts.physical_storage_buffer {
            add(
                "PHYSICAL_STORAGE_BUFFER",
                (&ffi::OptBools { ty: ffi::OPTION_PHYSICAL_STORAGE_BUFFER, v: [1] } as *const ffi::OptBools<1>).cast(),
            )?;
        }
        // D3D12's descriptor sizes on the console: 32 bytes, 16 for samplers.
        add(
            "SBT_DESCRIPTOR_SIZE_LOG2",
            (&ffi::OptWords { ty: ffi::OPTION_SBT_DESCRIPTOR_SIZE_LOG2, v: [5, 4] } as *const ffi::OptWords<2>).cast(),
        )?;
        add(
            "BINDLESS_OFFSET_BUFFER_LAYOUT",
            (&ffi::OptWords { ty: ffi::OPTION_BINDLESS_OFFSET_BUFFER_LAYOUT, v: [0, 1, 2] } as *const ffi::OptWords<3>).cast(),
        )?;
        add(
            "PRECISE_CONTROL",
            (&ffi::OptBools { ty: ffi::OPTION_PRECISE_CONTROL, v: [0, 0] } as *const ffi::OptBools<2>).cast(),
        )?;
        if let Some(name) = &source {
            add(
                "SHADER_SOURCE_FILE",
                (&ffi::OptString { ty: ffi::OPTION_SHADER_SOURCE_FILE, name: name.as_ptr() } as *const ffi::OptString).cast(),
            )?;
        }
        add(
            "SUBGROUP_PROPERTIES",
            (&ffi::OptWords { ty: ffi::OPTION_SUBGROUP_PROPERTIES, v: [opts.subgroup_min, opts.subgroup_max] } as *const ffi::OptWords<2>).cast(),
        )?;
        if opts.demote_to_helper {
            add(
                "SHADER_DEMOTE_TO_HELPER",
                (&ffi::OptBools { ty: ffi::OPTION_SHADER_DEMOTE_TO_HELPER, v: [1] } as *const ffi::OptBools<1>).cast(),
            )?;
        }
        if opts.typed_uav_read_without_format {
            add(
                "TYPED_UAV_READ_WITHOUT_FORMAT",
                (&ffi::OptBools { ty: ffi::OPTION_TYPED_UAV_READ_WITHOUT_FORMAT, v: [1] } as *const ffi::OptBools<1>).cast(),
            )?;
        }
        if opts.i8_dot {
            add(
                "SHADER_I8_DOT",
                (&ffi::OptBools { ty: ffi::OPTION_SHADER_I8_DOT, v: [1] } as *const ffi::OptBools<1>).cast(),
            )?;
        }
        if opts.scalar_block_layout {
            add(
                "SCALAR_BLOCK_LAYOUT",
                (&ffi::OptBools { ty: ffi::OPTION_SCALAR_BLOCK_LAYOUT, v: [1, 0] } as *const ffi::OptBools<2>).cast(),
            )?;
        }
        if opts.barycentric_khr {
            add(
                "BARYCENTRIC_KHR",
                (&ffi::OptBools { ty: ffi::OPTION_BARYCENTRIC_KHR, v: [1] } as *const ffi::OptBools<1>).cast(),
            )?;
        }
        if opts.quad_control || opts.maximal_reconvergence {
            add(
                "QUAD_CONTROL_RECONVERGENCE",
                (&ffi::OptBools {
                    ty: ffi::OPTION_QUAD_CONTROL_RECONVERGENCE,
                    v: [b(opts.quad_control), b(opts.maximal_reconvergence), 0],
                } as *const ffi::OptBools<3>)
                    .cast(),
            )?;
        }
        if opts.float_controls2 {
            add(
                "FLOAT_CONTROLS_2",
                (&ffi::OptBools { ty: ffi::OPTION_FLOAT_CONTROLS_2, v: [1] } as *const ffi::OptBools<1>).cast(),
            )?;
        }
        // Always given: dxil-spirv assumes NV compute derivatives otherwise.
        add(
            "COMPUTE_SHADER_DERIVATIVES",
            (&ffi::OptBools {
                ty: ffi::OPTION_COMPUTE_SHADER_DERIVATIVES,
                v: [0, b(opts.compute_shader_derivatives_khr)],
            } as *const ffi::OptBools<2>)
                .cast(),
        )?;
        add(
            "DENORM_PRESERVE_SUPPORT",
            (&ffi::OptBools {
                ty: ffi::OPTION_DENORM_PRESERVE_SUPPORT,
                v: [b(opts.denorm_preserve_f16), b(opts.denorm_preserve_f64)],
            } as *const ffi::OptBools<2>)
                .cast(),
        )?;
        add(
            "FLOAT8_SUPPORT",
            (&ffi::OptBools { ty: ffi::OPTION_FLOAT8_SUPPORT, v: [0, 0] } as *const ffi::OptBools<2>).cast(),
        )?;

        ffi::dxil_spv_converter_set_root_constant_word_count(c, opts.root_constant_words);
        ffi::dxil_spv_converter_set_root_descriptor_count(c, opts.root_descriptors);
        ffi::dxil_spv_converter_set_srv_remapper(c, srv_cb, ud);
        ffi::dxil_spv_converter_set_sampler_remapper(c, sampler_cb, ud);
        ffi::dxil_spv_converter_set_uav_remapper(c, uav_cb, ud);
        ffi::dxil_spv_converter_set_cbv_remapper(c, cbv_cb, ud);

        if ffi::dxil_spv_converter_run(c) != ffi::DXIL_SPV_SUCCESS {
            return Err(failure("convert"));
        }
        let mut compiled = ffi::dxil_spv_compiled_spirv {
            data: std::ptr::null(),
            size: 0,
        };
        if ffi::dxil_spv_converter_get_compiled_spirv(c, &mut compiled) != ffi::DXIL_SPV_SUCCESS
            || compiled.data.is_null()
            || !compiled.size.is_multiple_of(4)
        {
            return Err(failure("no SPIR-V"));
        }
        let bytes = std::slice::from_raw_parts(compiled.data.cast::<u8>(), compiled.size);
        let words = bytes
            .chunks_exact(4)
            .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
            .collect();
        let mut entry: *const c_char = std::ptr::null();
        let entry_point = if ffi::dxil_spv_converter_get_compiled_entry_point(c, &mut entry)
            == ffi::DXIL_SPV_SUCCESS
            && !entry.is_null()
        {
            CStr::from_ptr(entry).to_string_lossy().into_owned()
        } else {
            "main".to_owned()
        };
        let mut wg: [c_uint; 3] = [0; 3];
        ffi::dxil_spv_converter_get_compute_workgroup_dimensions(c, &mut wg[0], &mut wg[1], &mut wg[2]);
        let (mut wave_min, mut wave_max, mut wave_pref) = (0, 0, 0);
        ffi::dxil_spv_converter_get_compute_wave_size_range(
            c,
            &mut wave_min,
            &mut wave_max,
            &mut wave_pref,
        );
        let uses_subgroup_size = ffi::dxil_spv_converter_uses_subgroup_size(c) != 0;
        LOG.with(|l| l.borrow_mut().clear());
        Ok(Spirv {
            words,
            stage,
            entry_point,
            workgroup: wg,
            wave_size: (wave_min != 0).then_some((wave_min, wave_max.max(wave_min))),
            uses_subgroup_size,
        })
    }
}

/// dxil-spirv's API version (major, minor, patch).
pub fn version() -> (u32, u32, u32) {
    let (mut a, mut b, mut c) = (0, 0, 0);
    // SAFETY: three valid out pointers.
    unsafe { ffi::dxil_spv_get_version(&mut a, &mut b, &mut c) };
    (a, b, c)
}

/// Runs `spirv-val` (from `SPIRV_VAL`, else `spirv-val` on the path) on
/// `words` for Vulkan 1.3 with the layouts `opts` allow. `Ok(None)`: the
/// validator is not installed. `Ok(Some(Err(text)))`: it refused the module.
pub fn validate(words: &[u32], opts: &Options) -> std::io::Result<Option<Result<(), String>>> {
    use std::io::Write;
    let exe = std::env::var_os("SPIRV_VAL").unwrap_or_else(|| "spirv-val".into());
    let mut cmd = std::process::Command::new(exe);
    cmd.arg("--target-env").arg("vulkan1.3");
    if opts.scalar_block_layout {
        cmd.arg("--scalar-block-layout");
    }
    cmd.arg("-")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut stdin = child.stdin.take().expect("piped stdin");
    let writer = std::thread::spawn(move || stdin.write_all(&bytes));
    let out = child.wait_with_output()?;
    writer.join().map_err(|_| std::io::Error::other("writer thread panicked"))??;
    if out.status.success() {
        Ok(Some(Ok(())))
    } else {
        let mut text = String::from_utf8_lossy(&out.stderr).into_owned();
        text.push_str(&String::from_utf8_lossy(&out.stdout));
        Ok(Some(Err(text.trim().to_owned())))
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod rt_tests;
