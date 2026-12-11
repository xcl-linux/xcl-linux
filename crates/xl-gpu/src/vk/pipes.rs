//! Translated shaders as Vulkan pipelines.
//!
//! The layout is the same scheme for every pipeline:
//! * sets 0–8: the heap arrays ([`super::heaps`]);
//! * set 9: the shader's immediate samplers, binding = register;
//! * push constants: every non-heap view the shaders read as a 64-bit
//!   address (root CBVs/SRVs/UAVs, the 0x1c8 vertex buffer table and its
//!   constants), in [`Pipe::roots`] order, then each stage's user data
//!   (the vertex stage's first, then the pixel stage's).

use std::cell::RefCell;
use std::sync::Arc;

use anyhow::{Result, anyhow, bail};
use xl_shader::emit::{HostShader, ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use xl_spirv::{CbvMapping, D3dBinding, DescriptorType, HeapMapper, Options, ResourceClass, ResourceMapper, UavMapping, VkBinding, sets};
use xl_vk::Gpu;
use xl_vk::ash::vk;

use super::heaps::{HEAP_SETS, layouts};

/// A view the push constants hold the address of.
pub(crate) type Root = (ResourceClass, u32, u32);

/// Collects the non-heap views a module reads (first pass), mapping them
/// as [`HeapMapper`] maps root views.
struct Gather {
    base: HeapMapper,
    seen: RefCell<Vec<Root>>,
}

impl Gather {
    fn note(&self, class: ResourceClass, b: &D3dBinding) -> VkBinding {
        let key = (class, b.space, b.register);
        let mut seen = self.seen.borrow_mut();
        let i = seen.iter().position(|&r| r == key).unwrap_or_else(|| {
            seen.push(key);
            seen.len() - 1
        });
        VkBinding { root_constant_index: i as u32, descriptor_type: DescriptorType::BufferDeviceAddress, ..VkBinding::default() }
    }
}

impl ResourceMapper for Gather {
    fn srv(&self, b: &D3dBinding) -> Option<VkBinding> {
        if b.is_heap() {
            return self.base.srv(b);
        }
        Some(self.note(ResourceClass::Srv, b))
    }
    fn sampler(&self, b: &D3dBinding) -> Option<VkBinding> {
        self.base.sampler(b)
    }
    fn uav(&self, b: &D3dBinding, has_counter: bool) -> Option<UavMapping> {
        if b.is_heap() {
            return self.base.uav(b, has_counter);
        }
        Some(UavMapping { buffer: self.note(ResourceClass::Uav, b), counter: None })
    }
    fn cbv(&self, b: &D3dBinding) -> Option<CbvMapping> {
        if b.is_heap() || (b.space == USER_DATA_SPACE && b.register == 0) {
            return self.base.cbv(b);
        }
        Some(CbvMapping::Binding(self.note(ResourceClass::Cbv, b)))
    }
}

fn options(gpu: &Gpu, roots: usize, words: u32, name: &str) -> Options {
    Options {
        subgroup_min: gpu.subgroup.0,
        subgroup_max: gpu.subgroup.1,
        root_constant_words: words,
        root_descriptors: roots as u32,
        source_name: Some(name.to_owned()),
        ..Options::default()
    }
}

fn mapper(roots: &[Root], user_data_at: u32) -> HeapMapper {
    mapper_at(roots, user_data_at, 0)
}

fn mapper_at(roots: &[Root], user_data_at: u32, sampler_base: u32) -> HeapMapper {
    HeapMapper {
        static_sampler_base: sampler_base,
        root_descriptors: roots.to_vec(),
        push_constants: vec![(USER_DATA_SPACE, 0, user_data_at)],
        static_sampler_space: Some(SAMPLER_SPACE),
        fallback: false,
    }
}

/// The non-heap views `shader` reads.
fn gather(gpu: &Gpu, shader: &HostShader) -> Result<Vec<Root>> {
    // A first translation with room for any number of roots: dxil-spirv
    // checks indices against the count.
    let opts = options(gpu, 64, shader.user_data_dwords(), "gather");
    let key = stored::key(b"gather", &shader.dxil, &opts, &mapper(&[], 0));
    if let Some(roots) = stored::get(&key).and_then(|b| stored::decode_roots(&b)) {
        return Ok(roots);
    }
    let g = Gather { base: mapper(&[], 0), seen: RefCell::new(Vec::new()) };
    xl_spirv::translate(&shader.dxil, &opts, &g).map_err(|e| anyhow!("{}", first_line(&e)))?;
    let roots = g.seen.into_inner();
    stored::put(&key, &stored::encode_roots(&roots));
    Ok(roots)
}

/// [`xl_spirv::translate`] with `mapper`, through the SPIR-V store.
fn spirv_of(dxil: &[u8], opts: &Options, mapper: &HeapMapper) -> Result<xl_spirv::Spirv> {
    let key = stored::key(b"module", dxil, opts, mapper);
    if let Some(spirv) = stored::get(&key).and_then(|b| stored::decode_spirv(&b)) {
        return Ok(spirv);
    }
    let spirv = xl_spirv::translate(dxil, opts, mapper).map_err(|e| anyhow!("{}", first_line(&e)))?;
    stored::put(&key, &stored::encode_spirv(&spirv));
    Ok(spirv)
}

/// dxil-spirv's results kept on disk (`shader_cache::spirv_store`): a
/// conversion of a large module takes seconds (most of a pipeline's
/// build), and its result depends only on the DXIL, the options and the
/// mapping, which the key holds. Failures are not kept.
mod stored {
    use super::Root;
    use xl_spirv::{HeapMapper, Options, ResourceClass, Spirv, Stage};

    /// Bump when dxil-spirv, its patch or the encoding below changes.
    const REVISION: &[u8] = b"xl-spirv store 1";

    struct Id;
    impl xl_cache::Converter for Id {
        fn id(&self) -> &'static str {
            "shader.spirv"
        }
        fn version(&self) -> u32 {
            1
        }
        fn convert(&self, _: &[u8]) -> anyhow::Result<Vec<u8>> {
            anyhow::bail!("not converted here")
        }
    }

    pub(super) fn key(what: &[u8], dxil: &[u8], opts: &Options, mapper: &HeapMapper) -> [u8; 32] {
        // The module's debug name does not change its code.
        let opts = Options { source_name: None, ..opts.clone() };
        let mut h = blake3::Hasher::new();
        h.update(REVISION);
        h.update(what);
        h.update(&(dxil.len() as u64).to_le_bytes());
        h.update(dxil);
        h.update(format!("{opts:?}\0{mapper:?}").as_bytes());
        *h.finalize().as_bytes()
    }

    fn path(key: &[u8; 32]) -> Option<std::path::PathBuf> {
        let store = crate::shader_cache::spirv_store()?;
        Some(store.path_for(&xl_cache::CacheKey::new(&Id, key)))
    }

    pub(super) fn get(key: &[u8; 32]) -> Option<Vec<u8>> {
        std::fs::read(path(key)?).ok()
    }

    pub(super) fn put(key: &[u8; 32], bytes: &[u8]) {
        let Some(path) = path(key) else { return };
        let Some(dir) = path.parent() else { return };
        // Written aside, then renamed: readers never see half an entry.
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = dir.join(format!(".tmp-{}-{n}", std::process::id()));
        let done = std::fs::create_dir_all(dir).and_then(|()| std::fs::write(&tmp, bytes)).and_then(|()| std::fs::rename(&tmp, &path));
        if done.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }

    const CLASSES: [ResourceClass; 4] = [ResourceClass::Srv, ResourceClass::Uav, ResourceClass::Cbv, ResourceClass::Sampler];
    const STAGES: [Stage; 15] = [
        Stage::Unknown,
        Stage::Vertex,
        Stage::Hull,
        Stage::Domain,
        Stage::Geometry,
        Stage::Pixel,
        Stage::Compute,
        Stage::Intersection,
        Stage::ClosestHit,
        Stage::Miss,
        Stage::AnyHit,
        Stage::RayGeneration,
        Stage::Callable,
        Stage::Amplification,
        Stage::Mesh,
    ];

    struct Reader<'a>(&'a [u8]);
    impl Reader<'_> {
        fn word(&mut self) -> Option<u32> {
            let (head, rest) = self.0.split_at_checked(4)?;
            self.0 = rest;
            Some(u32::from_le_bytes(head.try_into().ok()?))
        }
    }

    pub(super) fn encode_roots(roots: &[Root]) -> Vec<u8> {
        let mut out = b"XRT1".to_vec();
        out.extend((roots.len() as u32).to_le_bytes());
        for &(class, a, b) in roots {
            let c = CLASSES.iter().position(|&x| x == class).unwrap_or(0) as u32;
            for v in [c, a, b] {
                out.extend(v.to_le_bytes());
            }
        }
        out
    }

    pub(super) fn decode_roots(bytes: &[u8]) -> Option<Vec<Root>> {
        let mut r = Reader(bytes.strip_prefix(b"XRT1")?);
        let n = r.word()? as usize;
        let mut out = Vec::with_capacity(n.min(256));
        for _ in 0..n {
            out.push((*CLASSES.get(r.word()? as usize)?, r.word()?, r.word()?));
        }
        r.0.is_empty().then_some(out)
    }

    pub(super) fn encode_spirv(s: &Spirv) -> Vec<u8> {
        let mut out = b"XSV1".to_vec();
        let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
        let (wave, lo, hi) = s.wave_size.map_or((0, 0, 0), |(lo, hi)| (1, lo, hi));
        let head = [stage, s.workgroup[0], s.workgroup[1], s.workgroup[2], wave, lo, hi, u32::from(s.uses_subgroup_size), s.entry_point.len() as u32];
        for v in head {
            out.extend(v.to_le_bytes());
        }
        out.extend(s.entry_point.as_bytes());
        out.extend((s.words.len() as u32).to_le_bytes());
        for w in &s.words {
            out.extend(w.to_le_bytes());
        }
        out
    }

    pub(super) fn decode_spirv(bytes: &[u8]) -> Option<Spirv> {
        let mut r = Reader(bytes.strip_prefix(b"XSV1")?);
        let stage = *STAGES.get(r.word()? as usize)?;
        let workgroup = [r.word()?, r.word()?, r.word()?];
        let (wave, lo, hi) = (r.word()?, r.word()?, r.word()?);
        let uses_subgroup_size = r.word()? != 0;
        let n = r.word()? as usize;
        let (name, rest) = r.0.split_at_checked(n)?;
        let entry_point = String::from_utf8(name.to_vec()).ok()?;
        r.0 = rest;
        let n = r.word()? as usize;
        let mut words = Vec::with_capacity(n.min(1 << 20));
        for _ in 0..n {
            words.push(r.word()?);
        }
        (r.0.is_empty() && !words.is_empty()).then_some(Spirv {
            words,
            stage,
            entry_point,
            workgroup,
            wave_size: (wave != 0).then_some((lo, hi)),
            uses_subgroup_size,
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn modules_and_roots_round_trip_and_reject_damage() {
            let s = Spirv {
                words: vec![0x0723_0203, 1, 2, 3],
                stage: Stage::Compute,
                entry_point: "main".into(),
                workgroup: [64, 1, 1],
                wave_size: Some((32, 64)),
                uses_subgroup_size: true,
            };
            let bytes = encode_spirv(&s);
            let back = decode_spirv(&bytes).unwrap();
            assert_eq!((back.words, back.stage, back.entry_point, back.workgroup, back.wave_size, back.uses_subgroup_size), (s.words.clone(), s.stage, s.entry_point.clone(), s.workgroup, s.wave_size, s.uses_subgroup_size));
            assert!(decode_spirv(&bytes[..bytes.len() - 1]).is_none());
            assert!(decode_spirv(&[bytes.as_slice(), &[0]].concat()).is_none());
            let roots: Vec<Root> = vec![(ResourceClass::Cbv, 1, 2), (ResourceClass::Uav, 0, 7)];
            assert_eq!(decode_roots(&encode_roots(&roots)), Some(roots));
            assert_eq!(decode_roots(b"XRT1\x01\0\0\0"), None);
        }

        #[test]
        fn the_key_follows_code_options_and_mapping_but_not_the_name() {
            let opts = Options { source_name: Some("a".into()), ..Options::default() };
            let named = Options { source_name: Some("b".into()), ..opts.clone() };
            let more = Options { root_constant_words: 9, ..opts.clone() };
            let m = HeapMapper::default();
            let k = key(b"module", b"dxil", &opts, &m);
            assert_eq!(k, key(b"module", b"dxil", &named, &m));
            assert_ne!(k, key(b"module", b"dxil", &more, &m));
            assert_ne!(k, key(b"module", b"dxi1", &opts, &m));
            assert_ne!(k, key(b"gather", b"dxil", &opts, &m));
            let other = HeapMapper { static_sampler_base: 3, ..HeapMapper::default() };
            assert_ne!(k, key(b"module", b"dxil", &opts, &other));
        }
    }
}

fn first_line(s: &str) -> &str {
    s.lines().next().unwrap_or("")
}

/// The descriptor sets a module's words decorate (OpDecorate DescriptorSet).
fn sets_used(words: &[u32]) -> Vec<u32> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let (n, op) = ((words[i] >> 16) as usize, words[i] & 0xffff);
        if n == 0 {
            break;
        }
        if op == 71 && n >= 4 && words[i + 2] == 34 && !out.contains(&words[i + 3]) {
            out.push(words[i + 3]);
        }
        i += n;
    }
    out
}

/// One stage's module.
pub(crate) struct Stage {
    pub spirv: xl_spirv::Spirv,
    /// Where its user data starts in the push constants' root constants.
    pub user_data_at: u32,
    pub shader: Arc<HostShader>,
}

fn translate(gpu: &Gpu, shader: &Arc<HostShader>, roots: &[Root], words: u32, user_data_at: u32, name: &str) -> Result<Stage> {
    translate_at(gpu, shader, roots, words, user_data_at, 0, name)
}

fn translate_at(gpu: &Gpu, shader: &Arc<HostShader>, roots: &[Root], words: u32, user_data_at: u32, sampler_base: u32, name: &str) -> Result<Stage> {
    let opts = options(gpu, roots.len(), words, name);
    let spirv = spirv_of(&shader.dxil, &opts, &mapper_at(roots, user_data_at, sampler_base))?;
    if let Some(&s) = sets_used(&spirv.words).iter().find(|&&s| s as usize >= HEAP_SETS + 1 || s == sets::ACCELERATION_HEAP) {
        bail!("reads set {s}, which the layout does not have");
    }
    Ok(Stage { spirv, user_data_at, shader: shader.clone() })
}

/// A pipeline and what a draw or dispatch must give it.
pub(crate) struct Pipe {
    pub pipeline: vk::Pipeline,
    pub layout: vk::PipelineLayout,
    pub bind: vk::PipelineBindPoint,
    pub roots: Vec<Root>,
    /// Each stage's user data and where it starts (in words after the roots).
    pub user: Vec<(Arc<HostShader>, u32)>,
    pub push_bytes: u32,
    /// Offset of its immediate samplers in [`statics`]' buffer.
    pub statics_offset: u64,
    /// Its first shader's hash, for logs.
    pub name: String,
    /// Its fixed-function state (graphics).
    pub fixed: Fixed,
    /// The vertex buffer slots its input layout reads (bit per slot).
    pub slots: u32,
    /// A quad mask variant's: where the mask's two words go in the push
    /// constants (bytes; within [`Pipe::push_bytes`]).
    pub quad_at: Option<u32>,
}

// SAFETY: plain handles and immutable data.
unsafe impl Send for Pipe {}
unsafe impl Sync for Pipe {}

impl Pipe {
    /// Lets go of a pipeline made only to have the driver's cache hold it
    /// (`pipeline::created`): never bound, so nothing on the GPU uses it.
    pub(crate) fn destroy(self, gpu: &Gpu) {
        // SAFETY: ours, never recorded into a command buffer.
        unsafe {
            gpu.device.destroy_pipeline(self.pipeline, None);
            gpu.device.destroy_pipeline_layout(self.layout, None);
        }
    }
}

/// The buffer of immediate samplers, filled as pipelines are made.
pub(crate) struct Statics {
    pub buffer: xl_vk::HostBuffer,
    pub address: u64,
    next: std::sync::Mutex<u64>,
}

// SAFETY: the mapping is written under `next`'s lock, at new offsets only.
unsafe impl Send for Statics {}
unsafe impl Sync for Statics {}

pub(crate) fn statics(gpu: &Gpu) -> &'static Statics {
    static S: std::sync::OnceLock<Statics> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        let buffer = gpu
            .host_buffer_in(16 << 20, vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS, super::heaps::on_card())
            .expect("static sampler buffer");
        // SAFETY: our buffer.
        let address = unsafe { gpu.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer.buffer)) };
        Statics { buffer, address, next: std::sync::Mutex::new(0) }
    })
}

/// Set 9 for `samplers` immediate samplers (bindings 0..n), with them
/// written into [`statics`]: the layout and the offset.
///
/// One per distinct set of samplers: pipelines with the same samplers share
/// the layout and the place in [`statics`] (the title's 84,000 pipelines,
/// all made at startup (`pipeline::created`), would fill its 16 MiB, and
/// each made a layout that was never let go).
fn static_set(gpu: &Gpu, samplers: &[xl_shader::emit::StaticSampler]) -> Result<(vk::DescriptorSetLayout, u64)> {
    type Sets = std::collections::HashMap<String, (vk::DescriptorSetLayout, u64)>;
    static SETS: std::sync::Mutex<Option<Sets>> = std::sync::Mutex::new(None);
    let key = format!("{samplers:?}");
    let mut sets = SETS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&made) = sets.get_or_insert_with(Default::default).get(&key) {
        return Ok(made);
    }
    let made = new_static_set(gpu, samplers)?;
    sets.get_or_insert_with(Default::default).insert(key, made);
    Ok(made)
}

fn new_static_set(gpu: &Gpu, samplers: &[xl_shader::emit::StaticSampler]) -> Result<(vk::DescriptorSetLayout, u64)> {
    let bindings: Vec<_> = (0..samplers.len() as u32)
        .map(|b| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(b)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::ALL)
        })
        .collect();
    let info = vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT).bindings(&bindings);
    let d = &gpu.device;
    // SAFETY: valid create info; offsets queried for our layout.
    unsafe {
        let layout = d.create_descriptor_set_layout(&info, None)?;
        if samplers.is_empty() {
            return Ok((layout, 0));
        }
        let size = gpu.descriptors.get_descriptor_set_layout_size(layout);
        let s = statics(gpu);
        let mut next = s.next.lock().unwrap_or_else(|e| e.into_inner());
        let at = next.next_multiple_of(layouts(gpu).align);
        if at + size > s.buffer.size {
            bail!("the immediate sampler buffer is full");
        }
        *next = at + size;
        let one = gpu.descriptor_props.sampler_descriptor_size;
        for (b, sampler) in samplers.iter().enumerate() {
            let off = gpu.descriptors.get_descriptor_set_layout_binding_offset(layout, b as u32);
            let vs = super::samplers::sampler(gpu, &super::samplers::Desc::from_static(sampler));
            let out = std::slice::from_raw_parts_mut(s.buffer.ptr.add((at + off) as usize), one);
            super::heaps::get(gpu, vk::DescriptorType::SAMPLER, super::heaps::Data::Sampler(vs), out);
        }
        Ok((layout, at))
    }
}

/// Whether every pipeline layout has the device's whole push constant range
/// (`XEL_VK_SAME_PUSH=0`: each its own): layouts are then compatible for
/// the heap sets, which stay bound across pipelines (`record::Sent`).
pub(crate) fn same_push() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XEL_VK_SAME_PUSH").map_or(true, |v| v != "0"))
}

fn layout(gpu: &Gpu, statics: vk::DescriptorSetLayout, push_bytes: u32) -> Result<vk::PipelineLayout> {
    let l = layouts(gpu);
    let mut set_layouts = l.sets.to_vec();
    set_layouts.push(statics);
    let size = if same_push() { gpu.properties.limits.max_push_constants_size } else { push_bytes.max(4) };
    let ranges = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::ALL).offset(0).size(size)];
    let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&ranges);
    // SAFETY: valid create info.
    Ok(unsafe { gpu.device.create_pipeline_layout(&info, None) }?)
}

fn module(gpu: &Gpu, words: &[u32]) -> Result<vk::ShaderModule> {
    // SAFETY: SPIR-V words from dxil-spirv.
    Ok(unsafe { gpu.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None) }?)
}

fn push_bytes(gpu: &Gpu, roots: usize, words: u32) -> Result<u32> {
    let bytes = 8 * roots as u32 + 4 * words;
    let max = gpu.properties.limits.max_push_constants_size;
    if bytes > max {
        bail!("{bytes} bytes of push constants, more than the device's {max}");
    }
    Ok(bytes)
}

/// The required-subgroup-size info of a module (wave size it declares).
fn subgroup(spirv: &xl_spirv::Spirv) -> (Option<u32>, vk::PipelineShaderStageCreateFlags) {
    // Diagnostic: `XEL_VK_WAVE=32|64` gives compute programs that declare
    // no wave size that one.
    static FORCED: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    if spirv.wave_size.is_none()
        && let Some(n) = *FORCED.get_or_init(|| std::env::var("XEL_VK_WAVE").ok().and_then(|v| v.trim().parse().ok()).filter(|n| *n == 32 || *n == 64))
    {
        return (Some(n), vk::PipelineShaderStageCreateFlags::empty());
    }
    match spirv.wave_size {
        Some((lo, hi)) if lo == hi => (Some(lo), vk::PipelineShaderStageCreateFlags::empty()),
        _ if spirv.uses_subgroup_size => (None, vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE),
        _ => (None, vk::PipelineShaderStageCreateFlags::empty()),
    }
}

/// A compute pipeline for `shader`.
pub(crate) fn compute(gpu: &Gpu, shader: &Arc<HostShader>, name: &str) -> Result<Pipe> {
    let roots = gather(gpu, shader)?;
    let words = shader.user_data_dwords();
    let push = push_bytes(gpu, roots.len(), words)?;
    let stage = translate(gpu, shader, &roots, words, 0, name)?;
    let (statics_layout, statics_offset) = static_set(gpu, &shader.static_samplers)?;
    let layout = layout(gpu, statics_layout, push)?;
    let m = module(gpu, &stage.spirv.words)?;
    let entry = std::ffi::CString::new(stage.spirv.entry_point.clone())?;
    let (size, flags) = subgroup(&stage.spirv);
    let mut required = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(size.unwrap_or(0));
    let mut st = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(&entry).flags(flags);
    if size.is_some() {
        st = st.push_next(&mut required);
    }
    let info = vk::ComputePipelineCreateInfo::default().stage(st).layout(layout).flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT);
    // SAFETY: valid create info.
    let made = unsafe { gpu.device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) };
    // SAFETY: the module is no longer needed.
    unsafe { gpu.device.destroy_shader_module(m, None) };
    let pipeline = made.map_err(|(_, e)| anyhow!("vkCreateComputePipelines: {e}"))?[0];
    if std::env::var_os("XEL_VK_PIPES").is_some() {
        tracing::info!(name, ?roots, user = ?shader.user_data, wave = ?stage.spirv.wave_size, workgroup = ?stage.spirv.workgroup, "vulkan: compute pipeline");
        if let Some(dir) = std::env::var_os("XEL_VK_SPIRV") {
            let bytes: Vec<u8> = stage.spirv.words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{name}.spv")), bytes);
        }
    }
    Ok(Pipe { pipeline, layout, bind: vk::PipelineBindPoint::COMPUTE, roots, user: vec![(shader.clone(), 0)], push_bytes: push, statics_offset, name: name.to_owned(), fixed: Fixed::default(), slots: 0, quad_at: None })
}

/// What a graphics pipeline is built for, beside its shaders: the render
/// state and the formats of the targets bound.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct Targets {
    pub colors: Vec<vk::Format>,
    pub depth: vk::Format,
    /// Drawn as the console's rectangle lists (topology 17): a geometry
    /// stage completes each rectangle.
    pub rects: bool,
    /// The quad sample mask variant (`super::quad`): its pixel stage keeps
    /// the pixels the mask enables, read from the push constants at
    /// [`Pipe::quad_at`].
    pub quad: bool,
}

fn blend_factor(f: u32) -> vk::BlendFactor {
    use vk::BlendFactor as B;
    match f {
        0 => B::ZERO,
        1 => B::ONE,
        2 => B::SRC_COLOR,
        3 => B::ONE_MINUS_SRC_COLOR,
        4 => B::SRC_ALPHA,
        5 => B::ONE_MINUS_SRC_ALPHA,
        6 => B::DST_ALPHA,
        7 => B::ONE_MINUS_DST_ALPHA,
        8 => B::DST_COLOR,
        9 => B::ONE_MINUS_DST_COLOR,
        10 => B::SRC_ALPHA_SATURATE,
        13 => B::CONSTANT_COLOR,
        14 => B::ONE_MINUS_CONSTANT_COLOR,
        15 => B::SRC1_COLOR,
        16 => B::ONE_MINUS_SRC1_COLOR,
        17 => B::SRC1_ALPHA,
        18 => B::ONE_MINUS_SRC1_ALPHA,
        19 => B::CONSTANT_ALPHA,
        20 => B::ONE_MINUS_CONSTANT_ALPHA,
        _ => B::ONE,
    }
}

fn blend_op(f: u32) -> vk::BlendOp {
    match f {
        1 => vk::BlendOp::SUBTRACT,
        2 => vk::BlendOp::MIN,
        3 => vk::BlendOp::MAX,
        4 => vk::BlendOp::REVERSE_SUBTRACT,
        _ => vk::BlendOp::ADD,
    }
}

fn stencil_op(o: u32) -> vk::StencilOp {
    use vk::StencilOp as S;
    match o {
        1 => S::ZERO,
        3 | 4 => S::REPLACE,
        5 => S::INCREMENT_AND_CLAMP,
        6 => S::DECREMENT_AND_CLAMP,
        7 => S::INVERT,
        8 => S::INCREMENT_AND_WRAP,
        9 => S::DECREMENT_AND_WRAP,
        _ => S::KEEP,
    }
}

/// What a console stencil operation (`DB_STENCIL_CONTROL`'s `StencilOp`,
/// Mesa `src/amd/registers/gfx6.json`) does, in Vulkan's terms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Stencil {
    /// A Vulkan operation does exactly this.
    Op(vk::StencilOp),
    /// It writes this value whatever the test's reference is: Vulkan writes
    /// only its one reference ([`console_stencil`]).
    Value(u32),
    /// Vulkan has nothing for it.
    None,
}

/// A console stencil operation by its code, with the face's operation value
/// (`DB_STENCILREFMASK.STENCILOPVAL`, bits 24-31; an AMD driver of an API
/// with increments of one writes 1 there, RADV `radv_cmd_buffer.c`).
/// 0 keep, 1 zero, 2 ones, 3 replace with the test's reference, 4 replace
/// with the operation value, 5/6 add/subtract it clamped, 7 invert, 8/9
/// add/subtract it wrapping, 10-15 and, or, xor, nand, nor, xnor with it.
pub(crate) fn console_stencil_op(code: u32, value: u32) -> Stencil {
    use vk::StencilOp as S;
    let value = value & 0xff;
    let (zero, ones) = (value == 0, value == 0xff);
    match code & 15 {
        0 => Stencil::Op(S::KEEP),
        1 => Stencil::Op(S::ZERO),
        2 => Stencil::Value(0xff),
        3 => Stencil::Op(S::REPLACE),
        4 => Stencil::Value(value),
        7 => Stencil::Op(S::INVERT),
        5 | 6 | 8 | 9 if zero => Stencil::Op(S::KEEP),
        5 if value == 1 => Stencil::Op(S::INCREMENT_AND_CLAMP),
        6 if value == 1 => Stencil::Op(S::DECREMENT_AND_CLAMP),
        8 if value == 1 => Stencil::Op(S::INCREMENT_AND_WRAP),
        9 if value == 1 => Stencil::Op(S::DECREMENT_AND_WRAP),
        // and
        10 if ones => Stencil::Op(S::KEEP),
        10 if zero => Stencil::Op(S::ZERO),
        // or
        11 if zero => Stencil::Op(S::KEEP),
        11 if ones => Stencil::Value(0xff),
        // xor
        12 if zero => Stencil::Op(S::KEEP),
        12 if ones => Stencil::Op(S::INVERT),
        // nand
        13 if ones => Stencil::Op(S::INVERT),
        13 if zero => Stencil::Value(0xff),
        // nor
        14 if zero => Stencil::Op(S::INVERT),
        14 if ones => Stencil::Op(S::ZERO),
        // xnor
        15 if zero => Stencil::Op(S::INVERT),
        15 if ones => Stencil::Op(S::KEEP),
        _ => Stencil::None,
    }
}

/// The two faces of a console pipeline's stencil state and, where its
/// operations write a value of their own, the reference to draw with in
/// place of the title's. `faces`: per face (compare, fail, pass, depth fail
/// codes, operation value). A value of its own is written exactly only
/// through the reference, so only where no face's test reads the reference
/// (always or never), no operation replaces with the test's, and all such
/// operations write one value. Else, and for what Vulkan has nothing for,
/// the nearest: a replace with the title's reference for a value, keep for
/// the rest; `exact` false then.
pub(crate) fn console_stencil(faces: [(u32, u32, u32, u32, u32); 2]) -> ([Face; 2], Option<u32>, bool) {
    use vk::StencilOp as S;
    // A never test never passes and an always test never fails: what those
    // operations are does not matter (as keep).
    let ops: Vec<Stencil> = faces
        .iter()
        .flat_map(|&(func, fail, pass, zfail, value)| {
            let (fail, pass, zfail) = match func & 7 {
                0 => (fail, 0, 0),
                7 => (0, pass, zfail),
                _ => (fail, pass, zfail),
            };
            [fail, pass, zfail].map(|c| console_stencil_op(c, value))
        })
        .collect();
    let mut values = ops.iter().filter_map(|o| if let Stencil::Value(v) = o { Some(*v) } else { None });
    let first = values.next();
    let one_value = values.all(|v| Some(v) == first);
    let reads_reference = faces.iter().any(|&(func, ..)| !matches!(func & 7, 0 | 7)) || ops.contains(&Stencil::Op(S::REPLACE));
    let value = first.filter(|_| one_value && !reads_reference);
    let exact = !ops.contains(&Stencil::None) && (first.is_none() || value.is_some());
    let lower = |o: Stencil| match o {
        Stencil::Op(o) => o,
        Stencil::Value(_) => S::REPLACE,
        Stencil::None => S::KEEP,
    };
    let face = |k: usize| Face { fail: lower(ops[3 * k]), pass: lower(ops[3 * k + 1]), depth_fail: lower(ops[3 * k + 2]), compare: vk::CompareOp::from_raw((faces[k].0 & 7) as i32) };
    ([face(0), face(1)], value, exact)
}

/// Notes `what` in the log the first time a `key` is seen.
fn once_info(key: &str, what: std::fmt::Arguments) {
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<String>>> = std::sync::Mutex::new(None);
    if SEEN.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(Default::default).insert(key.to_owned()) {
        tracing::info!("vulkan: {what}");
    }
}

/// `XEL_VK_STENCIL_OPS=0`: console stencil operations as before (2 and
/// 10-15 keep, 4 a replace with the title's reference, both faces with the
/// front's masks), to compare.
fn stencil_ops() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("XEL_VK_STENCIL_OPS").is_ok_and(|v| v.trim() == "0"))
}

/// One target's blending: enable, color (src, dst, op), alpha (src, dst,
/// op), write mask.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct Blend {
    pub enable: bool,
    pub color: (vk::BlendFactor, vk::BlendFactor, vk::BlendOp),
    pub alpha: (vk::BlendFactor, vk::BlendFactor, vk::BlendOp),
    pub mask: u32,
}

/// A console depth bias (`PA_SU_POLY_OFFSET_OFFSET`, `_CLAMP`, `_SCALE`) as
/// Vulkan's constant, clamp and slope factors. The registers are not in
/// API units: the hardware takes the slope scale in sixteenths (subpixel
/// units), and the constant in quarters of a depth unit on a 16-bit
/// target and halves on a 24-bit one (whole units on 32-bit float), so
/// the AMD drivers write `slope * 16` and `units * 4 | 2 | 1` (Mesa:
/// radeonsi `si_create_rs_state`, RADV's depth-bias emit and its
/// `offset_scale`). RADV multiplies again what we hand it: passed raw, a
/// slope-scaled bias was 16 times the title's and a constant one 2 or 4
/// times. The clamp is in depth values in both.
pub(crate) fn console_bias((offset, clamp, scale): (f32, f32, f32), format: vk::Format) -> (f32, f32, f32) {
    let units = match format {
        vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => 4.0,
        vk::Format::X8_D24_UNORM_PACK32 | vk::Format::D24_UNORM_S8_UINT => 2.0,
        _ => 1.0,
    };
    (offset / units, clamp, scale / 16.0)
}

/// `XEL_VK_BIAS_RAW=1`: the console's bias registers to Vulkan as they
/// are (as before).
fn raw_bias() -> bool {
    static RAW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *RAW.get_or_init(|| std::env::var("XEL_VK_BIAS_RAW").is_ok_and(|v| v.trim() == "1"))
}

/// The state a graphics pipeline leaves to the command buffer
/// (`Replay::dynamic_state` sets all of it before each draw). A mesh
/// pipeline has no input assembly and no vertex input, so no topology and
/// no strides; the rest is the title's per-draw state for it as for any
/// other. With only the viewport and scissor dynamic (`reference` false, as
/// it was), a mesh pipeline drew with the stencil reference, blend constants
/// and depth bounds it was made with, all zero: every mesh draw that
/// replaces the stencil wrote 0 for the title's reference, so the title's
/// people (0x41) read as plain world to the passes that tell them apart by
/// stencil.
/// The depth and stencil state of a pipeline with this fixed state, for a
/// depth target of format `depth` (`UNDEFINED`: none).
pub(crate) fn depth_stencil(state: &Fixed, depth: vk::Format) -> vk::PipelineDepthStencilStateCreateInfo<'static> {
    let has_depth = depth != vk::Format::UNDEFINED;
    let has_stencil = super::formats::has_stencil(depth);
    let face = |f: &Face, masks: (u32, u32)| vk::StencilOpState::default().fail_op(f.fail).pass_op(f.pass).depth_fail_op(f.depth_fail).compare_op(f.compare).compare_mask(masks.0).write_mask(masks.1);
    vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(has_depth && state.depth_test)
        .depth_write_enable(has_depth && state.depth_write)
        .depth_compare_op(state.depth_compare)
        .depth_bounds_test_enable(has_depth && state.depth_bounds)
        .stencil_test_enable(has_stencil && state.stencil)
        .front(face(&state.front_face, state.stencil_masks))
        .back(face(&state.back_face, state.stencil_masks_back))
        .min_depth_bounds(0.0)
        .max_depth_bounds(1.0)
}

fn dynamic_states(mesh: bool, reference: bool) -> &'static [vk::DynamicState] {
    use vk::DynamicState as D;
    const ALL: [vk::DynamicState; 7] =
        [D::VIEWPORT_WITH_COUNT, D::SCISSOR_WITH_COUNT, D::BLEND_CONSTANTS, D::STENCIL_REFERENCE, D::DEPTH_BOUNDS, D::PRIMITIVE_TOPOLOGY, D::VERTEX_INPUT_BINDING_STRIDE];
    match (mesh, reference) {
        (false, _) => &ALL,
        (true, true) => &ALL[..5],
        (true, false) => &ALL[..2],
    }
}

/// `XEL_VK_MESH_REFERENCE=0`: mesh pipelines with a fixed stencil reference,
/// blend constants and depth bounds, as before (to compare).
fn mesh_reference() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("XEL_VK_MESH_REFERENCE").is_ok_and(|v| v.trim() == "0"))
}

/// A stencil face: fail, pass, depth fail, compare.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct Face {
    pub fail: vk::StencilOp,
    pub pass: vk::StencilOp,
    pub depth_fail: vk::StencilOp,
    pub compare: vk::CompareOp,
}

/// The fixed-function state of a graphics pipeline, from the console's
/// registers (0x1c8) or from a D3D12 pipeline description.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct Fixed {
    pub blend: [Blend; 8],
    pub cull: vk::CullModeFlags,
    pub front: vk::FrontFace,
    /// Constant, clamp, slope.
    pub bias: Option<(f32, f32, f32)>,
    /// The bias is in the console's register units ([`console_bias`]).
    pub bias_registers: bool,
    pub depth_clamp: bool,
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: vk::CompareOp,
    pub depth_bounds: bool,
    /// D3D12's `AlphaToCoverageEnable`: coverage from the first target's
    /// alpha (at one sample, a cut-out: hair and foliage cards).
    pub alpha_to_coverage: bool,
    pub stencil: bool,
    pub stencil_masks: (u32, u32),
    /// The back face's compare and write masks.
    pub stencil_masks_back: (u32, u32),
    /// The reference its draws take in place of the title's: the value its
    /// stencil operations write ([`console_stencil`]).
    pub stencil_value: Option<u32>,
    /// The console's `DB_STENCIL_CONTROL`, `DB_STENCILREFMASK` and its
    /// back-face twin as the title gave them (zero from a D3D12 description).
    pub stencil_registers: (u32, u32, u32),
    pub front_face: Face,
    pub back_face: Face,
}

impl Fixed {
    pub(crate) fn from_console(state: &xl_shader::native::RenderState) -> Fixed {
        let mode = state.mode_cntl;
        let mut cull = vk::CullModeFlags::NONE;
        if mode & 1 != 0 {
            cull |= vk::CullModeFlags::FRONT;
        }
        if mode & 2 != 0 {
            cull |= vk::CullModeFlags::BACK;
        }
        let f = f32::from_bits;
        let dc = state.depth_control;
        let sc = state.stencil_control;
        let face = |func: u32, fail: u32, pass: u32, zfail: u32| Face {
            fail: stencil_op(fail),
            pass: stencil_op(pass),
            depth_fail: stencil_op(zfail),
            compare: vk::CompareOp::from_raw(func as i32 & 7),
        };
        let mut front_face = face((dc >> 8) & 7, sc & 15, (sc >> 4) & 15, (sc >> 8) & 15);
        let two = dc & (1 << 7) != 0;
        let mut back_face = if two { face((dc >> 20) & 7, (sc >> 12) & 15, (sc >> 16) & 15, (sc >> 20) & 15) } else { front_face };
        let masks = |r: u32| ((r >> 8) & 0xff, (r >> 16) & 0xff);
        let mut stencil_masks_back = masks(state.stencil_ref_mask);
        let mut stencil_value = None;
        if stencil_ops() && dc & 1 != 0 {
            let front = ((dc >> 8) & 7, sc & 15, (sc >> 4) & 15, (sc >> 8) & 15, state.stencil_ref_mask >> 24);
            let back = if two { ((dc >> 20) & 7, (sc >> 12) & 15, (sc >> 16) & 15, (sc >> 20) & 15, state.stencil_ref_mask_bf >> 24) } else { front };
            let (faces, value, exact) = console_stencil([front, back]);
            (front_face, back_face, stencil_value) = (faces[0], faces[1], value);
            if two {
                stencil_masks_back = masks(state.stencil_ref_mask_bf);
            }
            let key = format!("stencil {dc:#x} {sc:#x} {:#x} {:#x}", state.stencil_ref_mask, state.stencil_ref_mask_bf);
            if exact {
                once_info(&key, format_args!("a console pipeline's stencil: depth control {dc:#x} stencil control {sc:#x} ref and masks {:#x} back {:#x} value {value:?}", state.stencil_ref_mask, state.stencil_ref_mask_bf));
            } else {
                super::once(&key, format_args!("a console pipeline's stencil operations are not Vulkan's: depth control {dc:#x} stencil control {sc:#x} ref and masks {:#x} back {:#x}; the nearest drawn", state.stencil_ref_mask, state.stencil_ref_mask_bf));
            }
        }
        let mut blend = [Blend::default(); 8];
        for (t, out) in blend.iter_mut().enumerate() {
            let b = state.blend[t];
            let separate = b & (1 << 29) != 0;
            let (cs, cf, cd) = (b & 31, (b >> 5) & 7, (b >> 8) & 31);
            let (as_, af, ad) = if separate { ((b >> 16) & 31, (b >> 21) & 7, (b >> 24) & 31) } else { (cs, cf, cd) };
            *out = Blend {
                enable: b & (1 << 30) != 0,
                color: (blend_factor(cs), blend_factor(cd), blend_op(cf)),
                alpha: (blend_factor(as_), blend_factor(ad), blend_op(af)),
                mask: (state.target_mask >> (4 * t)) & 15,
            };
        }
        Fixed {
            blend,
            cull,
            front: if mode & 4 != 0 { vk::FrontFace::CLOCKWISE } else { vk::FrontFace::COUNTER_CLOCKWISE },
            bias: (mode & (3 << 11) != 0).then(|| (f(state.poly_offset[2]), f(state.poly_offset[0]), f(state.poly_offset[1]))),
            bias_registers: true,
            depth_clamp: state.clip_cntl & (3 << 26) == 3 << 26,
            depth_test: dc & 2 != 0,
            depth_write: dc & 4 != 0,
            depth_compare: vk::CompareOp::from_raw(((dc >> 4) & 7) as i32),
            depth_bounds: dc & 8 != 0,
            // DB_ALPHA_TO_MASK is not in the header as we know it: off.
            alpha_to_coverage: false,
            stencil: dc & 1 != 0,
            stencil_masks: ((state.stencil_ref_mask >> 8) & 0xff, (state.stencil_ref_mask >> 16) & 0xff),
            stencil_registers: (sc, state.stencil_ref_mask, state.stencil_ref_mask_bf),
            stencil_masks_back,
            stencil_value,
            front_face,
            back_face,
        }
    }

    /// The depth bias (constant, clamp, slope) as Vulkan takes it, for a
    /// depth target of `format`.
    pub(crate) fn vulkan_bias(&self, format: vk::Format) -> Option<(f32, f32, f32)> {
        let bias = self.bias?;
        Some(if self.bias_registers && !raw_bias() { console_bias(bias, format) } else { bias })
    }

    /// From a `D3D12_GRAPHICS_PIPELINE_STATE_DESC`'s bytes (at least 664).
    pub(crate) fn from_pc(d: &[u8]) -> Fixed {
        let u = |o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap_or([0; 4]));
        let f = |o: usize| f32::from_bits(u(o));
        let factor = |x: u32| {
            use vk::BlendFactor as B;
            match x {
                1 => B::ZERO,
                2 => B::ONE,
                3 => B::SRC_COLOR,
                4 => B::ONE_MINUS_SRC_COLOR,
                5 => B::SRC_ALPHA,
                6 => B::ONE_MINUS_SRC_ALPHA,
                7 => B::DST_ALPHA,
                8 => B::ONE_MINUS_DST_ALPHA,
                9 => B::DST_COLOR,
                10 => B::ONE_MINUS_DST_COLOR,
                11 => B::SRC_ALPHA_SATURATE,
                14 => B::CONSTANT_COLOR,
                15 => B::ONE_MINUS_CONSTANT_COLOR,
                16 => B::SRC1_COLOR,
                17 => B::ONE_MINUS_SRC1_COLOR,
                18 => B::SRC1_ALPHA,
                19 => B::ONE_MINUS_SRC1_ALPHA,
                20 => B::CONSTANT_ALPHA,
                21 => B::ONE_MINUS_CONSTANT_ALPHA,
                _ => B::ONE,
            }
        };
        let op = |x: u32| match x {
            2 => vk::BlendOp::SUBTRACT,
            3 => vk::BlendOp::REVERSE_SUBTRACT,
            4 => vk::BlendOp::MIN,
            5 => vk::BlendOp::MAX,
            _ => vk::BlendOp::ADD,
        };
        // D3D12 comparisons are Vulkan's plus one; stencil ops too, but for
        // the order of the increment/decrement pairs.
        let cmp = |x: u32| vk::CompareOp::from_raw((x.clamp(1, 8) - 1) as i32);
        let sop = |x: u32| {
            use vk::StencilOp as S;
            match x {
                2 => S::ZERO,
                3 => S::REPLACE,
                4 => S::INCREMENT_AND_CLAMP,
                5 => S::DECREMENT_AND_CLAMP,
                6 => S::INVERT,
                7 => S::INCREMENT_AND_WRAP,
                8 => S::DECREMENT_AND_WRAP,
                _ => S::KEEP,
            }
        };
        let independent = u(132) != 0;
        let mut blend = [Blend::default(); 8];
        for (t, out) in blend.iter_mut().enumerate() {
            let at = 136 + 40 * if independent { t } else { 0 };
            *out = Blend {
                enable: u(at) != 0,
                color: (factor(u(at + 8)), factor(u(at + 12)), op(u(at + 16))),
                alpha: (factor(u(at + 20)), factor(u(at + 24)), op(u(at + 28))),
                mask: u(at + 36) & 15,
            };
        }
        let r = 460;
        let cull = match u(r + 4) {
            2 => vk::CullModeFlags::FRONT,
            3 => vk::CullModeFlags::BACK,
            _ => vk::CullModeFlags::NONE,
        };
        let bias = (u(r + 12) as i32, f(r + 16), f(r + 20));
        let ds = 504;
        let face = |o: usize| Face { fail: sop(u(o)), depth_fail: sop(u(o + 4)), pass: sop(u(o + 8)), compare: cmp(u(o + 12)) };
        Fixed {
            blend,
            cull,
            front: if u(r + 8) != 0 { vk::FrontFace::COUNTER_CLOCKWISE } else { vk::FrontFace::CLOCKWISE },
            bias: (bias.0 != 0 || bias.2 != 0.0).then_some((bias.0 as f32, bias.1, bias.2)),
            bias_registers: false,
            depth_clamp: u(r + 24) == 0,
            depth_test: u(ds) != 0,
            depth_write: u(ds) != 0 && u(ds + 4) != 0,
            depth_compare: cmp(u(ds + 8)),
            depth_bounds: false,
            // BlendState.AlphaToCoverageEnable, its first word.
            alpha_to_coverage: u(128) != 0,
            stencil: u(ds + 12) != 0,
            stencil_masks: (u32::from(d[ds + 16]), u32::from(d[ds + 17])),
            stencil_registers: (0, 0, 0),
            stencil_masks_back: (u32::from(d[ds + 16]), u32::from(d[ds + 17])),
            stencil_value: None,
            front_face: face(ds + 20),
            back_face: face(ds + 36),
        }
    }

    /// What a pipeline without any description draws with: no blending,
    /// all channels, no culling, no depth.
    pub(crate) fn plain() -> Fixed {
        let mut f = Fixed { front: vk::FrontFace::CLOCKWISE, ..Fixed::default() };
        for b in &mut f.blend {
            b.mask = 15;
            b.color = (vk::BlendFactor::ONE, vk::BlendFactor::ZERO, vk::BlendOp::ADD);
            b.alpha = b.color;
        }
        f
    }
}

/// One element of a D3D12 input layout (the PC path's vertex inputs).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Input {
    pub semantic: String,
    pub index: u32,
    /// DXGI format.
    pub format: u32,
    pub slot: u32,
    /// `u32::MAX`: right after the previous element of the slot.
    pub offset: u32,
    pub instance: bool,
}

impl Input {
    /// The elements of the `D3D12_INPUT_LAYOUT_DESC` at `at` (title memory).
    pub(crate) fn read_layout(at: *const u8) -> Vec<Input> {
        let mut head = [0u8; 16];
        if !crate::host::read_into(at, &mut head) {
            return Vec::new();
        }
        let elements = u64::from_le_bytes(head[..8].try_into().unwrap_or_default()) as usize;
        let count = u32::from_le_bytes(head[8..12].try_into().unwrap_or_default()) as usize;
        if elements == 0 || count == 0 || count > 32 {
            return Vec::new();
        }
        let mut raw = vec![0u8; 32 * count];
        if !crate::host::read_into(elements as *const u8, &mut raw) {
            return Vec::new();
        }
        raw.chunks(32)
            .filter_map(|e| {
                let u = |o: usize| u32::from_le_bytes(e[o..o + 4].try_into().unwrap_or_default());
                let name = u64::from_le_bytes(e[..8].try_into().ok()?) as usize;
                let mut text = [0u8; 64];
                // Names can sit near the end of a mapping: read what is there.
                let mut n = 64;
                while n > 0 && !crate::host::read_into(name as *const u8, &mut text[..n]) {
                    n /= 2;
                }
                let end = text[..n].iter().position(|&b| b == 0)?;
                Some(Input {
                    semantic: String::from_utf8_lossy(&text[..end]).into_owned(),
                    index: u(8),
                    format: u(12),
                    slot: u(16),
                    offset: u(20),
                    instance: u(24) == 1,
                })
            })
            .collect()
    }
}

/// The input signature of a DXIL container: (semantic, index, register)
/// of each element that is no system value.
pub(crate) fn input_signature(dxil: &[u8]) -> Vec<(String, u32, u32)> {
    let u = |o: usize| dxil.get(o..o + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap_or_default())) as usize;
    let mut out = Vec::new();
    if dxil.get(..4) != Some(b"DXBC") {
        return out;
    }
    for k in 0..u(28) {
        let part = u(32 + 4 * k);
        let (tag, data) = (dxil.get(part..part + 4), part + 8);
        let wide = match tag {
            Some(b"ISG1") => true,
            Some(b"ISGN") => false,
            _ => continue,
        };
        let count = u(data);
        let first = data + u(data + 4);
        let size = if wide { 32 } else { 24 };
        for e in 0..count {
            let at = first + e * size + if wide { 4 } else { 0 };
            let (name, index, system, register) = (u(at), u(at + 4), u(at + 8), u(at + 16));
            if system != 0 {
                continue;
            }
            let name_at = data + name;
            let Some(text) = dxil.get(name_at..) else { continue };
            let end = text.iter().position(|&b| b == 0).unwrap_or(0);
            out.push((String::from_utf8_lossy(&text[..end]).into_owned(), index as u32, register as u32));
        }
        break;
    }
    out
}

/// A graphics pipeline for a vertex and an optional pixel shader, the
/// console's render state, and the targets bound.
pub(crate) fn graphics(
    gpu: &Gpu,
    vertex: &Arc<HostShader>,
    pixel: Option<&Arc<HostShader>>,
    state: &Fixed,
    targets: &Targets,
    inputs: &[Input],
    name: &str,
) -> Result<Pipe> {
    let mut roots = gather(gpu, vertex)?;
    if let Some(p) = pixel {
        for r in gather(gpu, p)? {
            if !roots.contains(&r) {
                roots.push(r);
            }
        }
    }
    let vw = vertex.user_data_dwords();
    let pw = pixel.map_or(0, |p| p.user_data_dwords());
    let mut push = push_bytes(gpu, roots.len(), vw + pw)?;
    // A quad mask variant: the mask's two words after the rest.
    let quad_at = targets.quad.then_some(push);
    if targets.quad {
        push += 8;
        if push > gpu.properties.limits.max_push_constants_size {
            bail!("no room in the push constants for the quad mask");
        }
    }
    // Both stages number their samplers from 0: when they agree they share
    // set 9's bindings, else the pixel stage's follow the vertex stage's.
    let mut samplers = vertex.static_samplers.clone();
    let mut pixel_base = 0;
    if let Some(p) = pixel {
        let n = samplers.len().min(p.static_samplers.len());
        if samplers[..n] != p.static_samplers[..n] {
            pixel_base = samplers.len() as u32;
            samplers.extend(p.static_samplers.iter().cloned());
        } else if p.static_samplers.len() > samplers.len() {
            samplers = p.static_samplers.clone();
        }
    }
    let vs = translate(gpu, vertex, &roots, vw + pw, 0, name)?;
    let ps = pixel.map(|p| translate_at(gpu, p, &roots, vw + pw, vw, pixel_base, name)).transpose()?;
    let (statics_layout, statics_offset) = static_set(gpu, &samplers)?;
    let layout = layout(gpu, statics_layout, push)?;

    if std::env::var_os("XEL_VK_PIPES").is_some() {
        tracing::info!(name, ?roots, vertex_user = ?vertex.user_data, pixel_user = ?pixel.map(|p| &p.user_data), "vulkan: graphics pipeline");
        if let Some(dir) = std::env::var_os("XEL_VK_SPIRV") {
            let write = |what: &str, words: &[u32]| {
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                let _ = std::fs::write(std::path::Path::new(&dir).join(format!("{name}.{what}.spv")), bytes);
            };
            write("vs", &vs.spirv.words);
            if let Some(p) = &ps {
                write("ps", &p.spirv.words);
            }
        }
    }
    let spv = |bytes: &[u8]| -> Vec<u32> { bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
    let fullscreen = std::env::var("XEL_VK_MAGENTA").is_ok_and(|v| v == "2");
    let vm = if fullscreen { module(gpu, &spv(include_bytes!("debug/fullscreen.spv")))? } else { module(gpu, &vs.spirv.words)? };
    // `XEL_VK_MAGENTA`: every pixel shader replaced by one writing magenta
    // (diagnostics: geometry and targets without the title's shading).
    let magenta = std::env::var_os("XEL_VK_MAGENTA").is_some();
    let magenta_words: Option<Vec<u32>> = magenta.then(|| spv(include_bytes!("debug/magenta.spv")));
    let pixel_words: Option<&[u32]> = match &magenta_words {
        Some(w) => Some(w),
        None => ps.as_ref().map(|p| &p.spirv.words[..]),
    };
    // A quad mask variant has a pixel stage even when the pipeline has none.
    let pm = match quad_at {
        Some(at) => Some(module(gpu, &super::quad::variant(pixel_words, at)?)?),
        None => pixel_words.map(|w| module(gpu, w)).transpose()?,
    };
    let ventry = std::ffi::CString::new(if fullscreen { "main".into() } else { vs.spirv.entry_point.clone() })?;
    let pentry = std::ffi::CString::new(if magenta || ps.is_none() { "main".into() } else { ps.as_ref().map_or("main".into(), |p| p.spirv.entry_point.clone()) })?;
    let vstage = match vs.spirv.stage {
        xl_spirv::Stage::Mesh => vk::ShaderStageFlags::MESH_EXT,
        _ => vk::ShaderStageFlags::VERTEX,
    };
    let mut stages = vec![vk::PipelineShaderStageCreateInfo::default().stage(vstage).module(vm).name(&ventry)];
    let gentry;
    if targets.rects {
        let gs = xl_shader::emit::rect_list_gs(&vertex.dxil, pixel.map(|p| &p.dxil[..])).map_err(|e| anyhow!("rectangle stage: {e:?}"))?;
        let spirv = xl_spirv::translate(&gs, &options(gpu, roots.len(), vw + pw, name), &mapper(&roots, 0)).map_err(|e| anyhow!("rectangle stage: {}", first_line(&e)))?;
        let gm = module(gpu, &spirv.words)?;
        gentry = std::ffi::CString::new(spirv.entry_point.clone())?;
        stages.push(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::GEOMETRY).module(gm).name(&gentry));
    }
    if let Some(m) = pm {
        stages.push(vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(m).name(&pentry));
    }

    let bias = state.vulkan_bias(targets.depth);
    if std::env::var_os("XEL_VK_PIPES").is_some() && state.bias.is_some() {
        tracing::info!(name, registers = state.bias_registers, given = ?state.bias, vulkan = ?bias, depth = ?targets.depth, "vulkan: depth bias");
    }
    let raster = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(vk::PolygonMode::FILL)
        .cull_mode(state.cull)
        .front_face(state.front)
        .depth_clamp_enable(state.depth_clamp)
        .depth_bias_enable(bias.is_some())
        .depth_bias_constant_factor(bias.map_or(0.0, |b| b.0))
        .depth_bias_clamp(bias.map_or(0.0, |b| b.1))
        .depth_bias_slope_factor(bias.map_or(0.0, |b| b.2))
        .line_width(1.0);
    let depth = depth_stencil(state, targets.depth);
    let attachments: Vec<_> = (0..targets.colors.len())
        .map(|t| {
            let b = &state.blend[t.min(7)];
            vk::PipelineColorBlendAttachmentState::default()
                .blend_enable(b.enable)
                .src_color_blend_factor(b.color.0)
                .dst_color_blend_factor(b.color.1)
                .color_blend_op(b.color.2)
                .src_alpha_blend_factor(b.alpha.0)
                .dst_alpha_blend_factor(b.alpha.1)
                .alpha_blend_op(b.alpha.2)
                .color_write_mask(vk::ColorComponentFlags::from_raw(b.mask))
        })
        .collect();
    let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
    let dynamic = dynamic_states(vstage == vk::ShaderStageFlags::MESH_EXT, mesh_reference());
    let dynamic_info = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(dynamic);
    // The PC path's input layout: each element at the location of its
    // semantic in the vertex shader's input signature.
    let signature = input_signature(&vertex.dxil);
    let mut attributes = Vec::new();
    let mut slots = 0u32;
    let mut instanced = 0u32;
    let mut next = [0u32; 32];
    for i in inputs {
        let slot = i.slot.min(31);
        let format = super::formats::vk(i.format);
        let offset = if i.offset == u32::MAX { next[slot as usize] } else { i.offset };
        next[slot as usize] = offset + super::formats::element_bytes(i.format).unwrap_or(4);
        let Some(&(_, _, location)) = signature.iter().find(|(n, k, _)| n.eq_ignore_ascii_case(&i.semantic) && *k == i.index) else {
            continue;
        };
        if format == vk::Format::UNDEFINED {
            super::once(&format!("input format {}", i.format), format_args!("vertex input format {} has no Vulkan format", i.format));
            continue;
        }
        slots |= 1 << slot;
        if i.instance {
            instanced |= 1 << slot;
        }
        attributes.push(vk::VertexInputAttributeDescription { location, binding: slot, format, offset });
    }
    let bindings: Vec<_> = (0..32)
        .filter(|s| slots & 1 << s != 0)
        .map(|s| vk::VertexInputBindingDescription {
            binding: s,
            stride: 0,
            input_rate: if instanced & 1 << s != 0 { vk::VertexInputRate::INSTANCE } else { vk::VertexInputRate::VERTEX },
        })
        .collect();
    if std::env::var_os("XEL_VK_PIPES").is_some() {
        tracing::info!(name, ?inputs, ?signature, slots, attributes = attributes.len(), "vulkan: vertex inputs");
    }
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(&bindings).vertex_attribute_descriptions(&attributes);
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let viewport = vk::PipelineViewportStateCreateInfo::default();
    let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1).alpha_to_coverage_enable(state.alpha_to_coverage);
    let mut rendering = vk::PipelineRenderingCreateInfo::default()
        .color_attachment_formats(&targets.colors)
        .depth_attachment_format(targets.depth)
        .stencil_attachment_format(if super::formats::has_stencil(targets.depth) { targets.depth } else { vk::Format::UNDEFINED });
    let mut info = vk::GraphicsPipelineCreateInfo::default()
        .flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT)
        .stages(&stages)
        .rasterization_state(&raster)
        .depth_stencil_state(&depth)
        .color_blend_state(&blend)
        .dynamic_state(&dynamic_info)
        .viewport_state(&viewport)
        .multisample_state(&multisample)
        .layout(layout)
        .push_next(&mut rendering);
    if vstage != vk::ShaderStageFlags::MESH_EXT {
        info = info.vertex_input_state(&vertex_input).input_assembly_state(&assembly);
    }
    // SAFETY: valid create info; locals live through the call.
    let made = unsafe { gpu.device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) };
    // SAFETY: modules no longer needed.
    unsafe {
        gpu.device.destroy_shader_module(vm, None);
        if let Some(m) = pm {
            gpu.device.destroy_shader_module(m, None);
        }
    }
    let pipeline = made.map_err(|(_, e)| anyhow!("vkCreateGraphicsPipelines: {e}"))?[0];
    let mut user = vec![(vertex.clone(), 0)];
    user.extend(pixel.map(|p| (p.clone(), vw)));
    Ok(Pipe { pipeline, layout, bind: vk::PipelineBindPoint::GRAPHICS, roots, user, push_bytes: push, statics_offset, name: name.to_owned(), fixed: *state, slots, quad_at })
}

/// Root descriptor of `class` in `space`: what kind of value fills it.
pub(crate) fn is_root_view(r: &Root) -> Option<u32> {
    (r.1 == ROOT_CBV_SPACE).then_some(r.2)
}

#[cfg(test)]
mod bias_tests {
    /// A mesh pipeline takes the title's stencil reference, blend constants
    /// and depth bounds from the command buffer like any other pipeline; it
    /// leaves out only what it has no stage for (topology, vertex strides).
    #[test]
    fn a_mesh_pipeline_draws_with_the_stencil_reference_of_the_draw() {
        use vk::DynamicState as D;
        let mesh = dynamic_states(true, true);
        for d in [D::VIEWPORT_WITH_COUNT, D::SCISSOR_WITH_COUNT, D::STENCIL_REFERENCE, D::BLEND_CONSTANTS, D::DEPTH_BOUNDS] {
            assert!(mesh.contains(&d), "{d:?} is fixed in a mesh pipeline");
        }
        for d in [D::PRIMITIVE_TOPOLOGY, D::VERTEX_INPUT_BINDING_STRIDE] {
            assert!(!mesh.contains(&d), "{d:?} in a mesh pipeline");
        }
        // Every other pipeline as before, and the old mesh list for comparison.
        let plain = dynamic_states(false, true);
        assert_eq!(plain.len(), 7);
        assert!(mesh.iter().all(|d| plain.contains(d)));
        assert_eq!(dynamic_states(false, false), plain);
        assert_eq!(dynamic_states(true, false), &[D::VIEWPORT_WITH_COUNT, D::SCISSOR_WITH_COUNT]);
    }

    use super::{Fixed, Stencil, console_bias, console_stencil, console_stencil_op, dynamic_states};

    /// The console's stencil operation codes are AMD's `StencilOp` (Mesa
    /// `gfx6.json`): 2 writes ones and 4 the operation value, not the test's
    /// reference; 5, 6, 8, 9 add or subtract the operation value; 10-15 are
    /// logic with it.
    #[test]
    fn console_stencil_operations_are_the_registers() {
        use vk::StencilOp as S;
        let op = |c, v| console_stencil_op(c, v);
        assert_eq!([op(0, 1), op(1, 1), op(3, 1), op(7, 1)], [S::KEEP, S::ZERO, S::REPLACE, S::INVERT].map(Stencil::Op));
        assert_eq!([op(5, 1), op(6, 1), op(8, 1), op(9, 1)], [S::INCREMENT_AND_CLAMP, S::DECREMENT_AND_CLAMP, S::INCREMENT_AND_WRAP, S::DECREMENT_AND_WRAP].map(Stencil::Op));
        assert_eq!(op(2, 1), Stencil::Value(0xff));
        assert_eq!(op(4, 0x41), Stencil::Value(0x41));
        // An increment of two is nothing of Vulkan's, of none a keep.
        assert_eq!(op(5, 2), Stencil::None);
        assert_eq!(op(8, 0), Stencil::Op(S::KEEP));
        // Logic with all or no bits.
        assert_eq!([op(10, 0xff), op(10, 0), op(11, 0), op(12, 0xff), op(13, 0xff), op(14, 0), op(14, 0xff), op(15, 0xff)], [S::KEEP, S::ZERO, S::KEEP, S::INVERT, S::INVERT, S::INVERT, S::ZERO, S::KEEP].map(Stencil::Op));
        assert_eq!([op(11, 0xff), op(13, 0)], [Stencil::Value(0xff); 2]);
        assert_eq!(op(12, 0x0f), Stencil::None);
    }

    /// A value of the operations' own is drawn through the reference, where
    /// no test reads the reference; else the nearest, and said not exact.
    #[test]
    fn a_console_stencil_value_is_drawn_through_the_reference() {
        use vk::StencilOp as S;
        // Always, pass writes the operation value 0x80: a replace with 0x80.
        let (faces, value, exact) = console_stencil([(7, 0, 4, 0, 0x80); 2]);
        assert_eq!((faces[0].pass, value, exact), (S::REPLACE, Some(0x80), true));
        // Always, pass writes ones; the fail operation of an always test is
        // never run, whatever it is.
        let (faces, value, exact) = console_stencil([(7, 3, 2, 0, 1); 2]);
        assert_eq!((faces[0].pass, faces[0].fail, value, exact), (S::REPLACE, S::KEEP, Some(0xff), true));
        // An equal test reads the reference: the value cannot take its place.
        let (faces, value, exact) = console_stencil([(2, 0, 4, 0, 0x80); 2]);
        assert_eq!((faces[0].pass, value, exact), (S::REPLACE, None, false));
        // What D3D12 states come to: exact, with the title's reference.
        let (faces, value, exact) = console_stencil([(7, 0, 3, 0, 1), (2, 0, 5, 9, 1)]);
        assert_eq!((faces[0].pass, faces[1].pass, faces[1].depth_fail, value, exact), (S::REPLACE, S::INCREMENT_AND_CLAMP, S::DECREMENT_AND_WRAP, None, true));
    }
    use xl_vk::ash::vk;

    /// The console's polygon-offset registers hold what an AMD driver
    /// writes for an API bias: the slope times 16, the constant times 4
    /// (16-bit depth), 2 (24-bit) or 1 (float). Vulkan gets the API's.
    #[test]
    fn console_bias_is_in_api_units() {
        // An API bias of constant 100, clamp 0.01, slope 1.5.
        let registers = |units: f32| (100.0 * units, 0.01, 1.5 * 16.0);
        for (format, units) in [
            (vk::Format::D16_UNORM, 4.0),
            (vk::Format::D16_UNORM_S8_UINT, 4.0),
            (vk::Format::D24_UNORM_S8_UINT, 2.0),
            (vk::Format::X8_D24_UNORM_PACK32, 2.0),
            (vk::Format::D32_SFLOAT, 1.0),
            (vk::Format::D32_SFLOAT_S8_UINT, 1.0),
        ] {
            assert_eq!(console_bias(registers(units), format), (100.0, 0.01, 1.5), "{format:?}");
        }
        // Signs stay (reversed depth biases the other way).
        assert_eq!(console_bias((-8.0, -0.5, -32.0), vk::Format::D16_UNORM), (-2.0, -0.5, -2.0));
    }

    /// Only a console pipeline's bias is converted; a D3D12 description's
    /// is the API's already, and no bias stays none.
    #[test]
    fn only_register_biases_are_converted() {
        let mut f = Fixed { bias: Some((4.0, 0.0, 16.0)), bias_registers: true, ..Fixed::default() };
        assert_eq!(f.vulkan_bias(vk::Format::D32_SFLOAT), Some((4.0, 0.0, 1.0)));
        assert_eq!(f.vulkan_bias(vk::Format::D16_UNORM), Some((1.0, 0.0, 1.0)));
        f.bias_registers = false;
        assert_eq!(f.vulkan_bias(vk::Format::D16_UNORM), Some((4.0, 0.0, 16.0)));
        f.bias = None;
        assert_eq!(f.vulkan_bias(vk::Format::D16_UNORM), None);
    }

    /// From the registers: enabled by either face's bit of the mode word,
    /// read as (offset, clamp, scale) and marked as register units.
    #[test]
    fn console_state_marks_its_bias() {
        let mut s = xl_shader::native::RenderState {
            blend: [0; 8],
            color_control: 0,
            target_mask: 0,
            clip_cntl: 0,
            mode_cntl: 1 << 11,
            poly_offset: [0.25f32.to_bits(), 24.0f32.to_bits(), 6.0f32.to_bits()],
            depth_control: 0,
            stencil_control: 0,
            stencil_ref_mask: 0,
            stencil_ref_mask_bf: 0,
        };
        let f = Fixed::from_console(&s);
        assert!(f.bias_registers);
        assert_eq!(f.bias, Some((6.0, 0.25, 24.0)));
        assert_eq!(f.vulkan_bias(vk::Format::D24_UNORM_S8_UINT), Some((3.0, 0.25, 1.5)));
        s.mode_cntl = 0;
        assert_eq!(Fixed::from_console(&s).vulkan_bias(vk::Format::D16_UNORM), None);
    }
}
