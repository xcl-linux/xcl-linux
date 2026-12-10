//! Host ray tracing on the device: the decode passes against their CPU
//! references, and structures built from synthetic title memory through
//! the whole path (the title's descriptions read, decoded, built, the
//! instances' names replaced) answering inline ray queries.

use std::sync::Mutex;

use xl_vk::Gpu;
use xl_vk::ash::vk;

use super::host::{self, Op, Place, Pass, push};
use super::inputs::{self, Memory, tests::words};

/// The device tests here use the structures' one map and what is let go
/// of: one at a time.
static ONE: Mutex<()> = Mutex::new(());

/// The device, if it has ray tracing.
fn device(test: &str) -> Option<&'static Gpu> {
    match xl_vk::gpu() {
        Ok(g) if g.rt.is_some() => Some(g),
        Ok(_) => {
            xl_vk::skip_test(test, "no ray tracing on this device");
            None
        }
        Err(e) => {
            xl_vk::skip_test(test, e);
            None
        }
    }
}

/// Title memory of a test: a host-visible buffer at a made-up title
/// address.
struct Mem {
    buffer: xl_vk::HostBuffer,
    address: u64,
    title: u64,
}

impl Mem {
    fn new(gpu: &Gpu, title: u64, size: u64) -> Mem {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR;
        let buffer = gpu.host_buffer(size, usage).unwrap();
        // SAFETY: a plain query of our buffer.
        let address = unsafe { gpu.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buffer.buffer)) };
        // SAFETY: its mapping.
        unsafe { std::ptr::write_bytes(buffer.ptr, 0, size as usize) };
        Mem { buffer, address, title }
    }

    fn put(&self, at: u64, bytes: &[u8]) {
        let o = (at - self.title) as usize;
        assert!(o + bytes.len() <= self.buffer.size as usize);
        // SAFETY: inside the mapping.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.buffer.ptr.add(o), bytes.len()) };
    }

    fn get(&self, at: u64, n: usize) -> Vec<u8> {
        let o = (at - self.title) as usize;
        self.buffer.bytes()[o..o + n].to_vec()
    }
}

impl Memory for Mem {
    fn read(&self, at: u64, out: &mut [u8]) -> bool {
        let Some(o) = at.checked_sub(self.title) else { return false };
        match self.buffer.bytes().get(o as usize..o as usize + out.len()) {
            Some(b) => {
                out.copy_from_slice(b);
                true
            }
            None => false,
        }
    }
}

impl Place for Mem {
    fn gpu(&self, title: u64, len: u64) -> Option<u64> {
        let o = title.checked_sub(self.title)?;
        (o + len <= self.buffer.size).then_some(self.address + o)
    }

    fn targets(&self, title: u64, len: u64) -> Vec<(vk::Buffer, u64)> {
        self.gpu(title, len).map(|_| (self.buffer.buffer, title - self.title)).into_iter().collect()
    }
}

fn floats(f: &[f32]) -> Vec<u8> {
    f.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// A 56-byte geometry description.
#[allow(clippy::too_many_arguments)]
fn geometry(flags: u32, transform: u64, ifmt: u32, vfmt: u32, ic: u32, vc: u32, ib: u64, vb: u64, stride: u64) -> Vec<u8> {
    let mut g = Vec::new();
    for w in [0u32, flags] {
        g.extend(w.to_le_bytes());
    }
    g.extend(transform.to_le_bytes());
    for w in [ifmt, vfmt, ic, vc] {
        g.extend(w.to_le_bytes());
    }
    for q in [ib, vb, stride] {
        g.extend(q.to_le_bytes());
    }
    g
}

/// An 80-byte build description: destination, inputs (kind 0 top, 1
/// bottom), and post-build asks at `posts` (`n` of them).
fn build_desc(dest: u64, kind: u32, flags: u32, count: u32, descs: u64, source: u64, posts: (u32, u64)) -> Vec<u8> {
    let mut d = Vec::new();
    d.extend(dest.to_le_bytes());
    for w in [kind, flags, count, 0] {
        d.extend(w.to_le_bytes());
    }
    d.extend(descs.to_le_bytes());
    d.extend(source.to_le_bytes());
    d.extend(0u64.to_le_bytes());
    d.extend(posts.0.to_le_bytes());
    d.extend(0u32.to_le_bytes());
    d.extend(posts.1.to_le_bytes());
    d.resize(80, 0);
    d
}

/// A 64-byte instance: translated by `t`, custom index `id`, mask 0xff.
fn instance(t: [f32; 3], id: u32, blas: u64) -> Vec<u8> {
    let mut i = floats(&[1.0, 0.0, 0.0, t[0], 0.0, 1.0, 0.0, t[1], 0.0, 0.0, 1.0, t[2]]);
    i.extend((id | 0xff << 24).to_le_bytes());
    // The title can set 0xC0 in the flags byte: no flag of D3D12's.
    i.extend((0xc0u32 << 24).to_le_bytes());
    i.extend(blas.to_le_bytes());
    i
}

/// Runs `op` on its own command buffer, and waits for it.
fn run(gpu: &Gpu, op: &Op, mem: &Mem) {
    gpu.run_once(|cb| host::run(gpu, cb, op, mem)).unwrap();
}

/// Records the builds the 80-byte descriptions at `descs` ask for.
fn builds(gpu: &Gpu, mem: &Mem, n: u32, descs: u64) {
    let (asked, _) = inputs::builds(mem, n, descs);
    for (_, b) in &asked {
        assert!(b.is_ok(), "{b:?}");
    }
    run(gpu, &Op::Build { asked, rehydrate: false }, mem);
}

/// Rays (origin, t max, direction) against the top level at title
/// address `top`: (hit, t, custom index, primitive) each.
fn trace(gpu: &Gpu, top: u64, rays: &[([f32; 3], [f32; 3])]) -> Vec<(bool, f32, u32, u32)> {
    let shadow = host::top_level(top).expect("a top level there");
    let pass = Pass::new(gpu, include_bytes!("shaders/query_test.spv")).unwrap();
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let input = gpu.host_buffer(32 * rays.len() as u64, usage).unwrap();
    let output = gpu.host_buffer(16 * rays.len() as u64, usage).unwrap();
    let mut bytes = Vec::new();
    for (o, d) in rays {
        bytes.extend(floats(&[o[0], o[1], o[2], 1000.0, d[0], d[1], d[2], 0.0]));
    }
    // SAFETY: the mapping, as large.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), input.ptr, bytes.len()) };
    let addr = |b: &xl_vk::HostBuffer| unsafe { gpu.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b.buffer)) };
    gpu.run_once(|cb| pass.run(gpu, cb, &push(&[shadow.address, addr(&input), addr(&output)], &[rays.len() as u32, 0]), (rays.len() as u32).div_ceil(64))).unwrap();
    let out = output
        .bytes()
        .chunks_exact(16)
        .map(|c| {
            let w = |i: usize| u32::from_le_bytes([c[4 * i], c[4 * i + 1], c[4 * i + 2], c[4 * i + 3]]);
            (w(0) == 1, f32::from_bits(w(1)), w(2), w(3))
        })
        .collect();
    input.destroy(gpu);
    output.destroy(gpu);
    out
}

/// A unit quad in z = 0 (x, y in -1..1) of two triangles: (-1,-1) (1,-1)
/// (1,1), then (-1,-1) (1,1) (-1,1).
const QUAD: [[f32; 3]; 4] = [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]];

/// The quad's corners in the quantised format (mode 2: p as it is), with
/// offset (-1, -1, 0) and scale 2 / 0xff_ffff (x, y) — 24-bit grid — and
/// z of scale 1: header + 8 bytes a vertex.
fn quantised_quad() -> Vec<u8> {
    let s = 2.0 / 0xff_ffff as f32;
    let mut b = words(&[(-1f32).to_bits(), (-1f32).to_bits(), 0f32.to_bits(), 2, s.to_bits(), s.to_bits(), 1f32.to_bits(), 0]);
    for p in QUAD {
        let a = (((p[0] + 1.0) / s).round() as u32).min(0xff_ffff);
        let bb = (((p[1] + 1.0) / s).round() as u32).min(0xff_ffff);
        b.extend(words(&[a << 8 | (bb & 0xff), bb >> 8]));
    }
    b
}

/// The quad's two triangles packed (format 53): one block at index 0.
fn packed_quad() -> Vec<u8> {
    let mut b = words(&[1, 2, 0]);
    b.extend(words(&[0, 0, 0, 0]));
    b.extend(words(&[2 << 14 | 1 << 7, 3 << 14 | 2 << 7]));
    for i in [0u16, 1, 2, 3] {
        b.extend(i.to_le_bytes());
    }
    b
}

#[test]
fn the_decode_passes_write_what_the_references_do() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = device("the_decode_passes_write_what_the_references_do") else { return };
    let ready = host::ready(gpu).expect("the passes");
    let mem = Mem::new(gpu, 0x10_0000_0000, 1 << 20);
    // Packed: 3 blocks, 301 triangles of pseudo-random corners.
    let mut seed = 0x1234_5678u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let (blocks, triangles) = (3u32, 301u32);
    let mut packed = words(&[blocks, triangles - 7, 0]);
    for b in 0..blocks {
        let base = b * 200 + if b == 2 { 0x1_0000 } else { 0 };
        packed.extend(words(&[(base >> 16) << 14, base & 0xffff, 0, 0]));
    }
    for _ in 0..triangles - 7 {
        let r = next();
        packed.extend(words(&[(r % blocks) << 21 | (r & 0x7f) | ((r >> 7) & 0x7f) << 7 | ((r >> 14) & 0x7f) << 14]));
    }
    let at = packed.len();
    packed.resize(at + 2 * (0x1_0000 + 600), 0);
    for k in (at..packed.len()).step_by(2) {
        let v = (next() & 0xffff) as u16;
        packed[k..k + 2].copy_from_slice(&v.to_le_bytes());
    }
    mem.put(mem.title, &packed);
    // Quantised: 77 vertices at a stride of 12, mode 1.
    let q = mem.title + 0x8_0000;
    let mut quantised = words(&[1.5f32.to_bits(), (-2f32).to_bits(), 0.25f32.to_bits(), 1, 0.001f32.to_bits(), 0.5f32.to_bits(), 3f32.to_bits(), 0]);
    for _ in 0..77 {
        quantised.extend(words(&[next(), next(), next()]));
    }
    mem.put(q, &quantised);
    let out = Mem::new(gpu, 0x10_1000_0000, 1 << 20);
    for swap in [false, true] {
        gpu.run_once(|cb| {
            ready.packed.run(gpu, cb, &push(&[mem.address, out.address], &[triangles, u32::from(swap)]), triangles.div_ceil(2).div_ceil(64));
            ready.quantised.run(gpu, cb, &push(&[mem.address + 0x8_0000, out.address + 0x8_0000], &[77, 12]), 2);
        })
        .unwrap();
        let want = inputs::decode_packed(&packed, triangles, swap);
        let got: Vec<u16> = out.get(out.title, 2 * want.len()).chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        assert_eq!(got, want, "swap {swap}");
    }
    let want = inputs::decode_quantised(&quantised, 77, 12);
    let got: Vec<f32> = out.get(out.title + 0x8_0000, 12 * 77).chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    for (v, w) in want.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (got[3 * v + k], w[k]);
            assert!((a - b).abs() <= 1e-6 * b.abs().max(1.0), "vertex {v} component {k}: {a} against {b}");
        }
    }
    mem.buffer.destroy(gpu);
    out.buffer.destroy(gpu);
}

#[test]
fn a_top_level_over_bottom_levels_answers_ray_queries() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = device("a_top_level_over_bottom_levels_answers_ray_queries") else { return };
    let t = 0x20_0000_0000u64;
    let mem = Mem::new(gpu, t, 1 << 20);
    // Bottom level A: floats and 16-bit indices, with a transform that
    // moves it 1 along y (the build's 3x4 matrix).
    mem.put(t + 0x1000, &floats(&QUAD.concat()));
    mem.put(t + 0x1100, &[0u16, 1, 2, 0, 2, 3].iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>());
    mem.put(t + 0x1200, &floats(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0]));
    mem.put(t + 0x2000, &geometry(1, t + 0x1200, 57, 6, 6, 4, t + 0x1100, t + 0x1000, 12));
    // Bottom level B: packed indices and quantised positions.
    mem.put(t + 0x3000, &packed_quad());
    mem.put(t + 0x4000 - 32, &quantised_quad());
    mem.put(t + 0x5000, &geometry(1, 0, inputs::PACKED_INDICES, inputs::QUANTISED, 6, 4, t + 0x3000, t + 0x4000, 8));
    // Their structures are named t + 0x10000 and t + 0x20000.
    let (a, b) = (t + 0x1_0000, t + 0x2_0000);
    let mut descs = build_desc(a, 1, 0, 1, t + 0x2000, 0, (0, 0));
    descs.extend(build_desc(b, 1, 0, 1, t + 0x5000, 0, (0, 0)));
    mem.put(t + 0x6000, &descs);
    builds(gpu, &mem, 2, t + 0x6000);
    // The top level: A at z 5, B at x 10 z 5, and one naming nothing.
    let mut inst = instance([0.0, 0.0, 5.0], 7, a);
    inst.extend(instance([10.0, 0.0, 5.0], 9, b));
    inst.extend(instance([20.0, 0.0, 5.0], 11, t + 0x9_9900));
    mem.put(t + 0x7000, &inst);
    let top = t + 0x3_0000;
    mem.put(t + 0x8000, &build_desc(top, 0, 0, 3, t + 0x7000, 0, (0, 0)));
    builds(gpu, &mem, 1, t + 0x8000);
    let z = [0.0, 0.0, 1.0];
    let hits = trace(gpu, top, &[([0.5, 0.5, 0.0], z), ([-0.5, 1.5, 0.0], z), ([10.5, -0.5, 0.0], z), ([9.5, 0.5, 0.0], z), ([20.0, 0.0, 0.0], z), ([0.0, -0.5, 0.0], z), ([30.0, 0.0, 0.0], z)]);
    // A is moved up by its transform: (0.5, 0.5) is its first triangle's
    // (0.5, -0.5), (-0.5, 1.5) its second's (-0.5, 0.5).
    assert_eq!((hits[0].0, hits[0].2, hits[0].3), (true, 7, 0), "{hits:?}");
    assert!((hits[0].1 - 5.0).abs() < 1e-4, "{hits:?}");
    assert_eq!((hits[1].0, hits[1].2, hits[1].3), (true, 7, 1), "{hits:?}");
    // B from the console's formats, at x 10.
    assert_eq!((hits[2].0, hits[2].2, hits[2].3), (true, 9, 0), "{hits:?}");
    assert_eq!((hits[3].0, hits[3].2, hits[3].3), (true, 9, 1), "{hits:?}");
    assert!((hits[3].1 - 5.0).abs() < 1e-4, "{hits:?}");
    // The instance naming no structure is masked out; past them all, none.
    assert!(!hits[4].0 && !hits[6].0, "{hits:?}");
    // Below A's moved quad (y -0.5 is outside 0..2).
    assert!(!hits[5].0, "{hits:?}");
    // Freed by the title: a top level built after names nothing there.
    host::freed(b, 0);
    builds(gpu, &mem, 1, t + 0x8000);
    let hits = trace(gpu, top, &[([10.5, -0.5, 0.0], z), ([0.5, 0.5, 0.0], z)]);
    assert!(!hits[0].0 && hits[1].0, "{hits:?}");
    host::freed(t, 0x10_0000);
    host::collect_idle(gpu);
    mem.buffer.destroy(gpu);
}

#[test]
fn compacted_sizes_reach_the_title_and_a_compacted_copy_is_traced() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = device("compacted_sizes_reach_the_title_and_a_compacted_copy_is_traced") else { return };
    let t = 0x30_0000_0000u64;
    let mem = Mem::new(gpu, t, 1 << 20);
    mem.put(t + 0x1000, &floats(&QUAD.concat()));
    mem.put(t + 0x1100, &[0u32, 1, 2, 0, 2, 3].iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>());
    mem.put(t + 0x2000, &geometry(1, 0, 42, 6, 6, 4, t + 0x1100, t + 0x1000, 12));
    // The post-build ask: D3D12's 16 bytes (destination, compacted size).
    let mut post = (t + 0x9000).to_le_bytes().to_vec();
    post.extend(0u64.to_le_bytes());
    mem.put(t + 0x2800, &post);
    let blas = t + 0x1_0000;
    mem.put(t + 0x3000, &build_desc(blas, 1, inputs::ALLOW_COMPACTION, 1, t + 0x2000, 0, (1, t + 0x2800)));
    builds(gpu, &mem, 1, t + 0x3000);
    let size = u64::from_le_bytes(mem.get(t + 0x9000, 8).try_into().unwrap());
    assert!(size > 0 && size <= 1 << 20, "{size}");
    let copied = t + 0x4_0000;
    run(gpu, &Op::Copy { dest: copied, source: blas, mode: 1 }, &mem);
    // The source goes; the top level names the copy.
    host::freed(blas, 0);
    mem.put(t + 0x5000, &instance([0.0, 0.0, 3.0], 5, copied));
    let top = t + 0x6_0000;
    mem.put(t + 0x6000, &build_desc(top, 0, inputs::ALLOW_UPDATE, 1, t + 0x5000, 0, (0, 0)));
    builds(gpu, &mem, 1, t + 0x6000);
    let z = [0.0, 0.0, 1.0];
    let hits = trace(gpu, top, &[([0.25, -0.25, 0.0], z)]);
    assert_eq!((hits[0].0, hits[0].2), (true, 5), "{hits:?}");
    assert!((hits[0].1 - 3.0).abs() < 1e-4, "{hits:?}");
    // An update in place moves the instance (same count): the update
    // flag with the destination as its source.
    mem.put(t + 0x5000, &instance([0.0, 0.0, 8.0], 5, copied));
    mem.put(t + 0x6000, &build_desc(top, 0, inputs::ALLOW_UPDATE | inputs::PERFORM_UPDATE, 1, t + 0x5000, top, (0, 0)));
    let before = host::top_level(top).unwrap().address;
    builds(gpu, &mem, 1, t + 0x6000);
    assert_eq!(host::top_level(top).unwrap().address, before, "updated in place");
    let hits = trace(gpu, top, &[([0.25, -0.25, 0.0], z)]);
    assert!((hits[0].1 - 8.0).abs() < 1e-4, "{hits:?}");
    host::freed(t, 0x10_0000);
    host::collect_idle(gpu);
    mem.buffer.destroy(gpu);
}

#[test]
fn a_refused_build_ends_the_structure_standing_there() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = device("a_refused_build_ends_the_structure_standing_there") else { return };
    let t = 0x40_0000_0000u64;
    let mem = Mem::new(gpu, t, 1 << 16);
    mem.put(t + 0x1000, &floats(&QUAD.concat()));
    mem.put(t + 0x2000, &geometry(0, 0, 0, 6, 0, 3, 0, t + 0x1000, 12));
    let blas = t + 0x8000;
    mem.put(t + 0x3000, &build_desc(blas, 1, 0, 1, t + 0x2000, 0, (0, 0)));
    builds(gpu, &mem, 1, t + 0x3000);
    mem.put(t + 0x5000, &instance([0.0, 0.0, 2.0], 1, blas));
    let top = t + 0x9000;
    mem.put(t + 0x6000, &build_desc(top, 0, 0, 1, t + 0x5000, 0, (0, 0)));
    builds(gpu, &mem, 1, t + 0x6000);
    let z = [0.0, 0.0, 1.0];
    assert!(trace(gpu, top, &[([0.5, -0.5, 0.0], z)])[0].0);
    // Built again from a vertex format the host does not take.
    mem.put(t + 0x2000, &geometry(0, 0, 0, 99, 0, 3, 0, t + 0x1000, 12));
    let (asked, _) = inputs::builds(&mem, 1, t + 0x3000);
    assert_eq!(asked[0].1, Err(inputs::Refusal::VertexFormat));
    run(gpu, &Op::Build { asked, rehydrate: false }, &mem);
    builds(gpu, &mem, 1, t + 0x6000);
    assert!(!trace(gpu, top, &[([0.5, -0.5, 0.0], z)])[0].0);
    host::freed(t, 0x1_0000);
    host::collect_idle(gpu);
    mem.buffer.destroy(gpu);
}

/// The probe program of the shader side (`xl_shader::emit::sites::query_probe`,
/// the query a listed site becomes) through dxil-spirv, bound as the replay
/// binds a trace program: its structure root SRV gets what
/// [`super::bind::bound`] gives for the view the user data names. Each ray:
/// (hit, t, valid).
fn probe(gpu: &Gpu, view: Option<u64>, rays: &[([f32; 3], f32, [f32; 3], f32)]) -> Vec<(bool, f32, bool)> {
    use xl_shader::emit::{ROOT_CBV_SPACE, USER_DATA_SPACE, UserData};
    use xl_shader::emit::sites::{SLOT_RTAS, USER_RTAS};
    use xl_spirv::{HeapMapper, Options, ResourceClass};
    let shader = xl_shader::emit::sites::query_probe(0x1);
    let roots = vec![(ResourceClass::Srv, ROOT_CBV_SPACE, u32::from(SLOT_RTAS)), (ResourceClass::Uav, ROOT_CBV_SPACE, 0)];
    let opts = Options { root_constant_words: shader.user_data_dwords(), root_descriptors: roots.len() as u32, ..Options::default() };
    let mapper = HeapMapper { root_descriptors: roots, push_constants: vec![(USER_DATA_SPACE, 0, 0)], ..HeapMapper::default() };
    let spirv = xl_spirv::translate(&shader.dxil, &opts, &mapper).expect("dxil-spirv");
    if let Some(Err(text)) = xl_spirv::validate(&spirv.words, &opts).expect("running spirv-val") {
        panic!("spirv-val refused the probe:\n{text}");
    }
    let bytes: Vec<u8> = spirv.words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let pass = Pass::new(gpu, &bytes).expect("the probe's pipeline");
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    let output = gpu.host_buffer(16 * rays.len() as u64, usage).unwrap();
    // SAFETY: a plain query of our buffer.
    let out_at = unsafe { gpu.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(output.buffer)) };
    // The view at dword 8 of the table at root slot 3, as the program's user data names it.
    let user = [UserData { index: 9, slot: 3, root: xl_shader::RootType::Other(USER_RTAS), dword: 8 }];
    let structure = super::bind::bound(u32::from(SLOT_RTAS), &user, |slot, dword| {
        assert_eq!((slot, dword), (3, 8));
        view
    });
    gpu.run_once(|cb| {
        for (k, (o, tmin, d, tmax)) in rays.iter().enumerate() {
            let words: Vec<u32> = [o[0], o[1], o[2], *tmin, d[0], d[1], d[2], *tmax].iter().map(|f| f.to_bits()).collect();
            pass.run(gpu, cb, &push(&[structure, out_at + 16 * k as u64], &words), 1);
        }
    })
    .unwrap();
    let out = output
        .bytes()
        .chunks_exact(16)
        .map(|c| {
            let w = |i: usize| u32::from_le_bytes([c[4 * i], c[4 * i + 1], c[4 * i + 2], c[4 * i + 3]]);
            assert_eq!(w(3), 0x5254_4851, "the probe ran");
            (w(0) == 1, f32::from_bits(w(1)), w(2) == 1)
        })
        .collect();
    output.destroy(gpu);
    out
}

#[test]
fn a_trace_programs_query_sees_the_top_level_its_view_names() {
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(gpu) = device("a_trace_programs_query_sees_the_top_level_its_view_names") else { return };
    let t = 0x30_0000_0000u64;
    let mem = Mem::new(gpu, t, 1 << 20);
    mem.put(t + 0x1000, &floats(&QUAD.concat()));
    mem.put(t + 0x1100, &[0u16, 1, 2, 0, 2, 3].iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>());
    mem.put(t + 0x2000, &geometry(1, 0, 57, 6, 6, 4, t + 0x1100, t + 0x1000, 12));
    let a = t + 0x1_0000;
    mem.put(t + 0x6000, &build_desc(a, 1, 0, 1, t + 0x2000, 0, (0, 0)));
    builds(gpu, &mem, 1, t + 0x6000);
    // The quad at z 5 and at z 9 (behind it).
    let mut inst = instance([0.0, 0.0, 5.0], 1, a);
    inst.extend(instance([0.0, 0.0, 9.0], 2, a));
    mem.put(t + 0x7000, &inst);
    let top = t + 0x3_0000;
    mem.put(t + 0x8000, &build_desc(top, 0, 0, 2, t + 0x7000, 0, (0, 0)));
    builds(gpu, &mem, 1, t + 0x8000);
    let z = [0.0, 0.0, 1.0];
    let rays = [
        // the nearer quad
        ([0.5, 0.5, 0.0], 0.0, z, 100.0),
        // t max short of it
        ([0.5, 0.5, 0.0], 0.0, z, 4.0),
        // t min past the first: the second
        ([0.5, 0.5, 0.0], 6.0, z, 100.0),
        // beside both
        ([3.0, 0.5, 0.0], 0.0, z, 100.0),
        // a negative t min is taken as 0
        ([0.5, 0.5, 0.0], -2.0, z, 100.0),
        // NaN in the direction: not traced
        ([0.5, 0.5, 0.0], 0.0, [0.0, f32::NAN, 1.0], 100.0),
    ];
    let hits = probe(gpu, Some(top), &rays);
    assert!(hits[0].0 && (hits[0].1 - 5.0).abs() < 1e-4 && hits[0].2, "{hits:?}");
    assert!(!hits[1].0 && hits[1].2, "{hits:?}");
    assert!(hits[2].0 && (hits[2].1 - 9.0).abs() < 1e-4, "{hits:?}");
    assert!(!hits[3].0, "{hits:?}");
    assert!(hits[4].0 && (hits[4].1 - 5.0).abs() < 1e-4 && hits[4].2, "{hits:?}");
    assert!(!hits[5].0 && !hits[5].2, "{hits:?}");
    // A view naming no host structure, or none at all: the empty top level, every ray misses.
    for view in [Some(t + 0x4_0000), None] {
        let hits = probe(gpu, view, &rays[..1]);
        assert!(!hits[0].0 && hits[0].2, "{view:?}: {hits:?}");
    }
    // Freed by the title: from then on the empty one.
    host::freed(top, 0);
    let hits = probe(gpu, Some(top), &rays[..1]);
    assert!(!hits[0].0, "{hits:?}");
    host::freed(t, 0x10_0000);
    host::collect_idle(gpu);
    mem.buffer.destroy(gpu);
}
