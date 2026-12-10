//! The title's calls into the console's structure builder, read: what a
//! build, rehydrate or copy asks for, in plain data the host builds from
//! (no Vulkan here). After LarpCity `crates/larp-gpu/src/rt.rs` and
//! `bvh.rs` (larpcity/larp, GPL-3.0-or-later): `header`, `describe`,
//! `geometry`, `post_asks`, `packed_indices`.
//!
//! Layouts (title memory, little-endian):
//!
//! - **build description**, 80 bytes (`BuildRaytracingAccelerationStructureBatched2X`):
//!   +0x00 destination, +0x08 the 24-byte D3D12 inputs, +0x20 source,
//!   +0x28 scratch, +0x30 post-build count, +0x38 post-build descriptions
//!   (D3D12's 16 bytes each: destination, info type);
//! - **rehydrate description**, 48 bytes: +0x00 destination, +0x08 the
//!   inputs (the dehydrated bytes after them are not read: the host builds
//!   from the geometry);
//! - **inputs**, 24 bytes: type (0 top, 1 bottom), flags, count, layout
//!   (0: an array), the descriptions' address;
//! - **geometry**, 56 bytes: type (0 triangles), flags, transform address,
//!   index format, vertex format, index count, vertex count, index buffer,
//!   vertex buffer, stride (bits 14:0; bit 15 swaps corners 0 and 2 of a
//!   packed index buffer's triangles);
//! - **instance**, 64 bytes, D3D12's (and Vulkan's) layout: a 3x4
//!   transform, id:24 mask:8, contribution:24 flags:8, the bottom level's
//!   address (a title address: a build's destination).
//!
//! The console's own formats the host has no counterpart of:
//!
//! - **index format 53**, packed: a 12-byte header (dword 0 bits 16:0 count
//!   the 16-byte block records after it, dword 1 the triangle dwords), the
//!   block records (a block's first index: record dword 0 bit 14 << 16 |
//!   dword 1 bits 15:0), a dword a triangle (corners in bits 6:0, 13:7,
//!   20:14 from the block's first index, the block in bits 31:21), then the
//!   16-bit indices. Decoded to 16-bit indices ([`decode_packed`]);
//! - **vertex format 16**, quantised positions of 8 bytes, a 32-byte header
//!   before the vertex buffer (offset: 3 floats, a mode dword, scale: 3
//!   floats). Decoded to three floats a vertex ([`decode_quantised`]).

/// D3D12's (and Vulkan's) build flags the host takes: allow update,
/// allow compaction, prefer fast trace, prefer fast build, minimize memory.
pub(crate) const BUILD_FLAGS: u32 = 0x1f;
/// `PERFORM_UPDATE`: an update of the structure at the destination.
pub(crate) const PERFORM_UPDATE: u32 = 0x20;
/// `ALLOW_UPDATE`.
pub(crate) const ALLOW_UPDATE: u32 = 0x1;
/// `ALLOW_COMPACTION`.
pub(crate) const ALLOW_COMPACTION: u32 = 0x2;

/// D3D12's post-build info type of the compacted size.
const COMPACTED_SIZE: u32 = 0;

/// Packed indices (the console's index format 53).
pub(crate) const PACKED_INDICES: u32 = 53;
/// Quantised positions (the console's vertex format 16).
pub(crate) const QUANTISED: u32 = 16;
/// Bytes of the quantised positions' header before the vertex buffer.
pub(crate) const QUANTISED_HEADER: u64 = 32;

/// Geometries of one bottom level read at most (the rest are not built).
const MOST_GEOMETRIES: u32 = 1 << 16;
/// Descriptions of one call read at most.
pub(crate) const MOST_DESCS: u32 = 4096;

/// Title memory, read (the title's own, or a test's).
pub(crate) trait Memory {
    /// `out.len()` bytes at `at`; false where they cannot be read.
    fn read(&self, at: u64, out: &mut [u8]) -> bool;

    fn u32(&self, at: u64) -> Option<u32> {
        let mut b = [0u8; 4];
        (at != 0 && self.read(at, &mut b)).then(|| u32::from_le_bytes(b))
    }

    fn u64(&self, at: u64) -> Option<u64> {
        let mut b = [0u8; 8];
        (at != 0 && self.read(at, &mut b)).then(|| u64::from_le_bytes(b))
    }
}

/// The process's own memory: the title's at its addresses.
pub(crate) struct Title;

impl Memory for Title {
    fn read(&self, at: u64, out: &mut [u8]) -> bool {
        crate::host::read_into(at as *const u8, out)
    }
}

/// Why a structure gets no host structure (counted by kind).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// A description could not be read.
    Unreadable,
    /// Descriptions not in an array (an array of pointers).
    Layout,
    /// Procedural geometry (boxes): the title's walks have none.
    Procedural,
    /// A vertex format the host does not build from.
    VertexFormat,
    /// An index format other than none, 16-bit, 32-bit and packed.
    IndexFormat,
    /// A buffer or stride not on its component's size.
    Alignment,
    /// A packed index buffer's or quantised positions' header unreadable.
    Header,
}

impl Refusal {
    pub(crate) const ALL: [Refusal; 7] =
        [Refusal::Unreadable, Refusal::Layout, Refusal::Procedural, Refusal::VertexFormat, Refusal::IndexFormat, Refusal::Alignment, Refusal::Header];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Refusal::Unreadable => "unreadable",
            Refusal::Layout => "not an array",
            Refusal::Procedural => "procedural",
            Refusal::VertexFormat => "vertex format",
            Refusal::IndexFormat => "index format",
            Refusal::Alignment => "alignment",
            Refusal::Header => "header",
        }
    }

    pub(crate) fn index(self) -> usize {
        Refusal::ALL.iter().position(|&r| r == self).unwrap_or(0)
    }
}

/// The 24-byte inputs: level, build flags, count, descriptions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Header {
    pub top: bool,
    /// D3D12 build flags, `PERFORM_UPDATE` included (the title's bits above
    /// them dropped).
    pub flags: u32,
    pub count: u32,
    pub descs: u64,
}

pub(crate) fn header(m: &dyn Memory, at: u64) -> Result<Header, Refusal> {
    let (Some(kind), Some(flags), Some(count), Some(layout), Some(descs)) = (m.u32(at), m.u32(at + 4), m.u32(at + 8), m.u32(at + 12), m.u64(at + 16)) else {
        return Err(Refusal::Unreadable);
    };
    if count > 0 && layout != 0 {
        return Err(Refusal::Layout);
    }
    Ok(Header { top: kind == 0, flags: flags & (BUILD_FLAGS | PERFORM_UPDATE), count, descs })
}

/// A geometry's indices as the build reads them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Indices {
    /// None: the vertices in threes.
    None,
    /// 16-bit (`wide` false) or 32-bit indices at a title address.
    Plain { at: u64, wide: bool },
    /// Packed (format 53) at a title address: decoded first to 16-bit
    /// indices, `bytes` of the buffer read ([`packed_len`]); `swap`: corners
    /// 0 and 2 change places.
    Packed { at: u64, bytes: u64, swap: bool },
}

/// One triangle geometry of a bottom level.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Geometry {
    /// D3D12's (Vulkan's) geometry flags: opaque, no duplicate any-hit.
    pub flags: u32,
    /// The 3x4 transform, as the title's bytes were at the call (it writes
    /// them where it makes the record, before the call).
    pub transform: Option<[u32; 12]>,
    pub indices: Indices,
    /// Indices the build reads (three a triangle); vertices in threes
    /// without indices.
    pub index_count: u32,
    /// The vertex buffer's title address (the first vertex, after the
    /// header of quantised positions).
    pub vertices: u64,
    pub vertex_count: u32,
    /// DXGI format of a vertex ([`QUANTISED`]: decoded first).
    pub vertex_format: u32,
    pub stride: u64,
}

impl Geometry {
    /// Triangles the build makes.
    pub(crate) fn triangles(&self) -> u32 {
        match self.indices {
            Indices::None => self.vertex_count / 3,
            _ => self.index_count / 3,
        }
    }
}

/// The component bytes of a vertex format the host may build from (DXGI
/// numbers), `None` for others.
pub(crate) fn component(format: u32) -> Option<u64> {
    match format {
        6 | QUANTISED => Some(4),
        10 | 34 | 13 | 37 | 11 | 35 => Some(2),
        24 | 28 | 31 | 49 | 51 => Some(1),
        _ => None,
    }
}

/// The bytes of one vertex of a format [`component`] takes.
pub(crate) fn vertex_bytes(format: u32) -> u64 {
    match format {
        6 => 12,
        QUANTISED | 10 | 13 | 11 => 8,
        34 | 37 | 35 | 24 | 28 | 31 => 4,
        _ => 2,
    }
}

/// The geometry description at `g`.
pub(crate) fn geometry(m: &dyn Memory, g: u64) -> Result<Geometry, Refusal> {
    let r = |at: u64| m.u32(at).ok_or(Refusal::Unreadable);
    let r64 = |at: u64| m.u64(at).ok_or(Refusal::Unreadable);
    if r(g)? != 0 {
        return Err(Refusal::Procedural);
    }
    let flags = r(g + 4)? & 3;
    let transform_at = r64(g + 8)?;
    let (index_format, vertex_format) = (r(g + 16)?, r(g + 20)?);
    let (index_count, vertex_count) = (r(g + 24)?, r(g + 28)?);
    let (ib, vb) = (r64(g + 32)?, r64(g + 40)?);
    let stride_word = r64(g + 48)?;
    let stride = stride_word & 0x7fff;
    let swap = stride_word & 0x8000 != 0;
    let comp = component(vertex_format).ok_or(Refusal::VertexFormat)?;
    if vertex_count > 0 && (stride % comp != 0 || vb % comp != 0) {
        return Err(Refusal::Alignment);
    }
    if vertex_format == QUANTISED && vertex_count > 0 {
        let mut head = [0u8; QUANTISED_HEADER as usize];
        if vb < QUANTISED_HEADER || !m.read(vb - QUANTISED_HEADER, &mut head) {
            return Err(Refusal::Header);
        }
    }
    let transform = if transform_at != 0 {
        let mut b = [0u8; 48];
        if !m.read(transform_at, &mut b) {
            return Err(Refusal::Unreadable);
        }
        Some(std::array::from_fn(|i| u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]])))
    } else {
        None
    };
    let (indices, index_count) = match index_format {
        0 => (Indices::None, 0),
        57 | 42 => {
            let wide = index_format == 42;
            if ib % if wide { 4 } else { 2 } != 0 {
                return Err(Refusal::Alignment);
            }
            (Indices::Plain { at: ib, wide }, index_count / 3 * 3)
        }
        PACKED_INDICES => {
            if ib % 4 != 0 {
                return Err(Refusal::Alignment);
            }
            let bytes = packed_len(m, ib).ok_or(Refusal::Header)?;
            (Indices::Packed { at: ib, bytes, swap }, index_count / 3 * 3)
        }
        _ => return Err(Refusal::IndexFormat),
    };
    Ok(Geometry { flags, transform, indices, index_count, vertices: vb, vertex_count, vertex_format, stride })
}

/// What one structure of a call asks for.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Level {
    /// A bottom level of these geometries.
    Bottom(Vec<Geometry>),
    /// A top level of `count` instances (64 bytes each) at a title address.
    Top { instances: u64, count: u32 },
}

/// One structure to build (a build's or a rehydrate's).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Build {
    /// Its title address, the name instances and views give it.
    pub dest: u64,
    /// D3D12 build flags (`PERFORM_UPDATE` included).
    pub flags: u32,
    pub level: Level,
    /// Where the title asks for its compacted size (8 bytes each).
    pub posts: Vec<u64>,
    /// The structure an update updates (0: none named; the destination's
    /// own when it is the same).
    pub source: u64,
}

impl Build {
    pub(crate) fn top(&self) -> bool {
        matches!(self.level, Level::Top { .. })
    }
}

/// The structure the 24-byte inputs at `inputs` ask for at `dest`.
pub(crate) fn build(m: &dyn Memory, dest: u64, inputs: u64) -> Result<Build, Refusal> {
    let h = header(m, inputs)?;
    let level = if h.top {
        Level::Top { instances: h.descs, count: h.count }
    } else {
        let mut geometries = Vec::with_capacity(h.count.min(MOST_GEOMETRIES) as usize);
        for i in 0..u64::from(h.count.min(MOST_GEOMETRIES)) {
            geometries.push(geometry(m, h.descs + i * 56)?);
        }
        Level::Bottom(geometries)
    };
    Ok(Build { dest, flags: h.flags, level, posts: Vec::new(), source: 0 })
}

/// The compacted-size asks of the 80-byte build description at `d` (others
/// are not answered: the second of the pair counts them).
pub(crate) fn post_asks(m: &dyn Memory, d: u64) -> (Vec<u64>, u32) {
    let (Some(n), Some(at)) = (m.u32(d + 0x30), m.u64(d + 0x38)) else { return (Vec::new(), 0) };
    let mut asks = Vec::new();
    let mut other = 0;
    for p in 0..u64::from(n.min(16)) {
        let (Some(dest), Some(kind)) = (m.u64(at + p * 16), m.u32(at + p * 16 + 8)) else { continue };
        if dest == 0 {
            continue;
        }
        if kind == COMPACTED_SIZE {
            asks.push(dest);
        } else {
            other += 1;
        }
    }
    (asks, other)
}

/// A call's structures: each description's build, or why it has none.
pub(crate) type Asked = Vec<(u64, Result<Build, Refusal>)>;

/// `BuildRaytracingAccelerationStructureBatched2X(list, count, descs)`'s
/// structures (80-byte descriptions), and the post-build asks of a type
/// not answered.
pub(crate) fn builds(m: &dyn Memory, count: u32, descs: u64) -> (Asked, u32) {
    let mut out = Vec::new();
    let mut other = 0;
    for i in 0..u64::from(count.min(MOST_DESCS)) {
        let d = descs + i * 80;
        let Some(dest) = m.u64(d).filter(|&a| a != 0) else { continue };
        let (posts, o) = post_asks(m, d);
        other += o;
        let source = m.u64(d + 0x20).unwrap_or(0);
        out.push((dest, build(m, dest, d + 8).map(|mut b| {
            b.posts = posts;
            b.source = source;
            b
        })));
    }
    (out, other)
}

/// `RehydrateRaytracingAccelerationStructureBatched2X(list, count, descs,
/// cpu)`'s structures (48-byte descriptions): full builds of their inputs.
pub(crate) fn rehydrates(m: &dyn Memory, count: u32, descs: u64) -> Asked {
    let mut out = Vec::new();
    for i in 0..u64::from(count.min(MOST_DESCS)) {
        let d = descs + i * 48;
        let Some(dest) = m.u64(d).filter(|&a| a != 0) else { continue };
        out.push((dest, build(m, dest, d + 8).map(|mut b| {
            b.flags &= !PERFORM_UPDATE;
            b
        })));
    }
    out
}

/// The bytes of a packed index buffer at `ib` the decode may read: its
/// header, block records, triangle dwords and the furthest index a block
/// record places (all records read). `None` if the header cannot be read.
pub(crate) fn packed_len(m: &dyn Memory, ib: u64) -> Option<u64> {
    let (d0, d1) = (m.u32(ib)?, m.u32(ib + 4)?);
    let blocks = u64::from(d0 & 0x1ffff);
    let mut records = vec![0u8; (blocks * 16) as usize];
    if records.is_empty() || m.read(ib + 12, &mut records) {
        Some(packed_indices_len(d0, d1, &records))
    } else {
        Some(packed_indices_len(d0, d1, &[]))
    }
}

/// [`packed_len`]'s arithmetic: header dwords `d0`, `d1` and the block
/// records (empty where none or unread: the furthest placement is then
/// the format's most).
pub(crate) fn packed_indices_len(d0: u32, d1: u32, records: &[u8]) -> u64 {
    let blocks = u64::from(d0 & 0x1ffff);
    let triangles = 12 + 16 * blocks;
    let indices = triangles + 4 * u64::from(d1);
    let mut furthest = 0u64;
    for r in records.chunks_exact(16) {
        let x = u32::from_le_bytes([r[0], r[1], r[2], r[3]]);
        let y = u32::from_le_bytes([r[4], r[5], r[6], r[7]]);
        furthest = furthest.max(u64::from(((x << 2) & 0x1_0000) | (y & 0xffff)));
    }
    if records.is_empty() {
        furthest = 0x1ffff;
    }
    indices + 2 * furthest + 256 + 4
}

/// A packed index buffer (`bytes`, from its header) as 16-bit indices,
/// `triangles` triangles: what the host's decode pass writes (the
/// reference its tests hold it to). A triangle past the buffer's triangle
/// dwords, or one reading past `bytes`, is 0 0 0.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn decode_packed(bytes: &[u8], triangles: u32, swap: bool) -> Vec<u16> {
    let word = |o: usize| bytes.get(o..o + 4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    let half = |o: usize| bytes.get(o..o + 2).map_or(0, |b| u16::from_le_bytes([b[0], b[1]]));
    let blocks = (word(0) & 0x1ffff) as usize;
    let words = word(4) as usize;
    let first = 12 + 16 * blocks;
    let at = first + 4 * words;
    let mut out = Vec::with_capacity(3 * triangles as usize);
    for t in 0..triangles as usize {
        if t >= words {
            out.extend([0, 0, 0]);
            continue;
        }
        let tri = word(first + 4 * t);
        let rec = 12 + 16 * (tri >> 21) as usize;
        let base = (((word(rec) >> 14) & 1) << 16 | (word(rec + 4) & 0xffff)) as usize;
        let (mut c0, c1, mut c2) = ((tri & 0x7f) as usize, ((tri >> 7) & 0x7f) as usize, ((tri >> 14) & 0x7f) as usize);
        if swap {
            std::mem::swap(&mut c0, &mut c2);
        }
        out.extend([half(at + 2 * (base + c0)), half(at + 2 * (base + c1)), half(at + 2 * (base + c2))]);
    }
    out
}

/// Quantised positions (vertex format 16) as three floats a vertex: what
/// the host's decode pass writes. `bytes` starts at the 32-byte header
/// before the vertex buffer.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn decode_quantised(bytes: &[u8], vertices: u32, stride: u64) -> Vec<[f32; 3]> {
    let word = |o: usize| bytes.get(o..o + 4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    let offset: [f32; 3] = std::array::from_fn(|i| f32::from_bits(word(4 * i)));
    let mode = word(12);
    let scale: [f32; 3] = std::array::from_fn(|i| f32::from_bits(word(16 + 4 * i)));
    (0..vertices as usize)
        .map(|v| {
            let at = QUANTISED_HEADER as usize + stride as usize * v;
            let (d0, d1) = (word(at), word(at + 4));
            let q = [d0 >> 8, ((d1 & 0xffff) << 8) | (d0 & 0xff), d1 >> 16];
            let p: [f32; 3] = std::array::from_fn(|i| (q[i] as f32).mul_add(scale[i], offset[i]));
            match mode {
                0 => [p[2], p[1], p[0]],
                1 => [p[1], p[2], p[0]],
                _ => p,
            }
        })
        .collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// Title memory of a test: pieces at addresses.
    #[derive(Default)]
    pub(crate) struct Fake(pub BTreeMap<u64, Vec<u8>>);

    impl Fake {
        pub(crate) fn put(&mut self, at: u64, bytes: &[u8]) {
            self.0.insert(at, bytes.to_vec());
        }
    }

    impl Memory for Fake {
        fn read(&self, at: u64, out: &mut [u8]) -> bool {
            let Some((&start, piece)) = self.0.range(..=at).next_back() else { return false };
            let from = (at - start) as usize;
            match piece.get(from..from + out.len()) {
                Some(b) => {
                    out.copy_from_slice(b);
                    true
                }
                None => false,
            }
        }
    }

    pub(crate) fn words(w: &[u32]) -> Vec<u8> {
        w.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    fn geometry_bytes(flags: u32, transform: u64, ifmt: u32, vfmt: u32, ic: u32, vc: u32, ib: u64, vb: u64, stride: u64) -> Vec<u8> {
        let mut g = Vec::new();
        g.extend(0u32.to_le_bytes());
        g.extend(flags.to_le_bytes());
        g.extend(transform.to_le_bytes());
        g.extend(ifmt.to_le_bytes());
        g.extend(vfmt.to_le_bytes());
        g.extend(ic.to_le_bytes());
        g.extend(vc.to_le_bytes());
        g.extend(ib.to_le_bytes());
        g.extend(vb.to_le_bytes());
        g.extend(stride.to_le_bytes());
        assert_eq!(g.len(), 56);
        g
    }

    fn inputs(kind: u32, flags: u32, count: u32, descs: u64) -> Vec<u8> {
        let mut i = Vec::new();
        for w in [kind, flags, count, 0] {
            i.extend(w.to_le_bytes());
        }
        i.extend(descs.to_le_bytes());
        i
    }

    /// A packed buffer: one block at index 0, triangles (0,1,2), (1,3,2),
    /// indices [10, 11, 12, 13].
    pub(crate) fn packed_example() -> Vec<u8> {
        let mut b = words(&[1, 2, 0]);
        b.extend(words(&[0, 0, 0, 0]));
        b.extend(words(&[2 << 14 | 1 << 7, 2 << 14 | 3 << 7 | 1]));
        for i in [10u16, 11, 12, 13] {
            b.extend(i.to_le_bytes());
        }
        b
    }

    #[test]
    fn a_bottom_level_build_reads_its_geometry_and_post_asks() {
        let mut m = Fake::default();
        let transform: Vec<u8> = words(&(0..12).map(|i| (i as f32).to_bits()).collect::<Vec<_>>());
        m.put(0x5000, &transform);
        m.put(0x6000, &geometry_bytes(1, 0x5000, 57, 6, 7, 4, 0x7000, 0x8000, 12));
        m.put(0x7000, &[0; 16]);
        m.put(0x8000, &[0; 48]);
        let mut d = Vec::new();
        d.extend(0x1_0000u64.to_le_bytes());
        d.extend(inputs(1, 0x2 | 0x40, 1, 0x6000));
        d.extend(0x1_0000u64.to_le_bytes());
        d.extend(0u64.to_le_bytes());
        d.extend(2u32.to_le_bytes());
        d.extend(0u32.to_le_bytes());
        d.extend(0x9000u64.to_le_bytes());
        d.resize(80, 0);
        m.put(0x4000, &d);
        let mut posts = Vec::new();
        posts.extend(0xa000u64.to_le_bytes());
        posts.extend(0u64.to_le_bytes());
        posts.extend(0xa100u64.to_le_bytes());
        posts.extend(3u64.to_le_bytes());
        m.put(0x9000, &posts);
        let (b, other) = builds(&m, 1, 0x4000);
        assert_eq!(other, 1, "the info of another type is counted, not answered");
        let (dest, b) = &b[0];
        assert_eq!(*dest, 0x1_0000);
        let b = b.as_ref().unwrap();
        assert_eq!(b.flags, 0x2, "the title's bits above D3D12's are dropped");
        assert_eq!(b.posts, vec![0xa000]);
        assert_eq!(b.source, 0x1_0000);
        let Level::Bottom(g) = &b.level else { panic!() };
        assert_eq!(g[0].flags, 1);
        assert_eq!(g[0].indices, Indices::Plain { at: 0x7000, wide: false });
        assert_eq!(g[0].index_count, 6, "whole triangles");
        assert_eq!(g[0].triangles(), 2);
        assert_eq!(g[0].transform.unwrap()[5], 5f32.to_bits());
    }

    #[test]
    fn refusals_name_what_the_host_does_not_take() {
        let mut m = Fake::default();
        m.put(0x100, &geometry_bytes(0, 0, 0, 99, 0, 3, 0, 0x8000, 12));
        assert_eq!(geometry(&m, 0x100), Err(Refusal::VertexFormat));
        m.put(0x200, &geometry_bytes(0, 0, 41, 6, 3, 3, 0x7000, 0x8000, 12));
        assert_eq!(geometry(&m, 0x200), Err(Refusal::IndexFormat));
        m.put(0x300, &geometry_bytes(0, 0, 0, 6, 0, 3, 0, 0x8002, 12));
        assert_eq!(geometry(&m, 0x300), Err(Refusal::Alignment));
        let mut procedural = geometry_bytes(0, 0, 0, 6, 0, 3, 0, 0x8000, 12);
        procedural[0] = 1;
        m.put(0x400, &procedural);
        assert_eq!(geometry(&m, 0x400), Err(Refusal::Procedural));
        // Quantised positions without a readable header before them.
        m.put(0x500, &geometry_bytes(0, 0, 0, QUANTISED, 0, 3, 0, 0x9_0000, 8));
        assert_eq!(geometry(&m, 0x500), Err(Refusal::Header));
        let mut layout = inputs(1, 0, 1, 0x100);
        layout[12] = 1;
        m.put(0x600, &layout);
        assert_eq!(header(&m, 0x600), Err(Refusal::Layout));
    }

    #[test]
    fn a_top_level_names_its_instances_and_a_rehydrate_never_updates() {
        let mut m = Fake::default();
        let mut d = Vec::new();
        d.extend(0x2_0000u64.to_le_bytes());
        d.extend(inputs(0, 0x21, 3, 0x7700));
        d.resize(48, 0);
        m.put(0x4000, &d);
        let r = rehydrates(&m, 1, 0x4000);
        let b = r[0].1.as_ref().unwrap();
        assert_eq!(b.flags, 0x1);
        assert_eq!(b.level, Level::Top { instances: 0x7700, count: 3 });
        assert!(b.top());
    }

    #[test]
    fn packed_indices_decode_by_block_and_corner() {
        let b = packed_example();
        assert_eq!(decode_packed(&b, 2, false), vec![10, 11, 12, 11, 13, 12]);
        assert_eq!(decode_packed(&b, 2, true), vec![12, 11, 10, 12, 13, 11]);
        // A triangle past the triangle dwords is 0 0 0.
        assert_eq!(decode_packed(&b, 3, false)[6..], [0, 0, 0]);
        let mut m = Fake::default();
        m.put(0x1000, &b);
        // 12 + 16 + 8 bytes before the indices, the furthest block at 0.
        assert_eq!(packed_len(&m, 0x1000), Some(12 + 16 + 8 + 256 + 4));
    }

    /// A second block placed past 2^16 indices: bit 14 of its record's
    /// first dword is bit 16 of its base.
    #[test]
    fn a_packed_block_reaches_past_65536_indices() {
        let mut b = words(&[2, 1, 0]);
        b.extend(words(&[0, 0, 0, 0]));
        b.extend(words(&[1 << 14, 2, 0, 0]));
        b.extend(words(&[1 << 21 | 2 << 14 | 1 << 7]));
        let at = b.len();
        b.resize(at + 2 * (0x1_0002 + 3), 0);
        for (k, v) in [7u16, 8, 9].iter().enumerate() {
            let o = at + 2 * (0x1_0002 + k);
            b[o..o + 2].copy_from_slice(&v.to_le_bytes());
        }
        assert_eq!(decode_packed(&b, 1, false), vec![7, 8, 9]);
        assert_eq!(packed_indices_len(2, 1, &b[12..44]), 12 + 32 + 4 + 2 * 0x1_0002 + 256 + 4);
    }

    #[test]
    fn packed_length_scans_every_block_record() {
        let blocks = 5000u32;
        let mut records = Vec::new();
        for i in 0..blocks {
            records.extend(words(&[0, if i == 4500 { 0xffff } else { 0 }, 0, 0]));
        }
        assert_eq!(packed_indices_len(blocks, 10000, &records), 12 + 16 * 5000 + 4 * 10000 + 2 * 0xffff + 256 + 4);
        assert_eq!(packed_indices_len(1, 0, &[]), 12 + 16 + 2 * 0x1ffff + 256 + 4, "unread records: the most");
    }

    /// A quantised header and two vertices: offset (1, 2, 3), scale
    /// (0.5, 0.25, 2), in each of the three modes.
    pub(crate) fn quantised_example(mode: u32) -> Vec<u8> {
        let mut b = words(&[1f32.to_bits(), 2f32.to_bits(), 3f32.to_bits(), mode, 0.5f32.to_bits(), 0.25f32.to_bits(), 2f32.to_bits(), 0]);
        // (a, b, c) = (4, 8, 1): d0 = a << 8 | b & 0xff, d1 = c << 16 | b >> 8.
        b.extend(words(&[4 << 8 | 8, 1 << 16, 0xdead]));
        // (a, b, c) = (0x10000, 0x1234, 3).
        b.extend(words(&[0x10000 << 8 | 0x34, 3 << 16 | 0x12, 0xbeef]));
        b
    }

    #[test]
    fn quantised_positions_decode_with_their_mode() {
        let p = decode_quantised(&quantised_example(2), 2, 12);
        assert_eq!(p[0], [3.0, 4.0, 5.0]);
        assert_eq!(p[1], [0x10000 as f32 * 0.5 + 1.0, 0x1234 as f32 * 0.25 + 2.0, 9.0]);
        assert_eq!(decode_quantised(&quantised_example(0), 1, 12)[0], [5.0, 4.0, 3.0]);
        assert_eq!(decode_quantised(&quantised_example(1), 1, 12)[0], [4.0, 5.0, 3.0]);
    }
}
