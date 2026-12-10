//! Root signatures without a host `d3d12.dll`: descriptions read from the
//! title's memory (versions 1.0, 1.1 and 1.2), written as `RTS0` in a
//! hashed DXBC container, and read back into descriptions for the
//! deserializers. The layout is the public one (DirectX-Headers, vkd3d).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;

use crate::object::{
    self, E_INVALIDARG, E_POINTER, HRESULT, IUNKNOWN, Iid, Object, ROOT_SIGNATURE, S_OK, Table,
    This, guid,
};

const TABLE: u32 = 0;
const CONSTANTS: u32 = 1;

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Range {
    pub kind: u32,
    pub count: u32,
    pub base: u32,
    pub space: u32,
    pub flags: u32,
    pub offset: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Body {
    Table(Vec<Range>),
    Constants { register: u32, space: u32, values: u32 },
    Descriptor { register: u32, space: u32, flags: u32 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Parameter {
    pub kind: u32,
    pub visibility: u32,
    pub body: Body,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Sampler {
    /// Filter, three address modes, LOD bias (bits), anisotropy,
    /// comparison, border colour, min and max LOD (bits), register, space,
    /// visibility.
    pub words: [u32; 13],
    pub flags: u32,
}

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Signature {
    pub parameters: Vec<Parameter>,
    pub samplers: Vec<Sampler>,
    pub flags: u32,
}

unsafe fn u32_at(p: usize) -> u32 {
    // SAFETY: the caller's structure.
    unsafe { (p as *const u32).read_unaligned() }
}
unsafe fn ptr_at(p: usize) -> usize {
    // SAFETY: as above.
    unsafe { (p as *const usize).read_unaligned() }
}

impl Signature {
    /// Reads a `D3D12_ROOT_SIGNATURE_DESC` (or `DESC1`/`DESC2`) at `desc`.
    ///
    /// # Safety
    /// `desc` is a description of `version` (1, 2 or 3) in our memory.
    pub unsafe fn read(desc: usize, version: u32) -> Result<Signature, String> {
        if !(1..=3).contains(&version) {
            return Err(format!("root signature version {version}"));
        }
        // SAFETY: the caller's description, as laid out on PC.
        unsafe {
            let (np, params, ns, samplers, flags) =
                (u32_at(desc), ptr_at(desc + 8), u32_at(desc + 16), ptr_at(desc + 24), u32_at(desc + 32));
            if (np > 0 && params == 0) || (ns > 0 && samplers == 0) || np > 64 || ns > 2048 {
                return Err("bad parameter or sampler array".into());
            }
            let mut sig = Signature { flags, ..Default::default() };
            for i in 0..np as usize {
                let p = params + 32 * i;
                let kind = u32_at(p);
                let body = match kind {
                    TABLE => {
                        let (n, ranges) = (u32_at(p + 8), ptr_at(p + 16));
                        if n > 0 && ranges == 0 {
                            return Err("table without ranges".into());
                        }
                        let stride = if version == 1 { 20 } else { 24 };
                        Body::Table(
                            (0..n as usize)
                                .map(|k| {
                                    let r = ranges + stride * k;
                                    let w = |j: usize| u32_at(r + 4 * j);
                                    if version == 1 {
                                        Range { kind: w(0), count: w(1), base: w(2), space: w(3), flags: 0, offset: w(4) }
                                    } else {
                                        Range { kind: w(0), count: w(1), base: w(2), space: w(3), flags: w(4), offset: w(5) }
                                    }
                                })
                                .collect(),
                        )
                    }
                    CONSTANTS => Body::Constants { register: u32_at(p + 8), space: u32_at(p + 12), values: u32_at(p + 16) },
                    2..=4 => Body::Descriptor {
                        register: u32_at(p + 8),
                        space: u32_at(p + 12),
                        flags: if version == 1 { 0 } else { u32_at(p + 16) },
                    },
                    k => return Err(format!("root parameter type {k}")),
                };
                sig.parameters.push(Parameter { kind, visibility: u32_at(p + 24), body });
            }
            let stride = if version == 3 { 56 } else { 52 };
            for i in 0..ns as usize {
                let s = samplers + stride * i;
                let mut words = [0; 13];
                for (j, w) in words.iter_mut().enumerate() {
                    *w = u32_at(s + 4 * j);
                }
                sig.samplers.push(Sampler { words, flags: if version == 3 { u32_at(s + 52) } else { 0 } });
            }
            Ok(sig)
        }
    }

    /// The `RTS0` part at `version`.
    pub fn rts0(&self, version: u32) -> Vec<u8> {
        let mut out: Vec<u32> = vec![version, self.parameters.len() as u32, 24, self.samplers.len() as u32, 0, self.flags];
        let headers = out.len();
        out.resize(headers + 3 * self.parameters.len(), 0);
        for (i, p) in self.parameters.iter().enumerate() {
            let at = (out.len() * 4) as u32;
            out[headers + 3 * i..headers + 3 * i + 3].copy_from_slice(&[p.kind, p.visibility, at]);
            match &p.body {
                Body::Table(ranges) => {
                    out.extend([ranges.len() as u32, at + 8]);
                    for r in ranges {
                        if version == 1 {
                            out.extend([r.kind, r.count, r.base, r.space, r.offset]);
                        } else {
                            out.extend([r.kind, r.count, r.base, r.space, r.flags, r.offset]);
                        }
                    }
                }
                Body::Constants { register, space, values } => out.extend([*register, *space, *values]),
                Body::Descriptor { register, space, flags } => {
                    out.extend([*register, *space]);
                    if version > 1 {
                        out.push(*flags);
                    }
                }
            }
        }
        out[4] = (out.len() * 4) as u32;
        for s in &self.samplers {
            out.extend(s.words);
            if version == 3 {
                out.push(s.flags);
            }
        }
        out.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    /// Reads an `RTS0` part (or a container holding one).
    pub fn parse(blob: &[u8]) -> Result<(Signature, u32), String> {
        let r = crate::root::rts0(blob).ok_or("no RTS0 part")?;
        let w = |at: usize| -> Result<u32, String> {
            r.get(at..at + 4).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]])).ok_or_else(|| format!("RTS0 short at {at}"))
        };
        let version = w(0)?;
        if !(1..=3).contains(&version) {
            return Err(format!("RTS0 version {version}"));
        }
        let (np, po, ns, so) = (w(4)? as usize, w(8)? as usize, w(12)? as usize, w(16)? as usize);
        if np > 64 || ns > 2048 {
            return Err("RTS0 counts".into());
        }
        let mut sig = Signature { flags: w(20)?, ..Default::default() };
        for i in 0..np {
            let h = po + 12 * i;
            let (kind, visibility, at) = (w(h)?, w(h + 4)?, w(h + 8)? as usize);
            let body = match kind {
                TABLE => {
                    let (n, ro) = (w(at)? as usize, w(at + 4)? as usize);
                    if n > 4096 {
                        return Err("RTS0 ranges".into());
                    }
                    let stride = if version == 1 { 20 } else { 24 };
                    let mut ranges = Vec::with_capacity(n);
                    for k in 0..n {
                        let b = ro + stride * k;
                        ranges.push(if version == 1 {
                            Range { kind: w(b)?, count: w(b + 4)?, base: w(b + 8)?, space: w(b + 12)?, flags: 0, offset: w(b + 16)? }
                        } else {
                            Range { kind: w(b)?, count: w(b + 4)?, base: w(b + 8)?, space: w(b + 12)?, flags: w(b + 16)?, offset: w(b + 20)? }
                        });
                    }
                    Body::Table(ranges)
                }
                CONSTANTS => Body::Constants { register: w(at)?, space: w(at + 4)?, values: w(at + 8)? },
                2..=4 => Body::Descriptor { register: w(at)?, space: w(at + 4)?, flags: if version == 1 { 0 } else { w(at + 8)? } },
                k => return Err(format!("RTS0 parameter type {k}")),
            };
            sig.parameters.push(Parameter { kind, visibility, body });
        }
        let stride = if version == 3 { 56 } else { 52 };
        for i in 0..ns {
            let s = so + stride * i;
            let mut words = [0; 13];
            for (j, x) in words.iter_mut().enumerate() {
                *x = w(s + 4 * j)?;
            }
            sig.samplers.push(Sampler { words, flags: if version == 3 { w(s + 52)? } else { 0 } });
        }
        Ok((sig, version))
    }

    /// The description at `version`, laid out as on PC in one allocation:
    /// a `D3D12_VERSIONED_ROOT_SIGNATURE_DESC` at its start.
    pub fn layout(&self, version: u32) -> Box<[u64]> {
        let range_size = if version == 1 { 20 } else { 24 };
        let sampler_size = if version == 3 { 56 } else { 52 };
        let ranges: usize = self.parameters.iter().map(|p| if let Body::Table(r) = &p.body { r.len() } else { 0 }).sum();
        let params_at = 48;
        let ranges_at = params_at + 32 * self.parameters.len();
        let samplers_at = (ranges_at + range_size * ranges).next_multiple_of(8);
        let size = samplers_at + sampler_size * self.samplers.len();
        let mut arena = vec![0u64; size.div_ceil(8)].into_boxed_slice();
        let base = arena.as_mut_ptr() as usize;
        let put = |at: usize, v: u32| unsafe { ((base + at) as *mut u32).write_unaligned(v) };
        let put_ptr = |at: usize, v: usize| unsafe { ((base + at) as *mut usize).write_unaligned(v) };
        put(0, version);
        put(8, self.parameters.len() as u32);
        put_ptr(16, if self.parameters.is_empty() { 0 } else { base + params_at });
        put(24, self.samplers.len() as u32);
        put_ptr(32, if self.samplers.is_empty() { 0 } else { base + samplers_at });
        put(40, self.flags);
        let mut next_range = ranges_at;
        for (i, p) in self.parameters.iter().enumerate() {
            let at = params_at + 32 * i;
            put(at, p.kind);
            put(at + 24, p.visibility);
            match &p.body {
                Body::Table(rs) => {
                    put(at + 8, rs.len() as u32);
                    put_ptr(at + 16, if rs.is_empty() { 0 } else { base + next_range });
                    for r in rs {
                        let words: &[u32] = if version == 1 {
                            &[r.kind, r.count, r.base, r.space, r.offset]
                        } else {
                            &[r.kind, r.count, r.base, r.space, r.flags, r.offset]
                        };
                        for (j, w) in words.iter().enumerate() {
                            put(next_range + 4 * j, *w);
                        }
                        next_range += range_size;
                    }
                }
                Body::Constants { register, space, values } => {
                    put(at + 8, *register);
                    put(at + 12, *space);
                    put(at + 16, *values);
                }
                Body::Descriptor { register, space, flags } => {
                    put(at + 8, *register);
                    put(at + 12, *space);
                    if version > 1 {
                        put(at + 16, *flags);
                    }
                }
            }
        }
        for (i, s) in self.samplers.iter().enumerate() {
            let at = samplers_at + sampler_size * i;
            for (j, w) in s.words.iter().enumerate() {
                put(at + 4 * j, *w);
            }
            if version == 3 {
                put(at + 52, s.flags);
            }
        }
        arena
    }
}

/// The container a serializer hands out.
pub fn container(sig: &Signature, version: u32) -> Vec<u8> {
    xl_shader::dxbc_container(&[(b"RTS0", &sig.rts0(version))])
}

// ---- ID3DBlob ----

const BLOB_IIDS: [Iid; 1] = [guid(0x8ba5fb08, 0x5195, 0x40e2, [0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02])];

#[repr(C)]
struct Blob {
    object: Object,
    data: Vec<u8>,
}

extern "win64" fn blob_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &BLOB_IIDS).then_some(this);
    object::answer(ROOT_SIGNATURE, iid, found, out)
}
extern "win64" fn blob_release(this: This) -> u32 {
    object::release_boxed::<Blob>(this)
}
extern "win64" fn blob_pointer(this: This) -> *const u8 {
    // SAFETY: one of our blobs.
    unsafe { &*(this as *const Blob) }.data.as_ptr()
}
extern "win64" fn blob_size(this: This) -> usize {
    // SAFETY: as above.
    unsafe { &*(this as *const Blob) }.data.len()
}

static BLOB_FUNCTIONS: Table<5> = Table([
    blob_query as *const (),
    object::add_ref as *const (),
    blob_release as *const (),
    blob_pointer as *const (),
    blob_size as *const (),
]);

/// A new `ID3DBlob` holding `data`, with one reference.
pub fn blob(data: Vec<u8>) -> *mut c_void {
    let mut out = std::ptr::null();
    object::hand_out(ROOT_SIGNATURE, Box::new(Blob { object: Object::new(&BLOB_FUNCTIONS), data }), &IUNKNOWN, &[], &mut out);
    out.cast_mut().cast()
}

fn hand_back(result: Result<Vec<u8>, String>, out: *mut *mut c_void, error: *mut *mut c_void) -> HRESULT {
    // SAFETY: the title's optional out pointers.
    unsafe {
        if let Some(e) = error.as_mut() {
            *e = std::ptr::null_mut();
        }
        match result {
            Ok(data) => {
                let Some(o) = out.as_mut() else { return E_POINTER };
                *o = blob(data);
                S_OK
            }
            Err(text) => {
                tracing::warn!(%text, "root signature not serialized");
                if let Some(e) = error.as_mut() {
                    *e = blob(text.into_bytes().into_iter().chain([0]).collect());
                }
                E_INVALIDARG
            }
        }
    }
}

/// `D3D12SerializeRootSignature` on a 1.0 description.
pub fn serialize(desc: usize, out: *mut *mut c_void, error: *mut *mut c_void) -> HRESULT {
    // SAFETY: the title's description.
    hand_back(unsafe { Signature::read(desc, 1) }.map(|s| container(&s, 1)), out, error)
}

/// `D3D12SerializeVersionedRootSignature`.
pub fn serialize_versioned(versioned: usize, out: *mut *mut c_void, error: *mut *mut c_void) -> HRESULT {
    // SAFETY: the title's description: its version, then the description.
    let version = unsafe { u32_at(versioned) };
    hand_back(unsafe { Signature::read(versioned + 8, version) }.map(|s| container(&s, version)), out, error)
}

// ---- Deserializers ----

const DESERIALIZER_IID: Iid = guid(0x34ab647b, 0x3cc8, 0x46ac, [0x84, 0x1b, 0xc0, 0x96, 0x56, 0x45, 0xc0, 0x46]);
const VERSIONED_IID: Iid = guid(0x7f91ce67, 0x090c, 0x4bb7, [0xb7, 0x8e, 0xed, 0x8f, 0xf2, 0xe3, 0x1d, 0xa0]);

#[repr(C)]
struct Deserializer {
    object: Object,
    signature: Signature,
    version: u32,
    /// Descriptions handed out, by version; they live as long as this.
    layouts: std::sync::Mutex<[Option<Box<[u64]>>; 4]>,
}

impl Deserializer {
    fn at(&self, version: u32) -> usize {
        let mut l = self.layouts.lock().unwrap();
        l[version as usize].get_or_insert_with(|| self.signature.layout(version)).as_ptr() as usize
    }
}

extern "win64" fn de_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &[DESERIALIZER_IID, VERSIONED_IID]).then_some(this);
    object::answer(ROOT_SIGNATURE, iid, found, out)
}
extern "win64" fn de_release(this: This) -> u32 {
    object::release_boxed::<Deserializer>(this)
}
/// `ID3D12RootSignatureDeserializer::GetRootSignatureDesc`: 1.0.
extern "win64" fn de_desc(this: This) -> usize {
    // SAFETY: one of our deserializers.
    unsafe { &*(this as *const Deserializer) }.at(1) + 8
}
/// `ID3D12VersionedRootSignatureDeserializer::GetRootSignatureDescAtVersion`.
extern "win64" fn de_at_version(this: This, version: u32, out: *mut usize) -> HRESULT {
    if !(1..=3).contains(&version) {
        return E_INVALIDARG;
    }
    let Some(out) = (unsafe { out.as_mut() }) else { return E_POINTER };
    // SAFETY: one of our deserializers.
    *out = unsafe { &*(this as *const Deserializer) }.at(version);
    S_OK
}
/// `GetUnconvertedRootSignatureDesc`.
extern "win64" fn de_unconverted(this: This) -> usize {
    // SAFETY: as above.
    let d = unsafe { &*(this as *const Deserializer) };
    d.at(d.version)
}

static DE_FUNCTIONS: Table<4> = Table([de_query as *const (), object::add_ref as *const (), de_release as *const (), de_desc as *const ()]);
static VERSIONED_FUNCTIONS: Table<5> = Table([
    de_query as *const (),
    object::add_ref as *const (),
    de_release as *const (),
    de_at_version as *const (),
    de_unconverted as *const (),
]);

/// `D3D12CreateRootSignatureDeserializer` and its versioned form.
pub fn create_deserializer(blob: *const u8, size: usize, iid: *const Iid, out: *mut *mut c_void, versioned: bool) -> HRESULT {
    if blob.is_null() || size == 0 || iid.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title's blob of `size` bytes.
    let bytes = unsafe { std::slice::from_raw_parts(blob, size) };
    let Ok((signature, version)) = Signature::parse(bytes) else {
        return E_INVALIDARG;
    };
    let object = if versioned { Object::new(&VERSIONED_FUNCTIONS) } else { Object::new(&DE_FUNCTIONS) };
    let d = Box::new(Deserializer { object, signature, version, layouts: Default::default() });
    let known = if versioned { VERSIONED_IID } else { DESERIALIZER_IID };
    object::hand_out(ROOT_SIGNATURE, d, iid, &[known], out.cast())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Signature {
        Signature {
            parameters: vec![
                Parameter {
                    kind: TABLE,
                    visibility: 0,
                    body: Body::Table(vec![
                        Range { kind: 0, count: 4, base: 1, space: 2, flags: 8, offset: 0 },
                        Range { kind: 1, count: u32::MAX, base: 0, space: 3, flags: 1, offset: 4 },
                    ]),
                },
                Parameter { kind: CONSTANTS, visibility: 5, body: Body::Constants { register: 7, space: 0, values: 16 } },
                Parameter { kind: 2, visibility: 0, body: Body::Descriptor { register: 1, space: 1, flags: 4 } },
            ],
            samplers: vec![Sampler { words: [0x15, 1, 1, 1, 0, 16, 2, 0, 0, 0x7f7f_ffff, 3, 0, 0], flags: 1 }],
            flags: 0x41,
        }
    }

    #[test]
    fn layouts_read_back_and_rts0_round_trips_at_every_version() {
        for version in 1..=3 {
            let mut want = sample();
            if version == 1 {
                for p in &mut want.parameters {
                    match &mut p.body {
                        Body::Table(r) => r.iter_mut().for_each(|r| r.flags = 0),
                        Body::Descriptor { flags, .. } => *flags = 0,
                        _ => {}
                    }
                }
            }
            if version < 3 {
                want.samplers[0].flags = 0;
            }
            let mem = want.layout(version);
            let read = unsafe { Signature::read(mem.as_ptr() as usize + 8, version) }.unwrap();
            assert_eq!(read, want, "layout v{version}");
            let c = container(&want, version);
            assert!(c.starts_with(b"DXBC"));
            let (back, v) = Signature::parse(&c).unwrap();
            assert_eq!((back, v), (want.clone(), version), "RTS0 v{version}");
        }
    }

    /// Byte layout of a 1.0 RTS0 with one constant parameter, as D3D12 writes it.
    #[test]
    fn rts0_header_and_constants_match_the_public_layout() {
        let s = Signature {
            parameters: vec![Parameter { kind: CONSTANTS, visibility: 0, body: Body::Constants { register: 0, space: 0, values: 4 } }],
            samplers: vec![],
            flags: 1,
        };
        let words: Vec<u32> = s.rts0(1).chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(words, [1, 1, 24, 0, 48, 1, 1, 0, 36, 0, 0, 4]);
    }

    #[test]
    fn serializing_hands_out_a_blob_and_deserializers_read_it() {
        let mem = sample().layout(2);
        let mut out = std::ptr::null_mut();
        let mut err = std::ptr::null_mut();
        assert_eq!(serialize_versioned(mem.as_ptr() as usize, &mut out, &mut err), S_OK);
        assert!(err.is_null() && !out.is_null());
        let (p, n) = (blob_pointer(out as This), blob_size(out as This));
        let mut de = std::ptr::null_mut();
        assert_eq!(create_deserializer(p, n, &VERSIONED_IID, &mut de, true), S_OK);
        let mut desc = 0usize;
        assert_eq!(de_at_version(de as This, 2, &mut desc), S_OK);
        let read = unsafe { Signature::read(desc + 8, 2) }.unwrap();
        let mut want = sample();
        want.samplers[0].flags = 0;
        assert_eq!(read, want);
        assert_eq!(de_unconverted(de as This), desc);
        de_release(de as This);
        blob_release(out as This);
    }
}
