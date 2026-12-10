//! Media Foundation without media: `MFStartup` works, attribute stores and
//! media types are real `IMFAttributes` / `IMFMediaType` objects (titles
//! fill them in before they ask for a source), and the source resolver has
//! no handlers: a URL with a scheme fails with `MF_E_UNSUPPORTED_SCHEME`, a
//! file or byte stream with `MF_E_UNSUPPORTED_BYTESTREAM_TYPE`, which a title
//! takes as "this video cannot be played" and skips it.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};

const S_OK: u32 = 0;
const S_FALSE: u32 = 1;
const E_NOTIMPL: u32 = 0x8000_4001;
const E_NOINTERFACE: u32 = 0x8000_4002;
const E_POINTER: u32 = 0x8000_4003;
const E_INVALIDARG: u32 = 0x8007_0057;
const E_OUTOFMEMORY: u32 = 0x8007_000E;
const E_NOT_SUFFICIENT_BUFFER: u32 = 0x8007_007A;
pub const MF_E_UNSUPPORTED_SCHEME: u32 = 0xC00D_36C3;
pub const MF_E_UNSUPPORTED_BYTESTREAM_TYPE: u32 = 0xC00D_36C4;
const MF_E_ATTRIBUTENOTFOUND: u32 = 0xC00D_36E6;
const MF_E_INVALIDTYPE: u32 = 0xC00D_36BD;
const MF_E_INVALIDINDEX: u32 = 0xC00D_36BF;

type Guid = [u8; 16];

const fn guid(a: u32, b: u16, c: u16, d: [u8; 8]) -> Guid {
    let (a, b, c) = (a.to_le_bytes(), b.to_le_bytes(), c.to_le_bytes());
    [a[0], a[1], a[2], a[3], b[0], b[1], c[0], c[1], d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]
}

const IID_IUNKNOWN: Guid = guid(0, 0, 0, [0xC0, 0, 0, 0, 0, 0, 0, 0x46]);
const IID_IMFATTRIBUTES: Guid = guid(0x2cd2_d921, 0xc447, 0x44a7, [0xa1, 0x3c, 0x4a, 0xda, 0xbf, 0xc2, 0x47, 0xe3]);
const IID_IMFMEDIATYPE: Guid = guid(0x44ae_0fa8, 0xea31, 0x4109, [0x8d, 0x2e, 0x4c, 0xae, 0x49, 0x97, 0xc5, 0x55]);
const IID_IMFSOURCERESOLVER: Guid = guid(0xFBE5_A32D, 0xA497, 0x4B61, [0xBB, 0x85, 0x97, 0xB1, 0xA8, 0x48, 0xA6, 0xE3]);
const MF_MT_MAJOR_TYPE: Guid = guid(0x48eb_a18e, 0xf8c9, 0x4687, [0xbf, 0x11, 0x0a, 0x74, 0xc9, 0xf9, 0x6a, 0x8f]);
const MF_MT_ALL_SAMPLES_INDEPENDENT: Guid = guid(0xc917_3739, 0x5e56, 0x461c, [0xb7, 0x13, 0x46, 0xfb, 0x99, 0x5c, 0xb9, 0x5f]);

// PROPVARIANT / MF_ATTRIBUTE_TYPE tags.
const VT_UNKNOWN: u16 = 13;
const VT_R8: u16 = 5;
const VT_UI4: u16 = 19;
const VT_UI8: u16 = 21;
const VT_LPWSTR: u16 = 31;
const VT_CLSID: u16 = 72;
const VT_BLOB_UI1: u16 = 0x1011;

#[derive(Clone, PartialEq)]
enum Val {
    U32(u32),
    U64(u64),
    F64(f64),
    Guid(Guid),
    Str(Vec<u16>),
    Blob(Vec<u8>),
    Unk(usize),
}

impl Val {
    fn vt(&self) -> u16 {
        match self {
            Val::U32(_) => VT_UI4,
            Val::U64(_) => VT_UI8,
            Val::F64(_) => VT_R8,
            Val::Guid(_) => VT_CLSID,
            Val::Str(_) => VT_LPWSTR,
            Val::Blob(_) => VT_BLOB_UI1,
            Val::Unk(_) => VT_UNKNOWN,
        }
    }
}

fn addref(p: usize) {
    // SAFETY: a COM object: its vtable's second entry is AddRef.
    unsafe {
        let vt = *(p as *const *const usize);
        let f: extern "win64" fn(usize) -> u32 = std::mem::transmute(*vt.add(1));
        f(p);
    }
}

/// An attribute store (and, with `media`, a media type).
#[repr(C)]
struct Attrs {
    vtbl: *const usize,
    refs: AtomicU32,
    media: bool,
    items: Mutex<Vec<(Guid, Val)>>,
}

impl Drop for Attrs {
    fn drop(&mut self) {
        for (_, v) in self.items.get_mut().unwrap_or_else(|e| e.into_inner()).drain(..) {
            if let Val::Unk(p) = v {
                xl_nt::k32::com::release(p);
            }
        }
    }
}

unsafe fn rguid(g: *const u8) -> Guid {
    // SAFETY: the caller's GUID.
    unsafe { std::ptr::read_unaligned(g as *const Guid) }
}

unsafe fn me<'a>(this: *mut Attrs) -> &'a Attrs {
    // SAFETY: our object.
    unsafe { &*this }
}

fn find(this: &Attrs, key: &Guid) -> Option<Val> {
    this.items.lock().unwrap().iter().find(|(k, _)| k == key).map(|(_, v)| v.clone())
}

fn set(this: &Attrs, key: Guid, v: Val) -> u32 {
    let mut items = this.items.lock().unwrap();
    if let Val::Unk(p) = v {
        addref(p);
    }
    let old = match items.iter_mut().find(|(k, _)| *k == key) {
        Some(slot) => Some(std::mem::replace(&mut slot.1, v)),
        None => {
            items.push((key, v));
            None
        }
    };
    drop(items);
    if let Some(Val::Unk(p)) = old {
        xl_nt::k32::com::release(p);
    }
    S_OK
}

/// Reads `key`, converted by `f`, into `*out`.
unsafe fn get<T>(this: *mut Attrs, key: *const u8, out: *mut T, f: impl FnOnce(Val) -> Option<T>) -> u32 {
    if key.is_null() || out.is_null() {
        return E_POINTER;
    }
    // SAFETY: our object; the caller's key.
    match unsafe { find(me(this), &rguid(key)) } {
        None => MF_E_ATTRIBUTENOTFOUND,
        Some(v) => match f(v) {
            // SAFETY: the caller's out parameter.
            Some(x) => unsafe {
                out.write_unaligned(x);
                S_OK
            },
            None => MF_E_INVALIDTYPE,
        },
    }
}

fn cotask(bytes: &[u8]) -> *mut u8 {
    // SAFETY: a fresh block (CoTaskMemAlloc is libc malloc here).
    unsafe {
        let p = libc::malloc(bytes.len().max(1)) as *mut u8;
        if !p.is_null() {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
        }
        p
    }
}

fn wide_bytes(w: &[u16]) -> Vec<u8> {
    w.iter().chain(std::iter::once(&0)).flat_map(|c| c.to_le_bytes()).collect()
}

/// Writes `v` into a PROPVARIANT (24 bytes); memory from CoTaskMemAlloc.
unsafe fn to_propvariant(v: &Val, pv: *mut u8) {
    // SAFETY: the caller's PROPVARIANT.
    unsafe {
        std::ptr::write_bytes(pv, 0, 24);
        (pv as *mut u16).write_unaligned(v.vt());
        let d = pv.add(8);
        match v {
            Val::U32(x) => (d as *mut u32).write_unaligned(*x),
            Val::U64(x) => (d as *mut u64).write_unaligned(*x),
            Val::F64(x) => (d as *mut f64).write_unaligned(*x),
            Val::Guid(g) => (d as *mut *mut u8).write_unaligned(cotask(g)),
            Val::Str(s) => (d as *mut *mut u8).write_unaligned(cotask(&wide_bytes(s))),
            Val::Blob(b) => {
                (d as *mut u32).write_unaligned(b.len() as u32);
                (pv.add(16) as *mut *mut u8).write_unaligned(cotask(b));
            }
            Val::Unk(p) => {
                addref(*p);
                (d as *mut usize).write_unaligned(*p);
            }
        }
    }
}

unsafe fn from_propvariant(pv: *const u8) -> Option<Val> {
    // SAFETY: the caller's PROPVARIANT.
    unsafe {
        let d = pv.add(8);
        Some(match (pv as *const u16).read_unaligned() {
            VT_UI4 => Val::U32((d as *const u32).read_unaligned()),
            VT_UI8 => Val::U64((d as *const u64).read_unaligned()),
            VT_R8 => Val::F64((d as *const f64).read_unaligned()),
            VT_CLSID => Val::Guid(rguid((d as *const *const u8).read_unaligned())),
            VT_LPWSTR => {
                let p = (d as *const *const u16).read_unaligned();
                Val::Str(std::slice::from_raw_parts(p, xl_nt::k32::wlen(p)).to_vec())
            }
            VT_BLOB_UI1 => {
                let n = (d as *const u32).read_unaligned() as usize;
                let p = (pv.add(16) as *const *const u8).read_unaligned();
                Val::Blob(if n == 0 { Vec::new() } else { std::slice::from_raw_parts(p, n).to_vec() })
            }
            VT_UNKNOWN => Val::Unk((d as *const usize).read_unaligned()),
            _ => return None,
        })
    }
}

/// Frees what `to_propvariant` allocated.
unsafe fn clear_propvariant(pv: *mut u8) {
    // SAFETY: a PROPVARIANT we filled.
    unsafe {
        let d = pv.add(8);
        match (pv as *const u16).read_unaligned() {
            VT_CLSID | VT_LPWSTR => libc::free((d as *const *mut libc::c_void).read_unaligned()),
            VT_BLOB_UI1 => libc::free((pv.add(16) as *const *mut libc::c_void).read_unaligned()),
            VT_UNKNOWN => {
                xl_nt::k32::com::release((d as *const usize).read_unaligned());
            }
            _ => {}
        }
        std::ptr::write_bytes(pv, 0, 24);
    }
}

// IUnknown.

extern "win64" fn qi(this: *mut Attrs, iid: *const u8, out: *mut usize) -> u32 {
    if out.is_null() || iid.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller's IID and out parameter; our object.
    unsafe {
        let id = rguid(iid);
        if id == IID_IUNKNOWN || id == IID_IMFATTRIBUTES || (id == IID_IMFMEDIATYPE && me(this).media) {
            me(this).refs.fetch_add(1, Ordering::AcqRel);
            *out = this as usize;
            S_OK
        } else {
            *out = 0;
            E_NOINTERFACE
        }
    }
}

extern "win64" fn add_ref(this: *mut Attrs) -> u32 {
    // SAFETY: our object.
    unsafe { me(this).refs.fetch_add(1, Ordering::AcqRel) + 1 }
}

extern "win64" fn release(this: *mut Attrs) -> u32 {
    // SAFETY: our object; freed at zero.
    unsafe {
        let n = me(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if n == 0 {
            drop(Box::from_raw(this));
        }
        n
    }
}

// IMFAttributes.

unsafe extern "win64" fn get_item(this: *mut Attrs, key: *const u8, pv: *mut u8) -> u32 {
    // SAFETY: our object; the caller's key.
    let Some(v) = (unsafe { find(me(this), &rguid(key)) }) else { return MF_E_ATTRIBUTENOTFOUND };
    if !pv.is_null() {
        // SAFETY: the caller's PROPVARIANT.
        unsafe { to_propvariant(&v, pv) };
    }
    S_OK
}

unsafe extern "win64" fn get_item_type(this: *mut Attrs, key: *const u8, t: *mut u32) -> u32 {
    // SAFETY: as `get`.
    unsafe { get(this, key, t, |v| Some(v.vt() as u32)) }
}

unsafe extern "win64" fn compare_item(this: *mut Attrs, key: *const u8, pv: *const u8, result: *mut i32) -> u32 {
    if result.is_null() {
        return E_POINTER;
    }
    // SAFETY: our object; the caller's key, PROPVARIANT and out parameter.
    unsafe {
        let ours = find(me(this), &rguid(key));
        *result = (ours.is_some() && ours == from_propvariant(pv)) as i32;
    }
    S_OK
}

/// Items of another store, through its vtable (`GetCount`, `GetItemByIndex`).
fn items_of(p: usize) -> Vec<(Guid, Val)> {
    let mut out = Vec::new();
    // SAFETY: an IMFAttributes: GetCount is entry 30, GetItemByIndex 31.
    unsafe {
        let vt = *(p as *const *const usize);
        let count: extern "win64" fn(usize, *mut u32) -> u32 = std::mem::transmute(*vt.add(30));
        let item: extern "win64" fn(usize, u32, *mut Guid, *mut u8) -> u32 = std::mem::transmute(*vt.add(31));
        let mut n = 0;
        if count(p, &mut n) != S_OK {
            return out;
        }
        for i in 0..n {
            let mut k = [0u8; 16];
            let mut pv = [0u8; 24];
            if item(p, i, &mut k, pv.as_mut_ptr()) == S_OK {
                if let Some(v) = from_propvariant(pv.as_ptr()) {
                    out.push((k, v));
                }
                clear_propvariant(pv.as_mut_ptr());
            }
        }
    }
    out
}

/// MF_ATTRIBUTES_MATCH_OUR_ITEMS (0), THEIR_ITEMS (1), ALL_ITEMS (2),
/// INTERSECTION (3), SMALLER (4).
unsafe extern "win64" fn compare(this: *mut Attrs, other: usize, how: u32, result: *mut i32) -> u32 {
    if result.is_null() || other == 0 {
        return E_POINTER;
    }
    // SAFETY: our object.
    let ours = unsafe { me(this) }.items.lock().unwrap().clone();
    let theirs = items_of(other);
    let has = |set: &[(Guid, Val)], (k, v): &(Guid, Val)| set.iter().any(|(k2, v2)| k2 == k && v2 == v);
    let sub = |a: &[(Guid, Val)], b: &[(Guid, Val)]| a.iter().all(|i| has(b, i));
    let eq = match how {
        0 => sub(&ours, &theirs),
        1 => sub(&theirs, &ours),
        2 => ours.len() == theirs.len() && sub(&ours, &theirs),
        3 => ours.iter().filter(|(k, _)| theirs.iter().any(|(k2, _)| k2 == k)).all(|i| has(&theirs, i)),
        4 => if ours.len() <= theirs.len() { sub(&ours, &theirs) } else { sub(&theirs, &ours) },
        _ => return E_INVALIDARG,
    };
    // SAFETY: the caller's out parameter.
    unsafe { *result = eq as i32 };
    S_OK
}

unsafe extern "win64" fn get_u32(this: *mut Attrs, key: *const u8, out: *mut u32) -> u32 {
    // SAFETY: as `get`.
    unsafe { get(this, key, out, |v| if let Val::U32(x) = v { Some(x) } else { None }) }
}

unsafe extern "win64" fn get_u64(this: *mut Attrs, key: *const u8, out: *mut u64) -> u32 {
    // SAFETY: as `get`.
    unsafe { get(this, key, out, |v| if let Val::U64(x) = v { Some(x) } else { None }) }
}

unsafe extern "win64" fn get_double(this: *mut Attrs, key: *const u8, out: *mut f64) -> u32 {
    // SAFETY: as `get`.
    unsafe { get(this, key, out, |v| if let Val::F64(x) = v { Some(x) } else { None }) }
}

unsafe extern "win64" fn get_guid(this: *mut Attrs, key: *const u8, out: *mut Guid) -> u32 {
    // SAFETY: as `get`.
    unsafe { get(this, key, out, |v| if let Val::Guid(x) = v { Some(x) } else { None }) }
}

unsafe extern "win64" fn get_string_length(this: *mut Attrs, key: *const u8, out: *mut u32) -> u32 {
    // SAFETY: as `get`.
    unsafe { get(this, key, out, |v| if let Val::Str(s) = v { Some(s.len() as u32) } else { None }) }
}

unsafe extern "win64" fn get_string(this: *mut Attrs, key: *const u8, buf: *mut u16, cap: u32, len: *mut u32) -> u32 {
    let mut s = Vec::new();
    // SAFETY: as `get`.
    let hr = unsafe { get(this, key, &mut s, |v| if let Val::Str(s) = v { Some(s) } else { None }) };
    if hr != S_OK {
        return hr;
    }
    if buf.is_null() {
        return E_POINTER;
    }
    if (cap as usize) < s.len() + 1 {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    // SAFETY: the caller's buffer of `cap` units; out parameter.
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr(), buf, s.len());
        *buf.add(s.len()) = 0;
        if !len.is_null() {
            *len = s.len() as u32;
        }
    }
    S_OK
}

unsafe extern "win64" fn get_allocated_string(this: *mut Attrs, key: *const u8, out: *mut *mut u8, len: *mut u32) -> u32 {
    let mut s = Vec::new();
    // SAFETY: as `get`.
    let hr = unsafe { get(this, key, &mut s, |v| if let Val::Str(s) = v { Some(s) } else { None }) };
    if hr != S_OK || out.is_null() {
        return if hr != S_OK { hr } else { E_POINTER };
    }
    // SAFETY: the caller's out parameters.
    unsafe {
        *out = cotask(&wide_bytes(&s));
        if !len.is_null() {
            *len = s.len() as u32;
        }
    }
    S_OK
}

unsafe extern "win64" fn get_blob_size(this: *mut Attrs, key: *const u8, out: *mut u32) -> u32 {
    // SAFETY: as `get`.
    unsafe { get(this, key, out, |v| if let Val::Blob(b) = v { Some(b.len() as u32) } else { None }) }
}

unsafe extern "win64" fn get_blob(this: *mut Attrs, key: *const u8, buf: *mut u8, cap: u32, size: *mut u32) -> u32 {
    let mut b = Vec::new();
    // SAFETY: as `get`.
    let hr = unsafe { get(this, key, &mut b, |v| if let Val::Blob(b) = v { Some(b) } else { None }) };
    if hr != S_OK {
        return hr;
    }
    if (cap as usize) < b.len() || (buf.is_null() && !b.is_empty()) {
        return E_NOT_SUFFICIENT_BUFFER;
    }
    // SAFETY: the caller's buffer of `cap` bytes; out parameter.
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), buf, b.len());
        if !size.is_null() {
            *size = b.len() as u32;
        }
    }
    S_OK
}

unsafe extern "win64" fn get_allocated_blob(this: *mut Attrs, key: *const u8, out: *mut *mut u8, size: *mut u32) -> u32 {
    let mut b = Vec::new();
    // SAFETY: as `get`.
    let hr = unsafe { get(this, key, &mut b, |v| if let Val::Blob(b) = v { Some(b) } else { None }) };
    if hr != S_OK || out.is_null() || size.is_null() {
        return if hr != S_OK { hr } else { E_POINTER };
    }
    // SAFETY: the caller's out parameters.
    unsafe {
        *out = cotask(&b);
        *size = b.len() as u32;
    }
    S_OK
}

unsafe extern "win64" fn get_unknown(this: *mut Attrs, key: *const u8, iid: *const u8, out: *mut usize) -> u32 {
    let mut p = 0usize;
    // SAFETY: as `get`.
    let hr = unsafe { get(this, key, &mut p, |v| if let Val::Unk(p) = v { Some(p) } else { None }) };
    if hr != S_OK {
        return hr;
    }
    xl_nt::k32::com::query_interface(p, iid, out)
}

unsafe extern "win64" fn set_item(this: *mut Attrs, key: *const u8, pv: *const u8) -> u32 {
    if key.is_null() || pv.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller's PROPVARIANT and key; our object.
    unsafe {
        match from_propvariant(pv) {
            Some(v) => set(me(this), rguid(key), v),
            None => MF_E_INVALIDTYPE,
        }
    }
}

unsafe extern "win64" fn delete_item(this: *mut Attrs, key: *const u8) -> u32 {
    // SAFETY: our object; the caller's key.
    let (this, key) = unsafe { (me(this), rguid(key)) };
    let gone: Vec<Val> = {
        let mut items = this.items.lock().unwrap();
        let (gone, keep) = std::mem::take(&mut *items).into_iter().partition(|(k, _)| *k == key);
        *items = keep;
        gone.into_iter().map(|(_, v): (Guid, Val)| v).collect()
    };
    for v in gone {
        if let Val::Unk(p) = v {
            xl_nt::k32::com::release(p);
        }
    }
    S_OK
}

extern "win64" fn delete_all(this: *mut Attrs) -> u32 {
    // SAFETY: our object.
    let gone = std::mem::take(&mut *unsafe { me(this) }.items.lock().unwrap());
    for (_, v) in gone {
        if let Val::Unk(p) = v {
            xl_nt::k32::com::release(p);
        }
    }
    S_OK
}

unsafe extern "win64" fn set_u32(this: *mut Attrs, key: *const u8, v: u32) -> u32 {
    // SAFETY: our object; the caller's key.
    unsafe { set(me(this), rguid(key), Val::U32(v)) }
}

unsafe extern "win64" fn set_u64(this: *mut Attrs, key: *const u8, v: u64) -> u32 {
    // SAFETY: as above.
    unsafe { set(me(this), rguid(key), Val::U64(v)) }
}

unsafe extern "win64" fn set_double(this: *mut Attrs, key: *const u8, v: f64) -> u32 {
    // SAFETY: as above.
    unsafe { set(me(this), rguid(key), Val::F64(v)) }
}

unsafe extern "win64" fn set_guid(this: *mut Attrs, key: *const u8, v: *const u8) -> u32 {
    if v.is_null() {
        return E_POINTER;
    }
    // SAFETY: as above; the caller's GUID.
    unsafe { set(me(this), rguid(key), Val::Guid(rguid(v))) }
}

unsafe extern "win64" fn set_string(this: *mut Attrs, key: *const u8, s: *const u16) -> u32 {
    if s.is_null() {
        return E_POINTER;
    }
    // SAFETY: as above; the caller's string.
    unsafe { set(me(this), rguid(key), Val::Str(std::slice::from_raw_parts(s, xl_nt::k32::wlen(s)).to_vec())) }
}

unsafe extern "win64" fn set_blob(this: *mut Attrs, key: *const u8, b: *const u8, n: u32) -> u32 {
    if b.is_null() && n > 0 {
        return E_POINTER;
    }
    let v = if n == 0 {
        Vec::new()
    } else {
        // SAFETY: the caller's `n` bytes.
        unsafe { std::slice::from_raw_parts(b, n as usize) }.to_vec()
    };
    // SAFETY: as above.
    unsafe { set(me(this), rguid(key), Val::Blob(v)) }
}

unsafe extern "win64" fn set_unknown(this: *mut Attrs, key: *const u8, p: usize) -> u32 {
    if p == 0 {
        return E_POINTER;
    }
    // SAFETY: as above.
    unsafe { set(me(this), rguid(key), Val::Unk(p)) }
}

extern "win64" fn lock_store(_this: *mut Attrs) -> u32 {
    S_OK
}

unsafe extern "win64" fn get_count(this: *mut Attrs, out: *mut u32) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: our object; the caller's out parameter.
    unsafe { *out = me(this).items.lock().unwrap().len() as u32 };
    S_OK
}

unsafe extern "win64" fn get_item_by_index(this: *mut Attrs, i: u32, key: *mut Guid, pv: *mut u8) -> u32 {
    // SAFETY: our object.
    let Some((k, v)) = unsafe { me(this) }.items.lock().unwrap().get(i as usize).cloned() else { return MF_E_INVALIDINDEX };
    // SAFETY: the caller's out parameters.
    unsafe {
        if !key.is_null() {
            key.write_unaligned(k);
        }
        if !pv.is_null() {
            to_propvariant(&v, pv);
        }
    }
    S_OK
}

/// Through the destination's own vtable (`DeleteAllItems` 20, `SetItem` 18).
unsafe extern "win64" fn copy_all_items(this: *mut Attrs, dest: usize) -> u32 {
    if dest == 0 {
        return E_POINTER;
    }
    // SAFETY: our object.
    let items = unsafe { me(this) }.items.lock().unwrap().clone();
    // SAFETY: an IMFAttributes.
    unsafe {
        let vt = *(dest as *const *const usize);
        let clear: extern "win64" fn(usize) -> u32 = std::mem::transmute(*vt.add(20));
        let set: extern "win64" fn(usize, *const Guid, *const u8) -> u32 = std::mem::transmute(*vt.add(18));
        clear(dest);
        for (k, v) in items {
            let mut pv = [0u8; 24];
            to_propvariant(&v, pv.as_mut_ptr());
            set(dest, &k, pv.as_ptr());
            clear_propvariant(pv.as_mut_ptr());
        }
    }
    S_OK
}

// IMFMediaType.

unsafe extern "win64" fn get_major_type(this: *mut Attrs, out: *mut Guid) -> u32 {
    // SAFETY: as `get_guid`.
    unsafe { get_guid(this, MF_MT_MAJOR_TYPE.as_ptr(), out) }
}

unsafe extern "win64" fn is_compressed(this: *mut Attrs, out: *mut i32) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: our object; the caller's out parameter.
    unsafe {
        let independent = matches!(find(me(this), &MF_MT_ALL_SAMPLES_INDEPENDENT), Some(Val::U32(x)) if x != 0);
        *out = !independent as i32;
    }
    S_OK
}

/// MF_MEDIATYPE_EQUAL_* flags: major type (1), format type (2), data (4),
/// user data (8); S_OK only when all match.
unsafe extern "win64" fn is_equal(this: *mut Attrs, other: usize, flags: *mut u32) -> u32 {
    if flags.is_null() {
        return E_POINTER;
    }
    if other == 0 {
        return E_INVALIDARG;
    }
    let theirs = items_of(other);
    // SAFETY: our object.
    let ours = unsafe { me(this) }.items.lock().unwrap().clone();
    let get = |set: &[(Guid, Val)], k: &Guid| set.iter().find(|(k2, _)| k2 == k).map(|(_, v)| v.clone());
    let major = get(&ours, &MF_MT_MAJOR_TYPE).is_some() && get(&ours, &MF_MT_MAJOR_TYPE) == get(&theirs, &MF_MT_MAJOR_TYPE);
    let same = ours.len() == theirs.len() && ours.iter().all(|(k, v)| get(&theirs, k).as_ref() == Some(v));
    let f = if same { 0xF } else if major { 0x1 } else { 0 };
    // SAFETY: the caller's out parameter.
    unsafe { *flags = f };
    if f == 0xF { S_OK } else { S_FALSE }
}

extern "win64" fn not_impl() -> u32 {
    E_NOTIMPL
}

struct Vtbl([usize; 38]);
// SAFETY: function addresses only.
unsafe impl Sync for Vtbl {}

fn attrs_vtbl() -> *const usize {
    static V: std::sync::OnceLock<Vtbl> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        macro_rules! a { ($($f:expr),* $(,)?) => { [$($f as *const () as usize),*] } }
        Vtbl(a![
            qi, add_ref, release, get_item, get_item_type, compare_item, compare, get_u32, get_u64, get_double,
            get_guid, get_string_length, get_string, get_allocated_string, get_blob_size, get_blob,
            get_allocated_blob, get_unknown, set_item, delete_item, delete_all, set_u32, set_u64, set_double,
            set_guid, set_string, set_blob, set_unknown, lock_store, lock_store, get_count, get_item_by_index,
            copy_all_items, get_major_type, is_compressed, is_equal, not_impl, not_impl,
        ])
    })
    .0
    .as_ptr()
}

fn new_attrs(media: bool) -> usize {
    Box::into_raw(Box::new(Attrs { vtbl: attrs_vtbl(), refs: AtomicU32::new(1), media, items: Mutex::new(Vec::new()) })) as usize
}

// The source resolver.

#[repr(C)]
struct Resolver {
    vtbl: *const usize,
    refs: AtomicU32,
}

extern "win64" fn r_qi(this: *mut Resolver, iid: *const u8, out: *mut usize) -> u32 {
    if out.is_null() || iid.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller's IID and out parameter; our object.
    unsafe {
        let id = rguid(iid);
        if id == IID_IUNKNOWN || id == IID_IMFSOURCERESOLVER {
            (*this).refs.fetch_add(1, Ordering::AcqRel);
            *out = this as usize;
            S_OK
        } else {
            *out = 0;
            E_NOINTERFACE
        }
    }
}

extern "win64" fn r_add_ref(this: *mut Resolver) -> u32 {
    // SAFETY: our object.
    unsafe { (*this).refs.fetch_add(1, Ordering::AcqRel) + 1 }
}

extern "win64" fn r_release(this: *mut Resolver) -> u32 {
    // SAFETY: our object; freed at zero.
    unsafe {
        let n = (*this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if n == 0 {
            drop(Box::from_raw(this));
        }
        n
    }
}

/// What opening `url` fails with: a scheme (`http:`, …) has no handler, a
/// file has no byte-stream handler for its format.
fn url_error(url: *const u16) -> u32 {
    let u = crate::wide_opt(url).unwrap_or_default();
    crate::once("Media Foundation source refused", u.clone());
    match u.split_once(':') {
        Some((s, _)) if s.len() > 1 && !s.eq_ignore_ascii_case("file") => MF_E_UNSUPPORTED_SCHEME,
        _ => MF_E_UNSUPPORTED_BYTESTREAM_TYPE,
    }
}

unsafe fn zero(p: *mut usize) {
    if !p.is_null() {
        // SAFETY: the caller's out parameter.
        unsafe { *p = 0 };
    }
}

/// `CreateObjectFromURL(url, flags, props, *type, **object)`.
unsafe extern "win64" fn r_create_from_url(_this: usize, url: *const u16, _f: u32, _props: usize, _ty: *mut u32, out: *mut usize) -> u32 {
    // SAFETY: the caller's out parameter.
    unsafe { zero(out) };
    url_error(url)
}

/// `CreateObjectFromByteStream(stream, url, flags, props, *type, **object)`.
unsafe extern "win64" fn r_create_from_stream(_this: usize, _bs: usize, _url: *const u16, _f: u32, _p: usize, _ty: *mut u32, out: *mut usize) -> u32 {
    // SAFETY: the caller's out parameter.
    unsafe { zero(out) };
    MF_E_UNSUPPORTED_BYTESTREAM_TYPE
}

/// `BeginCreateObjectFromURL(url, flags, props, **cancel, callback, state)`:
/// refused at once, so no callback ever comes.
unsafe extern "win64" fn r_begin_url(_this: usize, url: *const u16, _f: u32, _p: usize, cancel: *mut usize, _cb: usize, _st: usize) -> u32 {
    // SAFETY: the caller's out parameter.
    unsafe { zero(cancel) };
    url_error(url)
}

unsafe extern "win64" fn r_begin_stream(_this: usize, _bs: usize, _url: *const u16, _f: u32, _p: usize, cancel: *mut usize, _cb: usize, _st: usize) -> u32 {
    // SAFETY: the caller's out parameter.
    unsafe { zero(cancel) };
    MF_E_UNSUPPORTED_BYTESTREAM_TYPE
}

/// `End*(result, *type, **object)`: nothing was begun.
unsafe extern "win64" fn r_end(_this: usize, _res: usize, _ty: *mut u32, out: *mut usize) -> u32 {
    // SAFETY: the caller's out parameter.
    unsafe { zero(out) };
    E_INVALIDARG
}

extern "win64" fn r_cancel(_this: usize, _cookie: usize) -> u32 {
    S_OK
}

struct RVtbl([usize; 10]);
// SAFETY: function addresses only.
unsafe impl Sync for RVtbl {}

fn resolver_vtbl() -> *const usize {
    static V: std::sync::OnceLock<RVtbl> = std::sync::OnceLock::new();
    V.get_or_init(|| {
        macro_rules! a { ($($f:expr),* $(,)?) => { [$($f as *const () as usize),*] } }
        RVtbl(a![r_qi, r_add_ref, r_release, r_create_from_url, r_create_from_stream, r_begin_url, r_end, r_begin_stream, r_end, r_cancel])
    })
    .0
    .as_ptr()
}

// Exports.

pub extern "win64" fn MFStartup(_version: u32, _flags: u32) -> u32 {
    S_OK
}

pub extern "win64" fn MFShutdown() -> u32 {
    S_OK
}

/// 100 ns units of a monotonic clock.
pub extern "win64" fn MFGetSystemTime() -> i64 {
    // SAFETY: zeroed POD; our timespec.
    let mut ts: libc::timespec = unsafe { std::mem::zeroed() };
    // SAFETY: as above.
    unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    ts.tv_sec * 10_000_000 + ts.tv_nsec / 100
}

pub unsafe extern "win64" fn MFCreateAttributes(out: *mut usize, _initial: u32) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller's out parameter.
    unsafe { *out = new_attrs(false) };
    S_OK
}

pub unsafe extern "win64" fn MFCreateMediaType(out: *mut usize) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller's out parameter.
    unsafe { *out = new_attrs(true) };
    S_OK
}

pub unsafe extern "win64" fn MFCreateSourceResolver(out: *mut usize) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    let r = Box::into_raw(Box::new(Resolver { vtbl: resolver_vtbl(), refs: AtomicU32::new(1) }));
    if r.is_null() {
        return E_OUTOFMEMORY;
    }
    // SAFETY: the caller's out parameter.
    unsafe { *out = r as usize };
    S_OK
}

/// No source can exist (the resolver makes none).
pub unsafe extern "win64" fn MFCreateSourceReaderFromMediaSource(source: usize, _attrs: usize, out: *mut usize) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller's out parameter.
    unsafe { *out = 0 };
    if source == 0 { E_INVALIDARG } else { E_NOTIMPL }
}

pub fn mfplat_exports() -> Vec<xl_nt::exports::Export> {
    crate::ex!(MFStartup, MFShutdown, MFCreateAttributes, MFCreateMediaType, MFCreateSourceResolver, MFGetSystemTime)
}

pub fn mfreadwrite_exports() -> Vec<xl_nt::exports::Export> {
    crate::ex!(MFCreateSourceReaderFromMediaSource)
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe fn method<F: Copy>(p: usize, i: usize) -> F {
        // SAFETY: a COM object of ours with at least `i + 1` entries.
        unsafe { std::mem::transmute_copy(&*(*(p as *const *const usize)).add(i)) }
    }

    #[test]
    fn media_type_attributes() {
        let key = guid(1, 2, 3, [4; 8]);
        let video = guid(0x73646976, 0, 0x10, [0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71]);
        // SAFETY: our objects through their vtables.
        unsafe {
            let mut t = 0usize;
            assert_eq!(MFCreateMediaType(&mut t), S_OK);
            let set_u32: extern "win64" fn(usize, *const Guid, u32) -> u32 = method(t, 21);
            let get_u32: extern "win64" fn(usize, *const Guid, *mut u32) -> u32 = method(t, 7);
            let set_guid: extern "win64" fn(usize, *const Guid, *const Guid) -> u32 = method(t, 24);
            let get_major: extern "win64" fn(usize, *mut Guid) -> u32 = method(t, 33);
            let set_string: extern "win64" fn(usize, *const Guid, *const u16) -> u32 = method(t, 25);
            let get_len: extern "win64" fn(usize, *const Guid, *mut u32) -> u32 = method(t, 11);
            let count: extern "win64" fn(usize, *mut u32) -> u32 = method(t, 30);
            let mut v = 0;
            assert_eq!(get_u32(t, &key, &mut v), MF_E_ATTRIBUTENOTFOUND);
            assert_eq!(set_u32(t, &key, 42), S_OK);
            assert_eq!(get_u32(t, &key, &mut v), S_OK);
            assert_eq!(v, 42);
            let mut g = [0u8; 16];
            assert_eq!(get_major(t, &mut g), MF_E_ATTRIBUTENOTFOUND);
            assert_eq!(set_guid(t, &MF_MT_MAJOR_TYPE, &video), S_OK);
            assert_eq!(get_major(t, &mut g), S_OK);
            assert_eq!(g, video);
            let s = xl_nt::k32::wide("abc");
            let k2 = guid(9, 9, 9, [9; 8]);
            assert_eq!(set_string(t, &k2, s.as_ptr()), S_OK);
            assert_eq!(get_len(t, &k2, &mut v), S_OK);
            assert_eq!(v, 3);
            assert_eq!(get_u32(t, &k2, &mut v), MF_E_INVALIDTYPE);
            assert_eq!(count(t, &mut v), S_OK);
            assert_eq!(v, 3);

            // Copy into a plain store, then compare as media types.
            let mut a = 0usize;
            assert_eq!(MFCreateAttributes(&mut a, 4), S_OK);
            let copy: extern "win64" fn(usize, usize) -> u32 = method(t, 32);
            assert_eq!(copy(t, a), S_OK);
            let mut t2 = 0usize;
            assert_eq!(MFCreateMediaType(&mut t2), S_OK);
            assert_eq!(copy(a, t2), S_OK);
            let is_equal: extern "win64" fn(usize, usize, *mut u32) -> u32 = method(t, 35);
            assert_eq!(is_equal(t, t2, &mut v), S_OK);
            assert_eq!(v, 0xF);

            // IMFMediaType only from a media type.
            let mut out = 0usize;
            assert_eq!(xl_nt::k32::com::query_interface(a, IID_IMFMEDIATYPE.as_ptr(), &mut out), E_NOINTERFACE);
            assert_eq!(xl_nt::k32::com::query_interface(t, IID_IMFMEDIATYPE.as_ptr(), &mut out), S_OK);
            xl_nt::k32::com::release(out);
            for p in [t, a, t2] {
                assert_eq!(xl_nt::k32::com::release(p), 0);
            }
        }
    }

    #[test]
    fn resolver_has_no_sources() {
        // SAFETY: our objects through their vtables.
        unsafe {
            assert_eq!(MFStartup(0x20070, 0), S_OK);
            let mut r = 0usize;
            assert_eq!(MFCreateSourceResolver(&mut r), S_OK);
            let create: extern "win64" fn(usize, *const u16, u32, usize, *mut u32, *mut usize) -> u32 = method(r, 3);
            let mut ty = 0;
            let mut obj = 1usize;
            let file = xl_nt::k32::wide(r"G:\movies\intro.mp4");
            assert_eq!(create(r, file.as_ptr(), 1, 0, &mut ty, &mut obj), MF_E_UNSUPPORTED_BYTESTREAM_TYPE);
            assert_eq!(obj, 0);
            let web = xl_nt::k32::wide("https://example.com/a.mp4");
            assert_eq!(create(r, web.as_ptr(), 1, 0, &mut ty, &mut obj), MF_E_UNSUPPORTED_SCHEME);
            assert_eq!(xl_nt::k32::com::release(r), 0);
            assert_eq!(MFCreateSourceReaderFromMediaSource(0, 0, &mut obj), E_INVALIDARG);
            assert!(MFGetSystemTime() > 0);
        }
    }
}
