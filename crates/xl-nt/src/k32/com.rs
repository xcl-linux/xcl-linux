//! COM and WinRT, as much as a console title's runtime libraries need: one
//! apartment (MTA), no registered classes except what the console APIs
//! register here (`register_factory`), HSTRINGs, error info.

#![allow(non_snake_case)]

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use super::{put_wide, wstr};

pub const S_OK: u32 = 0;
pub const S_FALSE: u32 = 1;
pub const E_NOTIMPL: u32 = 0x8000_4001;
pub const E_NOINTERFACE: u32 = 0x8000_4002;
pub const E_POINTER: u32 = 0x8000_4003;
pub const E_INVALIDARG: u32 = 0x8007_0057;
pub const E_OUTOFMEMORY: u32 = 0x8007_000E;
pub const REGDB_E_CLASSNOTREG: u32 = 0x8004_0154;

fn log_once(what: String) {
    static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut s = SEEN.lock().unwrap();
    if !s.contains(&what) {
        if std::env::var_os("XEL_LOG_COM").is_some() || s.len() < 64 {
            eprintln!("xel-linux: {what}");
        }
        s.push(what);
    }
}

pub fn guid_string(g: *const u8) -> String {
    if g.is_null() {
        return "{null}".into();
    }
    // SAFETY: a 16-byte GUID.
    let b = unsafe { std::slice::from_raw_parts(g, 16) };
    format!(
        "{{{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
        u32::from_le_bytes(b[0..4].try_into().unwrap()),
        u16::from_le_bytes(b[4..6].try_into().unwrap()),
        u16::from_le_bytes(b[6..8].try_into().unwrap()),
        b[8],
        b[9],
        b[10],
        b[11],
        b[12],
        b[13],
        b[14],
        b[15]
    )
}

// --- COM ---------------------------------------------------------------------------

pub extern "win64" fn CoInitializeEx(_r: usize, _mode: u32) -> u32 {
    S_OK
}

pub extern "win64" fn CoInitialize(_r: usize) -> u32 {
    S_OK
}

pub extern "win64" fn CoUninitialize() {}

pub unsafe extern "win64" fn CoGetApartmentType(t: *mut u32, q: *mut u32) -> u32 {
    if t.is_null() || q.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the caller's out parameters: APTTYPE_MTA.
    unsafe {
        *t = 1;
        *q = 0;
    }
    S_OK
}

pub unsafe extern "win64" fn CoGetContextToken(out: *mut usize) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: out parameter.
    unsafe { *out = 0x00C0_7E47 };
    S_OK
}

pub unsafe extern "win64" fn CoGetObjectContext(_iid: *const u8, out: *mut usize) -> u32 {
    if !out.is_null() {
        // SAFETY: out parameter.
        unsafe { *out = 0 };
    }
    E_NOINTERFACE
}

/// Classes `CoCreateInstance` makes, by CLSID text (`{XXXXXXXX-...}`,
/// upper case): `factory(iid, out) -> HRESULT`.
static CLASSES: Mutex<Option<HashMap<String, Factory>>> = Mutex::new(None);

pub fn register_class(clsid: &str, f: Factory) {
    CLASSES.lock().unwrap().get_or_insert_with(HashMap::new).insert(clsid.to_ascii_uppercase(), f);
}

pub unsafe extern "win64" fn CoCreateInstance(clsid: *const u8, _outer: usize, _ctx: u32, iid: *const u8, out: *mut usize) -> u32 {
    if !out.is_null() {
        // SAFETY: out parameter.
        unsafe { *out = 0 };
    }
    let name = guid_string(clsid).to_ascii_uppercase();
    if let Some(f) = CLASSES.lock().unwrap().as_ref().and_then(|m| m.get(&name).copied()) {
        return f(iid, out);
    }
    log_once(format!("CoCreateInstance {} ({}): no such class", guid_string(clsid), guid_string(iid)));
    REGDB_E_CLASSNOTREG
}

pub unsafe extern "win64" fn CoCreateGuid(g: *mut u8) -> u32 {
    let mut b = [0u8; 16];
    // SAFETY: getrandom into our buffer.
    unsafe { libc::getrandom(b.as_mut_ptr() as *mut _, 16, 0) };
    b[7] = (b[7] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    // SAFETY: the caller's GUID.
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), g, 16) };
    S_OK
}

pub extern "win64" fn CoTaskMemAlloc(n: usize) -> usize {
    // SAFETY: plain allocation.
    unsafe { libc::malloc(n.max(1)) as usize }
}

pub extern "win64" fn CoTaskMemRealloc(p: usize, n: usize) -> usize {
    if crate::space_heap::owns(p) {
        return crate::space_heap::realloc(p, n.max(1), 16);
    }
    // SAFETY: a block of ours.
    unsafe { libc::realloc(p as *mut _, n.max(1)) as usize }
}

pub extern "win64" fn CoTaskMemFree(p: usize) {
    if crate::space_heap::owns(p) {
        crate::space_heap::free(p);
        return;
    }
    // SAFETY: a block of ours (or null).
    unsafe { libc::free(p as *mut _) };
}

pub extern "win64" fn CoAddRefServerProcess() -> u32 {
    1
}

pub extern "win64" fn CoReleaseServerProcess() -> u32 {
    0
}

/// A COM object of ours: a vtable and a reference count, plus a payload.
#[repr(C)]
struct Obj {
    vtbl: *const usize,
    refs: AtomicU32,
    payload: usize,
}

extern "win64" fn obj_qi(this: *mut Obj, _iid: *const u8, out: *mut usize) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // Only IUnknown (and whatever asks for "us"): enough for the free-
    // threaded marshaler a WRL object aggregates, and for our streams.
    // SAFETY: our object; the caller's out parameter.
    unsafe {
        (*this).refs.fetch_add(1, Ordering::AcqRel);
        *out = this as usize;
    }
    S_OK
}

extern "win64" fn obj_addref(this: *mut Obj) -> u32 {
    // SAFETY: our object.
    unsafe { (*this).refs.fetch_add(1, Ordering::AcqRel) + 1 }
}

extern "win64" fn obj_release(this: *mut Obj) -> u32 {
    // SAFETY: our object; freed at zero.
    unsafe {
        let n = (*this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if n == 0 {
            let payload = (*this).payload;
            if payload != 0 {
                release(payload);
            }
            drop(Box::from_raw(this));
        }
        n
    }
}

extern "win64" fn obj_notimpl() -> u32 {
    E_NOTIMPL
}

struct Vtbl([usize; 14]);
// SAFETY: function addresses only.
unsafe impl Sync for Vtbl {}

static OBJ_VTBL: OnceLock<Vtbl> = OnceLock::new();

fn obj_vtbl() -> *const usize {
    OBJ_VTBL
        .get_or_init(|| {
            let mut v = [obj_notimpl as *const () as usize; 14];
            v[0] = obj_qi as *const () as usize;
            v[1] = obj_addref as *const () as usize;
            v[2] = obj_release as *const () as usize;
            Vtbl(v)
        })
        .0
        .as_ptr()
}

fn new_obj(payload: usize) -> usize {
    Box::into_raw(Box::new(Obj { vtbl: obj_vtbl(), refs: AtomicU32::new(1), payload })) as usize
}

/// Calls `IUnknown::Release` on a COM pointer.
pub fn release(p: usize) -> u32 {
    // SAFETY: a COM object: its vtable's third entry is Release.
    unsafe {
        let vt = *(p as *const *const usize);
        let f: extern "win64" fn(usize) -> u32 = std::mem::transmute(*vt.add(2));
        f(p)
    }
}

/// Calls `IUnknown::QueryInterface`.
pub fn query_interface(p: usize, iid: *const u8, out: *mut usize) -> u32 {
    // SAFETY: a COM object.
    unsafe {
        let vt = *(p as *const *const usize);
        let f: extern "win64" fn(usize, *const u8, *mut usize) -> u32 = std::mem::transmute(*vt);
        f(p, iid, out)
    }
}

pub unsafe extern "win64" fn CoCreateFreeThreadedMarshaler(_outer: usize, out: *mut usize) -> u32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: out parameter.
    unsafe { *out = new_obj(0) };
    S_OK
}

/// One apartment: "marshaling" hands the same pointer on, in a stream
/// object that holds a reference.
pub unsafe extern "win64" fn CoMarshalInterThreadInterfaceInStream(_iid: *const u8, unk: usize, out: *mut usize) -> u32 {
    if out.is_null() || unk == 0 {
        return E_INVALIDARG;
    }
    // SAFETY: a COM object of the title: AddRef it for the stream.
    unsafe {
        let vt = *(unk as *const *const usize);
        let f: extern "win64" fn(usize) -> u32 = std::mem::transmute(*vt.add(1));
        f(unk);
        *out = new_obj(unk);
    }
    S_OK
}

pub unsafe extern "win64" fn CoGetInterfaceAndReleaseStream(stm: usize, iid: *const u8, out: *mut usize) -> u32 {
    if stm == 0 || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream of ours (made above).
    let unk = unsafe { (*(stm as *const Obj)).payload };
    let hr = query_interface(unk, iid, out);
    release(stm);
    hr
}

pub unsafe extern "win64" fn StringFromGUID2(g: *const u8, buf: *mut u16, cap: i32) -> i32 {
    let s = guid_string(g);
    if cap < 39 {
        return 0;
    }
    // SAFETY: the caller's buffer of at least 39.
    unsafe { put_wide(&s, buf, cap as usize) };
    39
}

pub unsafe extern "win64" fn PropVariantClear(pv: *mut u8) -> u32 {
    if !pv.is_null() {
        // SAFETY: a PROPVARIANT (24 bytes); strings and arrays leak.
        unsafe { std::ptr::write_bytes(pv, 0, 24) };
    }
    S_OK
}

// --- HSTRING -------------------------------------------------------------------------

/// An HSTRING: flags (1 = a reference the title owns), length, the
/// characters, a reference count. Also the layout we write into a
/// caller's `HSTRING_HEADER` (24 bytes) for references.
#[repr(C)]
struct HString {
    flags: u32,
    len: u32,
    chars: *const u16,
    refs: AtomicU32,
}

unsafe fn hs<'a>(h: usize) -> Option<&'a HString> {
    // SAFETY: an HSTRING of ours, or null (the empty string).
    if h == 0 { None } else { Some(unsafe { &*(h as *const HString) }) }
}

fn make_string(w: &[u16]) -> usize {
    let mut chars: Vec<u16> = w.to_vec();
    chars.push(0);
    let chars = Box::leak(chars.into_boxed_slice()).as_ptr();
    Box::into_raw(Box::new(HString { flags: 0, len: w.len() as u32, chars, refs: AtomicU32::new(1) })) as usize
}

/// The text of an HSTRING (for the console APIs).
pub fn hstring_text(h: usize) -> String {
    // SAFETY: an HSTRING of the title's.
    match unsafe { hs(h) } {
        // SAFETY: its characters.
        Some(s) => String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(s.chars, s.len as usize) }),
        None => String::new(),
    }
}

/// A new HSTRING for `s` (the title deletes it).
pub fn new_hstring(s: &str) -> usize {
    let w: Vec<u16> = s.encode_utf16().collect();
    if w.is_empty() { 0 } else { make_string(&w) }
}

pub unsafe extern "win64" fn WindowsCreateString(src: *const u16, len: u32, out: *mut usize) -> u32 {
    if out.is_null() || (src.is_null() && len > 0) {
        return E_INVALIDARG;
    }
    // SAFETY: the title's characters; out parameter.
    unsafe { *out = if len == 0 { 0 } else { make_string(std::slice::from_raw_parts(src, len as usize)) } };
    S_OK
}

pub unsafe extern "win64" fn WindowsCreateStringReference(src: *const u16, len: u32, header: *mut u8, out: *mut usize) -> u32 {
    if out.is_null() || header.is_null() || (src.is_null() && len > 0) {
        return E_INVALIDARG;
    }
    if len == 0 {
        // SAFETY: out parameter.
        unsafe { *out = 0 };
        return S_OK;
    }
    // SAFETY: the caller's 24-byte header holds the string.
    unsafe {
        (header as *mut HString).write_unaligned(HString { flags: 1, len, chars: src, refs: AtomicU32::new(1) });
        *out = header as usize;
    }
    S_OK
}

pub extern "win64" fn WindowsDeleteString(h: usize) -> u32 {
    // SAFETY: an HSTRING of ours.
    if let Some(s) = unsafe { hs(h) }
        && s.flags & 1 == 0
        && s.refs.fetch_sub(1, Ordering::AcqRel) == 1
    {
        // SAFETY: the last reference: free the characters and the string.
        unsafe {
            drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(s.chars as *mut u16, s.len as usize + 1)));
            drop(Box::from_raw(h as *mut HString));
        }
    }
    S_OK
}

pub unsafe extern "win64" fn WindowsDuplicateString(h: usize, out: *mut usize) -> u32 {
    if out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: an HSTRING of ours; out parameter.
    unsafe {
        *out = match hs(h) {
            None => 0,
            Some(s) if s.flags & 1 != 0 => make_string(std::slice::from_raw_parts(s.chars, s.len as usize)),
            Some(s) => {
                s.refs.fetch_add(1, Ordering::AcqRel);
                h
            }
        };
    }
    S_OK
}

pub extern "win64" fn WindowsGetStringLen(h: usize) -> u32 {
    // SAFETY: an HSTRING of ours.
    unsafe { hs(h) }.map_or(0, |s| s.len)
}

static EMPTY: [u16; 1] = [0];

pub unsafe extern "win64" fn WindowsGetStringRawBuffer(h: usize, len: *mut u32) -> *const u16 {
    // SAFETY: an HSTRING of ours.
    let s = unsafe { hs(h) };
    if !len.is_null() {
        // SAFETY: out parameter.
        unsafe { *len = s.map_or(0, |s| s.len) };
    }
    s.map_or(EMPTY.as_ptr(), |s| s.chars)
}

pub extern "win64" fn WindowsIsStringEmpty(h: usize) -> u32 {
    u32::from(WindowsGetStringLen(h) == 0)
}

pub unsafe extern "win64" fn WindowsStringHasEmbeddedNull(h: usize, out: *mut u32) -> u32 {
    // SAFETY: an HSTRING of ours; its characters; out parameter.
    unsafe {
        let has = hs(h).is_some_and(|s| std::slice::from_raw_parts(s.chars, s.len as usize).contains(&0));
        *out = u32::from(has);
    }
    S_OK
}

pub unsafe extern "win64" fn WindowsCompareStringOrdinal(a: usize, b: usize, out: *mut i32) -> u32 {
    let text = |h: usize| -> Vec<u16> {
        // SAFETY: an HSTRING of ours.
        unsafe { hs(h) }.map_or(Vec::new(), |s| unsafe { std::slice::from_raw_parts(s.chars, s.len as usize) }.to_vec())
    };
    // SAFETY: out parameter.
    unsafe { *out = text(a).cmp(&text(b)) as i32 };
    S_OK
}

pub unsafe extern "win64" fn WindowsConcatString(a: usize, b: usize, out: *mut usize) -> u32 {
    let mut w: Vec<u16> = hstring_text(a).encode_utf16().collect();
    w.extend(hstring_text(b).encode_utf16());
    // SAFETY: out parameter.
    unsafe { *out = if w.is_empty() { 0 } else { make_string(&w) } };
    S_OK
}

// --- WinRT ---------------------------------------------------------------------------

/// `factory(iid, out) -> HRESULT` for a runtime class.
pub type Factory = fn(*const u8, *mut usize) -> u32;

static FACTORIES: Mutex<Option<HashMap<String, Factory>>> = Mutex::new(None);

/// Makes a runtime class activatable (`RoGetActivationFactory`).
pub fn register_factory(class: &str, f: Factory) {
    FACTORIES.lock().unwrap().get_or_insert_with(HashMap::new).insert(class.to_string(), f);
}

pub extern "win64" fn RoInitialize(_t: u32) -> u32 {
    S_OK
}

pub extern "win64" fn RoUninitialize() {}

pub unsafe extern "win64" fn RoGetActivationFactory(class: usize, iid: *const u8, out: *mut usize) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: out parameter.
    unsafe { *out = 0 };
    let name = hstring_text(class);
    let f = FACTORIES.lock().unwrap().as_ref().and_then(|m| m.get(&name).copied());
    match f {
        Some(f) => f(iid, out),
        None => {
            log_once(format!("RoGetActivationFactory {name} ({}): no such class", guid_string(iid)));
            REGDB_E_CLASSNOTREG
        }
    }
}

pub unsafe extern "win64" fn RoActivateInstance(class: usize, out: *mut usize) -> u32 {
    if !out.is_null() {
        // SAFETY: out parameter.
        unsafe { *out = 0 };
    }
    log_once(format!("RoActivateInstance {}: no such class", hstring_text(class)));
    REGDB_E_CLASSNOTREG
}

pub unsafe extern "win64" fn RoGetApartmentIdentifier(out: *mut u64) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: out parameter.
    unsafe { *out = 1 };
    S_OK
}

pub extern "win64" fn RoOriginateError(hr: u32, msg: usize) -> u32 {
    if std::env::var_os("XEL_LOG_COM").is_some() {
        eprintln!("xel-linux: RoOriginateError {hr:08x} {}", hstring_text(msg));
    }
    1
}

pub extern "win64" fn RoOriginateErrorW(hr: u32, _len: u32, msg: *const u16) -> u32 {
    if std::env::var_os("XEL_LOG_COM").is_some() {
        // SAFETY: the title's string.
        eprintln!("xel-linux: RoOriginateError {hr:08x} {}", unsafe { wstr(msg) });
    }
    1
}

pub extern "win64" fn RoTransformError(_old: u32, _new: u32, _msg: usize) -> u32 {
    1
}

pub unsafe extern "win64" fn GetRestrictedErrorInfo(out: *mut usize) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: out parameter.
    unsafe { *out = 0 };
    S_FALSE
}

pub extern "win64" fn SetRestrictedErrorInfo(_p: usize) -> u32 {
    S_OK
}

pub unsafe extern "win64" fn RoRegisterActivationFactories(_c: usize, _f: usize, _n: u32, cookie: *mut usize) -> u32 {
    if !cookie.is_null() {
        // SAFETY: out parameter.
        unsafe { *cookie = 1 };
    }
    S_OK
}

pub extern "win64" fn RoRevokeActivationFactories(_cookie: usize) {}

pub unsafe extern "win64" fn RoRegisterForApartmentShutdown(_cb: usize, id: *mut u64, cookie: *mut usize) -> u32 {
    // SAFETY: the caller's out parameters.
    unsafe {
        if !id.is_null() {
            *id = 1;
        }
        if !cookie.is_null() {
            *cookie = 1;
        }
    }
    S_OK
}

pub extern "win64" fn RoUnregisterForApartmentShutdown(_cookie: usize) -> u32 {
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hstrings() {
        let w: Vec<u16> = "hello".encode_utf16().collect();
        let mut h = 0usize;
        // SAFETY: our buffers.
        unsafe {
            assert_eq!(WindowsCreateString(w.as_ptr(), 5, &mut h), S_OK);
            assert_eq!(WindowsGetStringLen(h), 5);
            let mut d = 0usize;
            WindowsDuplicateString(h, &mut d);
            assert_eq!(hstring_text(d), "hello");
            WindowsDeleteString(h);
            assert_eq!(hstring_text(d), "hello", "the duplicate keeps it alive");
            WindowsDeleteString(d);
            let mut header = [0u8; 24];
            let mut r = 0usize;
            WindowsCreateStringReference(w.as_ptr(), 5, header.as_mut_ptr(), &mut r);
            let mut copy = 0usize;
            WindowsDuplicateString(r, &mut copy);
            assert_ne!(copy, r);
            assert_eq!(hstring_text(copy), "hello");
            let mut c = 9;
            WindowsCompareStringOrdinal(r, copy, &mut c);
            assert_eq!(c, 0);
        }
    }

    #[test]
    fn guid_text() {
        let g: [u8; 16] = [0x78, 0x56, 0x34, 0x12, 0x34, 0x12, 0x78, 0x56, 1, 2, 3, 4, 5, 6, 7, 8];
        assert_eq!(guid_string(g.as_ptr()), "{12345678-1234-5678-0102-030405060708}");
    }
}
