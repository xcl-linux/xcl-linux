//! WinHTTP for a console without a network: sessions, connections and
//! requests are handles, but `WinHttpConnect` to anything but loopback
//! fails with `ERROR_WINHTTP_CANNOT_CONNECT`, and a request (to loopback,
//! where nothing serves HTTP) fails to send with the same error. Status
//! callbacks get `HANDLE_CLOSING` when a handle is closed, which async
//! clients wait for before freeing their state.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::{once, set_last_error, wide_opt, ws2::loopback_name};

const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_WINHTTP_INVALID_OPTION: u32 = 12009;
const ERROR_WINHTTP_INVALID_URL: u32 = 12005;
const ERROR_WINHTTP_UNRECOGNIZED_SCHEME: u32 = 12006;
const ERROR_WINHTTP_INCORRECT_HANDLE_STATE: u32 = 12019;
pub const ERROR_WINHTTP_CANNOT_CONNECT: u32 = 12029;

const WINHTTP_OPTION_CONTEXT_VALUE: u32 = 45;
const WINHTTP_CALLBACK_STATUS_HANDLE_CLOSING: u32 = 0x800;
const WINHTTP_INVALID_STATUS_CALLBACK: usize = usize::MAX;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Session,
    Connect,
    Request,
}

#[derive(Clone)]
struct Handle {
    kind: Kind,
    /// The connection's host (`Connect`, `Request`).
    host: String,
    callback: usize,
    notify: u32,
    context: usize,
}

static HANDLES: Mutex<Option<HashMap<usize, Handle>>> = Mutex::new(None);
static NEXT: AtomicUsize = AtomicUsize::new(0x00C0_0000);

fn with<R>(f: impl FnOnce(&mut HashMap<usize, Handle>) -> R) -> R {
    f(HANDLES.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(HashMap::new))
}

fn new_handle(h: Handle) -> usize {
    let id = NEXT.fetch_add(0x10, Ordering::Relaxed);
    with(|m| m.insert(id, h));
    id
}

fn get(h: usize) -> Option<Handle> {
    with(|m| m.get(&h).cloned())
}

fn bad_handle() -> u32 {
    set_last_error(ERROR_INVALID_HANDLE);
    0
}

/// A child of `parent` (of kind `want`): inherits its host and callback.
fn child(parent: usize, want: Kind, kind: Kind, host: Option<String>) -> usize {
    match get(parent) {
        Some(p) if p.kind == want => new_handle(Handle { kind, host: host.unwrap_or(p.host), context: 0, ..p }),
        _ => {
            bad_handle();
            0
        }
    }
}

/// Sessions never use a proxy (it would carry requests off the machine).
pub unsafe extern "win64" fn WinHttpOpen(_agent: *const u16, _access: u32, _proxy: *const u16, _bypass: *const u16, _flags: u32) -> usize {
    new_handle(Handle { kind: Kind::Session, host: String::new(), callback: 0, notify: 0, context: 0 })
}

pub unsafe extern "win64" fn WinHttpConnect(session: usize, server: *const u16, port: u16, _reserved: u32) -> usize {
    let Some(name) = wide_opt(server) else {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    };
    if !loopback_name(&name) {
        once("HTTP connection blocked", format!("{name}:{port}"));
        set_last_error(ERROR_WINHTTP_CANNOT_CONNECT);
        return 0;
    }
    child(session, Kind::Session, Kind::Connect, Some(name))
}

pub unsafe extern "win64" fn WinHttpOpenRequest(
    connect: usize,
    _verb: *const u16,
    _object: *const u16,
    _version: *const u16,
    _referrer: *const u16,
    _accept: *const u16,
    _flags: u32,
) -> usize {
    child(connect, Kind::Connect, Kind::Request, None)
}

pub extern "win64" fn WinHttpSetTimeouts(h: usize, _resolve: i32, _connect: i32, _send: i32, _receive: i32) -> u32 {
    if get(h).is_some() { 1 } else { bad_handle() }
}

pub unsafe extern "win64" fn WinHttpSetOption(h: usize, option: u32, buf: *const u8, len: u32) -> u32 {
    if h == 0 {
        // Global options: nothing to keep.
        return 1;
    }
    if get(h).is_none() {
        return bad_handle();
    }
    if option == WINHTTP_OPTION_CONTEXT_VALUE {
        if buf.is_null() || len < 8 {
            set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        // SAFETY: the caller's DWORD_PTR.
        let v = unsafe { (buf as *const usize).read_unaligned() };
        with(|m| m.get_mut(&h).map(|x| x.context = v));
    }
    1
}

pub unsafe extern "win64" fn WinHttpQueryOption(h: usize, option: u32, buf: *mut u8, len: *mut u32) -> u32 {
    let Some(x) = get(h) else { return bad_handle() };
    if option != WINHTTP_OPTION_CONTEXT_VALUE {
        set_last_error(ERROR_WINHTTP_INVALID_OPTION);
        return 0;
    }
    if len.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: the caller's length and buffer.
    unsafe {
        if buf.is_null() || *len < 8 {
            *len = 8;
            set_last_error(ERROR_INSUFFICIENT_BUFFER);
            return 0;
        }
        (buf as *mut usize).write_unaligned(x.context);
        *len = 8;
    }
    1
}

/// Returns the previous callback.
pub extern "win64" fn WinHttpSetStatusCallback(h: usize, callback: usize, notify: u32, _reserved: usize) -> usize {
    with(|m| match m.get_mut(&h) {
        Some(x) => {
            let old = x.callback;
            x.callback = callback;
            x.notify = notify;
            old
        }
        None => {
            set_last_error(ERROR_INVALID_HANDLE);
            WINHTTP_INVALID_STATUS_CALLBACK
        }
    })
}

pub unsafe extern "win64" fn WinHttpAddRequestHeaders(h: usize, _headers: *const u16, _len: u32, _mods: u32) -> u32 {
    match get(h) {
        Some(x) if x.kind == Kind::Request => 1,
        _ => bad_handle(),
    }
}

/// Nothing serves HTTP on an offline console's loopback.
pub unsafe extern "win64" fn WinHttpSendRequest(h: usize, _headers: *const u16, _hlen: u32, _opt: *const u8, _olen: u32, _total: u32, context: usize) -> u32 {
    match get(h) {
        Some(x) if x.kind == Kind::Request => {
            with(|m| m.get_mut(&h).map(|x| x.context = context));
            once("HTTP request refused", x.host);
            set_last_error(ERROR_WINHTTP_CANNOT_CONNECT);
            0
        }
        _ => bad_handle(),
    }
}

/// The request was never sent: every later step is out of order.
fn not_sent(h: usize) -> u32 {
    match get(h) {
        Some(x) if x.kind == Kind::Request => {
            set_last_error(ERROR_WINHTTP_INCORRECT_HANDLE_STATE);
            0
        }
        _ => bad_handle(),
    }
}

pub unsafe extern "win64" fn WinHttpWriteData(h: usize, _buf: *const u8, _len: u32, written: *mut u32) -> u32 {
    if !written.is_null() {
        // SAFETY: the caller's out parameter.
        unsafe { *written = 0 };
    }
    not_sent(h)
}

pub extern "win64" fn WinHttpReceiveResponse(h: usize, _reserved: usize) -> u32 {
    not_sent(h)
}

pub unsafe extern "win64" fn WinHttpQueryHeaders(h: usize, _level: u32, _name: *const u16, _buf: *mut u8, _len: *mut u32, _index: *mut u32) -> u32 {
    not_sent(h)
}

pub unsafe extern "win64" fn WinHttpQueryDataAvailable(h: usize, avail: *mut u32) -> u32 {
    if !avail.is_null() {
        // SAFETY: the caller's out parameter.
        unsafe { *avail = 0 };
    }
    not_sent(h)
}

pub unsafe extern "win64" fn WinHttpReadData(h: usize, _buf: *mut u8, _len: u32, read: *mut u32) -> u32 {
    if !read.is_null() {
        // SAFETY: the caller's out parameter.
        unsafe { *read = 0 };
    }
    not_sent(h)
}

pub extern "win64" fn WinHttpCloseHandle(h: usize) -> u32 {
    let Some(x) = with(|m| m.remove(&h)) else { return bad_handle() };
    if x.callback != 0 && x.callback != WINHTTP_INVALID_STATUS_CALLBACK && x.notify & WINHTTP_CALLBACK_STATUS_HANDLE_CLOSING != 0 {
        // SAFETY: the title's WINHTTP_STATUS_CALLBACK.
        let cb: extern "win64" fn(usize, usize, u32, *const usize, u32) = unsafe { std::mem::transmute(x.callback) };
        cb(h, x.context, WINHTTP_CALLBACK_STATUS_HANDLE_CLOSING, &h, 8);
    }
    1
}

/// `URL_COMPONENTS` (x64): `(pointer, length)` slots at these offsets.
const SLOTS: [(usize, usize); 6] = [(8, 16), (24, 32), (40, 48), (56, 64), (72, 80), (88, 96)];

/// The parts of a URL as `(start, end)` in UTF-16 units: scheme, host,
/// user, password, path, extra; and the port (0 if none was given).
fn crack(u: &[u16]) -> Option<([(usize, usize); 6], u16)> {
    let s = String::from_utf16(u).ok()?;
    if !s.is_ascii() {
        return None;
    }
    let colon = s.find("://")?;
    let auth_start = colon + 3;
    let auth_end = s[auth_start..].find(['/', '?', '#']).map_or(s.len(), |i| auth_start + i);
    let (mut user, mut pass) = ((auth_start, auth_start), (auth_start, auth_start));
    let mut host_start = auth_start;
    if let Some(at) = s[auth_start..auth_end].rfind('@') {
        let at = auth_start + at;
        match s[auth_start..at].find(':') {
            Some(c) => {
                user = (auth_start, auth_start + c);
                pass = (auth_start + c + 1, at);
            }
            None => user = (auth_start, at),
        }
        host_start = at + 1;
    }
    let hostport = &s[host_start..auth_end];
    let port_at = if hostport.starts_with('[') {
        hostport.find("]:").map(|i| i + 1)
    } else {
        hostport.rfind(':')
    };
    let (host, port) = match port_at {
        Some(i) => ((host_start, host_start + i), hostport[i + 1..].parse::<u16>().ok()?),
        None => ((host_start, auth_end), 0),
    };
    if host.0 == host.1 {
        return None;
    }
    let extra_at = s[auth_end..].find(['?', '#']).map_or(s.len(), |i| auth_end + i);
    Some(([(0, colon), host, user, pass, (auth_end, extra_at), (extra_at, s.len())], port))
}

pub unsafe extern "win64" fn WinHttpCrackUrl(url: *const u16, len: u32, _flags: u32, uc: *mut u8) -> u32 {
    if url.is_null() || uc.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: the caller's string of `len` units, or NUL-terminated.
    let u = unsafe { std::slice::from_raw_parts(url, if len == 0 { xl_nt::k32::wlen(url) } else { len as usize }) };
    let Some((parts, port)) = crack(u) else {
        set_last_error(ERROR_WINHTTP_INVALID_URL);
        return 0;
    };
    let scheme = String::from_utf16_lossy(&u[parts[0].0..parts[0].1]).to_ascii_lowercase();
    let (n_scheme, default_port) = match scheme.as_str() {
        "http" => (1, 80),
        "https" => (2, 443),
        _ => {
            set_last_error(ERROR_WINHTTP_UNRECOGNIZED_SCHEME);
            return 0;
        }
    };
    // SAFETY: the caller's URL_COMPONENTS (104 bytes).
    unsafe {
        *(uc.add(20) as *mut i32) = n_scheme;
        *(uc.add(36) as *mut u16) = if port == 0 { default_port } else { port };
        for (i, &(po, lo)) in SLOTS.iter().enumerate() {
            let pp = uc.add(po) as *mut *mut u16;
            let lp = uc.add(lo) as *mut u32;
            let (a, b) = parts[i];
            let n = b - a;
            if (*pp).is_null() {
                // Wanted (non-zero length): point into the URL.
                if *lp != 0 {
                    *pp = url.add(a) as *mut u16;
                    *lp = n as u32;
                }
            } else {
                if (*lp as usize) < n + 1 {
                    *lp = n as u32 + 1;
                    set_last_error(ERROR_INSUFFICIENT_BUFFER);
                    return 0;
                }
                std::ptr::copy_nonoverlapping(url.add(a), *pp, n);
                *(*pp).add(n) = 0;
                *lp = n as u32;
            }
        }
    }
    1
}

pub fn exports() -> Vec<xl_nt::exports::Export> {
    crate::ex!(
        WinHttpOpen, WinHttpConnect, WinHttpOpenRequest, WinHttpSetTimeouts, WinHttpSetOption, WinHttpQueryOption,
        WinHttpSetStatusCallback, WinHttpAddRequestHeaders, WinHttpSendRequest, WinHttpWriteData,
        WinHttpReceiveResponse, WinHttpQueryHeaders, WinHttpQueryDataAvailable, WinHttpReadData, WinHttpCloseHandle,
        WinHttpCrackUrl,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    fn w(s: &str) -> Vec<u16> {
        xl_nt::k32::wide(s)
    }

    static CLOSED: AtomicU32 = AtomicU32::new(0);
    extern "win64" fn cb(_h: usize, ctx: usize, status: u32, _info: *const usize, _len: u32) {
        if status == WINHTTP_CALLBACK_STATUS_HANDLE_CLOSING && ctx == 77 {
            CLOSED.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn connects_only_to_loopback() {
        // SAFETY: our strings.
        unsafe {
            let s = WinHttpOpen(w("t").as_ptr(), 1, std::ptr::null(), std::ptr::null(), 0x1000_0000);
            assert_ne!(s, 0);
            assert_eq!(WinHttpSetTimeouts(s, 1, 1, 1, 1), 1);
            assert_eq!(WinHttpConnect(s, w("example.com").as_ptr(), 443, 0), 0);
            assert_eq!(crate::last_error(), ERROR_WINHTTP_CANNOT_CONNECT);
            assert_eq!(WinHttpConnect(s, w("8.8.8.8").as_ptr(), 80, 0), 0);
            let c = WinHttpConnect(s, w("localhost").as_ptr(), 8080, 0);
            assert_ne!(c, 0);
            let r = WinHttpOpenRequest(c, w("GET").as_ptr(), w("/").as_ptr(), std::ptr::null(), std::ptr::null(), std::ptr::null(), 0);
            assert_ne!(r, 0);
            assert_eq!(WinHttpSetStatusCallback(r, cb as *const () as usize, 0xffff_ffff, 0), 0);
            assert_eq!(WinHttpSendRequest(r, std::ptr::null(), 0, std::ptr::null(), 0, 0, 77), 0);
            assert_eq!(crate::last_error(), ERROR_WINHTTP_CANNOT_CONNECT);
            assert_eq!(WinHttpReceiveResponse(r, 0), 0);
            assert_eq!(WinHttpCloseHandle(r), 1);
            assert_eq!(CLOSED.load(Ordering::SeqCst), 1);
            assert_eq!(WinHttpCloseHandle(r), 0);
            assert_eq!(WinHttpCloseHandle(c), 1);
            assert_eq!(WinHttpCloseHandle(s), 1);
        }
    }

    #[test]
    fn crack_url() {
        let url = w("https://user:pw@api.example.com:8443/v1/items?x=1#f");
        let mut ucb = [0u64; 13];
        let uc = ucb.as_mut_ptr() as *mut u8;
        // SAFETY: inside our buffer. Ask for every part in place (length -1 = wanted).
        unsafe {
            *(uc as *mut u32) = 104;
            for &(_, lo) in &SLOTS {
                *(uc.add(lo) as *mut u32) = u32::MAX;
            }
        }
        // SAFETY: our buffers.
        unsafe {
            assert_eq!(WinHttpCrackUrl(url.as_ptr(), 0, 0, uc), 1);
            let part = |i: usize| {
                let (po, lo) = SLOTS[i];
                let p = *(uc.add(po) as *const *const u16);
                let n = *(uc.add(lo) as *const u32) as usize;
                String::from_utf16_lossy(std::slice::from_raw_parts(p, n))
            };
            assert_eq!(part(0), "https");
            assert_eq!(part(1), "api.example.com");
            assert_eq!(part(2), "user");
            assert_eq!(part(3), "pw");
            assert_eq!(part(4), "/v1/items");
            assert_eq!(part(5), "?x=1#f");
            assert_eq!(*(uc.add(20) as *const i32), 2);
            assert_eq!(*(uc.add(36) as *const u16), 8443);

            // Copy into a caller buffer; default port.
            let mut host = [0u16; 32];
            let mut ucb = [0u64; 13];
            let uc = ucb.as_mut_ptr() as *mut u8;
            *(uc.add(24) as *mut *mut u16) = host.as_mut_ptr();
            *(uc.add(32) as *mut u32) = 32;
            assert_eq!(WinHttpCrackUrl(w("http://127.0.0.1/a").as_ptr(), 0, 0, uc), 1);
            assert_eq!(xl_nt::k32::wstr(host.as_ptr()), "127.0.0.1");
            assert_eq!(*(uc.add(36) as *const u16), 80);
            assert_eq!(WinHttpCrackUrl(w("ftp://x/").as_ptr(), 0, 0, uc), 0);
            assert_eq!(WinHttpCrackUrl(w("nonsense").as_ptr(), 0, 0, uc), 0);
        }
    }
}
