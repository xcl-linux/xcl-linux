//! `bcrypt`: algorithm handles and `BCryptGenRandom` on `getrandom(2)`.
//! `crypt32`: certificate stores that are always empty, and
//! `CryptStringToBinaryW` (base64, PEM headers, hex).

use crate::set_last_error;

const STATUS_SUCCESS: u32 = 0;
const STATUS_INVALID_HANDLE: u32 = 0xC000_0008;
const STATUS_INVALID_PARAMETER: u32 = 0xC000_000D;
const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 2;
const CRYPT_E_NOT_FOUND: u32 = 0x8009_2004;
const ERROR_INVALID_DATA: u32 = 13;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_MORE_DATA: u32 = 234;

/// Live handles of ours (algorithm providers and stores): plain numbers.
static LIVE: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0x00B0_0000);

fn new_handle() -> usize {
    let h = NEXT.fetch_add(0x10, std::sync::atomic::Ordering::Relaxed);
    LIVE.lock().unwrap_or_else(|e| e.into_inner()).push(h);
    h
}

fn live(h: usize) -> bool {
    LIVE.lock().unwrap_or_else(|e| e.into_inner()).contains(&h)
}

fn close(h: usize) -> bool {
    let mut l = LIVE.lock().unwrap_or_else(|e| e.into_inner());
    l.iter().position(|&x| x == h).map(|i| l.swap_remove(i)).is_some()
}

fn fill_random(buf: &mut [u8]) {
    let mut done = 0;
    while done < buf.len() {
        // SAFETY: the rest of our buffer.
        let r = unsafe { libc::getrandom(buf[done..].as_mut_ptr() as *mut _, buf.len() - done, 0) };
        if r > 0 {
            done += r as usize;
        }
    }
}

/// Any algorithm opens; only the RNG is used by what the title imports.
pub unsafe extern "win64" fn BCryptOpenAlgorithmProvider(out: *mut usize, id: *const u16, _imp: *const u16, _flags: u32) -> u32 {
    if out.is_null() || id.is_null() {
        return STATUS_INVALID_PARAMETER;
    }
    // SAFETY: the caller's out parameter.
    unsafe { *out = new_handle() };
    STATUS_SUCCESS
}

pub extern "win64" fn BCryptCloseAlgorithmProvider(h: usize, _flags: u32) -> u32 {
    if close(h) { STATUS_SUCCESS } else { STATUS_INVALID_HANDLE }
}

pub unsafe extern "win64" fn BCryptGenRandom(h: usize, buf: *mut u8, len: u32, flags: u32) -> u32 {
    if flags & BCRYPT_USE_SYSTEM_PREFERRED_RNG == 0 && !live(h) {
        return STATUS_INVALID_HANDLE;
    }
    if buf.is_null() && len > 0 {
        return STATUS_INVALID_PARAMETER;
    }
    if len > 0 {
        // SAFETY: the caller's buffer of `len` bytes.
        fill_random(unsafe { std::slice::from_raw_parts_mut(buf, len as usize) });
    }
    STATUS_SUCCESS
}

// --- crypt32 ----------------------------------------------------------------------

pub unsafe extern "win64" fn CertOpenStore(_provider: usize, _enc: u32, _prov: usize, _flags: u32, _para: usize) -> usize {
    new_handle()
}

pub unsafe extern "win64" fn CertOpenSystemStoreW(_prov: usize, _name: *const u16) -> usize {
    new_handle()
}

pub extern "win64" fn CertCloseStore(h: usize, _flags: u32) -> u32 {
    close(h);
    1
}

pub unsafe extern "win64" fn CertFindCertificateInStore(_store: usize, _enc: u32, _ff: u32, _ft: u32, _para: usize, _prev: usize) -> usize {
    set_last_error(CRYPT_E_NOT_FOUND);
    0
}

pub unsafe extern "win64" fn CertFindChainInStore(_store: usize, _enc: u32, _ff: u32, _ft: u32, _para: usize, _prev: usize) -> usize {
    set_last_error(CRYPT_E_NOT_FOUND);
    0
}

pub extern "win64" fn CertFreeCertificateChain(_chain: usize) {}

pub extern "win64" fn CertFreeCertificateContext(_ctx: usize) -> u32 {
    1
}

fn b64_val(c: u16) -> Option<u8> {
    Some(match c {
        0x41..=0x5a => c - 0x41,
        0x61..=0x7a => c - 0x61 + 26,
        0x30..=0x39 => c - 0x30 + 52,
        0x2b | 0x2d => 62,
        0x2f | 0x5f => 63,
        _ => return None,
    } as u8)
}

fn is_space(c: u16) -> bool {
    matches!(c, 0x20 | 0x09 | 0x0a | 0x0d)
}

/// Base64, whitespace ignored, `=` padding optional.
fn base64(s: &[u16]) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let (mut acc, mut bits, mut pad) = (0u32, 0, false);
    for &c in s.iter().filter(|&&c| !is_space(c)) {
        if c == 0x3d {
            pad = true;
            continue;
        }
        if pad {
            return None;
        }
        acc = (acc << 6) | b64_val(c)? as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    Some(out)
}

/// The text between `-----BEGIN ...-----` and `-----END`, and where it starts.
fn strip_header(s: &[u16]) -> Option<(&[u16], usize)> {
    let t = String::from_utf16_lossy(s);
    let begin = t.find("-----BEGIN ")?;
    let body = begin + t[begin + 11..].find("-----")? + 11 + 5;
    let end = body + t[body..].find("-----END")?;
    // ASCII headers: byte offsets are unit offsets.
    t.is_ascii().then(|| (&s[body..end], begin))
}

/// Hex pairs; whitespace ignored.
fn hex(s: &[u16]) -> Option<Vec<u8>> {
    let d: Vec<u8> = s
        .iter()
        .filter(|&&c| !is_space(c))
        .map(|&c| char::from_u32(c as u32).and_then(|c| c.to_digit(16)).map(|v| v as u8))
        .collect::<Option<_>>()?;
    d.len().is_multiple_of(2).then(|| d.chunks(2).map(|p| p[0] << 4 | p[1]).collect())
}

/// Decodes per the `CRYPT_STRING_*` type: `(bytes, chars skipped, type used)`.
fn decode(s: &[u16], kind: u32) -> Option<(Vec<u8>, usize, u32)> {
    let header = |k| strip_header(s).and_then(|(b, skip)| Some((base64(b)?, skip, k)));
    let plain = |k| base64(s).map(|v| (v, 0, k));
    let binary = || (s.iter().flat_map(|c| c.to_le_bytes()).collect(), 0, 2);
    match kind {
        0 | 3 | 9 => header(kind),
        1 => plain(1),
        2 => Some(binary()),
        4 | 0xc => hex(s).map(|v| (v, 0, kind)),
        6 => header(0).or_else(|| plain(1)),
        7 => header(0).or_else(|| plain(1)).or_else(|| Some(binary())),
        8 => hex(s).map(|v| (v, 0, 4)),
        _ => None,
    }
}

pub unsafe extern "win64" fn CryptStringToBinaryW(
    s: *const u16,
    cch: u32,
    flags: u32,
    out: *mut u8,
    out_len: *mut u32,
    skip: *mut u32,
    used: *mut u32,
) -> u32 {
    if s.is_null() || out_len.is_null() {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    // SAFETY: the caller's string of `cch` units, or NUL-terminated.
    let text = unsafe { std::slice::from_raw_parts(s, if cch == 0 { xl_nt::k32::wlen(s) } else { cch as usize }) };
    let Some((bytes, skipped, kind)) = decode(text, flags & 0xffff) else {
        set_last_error(ERROR_INVALID_DATA);
        return 0;
    };
    // SAFETY: the caller's out parameters and buffer of `*out_len` bytes.
    unsafe {
        if !skip.is_null() {
            *skip = skipped as u32;
        }
        if !used.is_null() {
            *used = kind;
        }
        if out.is_null() {
            *out_len = bytes.len() as u32;
            return 1;
        }
        if (*out_len as usize) < bytes.len() {
            *out_len = bytes.len() as u32;
            set_last_error(ERROR_MORE_DATA);
            return 0;
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), out, bytes.len());
        *out_len = bytes.len() as u32;
    }
    1
}

pub fn bcrypt_exports() -> Vec<xl_nt::exports::Export> {
    crate::ex!(BCryptOpenAlgorithmProvider, BCryptCloseAlgorithmProvider, BCryptGenRandom)
}

pub fn crypt32_exports() -> Vec<xl_nt::exports::Export> {
    crate::ex!(
        CertOpenStore, CertOpenSystemStoreW, CertCloseStore, CertFindCertificateInStore, CertFindChainInStore,
        CertFreeCertificateChain, CertFreeCertificateContext, CryptStringToBinaryW,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(s: &str) -> Vec<u16> {
        xl_nt::k32::wide(s)
    }

    fn decode_w(s: &str, flags: u32) -> Option<(Vec<u8>, u32, u32)> {
        let t = w(s);
        let (mut n, mut skip, mut used) = (0u32, 0u32, 0u32);
        // SAFETY: our buffers.
        unsafe {
            if CryptStringToBinaryW(t.as_ptr(), 0, flags, std::ptr::null_mut(), &mut n, &mut skip, &mut used) == 0 {
                return None;
            }
            let mut out = vec![0u8; n as usize];
            if n > 0 {
                let mut small = n - 1;
                assert_eq!(CryptStringToBinaryW(t.as_ptr(), 0, flags, out.as_mut_ptr(), &mut small, std::ptr::null_mut(), std::ptr::null_mut()), 0);
                assert_eq!(crate::last_error(), ERROR_MORE_DATA);
            }
            assert_eq!(CryptStringToBinaryW(t.as_ptr(), 0, flags, out.as_mut_ptr(), &mut n, std::ptr::null_mut(), std::ptr::null_mut()), 1);
            Some((out, skip, used))
        }
    }

    #[test]
    fn crypt_string_to_binary() {
        assert_eq!(decode_w("SGVsbG8sIHdvcmxkIQ==", 1).unwrap().0, b"Hello, world!");
        assert_eq!(decode_w("SGVs\r\nbG8", 1).unwrap().0, b"Hello");
        assert!(decode_w("SGV*bG8", 1).is_none());
        let pem = "junk\n-----BEGIN CERTIFICATE-----\nAAEC\n/w==\n-----END CERTIFICATE-----\n";
        let (b, skip, used) = decode_w(pem, 0).unwrap();
        assert_eq!(b, [0, 1, 2, 0xff]);
        assert_eq!(skip, 5);
        assert_eq!(used, 0);
        assert_eq!(decode_w(pem, 6).unwrap().0, [0, 1, 2, 0xff]);
        assert_eq!(decode_w("AAEC", 6).unwrap().2, 1);
        assert_eq!(decode_w("de ad BE EF", 4).unwrap().0, [0xde, 0xad, 0xbe, 0xef]);
        assert!(decode_w("abc", 0xc).is_none());
    }

    #[test]
    fn gen_random() {
        let mut a = [0u8; 64];
        let mut b = [0u8; 64];
        // SAFETY: our buffers and handle.
        unsafe {
            assert_eq!(BCryptGenRandom(0, a.as_mut_ptr(), 64, BCRYPT_USE_SYSTEM_PREFERRED_RNG), 0);
            assert_eq!(BCryptGenRandom(0, a.as_mut_ptr(), 64, 0), STATUS_INVALID_HANDLE);
            let mut h = 0usize;
            assert_eq!(BCryptOpenAlgorithmProvider(&mut h, w("RNG").as_ptr(), std::ptr::null(), 0), 0);
            assert_eq!(BCryptGenRandom(h, b.as_mut_ptr(), 64, 0), 0);
            assert_eq!(BCryptCloseAlgorithmProvider(h, 0), 0);
        }
        assert_ne!(a, [0; 64]);
        assert_ne!(a, b);
    }

    #[test]
    fn stores_are_empty() {
        // SAFETY: no pointers dereferenced.
        unsafe {
            let s = CertOpenSystemStoreW(0, w("ROOT").as_ptr());
            assert_ne!(s, 0);
            assert_eq!(CertFindCertificateInStore(s, 1, 0, 0, 0, 0), 0);
            assert_eq!(crate::last_error(), CRYPT_E_NOT_FOUND);
            assert_eq!(CertFindChainInStore(s, 1, 0, 1, 0, 0), 0);
            assert_eq!(CertCloseStore(s, 0), 1);
        }
    }
}
