//! The network-ish DLLs a title imports, for a console without a network
//! cable: Winsock (`ws2_32`) on real Linux sockets that reach loopback only,
//! WinHTTP that cannot connect anywhere else, `bcrypt`'s random numbers,
//! empty certificate stores (`crypt32`), BSTRs (`oleaut32`) and a Media
//! Foundation that starts but has no sources (`mfplat`, `mfreadwrite`).

#![allow(non_snake_case, clippy::missing_safety_doc, clippy::not_unsafe_ptr_arg_deref, clippy::too_many_arguments)]

pub mod crypt;
pub mod mf;
pub mod oleaut;
pub mod winhttp;
pub mod ws2;

/// `(name, address)` pairs from function names.
macro_rules! ex {
    ($($f:ident),* $(,)?) => { vec![$((stringify!($f), $f as *const () as usize)),*] };
}
pub(crate) use ex;

/// Registers every family of this crate.
pub fn register() {
    static DONE: std::sync::Once = std::sync::Once::new();
    DONE.call_once(|| {
        xl_nt::exports::register("ws2_32", ws2::exports());
        xl_nt::exports::register("winhttp", winhttp::exports());
        xl_nt::exports::register("bcrypt", crypt::bcrypt_exports());
        xl_nt::exports::register("crypt32", crypt::crypt32_exports());
        xl_nt::exports::register("oleaut32", oleaut::exports());
        xl_nt::exports::register("mfplat", mf::mfplat_exports());
        xl_nt::exports::register("mfreadwrite", mf::mfreadwrite_exports());
    });
}

thread_local! {
    /// The last error of a thread without a TEB (our own tests).
    static LAST: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// `SetLastError` (also `WSASetLastError`: on Windows they are one value).
pub(crate) fn set_last_error(e: u32) {
    LAST.with(|l| l.set(e));
    xl_nt::teb::set_last_error(e);
}

pub(crate) fn last_error() -> u32 {
    if xl_nt::teb::current() != 0 { xl_nt::teb::last_error() } else { LAST.with(|l| l.get()) }
}

/// A NUL-terminated UTF-16 string, or `None` for null.
pub(crate) fn wide_opt(p: *const u16) -> Option<String> {
    // SAFETY: the title passes a NUL-terminated string or null.
    (!p.is_null()).then(|| unsafe { xl_nt::k32::wstr(p) })
}

/// A NUL-terminated byte string, or `None` for null.
pub(crate) fn ansi_opt(p: *const u8) -> Option<String> {
    // SAFETY: the title passes a NUL-terminated string or null.
    (!p.is_null()).then(|| unsafe { xl_nt::k32::astr(p) })
}

/// Logs `what` for `detail` the first time.
pub(crate) fn once(what: &'static str, detail: String) {
    static SEEN: std::sync::Mutex<Vec<(&str, String)>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.iter().any(|(w, d)| *w == what && *d == detail) {
        if seen.len() < 64 {
            eprintln!("xel-linux: {what}: {detail}");
        }
        seen.push((what, detail));
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_family_is_registered() {
        super::register();
        for (dll, name) in [
            ("WS2_32.dll", "#23"),
            ("ws2_32.dll", "getaddrinfo"),
            ("winhttp.dll", "WinHttpCrackUrl"),
            ("bcrypt.dll", "BCryptGenRandom"),
            ("crypt32.dll", "CryptStringToBinaryW"),
            ("OLEAUT32.dll", "#6"),
            ("mfplat.dll", "MFCreateSourceResolver"),
            ("mfreadwrite.dll", "MFCreateSourceReaderFromMediaSource"),
        ] {
            assert!(xl_nt::exports::lookup(dll, name).is_some(), "{dll}!{name}");
        }
    }
}
