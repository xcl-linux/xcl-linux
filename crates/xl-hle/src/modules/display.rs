//! The display and what the system shell does for a title: HDR mode, screen
//! timeout deferrals, launching URIs, screenshots.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::{c_char, c_void};

use super::xgameruntime::{
    Guid, HRESULT, Interface, Methods, NOT_SUPPORTED, Object, add_ref, missing, put, text,
};

/// HDR mode; asked for with this interface id since 2020.
pub(crate) const HDR_PROVIDER: Guid = Guid::new(
    0x03f0_fe74,
    0xfdd9,
    0x4e5c,
    [0xb6, 0x30, 0xf9, 0x33, 0x9c, 0x47, 0xac, 0xc5],
);
pub(crate) const HDR_IID: Guid = Guid::new(
    0x35f0_7670,
    0x706e,
    0x4bfb,
    [0x94, 0x76, 0x09, 0x07, 0x98, 0xc5, 0xeb, 0xf3],
);
/// Launching URIs and screen timeout deferrals; the interface id is the
/// provider's.
pub(crate) const SHELL: Guid = Guid::new(
    0x1b33_9674,
    0x328d,
    0x4283,
    [0xa2, 0x00, 0x31, 0x71, 0xf1, 0x8d, 0x36, 0x39],
);
/// Screenshots and clips.
pub(crate) const CAPTURE_PROVIDER: Guid = Guid::new(
    0xa4f1_aee2,
    0x4bf1,
    0x4485,
    [0xb0, 0x08, 0xa7, 0xc2, 0x6d, 0x52, 0xac, 0x27],
);
/// As the title (2026) asks for it; it calls 0x28 (take a
/// screenshot) with the public API's arguments.
pub(crate) const CAPTURE_IID_2026: Guid = Guid::new(
    0x22e6_72d7,
    0xb4e3,
    0x406c,
    [0xbd, 0x50, 0x8f, 0x0d, 0x25, 0x23, 0x6f, 0x9e],
);

pub(crate) static HDR_OBJECT: Object = Object::new("hdr", &HDR_VTABLE);
pub(crate) static SHELL_OBJECT: Object = Object::new("shell", &SHELL_VTABLE);
pub(crate) static CAPTURE_OBJECT: Object = Object::new("capture", &CAPTURE_VTABLE);

pub(crate) const INTERFACES: &[Interface] = &[
    (HDR_PROVIDER, HDR_IID, &HDR_OBJECT),
    (SHELL, SHELL, &SHELL_OBJECT),
    (CAPTURE_PROVIDER, CAPTURE_IID_2026, &CAPTURE_OBJECT),
];

type This = *const Object;

/// Whether the title is told HDR is on (`VICTORY_HDR=1`; asked once, at
/// the start): the host swap chain then presents what it renders as HDR10
/// (`victory_gpu`, the same variable).
pub(crate) fn hdr_on() -> bool {
    std::env::var_os("VICTORY_HDR").is_some_and(|v| v == "1")
}

/// The display's tone-mapping luminance told to the title, in nits:
/// least, most, most over the whole frame (`VICTORY_HDR_NITS`, 1000, the
/// most; `VICTORY_HDR_FULL_NITS`, the same, the whole frame;
/// `VICTORY_HDR_MIN_NITS`, 0).
pub(crate) fn hdr_nits() -> [f32; 3] {
    let get = |name: &str, or: f32| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(or)
    };
    let most = get("VICTORY_HDR_NITS", 1000.0);
    [
        get("VICTORY_HDR_MIN_NITS", 0.0),
        most,
        get("VICTORY_HDR_FULL_NITS", most),
    ]
}

/// `XDisplayTryEnableHdrMode`: 1 enabled (`VICTORY_HDR=1`, with the
/// luminance of [`hdr_nits`] in `info`, an `XDisplayHdrModeInfo` of three
/// floats), else 2 disabled: we present in SDR, so the title renders SDR.
extern "win64" fn try_enable_hdr(_: This, preference: u32, info: *mut c_void) -> u32 {
    if !hdr_on() {
        tracing::info!(
            preference,
            "HDR mode: disabled (SDR presentation; VICTORY_HDR=1: HDR10)"
        );
        return 2;
    }
    let nits = hdr_nits();
    if !info.is_null() {
        // SAFETY: the title's `XDisplayHdrModeInfo`, three floats.
        unsafe { info.cast::<[f32; 3]>().write_unaligned(nits) };
    }
    tracing::info!(
        preference,
        ?nits,
        "HDR mode: enabled (VICTORY_HDR=1; the host presents HDR10)"
    );
    1
}

/// Nothing launches URIs for the title: no store, browser or console app
/// exists here, and the console's are online services.
extern "win64" fn launch_uri(_: This, _user: *const c_void, uri: *const c_char) -> HRESULT {
    tracing::info!(uri = text(uri).unwrap_or_default(), "URI not launched");
    NOT_SUPPORTED
}

/// A deferral keeps the host display on, as on the console, through a
/// power request; the handle is that request.
#[cfg(windows)]
extern "win64" fn acquire_deferral(_: This, out: *mut *mut c_void) -> HRESULT {
    use windows_sys::Win32::System::Power::{
        PowerCreateRequest, PowerRequestDisplayRequired, PowerSetRequest,
    };
    use windows_sys::Win32::System::Threading::{
        POWER_REQUEST_CONTEXT_SIMPLE_STRING, REASON_CONTEXT,
    };
    if out.is_null() {
        return super::xasync::E_INVALIDARG;
    }
    let mut reason: Vec<u16> = "Title display deferral\0".encode_utf16().collect();
    let mut context = REASON_CONTEXT {
        Flags: POWER_REQUEST_CONTEXT_SIMPLE_STRING,
        ..Default::default()
    };
    context.Reason.SimpleReasonString = reason.as_mut_ptr();
    // SAFETY: a valid context; the string is copied by the call.
    let request = unsafe { PowerCreateRequest(&context) };
    if request as isize == -1 {
        return last_error();
    }
    // SAFETY: the request we just created.
    if unsafe { PowerSetRequest(request, PowerRequestDisplayRequired) } == 0 {
        let hr = last_error();
        // SAFETY: as above; not handed out.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(request) };
        return hr;
    }
    put(out, request)
}

#[cfg(windows)]
extern "win64" fn close_deferral(_: This, handle: *mut c_void) {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Power::{PowerClearRequest, PowerRequestDisplayRequired};
    if !handle.is_null() {
        // SAFETY: a request from `acquire_deferral`.
        unsafe {
            PowerClearRequest(handle, PowerRequestDisplayRequired);
            CloseHandle(handle);
        }
    }
}

#[cfg(windows)]
fn last_error() -> HRESULT {
    // SAFETY: no preconditions.
    let code = unsafe { windows_sys::Win32::Foundation::GetLastError() };
    (0x8007_0000 | (code & 0xffff)) as i32
}

// shortcut: screenshots fail as if capture were unavailable. Taking one needs
// a hook in the GPU side: the last presented frame read back as BGRA8 (size,
// row pitch, bytes) on request, e.g. `crate::gpu::last_frame() ->
// Option<Frame>`, copied from the back buffer after `PresentX`.
extern "win64" fn take_screenshot(_: This, _user: *const c_void, _result: *mut c_void) -> HRESULT {
    tracing::info!("screenshot not taken");
    NOT_SUPPORTED
}

static HDR_VTABLE: Methods<5> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),
    try_enable_hdr as *const (), // 0x20
]);

#[cfg(windows)]
static SHELL_VTABLE: Methods<6> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    launch_uri as *const (),       // 0x18
    acquire_deferral as *const (), // 0x20
    close_deferral as *const (),   // 0x28
]);
/// The title calls 0x20 and 0x28 too (at the world's load): with four
/// methods its call at 0x20 read past the table and went to whatever came
/// after it (run 38).
#[cfg(not(windows))]
static SHELL_VTABLE: Methods<6> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    launch_uri as *const (),       // 0x18
    acquire_deferral as *const (), // 0x20
    close_deferral as *const (),   // 0x28
]);

/// A screen timeout deferral (Linux): granted; the handle stands for it and
/// keeps nothing on (the game's window is on screen while it plays).
#[cfg(not(windows))]
extern "win64" fn acquire_deferral(_: This, out: *mut *mut c_void) -> HRESULT {
    if out.is_null() {
        return super::xasync::E_INVALIDARG;
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| tracing::info!("display: a screen timeout deferral granted"));
    put(out, std::ptr::dangling_mut::<c_void>())
}

#[cfg(not(windows))]
extern "win64" fn close_deferral(_: This, _handle: *mut c_void) {}

static CAPTURE_VTABLE: Methods<6> = Methods([
    missing::<0> as *const (),
    add_ref as *const (),
    add_ref as *const (),
    missing::<3> as *const (),    // 0x18 diagnostic screenshot
    missing::<4> as *const (),    // 0x20 diagnostic clip
    take_screenshot as *const (), // 0x28
]);

#[cfg(all(test, not(windows)))]
mod linux_tests {
    use super::*;
    use crate::modules::xgameruntime::{S_OK, method};

    /// Every method the title calls is in the table: a deferral is granted
    /// and closed (run 38 died calling 0x20 past a four-method table).
    #[test]
    fn a_display_deferral_is_granted_and_closed() {
        type Acquire = extern "win64" fn(This, *mut *mut c_void) -> HRESULT;
        type Close = extern "win64" fn(This, *mut c_void);
        assert_eq!(SHELL_VTABLE.0.len(), 6);
        let mut handle = std::ptr::null_mut();
        assert_eq!(method::<Acquire>(&SHELL_OBJECT, 0x20)(&SHELL_OBJECT, &mut handle), S_OK);
        assert!(!handle.is_null());
        method::<Close>(&SHELL_OBJECT, 0x28)(&SHELL_OBJECT, handle);
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use crate::modules::xgameruntime::{S_OK, method};

    #[test]
    fn sdr_and_display_deferrals() {
        type Hdr = extern "win64" fn(This, u32, *mut c_void) -> u32;
        assert_eq!(
            method::<Hdr>(&HDR_OBJECT, 0x20)(&HDR_OBJECT, 0, std::ptr::null_mut()),
            2
        );
        type Acquire = extern "win64" fn(This, *mut *mut c_void) -> HRESULT;
        type Close = extern "win64" fn(This, *mut c_void);
        let mut handle = std::ptr::null_mut();
        match method::<Acquire>(&SHELL_OBJECT, 0x20)(&SHELL_OBJECT, &mut handle) {
            S_OK => {
                assert!(!handle.is_null());
                method::<Close>(&SHELL_OBJECT, 0x28)(&SHELL_OBJECT, handle);
            }
            // Windows can reject display power requests on some hosts.
            NOT_SUPPORTED => assert!(handle.is_null()),
            hr => panic!("unexpected display deferral HRESULT {:#010x}", hr as u32),
        }
    }
}
