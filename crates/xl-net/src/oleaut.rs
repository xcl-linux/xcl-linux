//! BSTRs: UTF-16, NUL-terminated, with the byte length in the `u32` just
//! before the pointer. The block starts 8 bytes before the string so the
//! characters stay 8-byte aligned.

const HEADER: usize = 8;

/// A BSTR of `bytes` bytes, copied from `src` (or zeroed), NUL-terminated.
unsafe fn alloc(src: *const u8, bytes: usize) -> *mut u16 {
    let Ok(len) = u32::try_from(bytes) else { return std::ptr::null_mut() };
    // SAFETY: a fresh block; `src` has `bytes` readable bytes when not null.
    unsafe {
        let p = libc::calloc(1, HEADER + bytes + 2) as *mut u8;
        if p.is_null() {
            return std::ptr::null_mut();
        }
        *(p.add(HEADER - 4) as *mut u32) = len;
        if !src.is_null() {
            std::ptr::copy_nonoverlapping(src, p.add(HEADER), bytes);
        }
        p.add(HEADER) as *mut u16
    }
}

pub unsafe extern "win64" fn SysAllocString(s: *const u16) -> *mut u16 {
    if s.is_null() {
        return std::ptr::null_mut();
    }
    // SAFETY: a NUL-terminated string.
    unsafe { alloc(s as *const u8, xl_nt::k32::wlen(s) * 2) }
}

pub unsafe extern "win64" fn SysAllocStringLen(s: *const u16, len: u32) -> *mut u16 {
    // SAFETY: `len` characters from `s`, or none.
    unsafe { alloc(s as *const u8, len as usize * 2) }
}

pub unsafe extern "win64" fn SysAllocStringByteLen(s: *const u8, len: u32) -> *mut u16 {
    // SAFETY: `len` bytes from `s`, or none.
    unsafe { alloc(s, len as usize) }
}

pub unsafe extern "win64" fn SysFreeString(b: *mut u16) {
    if !b.is_null() {
        // SAFETY: a BSTR of ours.
        unsafe { libc::free((b as *mut u8).sub(HEADER) as *mut _) };
    }
}

pub unsafe extern "win64" fn SysStringByteLen(b: *const u16) -> u32 {
    // SAFETY: a BSTR of ours, or null.
    if b.is_null() { 0 } else { unsafe { *((b as *const u8).sub(4) as *const u32) } }
}

pub unsafe extern "win64" fn SysStringLen(b: *const u16) -> u32 {
    // SAFETY: as above.
    unsafe { SysStringByteLen(b) / 2 }
}

pub fn exports() -> Vec<xl_nt::exports::Export> {
    let mut v = crate::ex!(SysAllocString, SysAllocStringLen, SysAllocStringByteLen, SysFreeString, SysStringByteLen, SysStringLen);
    let by: std::collections::HashMap<_, _> = v.iter().copied().collect();
    for (o, n) in [
        ("#2", "SysAllocString"),
        ("#4", "SysAllocStringLen"),
        ("#6", "SysFreeString"),
        ("#7", "SysStringLen"),
        ("#149", "SysStringByteLen"),
        ("#150", "SysAllocStringByteLen"),
    ] {
        v.push((o, by[n]));
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bstr_round_trip() {
        let src = xl_nt::k32::wide("héllo");
        // SAFETY: our strings and BSTRs.
        unsafe {
            let b = SysAllocString(src.as_ptr());
            assert_eq!(SysStringLen(b), 5);
            assert_eq!(SysStringByteLen(b), 10);
            assert_eq!(*((b as *const u8).sub(4) as *const u32), 10);
            assert_eq!(xl_nt::k32::wstr(b), "héllo");
            assert_eq!(b as usize % 8, 0);
            SysFreeString(b);

            let b = SysAllocStringLen(src.as_ptr(), 2);
            assert_eq!(SysStringLen(b), 2);
            assert_eq!(xl_nt::k32::wstr(b), "hé");
            SysFreeString(b);

            let b = SysAllocStringLen(std::ptr::null(), 3);
            assert_eq!(SysStringLen(b), 3);
            assert_eq!(*b.add(3), 0);
            SysFreeString(b);

            assert!(SysAllocString(std::ptr::null()).is_null());
            assert_eq!(SysStringLen(std::ptr::null()), 0);
            SysFreeString(std::ptr::null_mut());
        }
    }
}
