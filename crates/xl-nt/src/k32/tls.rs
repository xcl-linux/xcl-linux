//! Last error, TLS slots (in the TEB, as titles read them inline) and FLS
//! (per thread, with destructors run at thread exit).

#![allow(non_snake_case)]

use std::cell::RefCell;
use std::sync::Mutex;

use crate::teb;

pub extern "win64" fn GetLastError() -> u32 {
    teb::last_error()
}

pub extern "win64" fn SetLastError(e: u32) {
    teb::set_last_error(e)
}

const TLS_OUT_OF_INDEXES: u32 = u32::MAX;
const TLS_TOTAL: usize = teb::TLS_SLOTS + teb::TLS_EXPANSION_SLOTS;

static TLS_USED: Mutex<[bool; TLS_TOTAL]> = Mutex::new([false; TLS_TOTAL]);

fn slot_ptr(i: usize) -> *mut usize {
    let t = teb::enter();
    if i < teb::TLS_SLOTS {
        (t + teb::TEB_TLS_SLOTS + i * 8) as *mut usize
    } else {
        // SAFETY: our TEB; the expansion array is made with it.
        let exp = unsafe { teb::read::<u64>(t, teb::TEB_TLS_EXPANSION) } as usize;
        (exp + (i - teb::TLS_SLOTS) * 8) as *mut usize
    }
}

pub extern "win64" fn TlsAlloc() -> u32 {
    let mut used = TLS_USED.lock().unwrap();
    match used.iter().position(|u| !u) {
        Some(i) => {
            used[i] = true;
            i as u32
        }
        None => {
            teb::set_last_error(259);
            TLS_OUT_OF_INDEXES
        }
    }
}

pub extern "win64" fn TlsFree(i: u32) -> u32 {
    let mut used = TLS_USED.lock().unwrap();
    match used.get_mut(i as usize) {
        Some(u) if *u => {
            *u = false;
            1
        }
        _ => {
            teb::set_last_error(87);
            0
        }
    }
}

pub extern "win64" fn TlsGetValue(i: u32) -> usize {
    if i as usize >= TLS_TOTAL {
        teb::set_last_error(87);
        return 0;
    }
    teb::set_last_error(0);
    // SAFETY: a slot of our TEB.
    unsafe { *slot_ptr(i as usize) }
}

pub extern "win64" fn TlsSetValue(i: u32, v: usize) -> u32 {
    if i as usize >= TLS_TOTAL {
        teb::set_last_error(87);
        return 0;
    }
    // SAFETY: a slot of our TEB.
    unsafe { *slot_ptr(i as usize) = v };
    1
}

// --- FLS -----------------------------------------------------------------------

const FLS_MAX: usize = 4096;
/// Per index: in use, and its destructor.
static FLS: Mutex<Vec<Option<usize>>> = Mutex::new(Vec::new());

thread_local! {
    static FLS_VALUES: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

pub extern "win64" fn FlsAlloc(callback: usize) -> u32 {
    let mut f = FLS.lock().unwrap();
    // Index 0 is never handed out (as on Windows, where it is reserved).
    if f.is_empty() {
        f.push(Some(0));
    }
    if f.len() >= FLS_MAX {
        teb::set_last_error(259);
        return TLS_OUT_OF_INDEXES;
    }
    f.push(Some(callback));
    (f.len() - 1) as u32
}

pub extern "win64" fn FlsFree(i: u32) -> u32 {
    let cb = {
        let mut f = FLS.lock().unwrap();
        match f.get_mut(i as usize) {
            Some(slot @ Some(_)) if i != 0 => slot.take().unwrap(),
            _ => {
                teb::set_last_error(87);
                return 0;
            }
        }
    };
    let v = FlsGetValue(i);
    if cb != 0 && v != 0 {
        // SAFETY: `PFLS_CALLBACK_FUNCTION`.
        let f: extern "win64" fn(usize) = unsafe { std::mem::transmute(cb) };
        f(v);
    }
    FlsSetValue(i, 0);
    1
}

pub extern "win64" fn FlsGetValue(i: u32) -> usize {
    teb::set_last_error(0);
    FLS_VALUES.with(|v| v.borrow().get(i as usize).copied().unwrap_or(0))
}

pub extern "win64" fn FlsSetValue(i: u32, value: usize) -> u32 {
    if i as usize >= FLS_MAX {
        teb::set_last_error(87);
        return 0;
    }
    FLS_VALUES.with(|v| {
        let mut v = v.borrow_mut();
        if v.len() <= i as usize {
            v.resize(i as usize + 1, 0);
        }
        v[i as usize] = value;
    });
    1
}

/// Runs the FLS destructors for the calling thread's values (thread exit).
pub fn run_fls_callbacks() {
    let values = FLS_VALUES.with(|v| std::mem::take(&mut *v.borrow_mut()));
    let callbacks: Vec<Option<usize>> = FLS.lock().unwrap().clone();
    for (i, &v) in values.iter().enumerate() {
        if v == 0 || i == 0 {
            continue;
        }
        if let Some(Some(cb)) = callbacks.get(i)
            && *cb != 0
        {
            // SAFETY: as in `FlsFree`.
            let f: extern "win64" fn(usize) = unsafe { std::mem::transmute(*cb) };
            f(v);
        }
    }
}
