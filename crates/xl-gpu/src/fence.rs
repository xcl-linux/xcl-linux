//! Fences: a 64-bit value and the events waiting for it. Nothing runs on a
//! GPU yet, so only signals (the title's, later our queues') move one.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::object::{self, E_NOTIMPL, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

pub(crate) const FENCE_IIDS: [Iid; 5] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    // ID3D12Fence1.
    guid(
        0x433685fe,
        0xe22b,
        0x4ca0,
        [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Fence {
    object: Object,
    /// Titles also read it straight from memory, at the fence's GPU
    /// address.
    value: AtomicU64,
    flags: u32,
    /// Events to set once the value reaches theirs (handles as integers).
    waiters: Mutex<Vec<(u64, usize)>>,
}

fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: called from fence methods only.
    unsafe { &*this.cast::<Fence>() }
}

pub(crate) extern "win64" fn create(
    _: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(initial, flags, "fence");
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        value: AtomicU64::new(initial),
        flags,
        waiters: Mutex::new(Vec::new()),
    });
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

fn set_event(event: usize) {
    #[cfg(windows)]
    // SAFETY: the title passed an event handle.
    unsafe {
        windows_sys::Win32::System::Threading::SetEvent(event as *mut c_void)
    };
    // xl-nt's events: a title waiting on one is woken.
    #[cfg(not(windows))]
    if event != 0 {
        xl_nt::k32::sync::SetEvent(event);
    }
}

extern "win64" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        FENCE,
        iid,
        object::is(iid, &FENCE_IIDS).then_some(this),
        out,
    )
}
extern "win64" fn release(this: This) -> u32 {
    object::release_boxed::<Fence>(this)
}
pub(crate) extern "win64" fn completed(this: This) -> u64 {
    fence(this).value.load(Ordering::Acquire)
}
/// The title's `GetCompletedValue`.
extern "win64" fn completed_called(this: This) -> u64 {
    let value = completed(this);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::polled(this as usize, value);
    value
}
extern "win64" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    let fence = fence(this);
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(not(windows))]
    crate::vk::timing::event(if fence.value.load(Ordering::Acquire) >= value { "title: event asked for a fence value reached, fence, value" } else { "title: event asked for a fence value NOT reached, fence, value" }, this as u64, value);
    #[cfg(not(windows))]
    if !event.is_null() {
        xl_nt::k32::sync::note_fence_event(event as usize);
    }
    if fence.value.load(Ordering::Acquire) >= value {
        if !event.is_null() {
            #[cfg(not(windows))]
            xl_nt::k32::sync::signalling_as(xl_nt::handles::Source::FenceReached, || set_event(event as usize));
            #[cfg(windows)]
            set_event(event as usize);
        }
        return S_OK;
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::told("an event asked for", this as usize, value);
    if event.is_null() {
        // The signal may be behind submissions on the card
        // (`crate::host::Flight`): they are settled, which sets it.
        #[cfg(windows)]
        {
            drop(waiters);
            crate::queue::before_sync();
            crate::host::settle_for_fence();
            if fence.value.load(Ordering::Acquire) >= value {
                return S_OK;
            }
        }
        #[cfg(not(windows))]
        {
            // Block until reached: the GPU's work before the signal is
            // still running (submissions do not wait for it).
            drop(waiters);
            let began = std::time::Instant::now();
            let reached = wait_reached(fence, value, std::time::Duration::from_secs(10));
            crate::vk::timing::fence_wait(began.elapsed());
            return if reached { S_OK } else { E_NOTIMPL };
        }
        // shortcut: a null event means "block until reached"; what could
        // reach it has run, so fail instead of hanging.
        #[cfg(windows)]
        {
            tracing::warn!(value, "blocking fence wait not implemented");
            return E_NOTIMPL;
        }
    }
    waiters.push((value, event as usize));
    #[cfg(not(windows))]
    {
        let mut asked = ASKED.lock().unwrap_or_else(|e| e.into_inner());
        // (Fences released with events still asked for leave theirs.)
        if asked.len() >= 1024 {
            asked.clear();
        }
        asked.push((this as usize, value, std::time::Instant::now()));
    }
    S_OK
}
/// Events asked for values not reached yet, and when: how long the title
/// may have waited for each is on the frame-rate lines
/// (`vk::timing::fence_wait`).
#[cfg(not(windows))]
static ASKED: Mutex<Vec<(usize, u64, std::time::Instant)>> = Mutex::new(Vec::new());
/// Woken at every fence set, for threads blocked on a fence value.
#[cfg(not(windows))]
static GATE: (std::sync::Mutex<()>, std::sync::Condvar) = (std::sync::Mutex::new(()), std::sync::Condvar::new());

/// Blocks until `fence` reaches `value` (false: not within `limit`).
#[cfg(not(windows))]
fn wait_reached(fence: &Fence, value: u64, limit: std::time::Duration) -> bool {
    let end = std::time::Instant::now() + limit;
    let mut gate = GATE.0.lock().unwrap_or_else(|e| e.into_inner());
    while fence.value.load(Ordering::Acquire) < value {
        let now = std::time::Instant::now();
        if now >= end {
            tracing::warn!(value, "a blocking fence wait was not reached in time");
            return false;
        }
        gate = GATE.1.wait_timeout(gate, end - now).unwrap_or_else(|e| e.into_inner()).0;
    }
    true
}

/// The title's blocking wait (`SetEventOnCompletion` with no event).
#[cfg(test)]
pub(crate) fn block_until(this: This, value: u64) -> HRESULT {
    set_event_on_completion(this, value, std::ptr::null_mut())
}

/// Moves the fence to `value` and sets the events that waited for it.
pub(crate) fn set(this: This, value: u64) {
    let fence = fence(this);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::told("a fence set", this as usize, value);
    let mut waiters = fence.waiters.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(not(windows))]
    crate::vk::timing::event("fence set, fence, value", this as u64, value);
    fence.value.store(value, Ordering::Release);
    // The title's fence waits sleeping on the value (`fencewait`).
    #[cfg(not(windows))]
    crate::fencewait::moved(&fence.value);
    waiters.retain(|&(wanted, event)| {
        let reached = wanted <= value;
        if reached {
            set_event(event);
        }
        !reached
    });
    drop(waiters);
    #[cfg(not(windows))]
    ASKED.lock().unwrap_or_else(|e| e.into_inner()).retain(|&(f, wanted, since)| {
        let reached = f == this as usize && wanted <= value;
        if reached {
            crate::vk::timing::fence_wait(since.elapsed());
        }
        !reached
    });
    #[cfg(not(windows))]
    {
        // Taken so a blocked thread is either before its check or waiting.
        drop(GATE.0.lock().unwrap_or_else(|e| e.into_inner()));
        GATE.1.notify_all();
    }
}
pub(crate) extern "win64" fn signal(this: This, value: u64) -> HRESULT {
    let _called = crate::timeline::span("a fence set");
    // The title's own `Signal` from the CPU, unless the GPU's completion
    // calls it (`vk::completion`, which says so first).
    #[cfg(not(windows))]
    xl_nt::k32::sync::signalling_as(xl_nt::handles::Source::CpuFence, || set(this, value));
    #[cfg(windows)]
    set(this, value);
    // A queue may stand at it in the line.
    #[cfg(windows)]
    crate::queue::line_moved();
    S_OK
}

extern "win64" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}
/// Where the value lives (GPU addresses are CPU addresses).
extern "win64" fn gpu_address(this: This) -> u64 {
    (&raw const fence(this).value) as u64
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console
/// one among them).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed_called as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table(f)
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[cfg(windows)]
    #[test]
    fn signals_set_waiting_events() {
        use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
        use windows_sys::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

        let mut f = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 1, 0, &FENCE_IIDS[0], &mut f), S_OK);
        assert_eq!(slot::<extern "win64" fn(This) -> u64>(f, 0x40)(f), 1);
        // SAFETY: plain auto-reset event.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        assert!(!event.is_null());
        let wait = slot::<extern "win64" fn(This, u64, *mut c_void) -> HRESULT>(f, 0x48);
        let signal = slot::<extern "win64" fn(This, u64) -> HRESULT>(f, 0x50);
        assert_eq!(wait(f, 5, event), S_OK);
        // SAFETY: a valid event.
        assert_ne!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(signal(f, 5), S_OK);
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 5, event), S_OK, "already reached");
        // SAFETY: as above.
        assert_eq!(unsafe { WaitForSingleObject(event, 0) }, WAIT_OBJECT_0);
        assert_eq!(wait(f, 9, std::ptr::null_mut()), E_NOTIMPL);
        // The title reads the value at the fence's address.
        let at = slot::<extern "win64" fn(This) -> u64>(f, 0x60)(f);
        // SAFETY: the fence's value.
        assert_eq!(unsafe { *(at as *const u64) }, 5);
        // SAFETY: ours.
        unsafe { CloseHandle(event) };
        assert_eq!(slot::<extern "win64" fn(This) -> u32>(f, 0x10)(f), 0);
    }

    #[test]
    fn fence1_interface_is_created_and_queried() {
        const FENCE1_IID: Iid = guid(
            0x433685fe,
            0xe22b,
            0x4ca0,
            [0xa8, 0xdb, 0xb5, 0xb4, 0xf4, 0xdd, 0x0e, 0x4a],
        );
        type Query = extern "win64" fn(This, *const Iid, *mut This) -> HRESULT;
        type Flags = extern "win64" fn(This) -> u32;
        type Release = extern "win64" fn(This) -> u32;

        // Direct creation as ID3D12Fence1, and GetCreationFlags at slot 0x58.
        let mut f1 = std::ptr::null();
        assert_eq!(create(std::ptr::null(), 3, 0x5, &FENCE1_IID, &mut f1), S_OK);
        assert!(!f1.is_null());
        assert_eq!(slot::<Flags>(f1, 0x58)(f1), 0x5);
        assert_eq!(slot::<Release>(f1, 0x10)(f1), 0);

        // QueryInterface from ID3D12Fence to ID3D12Fence1 returns the same object.
        let mut f = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), 0, 0x2, &FENCE_IIDS[0], &mut f),
            S_OK
        );
        let mut queried = std::ptr::null();
        assert_eq!(slot::<Query>(f, 0x00)(f, &FENCE1_IID, &mut queried), S_OK);
        assert_eq!(queried, f);
        assert_eq!(slot::<Flags>(queried, 0x58)(queried), 0x2);
        assert_eq!(slot::<Release>(queried, 0x10)(queried), 1);
        assert_eq!(slot::<Release>(f, 0x10)(f), 0);
    }
}
