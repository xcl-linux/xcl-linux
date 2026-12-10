//! The thread and process environment blocks the title reads through `gs:`.
//!
//! Every thread that runs title code has a TEB, and its GS base points at it
//! (`arch_prctl(ARCH_SET_GS)`; Linux keeps its own thread pointer in FS, so GS
//! is free). The title reads `gs:[0x30]` (the TEB itself), `gs:[0x58]` (its
//! static TLS blocks; the exe's is slot 0, as on Windows), `gs:[0x60]` (the
//! PEB) and the stack bounds at `gs:[0x08]`/`gs:[0x10]` (`__chkstk`).
//!
//! Our own Rust code finds the TEB through a thread-local (FS), which works on
//! every thread, title or not.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

pub const TEB_SIZE: usize = 0x2000;
pub const TEB_STACK_BASE: usize = 0x08;
pub const TEB_STACK_LIMIT: usize = 0x10;
pub const TEB_SELF: usize = 0x30;
pub const TEB_PROCESS_ID: usize = 0x40;
pub const TEB_THREAD_ID: usize = 0x48;
pub const TEB_TLS_POINTER: usize = 0x58;
pub const TEB_PEB: usize = 0x60;
pub const TEB_LAST_ERROR: usize = 0x68;
pub const TEB_TLS_SLOTS: usize = 0x1480;
pub const TEB_TLS_EXPANSION: usize = 0x1780;
/// Our own bookkeeping, in the TEB's reserved tail (`TEB_SIZE` is more than
/// Windows' 0x1838): the thread's handle object.
pub const TEB_XL_THREAD: usize = 0x1f00;
/// The thread's own stack, `[low, high)`, for our exception dispatch (the
/// title's `StackLimit` is 0: see [`enter`]).
pub const TEB_XL_STACK_LOW: usize = 0x1f08;
pub const TEB_XL_STACK_HIGH: usize = 0x1f10;

pub const PEB_SIZE: usize = 0x1000;
pub const PEB_BEING_DEBUGGED: usize = 0x02;
pub const PEB_IMAGE_BASE: usize = 0x10;
pub const PEB_PROCESS_HEAP: usize = 0x30;
pub const PEB_NUMBER_OF_PROCESSORS: usize = 0xb8;

/// Number of TLS slots in the TEB itself; more come from the expansion array.
pub const TLS_SLOTS: usize = 64;
pub const TLS_EXPANSION_SLOTS: usize = 1024;

thread_local! {
    static TEB: Cell<usize> = const { Cell::new(0) };
}

static PEB: AtomicUsize = AtomicUsize::new(0);

fn zeroed_pages(size: usize) -> usize {
    // SAFETY: a fresh anonymous mapping.
    let p = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            size,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    assert_ne!(p, libc::MAP_FAILED, "out of memory for a TEB/PEB");
    p as usize
}

/// The process environment block (made on first use).
pub fn peb() -> usize {
    let p = PEB.load(Ordering::Acquire);
    if p != 0 {
        return p;
    }
    let made = zeroed_pages(PEB_SIZE);
    // SAFETY: our fresh page.
    unsafe {
        *((made + PEB_NUMBER_OF_PROCESSORS) as *mut u32) =
            std::thread::available_parallelism().map_or(1, |n| n.get()) as u32;
        *((made + PEB_PROCESS_HEAP) as *mut u64) = crate::k32::heap::PROCESS_HEAP as u64;
    }
    match PEB.compare_exchange(0, made, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => made,
        Err(other) => {
            // SAFETY: ours, never published.
            unsafe { libc::munmap(made as *mut _, PEB_SIZE) };
            other
        }
    }
}

/// The TEB of the calling thread, or 0 on a thread that runs no title code.
pub fn current() -> usize {
    TEB.with(|t| t.get())
}

/// # Safety
/// `teb` must be a live TEB.
pub unsafe fn read<T: Copy>(teb: usize, at: usize) -> T {
    // SAFETY: by the caller.
    unsafe { ((teb + at) as *const T).read() }
}

/// # Safety
/// `teb` must be a live TEB.
pub unsafe fn write<T>(teb: usize, at: usize, v: T) {
    // SAFETY: by the caller.
    unsafe { ((teb + at) as *mut T).write(v) }
}

/// Makes the calling thread one that can run title code: a TEB, GS pointing
/// at it, the stack bounds, the ids. Returns the TEB. Idempotent.
pub fn enter() -> usize {
    let have = current();
    if have != 0 {
        return have;
    }
    let teb = zeroed_pages(TEB_SIZE);
    let (stack_lo, stack_hi) = stack_bounds();
    // SAFETY: our fresh TEB.
    unsafe {
        write(teb, TEB_SELF, teb as u64);
        write(teb, TEB_PEB, peb() as u64);
        write(teb, TEB_STACK_BASE, stack_hi as u64);
        // 0, not the stack's low end: the title runs its jobs on stacks of
        // its own from its heap, switching rsp without touching the TEB, and
        // `__chkstk` probes every page from `StackLimit` down to its target
        // when the target is below it. On Windows the heap lies above thread
        // stacks and it never does; here the heap can lie below them, and
        // the probe walked from the thread's stack down into unmapped memory
        // (run 43). Linux maps a thread's stack whole: nothing needs probing.
        write(teb, TEB_STACK_LIMIT, 0u64);
        write(teb, TEB_XL_STACK_LOW, stack_lo as u64);
        write(teb, TEB_XL_STACK_HIGH, stack_hi as u64);
        write(teb, TEB_PROCESS_ID, libc::getpid() as u64);
        write(teb, TEB_THREAD_ID, libc::gettid() as u64);
        let expansion = zeroed_pages(TLS_EXPANSION_SLOTS * 8);
        write(teb, TEB_TLS_EXPANSION, expansion as u64);
    }
    TEB.with(|t| t.set(teb));
    // SAFETY: GS is not used by Linux user space; the kernel keeps the base
    // per thread.
    let r = unsafe { libc::syscall(libc::SYS_arch_prctl, 0x1001 /* ARCH_SET_GS */, teb) };
    assert_eq!(r, 0, "arch_prctl(ARCH_SET_GS) failed");
    crate::except::thread_init();
    crate::image::thread_tls_init(teb);
    teb
}

/// `[lowest, highest)` of the calling thread's stack.
fn stack_bounds() -> (usize, usize) {
    // SAFETY: plain pthread queries on the calling thread.
    unsafe {
        let mut attr: libc::pthread_attr_t = std::mem::zeroed();
        if libc::pthread_getattr_np(libc::pthread_self(), &mut attr) != 0 {
            return (0, usize::MAX);
        }
        let mut addr = std::ptr::null_mut();
        let mut size = 0usize;
        libc::pthread_attr_getstack(&attr, &mut addr, &mut size);
        libc::pthread_attr_destroy(&mut attr);
        // The lowest page is pthread's guard (for threads it made); one more
        // page of margin for the main thread, whose stack grows on demand.
        let lo = addr as usize + 2 * 4096;
        (lo, addr as usize + size)
    }
}

/// The calling thread's last error (`GetLastError`).
pub fn last_error() -> u32 {
    let teb = current();
    if teb == 0 {
        return 0;
    }
    // SAFETY: our TEB.
    unsafe { read(teb, TEB_LAST_ERROR) }
}

pub fn set_last_error(e: u32) {
    let teb = current();
    if teb != 0 {
        // SAFETY: our TEB.
        unsafe { write(teb, TEB_LAST_ERROR, e) }
    }
}

/// Our word in the TEB tail: the thread's suspend count (`SuspendThread`).
/// A slot of its own: at 0x1f08 it was the low half of `TEB_XL_STACK_LOW`,
/// never zero, so `SuspendThread` took every thread for suspended already
/// and stopped none, and each `ResumeThread` moved the stack bound.
pub const TEB_XL_SUSPEND: usize = 0x1f18;

// Our slots lie past Windows' TEB, inside ours, and none on another.
const _: () = {
    let slots = [(TEB_XL_THREAD, 8), (TEB_XL_STACK_LOW, 8), (TEB_XL_STACK_HIGH, 8), (TEB_XL_SUSPEND, 4)];
    let mut i = 0;
    while i < slots.len() {
        assert!(slots[i].0 >= 0x1838 && slots[i].0 + slots[i].1 <= TEB_SIZE);
        let mut j = i + 1;
        while j < slots.len() {
            assert!(slots[i].0 + slots[i].1 <= slots[j].0 || slots[j].0 + slots[j].1 <= slots[i].0);
            j += 1;
        }
        i += 1;
    }
};

static THREADS: std::sync::Mutex<Option<std::collections::HashMap<u64, usize>>> = std::sync::Mutex::new(None);

/// Records a title thread's TEB by thread id (for `SuspendThread`).
pub fn register_thread(tid: u64, teb: usize) {
    THREADS.lock().unwrap().get_or_insert_with(Default::default).insert(tid, teb);
}

pub fn unregister_thread(tid: u64) {
    if let Some(m) = THREADS.lock().unwrap().as_mut() {
        m.remove(&tid);
    }
}

pub fn teb_of_thread(tid: u64) -> Option<usize> {
    THREADS.lock().unwrap().as_ref()?.get(&tid).copied()
}
