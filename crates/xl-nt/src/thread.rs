//! Title threads: a pthread with a TEB, the title's TLS, the images' thread
//! callbacks, and a way out (`ExitThread`) that leaves title frames behind
//! without unwinding them (they have no DWARF info).

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use crate::handles::{self, Object, WaitObj, Waitable};

thread_local! {
    static OBJECT: RefCell<Option<Arc<WaitObj>>> = const { RefCell::new(None) };
    /// The saved stack pointer of [`xl_enter_guest`], for [`exit_current`].
    static EXIT_POINT: Cell<usize> = const { Cell::new(0) };
}

pub fn current_object() -> Option<Arc<WaitObj>> {
    OBJECT.with(|o| o.borrow().clone())
}

pub fn current_tid() -> u64 {
    // SAFETY: a plain syscall.
    unsafe { libc::gettid() as u64 }
}

/// Calls `start(param)` (win64) and returns its result; `xl_leave_guest`
/// with the same `save` returns from here too.
#[unsafe(naked)]
unsafe extern "C" fn xl_enter_guest(_start: usize, _param: usize, _save: *mut usize) -> u32 {
    core::arch::naked_asm!(
        "push rbx",
        "push rbp",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "sub rsp, 0x28",
        "mov [rdx], rsp",
        "mov rax, rdi",
        "mov rcx, rsi",
        "call rax",
        "add rsp, 0x28",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbp",
        "pop rbx",
        "ret",
    )
}

#[unsafe(naked)]
unsafe extern "C" fn xl_leave_guest(_save: usize, _code: u32) -> ! {
    core::arch::naked_asm!(
        "mov rsp, rdi",
        "mov eax, esi",
        "add rsp, 0x28",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rbp",
        "pop rbx",
        "ret",
    )
}

/// Runs title code `start(param)` on the calling thread as a title thread:
/// TEB, TLS, thread-attach callbacks; returns its exit code.
pub fn run_as_title(start: usize, param: usize, attach: bool) -> u32 {
    let teb = crate::teb::enter();
    crate::teb::register_thread(current_tid(), teb);
    let obj = current_object().unwrap_or_else(|| {
        let o = WaitObj::new(Waitable::Thread { done: false, code: 259, tid: current_tid() });
        OBJECT.with(|c| *c.borrow_mut() = Some(o.clone()));
        o
    });
    // SAFETY: our TEB; its tail holds the thread object for us.
    unsafe { crate::teb::write(teb, crate::teb::TEB_XL_THREAD, Arc::as_ptr(&obj) as u64) };
    if attach {
        for m in crate::image::images() {
            crate::image::run_tls_callbacks(&m, 2);
            crate::image::call_dll_main(&m, 2);
        }
    }
    let mut save = 0usize;
    // SAFETY: title code, called as a thread routine.
    let code = unsafe {
        let s = &raw mut save;
        EXIT_POINT.with(|e| e.set(s as usize));
        xl_enter_guest(start, param, s)
    };
    finish(code);
    code
}

fn finish(code: u32) {
    for m in crate::image::images().iter().rev() {
        crate::image::run_tls_callbacks(m, 3);
        crate::image::call_dll_main(m, 3);
    }
    crate::k32::tls::run_fls_callbacks();
    if let Some(o) = current_object() {
        let _g = handles::lock();
        // SAFETY: dispatcher lock held.
        if let Waitable::Thread { done, code: c, .. } = unsafe { o.kind() } {
            *done = true;
            *c = code;
        }
    }
    handles::notify();
    crate::image::thread_tls_exit(crate::teb::current());
    crate::teb::unregister_thread(current_tid());
}

/// `ExitThread`: back to [`run_as_title`] with `code`.
pub fn exit_current(code: u32) -> ! {
    let save = EXIT_POINT.with(|e| e.get());
    if save == 0 {
        crate::k32::process::flush_and_exit(code as i32);
    }
    // SAFETY: the stack pointer `xl_enter_guest` saved, on this thread, whose
    // frames below are left behind.
    unsafe { xl_leave_guest(*(save as *const usize), code) }
}

pub extern "win64" fn ExitThread(code: u32) -> ! {
    exit_current(code)
}

const CREATE_SUSPENDED: u32 = 4;

/// `CreateThread`. Suspension is honoured only at start (the thread waits
/// for `ResumeThread`).
pub extern "win64" fn CreateThread(
    _attrs: usize,
    stack: usize,
    start: usize,
    param: usize,
    flags: u32,
    tid_out: *mut u32,
) -> usize {
    let obj = WaitObj::new(Waitable::Thread { done: false, code: 259, tid: 0 });
    let handle = handles::insert(Object::Wait(obj.clone()));
    let gate = Arc::new((std::sync::Mutex::new(flags & CREATE_SUSPENDED == 0), std::sync::Condvar::new()));
    SUSPENDED.lock().unwrap().push((handle, gate.clone()));
    let (tx, rx) = std::sync::mpsc::channel();
    let size = if stack == 0 { 1 << 20 } else { stack.max(64 << 10) };
    let o2 = obj.clone();
    let spawned = std::thread::Builder::new().stack_size(size + (256 << 10)).spawn(move || {
        let tid = current_tid();
        {
            let _g = handles::lock();
            // SAFETY: dispatcher lock held.
            if let Waitable::Thread { tid: t, .. } = unsafe { o2.kind() } {
                *t = tid;
            }
        }
        let _ = tx.send(tid);
        OBJECT.with(|c| *c.borrow_mut() = Some(o2));
        {
            let (m, cv) = &*gate;
            let mut go = m.lock().unwrap();
            while !*go {
                go = cv.wait(go).unwrap();
            }
        }
        run_as_title(start, param, true);
    });
    if spawned.is_err() {
        handles::close(handle);
        crate::teb::set_last_error(8);
        return 0;
    }
    let tid = rx.recv().unwrap_or(0);
    if !tid_out.is_null() {
        // SAFETY: the caller's out parameter.
        unsafe { *tid_out = tid as u32 };
    }
    handle
}

type Gate = Arc<(std::sync::Mutex<bool>, std::sync::Condvar)>;
static SUSPENDED: std::sync::Mutex<Vec<(usize, Gate)>> = std::sync::Mutex::new(Vec::new());

pub extern "win64" fn ResumeThread(h: usize) -> u32 {
    let mut list = SUSPENDED.lock().unwrap();
    if let Some(i) = list.iter().position(|g| g.0 == h) {
        let (_, gate) = list.remove(i);
        let (m, cv) = &*gate;
        let was = !*m.lock().unwrap();
        *m.lock().unwrap() = true;
        cv.notify_all();
        return u32::from(was);
    }
    drop(list);
    crate::k32::sys::resume(h)
}

pub extern "win64" fn GetExitCodeThread(h: usize, code: *mut u32) -> u32 {
    let Some(w) = handles::waitable(h) else { return 0 };
    let _g = handles::lock();
    // SAFETY: dispatcher lock held.
    if let Waitable::Thread { code: c, .. } = unsafe { w.kind() } {
        // SAFETY: the caller's out parameter.
        unsafe { *code = *c };
        return 1;
    }
    0
}

pub extern "win64" fn GetThreadId(h: usize) -> u32 {
    let Some(w) = handles::waitable(h) else { return 0 };
    let _g = handles::lock();
    // SAFETY: dispatcher lock held.
    match unsafe { w.kind() } {
        Waitable::Thread { tid, .. } => *tid as u32,
        _ => 0,
    }
}
