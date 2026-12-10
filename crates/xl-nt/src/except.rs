//! Structured exceptions, natively: faults become Windows exceptions, which
//! are dispatched to vectored handlers and to the frames' language handlers
//! over `.pdata`, and unwound with `RtlUnwindEx`, as the x64 ABI describes.
//!
//! How it fits Linux:
//! - A fault arrives as a signal on the thread's alternate stack. Our own
//!   handlers (lazy pages, write tracking, instruction emulation) run right
//!   there and return: the kernel restores everything, AVX state included.
//! - Anything else is dispatched on the faulting thread's own stack: the
//!   signal handler copies the record, the context and the full `xsave`
//!   state below the faulting rsp and returns into [`xl_fault_entry`].
//! - Title handlers are called through [`xl_call_handler`], whose unwind info
//!   (a machine frame) leads from the handler's frames back to the context
//!   of the exception, so `RtlUnwindEx` and nested exceptions walk from
//!   title code to title code and never through our Rust frames.
//! - `STATUS_UNWIND_CONSOLIDATE` (how C++ runs catch blocks) is run by
//!   [`xl_consolidate`], which calls the callback on the target frame's stack
//!   with the same kind of machine frame.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, Once};

use crate::abi::*;
use crate::unwind;

// --- Assembly ----------------------------------------------------------------

/// Captures the caller's registers into a CONTEXT at `[rsp+0x40]` of a 0x518
/// byte frame (`Rip` = return address, `Rsp` = the caller's after return).
macro_rules! capture_prologue {
    () => {
        concat!(
            "sub rsp, 0x518\n",
            "mov [rsp+0x40+0x78], rax\n",
            "mov [rsp+0x40+0x80], rcx\n",
            "mov [rsp+0x40+0x88], rdx\n",
            "mov [rsp+0x40+0x90], rbx\n",
            "mov [rsp+0x40+0xa0], rbp\n",
            "mov [rsp+0x40+0xa8], rsi\n",
            "mov [rsp+0x40+0xb0], rdi\n",
            "mov [rsp+0x40+0xb8], r8\n",
            "mov [rsp+0x40+0xc0], r9\n",
            "mov [rsp+0x40+0xc8], r10\n",
            "mov [rsp+0x40+0xd0], r11\n",
            "mov [rsp+0x40+0xd8], r12\n",
            "mov [rsp+0x40+0xe0], r13\n",
            "mov [rsp+0x40+0xe8], r14\n",
            "mov [rsp+0x40+0xf0], r15\n",
            "lea rax, [rsp+0x520]\n",
            "mov [rsp+0x40+0x98], rax\n",
            "mov rax, [rsp+0x518]\n",
            "mov [rsp+0x40+0xf8], rax\n",
            "pushfq\n",
            "pop rax\n",
            "mov [rsp+0x40+0x44], eax\n",
            "fxsave [rsp+0x40+0x100]\n",
            "stmxcsr [rsp+0x40+0x34]\n",
            "mov dword ptr [rsp+0x40+0x30], 0x10000f\n",
            "mov word ptr [rsp+0x40+0x38], cs\n",
            "mov word ptr [rsp+0x40+0x3a], ds\n",
            "mov word ptr [rsp+0x40+0x3c], es\n",
            "mov word ptr [rsp+0x40+0x3e], fs\n",
            "mov word ptr [rsp+0x40+0x40], gs\n",
            "mov word ptr [rsp+0x40+0x42], ss\n",
            "mov rax, [rsp+0x40+0x78]\n",
        )
    };
}

/// `RaiseException(code, flags, n, args)`.
#[unsafe(naked)]
pub unsafe extern "win64" fn RaiseException() {
    core::arch::naked_asm!(
        capture_prologue!(),
        "lea rax, [rsp+0x40]",
        "mov [rsp+0x20], rax",
        "call {f}",
        "add rsp, 0x518",
        "ret",
        f = sym raise_exception_impl,
    )
}

/// `RtlRaiseException(record)`.
#[unsafe(naked)]
pub unsafe extern "win64" fn RtlRaiseException() {
    core::arch::naked_asm!(
        capture_prologue!(),
        "lea rdx, [rsp+0x40]",
        "call {f}",
        "add rsp, 0x518",
        "ret",
        f = sym rtl_raise_impl,
    )
}

/// `RtlUnwindEx(frame, target_ip, record, retval, context, history)`.
#[unsafe(naked)]
pub unsafe extern "win64" fn RtlUnwindEx() {
    core::arch::naked_asm!(
        capture_prologue!(),
        "mov rax, [rsp+0x518+0x28]",
        "mov [rsp+0x20], rax",
        "mov rax, [rsp+0x518+0x30]",
        "mov [rsp+0x28], rax",
        "lea rax, [rsp+0x40]",
        "mov [rsp+0x30], rax",
        "call {f}",
        "add rsp, 0x518",
        "ret",
        f = sym unwind_ex_impl,
    )
}

/// `RtlUnwind(frame, target_ip, record, retval)`.
#[unsafe(naked)]
pub unsafe extern "win64" fn RtlUnwind() {
    core::arch::naked_asm!(
        capture_prologue!(),
        "mov qword ptr [rsp+0x20], 0",
        "mov qword ptr [rsp+0x28], 0",
        "lea rax, [rsp+0x40]",
        "mov [rsp+0x30], rax",
        "call {f}",
        "add rsp, 0x518",
        "ret",
        f = sym unwind_ex_impl,
    )
}

/// `RtlCaptureContext(context)`.
#[unsafe(naked)]
pub unsafe extern "win64" fn RtlCaptureContext() {
    core::arch::naked_asm!(
        "pushfq",
        "mov [rcx+0x78], rax",
        "mov [rcx+0x80], rcx",
        "mov [rcx+0x88], rdx",
        "mov [rcx+0x90], rbx",
        "mov [rcx+0xa0], rbp",
        "mov [rcx+0xa8], rsi",
        "mov [rcx+0xb0], rdi",
        "mov [rcx+0xb8], r8",
        "mov [rcx+0xc0], r9",
        "mov [rcx+0xc8], r10",
        "mov [rcx+0xd0], r11",
        "mov [rcx+0xd8], r12",
        "mov [rcx+0xe0], r13",
        "mov [rcx+0xe8], r14",
        "mov [rcx+0xf0], r15",
        "pop rax",
        "mov [rcx+0x44], eax",
        "lea rax, [rsp+8]",
        "mov [rcx+0x98], rax",
        "mov rax, [rsp]",
        "mov [rcx+0xf8], rax",
        "fxsave [rcx+0x100]",
        "stmxcsr [rcx+0x34]",
        "mov dword ptr [rcx+0x30], 0x10000f",
        "mov word ptr [rcx+0x38], cs",
        "mov word ptr [rcx+0x3a], ds",
        "mov word ptr [rcx+0x3c], es",
        "mov word ptr [rcx+0x3e], fs",
        "mov word ptr [rcx+0x40], gs",
        "mov word ptr [rcx+0x42], ss",
        "mov rax, [rcx+0x78]",
        "ret",
    )
}

/// Restores a whole context and jumps to it (System V: `rdi` = context,
/// `rsi` = an `xsave` image or null). Writes 24 bytes below the target rsp.
#[unsafe(naked)]
unsafe extern "C" fn xl_restore(_ctx: *const Context, _xsave: *const u8) -> ! {
    core::arch::naked_asm!(
        "test rsi, rsi",
        "jz 2f",
        "mov eax, -1",
        "mov edx, -1",
        "xrstor64 [rsi]",
        "jmp 3f",
        "2:",
        "fxrstor64 [rdi+0x100]",
        "3:",
        "mov rax, [rdi+0x98]",
        "sub rax, 24",
        "mov rcx, [rdi+0xf8]",
        "mov [rax+16], rcx",
        "mov ecx, [rdi+0x44]",
        "mov [rax+8], rcx",
        "mov rcx, [rdi+0x80]",
        "mov [rax], rcx",
        "mov rdx, [rdi+0x88]",
        "mov rbx, [rdi+0x90]",
        "mov rbp, [rdi+0xa0]",
        "mov rsi, [rdi+0xa8]",
        "mov r8, [rdi+0xb8]",
        "mov r9, [rdi+0xc0]",
        "mov r10, [rdi+0xc8]",
        "mov r11, [rdi+0xd0]",
        "mov r12, [rdi+0xd8]",
        "mov r13, [rdi+0xe0]",
        "mov r14, [rdi+0xe8]",
        "mov r15, [rdi+0xf0]",
        "mov rsp, rax",
        "mov rax, [rdi+0x78]",
        "mov rdi, [rdi+0xb0]",
        "pop rcx",
        "popfq",
        "ret",
    )
}

/// Where a redirected fault starts on the thread's own stack: `rdi` = the
/// [`FaultFrame`], rsp 16-aligned.
#[unsafe(naked)]
unsafe extern "C" fn xl_fault_entry() -> ! {
    core::arch::naked_asm!("call {f}", "ud2", f = sym dispatch_fault)
}

/// Calls a title language handler `(rec, frame, ctx, dispatch)` with a
/// machine frame that leads unwinding to `outer`: `extern "win64"
/// (handler, rec, frame, ctx, dispatch, outer) -> disposition`. The
/// callee-saved registers of `outer` are loaded before the call, so frames
/// unwound past the machine frame get them right.
#[unsafe(naked)]
unsafe extern "win64" fn xl_call_handler(
    _handler: usize,
    _rec: *mut ExceptionRecord,
    _frame: u64,
    _ctx: *mut Context,
    _dispatch: *mut DispatcherContext,
    _outer: *const Context,
) -> u32 {
    core::arch::naked_asm!(
        "push rbx",
        "push rbp",
        "push rdi",
        "push rsi",
        "push r12",
        "push r13",
        "push r14",
        "push r15",
        "sub rsp, 0xa8",
        "movdqa [rsp+0x00], xmm6",
        "movdqa [rsp+0x10], xmm7",
        "movdqa [rsp+0x20], xmm8",
        "movdqa [rsp+0x30], xmm9",
        "movdqa [rsp+0x40], xmm10",
        "movdqa [rsp+0x50], xmm11",
        "movdqa [rsp+0x60], xmm12",
        "movdqa [rsp+0x70], xmm13",
        "movdqa [rsp+0x80], xmm14",
        "movdqa [rsp+0x90], xmm15",
        "mov r10, [rsp+0xe8+0x28]",
        "mov r11, [rsp+0xe8+0x30]",
        "mov rax, rsp",
        "sub rsp, 0x38",
        "mov [rsp+8], rax",
        "mov rax, [r11+0xf8]",
        "mov [rsp], rax",
        "mov rax, [r11+0x98]",
        "mov [rsp+0x18], rax",
        ".globl xl_call_handler_begin",
        "xl_call_handler_begin:",
        "sub rsp, 0x28",
        "mov rax, rcx",
        "mov rcx, rdx",
        "mov rdx, r8",
        "mov r8, r9",
        "mov r9, r10",
        "mov rbx, [r11+0x90]",
        "mov rbp, [r11+0xa0]",
        "mov rsi, [r11+0xa8]",
        "mov rdi, [r11+0xb0]",
        "mov r12, [r11+0xd8]",
        "mov r13, [r11+0xe0]",
        "mov r14, [r11+0xe8]",
        "mov r15, [r11+0xf0]",
        "movdqu xmm6, [r11+0x200]",
        "movdqu xmm7, [r11+0x210]",
        "movdqu xmm8, [r11+0x220]",
        "movdqu xmm9, [r11+0x230]",
        "movdqu xmm10, [r11+0x240]",
        "movdqu xmm11, [r11+0x250]",
        "movdqu xmm12, [r11+0x260]",
        "movdqu xmm13, [r11+0x270]",
        "movdqu xmm14, [r11+0x280]",
        "movdqu xmm15, [r11+0x290]",
        "call rax",
        "add rsp, 0x28",
        ".globl xl_call_handler_end",
        "xl_call_handler_end:",
        "mov rsp, [rsp+8]",
        "movdqa xmm6, [rsp+0x00]",
        "movdqa xmm7, [rsp+0x10]",
        "movdqa xmm8, [rsp+0x20]",
        "movdqa xmm9, [rsp+0x30]",
        "movdqa xmm10, [rsp+0x40]",
        "movdqa xmm11, [rsp+0x50]",
        "movdqa xmm12, [rsp+0x60]",
        "movdqa xmm13, [rsp+0x70]",
        "movdqa xmm14, [rsp+0x80]",
        "movdqa xmm15, [rsp+0x90]",
        "add rsp, 0xa8",
        "pop r15",
        "pop r14",
        "pop r13",
        "pop r12",
        "pop rsi",
        "pop rdi",
        "pop rbp",
        "pop rbx",
        "ret",
    )
}

/// Calls a consolidation callback `(rec) -> continuation` below the current
/// stack (the frames between here and the target, where a thrown C++ object
/// lives, stay intact while a catch block runs), with a machine frame that
/// leads unwinding to the target context `ctx` (heap memory, see
/// [`consolidate`]); then resumes `ctx` at the continuation:
/// `extern "win64" (ctx, callback, rec) -> !`.
#[unsafe(naked)]
unsafe extern "win64" fn xl_consolidate(_ctx: *mut Context, _callback: usize, _rec: *mut ExceptionRecord) -> ! {
    core::arch::naked_asm!(
        "mov r10, rcx",
        "mov r11, rdx",
        "lea rax, [rsp-0x40]",
        "and rax, -16",
        "add rax, 8",
        "mov rsp, rax",
        "mov [rsp+8], r10",
        "mov rax, [r10+0xf8]",
        "mov [rsp], rax",
        "mov rax, [r10+0x98]",
        "mov [rsp+0x18], rax",
        ".globl xl_consolidate_begin",
        "xl_consolidate_begin:",
        "sub rsp, 0x28",
        "mov rbx, [r10+0x90]",
        "mov rbp, [r10+0xa0]",
        "mov rsi, [r10+0xa8]",
        "mov rdi, [r10+0xb0]",
        "mov r12, [r10+0xd8]",
        "mov r13, [r10+0xe0]",
        "mov r14, [r10+0xe8]",
        "mov r15, [r10+0xf0]",
        "movdqu xmm6, [r10+0x200]",
        "movdqu xmm7, [r10+0x210]",
        "movdqu xmm8, [r10+0x220]",
        "movdqu xmm9, [r10+0x230]",
        "movdqu xmm10, [r10+0x240]",
        "movdqu xmm11, [r10+0x250]",
        "movdqu xmm12, [r10+0x260]",
        "movdqu xmm13, [r10+0x270]",
        "movdqu xmm14, [r10+0x280]",
        "movdqu xmm15, [r10+0x290]",
        "mov rcx, r8",
        "call r11",
        "mov rdi, [rsp+0x28+8]",
        ".globl xl_consolidate_end",
        "xl_consolidate_end:",
        "mov rsi, rax",
        "and rsp, -16",
        "call {done}",
        "ud2",
        done = sym consolidate_done,
    )
}

/// Keeps `xl_consolidate`, and with it the two labels inside it that
/// [`register_trampolines`] takes the addresses of, in a build where nothing
/// calls it (the unit tests: they did not link).
#[used]
static KEEP_CONSOLIDATE: unsafe extern "win64" fn(*mut Context, usize, *mut ExceptionRecord) -> ! = xl_consolidate;

unsafe extern "C" {
    static xl_call_handler_begin: u8;
    static xl_call_handler_end: u8;
    static xl_consolidate_begin: u8;
    static xl_consolidate_end: u8;
}

/// Unwind info of both trampolines: a 4-byte prolog `sub rsp, 0x28` after a
/// machine frame: `ALLOC_SMALL 0x28` at 4, `PUSH_MACHFRAME` at 0.
#[repr(C, align(4))]
struct UnwindBytes([u8; 8]);
static TRAMPOLINE_UNWIND: UnwindBytes = UnwindBytes([0x01, 0x04, 0x02, 0x00, 0x04, 0x42, 0x00, 0x0A]);

fn register_trampolines() {
    // SAFETY: symbols of our own code; only their addresses are taken.
    let ranges = {
        [
            (&raw const xl_call_handler_begin as usize, &raw const xl_call_handler_end as usize),
            (&raw const xl_consolidate_begin as usize, &raw const xl_consolidate_end as usize),
        ]
    };
    let unwind = &TRAMPOLINE_UNWIND as *const _ as usize;
    let base = ranges.iter().map(|r| r.0).min().unwrap().min(unwind);
    let table: Vec<RuntimeFunction> = ranges
        .iter()
        .map(|&(b, e)| RuntimeFunction {
            BeginAddress: (b - base) as u32,
            EndAddress: (e - base + 1) as u32,
            UnwindData: (unwind - base) as u32,
        })
        .collect();
    let leaked = Box::leak(table.into_boxed_slice());
    unwind::add_table(leaked.as_ptr() as usize, leaked.len(), base);
}

// --- Handlers ----------------------------------------------------------------

/// Our own first-chance handlers, run in the signal handler: return true when
/// the fault is dealt with (the context may be changed).
pub type FastHandler = fn(&mut ExceptionRecord, &mut Context) -> bool;
const FAST_MAX: usize = 16;
static FAST: [AtomicUsize; FAST_MAX] = [const { AtomicUsize::new(0) }; FAST_MAX];

pub fn add_fast_handler(h: FastHandler) {
    for slot in &FAST {
        if slot.compare_exchange(0, h as usize, Ordering::AcqRel, Ordering::Acquire).is_ok() {
            return;
        }
    }
    panic!("too many fast handlers");
}

/// The title's vectored handlers, first to last.
static VECTORED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static NEXT_VEH: AtomicUsize = AtomicUsize::new(1);
static UNHANDLED_FILTER: AtomicUsize = AtomicUsize::new(0);

pub extern "win64" fn AddVectoredExceptionHandler(first: u32, handler: usize) -> usize {
    let id = NEXT_VEH.fetch_add(1, Ordering::Relaxed) * 16;
    let mut v = VECTORED.lock().unwrap();
    if first != 0 {
        v.insert(0, (id, handler));
    } else {
        v.push((id, handler));
    }
    id
}

pub extern "win64" fn RemoveVectoredExceptionHandler(id: usize) -> u32 {
    let mut v = VECTORED.lock().unwrap();
    let before = v.len();
    v.retain(|h| h.0 != id);
    u32::from(v.len() != before)
}

pub extern "win64" fn SetUnhandledExceptionFilter(f: usize) -> usize {
    UNHANDLED_FILTER.swap(f, Ordering::AcqRel)
}

pub extern "win64" fn UnhandledExceptionFilter(ptrs: *mut ExceptionPointers) -> i32 {
    // SAFETY: as passed by the title.
    let (rec, ctx) = unsafe { (&*(*ptrs).ExceptionRecord, &*(*ptrs).ContextRecord) };
    report(rec, ctx, "unhandled exception");
    EXCEPTION_EXECUTE_HANDLER
}

// --- Per thread --------------------------------------------------------------

const ALT_STACK: usize = 256 << 10;

thread_local! {
    static DEPTH: Cell<u32> = const { Cell::new(0) };
    /// Consolidation contexts in flight (heap: the callback's stack may run
    /// over where they were).
    static CONSOLIDATING: RefCell<Vec<Box<(Context, ExceptionRecord, usize)>>> = const { RefCell::new(Vec::new()) };
}

static INSTALL: Once = Once::new();

/// Sets up the calling title thread: an alternate signal stack, and (once)
/// the signal handlers and the trampolines' unwind info.
pub fn thread_init() {
    INSTALL.call_once(|| {
        register_trampolines();
        add_fast_handler(crate::insn::handler);
        for sig in [libc::SIGSEGV, libc::SIGBUS, libc::SIGILL, libc::SIGFPE, libc::SIGTRAP] {
            // SAFETY: installing our handler.
            unsafe {
                let mut sa: libc::sigaction = std::mem::zeroed();
                sa.sa_sigaction = on_signal as *const () as usize;
                sa.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
                libc::sigemptyset(&mut sa.sa_mask);
                libc::sigaction(sig, &sa, std::ptr::null_mut());
            }
        }
    });
    // SAFETY: a fresh alternate stack for this thread.
    unsafe {
        let mem = libc::mmap(
            std::ptr::null_mut(),
            ALT_STACK,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        );
        let ss = libc::stack_t { ss_sp: mem, ss_flags: 0, ss_size: ALT_STACK };
        libc::sigaltstack(&ss, std::ptr::null_mut());
    }
}

// --- Faults ------------------------------------------------------------------

/// What a redirected fault carries onto the thread's stack.
#[repr(C, align(64))]
struct FaultFrame {
    xsave: [u8; XSAVE_MAX],
    ctx: Context,
    rec: ExceptionRecord,
    has_xsave: bool,
}
const XSAVE_MAX: usize = 16 << 10;

fn context_from(uc: &libc::ucontext_t) -> (Context, usize, usize) {
    let g = &uc.uc_mcontext.gregs;
    let mut c = Context::zeroed();
    c.ContextFlags = CONTEXT_FULL | CONTEXT_SEGMENTS;
    c.Rax = g[libc::REG_RAX as usize] as u64;
    c.Rcx = g[libc::REG_RCX as usize] as u64;
    c.Rdx = g[libc::REG_RDX as usize] as u64;
    c.Rbx = g[libc::REG_RBX as usize] as u64;
    c.Rsp = g[libc::REG_RSP as usize] as u64;
    c.Rbp = g[libc::REG_RBP as usize] as u64;
    c.Rsi = g[libc::REG_RSI as usize] as u64;
    c.Rdi = g[libc::REG_RDI as usize] as u64;
    c.R8 = g[libc::REG_R8 as usize] as u64;
    c.R9 = g[libc::REG_R9 as usize] as u64;
    c.R10 = g[libc::REG_R10 as usize] as u64;
    c.R11 = g[libc::REG_R11 as usize] as u64;
    c.R12 = g[libc::REG_R12 as usize] as u64;
    c.R13 = g[libc::REG_R13 as usize] as u64;
    c.R14 = g[libc::REG_R14 as usize] as u64;
    c.R15 = g[libc::REG_R15 as usize] as u64;
    c.Rip = g[libc::REG_RIP as usize] as u64;
    c.EFlags = g[libc::REG_EFL as usize] as u32;
    c.SegCs = 0x33;
    c.SegSs = 0x2b;
    c.SegDs = 0x2b;
    c.SegEs = 0x2b;
    c.SegFs = 0x53;
    c.SegGs = 0x2b;
    let fp = uc.uc_mcontext.fpregs as usize;
    let mut xsave_len = 0;
    if fp != 0 {
        // SAFETY: the kernel's FXSAVE image, 512 bytes, then (when its magic
        // says so) the rest of the XSAVE area.
        unsafe {
            std::ptr::copy_nonoverlapping(fp as *const u8, c.FltSave.as_mut_ptr(), 512);
            c.MxCsr = *((fp + 24) as *const u32);
            let magic = *((fp + 464) as *const u32);
            if magic == 0x4650_5853 {
                xsave_len = *((fp + 464 + 16) as *const u32) as usize;
            }
        }
    }
    (c, fp, xsave_len)
}

fn write_back(uc: &mut libc::ucontext_t, c: &Context) {
    let g = &mut uc.uc_mcontext.gregs;
    g[libc::REG_RAX as usize] = c.Rax as i64;
    g[libc::REG_RCX as usize] = c.Rcx as i64;
    g[libc::REG_RDX as usize] = c.Rdx as i64;
    g[libc::REG_RBX as usize] = c.Rbx as i64;
    g[libc::REG_RSP as usize] = c.Rsp as i64;
    g[libc::REG_RBP as usize] = c.Rbp as i64;
    g[libc::REG_RSI as usize] = c.Rsi as i64;
    g[libc::REG_RDI as usize] = c.Rdi as i64;
    g[libc::REG_R8 as usize] = c.R8 as i64;
    g[libc::REG_R9 as usize] = c.R9 as i64;
    g[libc::REG_R10 as usize] = c.R10 as i64;
    g[libc::REG_R11 as usize] = c.R11 as i64;
    g[libc::REG_R12 as usize] = c.R12 as i64;
    g[libc::REG_R13 as usize] = c.R13 as i64;
    g[libc::REG_R14 as usize] = c.R14 as i64;
    g[libc::REG_R15 as usize] = c.R15 as i64;
    g[libc::REG_RIP as usize] = c.Rip as i64;
    g[libc::REG_EFL as usize] = c.EFlags as i64;
    let fp = uc.uc_mcontext.fpregs as usize;
    if fp != 0 {
        // SAFETY: the kernel's FXSAVE image (legacy part only; upper halves of
        // the vector registers stay as they were).
        unsafe { std::ptr::copy_nonoverlapping(c.FltSave.as_ptr(), fp as *mut u8, 512) };
    }
}

fn record_for(sig: i32, info: &libc::siginfo_t, uc: &libc::ucontext_t, c: &mut Context) -> ExceptionRecord {
    let g = &uc.uc_mcontext.gregs;
    let pc = c.Rip;
    // SAFETY: the fault address of SIGSEGV/SIGBUS/SIGFPE/SIGILL.
    let addr = unsafe { info.si_addr() } as u64;
    let err = g[libc::REG_ERR as usize] as u64;
    let trap = g[libc::REG_TRAPNO as usize] as u64;
    match sig {
        libc::SIGSEGV | libc::SIGBUS => {
            // `int 0x29` (`__fastfail`) arrives as a general protection fault.
            // SAFETY: reading the faulting instruction bytes.
            let code = unsafe { std::slice::from_raw_parts(pc as *const u8, 2) };
            if trap == 13 && code == [0xCD, 0x29] {
                return ExceptionRecord::new(STATUS_STACK_BUFFER_OVERRUN, EH_NONCONTINUABLE, pc, &[c.Rcx]);
            }
            if trap == 13 {
                // A general protection fault: privileged instructions are
                // that; anything else (a non-canonical address) Windows
                // reports as an access violation reading all ones.
                let privileged = matches!(code[0], 0xF4 | 0xFA | 0xFB | 0xE4..=0xE7 | 0xEC..=0xEF)
                    || (code[0] == 0x0F && matches!(code[1], 0x01 | 0x06 | 0x08 | 0x09 | 0x20..=0x23 | 0x30 | 0x32));
                return if privileged {
                    ExceptionRecord::new(STATUS_PRIVILEGED_INSTRUCTION, 0, pc, &[])
                } else {
                    ExceptionRecord::new(STATUS_ACCESS_VIOLATION, 0, pc, &[0, u64::MAX])
                };
            }
            let kind = if err & 0x10 != 0 { 8 } else if err & 2 != 0 { 1 } else { 0 };
            let code = if sig == libc::SIGBUS { STATUS_IN_PAGE_ERROR } else { STATUS_ACCESS_VIOLATION };
            ExceptionRecord::new(code, 0, pc, &[kind, addr])
        }
        libc::SIGILL => ExceptionRecord::new(STATUS_ILLEGAL_INSTRUCTION, 0, pc, &[]),
        libc::SIGFPE => {
            let code = match info.si_code {
                1 => STATUS_INTEGER_DIVIDE_BY_ZERO,
                2 => STATUS_INTEGER_OVERFLOW,
                3 => STATUS_FLOAT_DIVIDE_BY_ZERO,
                4 => STATUS_FLOAT_OVERFLOW,
                5 => STATUS_FLOAT_UNDERFLOW,
                6 => STATUS_FLOAT_INEXACT_RESULT,
                _ => STATUS_FLOAT_INVALID_OPERATION,
            };
            ExceptionRecord::new(code, 0, pc, &[])
        }
        _ => {
            // SIGTRAP: int3 reports the address after it; Windows the int3.
            if trap == 3 {
                c.Rip -= 1;
                ExceptionRecord::new(STATUS_BREAKPOINT, 0, c.Rip, &[0])
            } else {
                ExceptionRecord::new(STATUS_SINGLE_STEP, 0, pc, &[])
            }
        }
    }
}

/// Whether `pc` is title code (an image, a stub, a registered table).
fn title_pc(pc: usize) -> bool {
    if crate::title_patch::in_stubs(pc) {
        return true;
    }
    if let Ok(list) = crate::image::IMAGES_FOR_SIGNALS.try_read() {
        return list.iter().any(|&(b, s)| pc >= b && pc < b + s);
    }
    false
}

extern "C" fn on_signal(sig: i32, info: *mut libc::siginfo_t, uc: *mut libc::c_void) {
    // SAFETY: the kernel's arguments to an SA_SIGINFO handler.
    let (info, uc) = unsafe { (&*info, &mut *(uc as *mut libc::ucontext_t)) };
    let (mut ctx, fp, xsave_len) = context_from(uc);
    let mut rec = record_for(sig, info, uc, &mut ctx);
    for slot in &FAST {
        let h = slot.load(Ordering::Acquire);
        if h == 0 {
            break;
        }
        // SAFETY: registered `FastHandler`s.
        let h: FastHandler = unsafe { std::mem::transmute(h) };
        if h(&mut rec, &mut ctx) {
            write_back(uc, &ctx);
            return;
        }
    }
    if crate::teb::current() == 0 || !title_pc(ctx.Rip as usize) || DEPTH.with(|d| d.get()) > 4 {
        die(sig, &rec, &ctx);
    }
    // Redirect: the frame goes below the faulting rsp (and a red zone).
    let size = std::mem::size_of::<FaultFrame>();
    let at = (ctx.Rsp as usize - 256 - size) & !63;
    // SAFETY: the faulting thread's own stack, below everything in use.
    unsafe {
        let f = at as *mut FaultFrame;
        std::ptr::addr_of_mut!((*f).ctx).write(ctx);
        std::ptr::addr_of_mut!((*f).rec).write(rec);
        let ok = fp != 0 && xsave_len >= 576 && xsave_len <= XSAVE_MAX;
        std::ptr::addr_of_mut!((*f).has_xsave).write(ok);
        if ok {
            std::ptr::copy_nonoverlapping(fp as *const u8, (*f).xsave.as_mut_ptr(), xsave_len);
        }
    }
    let g = &mut uc.uc_mcontext.gregs;
    g[libc::REG_RSP as usize] = (at & !15) as i64;
    g[libc::REG_RIP as usize] = xl_fault_entry as *const () as i64;
    g[libc::REG_RDI as usize] = at as i64;
}

fn die(sig: i32, rec: &ExceptionRecord, ctx: &Context) -> ! {
    report(rec, ctx, &format!("fault (signal {sig}) outside title code or while handling one"));
    // SAFETY: back to the default action, then let the fault happen again.
    unsafe {
        libc::signal(sig, libc::SIG_DFL);
        libc::raise(sig);
        libc::_exit(128 + sig);
    }
}

extern "C" fn dispatch_fault(frame: *mut FaultFrame) -> ! {
    // SAFETY: the frame the signal handler wrote.
    let f = unsafe { &mut *frame };
    DEPTH.with(|d| d.set(d.get() + 1));
    let handled = dispatch(&mut f.rec, &mut f.ctx);
    DEPTH.with(|d| d.set(d.get() - 1));
    if handled {
        let x = if f.has_xsave { f.xsave.as_ptr() } else { std::ptr::null() };
        // SAFETY: a full context to resume.
        unsafe { xl_restore(&f.ctx, x) }
    }
    unhandled(&mut f.rec, &mut f.ctx)
}

// --- Dispatch ----------------------------------------------------------------

/// `XEL_TRACE_EH=1`: every frame dispatch and unwind visits, on stderr.
fn trace() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var_os("XEL_TRACE_EH").is_some())
}

fn stack_bounds() -> (u64, u64) {
    let teb = crate::teb::current();
    if teb == 0 {
        return (0, u64::MAX);
    }
    // SAFETY: our TEB.
    unsafe {
        (
            crate::teb::read::<u64>(teb, crate::teb::TEB_XL_STACK_LOW),
            crate::teb::read::<u64>(teb, crate::teb::TEB_XL_STACK_HIGH),
        )
    }
}

/// The stack frames starting at `rsp` may be on: the thread's own, or, for
/// a title job running on a stack of the title's own (see `teb::enter`),
/// the [`JOB_STACK`] bytes above `rsp`.
fn stack_bounds_at(rsp: u64) -> (u64, u64) {
    let (lo, hi) = stack_bounds();
    if (lo..hi).contains(&rsp) { (lo, hi) } else { (rsp, rsp.saturating_add(JOB_STACK)) }
}

/// How far up a title job's own stack frames are walked.
const JOB_STACK: u64 = 64 << 20;

/// Phase one: vectored handlers, then the frames' handlers. True when one
/// asked to continue (with `ctx`, which it may have changed).
pub fn dispatch(rec: &mut ExceptionRecord, ctx: &mut Context) -> bool {
    let handlers: Vec<usize> = VECTORED.lock().unwrap().iter().map(|h| h.1).collect();
    for h in handlers {
        let mut ptrs = ExceptionPointers { ExceptionRecord: rec, ContextRecord: ctx };
        // SAFETY: `PVECTORED_EXCEPTION_HANDLER`.
        let f: extern "win64" fn(*mut ExceptionPointers) -> i32 = unsafe { std::mem::transmute(h) };
        if f(&mut ptrs) == EXCEPTION_CONTINUE_EXECUTION {
            return true;
        }
    }
    let outer = *ctx;
    let (lo, hi) = stack_bounds_at(ctx.Rsp);
    let mut context = *ctx;
    loop {
        let pc = context.Rip as usize;
        if pc == 0 || context.Rsp < lo || context.Rsp >= hi {
            return false;
        }
        let Some((base, f)) = unwind::lookup(pc) else {
            if !title_pc(pc) {
                return false;
            }
            unwind::leaf_unwind(&mut context);
            continue;
        };
        let mut next = context;
        let (handler, data, frame) = unwind::virtual_unwind(UNW_FLAG_EHANDLER, base, f, &mut next);
        if trace() {
            eprintln!("xel-linux: dispatch {:#x} at {} frame {frame:#x} handler {:?} (stack {lo:#x}..{hi:#x})", rec.ExceptionCode, where_is(pc as u64), handler.map(|h| where_is(h as u64)));
        }
        if frame < lo || frame >= hi {
            rec.ExceptionFlags |= EH_STACK_INVALID;
            return false;
        }
        if let Some(h) = handler {
            let mut dc = DispatcherContext {
                ControlPc: pc as u64,
                ImageBase: base as u64,
                FunctionEntry: f,
                EstablisherFrame: frame,
                TargetIp: 0,
                ContextRecord: &mut context,
                LanguageHandler: h as u64,
                HandlerData: data as u64,
                HistoryTable: 0,
                ScopeIndex: 0,
                Fill0: 0,
            };
            // SAFETY: a language handler of the frame, called as the ABI says.
            let r = unsafe { xl_call_handler(h, rec, frame, ctx, &mut dc, &outer) };
            match r {
                EXCEPTION_CONTINUE_EXECUTION_DISP => {
                    if rec.ExceptionFlags & EH_NONCONTINUABLE != 0 {
                        let mut inner = ExceptionRecord::new(STATUS_NONCONTINUABLE_EXCEPTION, EH_NONCONTINUABLE, 0, &[]);
                        inner.ExceptionRecord = rec;
                        report(&inner, ctx, "continued a noncontinuable exception");
                        crate::k32::process::flush_and_exit(STATUS_NONCONTINUABLE_EXCEPTION as i32);
                    }
                    return true;
                }
                EXCEPTION_CONTINUE_SEARCH_DISP => {}
                EXCEPTION_NESTED => rec.ExceptionFlags |= EH_NESTED_CALL,
                EXCEPTION_COLLIDED => {
                    // SAFETY: the handler pointed it at a context to go on from.
                    context = unsafe { *dc.ContextRecord };
                    next = context;
                    unwind::virtual_unwind(UNW_FLAG_NHANDLER, dc.ImageBase as usize, dc.FunctionEntry, &mut next);
                }
                _ => {
                    report(rec, ctx, "invalid disposition from a handler");
                    crate::k32::process::flush_and_exit(STATUS_INVALID_DISPOSITION as i32);
                }
            }
        }
        context = next;
    }
}

fn unhandled(rec: &mut ExceptionRecord, ctx: &mut Context) -> ! {
    let f = UNHANDLED_FILTER.load(Ordering::Acquire);
    if f != 0 {
        let mut ptrs = ExceptionPointers { ExceptionRecord: rec, ContextRecord: ctx };
        // SAFETY: `LPTOP_LEVEL_EXCEPTION_FILTER`.
        let f: extern "win64" fn(*mut ExceptionPointers) -> i32 = unsafe { std::mem::transmute(f) };
        if f(&mut ptrs) == EXCEPTION_CONTINUE_EXECUTION {
            // SAFETY: the context the filter asked to resume.
            unsafe { xl_restore(ctx, std::ptr::null()) }
        }
    }
    report(rec, ctx, "unhandled exception");
    crate::k32::process::flush_and_exit(rec.ExceptionCode as i32)
}

extern "win64" fn raise_exception_impl(code: u32, flags: u32, n: u32, args: *const u64, ctx: *mut Context) {
    // SAFETY: as passed; `ctx` is the stub's capture.
    let ctx = unsafe { &mut *ctx };
    let params: &[u64] = if args.is_null() || n == 0 {
        &[]
    } else {
        // SAFETY: `n` arguments, as the caller says.
        unsafe { std::slice::from_raw_parts(args, n.min(15) as usize) }
    };
    let mut rec = ExceptionRecord::new(code, flags & EH_NONCONTINUABLE, ctx.Rip, params);
    if dispatch(&mut rec, ctx) {
        // SAFETY: back to the caller, as the handler left the context.
        unsafe { xl_restore(ctx, std::ptr::null()) }
    }
    unhandled(&mut rec, ctx)
}

extern "win64" fn rtl_raise_impl(rec: *mut ExceptionRecord, ctx: *mut Context) {
    // SAFETY: as passed.
    let (rec, ctx) = unsafe { (&mut *rec, &mut *ctx) };
    rec.ExceptionAddress = ctx.Rip;
    if dispatch(rec, ctx) {
        // SAFETY: as above.
        unsafe { xl_restore(ctx, std::ptr::null()) }
    }
    unhandled(rec, ctx)
}

// --- Unwinding ---------------------------------------------------------------

extern "win64" fn unwind_ex_impl(
    target_frame: u64,
    target_ip: u64,
    rec: *mut ExceptionRecord,
    retval: u64,
    out: *mut Context,
    history: u64,
    caller: *mut Context,
) {
    // SAFETY: the stub's capture of the caller.
    let caller = unsafe { &*caller };
    let mut local = ExceptionRecord::new(STATUS_UNWIND, 0, caller.Rip, &[]);
    // SAFETY: the caller's record, if any.
    let rec = if rec.is_null() { &mut local } else { unsafe { &mut *rec } };
    rec.ExceptionFlags |= EH_UNWINDING;
    if target_frame == 0 {
        rec.ExceptionFlags |= EH_EXIT_UNWIND;
    }
    let (lo, hi) = stack_bounds_at(caller.Rsp);
    let mut context = *caller;
    loop {
        let pc = context.Rip as usize;
        if pc == 0 || context.Rsp < lo || context.Rsp >= hi {
            if target_frame == 0 {
                crate::thread::exit_current(0);
            }
            report(rec, &context, "unwound past the end of the stack");
            crate::k32::process::flush_and_exit(STATUS_INVALID_DISPOSITION as i32);
        }
        let Some((base, f)) = unwind::lookup(pc) else {
            unwind::leaf_unwind(&mut context);
            continue;
        };
        let mut next = context;
        let (handler, data, frame) = unwind::virtual_unwind(UNW_FLAG_UHANDLER, base, f, &mut next);
        if target_frame != 0 && frame > target_frame {
            report(rec, &context, "unwind target frame not on the stack");
            crate::k32::process::flush_and_exit(STATUS_INVALID_DISPOSITION as i32);
        }
        if frame == target_frame {
            rec.ExceptionFlags |= EH_TARGET_UNWIND;
        }
        if let Some(h) = handler {
            let outer = context;
            let mut dc = DispatcherContext {
                ControlPc: pc as u64,
                ImageBase: base as u64,
                FunctionEntry: f,
                EstablisherFrame: frame,
                TargetIp: target_ip,
                ContextRecord: &mut context,
                LanguageHandler: h as u64,
                HandlerData: data as u64,
                HistoryTable: history,
                ScopeIndex: 0,
                Fill0: 0,
            };
            // SAFETY: an unwind handler of the frame.
            let r = unsafe { xl_call_handler(h, rec, frame, &mut context, &mut dc, &outer) };
            match r {
                EXCEPTION_CONTINUE_SEARCH_DISP => {}
                EXCEPTION_COLLIDED => {
                    // SAFETY: the handler pointed it at a context to go on from.
                    context = unsafe { *dc.ContextRecord };
                    next = context;
                    unwind::virtual_unwind(UNW_FLAG_NHANDLER, dc.ImageBase as usize, dc.FunctionEntry, &mut next);
                    rec.ExceptionFlags |= EH_COLLIDED_UNWIND;
                }
                _ => {
                    report(rec, &context, "invalid disposition from an unwind handler");
                    crate::k32::process::flush_and_exit(STATUS_INVALID_DISPOSITION as i32);
                }
            }
            rec.ExceptionFlags &= !EH_COLLIDED_UNWIND;
        }
        if frame == target_frame {
            break;
        }
        context = next;
    }
    context.Rax = retval;
    context.Rip = target_ip;
    if !out.is_null() {
        // SAFETY: the caller's buffer.
        unsafe { *out = context };
    }
    if rec.ExceptionCode == STATUS_UNWIND_CONSOLIDATE && rec.NumberParameters >= 1 {
        consolidate(&context, rec);
    }
    // SAFETY: the target frame's context.
    unsafe { xl_restore(&context, std::ptr::null()) }
}

/// Runs the consolidation callback of `rec` on the stack of `context`, then
/// resumes there at what it returns.
fn consolidate(context: &Context, rec: &ExceptionRecord) -> ! {
    let here = &raw const context as usize;
    let mut boxed = Box::new((*context, *rec, here));
    let callback = boxed.1.ExceptionInformation[0] as usize;
    boxed.1.ExceptionInformation[10] = &boxed.0.Rbx as *const u64 as u64;
    let p: *mut (Context, ExceptionRecord, usize) = &mut *boxed;
    CONSOLIDATING.with(|c| {
        let mut c = c.borrow_mut();
        // A consolidation whose callback ran at or below this stack point
        // was left (its catch block threw on): forget it.
        c.retain(|b| b.2 > here);
        c.push(boxed);
    });
    // SAFETY: the callback as the record names it; heap context and record.
    unsafe { xl_consolidate(&mut (*p).0, callback, &mut (*p).1) }
}

extern "C" fn consolidate_done(ctx: *mut Context, continuation: u64) -> ! {
    let mut c = *CONSOLIDATING.with(|list| {
        let mut list = list.borrow_mut();
        let i = list.iter().rposition(|b| std::ptr::eq(&b.0, ctx)).expect("a consolidation in flight");
        list.remove(i)
    });
    c.0.Rip = continuation;
    // SAFETY: the target context, at the catch block's continuation.
    unsafe { xl_restore(&c.0, std::ptr::null()) }
}

/// `RtlRestoreContext(context, record)`.
pub extern "win64" fn RtlRestoreContext(ctx: *mut Context, rec: *mut ExceptionRecord) {
    // SAFETY: as passed by the title.
    let ctx = unsafe { &*ctx };
    if !rec.is_null() {
        // SAFETY: as passed.
        let rec = unsafe { &*rec };
        if rec.ExceptionCode == STATUS_UNWIND_CONSOLIDATE && rec.NumberParameters >= 1 {
            consolidate(ctx, rec);
        }
    }
    // SAFETY: the context to resume.
    unsafe { xl_restore(ctx, std::ptr::null()) }
}

pub extern "win64" fn RtlLookupFunctionEntry(pc: u64, base: *mut u64, _history: usize) -> *const RuntimeFunction {
    match unwind::lookup(pc as usize) {
        Some((b, f)) => {
            if !base.is_null() {
                // SAFETY: the caller's out parameter.
                unsafe { *base = b as u64 };
            }
            f
        }
        None => std::ptr::null(),
    }
}

#[allow(clippy::too_many_arguments)]
pub extern "win64" fn RtlVirtualUnwind(
    kind: u32,
    base: u64,
    pc: u64,
    f: *const RuntimeFunction,
    ctx: *mut Context,
    data: *mut u64,
    frame: *mut u64,
    _pointers: usize,
) -> usize {
    // SAFETY: as passed by the title.
    let ctx = unsafe { &mut *ctx };
    ctx.Rip = pc;
    let (h, d, fr) = unwind::virtual_unwind(kind, base as usize, f, ctx);
    // SAFETY: the caller's out parameters.
    unsafe {
        if !data.is_null() {
            *data = d as u64;
        }
        if !frame.is_null() {
            *frame = fr;
        }
    }
    h.unwrap_or(0)
}

pub extern "win64" fn RtlPcToFileHeader(pc: usize, base: *mut usize) -> usize {
    let b = crate::image::image_at(pc).map_or(0, |m| m.base);
    if !base.is_null() {
        // SAFETY: the caller's out parameter.
        unsafe { *base = b };
    }
    b
}

pub extern "win64" fn RtlAddFunctionTable(table: usize, count: u32, base: u64) -> u32 {
    unwind::add_table(table, count as usize, base as usize);
    // SAFETY: the title's table, `count` entries.
    let t = unsafe { std::slice::from_raw_parts(table as *const RuntimeFunction, count as usize) };
    if let (Some(lo), Some(hi)) = (t.iter().map(|f| f.BeginAddress).min(), t.iter().map(|f| f.EndAddress).max()) {
        crate::image::add_signal_range(base as usize + lo as usize, (hi - lo) as usize);
    }
    1
}

pub extern "win64" fn RtlDeleteFunctionTable(table: usize) -> u32 {
    u32::from(unwind::remove_table(table))
}

// --- Reports -----------------------------------------------------------------

pub fn where_is(pc: u64) -> String {
    match crate::image::image_at(pc as usize) {
        Some(m) => format!("{}+{:#x}", m.name, pc as usize - m.base),
        None => {
            // One of ours (our program or a library): its file and offset,
            // for `addr2line`/`nm` (no symbols are exported).
            let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
            // SAFETY: dladdr only reads its loader's tables.
            if pc != 0 && unsafe { libc::dladdr(pc as *const libc::c_void, &mut info) } != 0 && !info.dli_fbase.is_null() {
                // SAFETY: a C string of the loader's, when not null.
                let file = (!info.dli_fname.is_null()).then(|| unsafe { std::ffi::CStr::from_ptr(info.dli_fname) }.to_string_lossy().rsplit('/').next().unwrap_or("").to_owned()).unwrap_or_default();
                format!("{pc:#x} ({file}+{:#x})", pc as usize - info.dli_fbase as usize)
            } else {
                format!("{pc:#x}")
            }
        }
    }
}

/// Writes what happened to stderr: the exception, the registers, the frames.
pub fn report(rec: &ExceptionRecord, ctx: &Context, what: &str) {
    let mut s = format!(
        "xel-linux: {what}: code {:#010x} at {}",
        rec.ExceptionCode,
        where_is(rec.ExceptionAddress)
    );
    if rec.ExceptionCode == STATUS_ACCESS_VIOLATION && rec.NumberParameters >= 2 {
        let kind = match rec.ExceptionInformation[0] {
            0 => "reading",
            1 => "writing",
            _ => "executing",
        };
        s += &format!(" ({kind} {:#x})", rec.ExceptionInformation[1]);
    }
    if rec.ExceptionCode == 0xE06D_7363 && rec.NumberParameters >= 4 {
        s += &cxx_exception_text(rec.ExceptionInformation[1] as usize, rec.ExceptionInformation[2] as usize, rec.ExceptionInformation[3] as usize);
    }
    s += &format!(
        "\n  rax {:016x} rbx {:016x} rcx {:016x} rdx {:016x}\n  rsi {:016x} rdi {:016x} rbp {:016x} rsp {:016x}\n  r8  {:016x} r9  {:016x} r10 {:016x} r11 {:016x}\n  r12 {:016x} r13 {:016x} r14 {:016x} r15 {:016x}",
        ctx.Rax, ctx.Rbx, ctx.Rcx, ctx.Rdx, ctx.Rsi, ctx.Rdi, ctx.Rbp, ctx.Rsp, ctx.R8, ctx.R9, ctx.R10, ctx.R11, ctx.R12, ctx.R13, ctx.R14, ctx.R15
    );
    // Where the registers that point into the space are: which reservation,
    // which pool page and who else shows it (a page with two owners shows).
    for (name, v) in [("rax", ctx.Rax), ("rbx", ctx.Rbx), ("rcx", ctx.Rcx), ("rdx", ctx.Rdx), ("rsi", ctx.Rsi), ("rdi", ctx.Rdi), ("rbp", ctx.Rbp), ("r8", ctx.R8), ("r9", ctx.R9), ("r10", ctx.R10), ("r11", ctx.R11), ("r12", ctx.R12), ("r13", ctx.R13), ("r14", ctx.R14), ("r15", ctx.R15)] {
        if let Some(d) = crate::um::describe(v as usize) {
            s += &format!("\n  {name}: {d}");
        }
    }
    if std::env::var_os("XEL_CRASH_DUMP").is_some() {
        s += &register_dump(ctx);
    }
    // `XEL_CRASH_MEM=addr:len[,addr:len]`: those bytes, 32 a line.
    if let Ok(spec) = std::env::var("XEL_CRASH_MEM") {
        for part in spec.split(',') {
            let Some((a, l)) = part.split_once(':') else { continue };
            let parse = |t: &str| u64::from_str_radix(t.trim_start_matches("0x"), 16).ok();
            let (Some(a), Some(l)) = (parse(a), parse(l)) else { continue };
            let mut v = vec![0u8; l as usize];
            let local = libc::iovec { iov_base: v.as_mut_ptr().cast(), iov_len: v.len() };
            let remote = libc::iovec { iov_base: a as *mut _, iov_len: v.len() };
            // SAFETY: a read of our own memory that fails instead of faulting.
            if unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) } != v.len() as isize {
                continue;
            }
            for (i, line) in v.chunks(32).enumerate() {
                let q: Vec<String> = line.chunks(8).map(|c| { let mut b = [0u8; 8]; b[..c.len()].copy_from_slice(c); format!("{:016x}", u64::from_le_bytes(b)) }).collect();
                s += &format!("\n  {:#x}: {}", a + 32 * i as u64, q.join(" "));
            }
        }
    }
    // The word at rsp: the return address when a call went somewhere wrong.
    {
        let mut w = [0u8; 8];
        let local = libc::iovec { iov_base: w.as_mut_ptr().cast(), iov_len: 8 };
        let remote = libc::iovec { iov_base: ctx.Rsp as *mut _, iov_len: 8 };
        // SAFETY: a read of our own memory that fails instead of faulting.
        if unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) } == 8 {
            s += &format!("\n  [rsp]: {}", where_is(u64::from_le_bytes(w)));
        }
        for (name, v) in [("rax", ctx.Rax), ("rcx", ctx.Rcx), ("r11", ctx.R11)] {
            if crate::image::image_at(v as usize).is_none() && crate::um::describe(v as usize).is_none() {
                let w = where_is(v);
                if w.contains('(') {
                    s += &format!("\n  {name}: {w}");
                }
            }
        }
    }
    s += "\n  frames:";
    let mut c = *ctx;
    let (lo, hi) = stack_bounds_at(c.Rsp);
    for _ in 0..24 {
        if c.Rip == 0 || c.Rsp < lo || c.Rsp >= hi {
            break;
        }
        s += &format!(" {}", where_is(c.Rip));
        match unwind::lookup(c.Rip as usize) {
            Some((b, f)) => {
                unwind::virtual_unwind(UNW_FLAG_NHANDLER, b, f, &mut c);
            }
            None if title_pc(c.Rip as usize) => unwind::leaf_unwind(&mut c),
            None => break,
        }
    }
    eprintln!("{s}");
}

/// The return addresses of the title frames from `start` up, skipping
/// `skip` of them, at most `count`.
pub fn backtrace_from(start: &Context, skip: usize, count: usize) -> Vec<usize> {
    let mut c = *start;
    let (lo, hi) = stack_bounds_at(c.Rsp);
    let mut out = Vec::new();
    let mut n = 0;
    while out.len() < count && n < 256 {
        if c.Rip == 0 || c.Rsp < lo || c.Rsp >= hi || !title_pc(c.Rip as usize) {
            break;
        }
        if n >= skip {
            out.push(c.Rip as usize);
        }
        n += 1;
        match unwind::lookup(c.Rip as usize) {
            Some((b, f)) => {
                unwind::virtual_unwind(UNW_FLAG_NHANDLER, b, f, &mut c);
            }
            None => unwind::leaf_unwind(&mut c),
        }
    }
    out
}

/// `RtlCaptureStackBackTrace` for title callers: the caller's stack
/// pointer and frame pointer are taken at entry.
#[unsafe(naked)]
pub unsafe extern "win64" fn RtlCaptureStackBackTrace(_skip: u32, _count: u32, _frames: *mut usize, _hash: *mut u32) -> u16 {
    core::arch::naked_asm!(
        "mov rax, rsp",
        "sub rsp, 0x38",
        "mov [rsp + 0x20], rax",
        "mov [rsp + 0x28], rbp",
        "call {inner}",
        "add rsp, 0x38",
        "ret",
        inner = sym capture_back_trace,
    )
}

extern "win64" fn capture_back_trace(skip: u32, count: u32, frames: *mut usize, hash: *mut u32, rsp: usize, rbp: usize) -> u16 {
    // SAFETY: zeroed context; the caller's return address at `rsp`.
    let mut c: Context = unsafe { std::mem::zeroed() };
    // SAFETY: as above.
    c.Rip = unsafe { *(rsp as *const u64) };
    c.Rsp = rsp as u64 + 8;
    c.Rbp = rbp as u64;
    let pcs = backtrace_from(&c, skip as usize, count as usize);
    let mut sum = 0u32;
    for (i, &pc) in pcs.iter().enumerate() {
        // SAFETY: the caller's array of `count`.
        unsafe { *frames.add(i) = pc };
        sum = sum.wrapping_add(pc as u32);
    }
    if !hash.is_null() {
        // SAFETY: out parameter.
        unsafe { *hash = sum };
    }
    pcs.len() as u16
}

/// What a C++ exception was: its first type's name and, for one derived
/// from `std::exception`, its message (`_What` after the vtable).
fn cxx_exception_text(object: usize, info: usize, base: usize) -> String {
    let read = |at: usize, n: usize| -> Option<Vec<u8>> {
        let mut v = vec![0u8; n];
        let local = libc::iovec { iov_base: v.as_mut_ptr().cast(), iov_len: n };
        let remote = libc::iovec { iov_base: at as *mut _, iov_len: n };
        // SAFETY: a read of our own memory that fails instead of faulting.
        (unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) } == n as isize).then_some(v)
    };
    let u32_at = |at: usize| read(at, 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let u64_at = |at: usize| read(at, 8).map(|b| u64::from_le_bytes(b.try_into().unwrap()));
    let cstr = |at: usize| {
        let b = read(at, 200).unwrap_or_default();
        String::from_utf8_lossy(&b[..b.iter().position(|&c| c == 0).unwrap_or(b.len())]).into_owned()
    };
    let mut out = String::new();
    // ThrowInfo: attributes, unwind, forward compat, catchable types (RVAs).
    if let Some(types) = u32_at(info + 12)
        && let Some(first) = u32_at(base + types as usize + 4)
        && let Some(td) = u32_at(base + first as usize + 4)
    {
        let name = cstr(base + td as usize + 16);
        out += &format!(" C++ {name}");
        // A thrown number (`.H` int, `.J` long: often an HRESULT).
        if name.len() <= 3
            && let Some(v) = u32_at(object)
        {
            return out + &format!(" = {v:#010x}");
        }
    }
    if let Some(what) = u64_at(object + 8)
        && what > 0x10000
    {
        let text = cstr(what as usize);
        if !text.is_empty() && text.chars().all(|c| !c.is_control()) {
            out += &format!(": \"{text}\"");
        }
    }
    out
}

/// `XEL_CRASH_DUMP`: what each register points at (64 bytes, then one
/// level further for the first two pointers there).
fn register_dump(ctx: &Context) -> String {
    let read = |at: u64, n: usize| -> Option<Vec<u8>> {
        let mut v = vec![0u8; n];
        let local = libc::iovec { iov_base: v.as_mut_ptr().cast(), iov_len: n };
        let remote = libc::iovec { iov_base: at as *mut _, iov_len: n };
        // SAFETY: a read of our own memory that fails instead of faulting.
        (at > 0x10000 && unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) } == n as isize).then_some(v)
    };
    let line = |b: &[u8]| -> String {
        let hex: Vec<String> = b.chunks(8).map(|q| format!("{:016x}", u64::from_le_bytes(q.try_into().unwrap()))).collect();
        let text: String = b.iter().map(|&c| if (0x20..0x7f).contains(&c) { c as char } else { '.' }).collect();
        format!("{} |{text}|", hex.join(" "))
    };
    let mut s = String::new();
    for (name, v) in [
        ("rax", ctx.Rax), ("rbx", ctx.Rbx), ("rcx", ctx.Rcx), ("rdx", ctx.Rdx), ("rsi", ctx.Rsi), ("rdi", ctx.Rdi),
        ("r8", ctx.R8), ("r9", ctx.R9), ("r10", ctx.R10), ("r11", ctx.R11), ("r12", ctx.R12), ("r13", ctx.R13),
        ("r14", ctx.R14), ("r15", ctx.R15), ("rsp", ctx.Rsp),
    ] {
        let Some(b) = read(v, 64) else { continue };
        s += &format!("\n  [{name}] {}", line(&b));
        for k in 0..2 {
            let p = u64::from_le_bytes(b[8 * k..8 * k + 8].try_into().unwrap());
            if let Some(b2) = read(p, 64) {
                s += &format!("\n     +{:x} -> {}", 8 * k, line(&b2));
            }
        }
    }
    s
}
