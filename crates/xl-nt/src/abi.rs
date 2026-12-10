//! Windows x64 structures the title and its runtime read and write, laid out
//! exactly as on Windows (offsets checked below). From the public Windows SDK
//! documentation of these types.

#![allow(non_snake_case, non_camel_case_types, dead_code)]

pub const CONTEXT_AMD64: u32 = 0x0010_0000;
pub const CONTEXT_CONTROL: u32 = CONTEXT_AMD64 | 0x1;
pub const CONTEXT_INTEGER: u32 = CONTEXT_AMD64 | 0x2;
pub const CONTEXT_SEGMENTS: u32 = CONTEXT_AMD64 | 0x4;
pub const CONTEXT_FLOATING_POINT: u32 = CONTEXT_AMD64 | 0x8;
pub const CONTEXT_FULL: u32 = CONTEXT_CONTROL | CONTEXT_INTEGER | CONTEXT_FLOATING_POINT;

/// `CONTEXT` (x64), 1232 bytes, 16-aligned.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Context {
    pub P1Home: u64,
    pub P2Home: u64,
    pub P3Home: u64,
    pub P4Home: u64,
    pub P5Home: u64,
    pub P6Home: u64,
    pub ContextFlags: u32,
    pub MxCsr: u32,
    pub SegCs: u16,
    pub SegDs: u16,
    pub SegEs: u16,
    pub SegFs: u16,
    pub SegGs: u16,
    pub SegSs: u16,
    pub EFlags: u32,
    pub Dr0: u64,
    pub Dr1: u64,
    pub Dr2: u64,
    pub Dr3: u64,
    pub Dr6: u64,
    pub Dr7: u64,
    pub Rax: u64,
    pub Rcx: u64,
    pub Rdx: u64,
    pub Rbx: u64,
    pub Rsp: u64,
    pub Rbp: u64,
    pub Rsi: u64,
    pub Rdi: u64,
    pub R8: u64,
    pub R9: u64,
    pub R10: u64,
    pub R11: u64,
    pub R12: u64,
    pub R13: u64,
    pub R14: u64,
    pub R15: u64,
    pub Rip: u64,
    /// `XMM_SAVE_AREA32`: the FXSAVE image; XMM0 at byte 0xa0.
    pub FltSave: [u8; 512],
    pub VectorRegister: [[u8; 16]; 26],
    pub VectorControl: u64,
    pub DebugControl: u64,
    pub LastBranchToRip: u64,
    pub LastBranchFromRip: u64,
    pub LastExceptionToRip: u64,
    pub LastExceptionFromRip: u64,
}

impl Context {
    pub fn zeroed() -> Self {
        // SAFETY: plain integers.
        unsafe { std::mem::zeroed() }
    }

    /// Integer register by its x64 number (0 = rax ... 15 = r15).
    pub fn reg(&self, n: u8) -> u64 {
        // SAFETY: Rax..R15 are 16 consecutive u64.
        unsafe { *(&self.Rax as *const u64).add(n as usize) }
    }

    pub fn reg_mut(&mut self, n: u8) -> &mut u64 {
        // SAFETY: as above.
        unsafe { &mut *(&mut self.Rax as *mut u64).add(n as usize) }
    }

    /// XMM register `n` (0..16) in the FXSAVE image.
    pub fn xmm_mut(&mut self, n: u8) -> &mut [u8; 16] {
        let at = 0xa0 + 16 * n as usize;
        (&mut self.FltSave[at..at + 16]).try_into().unwrap()
    }
}

pub const EXCEPTION_MAXIMUM_PARAMETERS: usize = 15;

/// `EXCEPTION_RECORD` (x64), 0x98 bytes.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ExceptionRecord {
    pub ExceptionCode: u32,
    pub ExceptionFlags: u32,
    pub ExceptionRecord: *mut ExceptionRecord,
    pub ExceptionAddress: u64,
    pub NumberParameters: u32,
    pub ExceptionInformation: [u64; EXCEPTION_MAXIMUM_PARAMETERS],
}

impl ExceptionRecord {
    pub fn new(code: u32, flags: u32, address: u64, params: &[u64]) -> Self {
        let mut info = [0; EXCEPTION_MAXIMUM_PARAMETERS];
        let n = params.len().min(EXCEPTION_MAXIMUM_PARAMETERS);
        info[..n].copy_from_slice(&params[..n]);
        Self {
            ExceptionCode: code,
            ExceptionFlags: flags,
            ExceptionRecord: std::ptr::null_mut(),
            ExceptionAddress: address,
            NumberParameters: n as u32,
            ExceptionInformation: info,
        }
    }
}

#[repr(C)]
pub struct ExceptionPointers {
    pub ExceptionRecord: *mut ExceptionRecord,
    pub ContextRecord: *mut Context,
}

/// `RUNTIME_FUNCTION`: one `.pdata` entry.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct RuntimeFunction {
    pub BeginAddress: u32,
    pub EndAddress: u32,
    pub UnwindData: u32,
}

/// `DISPATCHER_CONTEXT` (x64).
#[repr(C)]
pub struct DispatcherContext {
    pub ControlPc: u64,
    pub ImageBase: u64,
    pub FunctionEntry: *const RuntimeFunction,
    pub EstablisherFrame: u64,
    pub TargetIp: u64,
    pub ContextRecord: *mut Context,
    pub LanguageHandler: u64,
    pub HandlerData: u64,
    pub HistoryTable: u64,
    pub ScopeIndex: u32,
    pub Fill0: u32,
}

// Exception flags.
pub const EH_NONCONTINUABLE: u32 = 0x01;
pub const EH_UNWINDING: u32 = 0x02;
pub const EH_EXIT_UNWIND: u32 = 0x04;
pub const EH_STACK_INVALID: u32 = 0x08;
pub const EH_NESTED_CALL: u32 = 0x10;
pub const EH_TARGET_UNWIND: u32 = 0x20;
pub const EH_COLLIDED_UNWIND: u32 = 0x40;

// Dispositions.
pub const EXCEPTION_CONTINUE_EXECUTION_DISP: u32 = 0;
pub const EXCEPTION_CONTINUE_SEARCH_DISP: u32 = 1;
pub const EXCEPTION_NESTED: u32 = 2;
pub const EXCEPTION_COLLIDED: u32 = 3;

// Filter results.
pub const EXCEPTION_EXECUTE_HANDLER: i32 = 1;
pub const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
pub const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;

// Codes.
pub const STATUS_ACCESS_VIOLATION: u32 = 0xC000_0005;
pub const STATUS_IN_PAGE_ERROR: u32 = 0xC000_0006;
pub const STATUS_ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;
pub const STATUS_NONCONTINUABLE_EXCEPTION: u32 = 0xC000_0025;
pub const STATUS_INVALID_DISPOSITION: u32 = 0xC000_0026;
pub const STATUS_UNWIND: u32 = 0xC000_0027;
pub const STATUS_INTEGER_DIVIDE_BY_ZERO: u32 = 0xC000_0094;
pub const STATUS_INTEGER_OVERFLOW: u32 = 0xC000_0095;
pub const STATUS_PRIVILEGED_INSTRUCTION: u32 = 0xC000_0096;
pub const STATUS_STACK_OVERFLOW: u32 = 0xC000_00FD;
pub const STATUS_STACK_BUFFER_OVERRUN: u32 = 0xC000_0409;
pub const STATUS_BREAKPOINT: u32 = 0x8000_0003;
pub const STATUS_SINGLE_STEP: u32 = 0x8000_0004;
pub const STATUS_UNWIND_CONSOLIDATE: u32 = 0x8000_0029;
pub const STATUS_FLOAT_DIVIDE_BY_ZERO: u32 = 0xC000_008E;
pub const STATUS_FLOAT_INVALID_OPERATION: u32 = 0xC000_0090;
pub const STATUS_FLOAT_OVERFLOW: u32 = 0xC000_0091;
pub const STATUS_FLOAT_UNDERFLOW: u32 = 0xC000_0093;
pub const STATUS_FLOAT_INEXACT_RESULT: u32 = 0xC000_008F;

// Unwind info.
pub const UNW_FLAG_NHANDLER: u32 = 0;
pub const UNW_FLAG_EHANDLER: u32 = 1;
pub const UNW_FLAG_UHANDLER: u32 = 2;
pub const UNW_FLAG_CHAININFO: u32 = 4;

const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<Context>() == 0x4d0);
    assert!(offset_of!(Context, ContextFlags) == 0x30);
    assert!(offset_of!(Context, MxCsr) == 0x34);
    assert!(offset_of!(Context, SegCs) == 0x38);
    assert!(offset_of!(Context, EFlags) == 0x44);
    assert!(offset_of!(Context, Rax) == 0x78);
    assert!(offset_of!(Context, Rsp) == 0x98);
    assert!(offset_of!(Context, Rip) == 0xf8);
    assert!(offset_of!(Context, FltSave) == 0x100);
    assert!(offset_of!(Context, VectorRegister) == 0x300);
    assert!(size_of::<ExceptionRecord>() == 0x98);
    assert!(offset_of!(ExceptionRecord, ExceptionInformation) == 0x20);
    assert!(size_of::<DispatcherContext>() == 0x50);
};
