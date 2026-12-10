//! The `kernel32` family (kernel32, kernelbase, ntdll and the core API sets):
//! what a title and its C runtime call, on Linux.

#![allow(non_snake_case, clippy::missing_safety_doc)]

pub mod file;
pub mod com;
pub mod fs;
pub mod pool;
pub mod sys;
pub mod heap;
pub mod misc;
pub mod process;
pub mod strings;
pub mod sync;
pub mod time;
pub mod tls;

use crate::exports::Family;

/// A NUL-terminated UTF-16 string.
///
/// # Safety
/// `p` must be null or point at a NUL-terminated UTF-16 string.
pub unsafe fn wstr(p: *const u16) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: by the caller.
    let n = unsafe { wlen(p) };
    // SAFETY: as above.
    String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(p, n) })
}

/// # Safety
/// As [`wstr`].
pub unsafe fn wlen(p: *const u16) -> usize {
    let mut n = 0;
    // SAFETY: by the caller.
    while unsafe { *p.add(n) } != 0 {
        n += 1;
    }
    n
}

/// A NUL-terminated byte string.
///
/// # Safety
/// `p` must be null or point at a NUL-terminated string.
pub unsafe fn astr(p: *const u8) -> String {
    if p.is_null() {
        return String::new();
    }
    // SAFETY: by the caller.
    unsafe { std::ffi::CStr::from_ptr(p as *const _) }.to_string_lossy().into_owned()
}

pub fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Writes `s` and a NUL into `buf` (`cap` u16s); returns the length without
/// the NUL, or the size needed (with it) when it does not fit.
///
/// # Safety
/// `buf` must have room for `cap` u16s.
pub unsafe fn put_wide(s: &str, buf: *mut u16, cap: usize) -> (usize, bool) {
    let w: Vec<u16> = s.encode_utf16().collect();
    if w.len() + 1 > cap || buf.is_null() {
        if cap > 0 && !buf.is_null() {
            let n = cap - 1;
            // SAFETY: inside `cap`.
            unsafe {
                std::ptr::copy_nonoverlapping(w.as_ptr(), buf, n);
                *buf.add(n) = 0;
            }
        }
        return (w.len() + 1, false);
    }
    // SAFETY: fits, checked above.
    unsafe {
        std::ptr::copy_nonoverlapping(w.as_ptr(), buf, w.len());
        *buf.add(w.len()) = 0;
    }
    (w.len(), true)
}

/// # Safety
/// `buf` must have room for `cap` bytes.
pub unsafe fn put_ansi(s: &str, buf: *mut u8, cap: usize) -> (usize, bool) {
    let b = s.as_bytes();
    if b.len() + 1 > cap || buf.is_null() {
        if cap > 0 && !buf.is_null() {
            // SAFETY: inside `cap`.
            unsafe {
                std::ptr::copy_nonoverlapping(b.as_ptr(), buf, cap - 1);
                *buf.add(cap - 1) = 0;
            }
        }
        return (b.len() + 1, false);
    }
    // SAFETY: fits.
    unsafe {
        std::ptr::copy_nonoverlapping(b.as_ptr(), buf, b.len());
        *buf.add(b.len()) = 0;
    }
    (b.len(), true)
}

pub fn families() -> Vec<Family> {
    use crate::except::*;
    use crate::thread::*;
    use file::*;
    use com::*;
    use fs::*;
    use pool::*;
    use sys::*;
    use heap::*;
    use misc::*;
    use process::*;
    use strings::*;
    use sync::*;
    use time::*;
    use tls::*;
    vec![crate::exports!("kernel32":
        // Exceptions and unwinding.
        RaiseException, RtlRaiseException, RtlUnwindEx, RtlUnwind, RtlCaptureContext, RtlRestoreContext,
        RtlLookupFunctionEntry, RtlVirtualUnwind, RtlPcToFileHeader, RtlAddFunctionTable, RtlDeleteFunctionTable,
        AddVectoredExceptionHandler, RemoveVectoredExceptionHandler, SetUnhandledExceptionFilter,
        UnhandledExceptionFilter,
        // Threads.
        CreateThread, ExitThread, ResumeThread, GetExitCodeThread, GetThreadId, GetCurrentThread,
        GetCurrentThreadId, GetCurrentProcess, GetCurrentProcessId, SetThreadPriority, GetThreadPriority,
        SwitchToThread, Sleep, SleepEx, SetThreadDescription, SetThreadAffinityMask, SetThreadIdealProcessor,
        GetCurrentProcessorNumber,
        // Process, environment, modules.
        ExitProcess, TerminateProcess, GetCommandLineA, GetCommandLineW, GetEnvironmentStringsW,
        FreeEnvironmentStringsW, GetEnvironmentVariableA, GetEnvironmentVariableW, SetEnvironmentVariableA,
        SetEnvironmentVariableW, GetStartupInfoW, GetModuleHandleA, GetModuleHandleW, GetModuleHandleExW,
        GetModuleFileNameA, GetModuleFileNameW, GetProcAddress, LoadLibraryA, LoadLibraryW, LoadLibraryExA,
        LoadLibraryExW, FreeLibrary, DisableThreadLibraryCalls,
        // Memory.
        GetProcessHeap, HeapAlloc, HeapFree, HeapReAlloc, HeapSize, HeapCreate, HeapDestroy, HeapValidate,
        HeapSetInformation, VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery,
        // Last error, TLS, FLS.
        GetLastError, SetLastError, TlsAlloc, TlsFree, TlsGetValue, TlsSetValue, FlsAlloc, FlsFree,
        FlsGetValue, FlsSetValue,
        // Synchronisation.
        InitializeCriticalSection, InitializeCriticalSectionAndSpinCount, InitializeCriticalSectionEx,
        EnterCriticalSection, LeaveCriticalSection, TryEnterCriticalSection, DeleteCriticalSection,
        InitializeSRWLock, AcquireSRWLockExclusive, AcquireSRWLockShared, ReleaseSRWLockExclusive,
        ReleaseSRWLockShared, TryAcquireSRWLockExclusive, TryAcquireSRWLockShared,
        InitializeConditionVariable, SleepConditionVariableCS, SleepConditionVariableSRW,
        WakeConditionVariable, WakeAllConditionVariable, WaitOnAddress, WakeByAddressSingle,
        WakeByAddressAll, CreateEventA, CreateEventW, CreateEventExW, SetEvent, ResetEvent, CreateMutexA,
        CreateMutexW, CreateMutexExW, ReleaseMutex, CreateSemaphoreA, CreateSemaphoreW, CreateSemaphoreExW,
        ReleaseSemaphore, WaitForSingleObject, WaitForSingleObjectEx, WaitForMultipleObjects,
        WaitForMultipleObjectsEx, CloseHandle, DuplicateHandle, InitOnceExecuteOnce, InitOnceBeginInitialize,
        InitOnceComplete, InitializeSListHead, InterlockedPushEntrySList, InterlockedPopEntrySList,
        InterlockedFlushSList, QueryDepthSList,
        // Files and console.
        GetStdHandle, SetStdHandle, WriteFile, ReadFile, GetOverlappedResult, GetOverlappedResultEx, CancelIo, CancelIoEx, GetFileType, GetConsoleMode, WriteConsoleW,
        GetConsoleCP, GetConsoleOutputCP, FlushFileBuffers, SetFilePointerEx, SetFilePointer, CreateFileA,
        CreateFileW, CreateFile2, GetFileSizeEx, GetFileSize, SetEndOfFile, GetFileAttributesW,
        GetFileAttributesA, GetFileAttributesExW, GetFileAttributesExA, SetFileAttributesW,
        GetFileInformationByHandle, GetFileTime, SetFileTime, DeleteFileW, DeleteFileA, CreateDirectoryW,
        CreateDirectoryA, RemoveDirectoryW, MoveFileExW, MoveFileW, CopyFileW, CopyFile2, CreateHardLinkW,
        CreateSymbolicLinkW, FindFirstFileW, FindFirstFileA, FindFirstFileExW, FindFirstFileExA,
        FindNextFileW, FindNextFileA, FindClose, GetFullPathNameW, GetFullPathNameA, GetCurrentDirectoryW,
        GetCurrentDirectoryA, SetCurrentDirectoryW, SetCurrentDirectoryA, GetTempPathW, GetTempPathA,
        GetDiskFreeSpaceExW, SetNamedPipeHandleState, WaitNamedPipeW,
        // Strings and code pages.
        GetACP, GetOEMCP, GetCPInfo, IsValidCodePage, MultiByteToWideChar, WideCharToMultiByte,
        GetStringTypeW, LCMapStringW, LCMapStringEx, CompareStringW, CompareStringEx, CompareStringOrdinal,
        GetUserDefaultLCID, GetUserDefaultLocaleName, GetLocaleInfoW, GetLocaleInfoEx, IsValidLocale,
        // Time.
        QueryPerformanceCounter, QueryPerformanceFrequency, GetSystemTimeAsFileTime,
        GetSystemTimePreciseAsFileTime, GetTickCount, GetTickCount64, GetSystemTime, GetLocalTime,
        FileTimeToSystemTime, SystemTimeToFileTime, GetTimeZoneInformation,
        // Misc.
        IsDebuggerPresent, IsProcessorFeaturePresent, EncodePointer, DecodePointer, OutputDebugStringA,
        OutputDebugStringW, GetSystemInfo, GetNativeSystemInfo, GlobalMemoryStatusEx, DebugBreak,
        GetVersionExW, RtlGetVersion,
        // Thread pool.
        CreateThreadpoolWork, SubmitThreadpoolWork, WaitForThreadpoolWorkCallbacks, CloseThreadpoolWork,
        TrySubmitThreadpoolCallback, QueueUserWorkItem, CallbackMayRunLong, DisassociateCurrentThreadFromCallback,
        FreeLibraryWhenCallbackReturns, SetEventWhenCallbackReturns, CreateThreadpool, CloseThreadpool,
        SetThreadpoolThreadMaximum, SetThreadpoolThreadMinimum, CreateThreadpoolTimer, SetThreadpoolTimer,
        SetThreadpoolTimerEx, IsThreadpoolTimerSet, WaitForThreadpoolTimerCallbacks, CloseThreadpoolTimer,
        CreateThreadpoolWait, SetThreadpoolWait, WaitForThreadpoolWaitCallbacks, CloseThreadpoolWait,
        // COM and WinRT.
        CoInitializeEx, CoInitialize, CoUninitialize, CoGetApartmentType, CoGetContextToken, CoGetObjectContext,
        CoCreateInstance, CoCreateGuid, CoTaskMemAlloc, CoTaskMemRealloc, CoTaskMemFree, CoAddRefServerProcess,
        CoReleaseServerProcess, CoCreateFreeThreadedMarshaler, CoMarshalInterThreadInterfaceInStream,
        CoGetInterfaceAndReleaseStream, StringFromGUID2, PropVariantClear, WindowsCreateString,
        WindowsCreateStringReference, WindowsDeleteString, WindowsDuplicateString, WindowsGetStringLen,
        WindowsGetStringRawBuffer, WindowsIsStringEmpty, WindowsStringHasEmbeddedNull,
        WindowsCompareStringOrdinal, WindowsConcatString, RoInitialize, RoUninitialize, RoGetActivationFactory,
        RoActivateInstance, RoGetApartmentIdentifier, RoOriginateError, RoOriginateErrorW, RoTransformError,
        GetRestrictedErrorInfo, SetRestrictedErrorInfo, RoRegisterActivationFactories,
        RoRevokeActivationFactories, RoRegisterForApartmentShutdown, RoUnregisterForApartmentShutdown,
        // System.
        SuspendThread, OpenThread, GetProcessId, CreateRemoteThreadEx, CreateRemoteThread,
        GetCurrentThreadStackLimits, GetThreadGroupAffinity, SetThreadGroupAffinity, SetThreadIdealProcessorEx,
        SetProcessPriorityBoost, GetProcessPriorityBoost, InitializeProcThreadAttributeList,
        UpdateProcThreadAttribute, DeleteProcThreadAttributeList, FlushProcessWriteBuffers,
        RaiseFailFastException, RtlCaptureStackBackTrace, GetLogicalProcessorInformation,
        GetLogicalProcessorInformationEx, GetActiveProcessorCount, GetMaximumProcessorCount,
        GetActiveProcessorGroupCount, EventRegister, EventUnregister, EventSetInformation, EventWriteTransfer,
        EventWrite, EventEnabled, EventProviderEnabled, RegisterTraceGuidsW, UnregisterTraceGuids, TraceMessage,
        GetTraceEnableFlags, GetTraceEnableLevel, GetTraceLoggerHandle, RegOpenKeyExW, RegOpenKeyExA,
        RegOpenKeyW, RegQueryValueExW, RegCloseKey, FormatMessageW, FormatMessageA, LocalAlloc, LocalFree,
        GlobalAlloc, GlobalFree, VirtualQueryEx, FindResourceExW, FindResourceW, LoadResource, LockResource,
        SizeofResource, FileTimeToLocalFileTime, LocalFileTimeToFileTime, GetSystemTimeAdjustment,
        GetDateFormatEx, GetTimeFormatEx, GetDateFormatW, GetTimeFormatW, GetStringTypeExW,
        GetUserDefaultGeoName, GetUserDefaultUILanguage, GetSystemDefaultUILanguage, GetUserDefaultLangID,
        GetSystemDefaultLangID, GetSystemDefaultLCID, LocaleNameToLCID, LCIDToLocaleName, lstrlenW, lstrlenA,
        lstrcmpW, lstrcmpiW, GetConsoleScreenBufferInfo, GetConsoleWindow, WerRegisterFile,
        WerRegisterMemoryBlock, WerSetFlags, RegisterAppStateChangeNotification,
        UnregisterAppStateChangeNotification, RegisterAppConstrainedChangeNotification,
        UnregisterAppConstrainedChangeNotification,
    )]
}
