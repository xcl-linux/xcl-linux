//! The Universal C Runtime for console titles, on glibc: the functions a
//! title (and its own `vcruntime140`/`msvcp140`) imports from `ucrtbase`
//! and the `api-ms-win-crt-*` sets. Everything is `extern "win64"`; MSVC
//! types differ from glibc's (`long` is 32-bit, `wchar_t` is UTF-16), so
//! nothing is forwarded blindly.

#![allow(non_snake_case, non_upper_case_globals, clippy::missing_safety_doc)]

pub mod fmt;
pub mod locale;
pub mod math;
pub mod rt;
pub mod scan;
pub mod startup;
pub mod stdio;
pub mod string;
pub mod time;
pub mod va;

/// Registers the C runtime's exports (`ucrtbase` and the CRT API sets).
pub fn register() {
    static DONE: std::sync::Once = std::sync::Once::new();
    DONE.call_once(|| {
        time::start_clock();
        xl_nt::k32::process::add_exit_hook(stdio::flush_all);
        xl_nt::exports::register("ucrtbase", exports());
    });
}

fn exports() -> Vec<xl_nt::exports::Export> {
    use locale::*;
    use math::*;
    use rt::*;
    use startup::*;
    use stdio::*;
    use string::*;
    use time::*;
    xl_nt::exports!("ucrtbase":
        // errno, invalid parameters, heap.
        _errno, __doserrno, _get_errno, _set_errno, _set_invalid_parameter_handler,
        _get_invalid_parameter_handler, _set_thread_local_invalid_parameter_handler,
        _get_thread_local_invalid_parameter_handler, _invalid_parameter_noinfo,
        _invalid_parameter_noinfo_noreturn, _invoke_watson, malloc, _malloc_base, calloc, _calloc_base,
        realloc, _realloc_base, free, _free_base, _msize, _recalloc, _aligned_malloc, _aligned_offset_malloc,
        _aligned_free, _aligned_realloc, _aligned_msize, _set_new_handler, _query_new_handler, _set_new_mode,
        _query_new_mode, _callnewh,
        // Locale.
        setlocale, _wsetlocale, localeconv, ___lc_codepage_func, ___lc_collate_cp_func, ___lc_locale_name_func,
        ___mb_cur_max_func, __mb_cur_max_func, _lock_locales, _unlock_locales, _configthreadlocale,
        _create_locale, _wcreate_locale, _free_locale, _get_current_locale,
        // Strings.
        strlen, strnlen, __strncnt, strcmp, strncmp, strcpy, strncpy, strcat, strncat, strchr, strrchr, strstr,
        strcspn, strspn, strpbrk, strtok, strtok_s, _stricmp, _strnicmp, _strdup, strcpy_s, strncpy_s, strcat_s,
        strncat_s, wcscpy_s, wcsncpy_s, wcscat_s, wcsncat_s, strerror, strerror_s, wcslen, wcsnlen, wcscmp,
        wcsncmp, _wcsicmp, _wcsnicmp, wcscoll, _wcsicoll, wcsncpy, wcscpy, wcscat, wcschr, wcsrchr, wcsstr,
        wcstok_s, wcstok, _wcsdup, wcspbrk, wcsspn, wcscspn,
        __pctype_func, _isctype, isalpha, isupper, islower, isdigit, isxdigit, isspace, ispunct, isalnum,
        isprint, isgraph, iscntrl, isblank, tolower, toupper, _tolower, _toupper, iswalpha, iswdigit, iswxdigit,
        iswspace, iswalnum, iswupper, iswlower, iswpunct, iswctype, towlower, towupper, btowc, wctob,
        strtol, strtoll, _strtoi64, strtoul, strtoull, _strtoui64, wcstol, wcstoll, wcstoul, wcstoull,
        _wcstoi64, _wcstoui64, atoi, atol, atoll, _atoi64, _wtoi, _wtol, _wtoi64, strtod, strtof, atof, wcstod,
        wcstof, _wtof, _itoa, _i64toa, _itoa_s, _itow_s, _i64toa_s, _ui64toa_s, wcstombs, wcstombs_s, mbstowcs,
        mbstowcs_s, memset, memcpy, memmove, memcmp, memchr, memcpy_s, memmove_s, wmemcpy_s, qsort, qsort_s, bsearch, bsearch_s, srand, rand, rand_s,
        // Math.
        acos, asin, atan, atan2, cos, sin, tan, cosh, sinh, tanh, acosh, asinh, atanh, exp, exp2, expm1, log,
        log10, log1p, log2, pow, sqrt, cbrt, hypot, ceil, floor, round, trunc, fmod, remainder, erf, erfc,
        tgamma, lgamma, nextafter, copysign, fdim, fma, rint, nearbyint, logb, ilogb, scalbn, ldexp, acosf,
        asinf, atanf, atan2f, cosf, sinf, tanf, coshf, sinhf, tanhf, expf, exp2f, expm1f, logf, log10f, log1pf,
        log2f, powf, sqrtf, cbrtf, hypotf, ceilf, floorf, roundf, truncf, fmodf, remainderf, erff, erfcf,
        nextafterf, copysignf, fmaf, rintf, ldexpf, fabs, fabsf, fmax, fmin, fmaxf, fminf, frexp, frexpf, modf,
        modff, lround, lroundf, llround, llroundf, lrint, lrintf, llrint, nexttowardf, nexttoward, _isnan,
        _finite, _hypot, _dtest, _ldtest, _fdtest, _dsign, _ldsign, _fdsign, _dclass, _fdclass,
        __setusermatherr, abs, labs, llabs, _abs64, div, ldiv, _controlfp, _controlfp_s, _clearfp, _statusfp,
        _fpreset,
        // Start and exit, environment, signals, threads.
        _configure_narrow_argv, _configure_wide_argv, __p___argc, __p___argv, __p___wargv, __p__acmdln,
        __p__wcmdln, _get_narrow_winmain_command_line, _get_wide_winmain_command_line, _get_pgmptr,
        _get_wpgmptr, _initialize_narrow_environment, _initialize_wide_environment, _get_initial_narrow_environment, _get_initial_wide_environment, __p__environ,
        __p__wenviron, getenv, _wgetenv, getenv_s, _dupenv_s, _putenv_s, _wputenv_s, _putenv, _initterm,
        _initterm_e, _initialize_onexit_table, _register_onexit_function, _execute_onexit_table, _crt_atexit,
        atexit, _crt_at_quick_exit, at_quick_exit, _register_thread_local_exe_atexit_callback, exit,
        quick_exit, _exit, _Exit, _cexit, _c_exit, _set_app_type, _set_fmode, _get_fmode, __p__fmode,
        __p__commode, _seh_filter_exe, _seh_filter_dll, signal, raise, abort, set_terminate, _get_terminate,
        terminate, _set_abort_behavior, _wassert, _assert, _beginthreadex, _endthreadex, _beginthread,
        _endthread,
        // stdio.
        _open, _wopen, _sopen_s, _wsopen_s, _close, _read, _write, _lseeki64, _lseek, _telli64, _tell,
        _filelengthi64, _filelength, _eof, _setmode, _isatty, _commit, _dup, _dup2, _get_osfhandle,
        _open_osfhandle, __acrt_iob_func, __iob_func, fopen, _wfopen, _fsopen, _wfsopen, fopen_s, _wfopen_s,
        _fdopen, fclose, _fcloseall, fflush, _flushall, _fflush_nolock, _lock_file, _unlock_file,
        _get_stream_buffer_pointers, _fileno, fputc, putc, _fputc_nolock, putchar, fgetc, getc, _fgetc_nolock,
        getchar, ungetc, _ungetc_nolock, fputs, puts, fgets, fwrite, _fwrite_nolock, fread, _fread_nolock,
        fread_s, feof, ferror, clearerr, _fseeki64, fseek, _fseek_nolock, _fseeki64_nolock, _ftelli64, ftell,
        _ftell_nolock, _ftelli64_nolock, rewind, fgetpos, fsetpos, setvbuf, setbuf, fputwc, putwc, fgetwc,
        getwc, ungetwc, fputws, fgetws, __stdio_common_vsprintf, __stdio_common_vswprintf,
        __stdio_common_vsprintf_s, __stdio_common_vswprintf_s, __stdio_common_vsnprintf_s,
        __stdio_common_vsnwprintf_s, __stdio_common_vfprintf, __stdio_common_vfprintf_s,
        __stdio_common_vfwprintf, __stdio_common_vfwprintf_s, __stdio_common_vsscanf, __stdio_common_vswscanf,
        __stdio_common_vfscanf, remove, _wremove, _unlink, _wunlink, _wrename, rename, _wrmdir, _rmdir,
        _wmkdir, _mkdir, _wchdir, _chdir, _wgetcwd, _getcwd, _wstat64, _stat64, _fstat64, _waccess, _access,
        // Time.
        _time64, _time32, _gmtime64_s, _localtime64_s, _gmtime64, _localtime64, _gmtime32_s, _localtime32_s,
        _mkgmtime64, _mktime64, _mktime32, _difftime64, _difftime32, _ftime64_s, _ftime64, _timespec64_get,
        timespec_get, clock, _tzset, _get_timezone, _get_daylight, _get_dstbias, __timezone, __daylight,
        __dstbias, strftime, _Strftime, wcsftime, _Wcsftime, _Getdays, _Getmonths, _W_Getdays, _W_Getmonths,
        _Gettnames, _W_Gettnames,
    )
    .exports
}
