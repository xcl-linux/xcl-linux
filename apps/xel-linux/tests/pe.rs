//! Runs the MSVC test programs (`tests/pe`) natively and checks their
//! output and exit codes.

use std::process::{Command, Output};

fn run(name: &str) -> Output {
    let exe = xl_testpe::path(name);
    Command::new(env!("CARGO_BIN_EXE_xel-linux"))
        .arg("run")
        .arg(exe)
        .output()
        .expect("xel-linux runs")
}

fn stdout(o: &Output) -> String {
    // The C runtime writes text mode: CRLF, as on Windows.
    String::from_utf8_lossy(&o.stdout).replace("\r\n", "\n")
}

#[test]
fn hello_prints_and_exits_with_its_code() {
    let o = run("hello");
    assert_eq!(stdout(&o), "hello from a PE\n");
    assert_eq!(o.status.code(), Some(7));
}

#[test]
fn structured_exceptions_reach_their_handlers() {
    let o = run("seh");
    assert_eq!(
        stdout(&o),
        "filter sees c0000005\ncaught access violation\n\
         filter sees c0000094\ncaught divide by zero\n\
         filter sees e0001234\ncaught raised exception, 6 finally blocks ran\n\
         filter sees e0000001\nfilter sees e0000001\nouter handler caught it\n\
         parameters arrived\n\
         vectored handler\ncontinued after vectored handler\n\
         1000 exceptions in a loop\n"
    );
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
}

#[test]
fn cxx_exceptions_unwind_and_catch() {
    let o = run("cxx");
    let unwind = "~level3\n~level2\n~level1\n";
    assert_eq!(
        stdout(&o),
        format!(
            "{unwind}caught MyError 'my error' code 42\n\
             {unwind}caught string 'a string'\n\
             ~level3\n~level2\nlevel1 caught int 7, rethrowing\n~level1\ncaught rethrown int 7\n\
             {unwind}caught std::exception (out_of_range)\n\
             inner catch 'inner'\nouter catch 'from catch'\n\
             ~heap\ncaught ...\n\
             1000 throws in a loop\nalive 0\n"
        )
    );
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
}

#[test]
fn threads_share_locks_and_keep_their_tls() {
    let o = run("threads");
    assert_eq!(
        stdout(&o),
        "all 16 threads ready\nwait all: 0\nexit codes good: 16\n\
         critical section count 160000, srw count 160000\nmain tls 100\n\
         timeout: 258, took at least 40 ms: 1\n"
    );
    assert_eq!(o.status.code(), Some(0), "{}", String::from_utf8_lossy(&o.stderr));
}

/// A job on a stack of the program's own below the thread's (as titles run
/// theirs): `__chkstk` does not probe from the thread's stack down to it, and
/// an exception in it reaches its handler (run 43 died in `__chkstk`).
#[test]
fn a_job_on_its_own_stack_gets_big_locals_and_its_exceptions() {
    let o = run("jobstack");
    assert_eq!(stdout(&o), "job on its own stack returned 41\n", "{}", String::from_utf8_lossy(&o.stderr));
    assert_eq!(o.status.code(), Some(0));
}

#[test]
fn an_uncaught_fault_ends_the_process_with_a_report() {
    let o = run("crash");
    assert_eq!(stdout(&o), "about to crash\n");
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("unhandled exception: code 0xc0000005 at crash.exe+0x"), "{err}");
    assert!(err.contains("(writing 0x10)"), "{err}");
    assert!(err.contains("frames: crash.exe+0x"), "{err}");
    // STATUS_ACCESS_VIOLATION, as far as an exit status carries it.
    assert_eq!(o.status.code(), Some(0x05));
}

#[test]
fn the_c_runtime_from_ucrtbase_behaves_like_windows() {
    let exe = xl_testpe::path("crt");
    let data = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("crt-data");
    let _ = std::fs::remove_dir_all(&data);
    let o = Command::new(env!("CARGO_BIN_EXE_xel-linux"))
        .args(["run", exe, "one", "two words"])
        .env("XEL_DATA", &data)
        .env("XEL_TEST_VAR", "value")
        .output()
        .expect("xel-linux runs");
    assert_eq!(
        stdout(&o),
        "locale C\n\
         argc 3 [one] [two words]\n\
         42|   42|42   |00042|+42|ff|0XFF|10|3000000000\n\
         -9223372036854775808|1234567890123|77|-5\n\
         3.142|1.234568e+04|0.0001|1e+20|     -2.50|0x1.8000000000000p+0\n\
         hello|hel|      hi|hi      |x|wide|cap\n\
         11 [truncat]\n\
         -1 [abcdefg]\n\
         5-x\n\
         3 12 word 3.5\n\
         2 31 rest\n\
         2 abc 7\n\
         -77 abc 255 123456789012 42 2.5\n\
         1 3 5 7 9\n\
         abcdef 6 1 0\n\
         1.4142 0.8415 1024.0000 -2.0 3\n\
         2026-12-04 13:45:06 Friday 1796391906\n\
         binary 14 text line1\n\
         then line2\n\
         eof 1\n\
         remove 0\n\
         reopen null errno 2 No such file or directory\n\
         mkdir 0\n\
         found a.txt b.txt\n\
         rmdir non-empty -1\n\
         rmdir 0\n\
         env value\n\
         putenv yes\n\
         thread 5050\n\
         pool 10\n\
         timer fired\n\
         atexit 2\n\
         atexit 1\n",
        "stderr: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    assert_eq!(o.status.code(), Some(3));
    // The package (the exe's folder) is never written: files went to the overlay.
    let pkg = std::path::Path::new(exe).parent().unwrap();
    assert!(!pkg.join("crt_test.txt").exists() && !pkg.join("crt_dir").exists());
}

/// C++ on a title's own runtime DLLs (`XEL_SAMPLE_GAME`: a game folder with
/// vcruntime140.dll and msvcp140.dll); does nothing without one.
#[test]
fn cxx_on_the_titles_own_runtime_dlls() {
    let Some(game) = std::env::var_os("XEL_SAMPLE_GAME") else {
        eprintln!("SKIPPED cxx_on_the_titles_own_runtime_dlls: XEL_SAMPLE_GAME is not set");
        return;
    };
    let game = std::path::PathBuf::from(game);
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("cxxmd");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let exe = dir.join("cxxmd.exe");
    std::fs::copy(xl_testpe::path("cxxmd"), &exe).unwrap();
    for dll in ["vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"] {
        std::fs::copy(game.join(dll), dir.join(dll)).unwrap_or_else(|e| panic!("{dll}: {e}"));
    }
    let o = Command::new(env!("CARGO_BIN_EXE_xel-linux"))
        .arg("run")
        .arg(&exe)
        .env("XEL_DATA", dir.join("data"))
        .output()
        .expect("xel-linux runs");
    assert_eq!(
        stdout(&o),
        "hello 42 2.5\n>abc123 7 4\n998001 a3\ncaught from msvcp alive 0\nout_of_range\nthreads 280000\n\
         file [first line] 7 1.25\n3.142|ff|1.234e+03\n30 thirty\nslept ok\nexpired 1 alive 0\n",
        "stderr: {}",
        String::from_utf8_lossy(&o.stderr)
    );
    assert_eq!(o.status.code(), Some(0));
}
