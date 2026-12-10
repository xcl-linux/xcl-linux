//! `user32` (the console's `ext-ms-win-rtcore-ntuser-*` sets): window
//! classes, the title's window and its message loop, on `xl-window`.
//! Messages come from the window's events; the title's window procedure
//! gets them through `DispatchMessage`, as on the console.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref, clippy::too_many_arguments)]

use std::collections::VecDeque;
use std::sync::Mutex;

use crate::{HleModule, hle_export};

const WM_CREATE: u32 = 0x0001;
const WM_DESTROY: u32 = 0x0002;
const WM_SIZE: u32 = 0x0005;
const WM_ACTIVATE: u32 = 0x0006;
const WM_CLOSE: u32 = 0x0010;
const WM_QUIT: u32 = 0x0012;
const WM_SHOWWINDOW: u32 = 0x0018;
const WM_ACTIVATEAPP: u32 = 0x001c;
const WM_NCCREATE: u32 = 0x0081;
const WM_KEYDOWN: u32 = 0x0100;
const WM_KEYUP: u32 = 0x0101;
const WM_CHAR: u32 = 0x0102;
const PM_REMOVE: u32 = 1;
const WS_VISIBLE: u32 = 0x1000_0000;

type WndProc = extern "win64" fn(usize, u32, usize, isize) -> isize;

struct Class {
    name: String,
    proc_: usize,
    atom: u16,
}

struct Window {
    handle: usize,
    proc_: usize,
    visible: bool,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct Msg {
    hwnd: usize,
    message: u32,
    wparam: usize,
    lparam: isize,
    time: u32,
    pt: [i32; 2],
    private: u32,
}

struct State {
    classes: Vec<Class>,
    windows: Vec<Window>,
    queue: VecDeque<Msg>,
    quit: Option<i32>,
}

static STATE: Mutex<State> = Mutex::new(State { classes: Vec::new(), windows: Vec::new(), queue: VecDeque::new(), quit: None });

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// A class name argument: a string, or an atom in the low word.
fn class_name(p: *const u8) -> Result<String, u16> {
    if (p as usize) < 0x1_0000 {
        return Err(p as usize as u16);
    }
    // SAFETY: the title's NUL-terminated name.
    Ok(unsafe { std::ffi::CStr::from_ptr(p.cast()) }.to_string_lossy().into_owned())
}

pub extern "win64" fn RegisterClassExA(class: *const u8) -> u16 {
    if class.is_null() {
        xl_nt::teb::set_last_error(87);
        return 0;
    }
    // SAFETY: WNDCLASSEXA: the procedure at 8, the class name at 64.
    let (proc_, name) = unsafe { (*(class.add(8) as *const usize), *(class.add(64) as *const *const u8)) };
    let Ok(name) = class_name(name) else {
        xl_nt::teb::set_last_error(87);
        return 0;
    };
    let mut s = state();
    if s.classes.iter().any(|c| c.name.eq_ignore_ascii_case(&name)) {
        xl_nt::teb::set_last_error(1410);
        return 0;
    }
    let atom = 0xc000 + s.classes.len() as u16;
    s.classes.push(Class { name, proc_, atom });
    atom
}

fn call(proc_: usize, hwnd: usize, msg: u32, w: usize, l: isize) -> isize {
    if proc_ == 0 {
        return DefWindowProcA(hwnd, msg, w, l);
    }
    // SAFETY: the title's window procedure.
    let f: WndProc = unsafe { std::mem::transmute(proc_) };
    f(hwnd, msg, w, l)
}

fn proc_of(hwnd: usize) -> usize {
    state().windows.iter().find(|w| w.handle == hwnd).map_or(0, |w| w.proc_)
}

/// `CREATESTRUCTA`, as `WM_NCCREATE` / `WM_CREATE` pass it.
#[repr(C)]
struct CreateStruct {
    params: usize,
    instance: usize,
    menu: usize,
    parent: usize,
    cy: i32,
    cx: i32,
    y: i32,
    x: i32,
    style: u32,
    name: *const u8,
    class: *const u8,
    ex_style: u32,
}

pub extern "win64" fn CreateWindowExA(
    ex_style: u32,
    class: *const u8,
    name: *const u8,
    style: u32,
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    parent: usize,
    menu: usize,
    instance: usize,
    params: usize,
) -> usize {
    let wanted = class_name(class);
    let (proc_, handle) = {
        let mut s = state();
        let Some(c) = s.classes.iter().find(|c| match &wanted {
            Ok(n) => c.name.eq_ignore_ascii_case(n),
            Err(a) => c.atom == *a,
        }) else {
            xl_nt::teb::set_last_error(1407);
            return 0;
        };
        let proc_ = c.proc_;
        let handle = 0x0001_0010 + 2 * s.windows.len();
        s.windows.push(Window { handle, proc_, visible: false });
        (proc_, handle)
    };
    let title = if name.is_null() {
        String::new()
    } else {
        // SAFETY: the title's NUL-terminated name.
        unsafe { std::ffi::CStr::from_ptr(name.cast()) }.to_string_lossy().into_owned()
    };
    // Console titles size their window to their output (3840x2160 asks for
    // the full picture); default sizes (CW_USEDEFAULT) take 1920x1080.
    let size = |v: i32, d: u32| if v <= 0 || v == i32::MIN { d } else { v as u32 };
    if parent == 0 {
        // Keyboard and pads reach GameInput as they come (on the window's
        // thread with `XEL_INPUT_THREAD`), not when the title pumps.
        xl_window::on_event(super::gameinput::host_event);
        xl_window::create(if title.is_empty() { "xel-linux" } else { &title }, size(width, 1920), size(height, 1080));
    }
    let cs = CreateStruct { params, instance, menu, parent, cy: height, cx: width, y, x, style, name, class, ex_style };
    let l = &cs as *const CreateStruct as isize;
    if call(proc_, handle, WM_NCCREATE, 0, l) == 0 || call(proc_, handle, WM_CREATE, 0, l) == -1 {
        DestroyWindow(handle);
        return 0;
    }
    if style & WS_VISIBLE != 0 {
        ShowWindow(handle, 5);
    }
    handle
}

pub extern "win64" fn ShowWindow(hwnd: usize, cmd: i32) -> u32 {
    let (was, proc_) = {
        let mut s = state();
        let Some(w) = s.windows.iter_mut().find(|w| w.handle == hwnd) else { return 0 };
        let was = w.visible;
        w.visible = cmd != 0;
        (was, w.proc_)
    };
    xl_window::show(cmd != 0);
    if was != (cmd != 0) {
        call(proc_, hwnd, WM_SHOWWINDOW, (cmd != 0) as usize, 0);
        if cmd != 0 {
            call(proc_, hwnd, WM_ACTIVATEAPP, 1, 0);
            call(proc_, hwnd, WM_ACTIVATE, 1, 0);
            let (w, h) = xl_window::size();
            call(proc_, hwnd, WM_SIZE, 0, ((h as isize) << 16) | w as isize);
        }
    }
    was as u32
}

pub extern "win64" fn DestroyWindow(hwnd: usize) -> u32 {
    let proc_ = proc_of(hwnd);
    if proc_ == 0 && !state().windows.iter().any(|w| w.handle == hwnd) {
        return 0;
    }
    call(proc_, hwnd, WM_DESTROY, 0, 0);
    state().windows.retain(|w| w.handle != hwnd);
    1
}

pub extern "win64" fn DefWindowProcA(hwnd: usize, msg: u32, _w: usize, _l: isize) -> isize {
    match msg {
        WM_NCCREATE => 1,
        WM_CLOSE => {
            DestroyWindow(hwnd);
            0
        }
        _ => 0,
    }
}

pub extern "win64" fn PostQuitMessage(code: i32) {
    state().quit = Some(code);
}

fn main_window() -> usize {
    state().windows.first().map_or(0, |w| w.handle)
}

/// Windows virtual-key codes of USB HID keyboard usages (the common ones).
pub(crate) fn virtual_key(usage: u32) -> Option<u32> {
    Some(match usage {
        4..=29 => 0x41 + (usage - 4),       // A..Z
        30..=38 => 0x31 + (usage - 30),     // 1..9
        39 => 0x30,                         // 0
        40 => 0x0d,                         // Enter
        41 => 0x1b,                         // Esc
        42 => 0x08,                         // Backspace
        43 => 0x09,                         // Tab
        44 => 0x20,                         // Space
        58..=69 => 0x70 + (usage - 58),     // F1..F12
        79 => 0x27,
        80 => 0x25,
        81 => 0x28,
        82 => 0x26,
        224 | 228 => 0x11,
        225 | 229 => 0x10,
        226 | 230 => 0x12,
        _ => return None,
    })
}

/// Turns the window's events into messages (GameInput had them already,
/// through the listener `CreateWindowExA` sets).
fn pump() {
    let events = xl_window::pump();
    if events.is_empty() {
        return;
    }
    let hwnd = main_window();
    let mut s = state();
    for e in events {
        let m = |message: u32, wparam: usize, lparam: isize| Msg { hwnd, message, wparam, lparam, time: 0, pt: [0, 0], private: 0 };
        match e {
            xl_window::Event::Close => s.queue.push_back(m(WM_CLOSE, 0, 0)),
            xl_window::Event::Focus(on) => s.queue.push_back(m(WM_ACTIVATEAPP, on as usize, 0)),
            xl_window::Event::Resized { width, height } => {
                s.queue.push_back(m(WM_SIZE, 0, ((height as isize) << 16) | width as isize))
            }
            xl_window::Event::Key { usage, down, repeat } => {
                if let Some(vk) = virtual_key(usage) {
                    let l = 1 | ((repeat as isize) << 30) | (((!down) as isize) << 31);
                    s.queue.push_back(m(if down { WM_KEYDOWN } else { WM_KEYUP }, vk as usize, l));
                }
            }
            _ => {}
        }
    }
}

fn take(msg: *mut Msg, hwnd: usize, min: u32, max: u32, remove: bool) -> bool {
    let mut s = state();
    if let Some(code) = s.quit {
        if remove {
            s.quit = None;
        }
        // SAFETY: the caller's MSG.
        unsafe { msg.write(Msg { hwnd: 0, message: WM_QUIT, wparam: code as usize, lparam: 0, time: 0, pt: [0, 0], private: 0 }) };
        return true;
    }
    let fits = |m: &Msg| (hwnd == 0 || m.hwnd == hwnd) && ((min == 0 && max == 0) || (min..=max).contains(&m.message));
    let Some(i) = s.queue.iter().position(fits) else { return false };
    let m = if remove { s.queue.remove(i).unwrap() } else { s.queue[i] };
    // SAFETY: the caller's MSG.
    unsafe { msg.write(m) };
    true
}

pub extern "win64" fn PeekMessageA(msg: *mut Msg, hwnd: usize, min: u32, max: u32, flags: u32) -> u32 {
    if msg.is_null() {
        return 0;
    }
    pump();
    take(msg, hwnd, min, max, flags & PM_REMOVE != 0) as u32
}

pub extern "win64" fn GetMessageA(msg: *mut Msg, hwnd: usize, min: u32, max: u32) -> i32 {
    loop {
        if PeekMessageA(msg, hwnd, min, max, PM_REMOVE) != 0 {
            // SAFETY: just written.
            return (unsafe { (*msg).message } != WM_QUIT) as i32;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// Key messages get their character messages.
pub extern "win64" fn TranslateMessage(msg: *const Msg) -> u32 {
    // SAFETY: the title's MSG.
    let Some(m) = (unsafe { msg.as_ref() }) else { return 0 };
    if m.message != WM_KEYDOWN {
        return 0;
    }
    let ch = match m.wparam as u32 {
        k @ (0x30..=0x39 | 0x20 | 0x0d | 0x08 | 0x09 | 0x1b) => k,
        k @ 0x41..=0x5a => k + 0x20,
        _ => return 0,
    };
    state().queue.push_front(Msg { message: WM_CHAR, wparam: ch as usize, ..*m });
    1
}

pub extern "win64" fn DispatchMessageA(msg: *const Msg) -> isize {
    // SAFETY: the title's MSG.
    let Some(m) = (unsafe { msg.as_ref() }) else { return 0 };
    if m.hwnd == 0 {
        return 0;
    }
    call(proc_of(m.hwnd), m.hwnd, m.message, m.wparam, m.lparam)
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "window",
        dlls: &["user32.dll"],
        exports: vec![
            hle_export!(RegisterClassExA),
            hle_export!(CreateWindowExA),
            hle_export!(ShowWindow),
            hle_export!(DestroyWindow),
            hle_export!(DefWindowProcA),
            hle_export!(PostQuitMessage),
            hle_export!(PeekMessageA),
            hle_export!(GetMessageA),
            hle_export!(TranslateMessage),
            hle_export!(DispatchMessageA),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    static SEEN: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    static CREATED_WITH: AtomicU32 = AtomicU32::new(0);

    extern "win64" fn wndproc(hwnd: usize, msg: u32, w: usize, l: isize) -> isize {
        SEEN.lock().unwrap().push(msg);
        if msg == WM_CREATE {
            // SAFETY: CREATESTRUCTA from CreateWindowExA.
            CREATED_WITH.store(unsafe { (*(l as *const CreateStruct)).params } as u32, Ordering::Relaxed);
        }
        DefWindowProcA(hwnd, msg, w, l)
    }

    #[test]
    fn a_class_a_window_and_its_messages() {
        // SAFETY: test setup before any window.
        unsafe { std::env::set_var("XEL_HEADLESS", "1") };
        let mut class = [0u8; 80];
        class[..4].copy_from_slice(&80u32.to_le_bytes());
        class[8..16].copy_from_slice(&(wndproc as usize).to_le_bytes());
        class[64..72].copy_from_slice(&(c"TestClass".as_ptr() as usize).to_le_bytes());
        assert_ne!(RegisterClassExA(class.as_ptr()), 0);
        assert_eq!(RegisterClassExA(class.as_ptr()), 0, "registered twice");
        let h = CreateWindowExA(0, c"testclass".as_ptr().cast(), c"t".as_ptr().cast(), WS_VISIBLE, 0, 0, 640, 360, 0, 0, 0, 77);
        assert_ne!(h, 0);
        assert_eq!(CREATED_WITH.load(Ordering::Relaxed), 77);
        assert_eq!(&SEEN.lock().unwrap()[..3], &[WM_NCCREATE, WM_CREATE, WM_SHOWWINDOW]);
        state().queue.push_back(Msg { hwnd: h, message: WM_KEYDOWN, wparam: 0x41, lparam: 1, time: 0, pt: [0; 2], private: 0 });
        let mut m = Msg { hwnd: 0, message: 0, wparam: 0, lparam: 0, time: 0, pt: [0; 2], private: 0 };
        assert_eq!(PeekMessageA(&mut m, 0, 0, 0, PM_REMOVE), 1);
        TranslateMessage(&m);
        DispatchMessageA(&m);
        assert_eq!(PeekMessageA(&mut m, 0, 0, 0, PM_REMOVE), 1);
        assert_eq!((m.message, m.wparam), (WM_CHAR, 0x61));
        PostQuitMessage(3);
        assert_eq!(GetMessageA(&mut m, 0, 0, 0), 0);
        assert_eq!((m.message, m.wparam), (WM_QUIT, 3));
        assert_eq!(DestroyWindow(h), 1);
        assert!(SEEN.lock().unwrap().contains(&WM_DESTROY));
    }
}
