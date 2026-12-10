//! The title's one window, on SDL3: created when the title creates its
//! window, and the surface the GPU side presents to. Without a display (or
//! with `XEL_HEADLESS`) there is no window and nothing fails.
//!
//! SDL lives on a thread of its own ("xel-window", [`threaded`]): it starts
//! SDL, makes and shows the window, and pumps its events all the time, as
//! VIctoria's host window has its own message loop. Each event goes to the
//! listener ([`on_event`], GameInput) the moment it comes, and is kept for
//! the title's message pump ([`pump`]). Before, events were pumped only
//! when the title called `PeekMessage` (once a frame), so a key waited in
//! SDL's queue for up to a frame before GameInput saw it: at 15 fps up to
//! 67 ms, and a frame more when the title reads input before it pumps.

use std::ffi::CString;
use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use sdl3_sys::everything as sdl;

/// What happened to the window or its keyboard and mouse.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Event {
    /// The user asked to close the window.
    Close,
    Focus(bool),
    /// A key by its USB HID usage (SDL scancode), pressed or released.
    Key { usage: u32, down: bool, repeat: bool },
    MouseMotion { dx: f32, dy: f32 },
    MouseButton { button: u8, down: bool },
    Wheel { dx: f32, dy: f32 },
    Resized { width: u32, height: u32 },
    /// A gamepad's button, stick or trigger moved, or a pad came or went
    /// (for the listener only: [`pump`] does not return it).
    Gamepad,
}

static WINDOW: AtomicPtr<sdl::SDL_Window> = AtomicPtr::new(std::ptr::null_mut());
static SIZE: AtomicU32 = AtomicU32::new(0);
static INIT: Mutex<Option<bool>> = Mutex::new(None);

/// Hints set before any SDL subsystem starts: SDL must not take SIGINT
/// and SIGTERM (a run is stopped from outside like any program).
fn hints() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // SAFETY: NUL-terminated names and values.
        unsafe { sdl::SDL_SetHint(c"SDL_NO_SIGNAL_HANDLERS".as_ptr(), c"1".as_ptr()) };
    });
}

fn error() -> String {
    // SAFETY: SDL's thread-local error text.
    unsafe { std::ffi::CStr::from_ptr(sdl::SDL_GetError()) }.to_string_lossy().into_owned()
}

/// Whether SDL has a thread of its own that pumps events all the time
/// (`XEL_INPUT_THREAD`, on; `0`: events are pumped only when the title
/// pumps its messages, as before).
pub fn threaded() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_switch(std::env::var("XEL_INPUT_THREAD").ok().as_deref()))
}

/// A switch that is on unless set to `0`.
pub fn parse_switch(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// Called with each event on the thread that pumps it (input, at once).
static LISTENER: OnceLock<fn(&Event)> = OnceLock::new();

/// Sets the listener (once; later calls are ignored).
pub fn on_event(f: fn(&Event)) {
    let _ = LISTENER.set(f);
}

/// Events kept for [`pump`] by the window's thread.
static QUEUE: Mutex<Vec<Event>> = Mutex::new(Vec::new());
/// At most this many kept: a title that does not pump loses the oldest.
const QUEUE_MOST: usize = 4096;

type Job = Box<dyn FnOnce() + Send>;
/// Work for the window's thread (window calls made for other threads).
static JOBS: Mutex<Vec<Job>> = Mutex::new(Vec::new());
/// The window's thread, once it runs.
static THREAD: OnceLock<std::thread::ThreadId> = OnceLock::new();

/// The thread SDL lives on, when it has one of its own.
pub fn window_thread() -> Option<std::thread::ThreadId> {
    THREAD.get().copied()
}

/// Wakes the window's thread from its wait for events.
fn wake() {
    // SAFETY: a plain user event; SDL's queue is thread-safe.
    unsafe {
        let mut e: sdl::SDL_Event = std::mem::zeroed();
        e.r#type = sdl::SDL_EVENT_USER.0 as u32;
        sdl::SDL_PushEvent(&mut e);
    }
}

/// Runs `f` on the window's thread and returns what it gives (on this
/// thread when there is no window thread, or this is it).
fn on_thread<R: Send + 'static>(f: impl FnOnce() -> R + Send + 'static) -> R {
    match THREAD.get() {
        Some(&id) if id != std::thread::current().id() => {
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            JOBS.lock().unwrap_or_else(|e| e.into_inner()).push(Box::new(move || {
                let _ = tx.send(f());
            }));
            wake();
            rx.recv().expect("the window's thread is gone")
        }
        _ => f(),
    }
}

/// Starts SDL's video, gamepad and event parts on the calling thread.
fn start_sdl() -> bool {
    hints();
    // SAFETY: plain SDL initialisation.
    let ok = unsafe { sdl::SDL_Init(sdl::SDL_INIT_VIDEO | sdl::SDL_INIT_GAMEPAD | sdl::SDL_INIT_EVENTS) };
    if !ok {
        tracing::warn!(error = %error(), "no display: running without a window");
    }
    ok
}

/// Starts the window's thread, which starts SDL and pumps its events from
/// then on; whether SDL started.
fn start_thread() -> bool {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let spawned = std::thread::Builder::new().name("xel-window".into()).spawn(move || {
        let ok = start_sdl();
        if ok {
            let _ = THREAD.set(std::thread::current().id());
        }
        let _ = tx.send(ok);
        if ok {
            serve();
        }
    });
    match spawned {
        Ok(_) => rx.recv().unwrap_or(false),
        Err(e) => {
            tracing::warn!(error = %e, "no window thread: SDL on the caller's");
            start_sdl()
        }
    }
}

/// The window's thread: runs jobs, keeps the window title, and takes each
/// event as it comes (SDL wakes the wait at once for one).
fn serve() {
    tracing::info!("window events pumped on a thread of their own (XEL_INPUT_THREAD=0: by the title)");
    loop {
        let jobs = std::mem::take(&mut *JOBS.lock().unwrap_or_else(|e| e.into_inner()));
        for job in jobs {
            job();
        }
        set_title();
        // SAFETY: an event SDL fills, on SDL's thread.
        unsafe {
            let mut e: sdl::SDL_Event = std::mem::zeroed();
            if sdl::SDL_WaitEventTimeout(&mut e, 4) {
                take(&e);
                while sdl::SDL_PollEvent(&mut e) {
                    take(&e);
                }
            }
        }
    }
}

/// An event from the window's thread: to the listener now, and kept for
/// the title's pump (mouse motion added up while not taken).
fn take(e: &sdl::SDL_Event) {
    let Some(ev) = convert(e) else { return };
    if let Some(f) = LISTENER.get()
        && let Some(heard) = capture(ev)
    {
        f(&heard);
    }
    if ev == Event::Gamepad {
        return;
    }
    keep(&mut QUEUE.lock().unwrap_or_else(|e| e.into_inner()), ev);
}

/// Adds `ev` to `queue`: motion after motion adds up, and past
/// [`QUEUE_MOST`] the oldest half goes.
fn keep(queue: &mut Vec<Event>, ev: Event) {
    if let (Event::MouseMotion { dx, dy }, Some(Event::MouseMotion { dx: x, dy: y })) = (ev, queue.last_mut()) {
        *x += dx;
        *y += dy;
        return;
    }
    if queue.len() >= QUEUE_MOST {
        queue.drain(..QUEUE_MOST / 2);
    }
    queue.push(ev);
}

/// Whether the mouse looks around (`XEL_MOUSE_LOOK`, on; `0`: the mouse
/// is left alone and its motion and buttons go nowhere, as before). While
/// the window has focus the mouse is captured: SDL's relative mode hides
/// the cursor, keeps it in the window and gives raw motion. Losing focus
/// or Esc lets it go; a click in the window takes it again (that click is
/// not passed on).
pub fn mouse_look() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| parse_switch(std::env::var("XEL_MOUSE_LOOK").ok().as_deref()))
}

/// The mouse is captured ([`mouse_look`]).
static CAPTURED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the mouse is captured for looking around now.
pub fn captured() -> bool {
    CAPTURED.load(Ordering::Relaxed)
}

/// Captures or lets go of the mouse (on SDL's thread).
fn set_captured(on: bool) {
    let win = window();
    if win.is_null() || !mouse_look() || captured() == on {
        return;
    }
    // SAFETY: our window, on SDL's thread.
    let ok = unsafe { sdl::SDL_SetWindowRelativeMouseMode(win, on) };
    if ok {
        CAPTURED.store(on, Ordering::Relaxed);
        tracing::info!(captured = on, "mouse look (XEL_MOUSE_LOOK=0: off)");
    } else {
        once_warn(&format!("mouse not captured: {}", error()));
    }
}

/// What a capture change makes of an event (on SDL's thread), and what of
/// it the listener hears: mouse motion and button presses only while
/// captured (releases always, so nothing stays held).
fn capture(ev: Event) -> Option<Event> {
    if !mouse_look() {
        return Some(ev);
    }
    let decision = route(ev, captured());
    if let Some(on) = decision.capture {
        set_captured(on);
    }
    decision.heard
}

/// [`capture`]'s rules, apart from SDL.
#[derive(Debug, PartialEq)]
struct Routed {
    /// Capture (true) or let go (false) of the mouse.
    capture: Option<bool>,
    heard: Option<Event>,
}

/// Esc's HID usage.
const ESCAPE: u32 = 41;

fn route(ev: Event, captured: bool) -> Routed {
    let (capture, heard) = match ev {
        Event::Focus(on) => (Some(on), Some(ev)),
        Event::Key { usage: ESCAPE, down: true, repeat: false } => (Some(false), Some(ev)),
        Event::MouseButton { down: true, .. } if !captured => (Some(true), None),
        Event::MouseButton { down: false, .. } => (None, Some(ev)),
        Event::MouseMotion { .. } | Event::MouseButton { .. } | Event::Wheel { .. } if !captured => (None, None),
        _ => (None, Some(ev)),
    };
    Routed { capture, heard }
}

/// A warning logged once per text.
fn once_warn(text: &str) {
    static SAID: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !said.iter().any(|s| s == text) {
        tracing::warn!("{text}");
        said.push(text.to_owned());
    }
}

/// Starts SDL's video, gamepad and event parts (once, on the window's
/// thread when [`threaded`]); false if there is no display.
pub fn init() -> bool {
    let mut init = INIT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(ok) = *init {
        return ok;
    }
    let ok = std::env::var_os("XEL_HEADLESS").is_none() && if threaded() { start_thread() } else { start_sdl() };
    *init = Some(ok);
    ok
}

/// `width` x `height` scaled down (keeping its shape) to fit the usable
/// area of the primary display, or to `XEL_WINDOW_MAX=WxH`.
fn fitted(width: u32, height: u32) -> (u32, u32) {
    let mut area = sdl::SDL_Rect { x: 0, y: 0, w: 0, h: 0 };
    // SAFETY: the primary display and our rectangle.
    let known = unsafe { sdl::SDL_GetDisplayUsableBounds(sdl::SDL_GetPrimaryDisplay(), &mut area) };
    let (mut aw, mut ah) = if known { (area.w as u32, area.h as u32) } else { (width, height) };
    if let Some((w, h)) = std::env::var("XEL_WINDOW_MAX").ok().and_then(|v| {
        let (w, h) = v.split_once(['x', 'X'])?;
        Some((w.trim().parse::<u32>().ok()?, h.trim().parse::<u32>().ok()?))
    }) {
        aw = aw.min(w);
        ah = ah.min(h);
    }
    if width <= aw && height <= ah {
        return (width, height);
    }
    let scale = (aw as f64 / width as f64).min(ah as f64 / height as f64);
    (((width as f64 * scale) as u32).max(1), ((height as f64 * scale) as u32).max(1))
}

/// Creates the window (hidden until [`show`]); false without a display.
pub fn create(title: &str, width: u32, height: u32) -> bool {
    if !init() {
        return false;
    }
    let title = title.to_owned();
    on_thread(move || create_here(&title, width, height))
}

fn create_here(title: &str, width: u32, height: u32) -> bool {
    if !WINDOW.load(Ordering::Acquire).is_null() {
        return true;
    }
    let (w, h) = fitted(width.max(1), height.max(1));
    let name = CString::new(title.replace('\0', "")).unwrap_or_default();
    let flags = sdl::SDL_WINDOW_VULKAN | sdl::SDL_WINDOW_RESIZABLE | sdl::SDL_WINDOW_HIDDEN;
    // SAFETY: SDL is initialised; a NUL-terminated title.
    let win = unsafe { sdl::SDL_CreateWindow(name.as_ptr(), w as i32, h as i32, flags) };
    if win.is_null() {
        tracing::warn!(error = %error(), "SDL could not make the window");
        return false;
    }
    SIZE.store(w << 16 | h, Ordering::Relaxed);
    WINDOW.store(win, Ordering::Release);
    tracing::info!(width, height, shown = ?(w, h), "the title's window");
    true
}

pub fn show(visible: bool) {
    on_thread(move || show_here(visible));
}

fn show_here(visible: bool) {
    let win = WINDOW.load(Ordering::Acquire);
    if !win.is_null() {
        // SAFETY: our window.
        unsafe {
            if visible {
                sdl::SDL_ShowWindow(win);
            } else {
                set_captured(false);
                sdl::SDL_HideWindow(win);
            }
        }
    }
}

/// The SDL window, for the GPU side's surface (null if none).
pub fn window() -> *mut sdl::SDL_Window {
    WINDOW.load(Ordering::Acquire)
}

/// The window's size in pixels.
pub fn size() -> (u32, u32) {
    let win = window();
    if win.is_null() {
        return (0, 0);
    }
    let (mut w, mut h) = (0, 0);
    // SAFETY: our window.
    unsafe { sdl::SDL_GetWindowSizeInPixels(win, &mut w, &mut h) };
    (w as u32, h as u32)
}

/// The Vulkan instance extensions the surface needs.
pub fn vulkan_extensions() -> Vec<CString> {
    if !init() {
        return Vec::new();
    }
    let mut n = 0u32;
    // SAFETY: SDL returns a static array of `n` strings.
    unsafe {
        let p = sdl::SDL_Vulkan_GetInstanceExtensions(&mut n);
        if p.is_null() {
            return Vec::new();
        }
        (0..n as usize).map(|i| std::ffi::CStr::from_ptr(*p.add(i)).to_owned()).collect()
    }
}

/// A surface for the window on `instance` (raw `VkInstance`), as a raw
/// `VkSurfaceKHR`.
pub fn vulkan_surface(instance: usize) -> Option<u64> {
    on_thread(move || vulkan_surface_here(instance))
}

fn vulkan_surface_here(instance: usize) -> Option<u64> {
    let win = window();
    if win.is_null() {
        return None;
    }
    let mut surface: sdl::VkSurfaceKHR = 0 as _;
    // SAFETY: our window and the caller's instance.
    let ok = unsafe { sdl::SDL_Vulkan_CreateSurface(win, instance as sdl::VkInstance, std::ptr::null(), &mut surface) };
    if !ok {
        tracing::warn!(error = %error(), "SDL could not make a Vulkan surface");
        return None;
    }
    Some(surface as u64)
}

/// Frame statistics shown in the window title and logged each second:
/// fps, average and worst frame time over the last second.
struct Stats {
    start: std::time::Instant,
    last: std::time::Instant,
    frames: u32,
    worst: f64,
    total: u64,
    title: Option<CString>,
}

static STATS: Mutex<Option<Stats>> = Mutex::new(None);

/// Counts a presented frame (any thread).
pub fn frame_presented() {
    let now = std::time::Instant::now();
    let mut g = STATS.lock().unwrap_or_else(|e| e.into_inner());
    let s = g.get_or_insert_with(|| Stats { start: now, last: now, frames: 0, worst: 0.0, total: 0, title: None });
    let dt = now.duration_since(s.last).as_secs_f64() * 1000.0;
    s.last = now;
    s.frames += 1;
    s.total += 1;
    s.worst = s.worst.max(dt);
    let span = now.duration_since(s.start).as_secs_f64();
    if span >= 1.0 {
        let fps = f64::from(s.frames) / span;
        let avg = span * 1000.0 / f64::from(s.frames);
        tracing::info!(target: "fps", "fps {fps:.1}  avg {avg:.2} ms  worst {:.2} ms  frame {}", s.worst, s.total);
        let status = STATUS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|t| format!(" | {t}")).unwrap_or_default();
        s.title = CString::new(format!("xel-linux | {fps:.1} fps | avg {avg:.2} ms | worst {:.2} ms | frame {}{status}", s.worst, s.total)).ok();
        s.start = now;
        s.frames = 0;
        s.worst = 0.0;
    }
}

/// A line of progress shown after the frame statistics in the window's
/// title (pipelines being made at startup), or none.
static STATUS: Mutex<Option<String>> = Mutex::new(None);
/// The title to show for a new [`STATUS`] before the next statistics.
static STATUS_TITLE: Mutex<Option<CString>> = Mutex::new(None);

/// Shows `status` in the window's title from now on (`None`: no more).
pub fn set_status(status: Option<String>) {
    let title = CString::new(format!("xel-linux{}", status.as_ref().map(|t| format!(" | {t}")).unwrap_or_default())).ok();
    *STATUS.lock().unwrap_or_else(|e| e.into_inner()) = status;
    *STATUS_TITLE.lock().unwrap_or_else(|e| e.into_inner()) = title;
}

/// Shows the newest frame statistics in the window's title (on SDL's
/// thread).
fn set_title() {
    if window().is_null() {
        return;
    }
    let title = STATS.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|s| s.title.take());
    let status = STATUS_TITLE.lock().unwrap_or_else(|e| e.into_inner()).take();
    let title = title.or(status);
    if let Some(t) = title {
        // SAFETY: our window, on its thread; a NUL-terminated title.
        unsafe { sdl::SDL_SetWindowTitle(window(), t.as_ptr()) };
    }
}

/// What happened since the last call: with [`threaded`], what the window's
/// thread kept; else pumped now (on the thread that made the window), each
/// event given to the listener too.
pub fn pump() -> Vec<Event> {
    if THREAD.get().is_some() {
        return std::mem::take(&mut *QUEUE.lock().unwrap_or_else(|e| e.into_inner()));
    }
    let mut out = Vec::new();
    if window().is_null() {
        return out;
    }
    set_title();
    // SAFETY: an event union SDL fills.
    unsafe {
        let mut e: sdl::SDL_Event = std::mem::zeroed();
        while sdl::SDL_PollEvent(&mut e) {
            if let Some(ev) = convert(&e) {
                if let Some(f) = LISTENER.get()
                    && let Some(heard) = capture(ev)
                {
                    f(&heard);
                }
                if ev != Event::Gamepad {
                    out.push(ev);
                }
            }
        }
    }
    out
}

/// The event of ours `e` is, if any.
fn convert(e: &sdl::SDL_Event) -> Option<Event> {
    // SAFETY: each arm reads the member its type names.
    unsafe {
        let kind = sdl::SDL_EventType(e.r#type);
        match kind {
            sdl::SDL_EVENT_QUIT | sdl::SDL_EVENT_WINDOW_CLOSE_REQUESTED => Some(Event::Close),
            sdl::SDL_EVENT_WINDOW_FOCUS_GAINED => Some(Event::Focus(true)),
            sdl::SDL_EVENT_WINDOW_FOCUS_LOST => Some(Event::Focus(false)),
            sdl::SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED => {
                Some(Event::Resized { width: e.window.data1 as u32, height: e.window.data2 as u32 })
            }
            sdl::SDL_EVENT_KEY_DOWN | sdl::SDL_EVENT_KEY_UP => Some(Event::Key {
                usage: e.key.scancode.0 as u32,
                down: e.key.down,
                repeat: e.key.repeat,
            }),
            sdl::SDL_EVENT_MOUSE_MOTION => Some(Event::MouseMotion { dx: e.motion.xrel, dy: e.motion.yrel }),
            sdl::SDL_EVENT_MOUSE_BUTTON_DOWN | sdl::SDL_EVENT_MOUSE_BUTTON_UP => {
                Some(Event::MouseButton { button: e.button.button, down: e.button.down })
            }
            sdl::SDL_EVENT_MOUSE_WHEEL => Some(Event::Wheel { dx: e.wheel.x, dy: e.wheel.y }),
            sdl::SDL_EVENT_GAMEPAD_AXIS_MOTION
            | sdl::SDL_EVENT_GAMEPAD_BUTTON_DOWN
            | sdl::SDL_EVENT_GAMEPAD_BUTTON_UP
            | sdl::SDL_EVENT_GAMEPAD_ADDED
            | sdl::SDL_EVENT_GAMEPAD_REMOVED => Some(Event::Gamepad),
            _ => None,
        }
    }
}

/// One gamepad's state, in GameInput's terms: buttons as XInput-style bits
/// (A B X Y = 0x1000 0x2000 0x4000 0x8000, then shoulders, sticks, D-pad,
/// start/back as in `XINPUT_GAMEPAD`), sticks -1..1 (y up), triggers 0..1.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Pad {
    pub buttons: u16,
    pub left: (f32, f32),
    pub right: (f32, f32),
    pub triggers: (f32, f32),
}

static PADS: Mutex<Vec<usize>> = Mutex::new(Vec::new());

/// The connected gamepads' states (up to four), opening new ones.
pub fn pads() -> Vec<Pad> {
    if !init() {
        return Vec::new();
    }
    let mut open = PADS.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: SDL's gamepad API; ids and handles it gave us.
    unsafe {
        sdl::SDL_UpdateGamepads();
        let mut n = 0;
        let ids = sdl::SDL_GetGamepads(&mut n);
        if !ids.is_null() {
            for i in 0..n as usize {
                let id = *ids.add(i);
                if sdl::SDL_GetGamepadFromID(id).is_null() && open.len() < 4 {
                    let g = sdl::SDL_OpenGamepad(id);
                    if !g.is_null() {
                        open.push(g as usize);
                    }
                }
            }
            sdl::SDL_free(ids.cast());
        }
        open.retain(|&g| sdl::SDL_GamepadConnected(g as *mut _));
        open.iter()
            .map(|&g| {
                let g = g as *mut sdl::SDL_Gamepad;
                let b = |x: sdl::SDL_GamepadButton| sdl::SDL_GetGamepadButton(g, x);
                let a = |x: sdl::SDL_GamepadAxis| sdl::SDL_GetGamepadAxis(g, x) as f32 / 32767.0;
                let mut buttons = 0u16;
                for (bit, btn) in [
                    (0x0001, sdl::SDL_GAMEPAD_BUTTON_DPAD_UP),
                    (0x0002, sdl::SDL_GAMEPAD_BUTTON_DPAD_DOWN),
                    (0x0004, sdl::SDL_GAMEPAD_BUTTON_DPAD_LEFT),
                    (0x0008, sdl::SDL_GAMEPAD_BUTTON_DPAD_RIGHT),
                    (0x0010, sdl::SDL_GAMEPAD_BUTTON_START),
                    (0x0020, sdl::SDL_GAMEPAD_BUTTON_BACK),
                    (0x0040, sdl::SDL_GAMEPAD_BUTTON_LEFT_STICK),
                    (0x0080, sdl::SDL_GAMEPAD_BUTTON_RIGHT_STICK),
                    (0x0100, sdl::SDL_GAMEPAD_BUTTON_LEFT_SHOULDER),
                    (0x0200, sdl::SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER),
                    (0x1000, sdl::SDL_GAMEPAD_BUTTON_SOUTH),
                    (0x2000, sdl::SDL_GAMEPAD_BUTTON_EAST),
                    (0x4000, sdl::SDL_GAMEPAD_BUTTON_WEST),
                    (0x8000, sdl::SDL_GAMEPAD_BUTTON_NORTH),
                ] {
                    if b(btn) {
                        buttons |= bit;
                    }
                }
                Pad {
                    buttons,
                    left: (a(sdl::SDL_GAMEPAD_AXIS_LEFTX), -a(sdl::SDL_GAMEPAD_AXIS_LEFTY)),
                    right: (a(sdl::SDL_GAMEPAD_AXIS_RIGHTX), -a(sdl::SDL_GAMEPAD_AXIS_RIGHTY)),
                    triggers: (a(sdl::SDL_GAMEPAD_AXIS_LEFT_TRIGGER).max(0.0), a(sdl::SDL_GAMEPAD_AXIS_RIGHT_TRIGGER).max(0.0)),
                }
            })
            .collect()
    }
}

/// Rumbles pad `slot` (0..4) for 100 ms (strengths 0..0xffff).
pub fn rumble(slot: usize, low: u16, high: u16) {
    let open = PADS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&g) = open.get(slot) {
        // SAFETY: an open gamepad.
        unsafe { sdl::SDL_RumbleGamepad(g as *mut _, low, high, 100) };
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn headless_means_no_window_and_no_failure() {
        // SAFETY: single-threaded test setup.
        unsafe { std::env::set_var("XEL_HEADLESS", "1") };
        assert!(!super::create("t", 640, 480));
        assert!(super::pump().is_empty());
        assert!(super::window().is_null());
        assert!(super::pads().is_empty());
    }

    #[test]
    fn kept_events_add_up_motion_and_stay_bounded() {
        use super::{Event, QUEUE_MOST, keep};
        let mut q = Vec::new();
        keep(&mut q, Event::MouseMotion { dx: 1.0, dy: 2.0 });
        keep(&mut q, Event::MouseMotion { dx: 3.0, dy: -1.0 });
        assert_eq!(q, [Event::MouseMotion { dx: 4.0, dy: 1.0 }]);
        keep(&mut q, Event::Key { usage: 4, down: true, repeat: false });
        keep(&mut q, Event::MouseMotion { dx: 1.0, dy: 1.0 });
        assert_eq!(q.len(), 3);
        for i in 0..2 * QUEUE_MOST {
            keep(&mut q, Event::Key { usage: i as u32, down: true, repeat: false });
        }
        assert!(q.len() <= QUEUE_MOST);
        assert_eq!(q.last(), Some(&Event::Key { usage: 2 * QUEUE_MOST as u32 - 1, down: true, repeat: false }));
    }

    #[test]
    fn the_mouse_is_taken_with_focus_or_a_click_and_let_go_with_esc() {
        use super::{Event, Routed, route};
        let motion = Event::MouseMotion { dx: 3.0, dy: -2.0 };
        let click = Event::MouseButton { button: 1, down: true };
        let unclick = Event::MouseButton { button: 1, down: false };
        let esc = Event::Key { usage: 41, down: true, repeat: false };
        // Focus takes it, losing focus lets go; both are heard.
        assert_eq!(route(Event::Focus(true), false), Routed { capture: Some(true), heard: Some(Event::Focus(true)) });
        assert_eq!(route(Event::Focus(false), true), Routed { capture: Some(false), heard: Some(Event::Focus(false)) });
        // Captured: motion and buttons go to the listener as they are.
        assert_eq!(route(motion, true), Routed { capture: None, heard: Some(motion) });
        assert_eq!(route(click, true), Routed { capture: None, heard: Some(click) });
        assert_eq!(route(Event::Wheel { dx: 0.0, dy: 1.0 }, true).heard, Some(Event::Wheel { dx: 0.0, dy: 1.0 }));
        // Esc lets go (and is still a key).
        assert_eq!(route(esc, true), Routed { capture: Some(false), heard: Some(esc) });
        // Let go: motion is not looking; a click takes the mouse back and
        // does not fire; a release always gets through.
        assert_eq!(route(motion, false), Routed { capture: None, heard: None });
        assert_eq!(route(click, false), Routed { capture: Some(true), heard: None });
        assert_eq!(route(unclick, false), Routed { capture: None, heard: Some(unclick) });
        // Keys are untouched.
        let w = Event::Key { usage: 26, down: true, repeat: false };
        assert_eq!(route(w, false), Routed { capture: None, heard: Some(w) });
    }

    #[test]
    fn the_thread_switch_is_on_unless_zero() {
        assert!(super::parse_switch(None));
        assert!(super::parse_switch(Some("1")));
        assert!(!super::parse_switch(Some(" 0 ")));
    }
}

// --- Audio ----------------------------------------------------------------------------

/// A playback stream on the default device: interleaved samples in, SDL
/// converts and mixes to whatever the device is.
pub struct AudioOut {
    stream: *mut sdl::SDL_AudioStream,
    bytes_per_second: usize,
}
// SAFETY: SDL audio streams are thread-safe.
unsafe impl Send for AudioOut {}
unsafe impl Sync for AudioOut {}

impl AudioOut {
    /// A stream of `channels` x `rate` samples, 32-bit float or 16-bit
    /// integer. `None` without an audio device (or with `XEL_NO_AUDIO`).
    pub fn open(rate: u32, channels: u32, float: bool) -> Option<AudioOut> {
        if std::env::var_os("XEL_NO_AUDIO").is_some() {
            return None;
        }
        static AUDIO: Mutex<Option<bool>> = Mutex::new(None);
        let ok = *AUDIO.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert_with(|| {
            // SAFETY: plain SDL initialisation.
            hints();
            let ok = unsafe { sdl::SDL_InitSubSystem(sdl::SDL_INIT_AUDIO) };
            if !ok {
                tracing::warn!(error = %error(), "no audio device: silent");
            }
            ok
        });
        if !ok {
            return None;
        }
        let spec = sdl::SDL_AudioSpec {
            format: if float { sdl::SDL_AUDIO_F32 } else { sdl::SDL_AUDIO_S16 },
            channels: channels as i32,
            freq: rate as i32,
        };
        // SAFETY: the default device and our spec; no callback (we push).
        let stream = unsafe { sdl::SDL_OpenAudioDeviceStream(sdl::SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, None, std::ptr::null_mut()) };
        if stream.is_null() {
            tracing::warn!(error = %error(), "audio stream not opened");
            return None;
        }
        // SAFETY: the stream just opened.
        unsafe { sdl::SDL_ResumeAudioStreamDevice(stream) };
        Some(AudioOut { stream, bytes_per_second: rate as usize * channels as usize * if float { 4 } else { 2 } })
    }

    /// Queues `data`; bytes already queued beyond `max_ms` are dropped
    /// first, so a stall never builds up latency.
    pub fn put(&self, data: &[u8], max_ms: u32) {
        // SAFETY: our stream and the caller's bytes.
        unsafe {
            let queued = sdl::SDL_GetAudioStreamQueued(self.stream).max(0) as usize;
            if queued > self.bytes_per_second * max_ms as usize / 1000 {
                sdl::SDL_ClearAudioStream(self.stream);
            }
            sdl::SDL_PutAudioStreamData(self.stream, data.as_ptr().cast(), data.len() as i32);
        }
    }
}

impl Drop for AudioOut {
    fn drop(&mut self) {
        // SAFETY: our stream, destroyed once.
        unsafe { sdl::SDL_DestroyAudioStream(self.stream) };
    }
}
