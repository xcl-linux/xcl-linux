//! The title's one window, on SDL3: created when the title creates its
//! window, pumped when the title pumps its messages, and the surface the
//! GPU side presents to. Without a display (or with `XCL_HEADLESS`) there
//! is no window and nothing fails.

use std::ffi::CString;
use std::sync::Mutex;
use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};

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

/// Starts SDL's video, gamepad and event parts (once); false if there is no
/// display.
pub fn init() -> bool {
    let mut init = INIT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(ok) = *init {
        return ok;
    }
    let ok = std::env::var_os("XCL_HEADLESS").is_none() && {
        // SAFETY: plain SDL initialisation.
        hints();
        let ok = unsafe { sdl::SDL_Init(sdl::SDL_INIT_VIDEO | sdl::SDL_INIT_GAMEPAD | sdl::SDL_INIT_EVENTS) };
        if !ok {
            tracing::warn!(error = %error(), "no display: running without a window");
        }
        ok
    };
    *init = Some(ok);
    ok
}

/// `width` x `height` scaled down (keeping its shape) to fit the usable
/// area of the primary display, or to `XCL_WINDOW_MAX=WxH`.
fn fitted(width: u32, height: u32) -> (u32, u32) {
    let mut area = sdl::SDL_Rect { x: 0, y: 0, w: 0, h: 0 };
    // SAFETY: the primary display and our rectangle.
    let known = unsafe { sdl::SDL_GetDisplayUsableBounds(sdl::SDL_GetPrimaryDisplay(), &mut area) };
    let (mut aw, mut ah) = if known { (area.w as u32, area.h as u32) } else { (width, height) };
    if let Some((w, h)) = std::env::var("XCL_WINDOW_MAX").ok().and_then(|v| {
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
    let win = WINDOW.load(Ordering::Acquire);
    if !win.is_null() {
        // SAFETY: our window.
        unsafe {
            if visible {
                sdl::SDL_ShowWindow(win);
            } else {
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
        s.title = CString::new(format!("xcl-linux | {fps:.1} fps | avg {avg:.2} ms | worst {:.2} ms | frame {}", s.worst, s.total)).ok();
        s.start = now;
        s.frames = 0;
        s.worst = 0.0;
    }
}

/// What happened since the last call (on the thread that made the window).
pub fn pump() -> Vec<Event> {
    let mut out = Vec::new();
    if window().is_null() {
        return out;
    }
    let title = STATS.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|s| s.title.take());
    if let Some(t) = title {
        // SAFETY: our window, on its thread; a NUL-terminated title.
        unsafe { sdl::SDL_SetWindowTitle(window(), t.as_ptr()) };
    }
    // SAFETY: an event union SDL fills; each arm reads the member its type
    // names.
    unsafe {
        let mut e: sdl::SDL_Event = std::mem::zeroed();
        while sdl::SDL_PollEvent(&mut e) {
            let kind = sdl::SDL_EventType(e.r#type);
            let ev = match kind {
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
                _ => None,
            };
            if let Some(ev) = ev {
                out.push(ev);
            }
        }
    }
    out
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
        unsafe { std::env::set_var("XCL_HEADLESS", "1") };
        assert!(!super::create("t", 640, 480));
        assert!(super::pump().is_empty());
        assert!(super::window().is_null());
        assert!(super::pads().is_empty());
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
    /// integer. `None` without an audio device (or with `XCL_NO_AUDIO`).
    pub fn open(rate: u32, channels: u32, float: bool) -> Option<AudioOut> {
        if std::env::var_os("XCL_NO_AUDIO").is_some() {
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
