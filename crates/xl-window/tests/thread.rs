//! The window's own thread: SDL starts there, the window is made there, and
//! input reaches the listener without anyone calling `pump` (SDL's
//! offscreen driver: no display needed, nothing shown).

use std::sync::Mutex;
use std::time::{Duration, Instant};

use sdl3_sys::everything as sdl;

static SEEN: Mutex<Vec<(xl_window::Event, std::thread::ThreadId)>> = Mutex::new(Vec::new());

fn listen(e: &xl_window::Event) {
    SEEN.lock().unwrap().push((*e, std::thread::current().id()));
}

#[test]
fn input_reaches_the_listener_without_the_title_pumping() {
    // SAFETY: the only test of this binary, before SDL starts.
    unsafe {
        std::env::remove_var("XCL_HEADLESS");
        std::env::remove_var("XCL_INPUT_THREAD");
        std::env::set_var("SDL_VIDEO_DRIVER", "offscreen");
    }
    xl_window::on_event(listen);
    if !xl_window::init() {
        eprintln!("SDL's offscreen driver did not start: nothing to test");
        return;
    }
    let thread = xl_window::window_thread().expect("SDL runs on a thread of its own");
    assert_ne!(thread, std::thread::current().id());
    let made = xl_window::create("thread test", 64, 64);
    eprintln!("window made on the window's thread: {made}");
    if made {
        xl_window::show(true);
        assert!(!xl_window::window().is_null());
    }
    // A key as the compositor would give it, put in SDL's queue from here.
    // SAFETY: a key event SDL copies.
    unsafe {
        let mut e: sdl::SDL_Event = std::mem::zeroed();
        e.key.r#type = sdl::SDL_EVENT_KEY_DOWN;
        e.key.scancode = sdl::SDL_SCANCODE_D;
        e.key.down = true;
        assert!(sdl::SDL_PushEvent(&mut e));
    }
    let key = xl_window::Event::Key { usage: sdl::SDL_SCANCODE_D.0 as u32, down: true, repeat: false };
    let start = Instant::now();
    while !SEEN.lock().unwrap().iter().any(|(e, _)| *e == key) {
        assert!(start.elapsed() < Duration::from_secs(5), "the key never reached the listener");
        std::thread::sleep(Duration::from_millis(1));
    }
    let took = start.elapsed();
    assert!(SEEN.lock().unwrap().iter().any(|&(e, t)| e == key && t == thread), "the listener ran on the window's thread");
    assert!(took < Duration::from_millis(500), "took {took:?}");
    // And the title's pump gets it afterwards.
    assert!(xl_window::pump().contains(&key));
    assert!(!xl_window::pump().contains(&key), "given once");
}
