//! Spatial audio (`ISpatialAudioClient`), which the console always has and
//! some titles require: a 7.1 bed of static objects plus dynamic objects
//! panned by position, mixed at 48 kHz into an 8-channel SDL stream (SDL
//! downmixes to the device). The stream's event is set every 10 ms.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use xl_nt::k32::com::guid_string;

const S_OK: u32 = 0;
const E_POINTER: u32 = 0x8000_4003;
const E_NOINTERFACE: u32 = 0x8000_4002;
const E_INVALIDARG: u32 = 0x8007_0057;
const UNSUPPORTED_FORMAT: u32 = 0x8889_0008;
/// SPTLAUDCLNT_E_*.
const OUT_OF_ORDER: u32 = 0x8889_0202;
const NO_MORE_OBJECTS: u32 = 0x8889_0203;
const STATIC_OBJECT_NOT_AVAILABLE: u32 = 0x8889_0211;
const OBJECT_ALREADY_ACTIVE: u32 = 0x8889_0212;
const STREAM_NOT_STARTED: u32 = 0x8889_0206;
const RESOURCES_INVALIDATED: u32 = 0x8889_0208;

const UNKNOWN: &str = "{00000000-0000-0000-C000-000000000046}";
pub(crate) const CLIENT: &str = "{BBF8E066-AAAA-49BE-9A4D-FD2A858EA27F}";
const FORMAT_ENUMERATOR: &str = "{DCDAA858-895A-4A22-A5EB-67BDA506096D}";
const RENDER_STREAM: [&str; 2] = ["{BAB5F473-B423-477B-85F5-B5A332A04153}", "{FEAAF403-C1D8-450D-AA05-E0CCEE7502A8}"];
const OBJECT: [&str; 2] = ["{DDE28967-521B-46E5-8F00-BD6F2BC8AB1D}", "{CCE0B8F2-8D4D-4EFB-A8CF-3D6ECF1C30E0}"];

const RATE: u32 = 48_000;
const FRAMES: usize = 480;
const MAX_DYNAMIC: u32 = 32;

/// The bed: AudioObjectType bit and its channel in SDL's 7.1 order
/// (FL FR FC LFE BL BR SL SR).
const BED: [(u32, usize); 8] = [(0x2, 0), (0x4, 1), (0x8, 2), (0x10, 3), (0x80, 4), (0x100, 5), (0x20, 6), (0x40, 7)];
/// Height channels fold into the bed below them.
const HEIGHT: [(u32, usize); 4] = [(0x200, 0), (0x400, 1), (0x800, 4), (0x1000, 5)];
const DYNAMIC: u32 = 1;
const BED_MASK: u32 = 0x1FE;

fn log(what: String) {
    static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut s = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !s.contains(&what) {
        eprintln!("xcl-linux: spatial audio: {what}");
        s.push(what);
    }
}

#[repr(C)]
struct Obj {
    vtbl: *const usize,
    refs: AtomicU32,
    iids: &'static [&'static str],
    stream: Option<Arc<Stream>>,
    /// The audio object's index in its stream.
    index: usize,
}

fn new_obj(vtbl: &'static [usize], iids: &'static [&'static str], stream: Option<Arc<Stream>>, index: usize) -> usize {
    Box::into_raw(Box::new(Obj { vtbl: vtbl.as_ptr(), refs: AtomicU32::new(1), iids, stream, index })) as usize
}

fn obj<'a>(this: usize) -> &'a Obj {
    // SAFETY: one of our objects.
    unsafe { &*(this as *const Obj) }
}

fn stream<'a>(this: usize) -> &'a Arc<Stream> {
    obj(this).stream.as_ref().expect("an object with a stream")
}

extern "win64" fn query(this: usize, iid: *const u8, out: *mut usize) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    let want = guid_string(iid);
    let o = obj(this);
    // SAFETY: the caller's out pointer.
    unsafe {
        if want == UNKNOWN || o.iids.contains(&want.as_str()) {
            add_ref(this);
            *out = this;
            return S_OK;
        }
        *out = 0;
    }
    log(format!("QueryInterface {want} on {}: no", o.iids.first().unwrap_or(&"?")));
    E_NOINTERFACE
}

extern "win64" fn add_ref(this: usize) -> u32 {
    obj(this).refs.fetch_add(1, Ordering::AcqRel) + 1
}

extern "win64" fn release(this: usize) -> u32 {
    let n = obj(this).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if n == 0 {
        let o = obj(this);
        // An audio object let go is free for another activation.
        if o.iids == OBJECT.as_slice()
            && let Some(s) = &o.stream
        {
            let mut st = s.lock();
            if let Some(a) = st.objects.get_mut(o.index) {
                a.free = true;
            }
        }
        // SAFETY: the last reference to a boxed object.
        drop(unsafe { Box::from_raw(this as *mut Obj) });
    }
    n
}

fn hand(out: *mut usize, value: usize) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller's out pointer.
    unsafe { *out = value };
    S_OK
}

fn put<T>(out: *mut T, v: T) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller's out pointer.
    unsafe { out.write(v) };
    S_OK
}

macro_rules! vtable {
    ($($f:expr),* $(,)?) => {{
        static V: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
        V.get_or_init(|| vec![query as usize, add_ref as usize, release as usize, $($f as usize),*]).as_slice()
    }};
}

// ---- ISpatialAudioClient ----

pub(crate) fn new_client() -> usize {
    static IIDS: [&str; 1] = [CLIENT];
    new_obj(
        vtable![
            static_position, native_mask, max_dynamic, format_enumerator, max_frame_count, format_supported, stream_available,
            activate_stream,
        ],
        &IIDS,
        None,
        0,
    )
}

/// Positions in metres, right-handed: x right, y up, -z forward.
fn position_of(kind: u32) -> Option<(f32, f32, f32)> {
    let s = std::f32::consts::FRAC_1_SQRT_2;
    Some(match kind {
        0x2 => (-s, 0.0, -s),
        0x4 => (s, 0.0, -s),
        0x8 => (0.0, 0.0, -1.0),
        0x10 => (0.0, 0.0, 0.0),
        0x20 => (-1.0, 0.0, 0.0),
        0x40 => (1.0, 0.0, 0.0),
        0x80 => (-s, 0.0, s),
        0x100 => (s, 0.0, s),
        0x200 => (-0.5, 0.7, -0.5),
        0x400 => (0.5, 0.7, -0.5),
        0x800 => (-0.5, 0.7, 0.5),
        0x1000 => (0.5, 0.7, 0.5),
        _ => return None,
    })
}

extern "win64" fn static_position(_this: usize, kind: u32, x: *mut f32, y: *mut f32, z: *mut f32) -> u32 {
    let Some((a, b, c)) = position_of(kind) else { return E_INVALIDARG };
    if x.is_null() || y.is_null() || z.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller's out pointers.
    unsafe {
        *x = a;
        *y = b;
        *z = c;
    }
    S_OK
}

extern "win64" fn native_mask(_this: usize, out: *mut u32) -> u32 {
    put(out, BED_MASK)
}

extern "win64" fn max_dynamic(_this: usize, out: *mut u32) -> u32 {
    put(out, MAX_DYNAMIC)
}

/// Mono float at 48 kHz, the one object format.
static OBJECT_FORMAT: [u8; 18] = {
    let mut f = [0u8; 18];
    f[0] = 3; // WAVE_FORMAT_IEEE_FLOAT
    f[2] = 1;
    let rate = RATE.to_le_bytes();
    f[4] = rate[0];
    f[5] = rate[1];
    f[6] = rate[2];
    f[7] = rate[3];
    let bytes = (RATE * 4).to_le_bytes();
    f[8] = bytes[0];
    f[9] = bytes[1];
    f[10] = bytes[2];
    f[11] = bytes[3];
    f[12] = 4;
    f[14] = 32;
    f
};

extern "win64" fn format_enumerator(_this: usize, out: *mut usize) -> u32 {
    static IIDS: [&str; 1] = [FORMAT_ENUMERATOR];
    hand(out, new_obj(vtable![format_count, format_at], &IIDS, None, 0))
}

extern "win64" fn format_count(_this: usize, out: *mut u32) -> u32 {
    put(out, 1)
}

extern "win64" fn format_at(_this: usize, i: u32, out: *mut usize) -> u32 {
    if i != 0 {
        return E_INVALIDARG;
    }
    hand(out, OBJECT_FORMAT.as_ptr() as usize)
}

extern "win64" fn max_frame_count(_this: usize, _format: usize, out: *mut u32) -> u32 {
    put(out, FRAMES as u32)
}

fn mono_float(format: *const u8) -> bool {
    matches!(super::wasapi::Format::read(format), Some(f) if f.channels == 1 && f.float && f.rate == RATE)
}

extern "win64" fn format_supported(_this: usize, format: *const u8) -> u32 {
    if format.is_null() {
        return E_POINTER;
    }
    if mono_float(format) { S_OK } else { UNSUPPORTED_FORMAT }
}

extern "win64" fn stream_available(_this: usize, _iid: usize, _params: usize) -> u32 {
    S_OK
}

/// `ActivateSpatialAudioStream(PROPVARIANT* (VT_BLOB of the activation
/// parameters), riid, **stream)`.
extern "win64" fn activate_stream(_this: usize, params: *const u8, iid: *const u8, out: *mut usize) -> u32 {
    if out.is_null() || params.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller's out pointer.
    unsafe { *out = 0 };
    let want = guid_string(iid);
    if !RENDER_STREAM.contains(&want.as_str()) {
        log(format!("ActivateSpatialAudioStream {want}: no"));
        return E_NOINTERFACE;
    }
    // SAFETY: a PROPVARIANT: vt, then a BLOB { size, data }.
    let (vt, size, data) = unsafe {
        ((params as *const u16).read_unaligned(), (params.add(8) as *const u32).read_unaligned(), (params.add(16) as *const usize).read_unaligned())
    };
    if vt != 0x41 || size < 40 || data == 0 {
        log(format!("ActivateSpatialAudioStream: parameters vt {vt:#x} size {size}"));
        return E_INVALIDARG;
    }
    // SAFETY: SpatialAudioObjectRenderStreamActivationParams.
    let (format, mask, max_dynamic, event) = unsafe {
        let p = data as *const u8;
        (
            (p as *const usize).read_unaligned(),
            (p.add(8) as *const u32).read_unaligned(),
            (p.add(16) as *const u32).read_unaligned(),
            (p.add(24) as *const usize).read_unaligned(),
        )
    };
    if !mono_float(format as *const u8) {
        return UNSUPPORTED_FORMAT;
    }
    if mask & !(BED_MASK | 0x1E00 | DYNAMIC) != 0 || max_dynamic > MAX_DYNAMIC {
        log(format!("ActivateSpatialAudioStream: mask {mask:#x} dynamic {max_dynamic}: refused"));
        return E_INVALIDARG;
    }
    log(format!("stream: static mask {mask:#x}, up to {max_dynamic} dynamic objects, event {}", event != 0));
    let s = Arc::new(Stream {
        state: Mutex::new(State {
            mask,
            max_dynamic,
            event,
            out: xl_window::AudioOut::open(RATE, 8, true).map(Arc::new),
            ..Default::default()
        }),
    });
    static IIDS: [&str; 2] = RENDER_STREAM;
    hand(
        out,
        new_obj(
            vtable![available_dynamic, stream_service, start, stop, reset, begin_update, end_update, activate_object],
            &IIDS,
            Some(s),
            0,
        ),
    )
}

// ---- The render stream ----

#[derive(Default)]
struct AudioObject {
    kind: u32,
    samples: Vec<f32>,
    written: bool,
    /// The frames left once the title ended its stream; 0 when it has not.
    ending: Option<u32>,
    free: bool,
    position: (f32, f32, f32),
    volume: f32,
}

#[derive(Default)]
struct State {
    mask: u32,
    max_dynamic: u32,
    event: usize,
    running: bool,
    clock: bool,
    updating: bool,
    objects: Vec<AudioObject>,
    out: Option<Arc<xl_window::AudioOut>>,
}

struct Stream {
    state: Mutex<State>,
}

impl Stream {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl State {
    fn dynamic_in_use(&self) -> u32 {
        self.objects.iter().filter(|o| !o.free && o.kind == DYNAMIC).count() as u32
    }

    /// This pass's objects mixed into interleaved 7.1.
    fn mix(&mut self) -> Vec<f32> {
        let mut out = vec![0f32; FRAMES * 8];
        for o in self.objects.iter_mut().filter(|o| !o.free && o.written) {
            let gains = gains(o.kind, o.position);
            for (i, &s) in o.samples.iter().enumerate().take(FRAMES) {
                let s = s * o.volume;
                for (c, g) in gains.iter().enumerate() {
                    if *g != 0.0 {
                        out[i * 8 + c] += s * g;
                    }
                }
            }
            o.written = false;
        }
        out
    }
}

/// An object's gain on each 7.1 channel: a bed channel goes to its own,
/// a height one to the one below it, a dynamic one is panned by angle
/// between the two nearest of FL FR SL SR BL BR (and FC), with a little
/// falloff with distance.
fn gains(kind: u32, (x, _y, z): (f32, f32, f32)) -> [f32; 8] {
    let mut g = [0f32; 8];
    if let Some(&(_, c)) = BED.iter().find(|(k, _)| *k == kind) {
        g[c] = 1.0;
        return g;
    }
    if let Some(&(_, c)) = HEIGHT.iter().find(|(k, _)| *k == kind) {
        g[c] = std::f32::consts::FRAC_1_SQRT_2;
        return g;
    }
    // Azimuth clockwise from straight ahead (-z), in degrees.
    let distance = (x * x + z * z).sqrt();
    if distance < 1e-4 {
        g[0] = 0.5;
        g[1] = 0.5;
        return g;
    }
    let az = x.atan2(-z).to_degrees().rem_euclid(360.0);
    // Speakers by azimuth: FC 0, FR 30, SR 90, BR 150, BL 210, SL 270, FL 330.
    const RING: [(f32, usize); 7] = [(0.0, 2), (30.0, 1), (90.0, 7), (150.0, 5), (210.0, 4), (270.0, 6), (330.0, 0)];
    let (mut a, mut b) = (RING[6], RING[0]);
    for k in 0..7 {
        let next = RING[(k + 1) % 7];
        let end = if next.0 == 0.0 { 360.0 } else { next.0 };
        if az >= RING[k].0 && az < end {
            a = RING[k];
            b = (end, next.1);
            break;
        }
    }
    let t = ((az - a.0) / (b.0 - a.0)).clamp(0.0, 1.0) * std::f32::consts::FRAC_PI_2;
    let fall = 1.0 / distance.max(1.0);
    g[a.1] += t.cos() * fall;
    g[b.1] += t.sin() * fall;
    g
}

/// Sets the title's event every 10 ms while the stream runs.
fn run_clock(stream: Weak<Stream>) {
    let start = Instant::now();
    let mut tick: u64 = 0;
    loop {
        tick += 1;
        let next = start + Duration::from_millis(10 * tick);
        if let Some(wait) = next.checked_duration_since(Instant::now()) {
            std::thread::sleep(wait);
        }
        let Some(s) = stream.upgrade() else { return };
        let event = {
            let mut st = s.lock();
            if !st.running {
                st.clock = false;
                return;
            }
            st.event
        };
        if event != 0 {
            xl_nt::k32::sync::SetEvent(event);
        }
    }
}

extern "win64" fn available_dynamic(this: usize, out: *mut u32) -> u32 {
    let st = stream(this).lock();
    put(out, st.max_dynamic - st.dynamic_in_use())
}

extern "win64" fn stream_service(_this: usize, iid: *const u8, out: *mut usize) -> u32 {
    if !out.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { *out = 0 };
    }
    log(format!("GetService {}: no", guid_string(iid)));
    E_NOINTERFACE
}

extern "win64" fn start(this: usize) -> u32 {
    let s = stream(this);
    let mut st = s.lock();
    st.running = true;
    if !st.clock {
        st.clock = true;
        let w = Arc::downgrade(s);
        std::thread::Builder::new().name("xcl-spatial".into()).spawn(move || run_clock(w)).ok();
    }
    S_OK
}

extern "win64" fn stop(this: usize) -> u32 {
    stream(this).lock().running = false;
    S_OK
}

extern "win64" fn reset(this: usize) -> u32 {
    let mut st = stream(this).lock();
    for o in &mut st.objects {
        o.written = false;
    }
    S_OK
}

extern "win64" fn begin_update(this: usize, available: *mut u32, frames: *mut u32) -> u32 {
    let mut st = stream(this).lock();
    if st.updating {
        return OUT_OF_ORDER;
    }
    if !st.running {
        return STREAM_NOT_STARTED;
    }
    st.updating = true;
    if !available.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { *available = st.max_dynamic - st.dynamic_in_use() };
    }
    put(frames, FRAMES as u32)
}

extern "win64" fn end_update(this: usize) -> u32 {
    let (data, out) = {
        let mut st = stream(this).lock();
        if !st.updating {
            return OUT_OF_ORDER;
        }
        st.updating = false;
        let data = st.mix();
        // Objects past their end are let go.
        for o in &mut st.objects {
            if let Some(left) = o.ending {
                let left = left.saturating_sub(FRAMES as u32);
                if left == 0 {
                    o.free = true;
                    o.ending = None;
                } else {
                    o.ending = Some(left);
                }
            }
        }
        (data, st.out.clone())
    };
    if let Some(o) = out {
        let bytes: Vec<u8> = data.iter().flat_map(|s| s.to_le_bytes()).collect();
        o.put(&bytes, 100);
    }
    S_OK
}

extern "win64" fn activate_object(this: usize, kind: u32, out: *mut usize) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller's out pointer.
    unsafe { *out = 0 };
    let s = stream(this);
    let index = {
        let mut st = s.lock();
        if kind == DYNAMIC {
            if st.mask & DYNAMIC == 0 && st.max_dynamic == 0 || st.dynamic_in_use() >= st.max_dynamic {
                return NO_MORE_OBJECTS;
            }
        } else {
            if kind.count_ones() != 1 || st.mask & kind == 0 {
                return STATIC_OBJECT_NOT_AVAILABLE;
            }
            if st.objects.iter().any(|o| !o.free && o.kind == kind) {
                return OBJECT_ALREADY_ACTIVE;
            }
        }
        let fresh = AudioObject { kind, samples: vec![0.0; FRAMES], volume: 1.0, ..Default::default() };
        match st.objects.iter().position(|o| o.free) {
            Some(i) => {
                st.objects[i] = fresh;
                i
            }
            None => {
                st.objects.push(fresh);
                st.objects.len() - 1
            }
        }
    };
    static IIDS: [&str; 2] = OBJECT;
    hand(
        out,
        new_obj(vtable![object_buffer, end_of_stream, is_active, object_type, set_position, set_volume], &IIDS, Some(s.clone()), index),
    )
}

// ---- ISpatialAudioObject ----

fn with_object<T>(this: usize, f: impl FnOnce(&mut AudioObject, bool) -> T) -> Option<T> {
    let o = obj(this);
    let mut st = o.stream.as_ref()?.lock();
    let updating = st.updating;
    let a = st.objects.get_mut(o.index)?;
    (!a.free).then(|| f(a, updating))
}

extern "win64" fn object_buffer(this: usize, buffer: *mut *mut u8, length: *mut u32) -> u32 {
    if buffer.is_null() || length.is_null() {
        return E_POINTER;
    }
    let r = with_object(this, |a, updating| {
        if !updating {
            return Err(OUT_OF_ORDER);
        }
        a.written = true;
        a.samples.fill(0.0);
        Ok(a.samples.as_mut_ptr() as *mut u8)
    });
    match r {
        Some(Ok(p)) => {
            // SAFETY: the caller's out pointers; the buffer lives with the object.
            unsafe {
                *buffer = p;
                *length = (FRAMES * 4) as u32;
            }
            S_OK
        }
        Some(Err(e)) => e,
        None => RESOURCES_INVALIDATED,
    }
}

extern "win64" fn end_of_stream(this: usize, frames: u32) -> u32 {
    with_object(this, |a, _| a.ending = Some(frames.max(1))).map_or(RESOURCES_INVALIDATED, |_| S_OK)
}

extern "win64" fn is_active(this: usize, out: *mut u32) -> u32 {
    put(out, u32::from(with_object(this, |_, _| ()).is_some()))
}

extern "win64" fn object_type(this: usize, out: *mut u32) -> u32 {
    let o = obj(this);
    let kind = o.stream.as_ref().and_then(|s| s.lock().objects.get(o.index).map(|a| a.kind)).unwrap_or(0);
    put(out, kind)
}

extern "win64" fn set_position(this: usize, x: f32, y: f32, z: f32) -> u32 {
    with_object(this, |a, _| {
        if a.kind == DYNAMIC {
            a.position = (x, y, z);
            S_OK
        } else {
            0x8889_0213 // SPTLAUDCLNT_E_PROPERTY_NOT_SUPPORTED
        }
    })
    .unwrap_or(RESOURCES_INVALIDATED)
}

extern "win64" fn set_volume(this: usize, v: f32) -> u32 {
    if !(0.0..=1.0).contains(&v) {
        return E_INVALIDARG;
    }
    with_object(this, |a, _| a.volume = v).map_or(RESOURCES_INVALIDATED, |_| S_OK)
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe fn call<F: Copy>(o: usize, slot: usize) -> F {
        // SAFETY: the test's object.
        unsafe { std::mem::transmute_copy(&*(*(o as *const *const usize)).add(slot)) }
    }

    fn iid(text: &str) -> [u8; 16] {
        let h: String = text.chars().filter(|c| c.is_ascii_hexdigit()).collect();
        let b: Vec<u8> = (0..16).map(|i| u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap()).collect();
        let mut g = [0u8; 16];
        g[..4].copy_from_slice(&[b[3], b[2], b[1], b[0]]);
        g[4..6].copy_from_slice(&[b[5], b[4]]);
        g[6..8].copy_from_slice(&[b[7], b[6]]);
        g[8..].copy_from_slice(&b[8..]);
        g
    }

    #[test]
    fn dynamic_objects_pan_between_neighbours() {
        let front = gains(DYNAMIC, (0.0, 0.0, -1.0));
        assert!((front[2] - 1.0).abs() < 1e-5);
        let right = gains(DYNAMIC, (1.0, 0.0, 0.0));
        assert!((right[7] - 1.0).abs() < 1e-5, "{right:?}");
        let fl = gains(DYNAMIC, (-0.5, 0.0, -0.866));
        assert!((fl[0] - 1.0).abs() < 1e-3, "{fl:?}");
        let far = gains(DYNAMIC, (0.0, 0.0, -4.0));
        assert!((far[2] - 0.25).abs() < 1e-5);
        assert_eq!(gains(0x40, (0.0, 0.0, 0.0))[7], 1.0);
    }

    #[test]
    fn a_title_renders_objects_each_pass() {
        // SAFETY: test-only.
        unsafe { std::env::set_var("XCL_NO_AUDIO", "1") };
        let client = new_client();
        let mut e = 0usize;
        assert_eq!(format_enumerator(client, &mut e), S_OK);
        let mut fmt = 0usize;
        assert_eq!(format_at(e, 0, &mut fmt), S_OK);
        assert_eq!(format_supported(client, fmt as *const u8), S_OK);
        let ev = xl_nt::k32::sync::CreateEventW(0, 0, 0, 0);
        let mut params = [0usize; 5];
        params[0] = fmt;
        params[1] = (BED_MASK as usize) | (4usize << 32); // mask, min dynamic
        params[2] = 8; // max dynamic
        params[3] = ev;
        let mut pv = [0u8; 24];
        pv[0] = 0x41;
        pv[8..12].copy_from_slice(&40u32.to_le_bytes());
        pv[16..24].copy_from_slice(&(params.as_ptr() as usize).to_le_bytes());
        let mut s = 0usize;
        assert_eq!(activate_stream(client, pv.as_ptr(), iid(RENDER_STREAM[0]).as_ptr(), &mut s), S_OK);
        let mut left = 0u32;
        let f: extern "win64" fn(usize, *mut u32) -> u32 = unsafe { call(s, 3) };
        assert_eq!(f(s, &mut left), S_OK);
        assert_eq!(left, 8);
        let mut fl = 0usize;
        assert_eq!(activate_object(s, 0x2, &mut fl), S_OK);
        assert_eq!(activate_object(s, 0x2, &mut 0), OBJECT_ALREADY_ACTIVE);
        assert_eq!(activate_object(s, 0x200, &mut 0), STATIC_OBJECT_NOT_AVAILABLE);
        let mut d = 0usize;
        assert_eq!(activate_object(s, DYNAMIC, &mut d), S_OK);
        assert_eq!(begin_update(s, &mut left, &mut 0), STREAM_NOT_STARTED);
        assert_eq!(start(s), S_OK);
        assert_eq!(xl_nt::k32::sync::WaitForSingleObject(ev, 2000), 0);
        let mut frames = 0u32;
        assert_eq!(begin_update(s, &mut left, &mut frames), S_OK);
        assert_eq!((left, frames), (7, FRAMES as u32));
        let (mut p, mut n) = (std::ptr::null_mut(), 0u32);
        assert_eq!(object_buffer(fl, &mut p, &mut n), S_OK);
        assert_eq!(n, (FRAMES * 4) as u32);
        // SAFETY: the object's buffer of FRAMES floats.
        unsafe { std::slice::from_raw_parts_mut(p as *mut f32, FRAMES).fill(0.5) };
        let mixed = stream(s).lock().mix();
        assert_eq!((mixed[0], mixed[1], mixed[8]), (0.5, 0.0, 0.5));
        assert_eq!(end_update(s), S_OK);
        assert_eq!(object_buffer(fl, &mut p, &mut n), OUT_OF_ORDER);
        release(d);
        assert_eq!(available_dynamic(s, &mut left), S_OK);
        assert_eq!(left, 8);
        assert_eq!(stop(s), S_OK);
        release(fl);
        release(s);
        release(e);
        release(client);
    }
}
