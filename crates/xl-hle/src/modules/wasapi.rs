//! WASAPI, as titles reach it through COM (`MMDeviceEnumerator`): one
//! render device whose shared-mode streams play through SDL3. A stream's
//! buffer is drained in real time by a clock thread of ours, which also
//! signals the title's event every period, as the audio engine would.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use xl_nt::k32::com::{guid_string, register_class};

const S_OK: u32 = 0;
const S_FALSE: u32 = 1;
const E_POINTER: u32 = 0x8000_4003;
const E_NOINTERFACE: u32 = 0x8000_4002;
const E_INVALIDARG: u32 = 0x8007_0057;
const E_NOTFOUND: u32 = 0x8007_0490;
const NOT_INITIALIZED: u32 = 0x8889_0001;
const ALREADY_INITIALIZED: u32 = 0x8889_0002;
const WRONG_ENDPOINT_TYPE: u32 = 0x8889_0003;
const NOT_STOPPED: u32 = 0x8889_0005;
const BUFFER_TOO_LARGE: u32 = 0x8889_0006;
const OUT_OF_ORDER: u32 = 0x8889_0007;
const UNSUPPORTED_FORMAT: u32 = 0x8889_0008;
const INVALID_SIZE: u32 = 0x8889_0009;
const EVENTHANDLE_NOT_SET: u32 = 0x8889_0014;

const UNKNOWN: &str = "{00000000-0000-0000-C000-000000000046}";
const ENUMERATOR: &str = "{A95664D2-9614-4F35-A746-DE8DB63617E6}";
const DEVICE: &str = "{D666063F-1587-4E43-81F1-B948E807363F}";
const COLLECTION: &str = "{0BD7A1BE-7A1A-44DB-8397-CC5392387B5E}";
const PROPERTY_STORE: &str = "{886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99}";
const CLIENTS: [&str; 3] = [
    "{1CB9AD4C-DBFA-4C32-B178-C2F568A703B2}",
    "{726778CD-F60A-4EDA-82DE-E47610CD78AA}",
    "{7ED4EE07-8E67-4CD4-8C1A-2B7A5987AD42}",
];
const RENDER_CLIENT: &str = "{F294ACFC-3146-4483-A7BF-ADDCA7C260E2}";
const CLOCK: &str = "{CD63314F-3FBA-4A1B-812C-EF96358728E7}";
const SIMPLE_VOLUME: &str = "{87CE5498-68D6-44E5-9215-6DA47EF883D8}";
const STREAM_VOLUME: &str = "{93014887-242D-4068-8A15-CF5E93B90FE3}";
const MM_DEVICE_ENUMERATOR: &str = "{BCDE0395-E52F-467C-8E3D-C4579291692E}";

/// The engine period: 10 ms, in 100 ns units.
const PERIOD: i64 = 100_000;
const RATE: u32 = 48_000;

fn log(what: String) {
    static SEEN: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let mut s = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !s.contains(&what) {
        eprintln!("xel-linux: wasapi: {what}");
        s.push(what);
    }
}

// ---- Objects ----

#[repr(C)]
struct Obj {
    vtbl: *const usize,
    refs: AtomicU32,
    /// The interfaces this object answers for, besides IUnknown.
    iids: &'static [&'static str],
    stream: Option<Arc<Stream>>,
}

fn new_obj(vtbl: &'static [usize], iids: &'static [&'static str], stream: Option<Arc<Stream>>) -> usize {
    Box::into_raw(Box::new(Obj { vtbl: vtbl.as_ptr(), refs: AtomicU32::new(1), iids, stream })) as usize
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
        // SAFETY: the last reference to a boxed object.
        drop(unsafe { Box::from_raw(this as *mut Obj) });
    }
    n
}

/// A singleton that is never freed.
fn singleton(cell: &'static std::sync::OnceLock<usize>, vtbl: &'static [usize], iids: &'static [&'static str]) -> usize {
    *cell.get_or_init(|| {
        let o = new_obj(vtbl, iids, None);
        obj(o).refs.store(1 << 30, Ordering::Relaxed);
        o
    })
}

fn hand(out: *mut usize, value: usize) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller's out pointer.
    unsafe { *out = value };
    S_OK
}

macro_rules! vtable {
    ($($f:expr),* $(,)?) => {{
        static V: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
        V.get_or_init(|| vec![query as usize, add_ref as usize, release as usize, $($f as usize),*]).as_slice()
    }};
}

// ---- IMMDeviceEnumerator, IMMDevice, IMMDeviceCollection, IPropertyStore ----

fn enumerator() -> usize {
    static E: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    static IIDS: [&str; 1] = [ENUMERATOR];
    singleton(&E, vtable![enum_endpoints, default_endpoint, get_device, register_notify, register_notify], &IIDS)
}

fn device() -> usize {
    static D: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    static IIDS: [&str; 1] = [DEVICE];
    singleton(&D, vtable![activate, open_property_store, get_id, get_state], &IIDS)
}

/// eRender is 0 (eAll 2); capture devices are not there.
extern "win64" fn enum_endpoints(_this: usize, flow: u32, _mask: u32, out: *mut usize) -> u32 {
    static IIDS: [&str; 1] = [COLLECTION];
    let c = new_obj(vtable![collection_count, collection_item], &IIDS, None);
    if flow != 0 && flow != 2 {
        EMPTY.lock().unwrap_or_else(|e| e.into_inner()).push(c);
    }
    hand(out, c)
}

static EMPTY: Mutex<Vec<usize>> = Mutex::new(Vec::new());

extern "win64" fn collection_count(this: usize, out: *mut u32) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    let empty = EMPTY.lock().unwrap_or_else(|e| e.into_inner()).contains(&this);
    // SAFETY: the caller's out pointer.
    unsafe { *out = u32::from(!empty) };
    S_OK
}

extern "win64" fn collection_item(this: usize, i: u32, out: *mut usize) -> u32 {
    let empty = EMPTY.lock().unwrap_or_else(|e| e.into_inner()).contains(&this);
    if i != 0 || empty {
        return E_INVALIDARG;
    }
    hand(out, device())
}

extern "win64" fn default_endpoint(_this: usize, flow: u32, _role: u32, out: *mut usize) -> u32 {
    if flow != 0 {
        if !out.is_null() {
            // SAFETY: the caller's out pointer.
            unsafe { *out = 0 };
        }
        return E_NOTFOUND;
    }
    hand(out, device())
}

extern "win64" fn get_device(_this: usize, _id: *const u16, out: *mut usize) -> u32 {
    hand(out, device())
}

extern "win64" fn register_notify(_this: usize, _client: usize) -> u32 {
    S_OK
}

extern "win64" fn activate(_this: usize, iid: *const u8, _ctx: u32, _params: usize, out: *mut usize) -> u32 {
    let want = guid_string(iid);
    if CLIENTS.contains(&want.as_str()) {
        log(format!("IMMDevice::Activate {want}"));
        static IIDS: [&str; 3] = CLIENTS;
        let s = Arc::new(Stream::default());
        return hand(
            out,
            new_obj(
                vtable![
                    initialize, buffer_size, stream_latency, current_padding, is_format_supported, mix_format,
                    device_period, start, stop, reset, set_event_handle, get_service,
                    // IAudioClient2
                    is_offload_capable, set_client_properties, buffer_size_limits,
                    // IAudioClient3
                    engine_period, current_engine_period, initialize_shared,
                ],
                &IIDS,
                Some(s),
            ),
        );
    }
    if want == super::spatial::CLIENT {
        log("IMMDevice::Activate ISpatialAudioClient".into());
        return hand(out, super::spatial::new_client());
    }
    log(format!("IMMDevice::Activate {want}: no"));
    if !out.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { *out = 0 };
    }
    E_NOINTERFACE
}

extern "win64" fn open_property_store(_this: usize, _access: u32, out: *mut usize) -> u32 {
    log("OpenPropertyStore".into());
    static IIDS: [&str; 1] = [PROPERTY_STORE];
    hand(out, new_obj(vtable![props_count, props_at, props_value, props_set, props_commit], &IIDS, None))
}

extern "win64" fn props_count(_this: usize, out: *mut u32) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller's out pointer.
    unsafe { *out = 0 };
    S_OK
}
extern "win64" fn props_at(_this: usize, _i: u32, _key: usize) -> u32 {
    E_INVALIDARG
}
/// `PKEY_Device_FriendlyName` (and the other names) get our name; every
/// other key is empty.
extern "win64" fn props_value(_this: usize, key: *const u8, out: *mut u8) -> u32 {
    log(format!("GetValue {}", guid_string(key)));
    if out.is_null() || key.is_null() {
        return E_POINTER;
    }
    let fmtid = guid_string(key);
    // SAFETY: a PROPERTYKEY (GUID, then pid) and a PROPVARIANT (24 bytes).
    unsafe {
        let pid = (key.add(16) as *const u32).read_unaligned();
        std::ptr::write_bytes(out, 0, 24);
        let names = fmtid == "{A45C254E-DF1C-4EFD-8020-67D146A850E0}" && matches!(pid, 2 | 14)
            || fmtid == "{B3F8FA53-0004-438E-9003-51A46E139BFC}" && pid == 6
            || fmtid == "{026E516E-B814-414B-83CD-856D6FEF4822}" && pid == 2;
        if names {
            let text: Vec<u16> = "Speakers (xel-linux)".encode_utf16().chain([0]).collect();
            let p = xl_nt::k32::com::CoTaskMemAlloc(text.len() * 2) as *mut u16;
            std::ptr::copy_nonoverlapping(text.as_ptr(), p, text.len());
            (out as *mut u16).write(31); // VT_LPWSTR
            (out.add(8) as *mut usize).write(p as usize);
        }
    }
    S_OK
}
extern "win64" fn props_set(_this: usize, _key: usize, _v: usize) -> u32 {
    0x8003_0005 // STG_E_ACCESSDENIED
}
extern "win64" fn props_commit(_this: usize) -> u32 {
    S_OK
}

extern "win64" fn get_id(_this: usize, out: *mut usize) -> u32 {
    let text: Vec<u16> = "{0.0.0.00000000}.{xel-linux-render}".encode_utf16().chain([0]).collect();
    let p = xl_nt::k32::com::CoTaskMemAlloc(text.len() * 2) as *mut u16;
    // SAFETY: a fresh block of that size.
    unsafe { std::ptr::copy_nonoverlapping(text.as_ptr(), p, text.len()) };
    hand(out, p as usize)
}

extern "win64" fn get_state(_this: usize, out: *mut u32) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller's out pointer. DEVICE_STATE_ACTIVE.
    unsafe { *out = 1 };
    S_OK
}

// ---- The stream ----

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Format {
    pub channels: u32,
    pub rate: u32,
    pub bits: u32,
    pub float: bool,
}

impl Format {
    fn frame(&self) -> usize {
        (self.channels * self.bits / 8) as usize
    }

    /// A `WAVEFORMATEX` (or `EXTENSIBLE`) we can play: PCM 16 or float 32.
    pub(crate) fn read(p: *const u8) -> Option<Format> {
        if p.is_null() {
            return None;
        }
        // SAFETY: the title's WAVEFORMATEX, and its extension when it says so.
        unsafe {
            let w = |o: usize| (p.add(o) as *const u16).read_unaligned() as u32;
            let d = |o: usize| (p.add(o) as *const u32).read_unaligned();
            let (tag, channels, rate, bits) = (w(0), w(2), d(4), w(14));
            let kind = if tag == 0xFFFE && w(16) >= 22 { d(24) } else { tag };
            let float = match (kind, bits) {
                (1, 16) => false,
                (3, 32) => true,
                _ => return None,
            };
            ((1..=8).contains(&channels) && (8000..=192_000).contains(&rate)).then_some(Format { channels, rate, bits, float })
        }
    }
}

#[derive(Default)]
struct State {
    format: Option<Format>,
    /// Frames in the buffer.
    size: usize,
    ring: Vec<u8>,
    read: usize,
    padding: usize,
    /// The frames the title asked for and has not released.
    pending: Option<usize>,
    staging: Vec<u8>,
    event: usize,
    event_driven: bool,
    running: bool,
    /// Frames the device has played since the start (or the last reset).
    position: u64,
    volume: f32,
    channel_volumes: Vec<f32>,
    out: Option<Arc<xl_window::AudioOut>>,
    clock: bool,
}

#[derive(Default)]
pub(crate) struct Stream {
    state: Mutex<State>,
}

impl Stream {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl State {
    /// `frames` taken from the buffer (silence where it runs out), with the
    /// volume applied.
    fn drain(&mut self, frames: usize) -> Vec<u8> {
        let f = self.format.unwrap();
        let fb = f.frame();
        let mut out = vec![0u8; frames * fb];
        let take = frames.min(self.padding);
        for i in 0..take {
            let at = (self.read + i) % self.size;
            out[i * fb..(i + 1) * fb].copy_from_slice(&self.ring[at * fb..(at + 1) * fb]);
        }
        self.read = (self.read + take) % self.size.max(1);
        self.padding -= take;
        self.position += frames as u64;
        let gains: Vec<f32> = (0..f.channels as usize).map(|c| self.volume * self.channel_volumes.get(c).copied().unwrap_or(1.0)).collect();
        if gains.iter().any(|&g| g != 1.0) {
            let n = f.channels as usize;
            if f.float {
                for (i, s) in out.chunks_exact_mut(4).enumerate() {
                    let v = f32::from_le_bytes(s.try_into().unwrap()) * gains[i % n];
                    s.copy_from_slice(&v.to_le_bytes());
                }
            } else {
                for (i, s) in out.chunks_exact_mut(2).enumerate() {
                    let v = (i16::from_le_bytes(s.try_into().unwrap()) as f32 * gains[i % n]).clamp(-32768.0, 32767.0) as i16;
                    s.copy_from_slice(&v.to_le_bytes());
                }
            }
        }
        out
    }
}

/// The engine: every period, the frames due are played and the title's
/// event set, until the stream stops or is gone.
fn run_clock(stream: Weak<Stream>) {
    let start = Instant::now();
    let mut played: u64 = 0;
    let mut tick: u64 = 0;
    loop {
        tick += 1;
        let next = start + Duration::from_nanos(tick * PERIOD as u64 * 100);
        if let Some(wait) = next.checked_duration_since(Instant::now()) {
            std::thread::sleep(wait);
        }
        let Some(s) = stream.upgrade() else { return };
        let (event, data, out) = {
            let mut st = s.lock();
            if !st.running {
                st.clock = false;
                return;
            }
            let rate = st.format.map_or(RATE, |f| f.rate) as u64;
            let due = (start.elapsed().as_nanos() as u64 * rate / 1_000_000_000).saturating_sub(played);
            played += due;
            let data = st.drain(due as usize);
            (if st.event_driven { st.event } else { 0 }, data, st.out.clone())
        };
        if let Some(o) = out {
            o.put(&data, 100);
        }
        if event != 0 {
            xl_nt::k32::sync::SetEvent(event);
        }
    }
}

// ---- IAudioClient ----

fn init(this: usize, flags: u32, duration: i64, format: *const u8) -> u32 {
    let Some(f) = Format::read(format) else {
        log("Initialize: a format we do not play".into());
        return UNSUPPORTED_FORMAT;
    };
    let s = stream(this);
    let mut st = s.lock();
    if st.format.is_some() {
        return ALREADY_INITIALIZED;
    }
    let frames = |hns: i64| (hns.max(0) as u64 * f.rate as u64 / 10_000_000) as usize;
    st.size = frames(duration).max(frames(2 * PERIOD));
    st.ring = vec![0; st.size * f.frame()];
    st.format = Some(f);
    st.event_driven = flags & 0x0004_0000 != 0;
    st.volume = 1.0;
    st.channel_volumes = vec![1.0; f.channels as usize];
    st.out = xl_window::AudioOut::open(f.rate, f.channels, f.float).map(Arc::new);
    log(format!("stream {} ch {} Hz {}, {} frames{}", f.channels, f.rate, if f.float { "float" } else { "s16" }, st.size, if st.out.is_none() { " (silent: no audio device)" } else { "" }));
    S_OK
}

extern "win64" fn initialize(this: usize, mode: u32, flags: u32, duration: i64, _period: i64, format: *const u8, _session: usize) -> u32 {
    log(format!("Initialize mode {mode} flags {flags:#x} duration {duration}"));
    if mode != 0 {
        log("exclusive mode asked: refused".into());
        return 0x8889_000E; // AUDCLNT_E_EXCLUSIVE_MODE_NOT_ALLOWED
    }
    init(this, flags, duration, format)
}

extern "win64" fn initialize_shared(this: usize, flags: u32, period: u32, format: *const u8, _session: usize) -> u32 {
    log(format!("InitializeSharedAudioStream {flags:#x} {period}"));
    let f = Format::read(format).map_or(RATE, |f| f.rate);
    init(this, flags, period as i64 * 10_000_000 / f as i64 * 2, format)
}

fn with<T>(this: usize, out: *mut T, f: impl FnOnce(&State) -> T) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    let st = stream(this).lock();
    if st.format.is_none() {
        return NOT_INITIALIZED;
    }
    // SAFETY: the caller's out pointer.
    unsafe { out.write(f(&st)) };
    S_OK
}

extern "win64" fn buffer_size(this: usize, out: *mut u32) -> u32 {
    with(this, out, |st| st.size as u32)
}
extern "win64" fn stream_latency(this: usize, out: *mut i64) -> u32 {
    with(this, out, |_| PERIOD)
}
extern "win64" fn current_padding(this: usize, out: *mut u32) -> u32 {
    with(this, out, |st| st.padding as u32)
}

extern "win64" fn is_format_supported(_this: usize, mode: u32, format: *const u8, closest: *mut usize) -> u32 {
    log(format!("IsFormatSupported {mode} {:?}", Format::read(format)));
    if !closest.is_null() {
        // SAFETY: the caller's out pointer.
        unsafe { *closest = 0 };
    }
    if format.is_null() {
        return E_POINTER;
    }
    if Format::read(format).is_some() {
        S_OK
    } else if mode == 0 && !closest.is_null() {
        // SAFETY: as above.
        unsafe { *closest = new_mix_format() };
        S_FALSE
    } else {
        UNSUPPORTED_FORMAT
    }
}

/// `XEL_AUDIO_CHANNELS` (default 2) float channels at 48 kHz.
fn new_mix_format() -> usize {
    let channels: u16 = std::env::var("XEL_AUDIO_CHANNELS").ok().and_then(|v| v.parse().ok()).filter(|c| (1..=8).contains(c)).unwrap_or(2);
    let mask: u32 = match channels {
        1 => 0x4,
        2 => 0x3,
        4 => 0x33,
        6 => 0x3F,
        8 => 0x63F,
        _ => 0,
    };
    let p = xl_nt::k32::com::CoTaskMemAlloc(40) as *mut u8;
    // SAFETY: a fresh 40-byte WAVEFORMATEXTENSIBLE.
    unsafe {
        let w = |o: usize, v: u16| (p.add(o) as *mut u16).write_unaligned(v);
        let d = |o: usize, v: u32| (p.add(o) as *mut u32).write_unaligned(v);
        w(0, 0xFFFE);
        w(2, channels);
        d(4, RATE);
        d(8, RATE * 4 * channels as u32);
        w(12, 4 * channels);
        w(14, 32);
        w(16, 22);
        w(18, 32);
        d(20, mask);
        // KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
        let sub = [3u8, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71];
        std::ptr::copy_nonoverlapping(sub.as_ptr(), p.add(24), 16);
    }
    p as usize
}

extern "win64" fn mix_format(_this: usize, out: *mut usize) -> u32 {
    log("GetMixFormat".into());
    hand(out, new_mix_format())
}

extern "win64" fn device_period(_this: usize, default: *mut i64, min: *mut i64) -> u32 {
    log("GetDevicePeriod".into());
    // SAFETY: the caller's optional out pointers.
    unsafe {
        if let Some(d) = default.as_mut() {
            *d = PERIOD;
        }
        if let Some(m) = min.as_mut() {
            *m = 30_000;
        }
    }
    S_OK
}

extern "win64" fn start(this: usize) -> u32 {
    let s = stream(this);
    let mut st = s.lock();
    if st.format.is_none() {
        return NOT_INITIALIZED;
    }
    if st.running {
        return NOT_STOPPED;
    }
    if st.event_driven && st.event == 0 {
        return EVENTHANDLE_NOT_SET;
    }
    st.running = true;
    if !st.clock {
        st.clock = true;
        let w = Arc::downgrade(s);
        std::thread::Builder::new().name("xel-wasapi".into()).spawn(move || run_clock(w)).ok();
    }
    S_OK
}

extern "win64" fn stop(this: usize) -> u32 {
    let mut st = stream(this).lock();
    if st.format.is_none() {
        return NOT_INITIALIZED;
    }
    if !st.running {
        return S_FALSE;
    }
    st.running = false;
    S_OK
}

extern "win64" fn reset(this: usize) -> u32 {
    let mut st = stream(this).lock();
    if st.format.is_none() {
        return NOT_INITIALIZED;
    }
    if st.running {
        return NOT_STOPPED;
    }
    st.padding = 0;
    st.read = 0;
    st.position = 0;
    S_OK
}

extern "win64" fn set_event_handle(this: usize, event: usize) -> u32 {
    let mut st = stream(this).lock();
    if st.format.is_none() {
        return NOT_INITIALIZED;
    }
    if !st.event_driven {
        return 0x8889_0013; // AUDCLNT_E_EVENTHANDLE_NOT_EXPECTED
    }
    st.event = event;
    S_OK
}

extern "win64" fn get_service(this: usize, iid: *const u8, out: *mut usize) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller's out pointer.
    unsafe { *out = 0 };
    let s = stream(this).clone();
    if s.lock().format.is_none() {
        return NOT_INITIALIZED;
    }
    let want = guid_string(iid);
    let o = match want.as_str() {
        RENDER_CLIENT => {
            static IIDS: [&str; 1] = [RENDER_CLIENT];
            new_obj(vtable![get_buffer, release_buffer], &IIDS, Some(s))
        }
        CLOCK => {
            static IIDS: [&str; 1] = [CLOCK];
            new_obj(vtable![clock_frequency, clock_position, clock_characteristics], &IIDS, Some(s))
        }
        SIMPLE_VOLUME => {
            static IIDS: [&str; 1] = [SIMPLE_VOLUME];
            new_obj(vtable![set_master, get_master, set_mute, get_mute], &IIDS, Some(s))
        }
        STREAM_VOLUME => {
            static IIDS: [&str; 1] = [STREAM_VOLUME];
            new_obj(vtable![channel_count, set_channel, get_channel, set_all, get_all], &IIDS, Some(s))
        }
        _ => {
            log(format!("GetService {want}: no"));
            return E_NOINTERFACE;
        }
    };
    hand(out, o)
}

extern "win64" fn is_offload_capable(_this: usize, _category: u32, out: *mut u32) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller's out pointer.
    unsafe { *out = 0 };
    S_OK
}
extern "win64" fn set_client_properties(_this: usize, _props: usize) -> u32 {
    log("SetClientProperties".into());
    S_OK
}
extern "win64" fn buffer_size_limits(_this: usize, _f: usize, _event: u32, min: *mut i64, max: *mut i64) -> u32 {
    // SAFETY: the caller's optional out pointers.
    unsafe {
        if let Some(m) = min.as_mut() {
            *m = 30_000;
        }
        if let Some(m) = max.as_mut() {
            *m = 20_000_000;
        }
    }
    S_OK
}
extern "win64" fn engine_period(_this: usize, format: *const u8, default: *mut u32, fundamental: *mut u32, min: *mut u32, max: *mut u32) -> u32 {
    log("GetSharedModeEnginePeriod".into());
    let rate = Format::read(format).map_or(RATE, |f| f.rate);
    let p = rate / 100;
    // SAFETY: the caller's optional out pointers.
    unsafe {
        for (o, v) in [(default, p), (fundamental, p), (min, p), (max, p)] {
            if let Some(o) = o.as_mut() {
                *o = v;
            }
        }
    }
    S_OK
}
extern "win64" fn current_engine_period(_this: usize, format: *mut usize, period: *mut u32) -> u32 {
    // SAFETY: the caller's optional out pointers.
    unsafe {
        if let Some(f) = format.as_mut() {
            *f = new_mix_format();
        }
        if let Some(p) = period.as_mut() {
            *p = RATE / 100;
        }
    }
    S_OK
}

// ---- IAudioRenderClient ----

extern "win64" fn get_buffer(this: usize, frames: u32, out: *mut *mut u8) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    let mut st = stream(this).lock();
    // SAFETY: the caller's out pointer.
    unsafe { *out = std::ptr::null_mut() };
    if st.pending.is_some() {
        return OUT_OF_ORDER;
    }
    let frames = frames as usize;
    if frames > st.size - st.padding {
        return BUFFER_TOO_LARGE;
    }
    let fb = st.format.unwrap().frame();
    if st.staging.len() < frames * fb {
        let size = st.size;
        st.staging.resize(size * fb, 0);
    }
    st.pending = Some(frames);
    // SAFETY: as above; the staging buffer stays until it is released.
    unsafe { *out = st.staging.as_mut_ptr() };
    S_OK
}

extern "win64" fn release_buffer(this: usize, frames: u32, flags: u32) -> u32 {
    let mut st = stream(this).lock();
    let Some(asked) = st.pending.take() else {
        return if frames == 0 { S_OK } else { OUT_OF_ORDER };
    };
    let frames = frames as usize;
    if frames > asked {
        return INVALID_SIZE;
    }
    let fb = st.format.unwrap().frame();
    let silent = flags & 2 != 0;
    let write = (st.read + st.padding) % st.size;
    let st = &mut *st;
    for i in 0..frames {
        let at = (write + i) % st.size;
        let dst = &mut st.ring[at * fb..(at + 1) * fb];
        if silent {
            dst.fill(0);
        } else {
            dst.copy_from_slice(&st.staging[i * fb..(i + 1) * fb]);
        }
    }
    st.padding += frames;
    S_OK
}

// ---- IAudioClock ----

extern "win64" fn clock_frequency(this: usize, out: *mut u64) -> u32 {
    with(this, out, |st| st.format.unwrap().rate as u64)
}
extern "win64" fn clock_position(this: usize, pos: *mut u64, qpc: *mut u64) -> u32 {
    if !qpc.is_null() {
        // SAFETY: the caller's out pointer; 100 ns units.
        unsafe { *qpc = xl_nt::k32::time::qpc() };
    }
    with(this, pos, |st| st.position)
}
extern "win64" fn clock_characteristics(_this: usize, out: *mut u32) -> u32 {
    if out.is_null() {
        return E_POINTER;
    }
    // SAFETY: the caller's out pointer.
    unsafe { *out = 0 };
    S_OK
}

// ---- Volumes ----

extern "win64" fn set_master(this: usize, v: f32, _ctx: usize) -> u32 {
    if !(0.0..=1.0).contains(&v) {
        return E_INVALIDARG;
    }
    stream(this).lock().volume = v;
    S_OK
}
extern "win64" fn get_master(this: usize, out: *mut f32) -> u32 {
    with(this, out, |st| st.volume)
}
extern "win64" fn set_mute(this: usize, mute: u32, _ctx: usize) -> u32 {
    stream(this).lock().volume = if mute != 0 { 0.0 } else { 1.0 };
    S_OK
}
extern "win64" fn get_mute(this: usize, out: *mut u32) -> u32 {
    with(this, out, |st| u32::from(st.volume == 0.0))
}
extern "win64" fn channel_count(this: usize, out: *mut u32) -> u32 {
    with(this, out, |st| st.channel_volumes.len() as u32)
}
extern "win64" fn set_channel(this: usize, i: u32, v: f32) -> u32 {
    let mut st = stream(this).lock();
    match st.channel_volumes.get_mut(i as usize) {
        Some(c) if (0.0..=1.0).contains(&v) => {
            *c = v;
            S_OK
        }
        _ => E_INVALIDARG,
    }
}
extern "win64" fn get_channel(this: usize, i: u32, out: *mut f32) -> u32 {
    let st = stream(this).lock();
    match (st.channel_volumes.get(i as usize), out.is_null()) {
        (_, true) => E_POINTER,
        (Some(&v), false) => {
            // SAFETY: the caller's out pointer.
            unsafe { *out = v };
            S_OK
        }
        _ => E_INVALIDARG,
    }
}
extern "win64" fn set_all(this: usize, n: u32, v: *const f32) -> u32 {
    let mut st = stream(this).lock();
    if v.is_null() || n as usize != st.channel_volumes.len() {
        return E_INVALIDARG;
    }
    // SAFETY: the caller's `n` volumes.
    st.channel_volumes.copy_from_slice(unsafe { std::slice::from_raw_parts(v, n as usize) });
    S_OK
}
extern "win64" fn get_all(this: usize, n: u32, v: *mut f32) -> u32 {
    let st = stream(this).lock();
    if v.is_null() || n as usize != st.channel_volumes.len() {
        return E_INVALIDARG;
    }
    // SAFETY: room for `n` volumes.
    unsafe { std::ptr::copy_nonoverlapping(st.channel_volumes.as_ptr(), v, n as usize) };
    S_OK
}

// ---- Registration ----

fn create_enumerator(iid: *const u8, out: *mut usize) -> u32 {
    query(enumerator(), iid, out)
}

pub(crate) fn register() {
    register_class(MM_DEVICE_ENUMERATOR, create_enumerator);
    let _ = WRONG_ENDPOINT_TYPE;
}

#[cfg(test)]
mod tests {
    use super::*;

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

    unsafe fn call<F: Copy>(o: usize, slot: usize) -> F {
        // SAFETY: the test's object.
        unsafe { std::mem::transmute_copy(&*(*(o as *const *const usize)).add(slot)) }
    }

    #[test]
    fn a_title_plays_through_the_default_device() {
        // SAFETY: test-only; no audio device needed.
        unsafe { std::env::set_var("XEL_NO_AUDIO", "1") };
        let mut e = 0usize;
        assert_eq!(create_enumerator(iid(ENUMERATOR).as_ptr(), &mut e), S_OK);
        let mut dev = 0usize;
        let f: extern "win64" fn(usize, u32, u32, *mut usize) -> u32 = unsafe { call(e, 4) };
        assert_eq!(f(e, 0, 0, &mut dev), S_OK);
        assert_eq!(f(e, 1, 0, &mut dev.clone()), E_NOTFOUND);
        let mut client = 0usize;
        let f: extern "win64" fn(usize, *const u8, u32, usize, *mut usize) -> u32 = unsafe { call(dev, 3) };
        assert_eq!(f(dev, iid(CLIENTS[0]).as_ptr(), 0, 0, &mut client), S_OK);
        let mut fmt = 0usize;
        assert_eq!(mix_format(client, &mut fmt), S_OK);
        assert_eq!(Format::read(fmt as *const u8), Some(Format { channels: 2, rate: 48_000, bits: 32, float: true }));
        assert_eq!(initialize(client, 0, 0x0004_0000, 0, 0, fmt as *const u8, 0), S_OK);
        assert_eq!(initialize(client, 0, 0, 0, 0, fmt as *const u8, 0), ALREADY_INITIALIZED);
        let mut size = 0u32;
        assert_eq!(buffer_size(client, &mut size), S_OK);
        assert_eq!(size, 960);
        assert_eq!(start(client), EVENTHANDLE_NOT_SET);
        let ev = xl_nt::k32::sync::CreateEventW(0, 0, 0, 0);
        assert_eq!(set_event_handle(client, ev), S_OK);
        let mut render = 0usize;
        assert_eq!(get_service(client, iid(RENDER_CLIENT).as_ptr(), &mut render), S_OK);
        let mut p = std::ptr::null_mut();
        assert_eq!(get_buffer(render, 961, &mut p), BUFFER_TOO_LARGE);
        assert_eq!(get_buffer(render, 960, &mut p), S_OK);
        assert_eq!(release_buffer(render, 960, 2), S_OK);
        let mut pad = 0u32;
        assert_eq!(current_padding(client, &mut pad), S_OK);
        assert_eq!(pad, 960);
        assert_eq!(start(client), S_OK);
        assert_eq!(xl_nt::k32::sync::WaitForSingleObject(ev, 2000), 0, "the engine signals each period");
        std::thread::sleep(Duration::from_millis(40));
        assert_eq!(current_padding(client, &mut pad), S_OK);
        assert!(pad < 960, "the buffer drains in real time ({pad})");
        let mut clock = 0usize;
        assert_eq!(get_service(client, iid(CLOCK).as_ptr(), &mut clock), S_OK);
        let mut pos = 0u64;
        assert_eq!(clock_position(clock, &mut pos, std::ptr::null_mut()), S_OK);
        assert!(pos > 0);
        assert_eq!(stop(client), S_OK);
        assert_eq!(reset(client), S_OK);
        release(render);
        release(clock);
        release(client);
    }
}
