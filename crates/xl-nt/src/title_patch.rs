//! Places in the title's code changed once it is loaded, as VIctoria's
//! loader does (`victory-loader/src/resolution.rs`): each compared byte for
//! byte first and left alone, said so, if it differs (another build).
//!
//! **Output size** (chosen by `xl_gpu::output` from `XEL_RESOLUTION`, or
//! `XEL_OUTPUT=<w>x<h>`, one of the title's own modes; 2560x1440 without
//! either, as VIctoria; `native` for none; [`set_output`]). The title takes
//! its output size from its settings (3840x2160 as a Series X wrote them),
//! not from the display mode it is told, and renders at 2/3 of it: at 4K
//! it drew 2.25 times the pixels of VIctoria's 1440p runs. At
//! +0x224352b the settings' size handed to the screen size setter becomes
//! the size asked for, written into the settings too (+0x204/+0x208) so
//! everything reading them after sees it; at +0x247af25 the back buffer
//! pool's "less than 2 MB left over" check (an `int3`, sized for 4K) is
//! jumped over. The interface is still laid out for 3840x2160 (larger on
//! screen at a smaller output).
//!
//! **Descriptor writers** (`XEL_DESC_MARKS=0` leaves them alone): the
//! title's code that writes records into its shader-visible view heap is
//! made to mark the slots it wrote ([`crate::marks`]), as VIctoria's
//! renderer port #2 does (`victory-loader/src/descriptor_sites.rs`): six
//! record stores of its table fillers (+0x4d9efd0 graphics, +0x4eec8e0
//! compute: `and r, 7FE0h ; vmovups ymm0, [record] ; vmovups [table + r],
//! ymm0`), its 128-byte table copy (+0x4d9f200) and two calls of its own
//! `memcpy` in the frame allocator's copiers. Each store becomes a jump to
//! code of ours near the image that does the store, marks the slot and its
//! chunk if it is in the heap, and jumps back (the flags are clobbered: a
//! `movzx` and a `cmp` follow at every site, checked as part of the bytes;
//! every register is put back).

/// Sizes the title has a display mode for (its own list).
const MODES: [(u32, u32); 5] = [(1280, 720), (1664, 936), (1920, 1080), (2560, 1440), (3840, 2160)];

/// The screen size setter, the screen height it keeps, and what is called
/// when the height changed.
const SET_SCREEN_SIZE: usize = 0x2478130;
const SCREEN_HEIGHT: usize = 0xa9438d0;
const HEIGHT_CHANGED: usize = 0xd8c3a0;

struct Site {
    at: usize,
    what: &'static str,
    bytes: &'static [u8],
}

/// +0x22434a0 from +0x224352b to +0x2243568: the settings' size handed to
/// the screen size.
const OUTPUT: Site = Site {
    at: 0x224352b,
    what: "settings' output size applied",
    bytes: &[
        0x8b, 0x0d, 0x9b, 0x03, 0x70, 0x08, // mov ecx, [+0xa9438cc]
        0x8b, 0x86, 0x04, 0x02, 0x00, 0x00, // mov eax, [rsi+204h]
        0x39, 0xc1, 0x75, 0x0d, // cmp ecx, eax ; jne
        0x8b, 0x96, 0x08, 0x02, 0x00, 0x00, // mov edx, [rsi+208h]
        0xe8, 0xea, 0x4b, 0x23, 0x00, 0xeb, 0x20, // call +0x2478130 ; jmp +0x2243568
        0x8b, 0xbe, 0x08, 0x02, 0x00, 0x00, // mov edi, [rsi+208h]
        0x8b, 0x2d, 0x7c, 0x03, 0x70, 0x08, // mov ebp, [+0xa9438d0]
        0x89, 0xc1, 0x89, 0xfa, // mov ecx, eax ; mov edx, edi
        0xe8, 0xd3, 0x4b, 0x23, 0x00, // call +0x2478130
        0x39, 0xfd, 0x74, 0x07, 0xb1, 0x01, // cmp ebp, edi ; je ; mov cl, 1
        0xe8, 0x38, 0x8e, 0xb4, 0xfe, // call +0xd8c3a0
    ],
};

/// After the back buffers are made in their pool: `int3` unless less than
/// 2 MB of it is left over (sized for 3840x2160).
const POOL_CHECK: Site = Site {
    at: 0x247af25,
    what: "back buffer pool's left-over check",
    bytes: &[0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0x76, 0x01, 0xcc], // cmp rax, 1FFFFFh ; jbe +1 ; int3
};

/// The output size chosen before the title loads ([`set_output`]):
/// unset, `XEL_OUTPUT` is read here.
static CHOSEN_OUTPUT: std::sync::OnceLock<Option<(u32, u32)>> = std::sync::OnceLock::new();

/// The output size the title is to have (`None`: its own), chosen above
/// this crate (`xl_gpu::output`, which knows the console); call before the
/// title loads. A second call is ignored.
pub fn set_output(size: Option<(u32, u32)>) {
    let _ = CHOSEN_OUTPUT.set(size);
}

/// The size asked for, `None` for the title's own: [`set_output`]'s, else
/// `XEL_OUTPUT`'s.
fn asked_output() -> Option<(u32, u32)> {
    if let Some(&chosen) = CHOSEN_OUTPUT.get() {
        return chosen;
    }
    let spec = std::env::var("XEL_OUTPUT").unwrap_or_else(|_| "2560x1440".into());
    if spec.trim() == "native" {
        return None;
    }
    let size = parse_output(&spec);
    if size.is_none() {
        eprintln!("xel-linux: XEL_OUTPUT={spec}: expected one of the title's modes: 1280x720, 1664x936, 1920x1080, 2560x1440, 3840x2160, or native");
    }
    size
}

fn parse_output(spec: &str) -> Option<(u32, u32)> {
    let (w, h) = spec.trim().split_once(['x', 'X'])?;
    let size = (w.trim().parse().ok()?, h.trim().parse().ok()?);
    MODES.contains(&size).then_some(size)
}

fn rel(to: usize, next: usize) -> [u8; 4] {
    ((to as i64 - next as i64) as i32).to_le_bytes()
}

/// What goes at [`OUTPUT`] for `width` x `height` (the same length).
fn output_code(width: u32, height: u32) -> Vec<u8> {
    let at = OUTPUT.at;
    let mut c = Vec::with_capacity(OUTPUT.bytes.len());
    c.push(0xb8); // mov eax, width
    c.extend(width.to_le_bytes());
    c.extend([0x89, 0x86, 0x04, 0x02, 0x00, 0x00]); // mov [rsi+204h], eax
    c.push(0xbf); // mov edi, height
    c.extend(height.to_le_bytes());
    c.extend([0x89, 0xbe, 0x08, 0x02, 0x00, 0x00]); // mov [rsi+208h], edi
    c.extend([0x8b, 0x2d]); // mov ebp, [screen height]
    c.extend(rel(SCREEN_HEIGHT, at + c.len() + 4));
    c.extend([0x89, 0xc1, 0x89, 0xfa]); // mov ecx, eax ; mov edx, edi
    c.push(0xe8); // call the setter
    c.extend(rel(SET_SCREEN_SIZE, at + c.len() + 4));
    let end = OUTPUT.bytes.len();
    c.extend([0x39, 0xfd, 0x74, (end - (c.len() + 4)) as u8]); // cmp ebp, edi ; je end
    c.extend([0xb1, 0x01, 0xe8]); // mov cl, 1 ; call
    c.extend(rel(HEIGHT_CHANGED, at + c.len() + 4));
    c.extend([0xeb, (end - (c.len() + 2)) as u8]); // jmp end
    c.resize(end, 0xcc);
    c
}

/// What goes at [`POOL_CHECK`]: `jmp +1` in place of `jbe +1`.
fn pool_check_code() -> Vec<u8> {
    let mut c = POOL_CHECK.bytes[..8].to_vec();
    c[6] = 0xeb;
    c
}

/// A store of the title's to hook: the window's offset in the image, the
/// store's offset in the window and its length, and the window's bytes.
#[derive(Clone, Copy)]
struct Store {
    window: usize,
    store: usize,
    len: usize,
    bytes: &'static [u8],
}

/// The six record stores of the table fillers (the tested title
/// build, image offsets; VIctoria's).
const STORES: [Store; 6] = [
    // +0x4d9efd0, loop 1: [rcx+rsi]
    Store {
        window: 0x4d9f04f,
        store: 10,
        len: 5,
        bytes: &[0x81, 0xe1, 0xe0, 0x7f, 0x00, 0x00, 0xc5, 0xfc, 0x10, 0x00, 0xc5, 0xfc, 0x11, 0x04, 0x31, 0x0f, 0xb6, 0x47, 0x0b, 0x39, 0xc5],
    },
    // loop 2: [rcx+rsi]
    Store {
        window: 0x4d9f10d,
        store: 10,
        len: 5,
        bytes: &[0x81, 0xe1, 0xe0, 0x7f, 0x00, 0x00, 0xc5, 0xfc, 0x10, 0x00, 0xc5, 0xfc, 0x11, 0x04, 0x31, 0x0f, 0xb6, 0x47, 0x0f, 0x41, 0x39, 0xc5],
    },
    // loop 3: [r9+rsi]
    Store {
        window: 0x4d9f19c,
        store: 12,
        len: 6,
        bytes: &[0x41, 0x81, 0xe1, 0xe0, 0x7f, 0x00, 0x00, 0xc4, 0xc1, 0x7c, 0x10, 0x02, 0xc4, 0xc1, 0x7c, 0x11, 0x04, 0x31, 0x44, 0x0f, 0xb6, 0x4f, 0x0d, 0x44, 0x39, 0xc8],
    },
    // +0x4eec8e0, loop 1: [r9+r8]
    Store {
        window: 0x4eec95d,
        store: 11,
        len: 6,
        bytes: &[0x41, 0x81, 0xe1, 0xe0, 0x7f, 0x00, 0x00, 0xc5, 0xfc, 0x10, 0x00, 0xc4, 0x81, 0x7c, 0x11, 0x04, 0x01, 0x0f, 0xb6, 0x42, 0x0b, 0x39, 0xc5],
    },
    // loop 2: [rdi+r8]
    Store {
        window: 0x4eeca08,
        store: 10,
        len: 6,
        bytes: &[0x81, 0xe7, 0xe0, 0x7f, 0x00, 0x00, 0xc5, 0xfc, 0x10, 0x06, 0xc4, 0xa1, 0x7c, 0x11, 0x04, 0x07, 0x0f, 0xb6, 0x72, 0x0d, 0x39, 0xf0],
    },
    // loop 3: [r10+r8]
    Store {
        window: 0x4eeca82,
        store: 11,
        len: 6,
        bytes: &[0x41, 0x81, 0xe2, 0xe0, 0x7f, 0x00, 0x00, 0xc5, 0xfc, 0x10, 0x00, 0xc4, 0x81, 0x7c, 0x11, 0x04, 0x02, 0x0f, 0xb6, 0x42, 0x0f, 0x41, 0x39, 0xc6],
    },
];

/// The 128-byte table copy of +0x4d9f200: its four stores, then `mov rcx,
/// r15 ; mov rdx, rsi ; mov r8, rbx ; xor r9d, r9d` (which sets the flags
/// before any use); its last two stores (9 bytes) become a jump. Not the
/// `mov rcx, r15` after them: the `memcpy` path for other sizes jumps back
/// to it (VIctoria's run pop-3 ran into a jump's last byte there).
const COPY_128: Store = Store {
    window: 0x4d9_f25f,
    store: 10,
    len: 9,
    bytes: &[
        0xc5, 0xfc, 0x11, 0x5b, 0x60, 0xc5, 0xfc, 0x11, 0x53, 0x40, 0xc5, 0xfc, 0x11, 0x4b, 0x20, 0xc5, 0xfc, 0x11, 0x03, 0x4c, 0x89, 0xf9, 0x48, 0x89,
        0xf2, 0x49, 0x89, 0xd8, 0x45, 0x31, 0xc9,
    ],
};

/// The title's own `memcpy` (image offset).
const TITLE_MEMCPY: usize = 0x5f4_0560;

/// A call of the title's `memcpy`: the window's offset, the `call rel32`'s
/// offset in it, the bytes (the call's own five included).
struct CallSite {
    window: usize,
    call: usize,
    bytes: &'static [u8],
}

/// The frame allocator's two table copiers' calls of its `memcpy`.
const COPY_CALLS: [CallSite; 2] = [
    // +0x4d9f200, tables of another size: mov rcx, rbx ; mov rdx, r12 ; mov r8, r14 ; call memcpy
    CallSite { window: 0x4d9_f37d, call: 9, bytes: &[0x48, 0x89, 0xd9, 0x4c, 0x89, 0xe2, 0x4d, 0x89, 0xf0, 0xe8, 0xd5, 0x11, 0x1a, 0x01] },
    // +0x4d9f540: mov rcx, rax ; mov rdx, r15 ; mov r8, rbx ; mov r14, rax ; call memcpy
    CallSite { window: 0x4d9_f540, call: 12, bytes: &[0x48, 0x89, 0xc1, 0x4c, 0x89, 0xfa, 0x49, 0x89, 0xd8, 0x49, 0x89, 0xc6, 0xe8, 0x0f, 0x10, 0x1a, 0x01] },
];

/// `jmp rel32` at `at` to `to`, if in reach.
fn jump(at: usize, to: usize) -> Option<[u8; 5]> {
    let rel = i32::try_from(to as i64 - (at as i64 + 5)).ok()?;
    let [a, b, c, d] = rel.to_le_bytes();
    Some([0xe9, a, b, c, d])
}

/// Bytes of the memory for our code near the image.
const STUBS_LEN: usize = 64 << 10;

/// Memory for code within reach of a `jmp rel32` at `at` (read, write,
/// execute; never placed over anything: `um` steps around it).
fn near(at: usize) -> Option<usize> {
    let at = at & !0xffff;
    (0x10_0000..0x7000_0000usize).step_by(0x10_0000).flat_map(|d| [at.checked_sub(d), at.checked_add(d)]).flatten().find_map(|place| {
        // SAFETY: a new mapping at a free place or none.
        let got = unsafe {
            libc::mmap(
                place as *mut _,
                STUBS_LEN,
                libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                -1,
                0,
            )
        };
        (got != libc::MAP_FAILED && got as usize == place).then_some(place)
    })
}

/// `lea rax, [base+index]` for a `vmovups [base+index], ymm0` (VEX, ModRM
/// 04h with a SIB byte, no displacement, not the stack): `None` for
/// another form.
fn lea_of(store: &[u8]) -> Option<[u8; 4]> {
    let (x, b, op_at) = match *store.first()? {
        0xc5 => (false, false, 2),
        0xc4 => {
            let p = *store.get(1)?;
            if p & 0x1f != 1 {
                return None;
            }
            (p & 0x40 == 0, p & 0x20 == 0, 3)
        }
        _ => return None,
    };
    let (op, modrm, sib) = (*store.get(op_at)?, *store.get(op_at + 1)?, *store.get(op_at + 2)?);
    if op != 0x11 || modrm != 0x04 || store.len() != op_at + 3 {
        return None;
    }
    if sib & 7 == 5 || (sib & 7 == 4 && !b) || (sib >> 3 & 7 == 4 && !x) {
        return None;
    }
    Some([0x48 | u8::from(x) << 1 | u8::from(b), 0x8d, 0x04, sib])
}

/// The code at `to` for the store `store` at `at`: the store, the marks,
/// back to `at + store.len()`.
fn store_stub(store: &[u8], at: usize, to: usize, marks: usize) -> Option<Vec<u8>> {
    let lea = lea_of(store)?;
    let mut out = store.to_vec();
    out.push(0x50); // push rax
    out.extend(lea); // lea rax, [base+index]
    out.extend([0x52, 0x51]); // push rdx ; push rcx
    out.extend([0x48, 0xba]); // mov rdx, marks
    out.extend((marks as u64).to_le_bytes());
    out.extend([0x48, 0x2b, 0x02]); // sub rax, [rdx]
    out.extend([0x48, 0x3b, 0x42, 0x08]); // cmp rax, [rdx+8]
    out.extend([0x73, 0x18]); // jae past the marks
    out.extend([0x48, 0xc1, 0xe8, 0x05]); // shr rax, 5: the slot
    out.extend([0x48, 0x8b, 0x4a, 0x10]); // mov rcx, [rdx+16]
    out.extend([0xc6, 0x04, 0x01, 0x01]); // mov byte [rcx+rax], 1
    out.extend([0x48, 0xc1, 0xe8, 0x07]); // shr rax, 7: the chunk
    out.extend([0x48, 0x8b, 0x4a, 0x18]); // mov rcx, [rdx+24]
    out.extend([0xc6, 0x04, 0x01, 0x01]); // mov byte [rcx+rax], 1
    out.extend([0x59, 0x5a, 0x58]); // pop rcx ; pop rdx ; pop rax
    out.extend(jump(to + out.len(), at + store.len())?);
    Some(out)
}

/// The code at `to` for [`COPY_128`] at `at` (its `len` bytes replaced):
/// the last two stores, the four slots of `[rbx..rbx+128)` marked if they
/// lie in the heap, back.
fn copy_128_stub(at: usize, to: usize, marks: usize, len: usize) -> Option<Vec<u8>> {
    let mut out = vec![0xc5, 0xfc, 0x11, 0x4b, 0x20]; // vmovups [rbx+20h], ymm1
    out.extend([0xc5, 0xfc, 0x11, 0x03]); // vmovups [rbx], ymm0
    out.extend([0x50, 0x52, 0x51]); // push rax ; push rdx ; push rcx
    out.extend([0x48, 0x89, 0xd8]); // mov rax, rbx
    out.extend([0x48, 0xba]); // mov rdx, marks
    out.extend((marks as u64).to_le_bytes());
    out.extend([0x48, 0x2b, 0x02]); // sub rax, [rdx]
    out.extend([0x48, 0x3b, 0x42, 0x08]); // cmp rax, [rdx+8]
    let skip_a = out.len();
    out.extend([0x73, 0x00]); // jae past the marks
    out.extend([0x48, 0x8d, 0x88, 0x80, 0x00, 0x00, 0x00]); // lea rcx, [rax+80h]
    out.extend([0x48, 0x3b, 0x4a, 0x08]); // cmp rcx, [rdx+8]
    let skip_b = out.len();
    out.extend([0x77, 0x00]); // ja past the marks
    out.extend([0x48, 0xc1, 0xe8, 0x05]); // shr rax, 5: the first slot
    out.extend([0x48, 0x8b, 0x4a, 0x10]); // mov rcx, [rdx+16]
    out.extend([0xc7, 0x04, 0x01, 0x01, 0x01, 0x01, 0x01]); // mov dword [rcx+rax], 01010101h: four slots
    out.extend([0x48, 0x8b, 0x4a, 0x18]); // mov rcx, [rdx+24]
    out.extend([0x48, 0x89, 0xc2]); // mov rdx, rax
    out.extend([0x48, 0xc1, 0xea, 0x07]); // shr rdx, 7: the first slot's chunk
    out.extend([0xc6, 0x04, 0x11, 0x01]); // mov byte [rcx+rdx], 1
    out.extend([0x48, 0x83, 0xc0, 0x03]); // add rax, 3
    out.extend([0x48, 0xc1, 0xe8, 0x07]); // shr rax, 7: the last slot's chunk
    out.extend([0xc6, 0x04, 0x01, 0x01]); // mov byte [rcx+rax], 1
    let past = out.len();
    out[skip_a + 1] = u8::try_from(past - (skip_a + 2)).ok()?;
    out[skip_b + 1] = u8::try_from(past - (skip_b + 2)).ok()?;
    out.extend([0x59, 0x5a, 0x58]); // pop rcx ; pop rdx ; pop rax
    out.extend(jump(to + out.len(), at + len)?);
    Some(out)
}

/// Copies `bytes` over `len` bytes of code at `at` (the rest `nop`s).
///
/// # Safety
/// `at..at + len` is code that nothing runs yet.
unsafe fn write_code(at: usize, bytes: &[u8], len: usize) -> bool {
    let page = at & !0xfff;
    let end = (at + len).next_multiple_of(0x1000);
    // SAFETY: by the caller; made writable for the copy, then read and execute.
    unsafe {
        if libc::mprotect(page as *mut _, end - page, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC) != 0 {
            return false;
        }
        std::ptr::write_bytes(at as *mut u8, 0x90, len);
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
        libc::mprotect(page as *mut _, end - page, libc::PROT_READ | libc::PROT_EXEC);
    }
    true
}

/// What became of a hook.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Hooked {
    Done,
    /// Its bytes are not the ones expected: left alone.
    Differs,
    Failed(&'static str),
}

/// Where our code near the image is (0: none yet).
static STUBS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether `pc` is in our code near the image: it runs in place of the
/// title's, so its faults go to the title's handlers as the title's own
/// would (a write to a page made read-only, say).
pub(crate) fn in_stubs(pc: usize) -> bool {
    let at = STUBS.load(std::sync::atomic::Ordering::Acquire);
    at != 0 && pc >= at && pc < at + STUBS_LEN
}

/// Memory for our code near the image, and how much of it is used.
struct Room {
    place: Option<(usize, usize)>,
}

impl Room {
    /// Where `body(to)` goes, put there; `None` if no room.
    fn put(&mut self, near_at: usize, body: impl FnOnce(usize) -> Option<Vec<u8>>) -> Option<usize> {
        if self.place.is_none() {
            self.place = near(near_at).map(|p| (p, 0));
            if let Some((p, _)) = self.place {
                STUBS.store(p, std::sync::atomic::Ordering::Release);
            }
        }
        let (place, used) = self.place.as_mut()?;
        let to = *place + *used;
        let code = body(to)?;
        if *used + code.len() > STUBS_LEN {
            return None;
        }
        // SAFETY: our own code memory, which nothing runs yet.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), to as *mut u8, code.len()) };
        *used += code.len().next_multiple_of(16);
        Some(to)
    }
}

/// The window's bytes at `base + window`, if inside the image of `size`.
fn window_bytes(base: usize, size: usize, window: usize, len: usize) -> Option<&'static [u8]> {
    if window.checked_add(len)? > size {
        return None;
    }
    // SAFETY: inside the mapped image.
    Some(unsafe { std::slice::from_raw_parts((base + window) as *const u8, len) })
}

/// Hooks a record store (the store becomes a jump to [`store_stub`]).
fn hook_store(base: usize, size: usize, marks: usize, site: &Store, room: &mut Room) -> Hooked {
    let Some(there) = window_bytes(base, size, site.window, site.bytes.len()) else { return Hooked::Failed("outside the image") };
    if there != site.bytes || site.store + site.len > site.bytes.len() {
        return Hooked::Differs;
    }
    let at = base + site.window + site.store;
    let store = &site.bytes[site.store..site.store + site.len];
    let Some(to) = room.put(at, |to| store_stub(store, at, to, marks)) else { return Hooked::Failed("no room for code near the title's, or not a store of the form expected") };
    let Some(j) = jump(at, to) else { return Hooked::Failed("out of reach") };
    // SAFETY: the title's code, which nothing runs yet.
    if !unsafe { write_code(at, &j, site.len) } {
        return Hooked::Failed("the code could not be made writable");
    }
    Hooked::Done
}

/// Hooks [`COPY_128`] (or a window like it).
fn hook_copy_128(base: usize, size: usize, marks: usize, site: &Store, room: &mut Room) -> Hooked {
    let Some(there) = window_bytes(base, size, site.window, site.bytes.len()) else { return Hooked::Failed("outside the image") };
    if there != site.bytes {
        return Hooked::Differs;
    }
    let at = base + site.window + site.store;
    let Some(to) = room.put(at, |to| copy_128_stub(at, to, marks, site.len)) else { return Hooked::Failed("no room for code near the title's") };
    let Some(j) = jump(at, to) else { return Hooked::Failed("out of reach") };
    // SAFETY: as above.
    if !unsafe { write_code(at, &j, site.len) } {
        return Hooked::Failed("the code could not be made writable");
    }
    Hooked::Done
}

/// Hooks a call of the title's `memcpy` (at `base + memcpy`): it then
/// calls `hook` (through a jump of ours in reach).
fn hook_call(base: usize, size: usize, memcpy: usize, hook: usize, site: &CallSite, room: &mut Room) -> Hooked {
    let Some(there) = window_bytes(base, size, site.window, site.bytes.len()) else { return Hooked::Failed("outside the image") };
    let at = base + site.window + site.call;
    let rel = i32::from_le_bytes(site.bytes[site.call + 1..site.call + 5].try_into().unwrap_or_default());
    if there != site.bytes || (at as i64 + 5 + i64::from(rel)) as usize != base + memcpy {
        return Hooked::Differs;
    }
    let Some(to) = room.put(at, |_| {
        let mut body = vec![0x48, 0xb8]; // mov rax, hook
        body.extend((hook as u64).to_le_bytes());
        body.extend([0xff, 0xe0]); // jmp rax
        Some(body)
    }) else {
        return Hooked::Failed("no room for code near the title's");
    };
    let Some(mut call) = jump(at, to) else { return Hooked::Failed("out of reach") };
    call[0] = 0xe8;
    // SAFETY: as above.
    if !unsafe { write_code(at, &call, 5) } {
        return Hooked::Failed("the code could not be made writable");
    }
    Hooked::Done
}

/// `XEL_DESC_MARKS=0` (or `XEL_TITLE_HOOKS=0`): the descriptor writers
/// are left alone.
pub(crate) fn marks_wanted() -> bool {
    crate::detour::hooks_wanted() && std::env::var("XEL_DESC_MARKS").map_or(true, |v| v.trim() != "0")
}

/// Hooks the title's descriptor writers; how many were.
fn hook_descriptor_writers(base: usize, size: usize) -> usize {
    let marks = std::ptr::from_ref(&crate::marks::MARKS) as usize;
    let mut room = Room { place: None };
    let mut done = 0;
    let mut say = |offset: usize, what: &str, h: Hooked| match h {
        Hooked::Done => done += 1,
        Hooked::Differs => eprintln!("xel-linux: descriptor marks: {what} at +{offset:#x}: the code differs (another build?); left alone"),
        Hooked::Failed(why) => eprintln!("xel-linux: descriptor marks: {what} at +{offset:#x}: not hooked: {why}"),
    };
    for s in &STORES {
        say(s.window + s.store, "record store", hook_store(base, size, marks, s, &mut room));
    }
    say(COPY_128.window + COPY_128.store, "128-byte table copy", hook_copy_128(base, size, marks, &COPY_128, &mut room));
    let hook = crate::marks::title_copy_hook(base + TITLE_MEMCPY);
    for c in &COPY_CALLS {
        say(c.window + c.call, "table copy by memcpy", hook_call(base, size, TITLE_MEMCPY, hook, c, &mut room));
    }
    done
}

/// The patches asked for: site and its new bytes.
fn wanted() -> Vec<(&'static Site, Vec<u8>, String)> {
    let mut out = Vec::new();
    if let Some((w, h)) = asked_output()
        && (w, h) != (3840, 2160)
    {
        out.push((&POOL_CHECK, pool_check_code(), format!("{w}x{h} output")));
        out.push((&OUTPUT, output_code(w, h), format!("{w}x{h}")));
    }
    out
}

/// Applies the patches to the title's exe mapped at `base` (`size` bytes).
/// The title's watchdog heartbeat (+0x71b6338 in the tested build): a time
/// three of the title's functions store as it advances. Its watchdog
/// thread looks once a second and ends the process (`mov dword ptr [0],
/// 0x4d8bd421` at +0x23cf683, the address of our watchdog crashes) when it
/// has not changed for 30 looks. Only the watchdog reads it, and only to
/// see whether it changed, so a write from outside counts as the title
/// advancing. Found and documented by LarpCity (GPL-3.0,
/// `larp-loader/src/hooks.rs`); used here the same way, while a draw waits
/// for its pipeline (`xl_gpu::pipeline::wait`).
const HEARTBEAT: usize = 0x71b6338;
/// Where the watchdog ends the title, and its bytes there: the build check
/// for [`HEARTBEAT`] (LarpCity's `WATCHDOG_TRAP`).
const WATCHDOG_TRAP: usize = 0x23cf683;
const WATCHDOG_TRAP_BYTES: [u8; 11] = [0xc7, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00, 0x21, 0xd4, 0x8b, 0x4d];

static HEARTBEAT_AT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The address of the title's watchdog heartbeat ([`HEARTBEAT`]), when the
/// loaded title is the build it was found in (its watchdog's trap is where
/// it was found); `None` otherwise or before the title is loaded.
pub fn watchdog_heartbeat() -> Option<usize> {
    let at = HEARTBEAT_AT.load(std::sync::atomic::Ordering::Relaxed);
    (at != 0).then_some(at)
}

fn find_heartbeat(base: usize, size: usize) {
    if WATCHDOG_TRAP + WATCHDOG_TRAP_BYTES.len() > size || HEARTBEAT + 8 > size {
        return;
    }
    // SAFETY: inside the mapped image (checked above); code is readable.
    let trap = unsafe { std::slice::from_raw_parts((base + WATCHDOG_TRAP) as *const u8, WATCHDOG_TRAP_BYTES.len()) };
    if trap == WATCHDOG_TRAP_BYTES {
        HEARTBEAT_AT.store(base + HEARTBEAT, std::sync::atomic::Ordering::Relaxed);
        eprintln!("xel-linux: title's watchdog heartbeat at +{HEARTBEAT:#x} (fed while draws wait for pipelines)");
    } else {
        eprintln!("xel-linux: title's watchdog trap not at +{WATCHDOG_TRAP:#x} (another build?): its heartbeat is not fed");
    }
}

pub fn apply(base: usize, size: usize) {
    find_heartbeat(base, size);
    crate::detour::apply(base, size);
    if marks_wanted() {
        let n = hook_descriptor_writers(base, size);
        crate::marks::hooked(n);
        eprintln!(
            "xel-linux: descriptor marks: {n} of {} of the title's descriptor writers hooked{}",
            crate::marks::WRITERS,
            if n == crate::marks::WRITERS { "" } else { "; its heap is scanned instead" }
        );
    }
    for (site, code, label) in wanted() {
        let len = site.bytes.len();
        if site.at + len > size {
            eprintln!("xel-linux: title patch {}: outside the image; left alone", site.what);
            continue;
        }
        let at = base + site.at;
        // SAFETY: inside the mapped image (checked above).
        let now = unsafe { std::slice::from_raw_parts(at as *const u8, len) };
        if now != site.bytes {
            eprintln!("xel-linux: title patch {} at +{:#x}: the code differs (another build?); left alone", site.what, site.at);
            continue;
        }
        let page = at & !0xfff;
        let end = (at + len).next_multiple_of(0x1000);
        // SAFETY: the image's own pages, made writable for the copy and given
        // back read and execute (code).
        unsafe {
            if libc::mprotect(page as *mut _, end - page, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC) != 0 {
                eprintln!("xel-linux: title patch {}: the code could not be made writable", site.what);
                continue;
            }
            std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len());
            libc::mprotect(page as *mut _, end - page, libc::PROT_READ | libc::PROT_EXEC);
        }
        eprintln!("xel-linux: title patch {} ({label}) at +{:#x}: applied", site.what, site.at);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The output code is as long as what it replaces, sets the size asked
    /// for, and its calls and jumps land where the title's did.
    #[test]
    fn the_output_code_fits_and_calls_the_titles_setter() {
        let c = output_code(2560, 1440);
        assert_eq!(c.len(), OUTPUT.bytes.len());
        assert_eq!(&c[..5], &[0xb8, 0x00, 0x0a, 0x00, 0x00], "mov eax, 2560");
        assert_eq!(&c[11..16], &[0xbf, 0xa0, 0x05, 0x00, 0x00], "mov edi, 1440");
        // The screen height read (8b 2d at 22) and the setter's call (e8 at
        // 32) reach the title's addresses.
        let target = |op: usize| (OUTPUT.at + op + 4) as i64 + i64::from(i32::from_le_bytes(c[op..op + 4].try_into().unwrap()));
        assert_eq!(&c[22..24], &[0x8b, 0x2d]);
        assert_eq!(target(24) as usize, SCREEN_HEIGHT);
        assert_eq!(c[32], 0xe8);
        assert_eq!(target(33) as usize, SET_SCREEN_SIZE);
        assert_eq!(c[41], 0xb1);
        assert_eq!(target(44) as usize, HEIGHT_CHANGED);
        // Both ways out (the je at 39, the jmp at 48) end at the site's end.
        assert_eq!(41 + c[40] as usize, OUTPUT.bytes.len());
        assert_eq!(c[48], 0xeb);
        assert_eq!(50 + c[49] as usize, OUTPUT.bytes.len());
        assert_eq!(pool_check_code(), [0x48, 0x3d, 0xff, 0xff, 0x1f, 0x00, 0xeb, 0x01]);
        assert_eq!(parse_output("2560x1440"), Some((2560, 1440)));
        assert_eq!(parse_output("2000x1000"), None);
    }

    /// The size chosen above this crate (`xl_gpu::output`) is the one
    /// patched in: here `native`, where `XEL_OUTPUT` unset would mean
    /// 2560x1440. (The only test that sets it.)
    #[test]
    fn the_chosen_output_wins_over_xel_output() {
        set_output(None);
        set_output(Some((1280, 720)));
        assert_eq!(asked_output(), None, "the first choice holds");
        assert!(wanted().is_empty(), "native: no output patch");
    }

    /// Fresh read-write-execute memory of ours.
    fn rwx(len: usize) -> usize {
        // SAFETY: a new private mapping.
        let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS, -1, 0) };
        assert_ne!(p, libc::MAP_FAILED);
        p as usize
    }

    /// The marks a hook reads, for a test (the layout of [`crate::marks::Marks`]).
    #[repr(C)]
    struct TestMarks {
        start: u64,
        len: u64,
        slots: *mut u8,
        chunks: *mut u8,
    }

    #[test]
    fn the_stores_lea_their_address_and_are_followed_by_what_sets_the_flags() {
        let leas: Vec<[u8; 4]> = STORES.iter().map(|s| lea_of(&s.bytes[s.store..s.store + s.len]).unwrap()).collect();
        assert_eq!(leas[0], [0x48, 0x8d, 0x04, 0x31]); // lea rax, [rcx+rsi]
        assert_eq!(leas[1], [0x48, 0x8d, 0x04, 0x31]);
        assert_eq!(leas[2], [0x49, 0x8d, 0x04, 0x31]); // [r9+rsi]
        assert_eq!(leas[3], [0x4b, 0x8d, 0x04, 0x01]); // [r9+r8]
        assert_eq!(leas[4], [0x4a, 0x8d, 0x04, 0x07]); // [rdi+r8]
        assert_eq!(leas[5], [0x4b, 0x8d, 0x04, 0x02]); // [r10+r8]
        for s in &STORES {
            let after = &s.bytes[s.store + s.len..];
            let movzx = if after[0] == 0x0f { 0 } else { 1 };
            assert_eq!(&after[movzx..movzx + 2], &[0x0f, 0xb6]);
            assert_eq!(after[after.len() - 2], 0x39, "cmp");
        }
        assert!(lea_of(&[0xc5, 0xfc, 0x11, 0x44, 0x31, 0x08]).is_none(), "a displacement");
        assert!(lea_of(&[0xc5, 0xfc, 0x11, 0x04, 0x24]).is_none(), "the stack");
        assert!(lea_of(&[0xc5, 0xfc, 0x10, 0x04, 0x31]).is_none(), "a load");
    }

    /// Each store's window in code of ours, twice, one copy hooked, both
    /// run: the record is stored as before, the registers the window
    /// leaves are the same, and the slot and its chunk are marked when the
    /// table is in the heap, not otherwise.
    #[test]
    fn a_hooked_store_stores_and_marks_its_slot() {
        // mov to, from (64 bits)
        let mov = |to: u8, from: u8| [0x48 | (from >> 3) << 2 | (to >> 3), 0x89, 0xc0 | (from & 7) << 3 | (to & 7)];
        for site in &STORES {
            let store = &site.bytes[site.store..site.store + site.len];
            let lea = lea_of(store).unwrap();
            let base = lea[3] & 7 | (lea[0] & 1) << 3;
            let index = lea[3] >> 3 & 7 | (lea[0] & 2) << 2;
            let load_at = site.store - if site.bytes[site.store - 5] == 0xc4 { 5 } else { 4 };
            let load = &site.bytes[load_at..site.store];
            let load_reg = if load[0] == 0xc4 { load[4] & 7 | 8 } else { load[3] & 7 };
            // fn(offset: rcx, table: rdx, record: r8, scratch: r9) -> rax:
            // the store's address as the window leaves its registers.
            let mut code: Vec<u8> = vec![0x56, 0x57, 0x53]; // push rsi ; push rdi ; push rbx
            code.extend(mov(11, 1)); // r11 = offset
            code.extend(mov(3, 2)); // rbx = table
            code.extend(mov(6, 8)); // rsi = record
            for scratch in [7, 10, 2] {
                code.extend(mov(scratch, 9)); // rdi, r10, rdx: what the movzx reads
            }
            let rex = usize::from(site.bytes[0] == 0x41);
            let offset = site.bytes[rex + 1] & 7 | if rex == 1 { 8 } else { 0 };
            assert!(offset == base || offset == index);
            let table = if offset == base { index } else { base };
            code.extend(mov(load_reg, 6));
            code.extend(mov(table, 3));
            code.extend(mov(offset, 11));
            let at = code.len();
            code.extend(site.bytes);
            code.extend(lea); // lea rax, [base+index]
            code.extend([0x5b, 0x5f, 0x5e]); // pop rbx ; pop rdi ; pop rsi
            code.extend([0xc5, 0xf8, 0x77, 0xc3]); // vzeroupper ; ret
            type F = unsafe extern "win64" fn(u64, *mut u8, *const u8, *mut u8) -> u64;
            let place = rwx(0x10000);
            let (plain, hooked) = (place + 0x100 - at, place + 0x1100 - at);
            let heap = rwx(0x10000) as *mut u8;
            let scratch = [0u8; 64];
            let (mut slots, mut chunks) = (vec![0u8; 0x8000 / 32], vec![0u8; 0x8000 / 32 / 128]);
            // SAFETY: memory of ours, one copy changed before it runs.
            unsafe {
                std::ptr::copy_nonoverlapping(code.as_ptr(), plain as *mut u8, code.len());
                std::ptr::copy_nonoverlapping(code.as_ptr(), hooked as *mut u8, code.len());
                let marks = Box::new(TestMarks { start: heap as u64 + 0x2000, len: 0x8000, slots: slots.as_mut_ptr(), chunks: chunks.as_mut_ptr() });
                let mine = Store { window: 0x1100, ..*site };
                let mut room = Room { place: None };
                assert_eq!(hook_store(place, 0x10000, &raw const *marks as usize, &mine, &mut room), Hooked::Done);
                assert_eq!(*((place + 0x1100 + site.store) as *const u8), 0xe9);
                let (plain, hooked): (F, F) = (std::mem::transmute(plain), std::mem::transmute(hooked));
                let record: [u8; 32] = std::array::from_fn(|k| k as u8 ^ 0x5a);
                // In the heap: slot 0x40 + 3 of its start.
                let table = heap.add(0x2000 + 0x40 * 32);
                let first = plain(0x60 | 0x8000_0000, table.add(0x4000), record.as_ptr(), scratch.as_ptr().cast_mut());
                let second = hooked(0x60 | 0x8000_0000, table, record.as_ptr(), scratch.as_ptr().cast_mut());
                assert_eq!(first.wrapping_sub(0x4000), second, "the registers the window leaves");
                assert_eq!(std::slice::from_raw_parts(table.add(0x60), 32), &record);
                assert_eq!(std::slice::from_raw_parts(table.add(0x4060), 32), &record);
                let slot = 0x40 + 3;
                assert_eq!(slots[slot], 1);
                assert_eq!(slots.iter().filter(|&&b| b != 0).count(), 1);
                assert_eq!(chunks[slot / 128], 1);
                // Before the heap: stored, not marked.
                slots.fill(0);
                chunks.fill(0);
                let below = heap.add(0x1000);
                hooked(0x20, below, record.as_ptr(), scratch.as_ptr().cast_mut());
                assert_eq!(std::slice::from_raw_parts(below.add(0x20), 32), &record);
                assert!(slots.iter().chain(&chunks).all(|&b| b == 0));
                drop(marks);
            }
        }
    }

    /// The 128-byte copy's window in code of ours, twice, one copy hooked:
    /// the four records stored as before, `rcx` as the window leaves it,
    /// the four slots and their chunks marked when the table is in the
    /// heap, nothing otherwise; the instruction another path jumps to is
    /// left as it was.
    #[test]
    fn the_128_byte_copy_stores_and_marks_its_four_slots() {
        // fn(table: rcx, records: rdx, r15: r8) -> rcx as the window leaves it.
        let mut code: Vec<u8> = vec![0x41, 0x57, 0x53]; // push r15 ; push rbx
        code.extend([0x48, 0x89, 0xcb]); // mov rbx, rcx
        code.extend([0x4d, 0x89, 0xc7]); // mov r15, r8
        code.extend([0xc5, 0xfc, 0x10, 0x02]); // vmovups ymm0, [rdx]
        code.extend([0xc5, 0xfc, 0x10, 0x4a, 0x20]); // vmovups ymm1, [rdx+20h]
        code.extend([0xc5, 0xfc, 0x10, 0x52, 0x40]); // vmovups ymm2, [rdx+40h]
        code.extend([0xc5, 0xfc, 0x10, 0x5a, 0x60]); // vmovups ymm3, [rdx+60h]
        let at = code.len();
        code.extend(COPY_128.bytes);
        code.extend([0x48, 0x89, 0xc8]); // mov rax, rcx
        code.extend([0x5b, 0x41, 0x5f]); // pop rbx ; pop r15
        code.extend([0xc5, 0xf8, 0x77, 0xc3]); // vzeroupper ; ret
        type F = unsafe extern "win64" fn(*mut u8, *const u8, u64) -> u64;
        let place = rwx(0x10000);
        let (plain, hooked) = (place + 0x100 - at, place + 0x1100 - at);
        let heap = rwx(0x10000) as *mut u8;
        let (mut slots, mut chunks) = (vec![0u8; 0x8000 / 32], vec![0u8; 0x8000 / 32 / 128]);
        // SAFETY: memory of ours, one copy changed before it runs.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), plain as *mut u8, code.len());
            std::ptr::copy_nonoverlapping(code.as_ptr(), hooked as *mut u8, code.len());
            let marks = Box::new(TestMarks { start: heap as u64 + 0x2000, len: 0x8000, slots: slots.as_mut_ptr(), chunks: chunks.as_mut_ptr() });
            let site = Store { window: 0x1100, ..COPY_128 };
            let mut room = Room { place: None };
            assert_eq!(hook_copy_128(place, 0x10000, &raw const *marks as usize, &site, &mut room), Hooked::Done);
            assert_eq!(*((place + 0x1100 + COPY_128.store) as *const u8), 0xe9);
            let after = COPY_128.store + COPY_128.len;
            assert_eq!(&COPY_128.bytes[after..after + 3], &[0x4c, 0x89, 0xf9]);
            assert_eq!(std::slice::from_raw_parts((place + 0x1100 + after) as *const u8, COPY_128.bytes.len() - after), &COPY_128.bytes[after..]);
            let (plain, hooked): (F, F) = (std::mem::transmute(plain), std::mem::transmute(hooked));
            let records: [u8; 128] = std::array::from_fn(|k| (k as u8).wrapping_mul(7) ^ 0x3c);
            // Slots 126..130 of the heap: over the end of chunk 0.
            let table = heap.add(0x2000 + 126 * 32);
            assert_eq!(plain(table.add(0x4000), records.as_ptr(), 0x5a5a), 0x5a5a);
            assert_eq!(hooked(table, records.as_ptr(), 0x5a5a), 0x5a5a, "rcx as the window leaves it");
            assert_eq!(std::slice::from_raw_parts(table, 128), &records);
            assert_eq!(std::slice::from_raw_parts(table.add(0x4000), 128), &records);
            assert_eq!(&slots[125..131], &[0, 1, 1, 1, 1, 0]);
            assert_eq!(slots.iter().filter(|&&b| b != 0).count(), 4);
            assert_eq!(&chunks[..2], &[1, 1]);
            slots.fill(0);
            chunks.fill(0);
            for outside in [heap.add(0x1000), heap.add(0x2000 + 0x8000 - 64)] {
                hooked(outside, records.as_ptr(), 1);
                assert_eq!(std::slice::from_raw_parts(outside, 128), &records);
            }
            assert!(slots.iter().chain(&chunks).all(|&b| b == 0));
            drop(marks);
        }
    }

    /// A call of the title's `memcpy`, hooked: the call goes to the hook
    /// (which copies and marks), and other bytes are left alone.
    #[test]
    fn a_hooked_call_goes_to_the_hook_and_other_bytes_are_left_alone() {
        let place = rwx(0x10000);
        let site = &COPY_CALLS[0];
        // The window at 0x1000 and a `memcpy` where its call points.
        let memcpy = 0x1000 + site.call + 5 + i32::from_le_bytes(site.bytes[site.call + 1..site.call + 5].try_into().unwrap()) as usize;
        // Its target lies far outside this test's memory: point the call at
        // 0x2000 instead, as the site's check expects of a title.
        let mut bytes = site.bytes.to_vec();
        let rel = (0x2000i64 - (0x1000 + site.call as i64 + 5)) as i32;
        bytes[site.call + 1..site.call + 5].copy_from_slice(&rel.to_le_bytes());
        let leaked: &'static [u8] = Box::leak(bytes.into_boxed_slice());
        let mine = CallSite { window: 0x1000, call: site.call, bytes: leaked };
        // SAFETY: memory of ours.
        unsafe {
            std::ptr::copy_nonoverlapping(leaked.as_ptr(), (place + 0x1000) as *mut u8, leaked.len());
            let mut room = Room { place: None };
            assert_eq!(hook_call(place, 0x10000, memcpy, 0x1234, &mine, &mut room), Hooked::Differs, "the call's target is checked");
            assert_eq!(hook_call(place, 0x10000, 0x2000, 0x1234_5678, &mine, &mut room), Hooked::Done);
            let call = (place + 0x1000 + site.call) as *const u8;
            assert_eq!(*call, 0xe8);
            let to = (call as i64 + 5 + i64::from(i32::from_le_bytes(std::slice::from_raw_parts(call.add(1), 4).try_into().unwrap()))) as usize;
            // mov rax, hook ; jmp rax
            assert_eq!(std::slice::from_raw_parts(to as *const u8, 2), &[0x48, 0xb8]);
            assert_eq!(std::ptr::read_unaligned((to + 2) as *const u64), 0x1234_5678);
            assert_eq!(std::slice::from_raw_parts((to + 10) as *const u8, 2), &[0xff, 0xe0]);
            // Other bytes: left alone.
            let mut other = STORES[0].bytes.to_vec();
            other[3] = 0x7e;
            std::ptr::copy_nonoverlapping(other.as_ptr(), (place + 0x3000) as *mut u8, other.len());
            assert_eq!(hook_store(place, 0x10000, 0, &Store { window: 0x3000, ..STORES[0] }, &mut room), Hooked::Differs);
            assert_eq!(std::slice::from_raw_parts((place + 0x3000) as *const u8, other.len()), &other[..]);
            assert!(matches!(hook_store(place, 0x10000, 0, &Store { window: 0xfff0, ..STORES[0] }, &mut room), Hooked::Failed(_)));
        }
    }
}
