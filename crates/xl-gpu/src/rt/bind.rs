//! The host structures the trace programs query (`xl_shader::emit::sites`):
//! a program whose walks are host ray queries reads structure view `k` as
//! the root SRV `t<SLOT_RTAS + k>` in `ROOT_CBV_SPACE`, a device address in
//! the push constants. Its user data names, with the code
//! `USER_RTAS + k`, the table slot and dword of the console view that walk
//! started from. At the replay of a dispatch the view's structure address
//! names the host top level built there ([`super::host::top_level`]); a view
//! naming none gets the empty top level, which every ray misses.
//!
//! The shadow needs no holding here: one that ends is let go of through
//! [`super::host::retire`], after the work recorded before it has run.

use std::sync::atomic::{AtomicU64, Ordering};

use xl_shader::emit::UserData;
use xl_shader::emit::sites::{RTAS_VIEWS, SLOT_RTAS, USER_RTAS, is_rtas_slot};
use xl_shader::RootType;

/// Bindings made: of a host top level, of the empty one (the view named no
/// structure built on the host), of nothing (no structures on this device).
static FOUND: AtomicU64 = AtomicU64::new(0);
static EMPTY: AtomicU64 = AtomicU64::new(0);
static NONE: AtomicU64 = AtomicU64::new(0);

/// Whether root SRV `register` (in `ROOT_CBV_SPACE`) is a host structure.
pub(crate) fn is_structure(register: u32) -> bool {
    u8::try_from(register).is_ok_and(is_rtas_slot)
}

/// Where the user data asks for structure view `k`: (root slot of the
/// table, dword in the table).
pub(crate) fn view_of<'a>(user: impl IntoIterator<Item = &'a UserData>, k: u32) -> Option<(u32, u32)> {
    user.into_iter().find(|u| u.root == RootType::Other(USER_RTAS + k)).map(|u| (u32::from(u.slot), u.dword))
}

/// The device address to bind for root SRV `register` of a pipeline whose
/// shaders' user data is `user`; `structure(slot, dword)` is the structure
/// address of the view at that dword of the table bound at root slot
/// `slot`, if it is a structure view.
pub(crate) fn bound<'a>(register: u32, user: impl IntoIterator<Item = &'a UserData>, structure: impl FnOnce(u32, u32) -> Option<u64>) -> u64 {
    let at = view_of(user, register - u32::from(SLOT_RTAS)).and_then(|(slot, dword)| structure(slot, dword));
    address(register, at)
}

/// The device address to bind for root SRV `register`: the host top level
/// at the structure address `at` names (`None`: the view is no structure
/// view or names none), or the empty top level; 0 without structures.
pub(crate) fn address(register: u32, at: Option<u64>) -> u64 {
    debug_assert!(is_structure(register) && register < u32::from(SLOT_RTAS) + u32::from(RTAS_VIEWS));
    if let Some(s) = at.filter(|&a| a != 0).and_then(super::host::top_level) {
        FOUND.fetch_add(1, Ordering::Relaxed);
        return s.address;
    }
    match super::host::empty_top_level() {
        Some(e) => {
            EMPTY.fetch_add(1, Ordering::Relaxed);
            e.address
        }
        None => {
            NONE.fetch_add(1, Ordering::Relaxed);
            0
        }
    }
}

/// The user-data word of code `USER_RTAS + k`: the shader never reads it.
pub(crate) fn is_user_code(code: u32) -> bool {
    (USER_RTAS..USER_RTAS + u32::from(RTAS_VIEWS)).contains(&code)
}

/// For the log line: bindings of a host structure, of the empty one, of none.
pub(crate) fn counts() -> (u64, u64, u64) {
    (FOUND.load(Ordering::Relaxed), EMPTY.load(Ordering::Relaxed), NONE.load(Ordering::Relaxed))
}
