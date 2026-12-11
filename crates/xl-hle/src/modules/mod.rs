//! Implementations, one module per area of the console API.
//!
//! Adding an API: write an `extern "win64"` function named exactly like
//! the import, then list it with `hle_export!` in the module's `module()`.

pub(crate) mod apu;
pub(crate) mod bink;
pub mod audio;
pub(crate) mod d3d12x;
pub(crate) mod dstorage;
pub mod dstorage_store;
pub(crate) mod display;
pub(crate) mod dsp;
pub(crate) mod gameinput;
pub(crate) mod rpcrt4;
pub(crate) mod spatial;
pub(crate) mod speech;
pub(crate) mod storage;
pub(crate) mod xasync;
pub(crate) mod wasapi;
pub(crate) mod window;
pub(crate) mod xg;
pub(crate) mod xmem;
pub(crate) mod xgame;
pub(crate) mod xgameruntime;
pub(crate) mod xgamesave;
pub(crate) mod xgameui;
pub(crate) mod xnetworking;
pub(crate) mod xpackage;
pub(crate) mod xstore;
pub(crate) mod xsystem;
pub(crate) mod xuser;

use crate::HleModule;

pub(crate) fn all() -> Vec<HleModule> {
    vec![
        xgameruntime::module(),
        gameinput::module(),
        audio::module(),
        apu::module(),
        dsp::module(),
        xg::module(),
        rpcrt4::module(),
        xmem::module(),
        d3d12x::module(),
        window::module(),
        dstorage::module(),
    ]
}
