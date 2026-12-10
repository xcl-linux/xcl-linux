//! The Windows process environment for console titles, natively on Linux.
//!
//! A title's PE images are mapped and bound to our own exports
//! ([`exports`]); each title thread has a TEB at its GS base ([`teb`]);
//! faults and `RaiseException` become Windows exceptions dispatched over the
//! images' `.pdata` ([`except`], [`unwind`]); [`k32`] is the kernel32 surface.

#![allow(non_snake_case)]

pub mod abi;
pub mod calltimes;
pub mod detour;
pub mod except;
pub mod exports;
pub mod handles;
pub mod image;
pub mod insn;
pub mod k32;
pub mod marks;
pub mod run;
pub mod space_heap;
pub mod teb;
pub mod thread;
pub mod title_patch;
pub mod unwind;
pub mod um;
pub mod vfs;
