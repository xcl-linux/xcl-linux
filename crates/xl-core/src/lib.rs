//! Shared plumbing for the xcl-linux crates (from VIctoria's `victory-core`).
//!
//! * [`policy`]: refuses to write game-derived data into the source tree.
//! * [`logging`]: one tracing setup for all binaries.

pub mod logging;
pub mod policy;

pub use policy::{PolicyError, ensure_outside_repo};
