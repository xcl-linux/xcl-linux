//! The GPU side the console APIs talk to: `xl-gpu`.

pub use xl_gpu::{console, device, frame, frames_begun, object, output, resource, root, shader_cache, timeline};

/// A file read is about to write `len` bytes at `p`. Title memory is the
/// GPU's own (`xl_nt::um`), so nothing needs telling.
pub fn kernel_will_write(_p: usize, _len: usize) {}
pub fn kernel_will_read(_p: usize, _len: usize) {}
