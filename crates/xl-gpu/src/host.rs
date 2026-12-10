//! The GPU behind the console objects. Until the Vulkan backend is here
//! there is none: the console objects run, nothing is drawn.

/// Copies title memory at `at` into `out`; false if it is not readable.
pub(crate) fn read_into(at: *const u8, out: &mut [u8]) -> bool {
    if at.is_null() {
        return false;
    }
    let local = libc::iovec { iov_base: out.as_mut_ptr().cast(), iov_len: out.len() };
    let remote = libc::iovec { iov_base: at as *mut _, iov_len: out.len() };
    // SAFETY: a read of our own process that fails instead of faulting.
    let n = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
    n == out.len() as isize
}

/// Copies `data` into title memory at `at`; false if it is not writable.
pub(crate) fn write_from(at: *mut u8, data: &[u8]) -> bool {
    if at.is_null() {
        return false;
    }
    // A write of ours into memory final from its placement ends that.
    crate::streamed::written(at as u64, data.len() as u64);
    crate::mips::written(at as u64, data.len() as u64);
    let local = libc::iovec { iov_base: data.as_ptr() as *mut _, iov_len: data.len() };
    let remote = libc::iovec { iov_base: at.cast(), iov_len: data.len() };
    // SAFETY: a write into our own process that fails instead of faulting
    // (page protections hold).
    let n = unsafe { libc::process_vm_writev(libc::getpid(), &local, 1, &remote, 1, 0) };
    n == data.len() as isize
}

/// The host GPU, if there is one.
pub(crate) struct Host;

pub(crate) fn host() -> Option<&'static Host> {
    None
}

impl Host {
    pub(crate) fn queue_drained(&self, f: Box<dyn FnOnce() -> bool + Send>) -> bool {
        f()
    }
}

pub(crate) fn fail(what: std::fmt::Arguments) {
    tracing::error!("{what}");
}

pub fn on_failure(_f: Box<dyn Fn() + Send + Sync>) {}
