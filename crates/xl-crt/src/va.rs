//! A Win64 `va_list`: a pointer to 8-byte argument slots. Integers of any
//! size and pointers take one slot each; `float` arguments arrive promoted
//! to `double`; nothing is passed by reference for C's own types
//! (`long double` is `double` on MSVC).

#[derive(Clone, Copy)]
pub struct VaList(pub *const u64);

impl VaList {
    /// The next slot as an integer or pointer.
    ///
    /// # Safety
    /// The caller passed at least one more argument.
    pub unsafe fn next(&mut self) -> u64 {
        // SAFETY: by the caller.
        let v = unsafe { self.0.read_unaligned() };
        // SAFETY: still within the argument area (or one past it).
        self.0 = unsafe { self.0.add(1) };
        v
    }

    /// # Safety
    /// As [`VaList::next`].
    pub unsafe fn next_f64(&mut self) -> f64 {
        // SAFETY: by the caller.
        f64::from_bits(unsafe { self.next() })
    }

    /// # Safety
    /// As [`VaList::next`].
    pub unsafe fn next_ptr<T>(&mut self) -> *mut T {
        // SAFETY: by the caller.
        unsafe { self.next() as usize as *mut T }
    }
}

/// A `VaList` over values made in Rust (for tests and internal callers).
pub struct Args(pub Vec<u64>);

impl Args {
    pub fn va(&self) -> VaList {
        VaList(self.0.as_ptr())
    }
}
