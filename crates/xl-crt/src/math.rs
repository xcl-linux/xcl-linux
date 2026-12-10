//! Math: glibc's libm, behind Win64 entry points (the two ABIs differ in
//! which vector registers a call preserves, so every function needs one).

mod m {
    unsafe extern "C" {
        pub fn acos(x: f64) -> f64;
        pub fn asin(x: f64) -> f64;
        pub fn atan(x: f64) -> f64;
        pub fn atan2(y: f64, x: f64) -> f64;
        pub fn cos(x: f64) -> f64;
        pub fn sin(x: f64) -> f64;
        pub fn tan(x: f64) -> f64;
        pub fn cosh(x: f64) -> f64;
        pub fn sinh(x: f64) -> f64;
        pub fn tanh(x: f64) -> f64;
        pub fn acosh(x: f64) -> f64;
        pub fn asinh(x: f64) -> f64;
        pub fn atanh(x: f64) -> f64;
        pub fn exp(x: f64) -> f64;
        pub fn exp2(x: f64) -> f64;
        pub fn expm1(x: f64) -> f64;
        pub fn log(x: f64) -> f64;
        pub fn log10(x: f64) -> f64;
        pub fn log1p(x: f64) -> f64;
        pub fn log2(x: f64) -> f64;
        pub fn pow(x: f64, y: f64) -> f64;
        pub fn sqrt(x: f64) -> f64;
        pub fn cbrt(x: f64) -> f64;
        pub fn hypot(x: f64, y: f64) -> f64;
        pub fn ceil(x: f64) -> f64;
        pub fn floor(x: f64) -> f64;
        pub fn round(x: f64) -> f64;
        pub fn trunc(x: f64) -> f64;
        pub fn fmod(x: f64, y: f64) -> f64;
        pub fn remainder(x: f64, y: f64) -> f64;
        pub fn erf(x: f64) -> f64;
        pub fn erfc(x: f64) -> f64;
        pub fn tgamma(x: f64) -> f64;
        pub fn lgamma(x: f64) -> f64;
        pub fn nextafter(x: f64, y: f64) -> f64;
        pub fn copysign(x: f64, y: f64) -> f64;
        pub fn fdim(x: f64, y: f64) -> f64;
        pub fn fma(x: f64, y: f64, z: f64) -> f64;
        pub fn rint(x: f64) -> f64;
        pub fn nearbyint(x: f64) -> f64;
        pub fn logb(x: f64) -> f64;
        pub fn ilogb(x: f64) -> i32;
        pub fn scalbn(x: f64, n: i32) -> f64;
        pub fn ldexp(x: f64, n: i32) -> f64;
        pub fn frexp(x: f64, e: *mut i32) -> f64;
        pub fn modf(x: f64, i: *mut f64) -> f64;
        pub fn lround(x: f64) -> i64;
        pub fn llround(x: f64) -> i64;
        pub fn lrint(x: f64) -> i64;
        pub fn acosf(x: f32) -> f32;
        pub fn asinf(x: f32) -> f32;
        pub fn atanf(x: f32) -> f32;
        pub fn atan2f(y: f32, x: f32) -> f32;
        pub fn cosf(x: f32) -> f32;
        pub fn sinf(x: f32) -> f32;
        pub fn tanf(x: f32) -> f32;
        pub fn coshf(x: f32) -> f32;
        pub fn sinhf(x: f32) -> f32;
        pub fn tanhf(x: f32) -> f32;
        pub fn expf(x: f32) -> f32;
        pub fn exp2f(x: f32) -> f32;
        pub fn expm1f(x: f32) -> f32;
        pub fn logf(x: f32) -> f32;
        pub fn log10f(x: f32) -> f32;
        pub fn log1pf(x: f32) -> f32;
        pub fn log2f(x: f32) -> f32;
        pub fn powf(x: f32, y: f32) -> f32;
        pub fn sqrtf(x: f32) -> f32;
        pub fn cbrtf(x: f32) -> f32;
        pub fn hypotf(x: f32, y: f32) -> f32;
        pub fn ceilf(x: f32) -> f32;
        pub fn floorf(x: f32) -> f32;
        pub fn roundf(x: f32) -> f32;
        pub fn truncf(x: f32) -> f32;
        pub fn fmodf(x: f32, y: f32) -> f32;
        pub fn remainderf(x: f32, y: f32) -> f32;
        pub fn erff(x: f32) -> f32;
        pub fn erfcf(x: f32) -> f32;
        pub fn nextafterf(x: f32, y: f32) -> f32;
        pub fn copysignf(x: f32, y: f32) -> f32;
        pub fn fmaf(x: f32, y: f32, z: f32) -> f32;
        pub fn rintf(x: f32) -> f32;
        pub fn ldexpf(x: f32, n: i32) -> f32;
        pub fn frexpf(x: f32, e: *mut i32) -> f32;
        pub fn modff(x: f32, i: *mut f32) -> f32;
        pub fn lroundf(x: f32) -> i64;
        pub fn llroundf(x: f32) -> i64;
        pub fn lrintf(x: f32) -> i64;
    }
}

macro_rules! wrap {
    ($($name:ident ( $($a:ident : $t:ty),* ) -> $r:ty;)*) => {
        $(
            pub extern "win64" fn $name($($a: $t),*) -> $r {
                // SAFETY: libm, pure.
                unsafe { m::$name($($a),*) }
            }
        )*
    };
}

wrap! {
    acos(x: f64) -> f64; asin(x: f64) -> f64; atan(x: f64) -> f64; atan2(y: f64, x: f64) -> f64;
    cos(x: f64) -> f64; sin(x: f64) -> f64; tan(x: f64) -> f64; cosh(x: f64) -> f64; sinh(x: f64) -> f64;
    tanh(x: f64) -> f64; acosh(x: f64) -> f64; asinh(x: f64) -> f64; atanh(x: f64) -> f64;
    exp(x: f64) -> f64; exp2(x: f64) -> f64; expm1(x: f64) -> f64; log(x: f64) -> f64; log10(x: f64) -> f64;
    log1p(x: f64) -> f64; log2(x: f64) -> f64; pow(x: f64, y: f64) -> f64; sqrt(x: f64) -> f64;
    cbrt(x: f64) -> f64; hypot(x: f64, y: f64) -> f64; ceil(x: f64) -> f64; floor(x: f64) -> f64;
    round(x: f64) -> f64; trunc(x: f64) -> f64; fmod(x: f64, y: f64) -> f64; remainder(x: f64, y: f64) -> f64;
    erf(x: f64) -> f64; erfc(x: f64) -> f64; tgamma(x: f64) -> f64; lgamma(x: f64) -> f64;
    nextafter(x: f64, y: f64) -> f64; copysign(x: f64, y: f64) -> f64; fdim(x: f64, y: f64) -> f64;
    fma(x: f64, y: f64, z: f64) -> f64; rint(x: f64) -> f64; nearbyint(x: f64) -> f64; logb(x: f64) -> f64;
    ilogb(x: f64) -> i32; scalbn(x: f64, n: i32) -> f64; ldexp(x: f64, n: i32) -> f64;
    acosf(x: f32) -> f32; asinf(x: f32) -> f32; atanf(x: f32) -> f32; atan2f(y: f32, x: f32) -> f32;
    cosf(x: f32) -> f32; sinf(x: f32) -> f32; tanf(x: f32) -> f32; coshf(x: f32) -> f32; sinhf(x: f32) -> f32;
    tanhf(x: f32) -> f32; expf(x: f32) -> f32; exp2f(x: f32) -> f32; expm1f(x: f32) -> f32; logf(x: f32) -> f32;
    log10f(x: f32) -> f32; log1pf(x: f32) -> f32; log2f(x: f32) -> f32; powf(x: f32, y: f32) -> f32;
    sqrtf(x: f32) -> f32; cbrtf(x: f32) -> f32; hypotf(x: f32, y: f32) -> f32; ceilf(x: f32) -> f32;
    floorf(x: f32) -> f32; roundf(x: f32) -> f32; truncf(x: f32) -> f32; fmodf(x: f32, y: f32) -> f32;
    remainderf(x: f32, y: f32) -> f32; erff(x: f32) -> f32; erfcf(x: f32) -> f32;
    nextafterf(x: f32, y: f32) -> f32; copysignf(x: f32, y: f32) -> f32; fmaf(x: f32, y: f32, z: f32) -> f32;
    rintf(x: f32) -> f32; ldexpf(x: f32, n: i32) -> f32;
}

pub extern "win64" fn fabs(x: f64) -> f64 {
    x.abs()
}

pub extern "win64" fn fabsf(x: f32) -> f32 {
    x.abs()
}

pub extern "win64" fn fmax(x: f64, y: f64) -> f64 {
    x.max(y)
}

pub extern "win64" fn fmin(x: f64, y: f64) -> f64 {
    x.min(y)
}

pub extern "win64" fn fmaxf(x: f32, y: f32) -> f32 {
    x.max(y)
}

pub extern "win64" fn fminf(x: f32, y: f32) -> f32 {
    x.min(y)
}

pub unsafe extern "win64" fn frexp(x: f64, e: *mut i32) -> f64 {
    // SAFETY: libm; the caller's out parameter.
    unsafe { m::frexp(x, e) }
}

pub unsafe extern "win64" fn frexpf(x: f32, e: *mut i32) -> f32 {
    // SAFETY: as above.
    unsafe { m::frexpf(x, e) }
}

pub unsafe extern "win64" fn modf(x: f64, i: *mut f64) -> f64 {
    // SAFETY: as above.
    unsafe { m::modf(x, i) }
}

pub unsafe extern "win64" fn modff(x: f32, i: *mut f32) -> f32 {
    // SAFETY: as above.
    unsafe { m::modff(x, i) }
}

/// `long` results are 32-bit on Windows.
pub extern "win64" fn lround(x: f64) -> i32 {
    // SAFETY: libm.
    unsafe { m::lround(x) as i32 }
}

pub extern "win64" fn lroundf(x: f32) -> i32 {
    // SAFETY: libm.
    unsafe { m::lroundf(x) as i32 }
}

pub extern "win64" fn llround(x: f64) -> i64 {
    // SAFETY: libm.
    unsafe { m::llround(x) }
}

pub extern "win64" fn llroundf(x: f32) -> i64 {
    // SAFETY: libm.
    unsafe { m::llroundf(x) }
}

pub extern "win64" fn lrint(x: f64) -> i32 {
    // SAFETY: libm.
    unsafe { m::lrint(x) as i32 }
}

pub extern "win64" fn lrintf(x: f32) -> i32 {
    // SAFETY: libm.
    unsafe { m::lrintf(x) as i32 }
}

pub extern "win64" fn llrint(x: f64) -> i64 {
    // SAFETY: libm.
    unsafe { m::lrint(x) }
}

/// `long double` is `double` on Windows.
pub extern "win64" fn nexttowardf(x: f32, y: f64) -> f32 {
    if x.is_nan() || y.is_nan() {
        return f32::NAN;
    }
    let xd = x as f64;
    if xd == y {
        return y as f32;
    }
    // SAFETY: libm.
    unsafe { m::nextafterf(x, if y > xd { f32::INFINITY } else { f32::NEG_INFINITY }) }
}

pub extern "win64" fn nexttoward(x: f64, y: f64) -> f64 {
    nextafter(x, y)
}

pub extern "win64" fn _isnan(x: f64) -> i32 {
    i32::from(x.is_nan())
}

pub extern "win64" fn _finite(x: f64) -> i32 {
    i32::from(x.is_finite())
}

pub extern "win64" fn _hypot(x: f64, y: f64) -> f64 {
    hypot(x, y)
}

/// `_dtest` classes: 0 zero, -1 finite, -2 denormal, 1 infinite, 2 NaN.
fn dclass(c: std::num::FpCategory) -> i16 {
    use std::num::FpCategory::*;
    match c {
        Zero => 0,
        Normal => -1,
        Subnormal => -2,
        Infinite => 1,
        Nan => 2,
    }
}

pub unsafe extern "win64" fn _dtest(x: *const f64) -> i16 {
    // SAFETY: the caller's value.
    dclass(unsafe { *x }.classify())
}

pub unsafe extern "win64" fn _ldtest(x: *const f64) -> i16 {
    // SAFETY: as above.
    unsafe { _dtest(x) }
}

pub unsafe extern "win64" fn _fdtest(x: *const f32) -> i16 {
    // SAFETY: the caller's value.
    dclass(unsafe { *x }.classify())
}

pub extern "win64" fn _dsign(x: f64) -> i32 {
    i32::from(x.is_sign_negative())
}

pub extern "win64" fn _ldsign(x: f64) -> i32 {
    _dsign(x)
}

pub extern "win64" fn _fdsign(x: f32) -> i32 {
    i32::from(x.is_sign_negative())
}

pub extern "win64" fn _dclass(x: f64) -> i16 {
    dclass(x.classify())
}

pub extern "win64" fn _fdclass(x: f32) -> i16 {
    dclass(x.classify())
}

pub extern "win64" fn __setusermatherr(_f: usize) {}

pub extern "win64" fn abs(x: i32) -> i32 {
    x.wrapping_abs()
}

pub extern "win64" fn labs(x: i32) -> i32 {
    x.wrapping_abs()
}

pub extern "win64" fn llabs(x: i64) -> i64 {
    x.wrapping_abs()
}

pub extern "win64" fn _abs64(x: i64) -> i64 {
    x.wrapping_abs()
}

/// `div_t` / `ldiv_t`: two ints in one register.
pub extern "win64" fn div(a: i32, b: i32) -> u64 {
    let (q, r) = (a.wrapping_div(b), a.wrapping_rem(b));
    (q as u32 as u64) | ((r as u32 as u64) << 32)
}

pub extern "win64" fn ldiv(a: i32, b: i32) -> u64 {
    div(a, b)
}

/// The floating-point control word (`_controlfp`): x87 and SSE share the
/// title's settings on Windows; we keep the SSE part (MXCSR).
pub extern "win64" fn _controlfp(new: u32, mask: u32) -> u32 {
    let mut csr: u32 = 0;
    // SAFETY: reading and writing MXCSR.
    unsafe { core::arch::asm!("stmxcsr [{}]", in(reg) &mut csr, options(nostack)) };
    let cur = mxcsr_to_cw(csr);
    if mask != 0 {
        let cw = (cur & !mask) | (new & mask);
        let n = cw_to_mxcsr(cw, csr);
        // SAFETY: as above.
        unsafe { core::arch::asm!("ldmxcsr [{}]", in(reg) &n, options(nostack)) };
        return cw;
    }
    cur
}

pub unsafe extern "win64" fn _controlfp_s(cur: *mut u32, new: u32, mask: u32) -> i32 {
    let v = _controlfp(new, mask & !0x0008_0000);
    if !cur.is_null() {
        // SAFETY: the caller's out parameter.
        unsafe { *cur = v };
    }
    0
}

/// MSVC control word bits: exceptions masked 0x1F (_EM_*: inexact 1,
/// underflow 2, overflow 4, zerodivide 8, invalid 0x10, denormal 0x80000),
/// rounding 0x300 (_RC_NEAR 0, DOWN 0x100, UP 0x200, CHOP 0x300),
/// denormal control 0x03000000 (_DN_FLUSH 0x01000000).
fn mxcsr_to_cw(m: u32) -> u32 {
    let mut cw = 0;
    if m & (1 << 12) != 0 {
        cw |= 0x1;
    }
    if m & (1 << 11) != 0 {
        cw |= 0x2;
    }
    if m & (1 << 10) != 0 {
        cw |= 0x4;
    }
    if m & (1 << 9) != 0 {
        cw |= 0x8;
    }
    if m & (1 << 7) != 0 {
        cw |= 0x10;
    }
    if m & (1 << 8) != 0 {
        cw |= 0x0008_0000;
    }
    cw |= match (m >> 13) & 3 {
        0 => 0,
        1 => 0x100,
        2 => 0x200,
        _ => 0x300,
    };
    if m & (1 << 15) != 0 {
        cw |= 0x0100_0000;
    }
    cw
}

fn cw_to_mxcsr(cw: u32, old: u32) -> u32 {
    let mut m = old & !(0x3f << 7) & !(3 << 13) & !(1 << 15) & !(1 << 6);
    for (b, bit) in [(0x1, 12), (0x2, 11), (0x4, 10), (0x8, 9), (0x10, 7), (0x0008_0000, 8)] {
        if cw & b != 0 {
            m |= 1 << bit;
        }
    }
    m |= match cw & 0x300 {
        0 => 0,
        0x100 => 1,
        0x200 => 2,
        _ => 3,
    } << 13;
    if cw & 0x0100_0000 != 0 {
        m |= (1 << 15) | (1 << 6);
    }
    m
}

pub extern "win64" fn _clearfp() -> u32 {
    let mut csr: u32 = 0;
    // SAFETY: MXCSR.
    unsafe { core::arch::asm!("stmxcsr [{}]", in(reg) &mut csr, options(nostack)) };
    let n = csr & !0x3f;
    // SAFETY: MXCSR.
    unsafe { core::arch::asm!("ldmxcsr [{}]", in(reg) &n, options(nostack)) };
    _statusfp_of(csr)
}

fn _statusfp_of(m: u32) -> u32 {
    let mut s = 0;
    for (bit, v) in [(5, 1), (4, 2), (3, 4), (2, 8), (0, 0x10), (1, 0x0008_0000)] {
        if m & (1 << bit) != 0 {
            s |= v;
        }
    }
    s
}

pub extern "win64" fn _statusfp() -> u32 {
    let mut csr: u32 = 0;
    // SAFETY: MXCSR.
    unsafe { core::arch::asm!("stmxcsr [{}]", in(reg) &mut csr, options(nostack)) };
    _statusfp_of(csr)
}

pub extern "win64" fn _fpreset() {
    let n: u32 = 0x1f80;
    // SAFETY: MXCSR to its default.
    unsafe { core::arch::asm!("ldmxcsr [{}]", in(reg) &n, options(nostack)) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrappers_and_classes() {
        assert_eq!(sqrt(2.0), 2f64.sqrt());
        assert_eq!(lroundf(2.5), 3);
        assert_eq!(nexttowardf(1.0, 2.0), f32::from_bits(1.0f32.to_bits() + 1));
        // SAFETY: our values.
        unsafe {
            assert_eq!(_dtest(&0.0), 0);
            assert_eq!(_dtest(&f64::NAN), 2);
            assert_eq!(_dtest(&f64::MIN_POSITIVE), -1);
            assert_eq!(_fdtest(&f32::INFINITY), 1);
        }
        assert_eq!(div(7, -2), (-3i32 as u32 as u64) | (1u64 << 32));
        let before = _controlfp(0, 0);
        assert_eq!(before & 0x1f, 0x1f, "all exceptions masked by default");
        _controlfp(0x300, 0x300);
        assert_eq!(_controlfp(0, 0) & 0x300, 0x300);
        _controlfp(before, 0xffff_ffff);
        assert_eq!(_controlfp(0, 0), before);
    }
}
