//! 16-bit float results rounded by the host's own conversion ([`F16Round::Native`]): the
//! translation of `v_add_f16`, `v_mul_f16`, `v_cvt_f16_f32` and `v_pk_fma_f16`, evaluated
//! (`Module::eval_stores`, whose `fptrunc` to `half` rounds to nearest, ties to even, as RADV's
//! `v_cvt_f16_f32` does), against the console's rounding of the exact result.

use super::super::bitcode::{f16_nearest_even, half_fixed, round_fixed};
use super::tests::{S_ENDPGM, lower_pixel};
use super::{F16Round, TEST_F16_ROUND};

fn fixed(h: u16) -> i128 {
    half_fixed(h)
}

fn round(x: i128) -> u16 {
    round_fixed(x)
}

fn f32_of(h: u16) -> f32 {
    let x = fixed(h);
    (x as f64 / 2f64.powi(48)) as f32
}

/// A small generator, the same in every run.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    /// A finite half, most often of a size where sums and products stay finite.
    fn half(&mut self) -> u16 {
        loop {
            let h = self.next() as u16;
            let e = h >> 10 & 0x1F;
            if e != 0x1F && (e < 24 || self.next() % 8 == 0) {
                return h;
            }
        }
    }
}

const fn vmov(v: u32) -> u32 {
    0x7E00_02FF | v << 17
}

/// `v_add_f16 v3, v0, v1`, `v_mul_f16 v4, v0, v1`, `v_cvt_f16_f32 v5, v6` (v6 = `f`) and
/// `v_pk_fma_f16 v7, v0, v1, v2`, exported; what each wrote.
fn run(a: u32, b: u32, c: u32, f: u32) -> [u32; 4] {
    let words = [
        vmov(0),
        a,
        vmov(1),
        b,
        vmov(2),
        c,
        vmov(6),
        f,
        0x32 << 25 | 3 << 17 | 1 << 9 | 0x100,      // v_add_f16 v3, v0, v1
        0x35 << 25 | 4 << 17 | 1 << 9 | 0x100,      // v_mul_f16 v4, v0, v1
        0x7E00_0000 | 5 << 17 | 0x0A << 9 | 0x106, // v_cvt_f16_f32 v5, v6
        0xCC0E_4007,
        0x1800_0000 | 0x102 << 18 | 0x101 << 9 | 0x100, // v_pk_fma_f16 v7, v0, v1, v2
        0xF800_180F,
        0x0705_0403, // exp mrt0 v3, v4, v5, v7 done vm
        S_ENDPGM,
    ];
    let was = TEST_F16_ROUND.replace(Some(F16Round::Native));
    let l = lower_pixel(&words, 0x2, vec![], vec![], None, |_: &str, _: &[u64]| None);
    TEST_F16_ROUND.set(was);
    let l = l.expect("lower");
    let stored: Vec<u32> = l.stores.expect("evaluated").iter().map(|s| s.2).collect();
    stored.try_into().expect("four dwords")
}

#[test]
fn the_evaluators_conversion_rounds_to_nearest_even() {
    // Every finite half, the midpoints between neighbours, and an f32 step either side.
    for h in 0..0x7BFFu16 {
        let (lo, hi) = (f32_of(h), f32_of(h + 1));
        assert_eq!(f16_nearest_even(lo.to_bits()), h);
        assert_eq!(f16_nearest_even((-lo).to_bits()), h | 0x8000);
        let mid = (lo + hi) / 2.0;
        let even = if h & 1 == 0 { h } else { h + 1 };
        assert_eq!(f16_nearest_even(mid.to_bits()), even, "{h:#x}");
        assert_eq!(f16_nearest_even(mid.to_bits() - 1), h, "{h:#x}");
        assert_eq!(f16_nearest_even(mid.to_bits() + 1), h + 1, "{h:#x}");
    }
    assert_eq!(f16_nearest_even(65519.996f32.to_bits()), 0x7BFF);
    assert_eq!(f16_nearest_even(65520f32.to_bits()), 0x7C00);
    assert_eq!(f16_nearest_even(1e-9f32.to_bits()), 0);
    assert_eq!(f16_nearest_even(f32::INFINITY.to_bits()), 0x7C00);
    assert_eq!(f16_nearest_even(f32::NAN.to_bits()) & 0x7E00, 0x7E00);
}

#[test]
fn the_reference_rounding_agrees_with_the_evaluators_on_f32_values() {
    let mut r = Rng(0x9E37_79B9_7F4A_7C15);
    for _ in 0..200_000 {
        let f = f32::from_bits(r.next() & 0x47FF_FFFF);
        if !f.is_finite() || f.abs() >= 65536.0 || f.abs() < 2f32.powi(-48) {
            continue;
        }
        let x = (f64::from(f) * 2f64.powi(48)) as i128;
        if x as f64 != f64::from(f) * 2f64.powi(48) {
            continue;
        }
        assert_eq!(round(x), f16_nearest_even(f.to_bits()), "{f}");
    }
}

/// The console's sum, product, conversion and fused multiply-add, each rounded once, for
/// chosen and random halves, among them fused sums whose f32 rounding lands on a midpoint
/// between two halves (rounded twice to nearest they would come out wrong).
#[test]
fn native_16_bit_results_round_as_the_console_rounds() {
    let mut r = Rng(0x2545_F491_4F6C_DD1D);
    let mut cases: Vec<[u16; 6]> = vec![
        // 1 + 3/1024 plus 2: midway, rounded up to even (0x4202; toward zero 0x4201)
        [0x3C03, 0x4000, 0, 0, 0, 0],
        [0x7BFF, 0x7BFF, 0x7BFF, 0x7BFF, 0x7BFF, 0x7BFF],
        [0x0001, 0x8001, 0x0001, 0x0001, 0x0001, 0x0001],
        [0x3555, 0x3555, 0x8000, 0x3C00, 0x3C00, 0x0400],
    ];
    // Fused sums whose rounding to f32 and then to a half differs from the exact rounding.
    let twice = |a: u16, b: u16, c: u16| {
        let s = f32_of(a) * f32_of(b) + f32_of(c);
        f16_nearest_even(s.to_bits())
    };
    let mut hard = 0;
    for _ in 0..4_000_000 {
        if hard == 40 {
            break;
        }
        let (a, b) = (r.half() & 0x3FFF | 0x3000, r.half() & 0x3FFF | 0x3000);
        let c = r.half() & 0x7FFF | 0x5000;
        let c = c.min(0x7000) | (r.next() as u16 & 0x8000);
        let exact = round((fixed(a) >> 24) * (fixed(b) >> 24) + fixed(c));
        if twice(a, b, c) != exact {
            cases.push([a, b, c, r.half(), r.half(), r.half()]);
            hard += 1;
        }
    }
    assert_eq!(hard, 40, "too few fused sums that round twice wrongly");
    for _ in 0..300 {
        cases.push([r.half(), r.half(), r.half(), r.half(), r.half(), r.half()]);
    }
    for [a, b, c, ah, bh, ch] in cases {
        let f = f32::from_bits(r.next()) % 70000.0;
        let f = if f.is_finite() { f } else { 1.5 };
        let pack = |lo: u16, hi: u16| u32::from(lo) | u32::from(hi) << 16;
        let got = run(pack(a, ah), pack(b, bh), pack(c, ch), f.to_bits());
        let fma = |a: u16, b: u16, c: u16| round((fixed(a) >> 24) * (fixed(b) >> 24) + fixed(c));
        let wanted = [
            round(fixed(a) + fixed(b)),
            round((fixed(a) >> 24) * (fixed(b) >> 24)),
            f16_nearest_even(f.to_bits()),
        ];
        for (k, w) in wanted.iter().enumerate() {
            assert_eq!(got[k] & 0xFFFF, u32::from(*w), "op {k} of {a:#x} {b:#x} ({f})");
        }
        let pk = pack(fma(a, b, c), fma(ah, bh, ch));
        assert_eq!(got[3], pk, "v_pk_fma_f16 of {a:#x} {b:#x} {c:#x} / {ah:#x} {bh:#x} {ch:#x}");
    }
}

/// The native path is much shorter than the exact spelling (that it becomes an `OpFConvert`
/// to a 16-bit float is `xl-spirv`'s test).
#[test]
fn native_rounding_is_a_conversion_not_a_spelling() {
    let words = [
        vmov(0),
        0x3C03_3C03,
        vmov(1),
        0x4000_4000,
        vmov(2),
        0x4400_4400,
        0x32 << 25 | 3 << 17 | 1 << 9 | 0x100,
        0xCC0E_4007,
        0x1800_0000 | 0x102 << 18 | 0x101 << 9 | 0x100,
        0xF800_180F,
        0x0707_0703,
        S_ENDPGM,
    ];
    let size = |mode: F16Round| {
        let was = TEST_F16_ROUND.replace(Some(mode));
        let l = lower_pixel(&words, 0x2, vec![], vec![], None, |_: &str, _: &[u64]| None);
        TEST_F16_ROUND.set(was);
        let l = l.expect("lower");
        l.dxil.len()
    };
    // About the size of the host's plain conversion (one call per result, toward zero).
    let (host, native, exact) = (size(F16Round::Host), size(F16Round::Native), size(F16Round::Exact));
    assert!(native <= host + 64 && native < exact, "host {host} bytes, native {native}, exact {exact}");
}
