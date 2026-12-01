//! Division and square root of `f64` values in constant time, with the results of the IEEE-754
//! operations.
//!
//! Division and square root are not data-independent instructions on every processor, and Arm's
//! DIT does not cover them. These versions compute with integers only, a fixed number of steps,
//! and round to nearest with ties to even as IEEE-754 does, so that they return exactly what
//! `x / y` and `x.sqrt()` return for the values they accept. Port of fn-dsa-sign 0.4.0's emulated
//! floating point (Thomas Pornin, The Unlicense, see `NOTICE`): `FLR::make` and `FLR::make_z`
//! (flr_emu.rs:209-226), `FLR::set_div` (:601-657) and `FLR::sqrt` (:664-719).
//!
//! Domain, as fn-dsa's: finite normal operands (a zero dividend and a zero radicand are fine),
//! a nonzero divisor, a non-negative radicand, and a quotient in the normal range. Subnormal
//! values, infinities and NaNs are not supported (the tests `div_matches_native` and
//! `sqrt_matches_native` compare with the processor on random and on constructed values).

/// The 52 bits of the mantissa field.
const M52: u64 = 0x000F_FFFF_FFFF_FFFF;

/// The value of sign `s`, exponent `e` and mantissa `m` in $`[2^{54},2^{55})`$ whose two low bits
/// are a guard bit and a sticky bit: drops them and rounds to nearest, ties to even (the table
/// `0xC8` holds the rounding increment for the three low bits). fn-dsa `FLR::make`.
#[inline(always)]
const fn make(s: u64, e: i32, m: u64) -> u64 {
    let cc = (0xC8u64 >> ((m as u32) & 7)) & 1;
    (s << 63)
        .wrapping_add(((e + 1076) as u64) << 52)
        .wrapping_add(m >> 2)
        .wrapping_add(cc)
}

/// [`make`] for `m` either 0 or in $`[2^{54},2^{55})`$, which sets the exponent of a zero
/// mantissa to 0. fn-dsa `FLR::make_z`.
#[inline(always)]
const fn make_z(s: u64, e: i32, m: u64) -> u64 {
    let t = ((m >> 54) as u32).wrapping_neg();
    let e = ((e + 1076) as u32) & t;
    let cc = (0xC8u64 >> ((m as u32) & 7)) & 1;
    (s << 63)
        .wrapping_add((e as u64) << 52)
        .wrapping_add(m >> 2)
        .wrapping_add(cc)
}

/// `x / y` in constant time (fn-dsa `FLR::set_div`): a 55-step restoring division of the
/// mantissas, a sticky bit, then [`make`].
#[inline(never)]
pub(crate) fn div(x: f64, y: f64) -> f64 {
    let (xb, yb) = (x.to_bits(), y.to_bits());
    let mut xu = (xb & M52) | (1u64 << 52);
    let yu = (yb & M52) | (1u64 << 52);
    let mut q = 0u64;
    for _ in 0..55 {
        let b = (xu.wrapping_sub(yu) >> 63).wrapping_sub(1);
        xu -= b & yu;
        q |= b & 1;
        xu <<= 1;
        q <<= 1;
    }
    q |= (xu | xu.wrapping_neg()) >> 63;
    let es = ((q >> 55) as u32) & 1;
    q = (q >> es) | (q & 1);
    let ex = ((xb >> 52) as i32) & 0x7FF;
    let ey = ((yb >> 52) as i32) & 0x7FF;
    let e = ex - ey - 55 + (es as i32);
    let s = (xb ^ yb) >> 63;
    // A zero dividend: quotient 0 with exponent -1076 and a positive sign.
    let dz = (ex - 1) >> 16;
    let e = e ^ (dz & (e ^ -1076));
    let dm = !((dz as i64) as u64);
    let s = s & dm;
    q &= dm;
    f64::from_bits(make(s, e, q))
}

/// `x.sqrt()` in constant time, for `x >= 0` (fn-dsa `FLR::sqrt`): a 54-step bit-by-bit square
/// root of the mantissa, a sticky bit, then [`make_z`].
#[inline(never)]
pub(crate) fn sqrt(x: f64) -> f64 {
    let xb = x.to_bits();
    let mut xu = (xb & M52) | (1u64 << 52);
    let ex = ((xb >> 52) as u32) & 0x7FF;
    let mut e = (ex as i32) - 1023;
    xu = xu.wrapping_add(((-(e & 1) as i64) as u64) & xu);
    e >>= 1;
    xu <<= 1;
    let mut q = 0u64;
    let mut s = 0u64;
    let mut r = 1u64 << 53;
    for _ in 0..54 {
        let t = s + r;
        let b = (xu.wrapping_sub(t) >> 63).wrapping_sub(1);
        s += (r << 1) & b;
        xu -= t & b;
        q += r & b;
        xu <<= 1;
        r >>= 1;
    }
    q <<= 1;
    q |= (xu | xu.wrapping_neg()) >> 63;
    e -= 54;
    // A zero radicand: clear the mantissa that the loop computed for it.
    q &= (((ex + 0x7FF) >> 11) as u64).wrapping_neg();
    f64::from_bits(make_z(0, e, q))
}

/// `x / y`: [`div`] with the feature `constant-time`, the processor's division without it (the
/// same bits). For the key's values (the expansion of a key and the checks of key generation).
#[inline(always)]
pub(crate) fn div_secret(x: f64, y: f64) -> f64 {
    if cfg!(feature = "constant-time") {
        div(x, y)
    } else {
        x / y
    }
}

/// `x.sqrt()`: [`sqrt`] with the feature `constant-time`, the processor's square root without it
/// (the same bits).
#[inline(always)]
pub(crate) fn sqrt_secret(x: f64) -> f64 {
    if cfg!(feature = "constant-time") {
        sqrt(x)
    } else {
        x.sqrt()
    }
}

/// `1.0 / y` for `y >= 0`: [`div_secret`], and `+inf` for `y = 0` as the processor returns, with a
/// mask (the constant-time division is not defined at 0).
#[inline(always)]
pub(crate) fn recip_secret(y: f64) -> f64 {
    let zero = (((y.to_bits() << 1) == 0) as u64).wrapping_neg();
    let r = div_secret(1.0, f64::from_bits(y.to_bits() | (zero & 1.0f64.to_bits())));
    f64::from_bits((r.to_bits() & !zero) | (zero & f64::INFINITY.to_bits()))
}

#[cfg(test)]
mod tests {
    use super::{div, sqrt};
    use crate::prng::{Prng, Shake256Prng};

    /// A normal `f64` with a random sign, a random mantissa and an exponent in
    /// $`[-e_{\max},e_{\max}]`$.
    fn random_normal(prng: &mut Shake256Prng, emax: i64) -> f64 {
        let r = prng.next_u64();
        let e = (prng.next_u64() % (2 * emax as u64 + 1)) as i64 - emax;
        f64::from_bits((r & (1 << 63)) | (((e + 1023) as u64) << 52) | (r & super::M52))
    }

    fn check_div(x: f64, y: f64) {
        assert_eq!(div(x, y).to_bits(), (x / y).to_bits(), "{x:e} / {y:e}");
    }

    fn check_sqrt(x: f64) {
        assert_eq!(sqrt(x).to_bits(), x.sqrt().to_bits(), "sqrt({x:e})");
    }

    /// Random operands, operands whose quotient is exact, mantissas at both ends of their
    /// range, and quotients next to a rounding boundary (`x = y (1 + j 2^-53)` for small `j`,
    /// whose quotients fall on, or one unit beside, a tie).
    #[test]
    fn div_matches_native() {
        let mut prng = Shake256Prng::new(b"ctf64 div");
        for _ in 0..200_000 {
            check_div(random_normal(&mut prng, 300), random_normal(&mut prng, 300));
        }
        for _ in 0..20_000 {
            let y = random_normal(&mut prng, 100);
            let k = (prng.next_u64() >> 40) as f64 + 1.0;
            check_div(y * k, y);
            check_div(y * k, k);
            for j in -4i64..=4 {
                let x = y * (1.0 + j as f64 * f64::EPSILON / 2.0);
                check_div(x, y);
                check_div(y, x);
            }
        }
        let edges = [
            1.0,
            1.5,
            2.0 - f64::EPSILON,
            1.0 + f64::EPSILON,
            3.0,
            7.0,
            1e-300,
            1e300,
        ];
        for &x in &edges {
            for &y in &edges {
                // Only quotients in the normal range (1e-300 / 1e300 underflows).
                if (x / y).is_normal() {
                    check_div(x, y);
                    check_div(-x, y);
                    check_div(x, -y);
                }
            }
            check_div(0.0, x);
        }
    }

    /// Random radicands (both parities of the exponent), perfect squares, and squares of
    /// values next to a rounding boundary.
    #[test]
    fn sqrt_matches_native() {
        let mut prng = Shake256Prng::new(b"ctf64 sqrt");
        for _ in 0..200_000 {
            check_sqrt(random_normal(&mut prng, 600).abs());
        }
        for _ in 0..20_000 {
            let r = random_normal(&mut prng, 200).abs();
            check_sqrt(r * r);
            let k = ((prng.next_u64() >> 38) + 1) as f64;
            check_sqrt(k * k);
            for j in 1i64..=4 {
                let x = r * r * (1.0 + j as f64 * f64::EPSILON);
                check_sqrt(x);
            }
        }
        for x in [
            0.0,
            1.0,
            2.0,
            4.0,
            2.0 - f64::EPSILON,
            1.0 + f64::EPSILON,
            1e-300,
            1e300,
        ] {
            check_sqrt(x);
        }
    }

    #[test]
    fn recip_of_zero_is_infinite() {
        assert_eq!(super::recip_secret(0.0), f64::INFINITY);
        assert_eq!(super::recip_secret(4.0).to_bits(), 0.25f64.to_bits());
        assert_eq!(super::recip_secret(3.0).to_bits(), (1.0f64 / 3.0).to_bits());
    }

    /// The same over 10^9 random operands each (`NTRU_TRAPDOOR_LONG=1 cargo test --release --
    /// --ignored ctf64`, 220 s on an Apple M4).
    #[test]
    #[ignore]
    fn ctf64_long() {
        if std::env::var("NTRU_TRAPDOOR_LONG").is_err() {
            return;
        }
        let mut prng = Shake256Prng::new(b"ctf64 long");
        for _ in 0..1_000_000_000u64 {
            check_div(random_normal(&mut prng, 500), random_normal(&mut prng, 500));
            check_sqrt(random_normal(&mut prng, 1000).abs());
        }
    }
}
