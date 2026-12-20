//! Fixed-width two's-complement multi-limb polynomials, and the exact arithmetic of the
//! big-integer NTRUSolve on them: the field norm, the lift, and the products and subtractions of
//! the Babai reduction.
//!
//! A polynomial is one `Vec<u64>`: $`n`$ coefficients of `l` little-endian limbs each, in two's
//! complement ([`Flat`]). The levels of the field-norm tower, the unreduced and reduced
//! $`(F,G)`$ and the accumulators of the Babai reduction all take this form. A pass of the
//! reduction then costs:
//! - $`kf\bmod(x^n+1)`$ into an accumulator, by schoolbook with one- or two-limb scalars
//!   ([`mul_small_into`], about $`n^2\ell_f`$ limb products) or, for large $`n`$, by one
//!   Kronecker product whose digits are written straight into limbs ([`kron_small_into`]);
//! - $`F\leftarrow F-2^s\cdot\mathrm{acc}`$ in place ([`Flat::sub_shifted`]);
//! - the windows $`\lfloor F_i/2^s\rfloor`$ read as `i128` ([`Flat::window`]): falcon-rust's
//!   exact semantics (src/math.rs:145-150).
//!
//! **Kronecker substitution** (design.md §5.9). A polynomial $`a`$ with $`|a_i|<2^{b_a}`$ is
//! evaluated at $`2^w`$, $`A=\sum_i a_i2^{wi}`$, as one signed big integer ([`pack_flat`]). If
//! $`w\ge b_a+b_b+\lceil\log_2 n\rceil+2`$, every coefficient of the plain product $`ab`$
//! satisfies $`|c_i|<2^{w-2}`$, so $`AB=\sum_i c_i2^{wi}`$ determines the $`c_i`$ as balanced
//! base-$`2^w`$ digits, and the negacyclic fold $`r_i=c_i-c_{i+n}`$ satisfies $`|r_i|<2^{w-1}`$.
//! One big-integer product (`keygen::bignum`, Karatsuba) replaces $`n^2`$ coefficient
//! products. The digits are read with an offset: with $`O=\sum_{j<m}2^{w-1}2^{wj}`$, the integer
//! $`AB+O`$ is non-negative and its $`w`$-bit fields are exactly $`c_j+2^{w-1}\in[1,2^w)`$, with
//! no carries between fields, so $`c_j`$ is a field minus $`2^{w-1}`$ ([`fold_into`]).
//!
//! The field norm and the lift are the formulas of falcon-rust (src/polynomial.rs:257-309,
//! Szepieniec, MIT) and of the Falcon specification (Alg. 6), evaluated with Kronecker products.
//! `keygen::bigpoly` holds the same arithmetic on num-bigint's `BigInt` for the tests, which
//! compare the two.
//!
//! Every operation is exact modulo $`2^{64\ell}`$ per coefficient, and the callers size $`\ell`$
//! so that no true value overflows (see `solve::babai_reduce`). Every buffer here holds values
//! derived from the key and is wiped when dropped, with the feature `zeroize`: the limbs of a
//! [`Flat`] and of a [`SignMag`], the packed integers and their products (`keygen::bignum`) and
//! the scratch of the digits.

use zeroize::Zeroize;

use super::bignum::{Big, Limbs, add_assign, sub_assign};

/// $`n`$ coefficients of `l` limbs each, two's complement, little-endian. Wiped on drop with
/// the feature `zeroize`.
#[derive(Clone)]
pub(crate) struct Flat {
    pub(crate) n: usize,
    pub(crate) l: usize,
    pub(crate) d: Vec<u64>,
}

impl Drop for Flat {
    fn drop(&mut self) {
        crate::wipe::vec(&mut self.d);
    }
}

impl Zeroize for Flat {
    /// Wipes and empties the limbs.
    fn zeroize(&mut self) {
        crate::poly::wipe_vec(&mut self.d);
    }
}

/// The sign-extension limb of a two's-complement number.
#[inline]
fn ext(x: &[u64]) -> u64 {
    ((x[x.len() - 1] as i64) >> 63) as u64
}

/// Two's-complement negation in place.
#[inline]
fn neg_in_place(x: &mut [u64]) {
    let mut carry = 1u64;
    for w in x.iter_mut() {
        let (r, o) = (!*w).overflowing_add(carry);
        *w = r;
        carry = o as u64;
    }
}

/// The bit length of $`|x|`$ for a two's-complement $`x`$ (as `BigInt::bits`).
fn bits_abs(x: &[u64]) -> u64 {
    let neg = ext(x) != 0;
    let mut top = 0u64;
    for (k, &w) in x.iter().enumerate().rev() {
        let c = if neg { !w } else { w };
        if c != 0 {
            top = 64 * k as u64 + 64 - c.leading_zeros() as u64;
            break;
        }
    }
    if !neg {
        return top;
    }
    // x < 0: |x| = !x + 1 has the bit length of !x, plus one when !x = 2^top - 1, i.e. when the
    // low `top` bits of x are all zero (x = -2^top).
    let full = (top / 64) as usize;
    let rem = (top % 64) as u32;
    let low_zero =
        x[..full].iter().all(|&w| w == 0) && (rem == 0 || x[full] & ((1u64 << rem) - 1) == 0);
    if low_zero { top + 1 } else { top }
}

impl Flat {
    /// The zero polynomial.
    pub(crate) fn zero(n: usize, l: usize) -> Flat {
        Flat {
            n,
            l,
            d: vec![0u64; n * l],
        }
    }

    /// The polynomial `a`, one limb per coefficient.
    pub(crate) fn from_i16(a: &[i16]) -> Flat {
        let mut out = Flat::zero(a.len(), 1);
        for (w, &x) in out.d.iter_mut().zip(a) {
            *w = i64::from(x) as u64;
        }
        out
    }

    /// From big integers, every $`|a_i|<2^{64\ell-1}`$.
    pub(crate) fn from_big(a: &[Big], l: usize) -> Flat {
        let mut out = Flat::zero(a.len(), l);
        for (i, x) in a.iter().enumerate() {
            assert!(
                x.bits() < 64 * l as u64,
                "Flat::from_big: coefficient too wide"
            );
            let c = out.coeff_mut(i);
            c[..x.magnitude().len()].copy_from_slice(x.magnitude());
            if x.is_negative() {
                neg_in_place(c);
            }
        }
        out
    }

    /// Coefficient `i` as a big integer.
    pub(crate) fn coeff_big(&self, i: usize) -> Big {
        let c = self.coeff(i);
        let mut mag = Limbs::from_slice(c);
        let neg = ext(c) != 0;
        if neg {
            neg_in_place(&mut mag);
        }
        Big::from_mag(neg, mag)
    }

    #[inline]
    pub(crate) fn coeff(&self, i: usize) -> &[u64] {
        &self.d[i * self.l..(i + 1) * self.l]
    }

    #[inline]
    fn coeff_mut(&mut self, i: usize) -> &mut [u64] {
        &mut self.d[i * self.l..(i + 1) * self.l]
    }

    /// The largest bit length of $`|F_i|`$.
    pub(crate) fn max_bits(&self) -> u64 {
        (0..self.n)
            .map(|i| bits_abs(self.coeff(i)))
            .max()
            .unwrap_or(0)
    }

    /// $`\lfloor F_i/2^s\rfloor`$ as `f64`, through `i128` (the caller guarantees that the
    /// quotient fits in `i128`): falcon-rust's `i128::try_from(F >> s).unwrap() as f64`.
    pub(crate) fn window(&self, i: usize, s: u64) -> f64 {
        let x = self.coeff(i);
        let e = ext(x);
        let get = |q: usize| if q < x.len() { x[q] } else { e };
        let li = (s / 64) as usize;
        let sh = (s % 64) as u32;
        let (l0, l1, l2) = (get(li), get(li + 1), get(li + 2));
        let (lo, hi) = if sh == 0 {
            (l0, l1)
        } else {
            (
                (l0 >> sh) | (l1 << (64 - sh)),
                (l1 >> sh) | (l2 << (64 - sh)),
            )
        };
        ((((hi as u128) << 64) | lo as u128) as i128) as f64
    }

    /// The same values over `l >= self.l` limbs (sign extension).
    pub(crate) fn widen(&self, l: usize) -> Flat {
        debug_assert!(l >= self.l);
        let mut out = Flat::zero(self.n, l);
        for i in 0..self.n {
            let c = self.coeff(i);
            let e = ext(c);
            let o = out.coeff_mut(i);
            o[..self.l].copy_from_slice(c);
            o[self.l..].fill(e);
        }
        out
    }

    /// The coefficients as `i32`, if they all fit. The vector is allocated at its length, and
    /// wiped (with the feature `zeroize`) when a coefficient does not fit.
    pub(crate) fn to_i32(&self) -> Option<Vec<i32>> {
        let mut out = Vec::with_capacity(self.n);
        for i in 0..self.n {
            let c = self.coeff(i);
            let e = ext(c);
            let v = c[0] as i64;
            // The upper limbs must be the extension, and the sign of the low limb must agree.
            let fits = c[1..].iter().all(|&w| w == e) && (v < 0) == (e != 0);
            match i32::try_from(v) {
                Ok(x) if fits => out.push(x),
                _ => {
                    crate::wipe::vec(&mut out);
                    return None;
                }
            }
        }
        Some(out)
    }

    /// $`F_i\leftarrow F_i-2^s a_i`$ for every $`i`$ (modulo $`2^{64\ell}`$; exact when the
    /// true results fit).
    pub(crate) fn sub_shifted(&mut self, a: &Flat, s: u64) {
        debug_assert_eq!(self.n, a.n);
        let ls = (s / 64) as isize;
        let b = (s % 64) as u32;
        let la = a.l as isize;
        for i in 0..self.n {
            let ai = a.coeff(i);
            let ea = ext(ai);
            let get = |q: isize| -> u64 {
                if q < 0 {
                    0
                } else if q < la {
                    ai[q as usize]
                } else {
                    ea
                }
            };
            let fi = self.coeff_mut(i);
            let mut borrow = 0u64;
            for (p, w) in fi.iter_mut().enumerate() {
                let q = p as isize - ls;
                let v = if b == 0 {
                    get(q)
                } else {
                    (get(q) << b) | (get(q - 1) >> (64 - b))
                };
                let (r1, o1) = w.overflowing_sub(v);
                let (r2, o2) = r1.overflowing_sub(borrow);
                *w = r2;
                borrow = (o1 | o2) as u64;
            }
        }
    }
}

/// $`acc\mathrel{+}=a\cdot k`$ (unsigned `a`, scalar `k`), the carry propagated through `acc`
/// (modulo $`2^{64|acc|}`$).
#[inline]
fn addmul_1(acc: &mut [u64], a: &[u64], k: u64) {
    let mut carry = 0u64;
    for (w, &x) in acc.iter_mut().zip(a) {
        let v = *w as u128 + (x as u128) * (k as u128) + carry as u128;
        *w = v as u64;
        carry = (v >> 64) as u64;
    }
    for w in acc[a.len()..].iter_mut() {
        if carry == 0 {
            break;
        }
        let (r, o) = w.overflowing_add(carry);
        *w = r;
        carry = o as u64;
    }
}

/// $`acc\mathrel{-}=a\cdot k`$ (unsigned `a`, scalar `k`), the borrow propagated through `acc`
/// (modulo $`2^{64|acc|}`$).
#[inline]
fn submul_1(acc: &mut [u64], a: &[u64], k: u64) {
    let mut borrow = 0u64;
    for (w, &x) in acc.iter_mut().zip(a) {
        let prod = (x as u128) * (k as u128) + borrow as u128;
        let (r, o) = w.overflowing_sub(prod as u64);
        *w = r;
        // (2^64 - 1)^2 + 2^64 - 1 < 2^128: the high word plus 1 does not overflow.
        borrow = (prod >> 64) as u64 + o as u64;
    }
    for w in acc[a.len()..].iter_mut() {
        if borrow == 0 {
            break;
        }
        let (r, o) = w.overflowing_sub(borrow);
        *w = r;
        borrow = o as u64;
    }
}

/// A polynomial in sign-magnitude form (the multiplicand of the schoolbook product). Wiped on
/// drop with the feature `zeroize`.
pub(crate) struct SignMag {
    pub(crate) n: usize,
    pub(crate) l: usize,
    mag: Vec<u64>,
    neg: Vec<bool>,
    nonzero: Vec<bool>,
}

impl Drop for SignMag {
    fn drop(&mut self) {
        crate::wipe::vec(&mut self.mag);
        crate::wipe::vec(&mut self.neg);
        crate::wipe::vec(&mut self.nonzero);
    }
}

impl SignMag {
    pub(crate) fn from_flat(a: &Flat) -> SignMag {
        let bits = a.max_bits();
        let l = (bits.div_ceil(64) as usize).max(1);
        debug_assert!(l <= a.l);
        let mut mag = vec![0u64; a.n * l];
        let mut neg = vec![false; a.n];
        let mut nonzero = vec![false; a.n];
        let mut tmp = Limbs::zeroed(a.l);
        for i in 0..a.n {
            let c = a.coeff(i);
            let negative = ext(c) != 0;
            tmp.copy_from_slice(c);
            if negative {
                neg_in_place(&mut tmp);
            }
            // |a_i| has at most `bits` bits: its limbs above `l` are zero.
            mag[i * l..(i + 1) * l].copy_from_slice(&tmp[..l]);
            neg[i] = negative;
            nonzero[i] = tmp.iter().any(|&w| w != 0);
        }
        SignMag {
            n: a.n,
            l,
            mag,
            neg,
            nonzero,
        }
    }
}

/// `acc` (with `acc.l >= f.l + 3`) $`\leftarrow kf\bmod(x^n+1)`$ by schoolbook.
pub(crate) fn mul_small_into(acc: &mut Flat, k: &[i128], f: &SignMag) {
    let n = f.n;
    debug_assert!(acc.n == n && k.len() == n && acc.l >= f.l + 3);
    acc.d.fill(0);
    let la = acc.l;
    for (i, &ki) in k.iter().enumerate() {
        if ki == 0 {
            continue;
        }
        let km = ki.unsigned_abs();
        let (k0, k1) = (km as u64, (km >> 64) as u64);
        for j in 0..n {
            if !f.nonzero[j] {
                continue;
            }
            let fj = &f.mag[j * f.l..(j + 1) * f.l];
            let mut idx = i + j;
            // x^n = -1: the wrapped terms change sign.
            let mut negative = (ki < 0) ^ f.neg[j];
            if idx >= n {
                idx -= n;
                negative = !negative;
            }
            let c = &mut acc.d[idx * la..(idx + 1) * la];
            if negative {
                submul_1(c, fj, k0);
                if k1 != 0 {
                    submul_1(&mut c[1..], fj, k1);
                }
            } else {
                addmul_1(c, fj, k0);
                if k1 != 0 {
                    addmul_1(&mut c[1..], fj, k1);
                }
            }
        }
    }
}

/// $`\lceil\log_2 n\rceil`$ for $`n\ge1`$.
pub(crate) fn ceil_log2(n: usize) -> u64 {
    (usize::BITS - (n.max(1) - 1).leading_zeros()) as u64
}

/// The Kronecker width for a product whose coefficients are sums of at most `terms` products
/// of a `ba`-bit and a `bb`-bit integer: $`|c|<2^{w-2}`$.
pub(crate) fn kron_width(ba: u64, bb: u64, terms: usize) -> u64 {
    ba + bb + ceil_log2(terms) + 2
}

/// ORs the 64-bit limbs `limbs` (little-endian) into `buf` at bit offset `off`.
#[inline]
pub(crate) fn place(buf: &mut [u64], off: u64, limbs: impl Iterator<Item = u64>) {
    let li = (off / 64) as usize;
    let sh = (off % 64) as u32;
    for (j, d) in limbs.enumerate() {
        if sh == 0 {
            buf[li + j] |= d;
        } else {
            buf[li + j] |= d << sh;
            let hi = d >> (64 - sh);
            if hi != 0 {
                buf[li + j + 1] |= hi;
            }
        }
    }
}

/// $`\sum_jx_{s+jt}2^{wj}`$ for the two's-complement coefficients $`x_s,x_{s+t},\dots`$
/// (`start` $`=s`$, `step` $`=t`$), each $`|x_i|<2^w`$: the positive and the negative
/// coefficients are packed apart and subtracted.
pub(crate) fn pack_flat_strided(x: &Flat, start: usize, step: usize, w: u64) -> Big {
    let len = (x.n - start).div_ceil(step);
    let nlimbs = ((len as u64 * w) / 64 + 2) as usize;
    let mut pos = Limbs::zeroed(nlimbs);
    let mut neg = Limbs::zeroed(nlimbs);
    let mut tmp = Limbs::zeroed(x.l);
    for (j, i) in (start..x.n).step_by(step).enumerate() {
        let c = x.coeff(i);
        let off = j as u64 * w;
        if ext(c) == 0 {
            let top = c.iter().rposition(|&v| v != 0).map_or(0, |t| t + 1);
            place(&mut pos, off, c[..top].iter().copied());
        } else {
            tmp.copy_from_slice(c);
            neg_in_place(&mut tmp);
            let top = tmp.iter().rposition(|&v| v != 0).map_or(0, |t| t + 1);
            place(&mut neg, off, tmp[..top].iter().copied());
        }
    }
    Big::from_difference(pos, neg)
}

/// $`\sum_ix_i2^{wi}`$ for two's-complement coefficients with $`|x_i|<2^w`$.
pub(crate) fn pack_flat(x: &Flat, w: u64) -> Big {
    pack_flat_strided(x, 0, 1, w)
}

/// $`\sum_ia_i2^{wi}`$ for `i128` coefficients with $`|a_i|<2^w`$.
pub(crate) fn pack_i128(a: &[i128], w: u64) -> Big {
    let nlimbs = ((a.len() as u64 * w) / 64 + 3) as usize;
    let mut pos = Limbs::zeroed(nlimbs);
    let mut neg = Limbs::zeroed(nlimbs);
    for (i, &x) in a.iter().enumerate() {
        if x == 0 {
            continue;
        }
        let m = x.unsigned_abs();
        let limbs = [m as u64, (m >> 64) as u64];
        let len = if limbs[1] == 0 { 1 } else { 2 };
        let buf = if x > 0 { &mut pos } else { &mut neg };
        place(buf, i as u64 * w, limbs[..len].iter().copied());
    }
    Big::from_difference(pos, neg)
}

/// The offset $`O=\sum_{j<m}2^{w-1}2^{wj}`$.
pub(crate) fn digit_offset(w: u64, m: usize) -> Limbs {
    let nlimbs = ((m as u64 * w) / 64 + 1) as usize;
    let mut buf = Limbs::zeroed(nlimbs);
    for j in 0..m as u64 {
        let b = j * w + (w - 1);
        buf[(b / 64) as usize] |= 1u64 << (b % 64);
    }
    buf
}

/// Packed operands of the Kronecker path, cached for the current width.
pub(crate) struct KronCache {
    w: u64,
    packed: Big,
}

/// `acc` $`\leftarrow kf\bmod(x^n+1)`$ by one Kronecker product, the digits written straight
/// into limbs. `f_bits` is the largest bit length of $`f`$.
pub(crate) fn kron_small_into(
    acc: &mut Flat,
    k: &[i128],
    f: &Flat,
    f_bits: u64,
    cache: &mut Option<KronCache>,
) {
    let n = f.n;
    let kb = k
        .iter()
        .map(|&x| 128 - x.unsigned_abs().leading_zeros() as u64)
        .max()
        .unwrap_or(0);
    let w = kron_width(kb, f_bits, n);
    debug_assert!(w < 64 * acc.l as u64);
    if cache.as_ref().is_none_or(|c| c.w != w) {
        *cache = Some(KronCache {
            w,
            packed: pack_flat(f, w),
        });
    }
    let pf = &cache.as_ref().expect("cache").packed;
    fold_into(&Big::mul(&pack_i128(k, w), pf), w, 2 * n - 1, acc);
}

/// `out` $`\leftarrow`$ the negacyclic fold $`r_i=c_i-c_{i+m}`$ of the `digits` balanced digits
/// $`c_j`$ of $`p=\sum_jc_j2^{wj}`$ ($`|c_j|<2^{w-2}`$, $`m`$ = `out.n`,
/// $`m\le`$ `digits` $`\le2m`$, $`64\,\ell>w`$), written straight into limbs: the digits
/// $`c_j+2^{w-1}`$ are the $`w`$-bit fields of $`p+O`$, with no carries between fields (module
/// documentation).
pub(crate) fn fold_into(p: &Big, w: u64, digits: usize, out: &mut Flat) {
    let m = out.n;
    debug_assert!(m <= digits && digits <= 2 * m);
    let offset = digit_offset(w, digits);
    // t = p + O >= 0.
    let mut t = Limbs::zeroed(p.magnitude().len().max(offset.len()) + 1);
    t[..offset.len()].copy_from_slice(&offset);
    let c = if p.is_negative() {
        sub_assign(&mut t, p.magnitude())
    } else {
        add_assign(&mut t, p.magnitude())
    };
    debug_assert_eq!(c, 0, "Kronecker digit bound violated");
    let la = out.l;
    debug_assert!(64 * la as u64 > w);
    let mut tmp = Limbs::zeroed(la);
    for j in 0..digits {
        read_digit(&t, j as u64 * w, w, &mut tmp);
        let i = if j < m { j } else { j - m };
        let c = &mut out.d[i * la..(i + 1) * la];
        if j < m {
            c.copy_from_slice(&tmp);
        } else {
            // modulo 2^(64 l), two's complement
            sub_assign(c, &tmp);
        }
    }
}

/// The field norm $`N(f)(y)=f_e(y)^2-y\,f_o(y)^2\bmod(y^{n/2}+1)`$, where
/// $`f(x)=f_e(x^2)+x\,f_o(x^2)`$, so that $`N(f)(x^2)=f(x)f(-x)`$ (falcon-rust
/// src/polynomial.rs:257-279, and Falcon spec. eq. 3.25): two Kronecker squares. `f.n` is a power
/// of two, at least 2.
pub(crate) fn field_norm(f: &Flat) -> Flat {
    let n = f.n;
    assert!(n >= 2 && n.is_power_of_two());
    let m = n / 2;
    let b = f.max_bits();
    // Coefficients of fe^2 - y fo^2 (before folding) are sums of at most 2m = n products.
    let w = kron_width(b, b, n);
    let pe = pack_flat_strided(f, 0, 2, w);
    let po = pack_flat_strided(f, 1, 2, w);
    let p = Big::sub(&Big::sqr(&pe), &Big::sqr(&po).shl(w));
    // fe^2 has degree <= 2m - 2 and y fo^2 degree <= 2m - 1: 2m digits, folded mod y^m + 1,
    // each below 2^(w - 1) in absolute value.
    let mut out = Flat::zero(m, (w / 64 + 1) as usize);
    fold_into(&p, w, 2 * m, &mut out);
    out
}

/// The lift of NTRUSolve on limbs: $`F(x)=F'(x^2)g(-x)`$ and $`G(x)=G'(x^2)f(-x)`$ modulo
/// $`x^n+1`$ (falcon-rust src/math.rs:1264-1271, with `lift_next_cyclotomic` and
/// `galois_adjoint`, src/polynomial.rs:281-309), as half-size Kronecker products: with
/// $`g=g_e(x^2)+x\,g_o(x^2)`$, $`F'(x^2)g(-x)=[F'g_e](x^2)-x[F'g_o](x^2)`$, the digits written
/// into limbs with `headroom` spare bits per coefficient (for the Babai reduction).
pub(crate) fn lift(pf: &Flat, pg: &Flat, f: &Flat, g: &Flat, headroom: u64) -> (Flat, Flat) {
    (lift_one(pf, g, headroom), lift_one(pg, f, headroom))
}

fn lift_one(pp: &Flat, a: &Flat, headroom: u64) -> Flat {
    let m = pp.n;
    let n = 2 * m;
    assert_eq!(a.n, n);
    let w = pp.max_bits() + a.max_bits() + ceil_log2(m) + 2;
    let l = ((w + headroom) / 64 + 1) as usize;
    let pk = pack_flat(pp, w);
    let mut even = Flat::zero(m, l);
    let mut odd = Flat::zero(m, l);
    fold_into(
        &Big::mul(&pk, &pack_flat_strided(a, 0, 2, w)),
        w,
        2 * m - 1,
        &mut even,
    );
    fold_into(
        &Big::mul(&pk, &pack_flat_strided(a, 1, 2, w)),
        w,
        2 * m - 1,
        &mut odd,
    );
    let mut out = Flat::zero(n, l);
    for i in 0..m {
        out.coeff_mut(2 * i).copy_from_slice(even.coeff(i));
        let o = out.coeff_mut(2 * i + 1);
        o.copy_from_slice(odd.coeff(i));
        neg_in_place(o);
    }
    out
}

/// The digit $`c=v-2^{w-1}`$ of the field $`v`$ = bits `[off, off + w)` of `limbs`, in two's
/// complement over `out.len()` limbs ($`64|out|>w`$): flip bit $`w-1`$ of $`v`$, then
/// sign-extend from it.
fn read_digit(limbs: &[u64], off: u64, w: u64, out: &mut [u64]) {
    let li = (off / 64) as usize;
    let sh = (off % 64) as u32;
    let get = |i: usize| -> u64 { limbs.get(i).copied().unwrap_or(0) };
    let full = (w / 64) as usize;
    let rem = (w % 64) as u32;
    let nl = full + (rem != 0) as usize;
    for (q, o) in out.iter_mut().enumerate().take(nl) {
        let lo = get(li + q) >> sh;
        let hi = if sh == 0 {
            0
        } else {
            get(li + q + 1) << (64 - sh)
        };
        *o = lo | hi;
    }
    if rem != 0 {
        out[full] &= (1u64 << rem) - 1;
    }
    // Flip bit w - 1, then sign-extend from it.
    let tb = w - 1;
    let (tl, tbit) = ((tb / 64) as usize, (tb % 64) as u32);
    out[tl] ^= 1u64 << tbit;
    let neg = (out[tl] >> tbit) & 1 == 1;
    if neg {
        if tbit < 63 {
            out[tl] |= !0u64 << (tbit + 1);
        }
        for o in out[tl + 1..].iter_mut() {
            *o = !0;
        }
    } else {
        for o in out[nl.max(tl + 1)..].iter_mut() {
            *o = 0;
        }
    }
}

/// Conversions to and from num-bigint's `BigInt`, for the tests' oracles.
#[cfg(test)]
impl Flat {
    /// From big integers, every $`|a_i|<2^{64\ell-1}`$.
    pub(crate) fn from_num(a: &[num_bigint::BigInt], l: usize) -> Flat {
        let bigs: Vec<Big> = a
            .iter()
            .map(super::bignum::tests_support::from_num)
            .collect();
        Flat::from_big(&bigs, l)
    }

    /// From big integers, over enough limbs for the widest.
    pub(crate) fn from_num_auto(a: &[num_bigint::BigInt]) -> Flat {
        let bits = a.iter().map(|x| x.bits()).max().unwrap_or(0);
        Flat::from_num(a, (bits / 64 + 1) as usize)
    }

    /// To big integers.
    pub(crate) fn to_num(&self) -> Vec<num_bigint::BigInt> {
        (0..self.n)
            .map(|i| super::bignum::tests_support::to_num(&self.coeff_big(i)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keygen::bigpoly;
    use num_bigint::BigInt;

    struct Mix(u64);
    impl Mix {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        fn big(&mut self, bits: u64) -> BigInt {
            let limbs: Vec<u64> = (0..bits.div_ceil(64)).map(|_| self.next()).collect();
            let m = bigpoly::biguint_from_limbs(&limbs) >> (limbs.len() as u64 * 64 - bits);
            let x = BigInt::from(m);
            if self.next() & 1 == 1 { -x } else { x }
        }
        fn k(&mut self, bits: u32) -> i128 {
            let v = (((self.next() as u128) << 64) | self.next() as u128) >> (128 - bits);
            if self.next() & 1 == 1 {
                -(v as i128)
            } else {
                v as i128
            }
        }
    }

    #[test]
    fn round_trip_bits_and_windows() {
        let mut r = Mix(1);
        let mut vals: Vec<BigInt> = (0..200).map(|i| r.big(1 + (i * 7) % 300)).collect();
        for e in [0u64, 1, 63, 64, 65, 127, 128, 200] {
            vals.push(-(BigInt::from(1u8) << e));
            vals.push(BigInt::from(1u8) << e);
            vals.push((BigInt::from(1u8) << e) - 1u8);
            vals.push(-((BigInt::from(1u8) << e) - 1u8));
        }
        let fl = Flat::from_num(&vals, 6);
        assert_eq!(fl.to_num(), vals);
        for (i, v) in vals.iter().enumerate() {
            assert_eq!(bits_abs(fl.coeff(i)), v.bits(), "bits of {v}");
            for s in [0u64, 1, 50, 64, 100, 190, 250, 383] {
                let q: BigInt = v >> s; // floor
                if q.bits() < 127 {
                    let expect = i128::try_from(&q).unwrap() as f64;
                    assert_eq!(fl.window(i, s), expect, "window {v} >> {s}");
                }
            }
        }
    }

    #[test]
    fn sub_shifted_matches_bigint() {
        let mut r = Mix(2);
        for &(bf, ba, la) in &[(100u64, 60u64, 2usize), (400, 200, 5), (900, 64, 3)] {
            let n = 8;
            let fv: Vec<BigInt> = (0..n).map(|_| r.big(bf)).collect();
            let av: Vec<BigInt> = (0..n).map(|_| r.big(ba)).collect();
            for s in [0u64, 1, 63, 64, 77, 200] {
                let lf = ((bf.max(ba + s) + 2) / 64 + 2) as usize;
                let mut fl = Flat::from_num(&fv, lf);
                fl.sub_shifted(&Flat::from_num(&av, la), s);
                let expect: Vec<BigInt> = fv.iter().zip(&av).map(|(x, y)| x - (y << s)).collect();
                assert_eq!(fl.to_num(), expect, "s {s}");
            }
        }
    }

    #[test]
    fn products_match_bigint() {
        let mut r = Mix(3);
        for logn in 0..=7u32 {
            let n = 1usize << logn;
            for &(kb, fb) in &[
                (1u32, 3u64),
                (53, 40),
                (64, 64),
                (65, 300),
                (106, 20),
                (126, 1000),
            ] {
                let k: Vec<i128> = (0..n).map(|_| r.k(kb)).collect();
                let f: Vec<BigInt> = (0..n).map(|_| r.big(fb)).collect();
                let expect = bigpoly::mul_small(&k, &f);
                let ff = Flat::from_num_auto(&f);
                let sm = SignMag::from_flat(&ff);
                let mut acc = Flat::zero(n, sm.l + 3);
                mul_small_into(&mut acc, &k, &sm);
                assert_eq!(
                    acc.to_num(),
                    expect,
                    "schoolbook logn {logn} kb {kb} fb {fb}"
                );
                let mut acc2 = Flat::zero(n, sm.l + 3);
                let mut cache = None;
                kron_small_into(&mut acc2, &k, &ff, ff.max_bits(), &mut cache);
                assert_eq!(
                    acc2.to_num(),
                    expect,
                    "kronecker logn {logn} kb {kb} fb {fb}"
                );
            }
        }
    }

    /// The field norm and the lift on limbs equal num-bigint's.
    #[test]
    fn field_norm_and_lift_match_bigint() {
        let mut r = Mix(4);
        for logn in 1..=7u32 {
            let n = 1usize << logn;
            for &b in &[1u64, 9, 61, 64, 200, 700] {
                let f: Vec<BigInt> = (0..n).map(|_| r.big(b)).collect();
                let ff = Flat::from_num_auto(&f);
                assert_eq!(
                    field_norm(&ff).to_num(),
                    bigpoly::field_norm(&f),
                    "norm logn {logn} b {b}"
                );
            }
            let m = n / 2;
            for &(bp, ba) in &[(3u64, 2u64), (40, 20), (300, 100)] {
                let fp: Vec<BigInt> = (0..m).map(|_| r.big(bp)).collect();
                let gp: Vec<BigInt> = (0..m).map(|_| r.big(bp)).collect();
                let f: Vec<BigInt> = (0..n).map(|_| r.big(ba)).collect();
                let g: Vec<BigInt> = (0..n).map(|_| r.big(ba)).collect();
                let (ef, eg) = bigpoly::lift(&fp, &gp, &f, &g);
                let (lf, lg) = lift(
                    &Flat::from_num_auto(&fp),
                    &Flat::from_num_auto(&gp),
                    &Flat::from_num_auto(&f),
                    &Flat::from_num_auto(&g),
                    160,
                );
                assert_eq!((lf.to_num(), lg.to_num()), (ef, eg), "lift logn {logn}");
            }
        }
    }

    /// `to_i32` accepts exactly the values of `i32`.
    #[test]
    fn to_i32_bounds() {
        let vals = [
            BigInt::from(i32::MAX),
            BigInt::from(i32::MIN),
            BigInt::from(0),
            BigInt::from(-1),
        ];
        let fl = Flat::from_num(&vals, 2);
        assert_eq!(fl.to_i32(), Some(vec![i32::MAX, i32::MIN, 0, -1]));
        for v in [
            BigInt::from(i32::MAX) + 1,
            BigInt::from(i32::MIN) - 1,
            BigInt::from(1u64 << 40),
            -(BigInt::from(1u8) << 100u32),
        ] {
            assert_eq!(
                Flat::from_num(std::slice::from_ref(&v), 3).to_i32(),
                None,
                "{v}"
            );
        }
    }
}
