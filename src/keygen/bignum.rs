//! Big integers for the big-integer NTRUSolve, in buffers that are wiped before they are freed
//! (the feature `zeroize`).
//!
//! num-bigint cannot wipe its buffers: every product, sum and quotient leaves its digits in freed
//! memory, and so did the field norms, resultants and Bézout coefficients of every key that the
//! solver computed up to 0.2.1. Here a magnitude is a [`Limbs`], a vector of 64-bit limbs that
//! is allocated once at its final length, never grows, and is wiped when dropped, and every
//! scratch buffer of an operation is one too. The algorithms are textbook: schoolbook and
//! Karatsuba products and squares (Knuth, TAOCP vol. 2, 3rd ed., §4.3.3), and long division with
//! two-limb quotient estimates (Algorithm D of §4.3.1, in the form of Hacker's Delight, 2nd ed.,
//! §9-2). The results are exact, so that the solver returns the same solutions as before. They
//! run in variable time, as num-bigint's did: the constant-time solver is `keygen::rns`.

use core::cmp::Ordering;
use core::ops::{Deref, DerefMut};

/// Operands with at least this many limbs, in the shorter one, are multiplied by Karatsuba's
/// method, and smaller ones by the schoolbook method.
const KARATSUBA_MUL: usize = 32;
/// The same for squares.
const KARATSUBA_SQR: usize = 48;

/// Little-endian 64-bit limbs in a buffer that is wiped on drop with the feature `zeroize`. A
/// buffer is allocated at its final length and never grows, so that no reallocation frees a copy
/// of its limbs: shrinking keeps the buffer, and the drop wipes all of it.
pub(crate) struct Limbs(Vec<u64>);

impl Limbs {
    /// `len` zero limbs.
    pub(crate) fn zeroed(len: usize) -> Limbs {
        Limbs(vec![0; len])
    }

    /// A copy of `s`.
    pub(crate) fn from_slice(s: &[u64]) -> Limbs {
        let mut v = Vec::with_capacity(s.len());
        v.extend_from_slice(s);
        Limbs(v)
    }

    /// Drops the zero limbs at the top. The buffer stays, and so do the values above the new
    /// length until the drop wipes them.
    pub(crate) fn normalize(&mut self) {
        while self.0.last() == Some(&0) {
            self.0.pop();
        }
    }
}

impl Drop for Limbs {
    fn drop(&mut self) {
        crate::wipe::vec(&mut self.0);
    }
}

impl Clone for Limbs {
    fn clone(&self) -> Limbs {
        Limbs::from_slice(&self.0)
    }
}

impl Deref for Limbs {
    type Target = [u64];

    fn deref(&self) -> &[u64] {
        &self.0
    }
}

impl DerefMut for Limbs {
    fn deref_mut(&mut self) -> &mut [u64] {
        &mut self.0
    }
}

/// Compares two magnitudes without zero limbs at the top.
fn cmp_mag(a: &[u64], b: &[u64]) -> Ordering {
    a.len()
        .cmp(&b.len())
        .then_with(|| a.iter().rev().cmp(b.iter().rev()))
}

/// The bit length of a magnitude without zero limbs at the top.
fn bits_mag(a: &[u64]) -> u64 {
    match a.last() {
        None => 0,
        Some(&top) => 64 * a.len() as u64 - u64::from(top.leading_zeros()),
    }
}

/// `acc += b`, the carry propagated through `acc` (`acc.len() >= b.len()`). Returns the carry
/// out of `acc`.
pub(crate) fn add_assign(acc: &mut [u64], b: &[u64]) -> u64 {
    debug_assert!(acc.len() >= b.len());
    let mut carry = 0u64;
    for (x, &y) in acc.iter_mut().zip(b) {
        let (s1, o1) = x.overflowing_add(y);
        let (s2, o2) = s1.overflowing_add(carry);
        *x = s2;
        carry = u64::from(o1 | o2);
    }
    for x in acc[b.len()..].iter_mut() {
        if carry == 0 {
            break;
        }
        let (s, o) = x.overflowing_add(carry);
        *x = s;
        carry = u64::from(o);
    }
    carry
}

/// `acc -= b`, the borrow propagated through `acc` (`acc.len() >= b.len()`). Returns the borrow
/// out of `acc`.
pub(crate) fn sub_assign(acc: &mut [u64], b: &[u64]) -> u64 {
    debug_assert!(acc.len() >= b.len());
    let mut borrow = 0u64;
    for (x, &y) in acc.iter_mut().zip(b) {
        let (s1, o1) = x.overflowing_sub(y);
        let (s2, o2) = s1.overflowing_sub(borrow);
        *x = s2;
        borrow = u64::from(o1 | o2);
    }
    for x in acc[b.len()..].iter_mut() {
        if borrow == 0 {
            break;
        }
        let (s, o) = x.overflowing_sub(borrow);
        *x = s;
        borrow = u64::from(o);
    }
    borrow
}

/// `out = |x - y|` for `x` and `y` of at most `out.len()` limbs (zero-extended). Returns whether
/// `x >= y`.
fn abs_diff(out: &mut [u64], x: &[u64], y: &[u64]) -> bool {
    let at = |s: &[u64], i: usize| s.get(i).copied().unwrap_or(0);
    let mut ge = true;
    for i in (0..out.len()).rev() {
        let (a, b) = (at(x, i), at(y, i));
        if a != b {
            ge = a > b;
            break;
        }
    }
    let (big, small) = if ge { (x, y) } else { (y, x) };
    out.fill(0);
    out[..big.len()].copy_from_slice(big);
    let borrow = sub_assign(out, small);
    debug_assert_eq!(borrow, 0);
    ge
}

/// `out = a * b` by the schoolbook method, `out.len() == a.len() + b.len()`, `b` not empty.
fn mul_school(out: &mut [u64], a: &[u64], b: &[u64]) {
    let la = a.len();
    out.fill(0);
    for (j, &bj) in b.iter().enumerate() {
        if bj == 0 {
            continue;
        }
        let mut carry = 0u64;
        for (o, &ai) in out[j..j + la].iter_mut().zip(a) {
            let t = u128::from(ai) * u128::from(bj) + u128::from(*o) + u128::from(carry);
            *o = t as u64;
            carry = (t >> 64) as u64;
        }
        out[j + la] = carry;
    }
}

/// The scratch limbs that [`mul_into`] and [`sqr_into`] need for operands of at most `n` limbs.
pub(crate) fn scratch_len(n: usize) -> usize {
    6 * n + 256
}

/// `out = a * b`, `out.len() == a.len() + b.len()`, with `scratch` of at least
/// [`scratch_len`] of the longer length.
pub(crate) fn mul_into(out: &mut [u64], a: &[u64], b: &[u64], scratch: &mut [u64]) {
    debug_assert_eq!(out.len(), a.len() + b.len());
    let (a, b) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    if b.is_empty() {
        out.fill(0);
        return;
    }
    if b.len() < KARATSUBA_MUL {
        mul_school(out, a, b);
        return;
    }
    let h = a.len().div_ceil(2);
    if b.len() <= h {
        mul_unbalanced(out, a, b, scratch);
        return;
    }
    // a = a1 B^h + a0, b = b1 B^h + b0: a b = z2 B^2h + z1 B^h + z0 with z0 = a0 b0, z2 = a1 b1
    // and z1 = a0 b1 + a1 b0 = z0 + z2 + (a0 - a1)(b1 - b0).
    let (a0, a1) = a.split_at(h);
    let (b0, b1) = b.split_at(h);
    {
        let (lo, hi) = out.split_at_mut(2 * h);
        mul_into(lo, a0, b0, scratch);
        mul_into(hi, a1, b1, scratch);
    }
    let (da, rest) = scratch.split_at_mut(h);
    let (db, rest) = rest.split_at_mut(h);
    let a_ge = abs_diff(da, a0, a1);
    let b_ge = abs_diff(db, b1, b0);
    let (m, rest) = rest.split_at_mut(2 * h);
    mul_into(m, da, db, rest);
    let t = &mut rest[..2 * h + 1];
    t[..2 * h].copy_from_slice(&out[..2 * h]);
    t[2 * h] = 0;
    let c = add_assign(t, &out[2 * h..]);
    debug_assert_eq!(c, 0);
    let c = if a_ge == b_ge {
        add_assign(t, m)
    } else {
        sub_assign(t, m)
    };
    debug_assert_eq!(c, 0);
    add_middle(out, h, t);
}

/// `out += t B^h` for the middle term of a Karatsuba step, whose value fits in `out` even where
/// `t` has more limbs than `out` has above `h` (they are zero then).
fn add_middle(out: &mut [u64], h: usize, t: &[u64]) {
    let room = out.len() - h;
    let (t, extra) = t.split_at(t.len().min(room));
    debug_assert!(extra.iter().all(|&x| x == 0));
    let c = add_assign(&mut out[h..], t);
    debug_assert_eq!(c, 0);
}

/// `out = a * b` for `b` much shorter than `a`: `a` in pieces of `b.len()` limbs.
fn mul_unbalanced(out: &mut [u64], a: &[u64], b: &[u64], scratch: &mut [u64]) {
    let lb = b.len();
    out.fill(0);
    let (tmp, rest) = scratch.split_at_mut(2 * lb);
    for (k, piece) in a.chunks(lb).enumerate() {
        let t = &mut tmp[..piece.len() + lb];
        mul_into(t, piece, b, rest);
        let c = add_assign(&mut out[k * lb..], t);
        debug_assert_eq!(c, 0);
    }
}

/// `out = a * a` by the schoolbook method, `out.len() == 2 * a.len()`: the products of two
/// different limbs once, doubled, then the squares of the limbs.
fn sqr_school(out: &mut [u64], a: &[u64]) {
    let n = a.len();
    out.fill(0);
    for i in 0..n {
        let ai = a[i];
        if ai == 0 {
            continue;
        }
        let mut carry = 0u64;
        for j in i + 1..n {
            let t = u128::from(ai) * u128::from(a[j]) + u128::from(out[i + j]) + u128::from(carry);
            out[i + j] = t as u64;
            carry = (t >> 64) as u64;
        }
        out[i + n] = carry;
    }
    let mut top = 0u64;
    for x in out.iter_mut() {
        let next = *x >> 63;
        *x = (*x << 1) | top;
        top = next;
    }
    debug_assert_eq!(top, 0);
    let mut carry = 0u128;
    for i in 0..n {
        let sq = u128::from(a[i]) * u128::from(a[i]);
        let t0 = u128::from(out[2 * i]) + (sq & u128::from(u64::MAX)) + carry;
        out[2 * i] = t0 as u64;
        let t1 = u128::from(out[2 * i + 1]) + (sq >> 64) + (t0 >> 64);
        out[2 * i + 1] = t1 as u64;
        carry = t1 >> 64;
    }
    debug_assert_eq!(carry, 0);
}

/// `out = a * a`, `out.len() == 2 * a.len()`, with `scratch` of at least
/// [`scratch_len`]`(a.len())`.
pub(crate) fn sqr_into(out: &mut [u64], a: &[u64], scratch: &mut [u64]) {
    debug_assert_eq!(out.len(), 2 * a.len());
    if a.len() < KARATSUBA_SQR {
        sqr_school(out, a);
        return;
    }
    // a = a1 B^h + a0: a^2 = a1^2 B^2h + (a0^2 + a1^2 - (a0 - a1)^2) B^h + a0^2.
    let h = a.len().div_ceil(2);
    let (a0, a1) = a.split_at(h);
    {
        let (lo, hi) = out.split_at_mut(2 * h);
        sqr_into(lo, a0, scratch);
        sqr_into(hi, a1, scratch);
    }
    let (d, rest) = scratch.split_at_mut(h);
    abs_diff(d, a0, a1);
    let (m, rest) = rest.split_at_mut(2 * h);
    sqr_into(m, d, rest);
    let t = &mut rest[..2 * h + 1];
    t[..2 * h].copy_from_slice(&out[..2 * h]);
    t[2 * h] = 0;
    let c = add_assign(t, &out[2 * h..]);
    debug_assert_eq!(c, 0);
    let c = sub_assign(t, m);
    debug_assert_eq!(c, 0);
    add_middle(out, h, t);
}

/// The quotient and the remainder of `a / b` for magnitudes without zero limbs at the top, `b`
/// not zero.
fn divrem_mag(a: &[u64], b: &[u64]) -> (Limbs, Limbs) {
    assert!(!b.is_empty(), "division by zero");
    if cmp_mag(a, b) == Ordering::Less {
        return (Limbs::zeroed(0), Limbs::from_slice(a));
    }
    let n = b.len();
    if n == 1 {
        let d = u128::from(b[0]);
        let mut q = Limbs::zeroed(a.len());
        let mut r = 0u128;
        for i in (0..a.len()).rev() {
            let cur = (r << 64) | u128::from(a[i]);
            q[i] = (cur / d) as u64;
            r = cur % d;
        }
        q.normalize();
        let mut rem = Limbs::from_slice(&[r as u64]);
        rem.normalize();
        return (q, rem);
    }
    // Normalize: the top limb of the divisor gets its top bit set.
    let s = b[n - 1].leading_zeros();
    let m = a.len() - n;
    let mut bn = Limbs::zeroed(n);
    let mut an = Limbs::zeroed(a.len() + 1);
    shl_bits_into(&mut bn, b, s);
    shl_bits_into(&mut an, a, s);
    let mut q = Limbs::zeroed(m + 1);
    let base = 1u128 << 64;
    let (top, next) = (u128::from(bn[n - 1]), u128::from(bn[n - 2]));
    for j in (0..=m).rev() {
        // The estimate from the two top limbs, at most 2 too large after the corrections.
        let num = (u128::from(an[j + n]) << 64) | u128::from(an[j + n - 1]);
        let mut qhat = num / top;
        let mut rhat = num % top;
        while qhat >= base || qhat * next > ((rhat << 64) | u128::from(an[j + n - 2])) {
            qhat -= 1;
            rhat += top;
            if rhat >= base {
                break;
            }
        }
        // an[j..j + n + 1] -= qhat * bn.
        let mut k: i128 = 0;
        for i in 0..n {
            let p = qhat * u128::from(bn[i]);
            let t = i128::from(an[i + j]) - k - i128::from(p as u64);
            an[i + j] = t as u64;
            k = (p >> 64) as i128 - (t >> 64);
        }
        let t = i128::from(an[j + n]) - k;
        an[j + n] = t as u64;
        if t < 0 {
            // qhat was one too large: add the divisor back.
            qhat -= 1;
            let mut carry = 0u128;
            for i in 0..n {
                let s = u128::from(an[i + j]) + u128::from(bn[i]) + carry;
                an[i + j] = s as u64;
                carry = s >> 64;
            }
            an[j + n] = an[j + n].wrapping_add(carry as u64);
        }
        q[j] = qhat as u64;
    }
    q.normalize();
    let mut r = Limbs::zeroed(n);
    for i in 0..n {
        r[i] = if s == 0 {
            an[i]
        } else {
            (an[i] >> s) | (an[i + 1] << (64 - s))
        };
    }
    r.normalize();
    (q, r)
}

/// `out = x << s` (`s < 64`), zero-extended to `out.len() >= x.len()` limbs, with the bits
/// shifted out of the top of `x` in `out[x.len()]` when there is room.
fn shl_bits_into(out: &mut [u64], x: &[u64], s: u32) {
    debug_assert!(s < 64 && out.len() >= x.len());
    out.fill(0);
    if s == 0 {
        out[..x.len()].copy_from_slice(x);
        return;
    }
    let mut carry = 0u64;
    for (o, &v) in out.iter_mut().zip(x) {
        *o = (v << s) | carry;
        carry = v >> (64 - s);
    }
    if let Some(o) = out.get_mut(x.len()) {
        *o = carry;
    } else {
        debug_assert_eq!(carry, 0);
    }
}

/// A big integer in sign and magnitude, its magnitude without zero limbs at the top (zero is
/// the empty magnitude, never negative), wiped on drop with the feature `zeroize`.
#[derive(Clone)]
pub(crate) struct Big {
    neg: bool,
    mag: Limbs,
}

impl Big {
    /// Zero.
    pub(crate) fn zero() -> Big {
        Big {
            neg: false,
            mag: Limbs::zeroed(0),
        }
    }

    /// The value `mag`, negated when `neg` is set (`mag` normalized here).
    pub(crate) fn from_mag(neg: bool, mut mag: Limbs) -> Big {
        mag.normalize();
        let neg = neg && !mag.is_empty();
        Big { neg, mag }
    }

    /// `x` (tests).
    #[cfg(test)]
    pub(crate) fn from_i64(x: i64) -> Big {
        Big::from_mag(x < 0, Limbs::from_slice(&[x.unsigned_abs()]))
    }

    /// `x`.
    pub(crate) fn from_u64(x: u64) -> Big {
        Big::from_mag(false, Limbs::from_slice(&[x]))
    }

    /// `pos - neg`, for two magnitudes (limbs, not necessarily normalized).
    pub(crate) fn from_difference(mut pos: Limbs, mut neg: Limbs) -> Big {
        pos.normalize();
        neg.normalize();
        match cmp_mag(&pos, &neg) {
            Ordering::Equal => Big::zero(),
            Ordering::Greater => {
                let c = sub_assign(&mut pos, &neg);
                debug_assert_eq!(c, 0);
                Big::from_mag(false, pos)
            }
            Ordering::Less => {
                let c = sub_assign(&mut neg, &pos);
                debug_assert_eq!(c, 0);
                Big::from_mag(true, neg)
            }
        }
    }

    /// Whether this is negative.
    pub(crate) fn is_negative(&self) -> bool {
        self.neg
    }

    /// Whether this is zero.
    pub(crate) fn is_zero(&self) -> bool {
        self.mag.is_empty()
    }

    /// Whether this is one.
    pub(crate) fn is_one(&self) -> bool {
        !self.neg && *self.mag == [1]
    }

    /// The limbs of the magnitude, little-endian, without zero limbs at the top.
    pub(crate) fn magnitude(&self) -> &[u64] {
        &self.mag
    }

    /// The bit length of the magnitude (0 for zero).
    pub(crate) fn bits(&self) -> u64 {
        bits_mag(&self.mag)
    }

    /// `-self`.
    pub(crate) fn negated(mut self) -> Big {
        self.neg = !self.neg && !self.mag.is_empty();
        self
    }

    /// `|self|`.
    pub(crate) fn abs(&self) -> Big {
        Big::from_mag(false, self.mag.clone())
    }

    /// Compares the magnitudes.
    pub(crate) fn cmp_abs(&self, other: &Big) -> Ordering {
        cmp_mag(&self.mag, &other.mag)
    }

    /// `a + b` when `neg_b` is false and `a - b` when it is true.
    fn add_signed(a: &Big, b: &Big, neg_b: bool) -> Big {
        let b_neg = b.neg != neg_b;
        if a.neg == b_neg {
            let (x, y) = if a.mag.len() >= b.mag.len() {
                (&a.mag, &b.mag)
            } else {
                (&b.mag, &a.mag)
            };
            let mut out = Limbs::zeroed(x.len() + 1);
            out[..x.len()].copy_from_slice(x);
            let c = add_assign(&mut out, y);
            debug_assert_eq!(c, 0);
            Big::from_mag(a.neg, out)
        } else {
            match cmp_mag(&a.mag, &b.mag) {
                Ordering::Equal => Big::zero(),
                Ordering::Greater => {
                    let mut out = a.mag.clone();
                    sub_assign(&mut out, &b.mag);
                    Big::from_mag(a.neg, out)
                }
                Ordering::Less => {
                    let mut out = b.mag.clone();
                    sub_assign(&mut out, &a.mag);
                    Big::from_mag(b_neg, out)
                }
            }
        }
    }

    /// `a + b`.
    pub(crate) fn add(a: &Big, b: &Big) -> Big {
        Big::add_signed(a, b, false)
    }

    /// `a - b`.
    pub(crate) fn sub(a: &Big, b: &Big) -> Big {
        Big::add_signed(a, b, true)
    }

    /// `a * b`.
    pub(crate) fn mul(a: &Big, b: &Big) -> Big {
        if a.is_zero() || b.is_zero() {
            return Big::zero();
        }
        let mut out = Limbs::zeroed(a.mag.len() + b.mag.len());
        let mut scratch = Limbs::zeroed(scratch_len(a.mag.len().max(b.mag.len())));
        mul_into(&mut out, &a.mag, &b.mag, &mut scratch);
        Big::from_mag(a.neg != b.neg, out)
    }

    /// `a * a`.
    pub(crate) fn sqr(a: &Big) -> Big {
        if a.is_zero() {
            return Big::zero();
        }
        let mut out = Limbs::zeroed(2 * a.mag.len());
        let mut scratch = Limbs::zeroed(scratch_len(a.mag.len()));
        sqr_into(&mut out, &a.mag, &mut scratch);
        Big::from_mag(false, out)
    }

    /// `a * k`.
    pub(crate) fn mul_i64(a: &Big, k: i64) -> Big {
        let k_abs = k.unsigned_abs();
        if a.is_zero() || k_abs == 0 {
            return Big::zero();
        }
        let mut out = Limbs::zeroed(a.mag.len() + 1);
        let mut carry = 0u64;
        for (o, &x) in out.iter_mut().zip(a.mag.iter()) {
            let t = u128::from(x) * u128::from(k_abs) + u128::from(carry);
            *o = t as u64;
            carry = (t >> 64) as u64;
        }
        out[a.mag.len()] = carry;
        Big::from_mag(a.neg != (k < 0), out)
    }

    /// `a x + b y`.
    pub(crate) fn lin_comb(x: &Big, a: i64, y: &Big, b: i64) -> Big {
        Big::add(&Big::mul_i64(x, a), &Big::mul_i64(y, b))
    }

    /// `self * 2^s`.
    pub(crate) fn shl(&self, s: u64) -> Big {
        if self.is_zero() {
            return Big::zero();
        }
        let limbs = (s / 64) as usize;
        let mut out = Limbs::zeroed(self.mag.len() + limbs + 1);
        shl_bits_into(&mut out[limbs..], &self.mag, (s % 64) as u32);
        Big::from_mag(self.neg, out)
    }

    /// $`\lfloor|x|/2^s\rfloor`$ as `u64`, which the caller knows to fit.
    pub(crate) fn top_u64(&self, s: u64) -> u64 {
        let li = (s / 64) as usize;
        let sh = (s % 64) as u32;
        let at = |i: usize| self.mag.get(i).copied().unwrap_or(0);
        debug_assert!(self.bits() <= s + 64, "top_u64: more than 64 bits");
        if sh == 0 {
            at(li)
        } else {
            (at(li) >> sh) | (at(li + 1) << (64 - sh))
        }
    }

    /// The quotient and the remainder of `a / b`, truncated toward zero (the remainder takes the
    /// sign of `a`), `b` not zero.
    pub(crate) fn divrem(a: &Big, b: &Big) -> (Big, Big) {
        let (q, r) = divrem_mag(&a.mag, &b.mag);
        (Big::from_mag(a.neg != b.neg, q), Big::from_mag(a.neg, r))
    }
}

/// Conversions between [`Big`] and num-bigint's `BigInt`, for the tests' oracles.
#[cfg(test)]
pub(crate) mod tests_support {
    use super::{Big, Limbs};
    use num_bigint::{BigInt, BigUint, Sign};

    /// `x` as a `BigInt`.
    pub(crate) fn to_num(x: &Big) -> BigInt {
        let mut words = Vec::with_capacity(2 * x.mag.len());
        for &l in x.mag.iter() {
            words.push(l as u32);
            words.push((l >> 32) as u32);
        }
        let sign = if x.neg { Sign::Minus } else { Sign::Plus };
        BigInt::from_biguint(sign, BigUint::new(words))
    }

    /// `x` as a [`Big`].
    pub(crate) fn from_num(x: &BigInt) -> Big {
        let digits = x.magnitude().to_u64_digits();
        Big::from_mag(x.sign() == Sign::Minus, Limbs::from_slice(&digits))
    }
}

#[cfg(test)]
mod tests {
    use super::tests_support::to_num;
    use super::*;
    use num_bigint::BigInt;
    use num_integer::Integer;

    struct Mix(u64);
    impl Mix {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        /// A random signed integer of at most `limbs` limbs, with limbs of every kind: random,
        /// zero, all ones, and the top bit alone.
        fn big(&mut self, limbs: usize) -> Big {
            let mut v = Limbs::zeroed(limbs);
            let kind = self.next() % 4;
            for x in v.iter_mut() {
                *x = match kind {
                    0 => self.next(),
                    1 => [0, u64::MAX, 1 << 63, self.next()][(self.next() % 4) as usize],
                    2 => u64::MAX,
                    _ => self.next() >> (self.next() % 64),
                };
            }
            Big::from_mag(self.next() & 1 == 1, v)
        }
    }

    fn sizes() -> Vec<usize> {
        let mut s: Vec<usize> = (0..=70).collect();
        s.extend([95, 96, 97, 127, 128, 129, 200, 257, 400, 640, 1000, 1300]);
        s
    }

    #[test]
    fn products_and_squares_match_num_bigint() {
        let mut r = Mix(1);
        for &la in &sizes() {
            for lb in [
                0,
                1,
                2,
                7,
                31,
                32,
                33,
                47,
                48,
                49,
                la / 2,
                la.saturating_sub(1),
                la,
                la + 1,
                3 * la + 5,
            ] {
                let (a, b) = (r.big(la), r.big(lb));
                assert_eq!(
                    to_num(&Big::mul(&a, &b)),
                    to_num(&a) * to_num(&b),
                    "mul {la} x {lb}"
                );
            }
            let a = r.big(la);
            assert_eq!(to_num(&Big::sqr(&a)), to_num(&a) * to_num(&a), "sqr {la}");
        }
    }

    #[test]
    fn sums_shifts_and_small_products_match_num_bigint() {
        let mut r = Mix(2);
        for &la in &sizes() {
            for lb in [0, 1, la, la + 3] {
                let (a, b) = (r.big(la), r.big(lb));
                let (na, nb) = (to_num(&a), to_num(&b));
                assert_eq!(to_num(&Big::add(&a, &b)), &na + &nb);
                assert_eq!(to_num(&Big::sub(&a, &b)), &na - &nb);
                assert_eq!(to_num(&Big::sub(&a, &a)), BigInt::from(0));
                for s in [0u64, 1, 63, 64, 65, 200] {
                    assert_eq!(to_num(&a.shl(s)), &na << s);
                }
                for k in [0i64, 1, -1, 3, i64::MAX, i64::MIN, -(1 << 40)] {
                    assert_eq!(to_num(&Big::mul_i64(&a, k)), &na * k);
                    assert_eq!(
                        to_num(&Big::lin_comb(&a, k, &b, 5 - k / 2)),
                        &na * k + &nb * (5 - k / 2)
                    );
                }
                assert_eq!(a.bits(), na.bits());
                assert_eq!(to_num(&a.abs()), na.magnitude().clone().into());
                assert_eq!(to_num(&a.clone().negated()), -na.clone());
            }
        }
    }

    #[test]
    fn division_matches_num_bigint() {
        let mut r = Mix(3);
        for &la in &sizes() {
            for lb in [1, 2, 3, la / 2 + 1, la, la + 1] {
                let (a, b) = (r.big(la), r.big(lb));
                if b.is_zero() {
                    continue;
                }
                let (q, rem) = Big::divrem(&a, &b);
                let (nq, nr) = to_num(&a).div_rem(&to_num(&b));
                assert_eq!((to_num(&q), to_num(&rem)), (nq, nr), "divrem {la} / {lb}");
            }
        }
        // The add-back step: a divisor whose second limb makes the estimate too large.
        let b = Big::from_mag(false, Limbs::from_slice(&[0, 0x8000_0000_0000_0000, 1]));
        let a = Big::from_mag(
            false,
            Limbs::from_slice(&[0, 0, 0x8000_0000_0000_0000, 0x7fff_ffff_ffff_ffff]),
        );
        let (q, rem) = Big::divrem(&a, &b);
        let (nq, nr) = to_num(&a).div_rem(&to_num(&b));
        assert_eq!((to_num(&q), to_num(&rem)), (nq, nr));
        for _ in 0..2000 {
            let la = (r.next() % 12) as usize + 2;
            let lb = (r.next() % la as u64) as usize + 1;
            let (a, b) = (r.big(la), r.big(lb));
            if b.is_zero() {
                continue;
            }
            let (q, rem) = Big::divrem(&a, &b);
            let (nq, nr) = to_num(&a).div_rem(&to_num(&b));
            assert_eq!((to_num(&q), to_num(&rem)), (nq, nr));
        }
    }

    #[test]
    fn top_bits_and_differences() {
        let mut r = Mix(4);
        for &la in &sizes() {
            let a = r.big(la);
            let na = to_num(&a);
            if a.bits() > 64 {
                let s = a.bits() - 62;
                assert_eq!(
                    BigInt::from(a.top_u64(s)),
                    BigInt::from(na.magnitude() >> s)
                );
            }
            let (p, q) = (r.big(la).abs(), r.big(la / 2 + 1).abs());
            let d = Big::from_difference(p.mag.clone(), q.mag.clone());
            assert_eq!(to_num(&d), to_num(&p) - to_num(&q));
            let d = Big::from_difference(q.mag.clone(), p.mag.clone());
            assert_eq!(to_num(&d), to_num(&q) - to_num(&p));
        }
        assert!(Big::from_i64(1).is_one() && !Big::from_i64(-1).is_one());
        assert!(Big::from_u64(0).is_zero() && !Big::from_i64(0).is_negative());
    }
}
