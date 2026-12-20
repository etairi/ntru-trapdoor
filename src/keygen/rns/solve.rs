//! NTRUSolve in constant time: fn-dsa-kgen's arithmetic in RNS, with the full Babai quotient.
//!
//! The structure is the one of Falcon's specification (Alg. 6) and of the big-integer solver
//! (`keygen::solve`): the tower of field norms $`f_{d+1}=N(f_d)`$, $`g_{d+1}=N(g_d)`$ down to the
//! resultants, an extended GCD of the resultants, then at every level $`d`$ up to 0 the lift
//! $`F_d=F_{d+1}(x^2)\,g_d(-x)`$, $`G_d=G_{d+1}(x^2)\,f_d(-x)`$ and a Babai reduction of
//! $`(F_d,G_d)`$ against $`(f_d,g_d)`$. Every integer has a fixed number of 31-bit words, taken
//! from the [`Profile`] (public), and every loop runs a number of times that depends on the
//! profile and the degree only. The products, the field norms and the conversions use
//! fn-dsa-kgen's RNS arithmetic modulo 31-bit primes, its NTT and its CRT (`mp31`, `poly`,
//! `zint31`), and the GCD is its constant-time binary GCD (`zint_bezout`).
//!
//! Two changes from fn-dsa-kgen's solver (`ntru.rs`), each measured on keys of this crate
//! (tests in `keygen::rns`):
//! - **Both resultants may be even.** fn-dsa draws $`f`$ and $`g`$ with $`f(1),g(1)`$ odd, so that
//!   both resultants are odd, as its binary GCD requires. This crate draws them from the
//!   Gaussian alone and rejects only a pair with both resultants even (no solution). When one
//!   resultant is even, the GCD runs on $`(x+y,y)`$ or $`(x,x+y)`$ instead, and the Bezout
//!   coefficients are mapped back, all with masks (the parity of $`f(1)`$ is a bit of the key).
//! - **The full Babai quotient.** fn-dsa keeps only $`F`$ and reduces it with $`k\approx F/f`$,
//!   which is ill-conditioned wherever $`\hat f`$ is small: on the candidates of this crate at
//!   $`q=12289`$ that pass the norm checks it failed for 47 % of them (188 of 400, mostly at depths
//!   6 to 8), and fn-dsa's key generation draws a new candidate on failure. This solver keeps $`F`$
//!   and $`G`$ and reduces with $`k=\lfloor(F f^*+G g^*)/(f f^*+g g^*)\rceil`$, whose denominator
//!   is small only where both $`\hat f`$ and $`\hat g`$ are, as the big-integer solver does. The
//!   quotient is computed in `f64` with the crate's FFT, from approximations of $`f,g`$ and $`F,G`$
//!   scaled by a secret power of two that cancels in $`k`$ (fn-dsa's `scale_x`), with the division
//!   by the constant-time [`ctf64::div`]. At depth 0 a last round from the reduced values gives the
//!   exact rounding of the quotient, so that the result is Babai's point, which does not depend on
//!   the solution it starts from. The big-integer solver returns it too, up to the rounding of its
//!   own last quotient.
//!
//! A value that outgrows its words makes the solver return `None`, as does an extended GCD that
//! finds a common factor, and the caller then rejects the candidate. The caller also checks
//! $`fG-gF=q`$ exactly, so that the tables decide the speed and the rate of rejections, never
//! the correctness of a key. The decision to return `None` is the only value that leaves this
//! module and depends on the secret pair, and the candidate is then dropped.

use super::Profile;
use super::mp31::{PRIMES, mp_Rx31, mp_mmul, tbmask};
use super::poly::{
    divrem31, mp_NTT, mp_iNTT, mp_mkgmigm, poly_max_bitlength, poly_sub_scaled, poly_sub_scaled_ntt,
};
use super::zint31::{
    zint_bezout, zint_mod_small_signed, zint_mul_small, zint_negate, zint_rebuild_CRT,
};
use crate::ctf64;
use crate::fft;

/// The magnitude below which a rounded quotient fits an `i64` with room to spare ($`2^{61}`$).
/// A slot where $`(\hat f,\hat g)`$ is small, by $`2^{-c}`$ against the largest, amplifies the
/// rounding errors of $`\hat F,\hat G`$ into a quotient of about $`2^{c-53+r}`$ for $`r`$ bits per
/// round. That part of $`k`$ is harmless (applying it multiplies it by the small slot again), but
/// it must fit. Over 2000 keys per parameter set, $`c`$ reached 69 bits at depth 8 (Sage,
/// `k2-ntrusolve/cond-*.json`), and $`2^{61}`$ leaves room up to $`c\approx98`$ at $`r=16`$.
const K_MAX: f64 = 2_305_843_009_213_693_952.0;

/// The residues of a polynomial with big coefficients (`len` words, `m` coefficients, word `j`
/// of coefficient `i` at `x[i + j m]`) modulo `PRIMES[i]`, in NTT form. `gm` holds the NTT table
/// of that prime for a size of at least `m`.
fn to_ntt(x: &[u32], len: usize, m: usize, logm: u32, i: usize, gm: &[u32], out: &mut [u32]) {
    let pr = &PRIMES[i];
    let rx = mp_Rx31(len as u32, pr.p, pr.p0i, pr.R2);
    for (j, o) in out[..m].iter_mut().enumerate() {
        *o = zint_mod_small_signed(&x[j..], len, m, pr.p, pr.p0i, pr.R2, rx);
    }
    mp_NTT(logm, &mut out[..m], gm, pr.p, pr.p0i);
}

/// $`2^e`$ for $`-1022\le e\le1023`$, from the bits (no branch on `e`).
#[inline(always)]
fn pow2(e: i32) -> f64 {
    f64::from_bits(((e + 1023) as u64) << 52)
}

/// $`2^e`$ for an `e` that may be secret, clamped to $`[-1000,1000]`$, and 0 below $`-1000`$:
/// the result is a normal `f64` or zero, without a branch.
///
/// The masks are opaque to the compiler (`black_box`): rustc 1.100 compiled the same expressions
/// without it to branches on `e` (Memcheck, x86-64).
#[inline(always)]
fn pow2c(e: i32) -> f64 {
    let low = core::hint::black_box((e + 1000) >> 31); // all ones if e < -1000
    let e = e ^ ((e ^ -1000) & low);
    let high = core::hint::black_box((1000 - e) >> 31); // all ones if e > 1000
    let e = e ^ ((e ^ 1000) & high);
    f64::from_bits(pow2(e).to_bits() & !((low as i64) as u64))
}

/// `x` rounded to the nearest integer (ties to even) for $`|x|<2^{51}`$, from the bits of
/// $`x+1.5\cdot2^{52}`$: no conversion instruction, whose saturation compiles to branches.
#[inline(always)]
fn rint_small(x: f64) -> i64 {
    const M: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52
    ((x + M).to_bits() as i64).wrapping_sub(M.to_bits() as i64)
}

/// The values of a polynomial at the roots of $`x^m+1`$ that the FFT keeps (fn-dsa's order), each
/// as $`(\mathrm{re}+i\,\mathrm{im})2^{e}`$ with $`\max(|\mathrm{re}|,|\mathrm{im}|)\in[1,2)`$: at
/// depth $`d`$ these values reach $`2^{2^d\cdot 10}`$ and more, beyond the range of `f64`.
///
/// They are computed from the FFT of $`f`$ at depth 0 by products only: $`N(f)(\zeta^2)=
/// f(\zeta)f(-\zeta)`$, and the FFT keeps $`f(\zeta)`$ and $`f(-\zeta)`$ in slots $`2u`$ and
/// $`2u+1`$ when $`\zeta^2`$ is slot $`u`$ of the half-size FFT (fn-dsa's `poly_split_fft`, test
/// `slot_products_match_fft`). A product has the relative error of its factors plus one
/// rounding, whatever the size of the result. The FFT of the coefficients of $`f_d`$ would
/// instead give a small slot as the difference of much larger terms: its relative error grows
/// with the ratio between the largest and the smallest slot, and the quotient computed from
/// it was too inaccurate for the reduction to converge on about one key in 60 at depths 7 and
/// 8 (where a few slots carry the products of hundreds of values of $`\hat f`$).
struct Slots {
    re: Vec<f64>,
    im: Vec<f64>,
    e: Vec<i32>,
}

impl Slots {
    /// Normalizes `(re + i im) 2^e` so that the larger part is in $`[1,2)`$ (unchanged if both
    /// parts are 0, up to the exponent), without a branch.
    #[inline(always)]
    fn norm(re: f64, im: f64, e: i32) -> (f64, f64, i32) {
        const M63: u64 = 0x7FFF_FFFF_FFFF_FFFF;
        let (a, b) = (re.to_bits() & M63, im.to_bits() & M63);
        // max(|re|, |im|) by comparing the bit patterns of non-negative values.
        let gt = ((b.wrapping_sub(a) as i64) >> 63) as u64; // all ones if a > b
        let mx = b ^ ((a ^ b) & gt);
        let ex = ((mx >> 52) as i32) - 1023;
        // clamp to [-1000, 1000] with opaque masks (a zero value has ex = -1023)
        let ex = ex ^ ((ex ^ -1000) & core::hint::black_box((ex + 1000) >> 31));
        let ex = ex ^ ((ex ^ 1000) & core::hint::black_box((1000 - ex) >> 31));
        let s = pow2(-ex);
        (re * s, im * s, e + ex)
    }

    /// The slots of the FFT `v` (n values: real parts, then imaginary parts).
    fn from_fft(v: &[f64]) -> Slots {
        let hn = v.len() / 2;
        let mut out = Slots {
            re: vec![0.0; hn],
            im: vec![0.0; hn],
            e: vec![0; hn],
        };
        for j in 0..hn {
            let (r, i, e) = Slots::norm(v[j], v[j + hn], 0);
            out.re[j] = r;
            out.im[j] = i;
            out.e[j] = e;
        }
        out
    }

    /// The slots of the field norm: slot `u` is the product of slots `2u` and `2u + 1`.
    fn field_norm(&self) -> Slots {
        let qn = self.re.len() / 2;
        let mut out = Slots {
            re: vec![0.0; qn],
            im: vec![0.0; qn],
            e: vec![0; qn],
        };
        for u in 0..qn {
            let (a, b) = (2 * u, 2 * u + 1);
            let (r, i) = fft::flc_mul(self.re[a], self.im[a], self.re[b], self.im[b]);
            let (r, i, e) = Slots::norm(r, i, self.e[a] + self.e[b]);
            out.re[u] = r;
            out.im[u] = i;
            out.e[u] = e;
        }
        out
    }

    fn wipe(&mut self) {
        crate::wipe::vec(&mut self.re);
        crate::wipe::vec(&mut self.im);
        crate::wipe::vec(&mut self.e);
    }
}

/// `out[i]` $`\approx x_i/2^{31\cdot\mathrm{start}+\mathrm{sh}}`$ from the words `start..len` of
/// each coefficient (word `len - 1` holds the sign). The magnitude is summed, then the sign is
/// applied: summing the two's complement words of a negative value would add terms of the
/// size of its sign words that cancel only at the end, after the value itself was rounded away.
/// The negation runs over all words (its carry starts at word 0). `sh` may be secret: the
/// powers of two are built from bits, a term below $`2^{-1000}`$ is replaced by 0 with a mask
/// and an exponent above 1000 is clamped, so that every value stays normal or zero and finite.
fn approx(x: &[u32], len: usize, m: usize, start: usize, sh: u32, out: &mut [f64]) {
    // 2^(31 (j - start) - sh) for each word of the window, or 0 below 2^-1000 ([`pow2c`]).
    let mut scale: Vec<f64> = (start..len)
        .map(|j| pow2c(31 * (j - start) as i32 - sh as i32))
        .collect();
    for (i, o) in out[..m].iter_mut().enumerate() {
        let sgn = (x[i + (len - 1) * m] >> 30).wrapping_neg(); // all ones if negative
        let s31 = sgn >> 1;
        let mut cc = sgn & 1;
        let mut acc = 0.0f64;
        for j in 0..len {
            let w = (x[i + j * m] ^ s31) + cc;
            cc = w >> 31;
            let w = w & 0x7FFF_FFFF;
            if j >= start {
                // public index: the words of the window
                acc += w as f64 * scale[j - start];
            }
        }
        *o = f64::from_bits(acc.to_bits() ^ (u64::from(sgn & 1) << 63));
    }
    // the powers of a secret scale
    crate::wipe::vec(&mut scale);
}

/// `a += b & mask` (31-bit words, stride 1, unsigned), returning the carry out.
fn add_masked(a: &mut [u32], b: &[u32], mask: u32) -> u32 {
    let mut cc = 0u32;
    for (x, &y) in a.iter_mut().zip(b) {
        let z = *x + (y & mask) + cc;
        *x = z & 0x7FFF_FFFF;
        cc = z >> 31;
    }
    cc
}

/// `a -= b & mask` (31-bit words, stride 1, two's complement).
fn sub_masked(a: &mut [u32], b: &[u32], mask: u32) {
    let mut cc = 0u32;
    for (x, &y) in a.iter_mut().zip(b) {
        let z = x.wrapping_sub(y & mask).wrapping_sub(cc);
        *x = z & 0x7FFF_FFFF;
        cc = z >> 31;
    }
}

/// `a *= q` for a signed `a` (31-bit words, two's complement). Returns all ones if the product
/// fits, 0 otherwise.
fn mul_small_signed(a: &mut [u32], q: u32) -> u32 {
    let s = (a[a.len() - 1] >> 30).wrapping_neg();
    zint_negate(a, s);
    let carry = zint_mul_small(a, q);
    let top = a[a.len() - 1] >> 30;
    zint_negate(a, s);
    !tbmask((carry | top).wrapping_neg())
}

/// Babai reduction of $`(F,G)`$ (`llen` words) against $`(f,g)`$ (`slen` words), `m`
/// coefficients. On return the first `slen` words hold the reduced values. `fg_ntt` holds $`f`$
/// and then $`g`$ in RNS and NTT form over `slen + 2` primes (for $`m\ge16`$). Returns all ones on
/// success, 0 if a quotient left the `i32` range or a dropped word was not a sign extension.
///
/// The schedule follows fn-dsa's (`solve_NTRU_intermediate`): the scale starts at `31 llen`
/// bits and drops by `prof.reduce_bits` per round down to 0, and each round computes $`k`$ at
/// the scale $`2^{s}`$ and subtracts $`2^s k(f,g)`$. `extra` more rounds run at scale 0. Unlike
/// fn-dsa, every round works on all `llen` words (fn-dsa drops the top words during the
/// schedule, which its smaller steps allow), and the words above `slen` are checked to be sign
/// extensions once, at the end.
#[allow(clippy::too_many_arguments)]
fn reduce(
    logm: u32,
    prof: &Profile,
    slen: usize,
    llen: usize,
    fg: &[u32],
    fg_ntt: &[u32],
    slots: (&Slots, &Slots),
    big: &mut [u32],
    extra: u32,
) -> u32 {
    let m = 1usize << logm;
    let hm = m >> 1;
    let (f, g) = fg.split_at(slen * m);
    let (big_f, big_g) = big.split_at_mut(llen * m);

    // The secret scale: the bit length of the largest coefficient of f and g. It cancels in
    // the quotient (fn-dsa's `scale_x`).
    let sf = poly_max_bitlength(logm, f, slen);
    let sg = poly_max_bitlength(logm, g, slen);
    let scale_x = sf ^ ((sf ^ sg) & tbmask(sf.wrapping_sub(sg)));

    // 2^scale_x adj(f) / (f adj(f) + g adj(g)) and the same for g, in FFT form, from the slot
    // values of f and g (Slots: accurate in every slot).
    let (sf, sg) = slots;
    let mut af = vec![0f64; m];
    let mut ag = vec![0f64; m];
    for j in 0..hm {
        let (ef, eg) = (2 * sf.e[j], 2 * sg.e[j]);
        let big_e = ef ^ ((ef ^ eg) & ((ef - eg) >> 31)); // max(ef, eg)
        let nf = sf.re[j] * sf.re[j] + sf.im[j] * sf.im[j];
        let ng = sg.re[j] * sg.re[j] + sg.im[j] * sg.im[j];
        let den = nf * pow2c(ef - big_e) + ng * pow2c(eg - big_e);
        let inv = ctf64::div(1.0, den);
        let cf = inv * pow2c(sf.e[j] + scale_x as i32 - big_e);
        let cg = inv * pow2c(sg.e[j] + scale_x as i32 - big_e);
        af[j] = sf.re[j] * cf;
        af[j + hm] = -sf.im[j] * cf;
        ag[j] = sg.re[j] * cg;
        ag[j + hm] = -sg.im[j] * cg;
    }

    let mut fa = vec![0f64; m];
    let mut ga = vec![0f64; m];
    // k = k_hi 2^31 + k_lo, k_lo in [0, 2^31), k_hi signed: two subtractions per round.
    let mut k = vec![0u32; m];
    let mut kh = vec![0u32; m];
    // poly_sub_scaled_ntt: two NTT tables, k f over slen + 2 primes, then max(m, slen + 2)
    // words for the NTT of k and for the CRT.
    let mut tmp = vec![0u32; m * (slen + 5) + slen + 2];
    let mut ok = u32::MAX;
    let mut bad = 0u32;
    let mut scale = 31 * llen as u32;
    let len = llen;
    let mut extra = extra;
    loop {
        // (F, G) / 2^(scale + scale_x), from the words above the scale.
        let (sch, scl) = divrem31(scale);
        let start = (sch as usize).min(len);
        approx(big_f, len, m, start, scl + scale_x, &mut fa);
        approx(big_g, len, m, start, scl + scale_x, &mut ga);
        fft::fft(logm, &mut fa);
        fft::fft(logm, &mut ga);
        for j in 0..hm {
            let (xr, xi) = fft::flc_mul(fa[j], fa[j + hm], af[j], af[j + hm]);
            let (yr, yi) = fft::flc_mul(ga[j], ga[j + hm], ag[j], ag[j + hm]);
            fa[j] = xr + yr;
            fa[j + hm] = xi + yi;
        }
        fft::ifft(logm, &mut fa);
        for ((kl, kh), &x) in k.iter_mut().zip(kh.iter_mut()).zip(fa.iter()) {
            // opaque to the compiler, which turned the masks below into a branch on the
            // comparison on AArch64 (Memcheck in CI)
            let inr = core::hint::black_box(((x.abs() < K_MAX) as u32).wrapping_neg());
            ok &= inr;
            // round(x) = hi 2^31 + round(x - hi 2^31) with hi = round(x / 2^31), both below
            // 2^51, and the difference is exact. Out of range (or NaN), the parts are masked to 0.
            let hi = rint_small(x * (1.0 / 2_147_483_648.0));
            let lo = rint_small(x - hi as f64 * 2_147_483_648.0);
            let m64 = i64::from(inr as i32);
            let (hi, lo) = (hi & m64, lo & m64);
            *kl = (lo as u32) & 0x7FFF_FFFF;
            *kh = hi.wrapping_add(lo >> 31) as i32 as u32;
        }

        // (F, G) -= 2^scale k (f, g), as k_lo at 2^scale and k_hi at 2^(scale + 31).
        for (part, sc) in [(&k, scale), (&kh, scale + 31)] {
            if logm >= 4 {
                let (fn_, gn) = fg_ntt.split_at((slen + 2) * m);
                poly_sub_scaled_ntt(logm, big_f, len, fn_, slen + 1, part, sc, &mut tmp);
                poly_sub_scaled_ntt(logm, big_g, len, gn, slen + 1, part, sc, &mut tmp);
            } else {
                poly_sub_scaled(logm, big_f, len, f, slen, part, sc);
                poly_sub_scaled(logm, big_g, len, g, slen, part, sc);
            }
        }

        if scale == 0 {
            if extra == 0 {
                break;
            }
            extra -= 1;
            continue;
        }
        scale = scale.saturating_sub(prof.reduce_bits);
    }
    // The reduced values fit slen words: every word above must be a sign extension.
    for x in [&*big_f, &*big_g] {
        for i in 0..m {
            let sw = (x[(slen - 1) * m + i] >> 30).wrapping_neg() >> 1;
            for j in slen..llen {
                bad |= x[j * m + i] ^ sw;
            }
        }
    }
    for v in [&mut af, &mut ag, &mut fa, &mut ga] {
        crate::wipe::vec(v);
    }
    crate::wipe::vec(&mut k);
    crate::wipe::vec(&mut kh);
    crate::wipe::vec(&mut tmp);
    ok & !tbmask(bad.wrapping_neg())
}

/// The tower of field norms: `levels[d]` holds $`f_d`$ then $`g_d`$, `prof.small[d]` words each,
/// $`n/2^d`$ coefficients.
pub(crate) fn tower(logn: u32, prof: &Profile, f: &[i16], g: &[i16]) -> Vec<Vec<u32>> {
    let n = 1usize << logn;
    let depth_max = logn as usize;
    let mut levels: Vec<Vec<u32>> = Vec::with_capacity(depth_max + 1);
    let mut fg0 = vec![0u32; 2 * n];
    for (j, (&a, &b)) in f.iter().zip(g).enumerate() {
        fg0[j] = (a as i32 as u32) & 0x7FFF_FFFF;
        fg0[n + j] = (b as i32 as u32) & 0x7FFF_FFFF;
    }
    levels.push(fg0);
    for d in 0..depth_max {
        let m = n >> d;
        let hm = m >> 1;
        let logm = logn - d as u32;
        let (slen, tlen) = (prof.small[d], prof.small[d + 1]);
        let mut out = vec![0u32; 2 * tlen * hm];
        let (mut gm, mut igm, mut t) = (vec![0u32; m], vec![0u32; m], vec![0u32; m]);
        for i in 0..tlen {
            let pr = &PRIMES[i];
            mp_mkgmigm(logm, pr.g, pr.ig, pr.p, pr.p0i, &mut gm, &mut igm);
            for set in 0..2 {
                let src = &levels[d][set * slen * m..(set + 1) * slen * m];
                to_ntt(src, slen, m, logm, i, &gm, &mut t);
                let dst = &mut out[(set * tlen + i) * hm..(set * tlen + i + 1) * hm];
                for (j, o) in dst.iter_mut().enumerate() {
                    *o = mp_mmul(
                        mp_mmul(t[2 * j], t[2 * j + 1], pr.p, pr.p0i),
                        pr.R2,
                        pr.p,
                        pr.p0i,
                    );
                }
                mp_iNTT(logm - 1, dst, &igm, pr.p, pr.p0i);
            }
        }
        let mut tmp = vec![0u32; tlen];
        zint_rebuild_CRT(&mut out, tlen, hm, 2, true, &mut tmp);
        // The tables are public: wiped as well, so that the solver frees no block with data.
        for w in [&mut t, &mut tmp, &mut gm, &mut igm] {
            crate::wipe::vec(w);
        }
        levels.push(out);
    }

    levels
}

/// NTRUSolve: $`(F,G)`$ with $`fG-gF=q`$ in $`\mathbb Z[x]/(x^n+1)`$, Babai-reduced against
/// $`(f,g)`$, or `None` (see the module documentation). $`n=2^{\mathrm{logn}}`$, $`n\ge2`$, and the
/// lengths of `f` and `g` are `n` (panics otherwise). The intermediate values are wiped.
pub(crate) fn ntru_solve(
    logn: u32,
    prof: &Profile,
    f: &[i16],
    g: &[i16],
) -> Option<(Vec<i32>, Vec<i32>)> {
    solve_traced(logn, prof, f, g, &mut |_, _| {})
}

/// [`ntru_solve`], reporting the mask `ok` after the deepest level (`depth = logn`) and after the
/// reduction of each level (`depth < logn`) to `trace` (tests only read it).
pub(crate) fn solve_traced(
    logn: u32,
    prof: &Profile,
    f: &[i16],
    g: &[i16],
    trace: &mut dyn FnMut(usize, u32),
) -> Option<(Vec<i32>, Vec<i32>)> {
    let n = 1usize << logn;
    assert!(
        (1..=10).contains(&logn) && f.len() == n && g.len() == n && prof.small[0] == 1,
        "ntru_solve: lengths"
    );
    let depth_max = logn as usize;

    // 1. The tower: levels[d] holds f_d then g_d, prof.small[d] words each, n >> d coefficients.
    let mut levels = tower(logn, prof, f, g);

    // 2. The deepest level: x u - y v = 1 for the resultants x = f_L, y = g_L, so that
    // (F, G) = (q v, q u). When one resultant is even, the binary GCD runs on (x + y, y) or on
    // (x, y + x), and the coefficients are mapped back.
    let slen = prof.small[depth_max];
    let mut ok = u32::MAX;
    let (mut big, mut cur_len) = {
        let (x, y) = levels[depth_max].split_at(slen);
        let mx = (x[0] & 1).wrapping_sub(1); // all ones if x is even
        let my = (y[0] & 1).wrapping_sub(1);
        ok &= !(mx & my);
        let (mut xp, mut yp) = (x.to_vec(), y[..slen].to_vec());
        let c = add_masked(&mut xp, &y[..slen], mx) | add_masked(&mut yp, x, my);
        ok &= !tbmask(c.wrapping_neg());
        // Both stay below 2^(31 slen - 1), so that the coefficients below read as signed.
        ok &= !tbmask(((xp[slen - 1] | yp[slen - 1]) >> 30).wrapping_neg());
        let (mut u, mut v) = (vec![0u32; slen], vec![0u32; slen]);
        let mut tmp = vec![0u32; 4 * slen];
        ok &= zint_bezout(&mut u, &mut v, &xp, &yp, &mut tmp);
        // x' u' - y' v' = 1 with x' = x + y (x even) or y' = y + x (y even):
        // u = u' - v' if y is even, v = v' - u' if x is even.
        let (u0, v0) = (u.clone(), v.clone());
        sub_masked(&mut u, &v0, my);
        sub_masked(&mut v, &u0, mx);
        ok &= mul_small_signed(&mut v, prof.q);
        ok &= mul_small_signed(&mut u, prof.q);
        let mut big = Vec::with_capacity(2 * slen);
        big.extend_from_slice(&v);
        big.extend_from_slice(&u);
        for w in [&mut xp, &mut yp, &mut u, &mut v, &mut tmp] {
            crate::wipe::vec(w);
        }
        let (mut u0, mut v0) = (u0, v0);
        crate::wipe::vec(&mut u0);
        crate::wipe::vec(&mut v0);
        (big, slen)
    };
    trace(depth_max, ok);

    // The slot values of f_d and g_d, for d < L, by products from the FFT of f and g.
    let mut slots: Vec<(Slots, Slots)> = Vec::with_capacity(depth_max);
    {
        let mut vf: Vec<f64> = f.iter().map(|&x| f64::from(x)).collect();
        let mut vg: Vec<f64> = g.iter().map(|&x| f64::from(x)).collect();
        fft::fft(logn, &mut vf);
        fft::fft(logn, &mut vg);
        slots.push((Slots::from_fft(&vf), Slots::from_fft(&vg)));
        crate::wipe::vec(&mut vf);
        crate::wipe::vec(&mut vg);
        for d in 1..depth_max {
            let next = (slots[d - 1].0.field_norm(), slots[d - 1].1.field_norm());
            slots.push(next);
        }
    }

    // 3. Lift and reduce, from depth L - 1 up to 0.
    for d in (0..depth_max).rev() {
        let m = n >> d;
        let hm = m >> 1;
        let logm = logn - d as u32;
        let (slen, llen) = (prof.small[d], prof.large[d]);
        let tlen = cur_len;
        let fg = &levels[d];
        let mut out = vec![0u32; 2 * llen * m];
        let (mut gm, mut igm) = (vec![0u32; m], vec![0u32; m]);
        let (mut tf, mut tg, mut tbf, mut tbg) =
            (vec![0u32; m], vec![0u32; m], vec![0u32; hm], vec![0u32; hm]);
        for i in 0..llen {
            let pr = &PRIMES[i];
            mp_mkgmigm(logm, pr.g, pr.ig, pr.p, pr.p0i, &mut gm, &mut igm);
            to_ntt(&big[..tlen * hm], tlen, hm, logm - 1, i, &gm, &mut tbf);
            to_ntt(&big[tlen * hm..], tlen, hm, logm - 1, i, &gm, &mut tbg);
            to_ntt(&fg[..slen * m], slen, m, logm, i, &gm, &mut tf);
            to_ntt(&fg[slen * m..], slen, m, logm, i, &gm, &mut tg);
            let (of, og) = out.split_at_mut(llen * m);
            let of = &mut of[i * m..(i + 1) * m];
            let og = &mut og[i * m..(i + 1) * m];
            for j in 0..hm {
                let mf = mp_mmul(tbf[j], pr.R2, pr.p, pr.p0i);
                let mg = mp_mmul(tbg[j], pr.R2, pr.p, pr.p0i);
                of[2 * j] = mp_mmul(tg[2 * j + 1], mf, pr.p, pr.p0i);
                of[2 * j + 1] = mp_mmul(tg[2 * j], mf, pr.p, pr.p0i);
                og[2 * j] = mp_mmul(tf[2 * j + 1], mg, pr.p, pr.p0i);
                og[2 * j + 1] = mp_mmul(tf[2 * j], mg, pr.p, pr.p0i);
            }
            mp_iNTT(logm, of, &igm, pr.p, pr.p0i);
            mp_iNTT(logm, og, &igm, pr.p, pr.p0i);
        }
        let mut tmp = vec![0u32; llen];
        zint_rebuild_CRT(&mut out, llen, m, 2, true, &mut tmp);
        crate::wipe::vec(&mut tmp);

        // f and g in RNS and NTT form over slen + 2 primes, for the subtractions.
        let mut fg_ntt = Vec::new();
        if logm >= 4 {
            fg_ntt = vec![0u32; 2 * (slen + 2) * m];
            for set in 0..2 {
                for i in 0..slen + 2 {
                    let pr = &PRIMES[i];
                    mp_mkgmigm(logm, pr.g, pr.ig, pr.p, pr.p0i, &mut gm, &mut igm);
                    let src = &fg[set * slen * m..(set + 1) * slen * m];
                    let dst =
                        &mut fg_ntt[(set * (slen + 2) + i) * m..(set * (slen + 2) + i + 1) * m];
                    to_ntt(src, slen, m, logm, i, &gm, dst);
                }
            }
        }
        let sl = (&slots[d].0, &slots[d].1);
        ok &= reduce(
            logm,
            prof,
            slen,
            llen,
            fg,
            &fg_ntt,
            sl,
            &mut out,
            if d == 0 { 2 } else { 1 },
        );
        trace(d, ok);

        // Keep the first slen words of F and of G.
        let mut next = vec![0u32; 2 * slen * m];
        next[..slen * m].copy_from_slice(&out[..slen * m]);
        next[slen * m..].copy_from_slice(&out[llen * m..(llen + slen) * m]);
        for w in [
            &mut out,
            &mut big,
            &mut fg_ntt,
            &mut tf,
            &mut tg,
            &mut tbf,
            &mut tbg,
            &mut gm,
            &mut igm,
        ] {
            crate::wipe::vec(w);
        }
        big = next;
        cur_len = slen;
    }
    for level in levels.iter_mut() {
        crate::wipe::vec(level);
    }
    crate::wipe::drop_all(&mut levels);
    for (a, b) in slots.iter_mut() {
        a.wipe();
        b.wipe();
    }
    crate::wipe::drop_all(&mut slots);

    // 4. Depth 0: one word per coefficient (prof.small[0] == 1), sign-extended.
    let sx = |w: u32| ((w << 1) as i32) >> 1;
    let mut big_f: Vec<i32> = big[..n].iter().map(|&w| sx(w)).collect();
    let mut big_g: Vec<i32> = big[n..2 * n].iter().map(|&w| sx(w)).collect();
    crate::wipe::vec(&mut big);
    if crate::ctgrind::public_bool(ok == u32::MAX) {
        Some((big_f, big_g))
    } else {
        crate::wipe::vec(&mut big_f);
        crate::wipe::vec(&mut big_g);
        None
    }
}

#[cfg(test)]
mod tests {
    use super::{Slots, pow2};
    use crate::fft;
    use crate::prng::{Prng, Shake256Prng};
    use num_bigint::BigInt;
    use num_traits::ToPrimitive;

    /// The slots of N(f) from products of the slots of f equal the FFT of N(f), computed from
    /// its exact coefficients (small enough to be exact in f64), for every size.
    #[test]
    fn slot_products_match_fft() {
        let mut prng = Shake256Prng::new(b"slots");
        for logm in 2..=10u32 {
            let m = 1usize << logm;
            let f: Vec<i64> = (0..m).map(|_| (prng.next_u64() % 15) as i64 - 7).collect();
            let fb: Vec<BigInt> = f.iter().map(|&x| BigInt::from(x)).collect();
            let nf = crate::keygen::bigpoly::field_norm(&fb);
            let mut vf: Vec<f64> = f.iter().map(|&x| x as f64).collect();
            fft::fft(logm, &mut vf);
            let prod = Slots::from_fft(&vf).field_norm();
            let mut vn: Vec<f64> = nf.iter().map(|x| x.to_f64().unwrap()).collect();
            if logm >= 2 {
                fft::fft(logm - 1, &mut vn);
            }
            let qn = m / 4;
            let scale = vn.iter().fold(0f64, |a, &x| a.max(x.abs()));
            for u in 0..qn {
                let (r, i) = (prod.re[u] * pow2(prod.e[u]), prod.im[u] * pow2(prod.e[u]));
                let (dr, di) = (vn[u], vn[u + qn]);
                let err = ((r - dr).abs() + (i - di).abs()) / scale;
                assert!(
                    err < 1e-12,
                    "logm {logm} slot {u}: product ({r}, {i}) against FFT ({dr}, {di})"
                );
            }
        }
    }
}
