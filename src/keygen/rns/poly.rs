#![allow(non_snake_case)]
#![allow(non_upper_case_globals)]

use super::mp31::*;
use super::zint31::*;

// ======================================================================== 
// Operations on polynomials modulo X^n+1
// ======================================================================== 

// Compute the roots for NTT and inverse NTT.
// Inputs:
//    logn   wanted degree (logarithmic, 0 to 10)
//    g      primitive 2048-th root of 1 modulo p (Montgomery representation)
//    ig     inverse of g modulo p (Montgomery representation)
//    p      modulus
//    p0i    -1/p mod 2^32
// Outputs are written into gm[] and igm[]; in both slices, exactly
// n = 2^logn values are written. Output values are in Montgomery
// representation.
pub(crate) fn mp_mkgmigm(logn: u32, g: u32, ig: u32, p: u32, p0i: u32,
    gm: &mut [u32], igm: &mut [u32])
{
    // We want a primitive 2n-th root of 1; we have a primitive 2048-th root
    // of 1, so we must square it a few times if logn < 10.
    let mut g = g;
    let mut ig = ig;
    for _ in logn..10 {
        g = mp_mmul(g, g, p, p0i);
        ig = mp_mmul(ig, ig, p, p0i);
    }

    let k = 10 - logn;
    let mut x1 = mp_R(p);
    let mut x2 = mp_hR(p);
    for i in 0..(1 << logn) {
        let v = REV10[i << k] as usize;
        gm[v] = x1;
        igm[v] = x2;
        x1 = mp_mmul(x1, g, p, p0i);
        x2 = mp_mmul(x2, ig, p, p0i);
    }
}

// Apply NTT over a polynomial in GF(p)[X]/(X^n+1). Input coefficients are
// expected in unsigned representation. The polynomial is modified in place.
// The number of coefficients is n = 2^logn, with 0 <= logn <= 10. The gm[]
// table must have been initialized with mp_mkgm() (or mp_mkgmigm()) with
// at least n elements.
pub(crate) fn mp_NTT(logn: u32, a: &mut [u32], gm: &[u32], p: u32, p0i: u32) {
    if logn == 0 {
        return;
    }
    let mut t = 1 << logn;
    for lm in 0..logn {
        let m = 1 << lm;
        let ht = t >> 1;
        let mut j0 = 0;
        for i in 0..m {
            let s = gm[i + m];
            for j in 0..ht {
                let j1 = j0 + j;
                let j2 = j1 + ht;
                let x1 = a[j1];
                let x2 = mp_mmul(a[j2], s, p, p0i);
                a[j1] = mp_add(x1, x2, p);
                a[j2] = mp_sub(x1, x2, p);
            }
            j0 += t;
        }
        t = ht;
    }
}

// Apply inverse NTT over a polynomial in GF(p)[X]/(X^n+1). Input
// coefficients are expected in unsigned representation. The polynomial is
// modified in place. The number of coefficients is n = 2^logn, with
// 0 <= logn <= 10. The igm[] table must have been initialized with
// mp_mkigm() (or mp_mkgmigm()) with at least n elements.
pub(crate) fn mp_iNTT(logn: u32, a: &mut [u32], igm: &[u32], p: u32, p0i: u32) {
    if logn == 0 {
        return;
    }
    let mut t = 1;
    for lm in 0..logn {
        let hm = 1 << (logn - 1 - lm);
        let dt = t << 1;
        let mut j0 = 0;
        for i in 0..hm {
            let s = igm[i + hm];
            for j in 0..t {
                let j1 = j0 + j;
                let j2 = j1 + t;
                let x1 = a[j1];
                let x2 = a[j2];
                a[j1] = mp_half(mp_add(x1, x2, p), p);
                a[j2] = mp_mmul(mp_sub(x1, x2, p), s, p, p0i);
            }
            j0 += dt;
        }
        t = dt;
    }
}

// Get the maximum bitlength of the coefficients of the provided polynomial
// (degree 2^logn, coefficients in plain representation, xlen words per
// coefficient).
pub(crate) fn poly_max_bitlength(logn: u32, x: &[u32], xlen: usize) -> u32 {
    let n = 1usize << logn;
    let mut t = 0u32;
    let mut tk = 0u32;
    for i in 0..n {
        // Extend sign bit into a 31-bit mask.
        let m = (x[i + ((xlen - 1) << logn)] >> 30).wrapping_neg() & 0x7FFFFFFF;

        // Get top non-zero sign-adjusted word, with index.
        //   c    top non-zero word
        //   ck   index at which c was found
        let mut c = 0u32;
        let mut ck = 0u32;
        for j in 0..xlen {
            // Sign-adjust the word.
            let w = x[i + (j << logn)] ^ m;

            // If the word is non-zero, then update c and ck.
            let nz = (w.wrapping_sub(1) >> 31).wrapping_sub(1);
            c ^= nz & (c ^ w);
            ck ^= nz & (ck ^ (j as u32));
        }

        // If ck > tk, or ck == tk but c > t, then (c,ck) must replace
        // (t,tk) as current candidate.
        let nz1 = tk.wrapping_sub(ck);
        let nz2 = (tk ^ ck).wrapping_sub(1) & t.wrapping_sub(c);
        let nz = tbmask(nz1 | nz2);
        t ^= nz & (t ^ c);
        tk ^= nz & (tk ^ ck);
    }

    31 * tk + bitlength(t)
}

// Return (q, r) where q = x / 31 and r = x % 31. This function works for
// any integer x up to 63487 (inclusive).
#[inline(always)]
pub(crate) const fn divrem31(x: u32) -> (u32, u32) {
    let q = x.wrapping_mul(67651) >> 21;
    let r = x - 31 * q;
    (q, r)
}

// Subtract f*k*2^scale_k from F. Coefficients of F and f use Flen and flen
// words, respectively, and are in plain signed representation. Coefficients
// from k are signed 32-bit integers (provided in u32 slots).
pub(crate) fn poly_sub_scaled(logn: u32, F: &mut [u32], Flen: usize,
    f: &[u32], flen: usize, k: &[u32], sc: u32)
{
    if flen == 0 {
        return;
    }
    let (sch, scl) = divrem31(sc);
    if (sch as usize) >= Flen {
        return;
    }
    let flen = core::cmp::min(flen, Flen - (sch as usize));

    // TODO: optimize cases with logn <= 3

    let n = 1usize << logn;
    for i in 0..n {
        let kf = k[i].wrapping_neg() as i32;
        for j in i..n {
            zint_add_scaled_mul_small(
                &mut F[j..], Flen, &f[(j - i)..], flen, n, kf, sch, scl);
        }
        let kf = kf.wrapping_neg();
        for j in 0..i {
            zint_add_scaled_mul_small(
                &mut F[j..], Flen, &f[((j + n) - i)..], flen, n, kf, sch, scl);
        }
    }
}

// Subtract f*k*2^scale_k from F. This is similar to poly_sub_scaled(),
// except that:
//   - f is in RNS+NTT, and over flen+1 words (even though the plain
//     representation was over flen words).
//   - An extra temporary array is provided, with at least n*(flen+4) free
//     words.
// The multiplication f*k is internally computed using the NTT; this is
// faster at large degree.
// The value of logn MUST be at least 3.
pub(crate) fn poly_sub_scaled_ntt(logn: u32, F: &mut [u32], Flen: usize,
    f: &[u32], flen: usize, k: &[u32], sc: u32, tmp: &mut [u32])
{
    assert!(logn >= 3);
    let n = 1usize << logn;
    let tlen = flen + 1;

    // Compute k*f into a temporary area in RNS format, flen+1 words.
    let (gm, work) = tmp.split_at_mut(n);
    let (igm, work) = work.split_at_mut(n);
    let (fk, t1) = work.split_at_mut(tlen * n);
    for i in 0..tlen {
        let p = PRIMES[i].p;
        let p0i = PRIMES[i].p0i;
        let R2 = PRIMES[i].R2;
        mp_mkgmigm(logn, PRIMES[i].g, PRIMES[i].ig, p, p0i, gm, igm);
        for j in 0..n {
            t1[j] = mp_set(k[j] as i32, p);
        }
        mp_NTT(logn, t1, gm, p, p0i);
        let fs = &f[(i << logn)..];
        let ff = &mut fk[(i << logn)..];
        for j in 0..n {
            ff[j] = mp_mmul(mp_mmul(t1[j], fs[j], p, p0i), R2, p, p0i);
        }
        mp_iNTT(logn, ff, igm, p, p0i);
    }

    // Rebuild k*f in plain representation.
    zint_rebuild_CRT(fk, tlen, n, 1, true, t1);

    // Subtract k*f, with scaling, from F.
    let (sch, scl) = divrem31(sc);
    for i in 0..n {
        zint_sub_scaled(&mut F[i..], Flen, &fk[i..], tlen, n, sch, scl);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Sha256, Digest};

    fn inner_NTT(logn: u32, g: u32, ig: u32, p: u32, p0i: u32, R2: u32) {
        let mut tmp = [0u32; 5 * 1024];
        let n = 1 << logn;
        let (t1, tx) = tmp.split_at_mut(n);
        let (t2, tx) = tx.split_at_mut(n);
        let (w3, tx) = tx.split_at_mut(2 * n);
        let (t5, _) = tx.split_at_mut(n);

        // Generate random polynomials in t1 and t2.
        let mut sh = Sha256::new();
        for i in 0..n {
            sh.update((p as u64).to_le_bytes());
            sh.update((i as u16).to_le_bytes());
            let hv = sh.finalize_reset();
            t1[i] = (u64::from_le_bytes(*<&[u8; 8]>::try_from(&hv[0..8]).unwrap()) % (p as u64)) as u32;
            t2[i] = (u64::from_le_bytes(*<&[u8; 8]>::try_from(&hv[8..16]).unwrap()) % (p as u64)) as u32;
        }

        // Compute the product t1*t2 into w3 "manually", then reduce it
        // modulo X^n+1.
        for i in 0..(2 * n) {
            w3[i] = 0;
        }
        for i in 0..n {
            for j in 0..n {
                let z = (t1[i] as u64) * (t2[j] as u64) + (w3[i + j] as u64);
                w3[i + j] = (z % (p as u64)) as u32;
            }
        }
        for i in 0..n {
            let x = w3[i];
            let y = w3[i + n];
            if y > x {
                t5[i] = (x + p) - y;
            } else {
                t5[i] = x - y;
            }
        }

        // Convert t1 and t2 to the NTT domain, do the multiplication
        // in that domain, then convert back. This should yield the same
        // result as the "manual" process.
        let (gm, igm) = w3.split_at_mut(n);
        mp_mkgmigm(logn, g, ig, p, p0i, gm, igm);
        mp_NTT(logn, t1, gm, p, p0i);
        mp_NTT(logn, t2, gm, p, p0i);
        for i in 0..n {
            t1[i] = mp_mmul(t1[i], mp_mmul(t2[i], R2, p, p0i), p, p0i);
        }
        mp_iNTT(logn, t1, igm, p, p0i);
        assert!(t1 == t5);
    }

    #[test]
    fn NTT() {
        for logn in 1..11 {
            for i in 0..5 {
                inner_NTT(logn,
                    PRIMES[i].g, PRIMES[i].ig,
                    PRIMES[i].p, PRIMES[i].p0i, PRIMES[i].R2);
            }
        }
    }
}
