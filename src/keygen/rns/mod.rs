//! NTRUSolve in constant time, on fixed-size integers in RNS (no big integers).
//!
//! `mp31` (arithmetic modulo 31-bit primes, and 600 primes where fn-dsa has 308), `zint31` (big
//! integers in 31-bit words: CRT, binary GCD) and `poly` (NTT, and the operations on
//! polynomials with big coefficients) are fn-dsa-kgen 0.4.0's files (Thomas Pornin, The
//! Unlicense, see `NOTICE`), kept in fn-dsa's layout so that a diff against fn-dsa-kgen shows only
//! the changes of the port. `solve` is the solver built on them (its documentation says how
//! and why it differs from fn-dsa's).

#![allow(non_snake_case, non_upper_case_globals)]
#![allow(clippy::all)]

#[rustfmt::skip]
mod mp31;
#[rustfmt::skip]
mod poly;
mod solve;
#[rustfmt::skip]
mod zint31;

pub(crate) use solve::ntru_solve;

/// The sizes the solver assumes, for one family of parameter sets: 31-bit words per coefficient,
/// indexed by the depth $`d`$ (degree $`n/2^d`$), of $`(f_d,g_d)`$ and of the reduced
/// $`(F_d,G_d)`$ (`small`) and of the unreduced $`(F_d,G_d)`$ (`large`), and the bits that each
/// round of the reduction removes. A value that outgrows its words makes the solver fail (the
/// candidate is rejected), and the caller's exact check of the NTRU equation catches any wrong
/// solution, so that the tables decide the speed and the rate of rejections, not correctness.
///
/// The tables hold, for each size, the largest of the mean plus 8 standard deviations plus 2
/// bits and the largest value plus 4 bits, over 1000 keys of the exact Sage solver of
/// `tools/ntru_sizes.py` with $`\sigma_{fg}=1.17\sqrt{q/2n}`$, $`n=1024`$, and 2 more bits at the
/// deepest level (record: `ct-round-2026-11-27/k2-ntrusolve`).
pub(crate) struct Profile {
    /// The modulus $`q`$ of the NTRU equation $`fG-gF=q`$.
    pub(crate) q: u32,
    /// Words of $`(f_d,g_d)`$ and of the reduced $`(F_d,G_d)`$.
    pub(crate) small: [usize; 11],
    /// Words of the unreduced $`(F_d,G_d)`$.
    pub(crate) large: [usize; 10],
    /// Bits that each round of the reduction removes.
    pub(crate) reduce_bits: u32,
}

impl Profile {
    /// $`q=12289`$ (Falcon). At least fn-dsa-kgen's tables (ntru.rs:57-58) at every depth.
    pub(crate) const FALCON: Profile = Profile {
        q: 12289,
        small: [1, 1, 2, 3, 4, 8, 14, 28, 54, 106, 212],
        large: [1, 2, 3, 6, 11, 21, 41, 80, 158, 316],
        reduce_bits: 16,
    };

    /// $`q=1048573`$.
    pub(crate) const Q1048573: Profile = Profile {
        q: 1_048_573,
        small: [1, 1, 2, 3, 6, 11, 21, 41, 81, 159, 318],
        large: [2, 3, 5, 8, 16, 31, 61, 120, 238, 475],
        reduce_bits: 16,
    };

    /// The profile whose tables were measured for `params`: $`q`$ is 12289 or 1048573, $`n=1024`$,
    /// and neither $`\sigma_{fg}`$ nor the Gram–Schmidt bound exceeds the values the tables were
    /// measured with ($`1.17\sqrt{q/2n}`$ and $`1.17^2q`$, as in `Params::FALCON_1024` and
    /// `Params::PCS`). `None` otherwise: key generation then solves with big integers, in
    /// variable time.
    pub(crate) fn for_params(params: &crate::Params) -> Option<&'static Profile> {
        let prof = match params.q {
            12289 => &Self::FALCON,
            1_048_573 => &Self::Q1048573,
            _ => return None,
        };
        let q = f64::from(params.q);
        let sigma_max = 1.17 * (q / (2.0 * params.n() as f64)).sqrt();
        let covered = params.logn == 10
            && params.sigma_fg <= sigma_max * (1.0 + 1e-12)
            && params.gs_bound() <= 1.17 * 1.17 * q * (1.0 + 1e-12);
        covered.then_some(prof)
    }
}

#[cfg(test)]
mod tests {
    use super::Profile;
    use crate::keygen::{gauss, gs};

    /// Runs both solvers on the (f, g) of keys from `trapgen`, explicitly (with the feature
    /// `constant-time`, `trapgen` itself uses the RNS solver), and counts the keys the RNS solver
    /// fails on and the keys whose (F, G) differ. Returns (keys, failures, differences).
    fn compare_with_bigint(
        params: &crate::Params,
        prof: &Profile,
        seeds: core::ops::Range<u32>,
    ) -> (u32, u32, u32) {
        let (mut keys, mut failures, mut differences) = (0, 0, 0);
        for i in seeds {
            let mut seed = [0u8; 32];
            seed[..4].copy_from_slice(&i.to_le_bytes());
            let (_, sk) = crate::trapgen(params, &seed).expect("trapgen");
            let big = crate::keygen::solve::ntru_solve(params.q, &sk.f, &sk.g)
                .expect("the big-integer solver solves every key of trapgen");
            keys += 1;
            match super::ntru_solve(params.logn, prof, &sk.f, &sk.g) {
                None => failures += 1,
                Some(rns) => differences += u32::from(rns != big),
            }
        }
        (keys, failures, differences)
    }

    #[test]
    fn agrees_with_bigint_solver() {
        let r = compare_with_bigint(&crate::Params::FALCON_1024, &Profile::FALCON, 0..32);
        assert_eq!(r, (32, 0, 0), "q = 12289");
        let r = compare_with_bigint(&crate::Params::PCS, &Profile::Q1048573, 0..32);
        assert_eq!(r, (32, 0, 0), "q = 1048573");
    }

    /// The same over many keys (`NTRU_TRAPDOOR_LONG=1 cargo test --release -- --ignored
    /// compare_many --nocapture`, where `START`, `COUNT` and `RB` choose the seeds and the bits
    /// per round).
    #[test]
    #[ignore]
    fn compare_many() {
        if std::env::var("NTRU_TRAPDOOR_LONG").is_err() {
            return;
        }
        let rb: u32 = std::env::var("RB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        for (params, prof) in [
            (
                crate::Params::FALCON_1024,
                Profile {
                    reduce_bits: rb,
                    ..Profile::FALCON
                },
            ),
            (
                crate::Params::PCS,
                Profile {
                    reduce_bits: rb,
                    ..Profile::Q1048573
                },
            ),
        ] {
            let start: u32 = std::env::var("START")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1000);
            let count: u32 = std::env::var("COUNT")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(2000);
            let t = std::time::Instant::now();
            let r = compare_with_bigint(&params, &prof, start..start + count);
            println!(
                "q = {}, reduce_bits {rb}, seeds {start}..{}: (keys, failures, differences) = {r:?} in {:?}",
                params.q,
                start + count,
                t.elapsed()
            );
        }
    }

    /// Failures on random candidates that pass the checks before NTRUSolve, against the
    /// big-integer solver's (`NTRU_TRAPDOOR_LONG=1`, `--ignored failure_rate --nocapture`).
    #[test]
    #[ignore]
    fn failure_rate() {
        if std::env::var("NTRU_TRAPDOOR_LONG").is_err() {
            return;
        }
        for (params, prof) in [
            (crate::Params::FALCON_1024, &Profile::FALCON),
            (crate::Params::PCS, &Profile::Q1048573),
        ] {
            let n = params.n();
            let mut prng = crate::keygen::trapgen::keygen_prng(&params, &[7u8; 32]);
            let (mut f, mut g) = (vec![0i16; n], vec![0i16; n]);
            let (mut tried, mut both, mut rns_only, mut big_only) = (0, 0, 0, 0);
            while tried < 1000 {
                gauss::sample_fg(&params, &mut prng, &mut f);
                gauss::sample_fg(&params, &mut prng, &mut g);
                if !gs::passes_norm_fg(&params, gs::sq_norm_fg(&f, &g))
                    || !gs::passes_norm_ortho(&params, gs::ortho_sq_norm(&params, &f, &g))
                {
                    continue;
                }
                tried += 1;
                let rns = super::ntru_solve(params.logn, prof, &f, &g).is_some();
                let big = crate::keygen::solve::ntru_solve(params.q, &f, &g).is_some();
                match (rns, big) {
                    (false, false) => both += 1,
                    (false, true) => rns_only += 1,
                    (true, false) => big_only += 1,
                    _ => {}
                }
            }
            println!(
                "q = {}: {tried} candidates, both fail {both}, only RNS fails {rns_only}, only big-integer fails {big_only}",
                params.q
            );
        }
    }

    /// The tower of field norms equals the big-integer one at every level.
    #[test]
    fn tower_matches_bigint() {
        use num_bigint::BigInt;
        for (params, prof) in [
            (crate::Params::FALCON_1024, &Profile::FALCON),
            (crate::Params::PCS, &Profile::Q1048573),
        ] {
            let (_, sk) = crate::trapgen(&params, &[3u8; 32]).expect("trapgen");
            let levels = super::solve::tower(params.logn, prof, &sk.f, &sk.g);
            let mut fb: Vec<BigInt> = sk.f.iter().map(|&x| BigInt::from(x)).collect();
            let mut gb: Vec<BigInt> = sk.g.iter().map(|&x| BigInt::from(x)).collect();
            for d in 0..=params.logn as usize {
                let m = params.n() >> d;
                let len = prof.small[d];
                let read = |words: &[u32], i: usize| -> BigInt {
                    let mut v = BigInt::from(0);
                    for j in (0..len).rev() {
                        let w = words[i + j * m];
                        let w = if j + 1 == len {
                            BigInt::from(((w << 1) as i32) >> 1)
                        } else {
                            BigInt::from(w)
                        };
                        v = (v << 31) + w;
                    }
                    v
                };
                for i in 0..m {
                    assert_eq!(
                        read(&levels[d][..len * m], i),
                        fb[i],
                        "q {} depth {d} f[{i}]",
                        params.q
                    );
                    assert_eq!(
                        read(&levels[d][len * m..], i),
                        gb[i],
                        "q {} depth {d} g[{i}]",
                        params.q
                    );
                }
                if d < params.logn as usize {
                    fb = crate::keygen::bigpoly::field_norm(&fb);
                    gb = crate::keygen::bigpoly::field_norm(&gb);
                }
            }
        }
    }

    /// Time per solve, the RNS solver against the big-integer one, on the same keys, interleaved
    /// (`NTRU_TRAPDOOR_LONG=1 cargo test --release -- --ignored solve_timing --nocapture`).
    #[test]
    #[ignore]
    fn solve_timing() {
        if std::env::var("NTRU_TRAPDOOR_LONG").is_err() {
            return;
        }
        use std::time::Instant;
        for (params, prof) in [
            (crate::Params::FALCON_1024, &Profile::FALCON),
            (crate::Params::PCS, &Profile::Q1048573),
        ] {
            let keys: Vec<_> = (0..50u32)
                .map(|i| {
                    let mut seed = [9u8; 32];
                    seed[..4].copy_from_slice(&i.to_le_bytes());
                    crate::trapgen(&params, &seed).expect("trapgen").1
                })
                .collect();
            let (mut t_rns, mut t_big) = (Vec::new(), Vec::new());
            for sk in &keys {
                let t = Instant::now();
                let a = super::ntru_solve(params.logn, prof, &sk.f, &sk.g);
                t_rns.push(t.elapsed().as_secs_f64() * 1e3);
                let t = Instant::now();
                let b = crate::keygen::solve::ntru_solve(params.q, &sk.f, &sk.g);
                t_big.push(t.elapsed().as_secs_f64() * 1e3);
                assert_eq!(a, b);
            }
            let med = |v: &mut Vec<f64>| {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            };
            println!(
                "q = {}: median ms per solve, RNS {:.2}, big integers {:.2} (50 keys)",
                params.q,
                med(&mut t_rns),
                med(&mut t_big)
            );
        }
    }
}
