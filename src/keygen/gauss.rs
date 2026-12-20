//! The sampler of $`f`$ and $`g`$: exact $`D_{\mathbb Z,\sigma_{fg}}`$ from a 128-bit reverse
//! CDT of the half-Gaussian (design.md §5.9, step 1).
//!
//! Per coefficient: $`K=\#\{j:V<T_j\}`$ for $`V`$ uniform on $`[0,2^{128})`$ and a sign bit
//! $`b`$; return $`-K`$ if $`b=0`$, $`K`$ if $`b=1`$ and $`K\ne0`$, and draw again if $`b=1`$,
//! $`K=0`$.
//!
//! **Lazy draw** (the construction of the width-3.1 base sampler in `crate::sampler`). One
//! `next_u64` $`w`$ gives $`b=w\bmod2`$ and the top 63 bits $`H=\lfloor w/2\rfloor`$ of
//! $`V=H\cdot2^{65}+L`$. Write $`T_j=H_j\cdot2^{65}+L_j`$. Since
//! $`V<T_j\iff H<H_j\lor(H=H_j\land L<L_j)`$, if $`H`$ equals no $`H_j`$ then
//! $`K=\#\{j:H<H_j\}`$, counted over the top bits. Otherwise (probability at most
//! (number of rows)$`\cdot2^{-63}`$, $`2^{-54.6}`$ at the PCS set) the low 65 bits $`L`$ are
//! drawn (`next_u64`, then the low bit of `next_u8`) and $`K`$ is counted on the full $`V`$.
//! So $`(K,b)`$ has exactly the distribution of the full 128-bit draw [derived], and a draw
//! takes 8 PRNG bytes instead of 17 (keygen stage R4; adopted by the integrator).
//!
//! **Why this is exact** [derived]: $`\Pr[K=i]=(T_{i-1}-T_i)/2^{128}`$ with $`T_{-1}=2^{128}`$,
//! the half-Gaussian $`\propto\rho(i)`$ up to the 128-bit rounding of the table. With the sign
//! bit, $`\Pr[z=0]\propto\frac12\rho(0)`$ (only $`b=0,K=0`$) and
//! $`\Pr[z=\pm i]\propto\frac12\rho(i)`$ for $`i\ge1`$; conditioned on not redrawing,
//! $`\Pr[z]\propto\rho(z)`$. The redraw probability is $`\frac12\Pr[K=0]`$, 1.5% at the PCS set.
//!
//! The same construction as fn-dsa's `sample_f` (fn-dsa-kgen/src/gauss.rs:30-81: a sign bit and
//! a half-Gaussian CDT) with three changes: 128-bit entries instead of 15-bit ones, the lazy
//! draw, and no parity conditioning (unsolvable pairs are rejected by NTRUSolve instead).
//!
//! **Side channels.** With the feature `constant-time` the scan covers every entry, as fn-dsa's
//! does, and counts the ties from the same comparisons (the construction of `scan_top` in
//! `crate::sampler`): the time and the memory accesses of a draw do not depend on it, and the
//! sign is applied through a mask. What remains variable is the rare fallback (above) and the
//! redraw, whose event is independent of the value that is kept. Without the feature a binary
//! search finds $`K`$ and the sign takes a branch, with the same outputs (design.md §10).

use crate::Params;
use crate::prng::Prng;

/// [`crate::hazmat::sample_fg`].
pub(crate) fn sample_fg<P: Prng>(params: &Params, prng: &mut P, out: &mut [i16]) {
    let table = params.fg_table;
    assert!(
        table.len() <= i16::MAX as usize,
        "sample_fg: table too long for i16"
    );
    // The top bits of the table on the stack, where both presets keep them (at most
    // `TOPS_ON_STACK`), and on the heap for a longer table. The entries are public.
    let count = table.iter().take_while(|&&e| (e >> 65) != 0).count();
    let mut stack = [0u64; TOPS_ON_STACK];
    let mut heap = crate::wipe::Secret::new(Vec::new());
    let nonzero: &mut [u64] = if count <= TOPS_ON_STACK {
        &mut stack[..count]
    } else {
        heap.resize(count, 0);
        &mut heap[..]
    };
    for (t, &e) in nonzero.iter_mut().zip(table) {
        *t = (e >> 65) as u64;
    }
    let tops = Tops {
        nonzero,
        has_zero: count < table.len(),
    };
    sample_fg_with(table, &tops, prng, out);
}

/// The draws of [`sample_fg`], with the top bits of the table computed.
#[inline]
fn sample_fg_with<P: Prng>(table: &[u128], tops: &Tops<'_>, prng: &mut P, out: &mut [i16]) {
    for x in out.iter_mut() {
        *x = loop {
            let (k, b) = draw_half_with(table, tops, prng);
            if cfg!(feature = "constant-time") {
                // -K for b = 0, K for b = 1 (a conditional negation by a mask), drawn again for
                // b = 1 and K = 0: the only branch is on that event.
                let neg = (b as i16).wrapping_sub(1);
                let z = (k ^ neg).wrapping_sub(neg);
                // revealed by design: the replacement draw is independent
                if crate::ctgrind::public_bool((b == 0) | (k != 0)) {
                    break z;
                }
            } else {
                if b == 0 {
                    break -k;
                }
                if k != 0 {
                    break k;
                }
            }
        };
    }
}

/// [`sample_fg`] at a preset's table named as a static, the top bits on the stack, for the probes
/// of side-channel-toolkit's assembly checker (`--cfg ntru_trapdoor_asmcheck`): the checker reads
/// a static as public data, but not the pointer that `Params` holds, which the loader relocates,
/// and it reports the allocation of the path for long tables, which the presets never take.
#[cfg(ntru_trapdoor_asmcheck)]
pub(crate) fn sample_fg_static<P: Prng, const N: usize>(
    table: &'static [u128; N],
    prng: &mut P,
    out: &mut [i16],
) {
    let count = table.iter().take_while(|&&e| (e >> 65) != 0).count();
    let mut stack = [0u64; TOPS_ON_STACK];
    let nonzero = &mut stack[..count.min(TOPS_ON_STACK)];
    for (t, &e) in nonzero.iter_mut().zip(table) {
        *t = (e >> 65) as u64;
    }
    let tops = Tops {
        nonzero,
        has_zero: count < N,
    };
    sample_fg_with(table, &tops, prng, out);
}

/// The top 63 bits $`H_j=\lfloor T_j/2^{65}\rfloor`$ of the entries where they are nonzero (a
/// prefix of the table, which is non-increasing), and whether some entry has $`H_j=0`$. An
/// entry with $`H_j=0`$ never counts in $`K_H`$ and ties only with $`H=0`$ (the construction of
/// `scan_top` in `crate::sampler`), so the scan covers the nonzero ones: 240 of the 348 entries
/// at `Params::PCS`, 26 of 38 at `Params::FALCON_1024`.
struct Tops<'a> {
    nonzero: &'a [u64],
    has_zero: bool,
}

/// The nonzero top bits that [`sample_fg`] keeps on the stack: 240 at `Params::PCS` and 26 at
/// `Params::FALCON_1024`.
const TOPS_ON_STACK: usize = 256;

/// One lazy draw of $`(K,b)`$ (module documentation). `table` is non-increasing, as
/// [`Params::validate`] requires, so both predicates below are true on a prefix: the count of
/// the entries above a value is the length of that prefix.
#[cfg(test)]
pub(super) fn draw_half<P: Prng>(table: &[u128], prng: &mut P) -> (i16, u64) {
    let nonzero: Vec<u64> = table
        .iter()
        .map(|&e| (e >> 65) as u64)
        .take_while(|&t| t != 0)
        .collect();
    let tops = Tops {
        has_zero: nonzero.len() < table.len(),
        nonzero: &nonzero,
    };
    draw_half_with(table, &tops, prng)
}

/// [`draw_half`] with the top bits of the table computed once.
#[inline]
fn draw_half_with<P: Prng>(table: &[u128], tops: &Tops<'_>, prng: &mut P) -> (i16, u64) {
    let w = prng.next_u64();
    let b = w & 1;
    let h = w >> 1;
    let (mut k, tie) = if cfg!(feature = "constant-time") {
        top_count_scan(tops, h)
    } else {
        top_count_search(table, h)
    };
    // revealed: a tie of the top 63 bits (probability below 2^-55 per draw) reads more bytes
    if crate::ctgrind::public_bool(tie) {
        // A tie: the low 65 bits of V decide.
        let lo = prng.next_u64();
        let last = (prng.next_u8() & 1) as u128;
        let v = ((h as u128) << 65) | ((lo as u128) << 1) | last;
        k = if cfg!(feature = "constant-time") {
            full_count_scan(table, v)
        } else {
            full_count_search(table, v)
        };
    }
    (k as i16, b)
}

/// $`K_H=\#\{j:H<H_j\}`$ and whether some $`H_j`$ equals $`H`$, over every nonzero $`H_j`$ and
/// without a branch: $`\#\{j:H\le H_j\}`$ exceeds $`K_H`$ by the number of entries equal to
/// $`H`$, and the entries with $`H_j=0`$ tie with $`H=0`$ only.
#[inline]
fn top_count_scan(tops: &Tops<'_>, h: u64) -> (usize, bool) {
    let (mut lt, mut le) = (0usize, 0usize);
    for &t in tops.nonzero.iter() {
        lt += (h < t) as usize;
        le += (h <= t) as usize;
    }
    (lt, (le != lt) | ((h == 0) & tops.has_zero))
}

/// [`top_count_scan`] by a binary search: the entries with $`H_j=H`$, if any, start at index
/// $`K_H`$.
#[inline]
fn top_count_search(table: &[u128], h: u64) -> (usize, bool) {
    let k = table.partition_point(|&e| ((e >> 65) as u64) > h);
    (k, k < table.len() && ((table[k] >> 65) as u64) == h)
}

/// $`K=\#\{j:V<T_j\}`$ over every entry, without a branch.
#[inline]
fn full_count_scan(table: &[u128], v: u128) -> usize {
    table.iter().map(|&e| (v < e) as usize).sum()
}

/// [`full_count_scan`] by a binary search.
#[inline]
fn full_count_search(table: &[u128], v: u128) -> usize {
    table.partition_point(|&e| e > v)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scans and the binary searches agree on the tables of both presets, at and next to
    /// the top bits and the full value of every entry, at the ends of the range, and on random
    /// values.
    #[test]
    fn scans_equal_searches() {
        for params in [Params::PCS, Params::FALCON_1024] {
            let table = params.fg_table;
            let mut hs: Vec<u64> = vec![0, 1, (1 << 63) - 1, 1 << 62];
            let mut vs: Vec<u128> = vec![0, 1, u128::MAX, u128::MAX - 1];
            for &e in table {
                let t = (e >> 65) as u64;
                hs.extend([t, t.wrapping_sub(1), t + 1]);
                vs.extend([e, e.wrapping_sub(1), e.wrapping_add(1)]);
            }
            let mut x = 0x2545_f491_4f6c_dd1du64;
            for _ in 0..20_000 {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                hs.push((x >> 1) >> (x % 63));
                vs.push(((x as u128) << 64 | x.rotate_left(17) as u128) >> (x % 128));
            }
            let nonzero: Vec<u64> = table
                .iter()
                .map(|&e| (e >> 65) as u64)
                .take_while(|&t| t != 0)
                .collect();
            let tops = Tops {
                has_zero: nonzero.len() < table.len(),
                nonzero: &nonzero,
            };
            assert!(nonzero.len() <= TOPS_ON_STACK);
            for &h in &hs {
                let h = h & ((1 << 63) - 1);
                assert_eq!(
                    top_count_scan(&tops, h),
                    top_count_search(table, h),
                    "h {h:#x}"
                );
            }
            for &v in &vs {
                assert_eq!(
                    full_count_scan(table, v),
                    full_count_search(table, v),
                    "v {v:#x}"
                );
            }
        }
    }
}
