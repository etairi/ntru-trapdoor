# Security notes

## Randomness

Every function that needs randomness takes a 32-byte seed. Seeds must be secret, uniformly random
and fresh: draw them from the operating system's CSPRNG. A fixed seed makes a key, or a sample,
public.

`samp_pre` derives its coins from the key, the target and the seed, under the label
`ntru-trapdoor/v2/samp-pre` (`v1` up to 0.1.4). A repeated seed with another target therefore still gives
independent randomness, and a repeated (key, target, seed) gives the same preimage.

**Never run the sampler twice on the same key, target and seed under different floating-point
arithmetic**, for example two versions of this crate, or two platforms. The same coins under
slightly different rounding can return two different lattice points whose difference reveals the
secret key (LTYZ25, EUROCRYPT 2025). [`tests/kat.rs`](../tests/kat.rs) pins SampPre's outputs,
and any change that alters them must also move the label to the next version. Version 0.2.0 did,
to `v2`: its sampler reads a fixed number of bytes per trial (the section "Side channels").

## Key distribution: no unusually dense sublattice

Key generation follows DLP14 and Falcon: `f, g` have standard deviation `σ_fg = 1.17 √(q/2d)`,
and a key is accepted only if both of Falcon's Gram–Schmidt norms are at most `1.17 √q`. The
second test also rules out the dense sublattice that overstretched NTRU attacks exploit, whatever
the modulus.

**The attack.** The NTRU lattice `Λ = {(s₀, s₁) : s₀ + h s₁ = 0 mod q}` has rank `2d` and volume
`q^d`; with `h = g/f` it contains the sublattice `R·(g, −f)`. The overstretched NTRU attacks find
that sublattice when it is much denser than `Λ`, that is when `f` and `g` are small compared with
`√q` (Kirchner and Fouque, EUROCRYPT 2017; Ducas and van Woerden, "NTRU Fatigue", ASIACRYPT
2021). For ternary `f, g`, Ducas and van Woerden estimate the threshold at about
`q = 0.004 d^2.484` (a fit over prime `d` from 199 to 499, matrix NTRU): 2^16.9 at `d = 1024`,
below the PCS modulus 2^20 − 3. The threshold grows with the variance of the secret: Hough,
Sandsbråten and Silde (IACR Communications in Cryptology 1(4), 2024, Eq. (3)) fit
`q = 0.0058 σ² d^2.484` over the same range of `d`.

**Proved for every accepted key.**
- The trapdoor basis has Gram–Schmidt norms at most `M = 1.17 √q`. All `2d` norms multiply to
  `q^d`, so the lemma of Pataki and Tural (arXiv:0804.4014, Lemma 1) gives every rank-`d`
  sublattice of `Λ`, in particular `R·(g, −f)`, a volume of at least `(q/M)^d = (√q/1.17)^d`.
- Directly: with `s_j = |f(z_j)|² + |g(z_j)|²` at the `d` roots of `x^d + 1`,
  `vol(R·(g, −f))² = ∏ s_j`, `‖(g, f)‖² = (1/d) Σ s_j`, and Falcon's second squared Gram–Schmidt
  norm is `N₂ = (q²/d) Σ 1/s_j`. By AM–GM, `N₂ ≤ 1.17² q` gives
  `vol(R·(g, −f))^(1/d) ≥ √q/1.17`, and `vol(R·(g, −f))^(1/d) ≤ ‖(g, f)‖ ≤ 1.17 √q`.

So `vol(R·(g, −f))^(1/d)/√q` lies in `[1/1.17, 1.17] ≈ [0.8547, 1.17]`: no rank-`d` sublattice is
denser, per dimension, than `Λ` itself by more than a factor 1.17. For ternary `f, g` at the PCS
`(d, q)` this ratio would be about 0.032.

**What enforces it** is the second norm test, not `σ_fg`: with a looser Gram–Schmidt bound, small
`f, g` could pass at a large `q`. `Params::validate` therefore refuses a bound above
`(1.17 √q)² = 13689 q / 10000`; tighter bounds are accepted. Key generation evaluates `N₂` in `f64`,
with a relative error of about 2^-43, so the per-dimension bound reads
`vol(R·(g, −f))^(1/d) ≥ (1 − 2^-44) √q/1.17`.

**Measured.** On 2000 PCS keys, `vol(R·(g, −f))^(1/d)/√q` lies in `[0.9964, 1.0457]` (mean 1.0245)
and `‖(g, f)‖/√q` in `[1.1223, 1.1700]` (mean 1.1603)
(`cargo run --release --example stats_density`).

**Estimated** (heuristic: Gaussian heuristic, geometric series assumption). Ducas and van
Woerden's own estimator, run by `tools/stats/ntru_fatigue.py` from a checkout of their code
(https://github.com/WvanWoerden/NTRUFatigue), for progressive BKZ with 8 tours per block size:

| instance | expected successful block size | P[dense sublattice found first] |
|---|---|---|
| `pcs`: `q = 2^20 − 3`, `σ² = σ_fg²` (keys before the norm tests) | 948.08 | 0 |
| `pcs-worst`: the worst key the norm tests admit | 873.29 | 0 |
| `falcon1024`: `q = 12289`, its `σ_fg²` | 948.08 | 0 |

"0" means that at no block size did the estimator find a dense-sublattice probability above its
10^-7 threshold. For keys of this distribution `√q` cancels out of the estimates, so recovering a
PCS key is estimated to cost what recovering a Falcon-1024 key costs; Falcon's own estimate is BKZ
block size 936 (specification v1.2, Sect. 2.5.1 and Table 3.3).

**Limits.** The estimates use the Gaussian heuristic for the intersections of `R·(g, −f)` with
the sublattices spanned by the reduced basis, which Ducas and van Woerden leave unvalidated for
intersections of large dimension (their Sect. 4.3), and they do not model the rare "lucky lift"
events. Only the volume bound above is proved.

## Side channels

**SampPre at `Params::PCS` runs in constant time** with the feature `constant-time` (off by
default), as far as native `f64` arithmetic does, since 0.2.0. Its sampler keeps fn-dsa's
isochronous structure, fixed-length table scans and a Bernoulli test scaled by `σ_min / σ'`,
whose acceptance rate does not depend on `σ'` or on the centre (0.634 at the PCS set's base
width, 0.585 at fn-dsa's), so that the number of trials depends on neither. Version 2 of the
sampler (0.2.0, the seed label `v2`) also reads a fixed number of PRNG bytes per trial, 16 for
the base draw and 8 for the Bernoulli test, and runs the same operations on every trial: a scan
of the top 127 bits of the base draw against every entry, and the threshold computed and
compared in full. Version 1 read the draw's low bits on a tie of its top 63 bits (probability
2^-58.1 per draw), compared the Bernoulli bytes lazily, and computed the threshold only when the
first byte did not decide (2 of 256 trials). How many bytes and which path a trial took
depended on the draw and the threshold, and so, jointly with the trial's outcome, on the
centre and the width, which depend on the key. Version 2 costs about twice the time of the leaf
sampler, half of it in SHAKE256 output, and makes SampPre at the PCS set about 1.9 times slower
on an Apple M4 (265 µs against 139 µs, criterion medians of three interleaved rounds at load 3
to 5). The following remain:
- native `f64` arithmetic, which is variable time on some processors, for example on subnormal
  operands, which the sampler's values are not shown to avoid. The claim holds where `f64`
  operations are instructions of the processor, on x86-64 (SSE2) and aarch64, which CI tests.
  On a target that emulates `f64` in software, or computes it on the x87 unit (32-bit x86
  without SSE2), the operations take a time that depends on their values, and the outputs may
  differ from the known answers.
- the rejection loop over attempts, whose count depends on the norm of an attempt, which does
  not depend on the key.
- a tie of the top 127 bits of a base draw, of probability at most 41 · 2^-127 per draw, which
  reads 9 more bytes.
- at `Params::FALCON_1024`, fn-dsa's Bernoulli test, lazy comparison and shortcut included, which
  the bit-exact parity with fn-dsa requires.
- without the feature `constant-time`, key generation (the big-integer NTRUSolve, the division
  and square roots of its checks in `f64` and the bisection of the table of the sampler of `f`
  and `g`) and the expansion of a key (its division and square roots in `f64`). With the
  feature both run in constant time as well, key generation at the parameter sets that the
  tables of its NTRUSolve cover ("Key generation" below).
- without the feature `constant-time`, the shortcut of the Bernoulli test and the direct form of
  the base draw's tie test, with the same outputs.

Source code without a branch can still compile to one. Releases up to 0.1.2 test for a tie of
the width-3.1 base draw with an OR of 28 equalities, which rustc 1.100.0 compiles to a tree of
branches on the draw (checked for 0.1.2 on x86-64 and aarch64). The path through that tree gives
away the base sample of every trial to an observer of the branches, on a shared core or in power
or electromagnetic traces. The timing of whole calls does not depend on the key through it, since
the draws do not. The scan now takes the tie from the same sums as the count (the sampler's
documentation, `scan_top`). `tools/sampler_branches.py`, which CI runs on x86-64 and aarch64
with both toolchains, fails if the optimized code branches on a comparison with the table's
entries. It reads LLVM's IR, not the machine code.

Up to 0.1.3, SampPre had two more leaks of this kind, on values that depend on the key and the
samples.
- On x86-64 without SSE4.1, `f64::floor` (the integer part of every ffSampling centre) and
  `f64::round_ties_even` (the rounding of the lattice point) compile to calls of the C library's
  `floor` and `rint`, whose time depends on the library: a portable implementation branches on
  the exponent of the value. Both now go through conversions to an integer and back, as fn-dsa's
  portable code does, with the same values (tests `floor_i64_equals_floor` and
  `rint_equals_round_ties_even`). On aarch64, and in the x86-64-v3 copy of SampPre, rounding is
  one instruction. `tools/sampler_branches.py` also reads the x86-64 machine code and fails if
  SampPre's functions call the library's floor or rounding functions.
- The first-byte shortcut of the Bernoulli test skipped its estimate by a branch when the
  trial's exponent `s` is 8 or more (about once in a thousand trials at `σ' = σ_min`). The
  estimate is now computed for every trial and masked. On x86-64, x86-64-v3 and aarch64,
  rustc 1.100.0 compiles the mask to a comparison and a logical AND (`cmpltsd` and `andpd`,
  `fcmp` and `fcsel`), where a clamp `min(s, 8)` compiled to a branch (checked by reading the
  machine code, which no test repeats).

The `simd` feature (off by default) adds the crate's only `unsafe` code, in one module
(`src/simd`): SIMD kernels chosen at run time, each with the same results as the portable code
it replaces, which the tests compare. Like that code, the kernels do not branch on data and
index no table by a secret value: the FFT passes run the portable floating-point operations
lane by lane, and Keccak, the NTT and the reductions use bitwise operations, products and
minima. On x86-64 SampPre runs a copy of its own code compiled for x86-64-v3, chosen once per
process from the processor's features. `samp_pre_batch` squeezes the first blocks of the PRNG
streams of several calls together and keeps them until the calls read them, then wipes them
with the PRNG. How many blocks it squeezes depends only on the parameter set.

The ring arithmetic uses masks, and `RqPoly::from_i64`, `from_i32` and `from_i16` reduce
modulo `q` by a Barrett reduction with masks, not by a division, whose time depends on its
operands on many processors. `inverse` reveals only whether an element is a unit. With the
feature `constant-time`, the mask of the CRT for a negative value is opaque to the compiler,
which compiled it on x86-64 to a branch on the sign of each coefficient of the norm that
`is_invertible` takes of `f` when a key is decoded (rustc 1.100.0, found by Memcheck). The
mask is in `crt` itself, so every product that inlines it has it too. On an Apple M4 it added no
measurable time to products, `is_invertible` or SampPre, and 1 % to 4 % to Verify, and there it
compiles to `csetm` and an `and`, with no branch, as do the masks of `ExpandedKey::new`
(rustc 1.100.1, the assembly of `mul_prepared_mod_q` and of the check of the leaves).
`PreparedRqPoly::mul_ternary` also reveals whether its operand is ternary, because it takes a
faster path then.

### The feature `constant-time`

The feature, off by default, selects the measures against timing side channels that cost time,
all with the same outputs as the faster code they replace:
- the base draw's test for a tie from two counts over every entry (above), where the direct
  form is an OR of equalities that compilers turn into branches. In version 1 the same measure
  made SampPre at `Params::PCS` 7 to 8 % slower on a Google Axion (Neoverse V2), 4 % slower on an
  Intel Xeon 8581C with `simd` and no slower without it [measured for 0.1.3].
- the Bernoulli test of the width-3.1 base with its threshold computed on every trial, where
  the shortcut decides from the top byte of the uniform value in 254 of 256 trials and computes
  it in the other 2, with the same decisions and the same bytes read.
- the comparison of two `Preimage`s without an early exit.
- Arm's data-independent timing (DIT) around SampPre (each call of `samp_pre` and of
  `samp_pre_attempt`, and each group of `samp_pre_batch` on the thread that runs it),
  `ExpandedKey::new`, key generation, and the decoding and checks of a secret key, through
  side-channel-toolkit's guard. The architecture promises that the time of the arithmetic, the
  conditional selects and the loads and stores does not depend on their data only while DIT is set,
  and on Apple's M3 DIT also turned off the data memory-dependent prefetcher in the measurements of
  the GoFetch authors (USENIX Security 2024). On an Apple M4 it made SampPre 1 % to 2 % slower and
  `ExpandedKey::new` 5 % slower, and with every measure of the feature SampPre at `Params::PCS` took
  2 % less time than without it [measured, criterion medians of three interleaved rounds, load 4 to
  6].
- in key generation, a scan of every entry of the table of the sampler of `f` and `g` (the 240
  of 348 entries whose top 63 bits are nonzero at `Params::PCS`, the rest can only tie), with the
  tie counted from the same comparisons and the sign applied by a mask, in place of a bisection
  and a branch on the sign. On an Apple M4 it makes the draw of 2048 coefficients take 92 to
  99 µs against 40 µs [measured, load 7 to 8, criterion, two interleaved runs].
- in key generation, NTRUSolve on integers of a fixed number of words in place of big integers,
  at the parameter sets whose sizes its tables cover, with the same `(F, G)` ("Key generation"
  below). On an Apple M4 a solve takes 45 ms against 5 ms at `Params::PCS` and 20 ms against
  3 ms at `Params::FALCON_1024` [measured, medians over 50 keys, load 4 to 5], and `trapgen`
  at `Params::PCS` takes 66 to 68 ms against 5.9 ms, and at `Params::FALCON_1024` 29 to
  30 ms against 4.1 to 5.3 ms [criterion medians of two interleaved rounds, load 4 to 11].
- division and square root by integer arithmetic (`src/ctf64.rs`, from fn-dsa-sign's emulated
  floating point), with the processor's results bit for bit, where they apply to the key: the
  second Gram–Schmidt norm of a candidate and the ffLDL tree of `ExpandedKey::new`. These are
  not data-independent instructions on every processor, and Arm's DIT does not cover them.
  On an Apple M4 they make `ExpandedKey::new` about 10 times slower, 520 to 630 µs against 52
  to 55 µs at both parameter sets [the same runs]. A key is expanded once.

Without the feature these run faster and in variable time. The measures that cost nothing stay:
the floors and roundings without library calls, the masked estimate of the Bernoulli test and
the reductions without a division.

### Key generation

With the feature `constant-time`, key generation runs in constant time at the parameter sets
that the tables of its NTRUSolve cover (`Params::PCS` and `Params::FALCON_1024`), as far as `f64`
addition and multiplication do. It draws candidates `(f, g)` and drops each one that fails a
check, until one passes. How many candidates it draws, and which check drops each, depend on the
dropped candidates only, which are independent of the key, since each is drawn afresh from the
stream. The rest takes no branch and computes no address from a candidate:
- the sampler of `f` and `g` scans its whole table (above). A draw that comes out as `(+, 0)` is
  drawn again, which reveals that event and nothing about the value that replaces it, and a tie
  of its top 63 bits with an entry (probability below 2^-55 per draw) reads more bytes.
- the first norm is a sum of squares, and the second takes the inverses of
  `|f̂_j|² + |ĝ_j|²` with the constant-time division.
- the inverse of `f` modulo `q` reveals only whether `f` is a unit.
- NTRUSolve (`src/keygen/rns`) computes on integers of a fixed number of 31-bit words, which its
  tables give per depth and parameter set, with fn-dsa-kgen's arithmetic in RNS: its NTT, its
  CRT and its binary GCD, with 600 primes where fn-dsa has 308. It keeps the structure of
  fn-dsa's solver but not its reduction. fn-dsa's binary GCD needs both resultants odd, which
  fn-dsa obtains by drawing `f` and `g` of odd parity, and this crate does not. When one
  resultant is even, the GCD runs on the sum of the two, and the Bézout coefficients are mapped
  back, with masks. fn-dsa reduces `F` alone, by `F/f`, which failed for 47 % of this crate's
  candidates at `q = 12289` that pass the norm checks (188 of 400, at depths 6 to 8, where few
  FFT slots carry the products of hundreds of values of `f̂`), and fn-dsa then draws again. This
  solver reduces `(F, G)` by Babai's quotient `(F f* + G g*)/(f f* + g g*)`, as the big-integer
  solver does, in `f64` with the crate's FFT, 16 bits per round on a fixed schedule. The values
  of `f` and `g` in the slots of the FFT come from products of their values at depth 0, since
  the FFT of their coefficients would lose c bits in a slot c bits below the largest, and c
  reached 69 bits at depth 8 over 2000 keys. A round's quotient may take 62 bits. Two last rounds
  at depth 0 give Babai's point itself, which does not depend on the solution that the reduction
  starts from.
- the widths of `(F, G)` and the NTRU equation are checked over every coefficient, and only the
  verdicts are revealed.
- the ffLDL tree divides and takes square roots with the constant-time versions.

The new NTRUSolve returns the same `(F, G)` as the big-integer one. On 102,000 keys of each of the
two parameter sets (100,000 on an AMD EPYC, 2000 on an Apple M4) the two returned the same solution,
and on 1000 candidates of each set that pass the norm checks both solved or both failed, without
exception [measured, `keygen::rns` tests]. Both return Babai's point, which they could miss only
where a last quotient rounds within its `f64` error of a half-integer, and no key did. The tables
were measured on 1000 keys of the exact Sage solver per set, with a margin of 8 standard deviations
(`keygen::rns::Profile`). A value that outgrows its words makes the solver fail and the candidate is
dropped, and the exact check of the NTRU equation that follows rules out a wrong key. At a parameter
set that no table covers (another `q`, `n` or `σ_fg`, or a larger Gram–Schmidt bound), key
generation solves with big integers, in variable time.

Without the feature, key generation keeps the big-integer NTRUSolve, the processor's division
and square root and the bisection of the sampler's table, faster and in variable time. A trace
of the timing of one key generation could then reveal the trapdoor, which SampPre's leaks, if
any, could only do over many calls: generate keys offline, on a machine whose timing an
attacker cannot observe, or turn the feature on.

The expansion of a key (`ExpandedKey::new`) divides and takes square roots to build the ffLDL
tree, once per key. With the feature these are the constant-time versions, whose results are
the processor's bit for bit, so that the tree, the preimages and the parity with fn-dsa are
unchanged. Without it they are the processor's instructions. Its other operations take no
branch on the key (below).

### Checked under Memcheck

`tests/ctgrind.rs` (feature `ctgrind`, run by `tools/ctgrind.sh`) runs key generation at both
parameter sets, the decoding and expansion of a key, three calls of SampPre and a product by a
secret ternary polynomial (`RqPoly::from_coeffs`, `PreparedRqPoly::mul_ternary`) at
`Params::PCS` under Valgrind's Memcheck, with the seeds, the bytes of the key and the ternary
coefficients marked undefined, so that
Memcheck reports every branch and every memory address that depends on them (the method of
ctgrind). The crate marks public what is revealed by design (`src/ctgrind.rs`: whether a
candidate is dropped, whether NTRUSolve succeeds, whether a draw, a trial or an attempt is
repeated, whether an element is a unit, whether a key decodes and fits, whether its leaves are
in range, whether coefficients are in range and whether a factor is ternary, which the time of
`mul_ternary` reveals as documented, and the preimages that SampPre returns and the public keys),
so that the check passes only with no report
at all. It passes, with and without
`simd`, on an AMD EPYC (x86-64, rustc 1.100.0, 2026-11-30) and in CI on x86-64 and AArch64
Linux (2026-12-01). The first runs found branches where the source has none, fixed with the same
outputs:
- in the new NTRUSolve, before any release: fn-dsa-kgen's signed normalization of CRT values
  (`zint_norm_zero`), which the compiler left by a branch once the comparison was decided and
  whose conditional subtraction it chose by a branch, and the clamps of exponents, compiled to
  branches. The values are now opaque to the compiler, and the quotient is rounded from its
  bits rather than by a conversion instruction. On AArch64 only (CI, the generic target of a
  Linux build), the masks of the range check in its reduction became a branch on the
  comparison, and that mask is opaque to the compiler as well.
- in 0.2.0: the rounding of SampPre's lattice point to integers, whose saturating conversions
  compiled to comparisons and branches on the point, and the checks of the widths of a key
  (`SecretKey::to_bytes`, `SecretKey::validate`) and of its decoding, which stopped at the first
  coefficient out of range, and so did the check of `RqPoly::from_coeffs`, on the secret
  coefficients that a caller may pass (found by an application's run under Memcheck, which passes
  them, and checked here since). For a valid key each went the same way every time, so that neither
  the time nor the path of these operations depended on the key, but each compared secret values by
  a branch. The point is now converted from its bits, a value out of range drops the attempt as the
  saturated value did, and the checks run over every coefficient with masks and reveal only their
  verdict.

Valgrind runs neither AVX-512 code nor the macOS and Windows targets, which this check does not
cover, and it checks the code that one compiler produced.

## Wiping

Secret keys, expanded keys, PRNG states, preimages and the scratch buffers that hold the trapdoor
are wiped on drop, and so are the Keccak states and seeds of `samp_pre_batch` and the
polynomials that `SecretKey::from_parts` refuses, with the feature `zeroize` (on by default).
Explicit calls of `Zeroize::zeroize` and the `Zeroizing` buffer of `SecretKey::to_bytes` wipe
with or without it. With the feature `constant-time`, NTRUSolve's intermediates are buffers of
fixed size, wiped with the feature `zeroize`. Without it, the big-integer NTRUSolve's are not
wiped: `num-bigint` cannot wipe its buffers, and the crate's own limb buffers
(`keygen::flat::Flat`) and the `f64` buffers of its Babai reduction are left as well, since
wiping them would cost about 5 % of key generation and still leave the big integers.
Copies on the stack, which no type owns, are not wiped either.

## Input validation

Every `RqPoly` constructor checks the ring (`1 ≤ logn ≤ 10`, `3 ≤ q < 2^25`) and returns
`InvalidParams` outside it. `ExpandedKey::new` refuses trapdoors with `fG − gF ≠ q` and keys
whose leaf widths fall outside the base sampler's range. Decoders reject non-canonical
encodings.
