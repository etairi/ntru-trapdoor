# Changelog

All notable changes to this crate. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); the crate follows
[Semantic Versioning](https://semver.org/).

## [0.2.2] - 2026-12-20

Every output is that of 0.2.1, with and without the features: keys, preimages and encodings.
Key generation gave the keys of 0.2.1 on 240,400 keys of the two parameter sets, and 4000 with
the feature `constant-time`, and the big-integer NTRUSolve its solutions on 1.2 million random
pairs of every degree from 2 to 1024, solvable or not (an Apple M4 and an AMD EPYC).

### Fixed

- **Wiping without the feature `constant-time`.** Key generation solved the NTRU equation with
  num-bigint, which cannot wipe its buffers, and left the solver's intermediates in freed memory,
  with or without the feature `zeroize`: the field norms of `f` and `g`, the resultants, the
  Bézout coefficients, the products and the partial solutions of every level. The solver now runs
  on the crate's own big integers (`keygen::bignum`, schoolbook and Karatsuba products and
  squares, and long division), in buffers that are allocated at their final length and wiped
  when dropped, as are its limb buffers and the `f64` buffers and quotients of its Babai
  reduction. Key generation takes about 6 % less time than on num-bigint, its wipes included:
  on an Apple M4, 5.40 ms against 5.77 ms at `Params::PCS` and 3.86 ms against 4.09 ms at
  `Params::FALCON_1024`, and NTRUSolve 4.21 ms against 4.56 ms and 2.41 ms against 2.60 ms
  (criterion medians of five rounds alternated with 0.2.1), and with `simd` 5.11 ms against
  5.57 ms and 3.65 ms against 3.88 ms. num-bigint, num-integer and num-traits are no longer
  dependencies of the library, only of its tests, which keep the num-bigint solver as their
  oracle.
- **Wiping with the feature `constant-time`.** The constant-time NTRUSolve, whose intermediates
  0.2.1 documented as wiped, left some in freed memory: the powers of its secret scale in every
  approximation of `(F, G)`, the scratch of its CRT, a copy of `q v` that a growing vector freed,
  and the solution of a candidate that fails. They are wiped now.
- **Other values left in freed memory**, now wiped: the public key of a candidate that a later
  check of key generation rejects, and in `samp_pre_batch` with the feature `simd` the PRNGs of a
  group, which were moved out of their vector and left a copy of each Keccak state in its buffer.
  The vectors that hold other vectors (their pointers and lengths) are zeroed too, and the top
  bits of the table of the sampler of `f` and `g`, public, are kept on the stack.
- **Documentation.** Without the feature `constant-time` the crate claims nothing about timing
  attacks: the manifest and `docs/security.md` said that "the measures that cost nothing stay"
  without it. The note on the dependencies in the manifest pointed to design notes that the
  repository does not hold. `docs/testing.md` said that the x86-64 tests ran with rustc 1.100.0
  only and that no AMD processor was tested.

### Added

- `tests/heap_wipe.rs`: a global allocator reads every block that key generation, the encoding,
  decoding, checks and expansion of a secret key, SampPre, `samp_pre_batch`, the big-integer
  NTRUSolve and a product by a secret ternary polynomial free, at both parameter sets, and the
  test fails if one holds a nonzero byte, or, without the feature `zeroize`, if none does.
- Memcheck's constant-time check of builds for Apple's processors, which Valgrind cannot run on
  macOS: on arm64 Linux, compiled for the M1 (rustc's target for macOS on Apple silicon) and the
  M4, with and without `simd` (CI job `ctgrind-apple`). It passes.
- `examples/asmcheck_probes.rs` and the CI job `asmcheck`: side-channel-toolkit's assembly
  checker reads the compiled kernels of the computations on secrets (the leaf sampler, the
  sampler of `f` and `g`, the FFT, Keccak, and the division and square root of key generation)
  for branches, addresses and divisions that depend on secrets, on every path, on macOS, x86-64
  Linux and arm64 Linux, and on macOS with `simd` the Keccak kernels for Apple's SHA3
  instructions, which Memcheck never runs. Every probe is as expected, and the leaf sampler at
  Falcon-1024, documented as variable time, is reported.
- `examples/timing_screen.rs`: dudect's test, through side-channel-toolkit's `timing`, of the
  decoding and checks of a secret key, its expansion, SampPre, key generation on a candidate, a
  product by a secret ternary polynomial and the comparison of preimages, with the feature
  `constant-time`, against random keys, against a second fixed key and as its own control. On
  an Apple M4 with DIT set and on an AMD EPYC, no test found a difference, down to 0.1 % to 1 %
  of a call in most tests, and the big-integer NTRUSolve, documented as variable time, was
  flagged on both (`docs/security.md`, "Measured timing").

### Changed

- side-channel-toolkit 0.2.6, the latest release (was 0.1): its `dit` and `ctgrind` are those of
  0.1, and it is a dev-dependency too, for the timing screen.
- In `Cargo.lock`, for the tests and benchmarks only (criterion's dependencies): serde_json
  1.0.157, against vulnerabilities that cargo-deny reported in 1.0.151 (RUSTSEC-2026-0649, 0650
  and 0659), and serde 1.0.230 and pin-project-lite 0.2.19, whose versions in the lockfile were
  yanked. None of them is a dependency of the library.

## [0.2.1] - 2026-11-30

Every output is that of 0.2.0, with and without the features: keys, preimages and encodings.

### Added

- **Key generation in constant time**, with the feature `constant-time`, at `Params::PCS` and
  `Params::FALCON_1024` (the parameter sets whose sizes the tables of the new NTRUSolve cover).
  NTRUSolve computes on integers of a fixed number of words in RNS (`src/keygen/rns`, on
  fn-dsa-kgen's arithmetic), with the same `(F, G)` as the big-integer solver (102,000 keys
  per set, no difference), the second Gram–Schmidt norm of a candidate uses a constant-time
  division, and key generation runs with Arm's DIT set. A solve takes about 9 times as long
  (45 ms against 5 ms at `Params::PCS` on an Apple M4). Other parameter sets keep the
  big-integer solver.
- Division and square root by integer arithmetic (`src/ctf64.rs`, from fn-dsa-sign's emulated
  floating point), with the processor's results bit for bit, in the ffLDL tree of
  `ExpandedKey::new` and in the checks of key generation, with the feature `constant-time`.
- The feature `ctgrind` and `tests/ctgrind.rs`: Memcheck's constant-time check of key
  generation, the decoding and expansion of a key, SampPre and a product by a secret ternary
  polynomial, which passes with no report,
  with and without `simd` (`tools/ctgrind.sh`, a CI job on x86-64 and AArch64 Linux).

### Fixed

- Branches on secret values that the Memcheck check found, with the same outputs: the rounding
  of SampPre's lattice point to integers (its saturating conversions), and the checks of the
  widths of a secret key in `SecretKey::to_bytes` and `SecretKey::validate` and of its decoding,
  and the check of `RqPoly::from_coeffs`, which stopped at the first coefficient out of range.
  For a valid key and canonical coefficients each went the same way every time
  (`docs/security.md`, "Checked under Memcheck").
- The crate documentation listed `constant-time` as a default feature. It has been off by default
  since 0.2.0.

### Changed

- `sha2` 0.10 is a new dev-dependency, for the unit tests of the code from fn-dsa-kgen.
- The long tests of the new solver and of the constant-time division run only with
  `NTRU_TRAPDOOR_LONG=1`.

## [0.2.0] - 2026-11-30

SampPre's outputs change: its sampler is at version 2 and its seed label is
`ntru-trapdoor/v2/samp-pre`. Keys, products and encodings are those of 0.1.4. Every output is the
same with and without the new features.

### Changed

- **SampPre in constant time at `Params::PCS`.** The width-3.1 base reads 16 PRNG bytes per draw,
  the sign bit and the top 127 bits of its 192-bit uniform value, and compares them with every
  entry of the table without a branch. The low 65 bits are read only on a tie of the top bits,
  of probability at most 41 · 2^-127 per draw, where version 1 read 8 bytes and its low bits on
  a tie of the top 63 bits (2^-58.1). The Bernoulli test reads a whole `u64` and compares it with
  the threshold, which it computes on every trial, where version 1 compared byte by byte from
  the top and computed the threshold only when the first byte did not decide. The distributions
  are those of version 1. Version 1's reads and path depended on the draw and the threshold,
  and jointly with the trial's outcome its time did as well. SampPre at the PCS set takes
  about 1.9 times as long on an Apple M4 (`docs/security.md`). `Params::FALCON_1024` keeps
  fn-dsa's sampler, for the bit-exact parity tests, and its outputs change through the label
  alone.
- `BaseSampler::bytes_per_draw` is 16 for the width-3.1 base, and `BaseSampler::bernoulli_bytes`
  gives the bytes of its Bernoulli test (8, and 1 for fn-dsa's in the typical case).
- `tools/sampler_branches.py` reads 128-bit comparisons, their 64-bit halves, and comparisons
  with entries loaded from a table that a rolled loop scans (a branch there was invisible to it
  before), and says how many tables it read. Mutations of the scan (an early exit, an early
  return on a tie) make it fail.

### Added

- The feature `constant-time`, off by default: the measures against timing side channels that
  cost time. These are the base draw's test for a tie from the sums of its count (0.1.3), the
  comparison of `Preimage`s without an early exit (0.1.4), and a scan of every entry of the
  table of the sampler of `f` and `g`, with the sign applied by a mask, and, new, the CRT's
  mask for a negative value made opaque to the compiler: rustc 1.100.0 compiled it on x86-64 to
  a branch on the sign of every coefficient of the norm that `is_invertible` takes of `f`
  when a secret key is decoded or built from its parts (found by Memcheck), and, new, Arm's
  data-independent timing (DIT) around SampPre, each group of `samp_pre_batch` on the thread
  that runs it, `ExpandedKey::new` and the decoding and checks of a secret key, through the guard
  of side-channel-toolkit 0.1, a dependency of the feature only. Without it, the
  base draw tests the tie by an OR of equalities, preimages compare with an early exit and the
  sampler of `f` and `g` searches its table by bisection, faster and in variable time.
- `ExpandedKey::new` checks its leaves and takes their extremes (`leaf_sigma_range`) by masks,
  in every build, with the same results: `f64::min` and `f64::max` compiled to branches on the
  leaves.
- The feature `zeroize`, on by default: the wiping that happens by itself, on drop (secret keys,
  expanded keys, PRNG states, preimages) and of the scratch buffers of an operation. Explicit
  calls of `Zeroize::zeroize` and the `Zeroizing` buffer of `SecretKey::to_bytes` wipe either
  way. Without the feature, `SecretKey`, `ExpandedKey` and `Preimage` do not implement
  `ZeroizeOnDrop`.

## [0.1.4] - 2026-11-27

Side-channel and wiping fixes, with the same outputs. For the same inputs and seeds, every key,
preimage, product and encoding is the same bytes as in 0.1.3, with and without `simd`. The
known-answer tests and the fn-dsa parity tests pass unchanged on aarch64 and x86-64, so the seed
label stays `ntru-trapdoor/v1/samp-pre`.

### Fixed

- SampPre no longer calls the C library to round. On x86-64 without SSE4.1, the floor of every
  ffSampling centre and the rounding of the lattice point to integers compiled to calls of
  `floor` and `rint`, whose time depends on the library (a portable one branches on the
  exponent of the value). Both now go through conversions to an integer and back, as fn-dsa's
  portable code does. `tools/sampler_branches.py` now also reads the x86-64 machine code and fails
  on such a call in SampPre's functions, and CI runs it on macOS as well.
- The first-byte shortcut of the Bernoulli test no longer branches on the trial's exponent
  `s < 8`, which depends on the centre. The estimate is computed for every trial and masked.
- `RqPoly::from_i64`, `from_i32` and `from_i16` reduce modulo `q` by a Barrett reduction with
  masks instead of a division, whose time depends on its operands on many processors. They take
  the secret trapdoor in key generation and, in consumers, the halves of preimages.
  `RqPoly::to_centered` selects by a mask.
- `samp_pre_batch` wipes the vector of Keccak states from which it starts the PRNGs of a group,
  and derives the seeds of a group straight into a buffer that it wipes, where it left copies of
  both in freed memory.
- `SecretKey::from_parts` wipes its polynomials when it returns an error.

### Changed

- Two `Preimage`s compare without an early exit, in a time that depends on their lengths only.
- `Preimage`'s `Debug` output no longer shows the norm.

## [0.1.3] - 2026-11-19

Faster, with the same outputs, and a side-channel fix. For the same inputs and seeds, every key,
preimage, product and encoding is the same bytes as in 0.1.2, with and without the new feature.
The known-answer tests and the fn-dsa parity tests pass unchanged, so the seed label stays
`ntru-trapdoor/v1/samp-pre`. Figures below are against 0.1.2 on an Intel Xeon 8581C and an Apple
M4.

### Added

- The `simd` feature, off by default: SIMD kernels chosen at run time, in one module that may
  use `unsafe` code (the rest of the crate denies it). The environment variable
  `NTRU_TRAPDOOR_SCALAR` keeps the portable code.
  - x86-64: SampPre runs a copy of its code compiled for x86-64-v3 (AVX2, BMI1, BMI2, LZCNT and
    POPCNT, without FMA), with AVX2 kernels for its FFT passes. Keccak runs with AVX-512, else
    compiled for x86-64-v3. The NTT runs with AVX-512F and AVX2, and so do the CRT, the
    reductions modulo `q`, the norm of the inversion tower, the check of the NTRU equation and
    Verify's norm and final comparison.
  - aarch64: NEON for the FFT passes, the NTT and the same code around it, and the SHA3
    extension for Keccak on Apple's processors.
  - `samp_pre_batch` derives the seeds of several calls together and squeezes the first blocks
    of their PRNG streams together, 8 streams at a time with AVX-512, 4 with AVX2, 2 on Apple's
    processors and 3 on other aarch64 processors with the SHA3 extension. Each call still reads
    its own stream. The three-state kernel holds two states in vector registers, with SHA3
    instructions mixed with the other vector instructions, and the third in general-purpose
    registers. On a Google Axion (Neoverse V2) it takes 122 ns per state, against 267 ns for one
    state in the textbook form (below).
  - With it, on the Xeon, SampPre takes 29 % less time at `Params::PCS` and 29 % less at
    Falcon-1024, Verify 74 % less, a product in `R_q` 73 % less and a batch of 256 calls 42 %
    less. On the M4: 20 %, 18 %, 52 %, 58 % and 17 % less.

### Changed

- SampPre is faster without the feature too: 12 % at `Params::PCS` and 14 % at Falcon-1024 on
  the Xeon, 14 % and 12 % on the M4.
  - The Bernoulli step decides its first byte from an `f64` estimate of the threshold and
    computes FACCT's polynomial only in 2 of 256 trials, with the same result and the same PRNG
    bytes (a lemma, recorded in the sampler's documentation). That byte is compared with the
    estimate in floating point, without a conversion to an integer and without subtracting
    1/32 from the estimate first, an exact rewriting of the same comparison.
  - On aarch64, and in SampPre's x86-64-v3 copy, the sampler takes integer parts with one
    rounding instruction (`floor`, `trunc`) rather than a conversion to an integer and back,
    with the same values.
  - ffSampling's nodes of degree 4 are unrolled.
  - fn-dsa's base sampler reads its table by columns, which the compiler vectorizes: the same
    comparison on every row.
- On aarch64 the Keccak permutation of SHAKE256 runs in the textbook form (θ, ρ and π, then χ
  with `BIC`), which compiles to fewer instructions there than fn-dsa's lane-complementing form.
  That form stays the reference and the code of other processors. SHAKE256 is 10 % faster on a
  Google Axion and as fast as before on the M4.
- `RqPoly::to_bytes` and `PublicKey::to_bytes` write 32 bits at a time: 2.4 times faster on the
  M4 and 2.6 to 2.9 times on the Xeon (with the code layout), with the same bytes.

### Fixed

- The base sampler of `Params::PCS` (width 3.1) no longer branches on the draw. Every release
  tests for a tie of the draw's top bits with a table entry by an OR of 28 equalities, which
  rustc 1.100.0 compiles to a tree of branches on the draw (checked for 0.1.2 on x86-64 and
  aarch64, security.md, "Side channels"). The tie now comes from sums over every entry, with
  the same results. Measured alone, this makes SampPre at `Params::PCS` 7 to 8 % slower on a
  Google Axion (Neoverse V2), 4 % slower on the Xeon with `simd` and no slower without it.
  Falcon-1024's base sampler, fn-dsa's, is not affected. `tools/sampler_branches.py` checks the
  compiled code, and CI runs it.

## [0.1.2] - 2026-11-19

Faster, with the same outputs: for the same inputs and seeds, every key, preimage, product and
encoding is the same bytes as in 0.1.1. The known-answer tests and the fn-dsa parity tests pass
unchanged, so the seed label stays `ntru-trapdoor/v1/samp-pre`.

### Added

- `PreparedRqPoly::mul_ternary`: the product with a ternary operand (coefficients 0, 1 and
  q − 1), computed modulo a single NTT prime when 2d⌊q/2⌋ is below that prime (q up to about
  2^21 at d = 1024, both presets included). Equal to `PreparedRqPoly::mul`. Its running time
  reveals whether the operand is ternary.
- `PreparedRqPoly::sum_of_products`: a sum of products with prepared operands, added in the NTT
  domain, so that each block of terms needs one inverse NTT per prime and one CRT. Equal to
  adding the products.
- `trapgen_expanded`: `trapgen` that also returns the `ExpandedKey` that its leaf check builds,
  the one `ExpandedKey::new` builds from the new key.
- `samp_pre_batch`: `samp_pre` for many targets and seeds, with the same results entry by entry.
- The `parallel` feature, off by default, with the optional dependency `rayon`.
  `samp_pre_batch` then runs on rayon's thread pool.

### Changed

- SampPre is faster: by 6 to 8 % on an Intel Xeon 8581C and by 8 to 12 % on an Apple M4, at both
  presets.
  - The SHAKE256 reads inline into the sampler. A read across a block boundary copies the bytes
    on each side instead of reading them one at a time.
  - ffSampling runs the work between its two recursive calls as one pass, and SampPre computes
    its target and its lattice point in one pass each, with the same IEEE operations on each
    value as before.
- Products in `R_q` are faster, by about 12 % on the Xeon (Verify and the inversion by 10 %) and by
  3 to 9 % on the M4. The inverse NTT no longer halves at every layer, and the factor 1/n moves
  into the pointwise product. Prepared operands are stored scaled, so that a prepared product
  needs one Montgomery multiplication per point instead of two. The NTT layers run over
  fixed-size blocks, with the two smallest layers merged.

## [0.1.1] - 2026-11-02

Documentation only: the code does not change.

### Documentation

- The README writes its formulas in Unicode and HTML instead of GitHub's `` $`…`$ `` math, which
  crates.io shows as raw LaTeX between dollar signs.

## [0.1.0] - 2026-11-02

First version. NTRU trapdoors in the DLP14 / Falcon convention for the lattice instantiation of the
predicate credential system (PCS): `R_q` arithmetic for `q = 5 mod 8`, TrapGen, SampPre at
arbitrary targets, Verify, and key encodings, at the PCS set and at Falcon-1024's parameters.

Documentation: a README in the usual crate shape, and the detailed notes in `docs/` (distribution
and precision, security, testing and benchmarks). The analysis scripts behind those notes are in
`tools/` (`tools/stats/`, `tools/ntru_sizes.py`, `tools/constants.py`), and
`examples/quickstart.rs` runs the README's example.

The entries below record what changed after the adversarial review and the statistics study of
2026-10-03, and after the overstretched-NTRU check of 2026-10-04 (marked). Earlier states of the
crate were never released; the label `ntru-trapdoor/v1/samp-pre` denotes this version.

### Fixed

- **SamplerZ's Bernoulli step no longer over-weights the far tail** (stats finding F1, high).
  fn-dsa's `ber_exp` saturates its shift at 63, so for `x >= 64 ln 2` it accepted with
  probability 2^-64 where the exact value is smaller, down to 2^-133 at the PCS leaves. That made
  the order-256 Rényi divergence of one SampPre call about 2^14 nats. The threshold is now 0
  whenever the shift reaches 64 (a mask, no branch). The per-trial acceptance changes by less than
  2^-124.9 and the byte consumption is unchanged; at Falcon-1024 the outcome differs from fn-dsa's
  with probability about 2^-96 per trial.
- **`ExpandedKey::new` validates the key** (review finding 1, medium). A key assembled with
  `SecretKey::from_parts` is checked with `SecretKey::validate` (fG - gF = q, the encoding widths,
  f invertible) before the tree is built; keys from `trapgen` and `SecretKey::from_bytes` carry a
  flag that skips the repeated check. Before, an inconsistent trapdoor gave "preimages" with
  `A s != t` that expose the sampler's integer coordinates.
- **`RqPoly` refuses rings it cannot compute in** (review finding 2, medium). Every constructor
  checks `1 <= logn <= 10` and `3 <= q < 2^25` and returns `Error::InvalidParams`; before, larger
  moduli gave wrong products and wrong `Some` inverses, and some parameters panicked.
- **`RqPoly::inverse` and `is_invertible` are exact for a composite modulus too**: the scalar at the
  bottom of the norm tower falls back to the extended Euclidean algorithm when Fermat's inverse
  fails (for a prime `q` only when the element is not a unit).
- `SecretKey::validate` (and so `SecretKey::from_bytes`) no longer leaves copies of the trapdoor
  in freed memory (review finding 3): see the NTT check below.

### Changed

- **`Params::validate` refuses a Gram–Schmidt bound above `(1.17 √q)² = 13689 q / 10000`**
  (2026-10-04). The second norm test, not `σ_fg`, is what rules out the dense sublattice that
  overstretched NTRU attacks exploit: with the bound, `vol(R·(g, −f))^(1/d)` lies within a factor
  1.17 of `√q` (security notes, "Key distribution"). A custom set may tighten the bound but no
  longer loosen it. Both presets sit exactly on the bound; no output changes.
- **The width-3.1 base table is rounded at 192 bits** (stats finding F2, medium): `BASE_3_1_192`,
  the same 41 rows as before, each rounded at 192 instead of 128 bits. The last row's relative
  error falls from +24% to 1.4% (the cut tail), and the sampler's own Rényi term per call from
  2^-57.5 to 2^-85.3, the floor set by FACCT's 2^-51 relative error. `BASE_3_1_128` is gone.
- **The base draw scans 28 entries instead of 41** (review finding 7): the 13 entries whose top 63
  bits are 0 can only tie, which one `H == 0` test covers. Same outputs, same fixed length per
  draw; SampPre at the PCS set takes 161 µs instead of 174 µs. The fallback now reads the low 129
  bits (25 bytes per draw instead of 17, with probability at most 2^-58.1).
- **Exact check of fG - gF = q with the two-prime NTT** (eight forward NTTs, residues wiped)
  instead of big-integer Kronecker products, in key generation and `SecretKey::validate`: the
  check takes about 41 µs instead of about 170 µs at d = 1024, so `validate` takes 72 µs instead
  of 200 µs and decoding a secret key 77 µs instead of 206 µs. The big-integer version remains as
  the tests' oracle.
- **Verify multiplies with a prepared `h`**: `PublicKey` keeps `h` in NTT form after the first use,
  so a call computes four NTTs instead of six, and `s mod q` uses a Barrett reduction instead of a
  division per coefficient: 30.4 µs -> 20.8 µs.
- **Rounding guard in SampPre** (review finding 4): an attempt whose `f64` lattice point lies
  farther than 2^-10 from an integer vector in some coordinate is discarded. The measured margin
  is about 2^26 (no valid key trips it). `hazmat::samp_pre_with` now returns `Option<Preimage>`.
- `RqPoly::zero` returns `Result<RqPoly, Error>`, like the other constructors.
- `Params::validate` rejects `samppre_max_attempts > 256` (the attempt counter is one byte).
- `trapgen` and `trapgen_with_stats` require `Params::check_leaf_window` (review finding 6): the
  window `[sigma / sqrt(B), sigma sqrt(B) / q]` of possible leaf widths, `B` the Gram-Schmidt bound,
  must lie inside the base sampler's range. The review proved that every leaf value lies in
  `[q^2/M, M]` with `M = max(N1, N2)`, so under the window check the leaf rejection of key
  generation fires only through rounding at the boundary. `trapgen_from_fg` does not require it,
  so that the leaf rejection stays testable.
- `KeygenReject` is `#[non_exhaustive]`; `verify` is `#[must_use]`.
- `Debug` of `RqPoly` (and of the new `PreparedRqPoly` and of `PublicKey`) prints the modulus and
  the degree only, not coefficients (an element may be secret, such as `f^-1`).
- The zeroize dependency no longer enables its `derive` feature (unused), which removes syn and
  quote from the library's build.

### Added

- `PreparedRqPoly`, `RqPoly::prepare` and `PublicKey::h_prepared`: products with a fixed operand
  (the public key, or the PCS's public parameters) in four NTTs instead of six.
- `Params::leaf_window` and `Params::check_leaf_window`.
- `tests/kat.rs`: known answers of TrapGen and SampPre at both presets. A change of SampPre's
  answers must come with a new seed-derivation label (LTYZ25: the same coins under different
  arithmetic leak the key).
- `tests/hardening.rs`: regression tests of the review and statistics findings through the public
  API (inconsistent trapdoors, invalid rings, leaf windows, the far-tail trial, API details).
- Unit tests: the precomputed ffLDL tree against a copy of fn-dsa's per-attempt recursion, bit for
  bit (design claim D1, which output parity alone cannot establish); the NTT check of the NTRU
  equation against the big-integer oracle; the far tail of `ber_exp`; prepared products; inverses
  for composite moduli; the rounding guard; Verify against the plain formula.
- `CHANGELOG.md`.
- (2026-10-04) `examples/stats_density.rs` (the density of `R·(g, −f)` over generated keys, by a
  direct DFT) and `tools/stats/ntru_fatigue.py` (Ducas and van Woerden's estimator, read from a
  checkout of their code), behind the key-distribution section of the security notes; the
  regression test H-6 in `tests/hardening.rs`.

### Documentation

- (2026-10-04) The API documentation renders its formulas: `docs/katex-header.html` (KaTeX 0.17.0
  from jsDelivr with SRI hashes, the header of the PCS and Jali crates) is passed to rustdoc by the
  `cargo docs` alias and by `[package.metadata.docs.rs]`. All 903 inline formulas of `src/` parse
  with KaTeX 0.17.0.
- (2026-10-04) Security notes: a key-distribution section. Every accepted key has
  `vol(R·(g, −f))^(1/d)/√q` in `[1/1.17, 1.17]` (proved: the lower end by Pataki–Tural, or by
  AM–GM on the second norm test; the upper end by AM–GM and the first test), so the key's lattice
  lacks the unusually dense sublattice that overstretched NTRU attacks exploit, although the PCS
  modulus is above the ternary fatigue point. With measurements on 2000 keys and the authors'
  estimator (heuristic: expected block size 948, the same as for Falcon-1024 keys, and no
  dense-sublattice event above its 10^-7 threshold). README: a note on the bound.
- README: performance table, precision and distribution evidence with the Rényi budget per number
  of calls, the leaf-range proposition, and the limitations.
- Corrected statements: output parity with fn-dsa certifies decisions and constants (to about
  10^-8 relative), not IEEE bit patterns; the rounding margin of SampPre is measured (2^-26.9 at
  the PCS set), not guessed (2^-15); `solve.rs` says that another FFT may return another, equally
  valid (F, G); NOTICE cites falcon-rust `src/math.rs:68-216`; the table generator says
  "non-increasing".
