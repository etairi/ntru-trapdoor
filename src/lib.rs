//! # ntru-trapdoor
//!
//! NTRU lattice trapdoors in the DLP14 / Falcon convention: the trapdoor machinery of the
//! lattice instantiation of the predicate credential system (PCS), the credential base Σ-vSIS
//! (building-blocks.tex, sec:inst-base-vsis), as a standalone library. The PCS-specific parts
//! (the public parameters $`v,b_u,b_\phi,B_r`$, the signing randomness $`x_1`$, the credential)
//! are not here.
//!
//! **Status.** Implemented, reviewed and tested end to end at both presets.
//!
//! ## Example
//!
//! ```
//! use ntru_trapdoor::{ExpandedKey, Params, RqPoly, samp_pre, trapgen, verify};
//!
//! let params = Params::PCS;
//! // Seeds must be fresh, secret and uniform (from the caller's RNG); fixed here for brevity.
//! let (pk, sk) = trapgen(&params, &[7u8; 32])?;
//! let ek = ExpandedKey::new(&sk)?; // the ffLDL tree, once per key
//! let t = RqPoly::from_coeffs(&params, &vec![12345; params.n()])?; // any element of R_q
//! let s = samp_pre(&ek, &t, &[9u8; 32])?; // a fresh seed per call
//! assert!(verify(&pk, &t, &s, params.beta_sq));
//! # Ok::<(), ntru_trapdoor::Error>(())
//! ```
//!
//! ## What the crate provides
//!
//! - [`Params`]: parameter sets, generic over $`(d,q,\text{widths})`$, with the presets
//!   [`Params::PCS`] ($`d=1024`$, $`q=1048573\equiv5\bmod8`$) and [`Params::FALCON_1024`]
//!   (fn-dsa's constants, for bit-exact parity tests).
//! - [`RqPoly`]: $`R_q=\mathbb Z_q[x]/(x^d+1)`$ for any $`q<2^{25}`$, including
//!   $`q\equiv5\bmod8`$ where there is no full NTT: exact multiplication (two-prime NTT and
//!   CRT), prepared products for fixed operands ([`PreparedRqPoly`]), inversion and
//!   invertibility (norm tower), canonical bit-packed encoding (20 bits per coefficient, 2560 B,
//!   at the PCS set).
//! - [`trapgen`]: TrapGen. $`f,g`$ from an exact 128-bit CDT of
//!   $`D_{\mathbb Z,\sigma_{fg}}`$, $`\sigma_{fg}=1.17\sqrt{q/(2d)}`$; rejection unless $`f`$ is
//!   invertible, both Falcon Gram–Schmidt norms are at most $`1.17\sqrt q`$, NTRUSolve finds
//!   $`fG-gF=q`$ exactly, and every ffSampling leaf width lies in the base sampler's range.
//!   The public key is $`h=g\,f^{-1}\bmod q`$ and $`A=[1\mid h]`$.
//! - [`ExpandedKey`]: the per-key ffLDL tree and FFT basis (Falcon's expanded key), built from a
//!   validated key.
//! - [`samp_pre`]: SampPre for an arbitrary target $`t\in R_q`$ (no hash-to-point): Falcon's
//!   fast-Fourier sampling in native `f64`, $`s=(s_0,s_1)`$ with $`s_0+h\,s_1=t\bmod q`$ and
//!   $`\|s\|^2\le\lfloor\beta^2\rfloor`$.
//! - [`verify`]: the norm bound and the linear relation (a product with the prepared $`h`$).
//! - Throughput helpers with the same outputs: [`trapgen_expanded`] (the key pair and its
//!   expanded key, built once), [`samp_pre_batch`] (many targets, on all cores with the
//!   `parallel` feature), [`PreparedRqPoly::sum_of_products`] and
//!   [`PreparedRqPoly::mul_ternary`].
//! - Key encodings: [`PublicKey::to_bytes`], [`SecretKey::to_bytes`] and their inverses.
//!
//! ## Conventions
//!
//! The paper's width $`\varsigma`$ is the GPV s-parameter, $`\rho_s(x)=e^{-\pi\|x\|^2/s^2}`$;
//! Falcon's and this crate's widths are standard-deviation parameters,
//! $`\rho(x)=e^{-x^2/(2\sigma^2)}`$, so $`\sigma=\varsigma/\sqrt{2\pi}`$. At the PCS set
//! $`\varsigma=6658.66`$ and $`\sigma=2656.42`$ (module `params`).
//!
//! ## Randomness
//!
//! The core functions take a 32-byte seed; internally they expand it with SHAKE256 (fn-dsa's
//! PRNG construction, so that the sampler can be compared bit for bit with fn-dsa). The caller
//! supplies fresh uniform seeds from a cryptographic RNG.
//!
//! ## Distribution
//!
//! The base sampler, the f, g sampler and every rejection step are exact up to their tables
//! (the base table is rounded at 192 bits) and FACCT's exponential (about $`2^{-51}`$ relative);
//! unlike fn-dsa, the Bernoulli step never over-weights the far tail (module `sampler`). The
//! ffSampling centres are computed in native `f64`: within $`2^{-35.4}\sigma'`$ of the exact
//! values on 1064 replayed calls at the PCS set. So a per-call statistical distance of
//! $`2^{-128}`$ is not claimed; the README gives the measured Rényi budget (order 256) per
//! number of calls.
//!
//! ## Side channels
//!
//! SampPre keeps fn-dsa's isochronous sampler (fixed-length table scans, a Bernoulli test scaled
//! by $`\sigma_{\min}/\sigma'`$), and takes its floors and roundings without library calls and
//! its Bernoulli estimate without a branch. At [`Params::PCS`] its sampler reads a fixed number
//! of bytes per trial and, with the feature `constant-time`, runs the same operations on every
//! trial (version 2, the seed label `ntru-trapdoor/v2/samp-pre`), so that SampPre there is
//! constant time as far as `f64` arithmetic is. [`Params::FALCON_1024`] keeps fn-dsa's Bernoulli
//! test, for the parity tests. With the feature, key generation at both parameter sets and the
//! expansion of a key run in constant time as well: NTRUSolve on integers of a fixed number of
//! words, with the same solutions as the big-integer one, and division and square root by
//! integer arithmetic, with the processor's results. Native `f64` arithmetic, the rejection
//! loops (whose outcomes do not depend on the key) and, without the feature, key generation
//! and the division and square roots of the expansion are variable time. Memcheck finds no
//! branch or address on secret values in key generation, the expansion and SampPre
//! (`tests/ctgrind.rs`), on x86-64 and AArch64 Linux and in builds for Apple's processors, and
//! side-channel-toolkit's assembly checker finds none in the kernels of the macOS build
//! (`examples/asmcheck_probes.rs`). The ring arithmetic uses masks, and the reductions of signed
//! integers modulo $`q`$ divide by nothing. The inverse reveals only whether an element is a
//! unit. [`PreparedRqPoly::mul_ternary`] also reveals whether its operand is ternary. Without the
//! feature the crate claims nothing about timing attacks. Secret keys, expanded keys, PRNG states,
//! preimages and the intermediates of an operation, NTRUSolve's included, are wiped before they
//! are freed, with the feature `zeroize` (`tests/heap_wipe.rs`, docs/security.md).
//!
//! ## Features
//!
//! - `constant-time` (off by default): the measures against timing side channels that cost time,
//!   with the same outputs as without them: the base draw's test for a tie from the sums of its
//!   count, the constant-time comparison of [`Preimage`]s, the full-table scan of the sampler of
//!   $`f,g`$, NTRUSolve on integers of a fixed number of words, division and square root by
//!   integer arithmetic, and Arm's DIT. Without it these are faster and run in variable time,
//!   and the crate claims nothing about timing attacks.
//! - `ctgrind`: Memcheck's constant-time check (`tests/ctgrind.rs`, run under Valgrind): the
//!   crate marks public what it reveals by design. Implies `constant-time`.
//! - `zeroize` (default): the wiping that happens by itself, on drop and of the scratch buffers of
//!   an operation, with or without `constant-time`. Explicit calls of
//!   [`zeroize::Zeroize::zeroize`] and the [`zeroize::Zeroizing`] buffers that the API returns
//!   wipe either way.
//! - `simd`: SIMD kernels chosen at run time, with the same outputs.
//! - `parallel`: [`samp_pre_batch`] on rayon's thread pool, with the same outputs.
//!
//! ## Credits
//!
//! Ported from fn-dsa (Thomas Pornin, The Unlicense), falcon-rust (Alan Szepieniec, MIT) and
//! Jali (MIT); see `NOTICE`.
// No unsafe code, except in the module `simd` (the `simd` feature on x86-64 and aarch64), which
// holds the SIMD kernels chosen at run time.
#![cfg_attr(
    not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))),
    forbid(unsafe_code)
)]
#![cfg_attr(
    all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")),
    deny(unsafe_code)
)]
#![warn(missing_docs)]

// Shared types.
mod ctf64;
mod ctgrind;
mod error;
mod keys;
mod params;
mod poly;
pub mod tables;
mod wipe;
// Arm's DIT around the computations on secrets (the feature `constant-time`).
mod dit;

// R_q, FFT, PRNG, sampler, expanded key, SampPre and Verify.
mod ffsamp;
mod fft;
mod prng;
mod ring;
mod sampler;
mod sign;
#[cfg(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64")))]
mod simd;

// TrapGen and the key encodings.
mod codec;
mod keygen;

pub use error::Error;
pub use ffsamp::ExpandedKey;
pub use keygen::{
    KeygenReject, KeygenStats, trapgen, trapgen_expanded, trapgen_from_fg, trapgen_with_stats,
};
pub use keys::{PublicKey, SecretKey};
pub use params::{BaseSampler, Params};
pub use poly::{Preimage, PreparedRqPoly, RqPoly};
pub use sign::{samp_pre, samp_pre_batch, verify};

/// Kernels on secrets for side-channel-toolkit's assembly checker (`examples/asmcheck_probes.rs`),
/// in a build with `--cfg ntru_trapdoor_asmcheck` only. Not part of the API.
#[cfg(ntru_trapdoor_asmcheck)]
#[doc(hidden)]
pub mod asmcheck {
    /// Keccak-f\[1600\], as the PRNG and SHAKE256 run it: with the feature `simd`, the kernel
    /// that the processor allows.
    pub fn keccak_f1600(state: &mut [u64; 25]) {
        crate::prng::keccak_f1600(state)
    }

    /// The sampler of `f` and `g` at `Params::FALCON_1024`, the table named as a static.
    pub fn sample_fg_falcon<P: crate::prng::Prng>(prng: &mut P, out: &mut [i16]) {
        crate::keygen::gauss::sample_fg_static(&crate::tables::FG_FALCON1024_128, prng, out)
    }

    /// The division by integer arithmetic of the feature `constant-time`.
    pub fn div(x: f64, y: f64) -> f64 {
        crate::ctf64::div(x, y)
    }

    /// The square root by integer arithmetic of the feature `constant-time`.
    pub fn sqrt(x: f64) -> f64 {
        crate::ctf64::sqrt(x)
    }

    /// The Keccak kernel of the feature `simd` for Apple's SHA3 instructions, one state.
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_vendor = "apple",
        target_feature = "sha3"
    ))]
    pub fn keccak_f1600_sha3(state: &mut [u64; 25]) {
        crate::simd::keccak_f1600_sha3(state)
    }

    /// The same kernel on two states, as `samp_pre_batch` runs it.
    #[cfg(all(
        feature = "simd",
        target_arch = "aarch64",
        target_vendor = "apple",
        target_feature = "sha3"
    ))]
    pub fn keccak_f1600_x2_sha3(states: &mut [[u64; 25]; 2]) {
        crate::simd::keccak_f1600_x2_sha3(states)
    }
}

/// Low-level building blocks for tests, benchmarks and the fn-dsa parity harness.
///
/// No stability promise; misuse (for example reusing a PRNG stream across calls) voids the
/// distribution guarantees of [`crate::samp_pre`].
pub mod hazmat {
    pub use crate::fft::{fft, ifft};
    pub use crate::keygen::{gram_schmidt_sq_norms, ntru_solve, sample_fg};
    pub use crate::prng::{Prng, Shake256Prng, shake256};
    pub use crate::sampler::{LeafSampler, SamplerZ};
    pub use crate::sign::{samp_pre_attempt, samp_pre_with};
}
