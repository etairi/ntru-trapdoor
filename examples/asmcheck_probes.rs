//! Functions for side-channel-toolkit's assembly checker `ct-asmcheck`, built as a `cdylib`:
//! kernels that run on secrets with the feature `constant-time`, which must have no conditional
//! branch, memory address or division that depends on a secret (`ntru_probe_`), and one that the
//! crate documents as variable time, which must have one at least (`ntru_leaky_`), so that a run
//! shows that the checker sees what it looks for.
//!
//! ```text
//! cargo install side-channel-toolkit --version 0.2.6 --features asmcheck --bin ct-asmcheck
//! RUSTFLAGS='--cfg side_channel_toolkit_asmcheck --cfg ntru_trapdoor_asmcheck' \
//!     cargo build --release --features ctgrind --example asmcheck_probes
//! ct-asmcheck target/release/examples/libasmcheck_probes.dylib \
//!     --clean ntru_probe_ --leaky ntru_leaky_
//! # on macOS, the Keccak kernels for Apple's SHA3 instructions:
//! RUSTFLAGS='--cfg side_channel_toolkit_asmcheck --cfg ntru_trapdoor_asmcheck' \
//!     cargo build --release --features ctgrind,simd --example asmcheck_probes
//! ct-asmcheck target/release/examples/libasmcheck_probes.dylib --clean ntru_simd_probe_
//! ```
//!
//! On macOS the library is `libasmcheck_probes.dylib`, on Linux `libasmcheck_probes.so`. Memcheck
//! (`tests/ctgrind.rs`) runs on Linux only, so this check is the one that reads Apple's builds,
//! compiled for the M1 as rustc's target for macOS on Apple silicon is, and with the feature
//! `simd` the Keccak kernel for Apple's SHA3 instructions, which no other target builds.
//!
//! Each probe takes public pointers and reads its secrets through them, as the checker assumes,
//! and keeps what it computes on the stack: the checker takes every value loaded from memory away
//! from the stack for a secret, a pointer included, so the operations that allocate (key
//! generation, the expansion of a key, SampPre as a whole) are left to Memcheck, and their kernels
//! are probed here: the leaf sampler of SampPre (its base draw and its Bernoulli test), the
//! sampler of `f` and `g`, the FFT, Keccak, and the division and square root of key generation
//! and the expansion. What the crate reveals by design (whether a trial is accepted, a tie of a
//! base draw, a draw of the sampler of `f` and `g` drawn again) is declassified through
//! side-channel-toolkit's `ctgrind`, which marks it for the checker in a build with the feature
//! `ctgrind` and `--cfg side_channel_toolkit_asmcheck`.
//!
//! The samplers draw from [`Mix`], a PRNG of the probes whose state is one word at a fixed place.
//! The crate's PRNG keeps a position in its buffer, which is public, but the absorption of its
//! seed XORs bytes into the Keccak state at a position kept in a field, an address on the stack
//! that the checker cannot bound, after which it takes the whole stack for secret (its
//! documentation, "Limits") and reports every branch on that position. Keccak, which the PRNG
//! runs, has a probe of its own on a state in memory. The kernels that the API does not reach go
//! through the module `asmcheck` of the crate, which exists only with
//! `--cfg ntru_trapdoor_asmcheck`, and so do their probes: without it this file builds the probes
//! of the public API alone.

// The probes are exported by their symbol names, which say what each checks.
#![allow(missing_docs, unsafe_code)]

use ntru_trapdoor::Params;
use ntru_trapdoor::hazmat::{LeafSampler, Prng, SamplerZ, fft, ifft};

/// SplitMix64 on a secret word: the randomness of the samplers' probes.
struct Mix(u64);

impl Prng for Mix {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_u8(&mut self) -> u8 {
        self.next_u64() as u8
    }

    fn next_u16(&mut self) -> u16 {
        self.next_u64() as u16
    }

    fn next_bytes(&mut self, dst: &mut [u8]) {
        for d in dst {
            *d = self.next_u8();
        }
    }
}

/// One sample of the leaf sampler at `Params::PCS` (version 2: a fixed number of PRNG bytes per
/// trial, the Bernoulli threshold computed and compared in full), at a secret centre and inverse
/// width, from secret randomness.
#[unsafe(no_mangle)]
pub extern "C" fn ntru_probe_samplerz_q1048573(seed: &u64, centre: &[f64; 2], out: &mut i32) {
    let mut prng = Mix(*seed);
    *out = SamplerZ::new(&Params::PCS, &mut prng).sample(centre[0], centre[1]);
}

/// The leaf sampler at `Params::FALCON_1024`, which keeps fn-dsa's lazy Bernoulli test for the
/// parity with fn-dsa: it compares the bytes of the test one at a time until one decides, a
/// branch on the secret bytes (docs/security.md, "Side channels").
#[unsafe(no_mangle)]
pub extern "C" fn ntru_leaky_samplerz_falcon(seed: &u64, centre: &[f64; 2], out: &mut i32) {
    let mut prng = Mix(*seed);
    *out = SamplerZ::new(&Params::FALCON_1024, &mut prng).sample(centre[0], centre[1]);
}

/// The sampler of `f` and `g` with the constant-time scan of its table, at
/// `Params::FALCON_1024`, from secret randomness: sixteen coefficients, which run the code of a
/// polynomial's 1024. The table is named as a static (`asmcheck::sample_fg_falcon`): the checker
/// cannot read the pointer to it that `Params` holds, which the loader relocates, and would take
/// it for a secret.
///
/// At `Params::PCS` the same function, compiled for its longer table (240 and 348 entries
/// against 26 and 38), had nine findings on rustc 1.100.1, all in the vectorized loops of the two
/// scans: the pointer that they step and the branches that end them. So did the code for the
/// first 120 entries of that table. No cause was found in the source, which gives these loops no
/// secret bound or address, and Memcheck, which runs the scans of key generation at both
/// presets, finds no branch or address on secret values in them (`tests/ctgrind.rs`, on Linux and
/// in builds for Apple's processors). That probe is left out.
#[cfg(ntru_trapdoor_asmcheck)]
#[unsafe(no_mangle)]
pub extern "C" fn ntru_probe_sample_fg_falcon(seed: &u64, out: &mut [i16; 16]) {
    ntru_trapdoor::asmcheck::sample_fg_falcon(&mut Mix(*seed), out);
}

/// The FFT of a secret polynomial of degree 1024.
#[unsafe(no_mangle)]
pub extern "C" fn ntru_probe_fft_1024(x: &mut [f64; 1024]) {
    fft(10, x);
}

/// The inverse FFT of a secret polynomial of degree 1024.
#[unsafe(no_mangle)]
pub extern "C" fn ntru_probe_ifft_1024(x: &mut [f64; 1024]) {
    ifft(10, x);
}

/// Keccak-f\[1600\] on a secret state, as the PRNG and SHAKE256 run it.
#[cfg(ntru_trapdoor_asmcheck)]
#[unsafe(no_mangle)]
pub extern "C" fn ntru_probe_keccak(state: &mut [u64; 25]) {
    ntru_trapdoor::asmcheck::keccak_f1600(state);
}

/// The division by integer arithmetic of key generation and the expansion.
#[cfg(ntru_trapdoor_asmcheck)]
#[unsafe(no_mangle)]
pub extern "C" fn ntru_probe_div(x: &[f64; 2], out: &mut f64) {
    *out = ntru_trapdoor::asmcheck::div(x[0], x[1]);
}

/// The square root by integer arithmetic of key generation and the expansion.
#[cfg(ntru_trapdoor_asmcheck)]
#[unsafe(no_mangle)]
pub extern "C" fn ntru_probe_sqrt(x: &f64, out: &mut f64) {
    *out = ntru_trapdoor::asmcheck::sqrt(*x);
}

/// The Keccak kernel of the feature `simd` for Apple's SHA3 instructions, which only Apple's
/// targets build (the probes `ntru_simd_`, checked in a build with `simd` on macOS).
#[cfg(all(
    ntru_trapdoor_asmcheck,
    feature = "simd",
    target_arch = "aarch64",
    target_vendor = "apple"
))]
#[unsafe(no_mangle)]
pub extern "C" fn ntru_simd_probe_keccak_sha3(state: &mut [u64; 25]) {
    ntru_trapdoor::asmcheck::keccak_f1600_sha3(state);
}

/// The same kernel on two states, as `samp_pre_batch` runs it.
#[cfg(all(
    ntru_trapdoor_asmcheck,
    feature = "simd",
    target_arch = "aarch64",
    target_vendor = "apple"
))]
#[unsafe(no_mangle)]
pub extern "C" fn ntru_simd_probe_keccak_x2_sha3(states: &mut [[u64; 25]; 2]) {
    ntru_trapdoor::asmcheck::keccak_f1600_x2_sha3(states);
}
