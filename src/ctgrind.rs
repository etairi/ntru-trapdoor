//! Declassification for Memcheck's constant-time check (feature `ctgrind`).
//!
//! The check (`tests/ctgrind.rs`, run under Valgrind) marks the seed of key generation, the bytes
//! of a secret key and the seeds of SampPre as undefined, so that Memcheck reports every branch
//! and every memory address that depends on them. The values below are revealed by design, and
//! the code marks them defined where it computes them, so that a report is a finding: whether a
//! candidate pair is rejected (its replacement is drawn independently), whether NTRUSolve
//! succeeds, whether a draw or a trial is repeated (the same), whether an attempt of SampPre is
//! dropped, whether an element is a unit, whether a key decodes and fits, and whether its leaves
//! are in range, the preimages that SampPre returns and the public keys. Without the feature
//! these are the identity and compile to nothing.

/// `b`, marked public.
#[inline(always)]
pub(crate) fn public_bool(b: bool) -> bool {
    #[cfg(feature = "ctgrind")]
    {
        side_channel_toolkit::ctgrind::declassify(b)
    }
    #[cfg(not(feature = "ctgrind"))]
    {
        b
    }
}

/// Marks the values of `x` public: an output that is public by design (a preimage, a public key).
#[inline(always)]
#[allow(unused_variables)]
pub(crate) fn public_slice<T: Plain>(x: &mut [T]) {
    #[cfg(feature = "ctgrind")]
    side_channel_toolkit::ctgrind::public(x);
}

/// The element types of [`public_slice`]: side-channel-toolkit's `Plain`, and every type without
/// the feature.
#[cfg(feature = "ctgrind")]
pub(crate) use side_channel_toolkit::ctgrind::Plain;

/// The element types of [`public_slice`]: side-channel-toolkit's `Plain`, and every type without
/// the feature.
#[cfg(not(feature = "ctgrind"))]
pub(crate) trait Plain {}
#[cfg(not(feature = "ctgrind"))]
impl<T> Plain for T {}
