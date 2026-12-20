//! The wiping of secrets that happens by itself (the feature `zeroize`).
//!
//! The drops of the secret types and the scratch buffers of an operation wipe through these
//! helpers, which do nothing without the feature. Explicit calls of [`Zeroize::zeroize`] and the
//! [`zeroize::Zeroizing`] values that the API returns wipe either way.

use core::ops::{Deref, DerefMut};

use zeroize::{DefaultIsZeroes, Zeroize};

/// Whether secrets are wiped by themselves: on drop and after an operation (the feature
/// `zeroize`).
pub(crate) const ENABLED: bool = cfg!(feature = "zeroize");

/// Wipes `s` (one volatile pass), with the feature.
#[inline]
pub(crate) fn slice<Z: DefaultIsZeroes>(s: &mut [Z]) {
    if ENABLED {
        s.zeroize();
    }
}

/// Wipes the elements and the spare capacity of `v` and empties it ([`crate::poly::wipe_vec`]),
/// with the feature.
#[inline]
pub(crate) fn vec<Z: DefaultIsZeroes>(v: &mut Vec<Z>) {
    if ENABLED {
        crate::poly::wipe_vec(v);
    }
}

/// Drops the elements of `v` in place, which wipes those that wipe on drop, then zeroes its
/// whole buffer, with the feature: for a vector of values that own buffers of their own (their
/// pointers, lengths and the fields that they do not wipe), or whose elements were copied out.
/// Without the feature it only empties `v`.
#[inline]
pub(crate) fn drop_all<T>(v: &mut Vec<T>) {
    v.clear();
    if ENABLED {
        v.spare_capacity_mut().zeroize();
    }
}

/// A value wiped on drop by its own `Zeroize`, with the feature: [`zeroize::Zeroizing`] for the
/// temporaries of an operation.
pub(crate) struct Secret<T: Zeroize>(T);

impl<T: Zeroize> Secret<T> {
    /// Wraps `value`.
    #[inline]
    pub(crate) fn new(value: T) -> Self {
        Self(value)
    }
}

impl<T: Zeroize> Deref for Secret<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T: Zeroize> DerefMut for Secret<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

impl<T: Zeroize> Drop for Secret<T> {
    #[inline]
    fn drop(&mut self) {
        if ENABLED {
            self.0.zeroize();
        }
    }
}

impl<T: Zeroize> core::fmt::Debug for Secret<T> {
    /// Nothing of the value.
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Secret(..)")
    }
}
