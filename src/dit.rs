//! Arm's data-independent timing (DIT) around the computations on secrets, with the feature
//! `constant-time`.

/// DIT while it lives, with the feature `constant-time`: a guard of side-channel-toolkit, which
/// sets DIT where the processor has it, follows it with a speculation barrier, and restores the
/// previous value when dropped. The architecture promises that the time of the arithmetic, the
/// conditional selects and the loads and stores does not depend on their data only while DIT is
/// set. DIT belongs to a thread, so each group of `samp_pre_batch` makes its own on the thread
/// that runs it. Without the feature it holds nothing.
#[must_use = "DIT is set only while the scope lives"]
pub(crate) struct DitScope {
    #[cfg(feature = "constant-time")]
    _guard: side_channel_toolkit::dit::DitGuard,
}

/// A [`DitScope`] to the end of the caller's scope.
#[inline]
pub(crate) fn dit() -> DitScope {
    DitScope {
        #[cfg(feature = "constant-time")]
        _guard: side_channel_toolkit::dit::DitGuard::new(),
    }
}

#[cfg(all(test, feature = "constant-time"))]
mod tests {
    use super::*;

    /// A scope sets DIT where the processor has it, and the value before it comes back after it.
    #[test]
    fn dit_scopes_set_and_restore_dit() {
        use side_channel_toolkit::dit::{is_enabled, is_supported};
        let before = is_enabled();
        {
            let _dit = dit();
            assert_eq!(is_enabled(), before || is_supported());
        }
        assert_eq!(is_enabled(), before);
    }
}
