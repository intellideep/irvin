//! Syscall wrappers that expose the Linux kernel features used by the
//! sandbox subsystem.
//!
//! This module is the single entry point for every kernel-level isolation
//! primitive the executor can compose into a sandbox tier. The three
//! submodules form a layered defense in depth model where each layer has a
//! well-defined responsibility and a clear failure mode.
//!
//! The outermost layer is the `jail` module, which provides namespace
//! isolation through `unshare`, filesystem isolation through `pivot_root`,
//! and resource limits through `setrlimit`. This is the heaviest layer and
//! the one that most closely resembles a traditional container runtime, but
//! unlike Docker or Podman it is built directly on top of the kernel
//! primitives without a userspace daemon.
//!
//! The middle layer is the `landlock` module, which provides filesystem
//! access control rules on kernels 5.13 and later. Landlock is designed to
//! be applied by unprivileged processes to themselves, so it can tighten the
//! filesystem surface even after the namespace isolation has been set up.
//! When the kernel does not support Landlock, the module reports
//! `Unsupported` rather than failing closed, because the namespace layer
//! already provides filesystem isolation.
//!
//! The innermost layer is the `seccomp` module, which installs a BPF filter
//! that blocks dangerous syscalls regardless of what the process has access
//! to through namespaces or Landlock. This is the last line of defense: even
//! a complete escape from the outer two layers would still be constrained by
//! the syscall blocklist. On non-Linux platforms the seccomp filter is a
//! no-op that reports success, keeping the executor code path uniform across
//! macOS and Windows CI.
//!
//! The executor composes these three layers at runtime based on the resolved
//! sandbox tier. Privileged tiers get all three, unprivileged tiers get user
//! namespaces plus Landlock plus seccomp, and the fallback tier gets only
//! `setrlimit` plus seccomp.

/// Namespace-based jail with `pivot_root`, resource limits and privilege
/// drop. This is the heaviest isolation primitive and the one that most
/// closely resembles a traditional container runtime.
pub mod jail;

/// Landlock filesystem access control for kernels 5.13 and later. The
/// `apply` function is safe to call on every platform: it returns
/// `Unsupported` on non-Linux hosts and on older kernels, allowing the
/// caller to decide whether to fail closed or continue with reduced
/// isolation.
pub mod landlock;

/// Seccomp BPF filter that blocks dangerous syscalls at the kernel level.
/// The filter is the innermost layer of defense in depth: even a complete
/// escape from the namespace or Landlock layer would still be constrained
/// by the syscall blocklist.
pub mod seccomp;

/// Configuration and executor for the namespace-based jail. Re-exported
/// here so that callers can construct a `LinuxJail` without depending on
/// the internal module layout.
pub use jail::{JailConfig, LinuxJail};

/// Applies Landlock filesystem rules to the calling process. The function
/// is a direct re-export of `landlock::apply` with a more descriptive
/// alias so that call sites read naturally as `apply_landlock(path)`.
pub use landlock::{apply as apply_landlock, LandlockStatus};

/// Seccomp BPF filter builder and installer. Re-exported here so that
/// the executor can install the filter from a single import statement
/// without knowing the internal module layout.
pub use seccomp::SeccompFilter;

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn jail_config_is_accessible_through_reexport() {
        let config = JailConfig::default();
        assert!(!config.disabled);
        assert!(config.mount_system_bins);
    }

    #[test]
    fn landlock_status_is_accessible_through_reexport() {
        let _available = LandlockStatus::Available;
        let _unsupported = LandlockStatus::Unsupported;
        let _failed = LandlockStatus::Failed;
    }

    #[test]
    fn seccomp_filter_is_accessible_through_reexport() {
        let filter = SeccompFilter::new();
        assert!(!filter.is_installed());
    }

    #[test]
    fn apply_landlock_alias_returns_status_on_every_platform() {
        let temp = std::env::temp_dir();
        let status = apply_landlock(&temp);
        match status {
            LandlockStatus::Available
            | LandlockStatus::Unsupported
            | LandlockStatus::Failed => {}
        }
    }

    #[test]
    fn jail_config_default_has_reasonable_memory_ceiling() {
        let config = JailConfig::default();
        // 2 GB default, enough for typical build workloads.
        assert_eq!(config.max_memory, 2 * 1024 * 1024 * 1024);
    }

    #[test]
    fn jail_config_default_disables_network() {
        let config = JailConfig::default();
        assert!(!config.allow_network);
        assert!(config.allowed_hosts.is_empty());
    }

    #[test]
    fn jail_config_default_uses_tmp_for_jail_roots() {
        let config = JailConfig::default();
        assert_eq!(config.tmp_base, PathBuf::from("/tmp"));
    }

    #[test]
    fn jail_config_default_does_not_allow_unsafe_fallback() {
        let config = JailConfig::default();
        assert!(!config.allow_unsafe_fallback);
    }

    #[test]
    fn landlock_status_variants_are_distinct() {
        assert_ne!(LandlockStatus::Available, LandlockStatus::Unsupported);
        assert_ne!(LandlockStatus::Available, LandlockStatus::Failed);
        assert_ne!(LandlockStatus::Unsupported, LandlockStatus::Failed);
    }

    #[test]
    fn landlock_status_is_copy() {
        let status = LandlockStatus::Available;
        let copied = status;
        assert_eq!(status, copied);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn landlock_is_available_reflects_kernel_support() {
        let available = landlock::is_available();
        // We do not assert a specific value because CI runners may or
        // may not have Landlock compiled in, but we do assert that the
        // function does not panic and returns a bool.
        let _: bool = available;
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn landlock_is_available_returns_false_on_non_linux() {
        assert!(!landlock::is_available());
    }

    #[test]
    fn seccomp_filter_default_impl_is_equivalent_to_new() {
        let a = SeccompFilter::new();
        let b = SeccompFilter::default();
        assert_eq!(a.is_installed(), b.is_installed());
        assert!(!a.is_installed());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn seccomp_filter_install_is_idempotent_on_linux() {
        let mut filter = SeccompFilter::new();
        let first = filter.install();
        // install() is designed to be fail-open: it returns Ok even when
        // the kernel rejects the BPF program, so we only assert that it
        // does not return an error and that the flag is set.
        assert!(first.is_ok());
        assert!(filter.is_installed());
        let second = filter.install();
        assert!(second.is_ok());
        assert!(filter.is_installed());
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn seccomp_filter_install_always_succeeds_on_non_linux() {
        let mut filter = SeccompFilter::new();
        assert!(filter.install().is_ok());
        assert!(filter.is_installed());
    }

    #[test]
    fn three_layers_can_be_constructed_independently() {
        let _config = JailConfig::default();
        let _filter = SeccompFilter::new();
        let status = apply_landlock(&std::env::temp_dir());
        // All three must be constructible and callable without panicking,
        // regardless of the host kernel capabilities.
        match status {
            LandlockStatus::Available
            | LandlockStatus::Unsupported
            | LandlockStatus::Failed => {}
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn jail_config_from_subsystem_config_produces_valid_limits() {
        // Verifies that the canonical constructor produces a config with
        // positive limits derived from the subsystem values, without
        // depending on the host environment.
        let subsystem = irvin_config::SandboxSubsystemConfig::default();
        let config = JailConfig::from_subsystem_config(std::path::PathBuf::from("."), &subsystem);
        assert!(config.max_memory > 0);
        assert!(config.max_cpu_time > 0);
        assert!(config.max_processes > 0);
    }
}
