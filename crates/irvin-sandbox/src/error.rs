//! Error types for the sandbox subsystem.
//!
//! Every fallible operation in this crate surfaces failures through the
//! `SandboxError` enum and the companion `SandboxResult` alias. The variants
//! are grouped by the subsystem that originated them so that callers can match
//! on coarse categories rather than on fragile string patterns. Errors that
//! originate from the Linux kernel, the seccomp filter, the filesystem
//! isolation layer, the network stack or the child process itself each have a
//! dedicated variant, and the standard library `io::Error` converts into
//! `IoError` transparently so that question mark propagation stays ergonomic.
//!
//! The module also exposes a small set of introspection helpers that let the
//! SDK and CLI layers decide whether an error should be retried, which exit
//! code to surface to the user and whether the failure has security
//! implications worth logging at a higher severity.

use thiserror::Error;

/// Errors that can occur during sandbox operations.
///
/// Each variant carries a free form description that preserves the underlying
/// cause without leaking implementation details to the caller. Variants that
/// wrap a `std::io::Error` also expose it through `std::error::Error::source`
/// so that chained error reporters can render the full causal graph.
#[derive(Error, Debug)]
pub enum SandboxError {
    /// The host kernel is missing a namespace, cgroup or capability that the
    /// requested tier of isolation requires. This is not retryable and usually
    /// means the operator needs to enable user namespaces or grant
    /// `CAP_SYS_ADMIN` to the process.
    #[error("Kernel missing required feature: {0}")]
    KernelMissingFeature(String),
    /// A resource limit enforced by `setrlimit` was exceeded, such as the
    /// memory cap, the CPU time budget, the file descriptor count or the
    /// process count ceiling. The sandboxed command is killed cleanly when
    /// this happens.
    #[error("Resource limit exceeded: {0}")]
    ResourceExhausted(String),
    /// The sandboxed command did not finish within the configured timeout.
    /// The inner value is the timeout in seconds that was applied. The child
    /// process and any of its descendants are killed before this error is
    /// returned.
    #[error("Sandbox execution timed out after {0}s")]
    Timeout(u64),
    /// The requested operation was denied by the seccomp filter, the
    /// landlock rules or the pivot root jail. This always indicates that the
    /// command attempted something outside the policy and is treated as a
    /// security relevant event.
    #[error("Permission denied: {0}")]
    PermissionDenied(String),
    /// A syscall that the seccomp filter explicitly blocks was invoked by the
    /// sandboxed process. The description names the syscall when available.
    #[error("Blocked syscall attempted: {0}")]
    BlockedSyscall(String),
    /// A filesystem operation failed while preparing the jail, mounting the
    /// bind mounts or pivoting the root. Common causes are missing source
    /// directories, read only mounts and insufficient privileges.
    #[error("Filesystem error: {0}")]
    FilesystemError(String),
    /// The parent process failed to spawn, wait on or signal the sandboxed
    /// child. This covers tokio process errors, waitpid failures and similar
    /// issues that happen on the orchestrator side.
    #[error("Process execution failed: {0}")]
    ProcessError(String),
    /// The child process reported a failure that does not fit the other
    /// variants, such as a panic after the seccomp filter was installed or a
    /// non zero exit that is not attributable to a blocked syscall.
    #[error("Child process error: {0}")]
    ChildError(String),
    /// The current operating system does not implement the requested sandbox
    /// tier. Linux provides full isolation, macOS and Windows fall back to a
    /// reduced tier or refuse entirely depending on configuration.
    #[error("Sandbox not supported on this OS: {0}")]
    UnsupportedOS(String),
    /// No POSIX shell could be located inside the jail after the bind mounts
    /// were set up. The sandbox cannot execute arbitrary commands without one.
    #[error("Shell not found in jail: {0}")]
    ShellNotFound(String),
    /// Installing or enforcing the seccomp BPF program failed. This is almost
    /// always caused by a kernel that does not support `PR_SET_SECCOMP` in
    /// filter mode or by a missing `PR_SET_NO_NEW_PRIVS` call.
    #[error("Seccomp filter error: {0}")]
    SeccompError(String),
    /// Catch all for failures that do not map to a more specific variant.
    #[error("Internal sandbox error: {0}")]
    Internal(String),
    /// A standard I/O error bubbled up from filesystem, process or pipe
    /// operations. The wrapped `io::Error` is accessible through
    /// `Error::source`.
    #[error("I/O error: {0}")]
    IoError(#[from] std::io::Error),
    /// Network configuration failed while setting up iptables rules,
    /// resolving allowlisted hosts or binding a network namespace.
    #[error("Network configuration error: {0}")]
    NetworkConfig(String),
    /// DNS resolution for a network allowlist entry failed. The sandbox
    /// refuses to fall back to permissive rules in this case.
    #[error("DNS resolution failed: {0}")]
    DnsResolution(String),
}

impl SandboxError {
    /// Returns true when the failure is transient and the caller may obtain a
    /// different outcome by retrying. Resource exhaustion, timeouts, DNS
    /// resolution failures and generic I/O errors are considered retryable.
    /// Everything else points to a configuration or policy problem that a
    /// retry will not fix.
    #[must_use]
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            Self::ResourceExhausted(_)
                | Self::Timeout(_)
                | Self::IoError(_)
                | Self::DnsResolution(_)
        )
    }

    /// Returns true when the failure has security implications and should be
    /// logged at a higher severity or surfaced to an audit trail. Permission
    /// denials, blocked syscalls and seccomp errors always qualify.
    #[must_use]
    pub fn is_security_related(&self) -> bool {
        matches!(
            self,
            Self::PermissionDenied(_) | Self::BlockedSyscall(_) | Self::SeccompError(_)
        )
    }

    /// Returns a stable category label suitable for metric labels, log fields
    /// and structured telemetry. The labels match the names used by the
    /// telemetry crate so that dashboards can group sandbox failures without
    /// relying on display strings.
    #[must_use]
    pub fn category(&self) -> &'static str {
        match self {
            Self::KernelMissingFeature(_) => "kernel",
            Self::ResourceExhausted(_) => "resource",
            Self::Timeout(_) => "timeout",
            Self::PermissionDenied(_) => "permission",
            Self::BlockedSyscall(_) => "syscall",
            Self::FilesystemError(_) => "filesystem",
            Self::ProcessError(_) => "process",
            Self::ChildError(_) => "child",
            Self::UnsupportedOS(_) => "platform",
            Self::ShellNotFound(_) => "shell",
            Self::SeccompError(_) => "seccomp",
            Self::Internal(_) => "internal",
            Self::IoError(_) => "io",
            Self::NetworkConfig(_) => "network",
            Self::DnsResolution(_) => "dns",
        }
    }

    /// Suggests an exit code for CLI consumers. Security related failures map
    /// to 77 (`EX_NOPERM`), timeouts to 124 (the convention used by GNU
    /// `timeout`), missing features to 69 (`EX_UNAVAILABLE`) and everything
    /// else to 1.
    #[must_use]
    pub fn exit_code_hint(&self) -> i32 {
        match self {
            Self::Timeout(_) => 124,
            Self::PermissionDenied(_) | Self::BlockedSyscall(_) => 77,
            Self::KernelMissingFeature(_) | Self::UnsupportedOS(_) | Self::ShellNotFound(_) => 69,
            Self::NetworkConfig(_) | Self::DnsResolution(_) => 68,
            _ => 1,
        }
    }
}

/// Convenience alias used throughout the crate for fallible sandbox
/// operations. Prefer this over `Result<T, SandboxError>` in public APIs so
/// that the error type stays consistent if the underlying enum is ever
/// restructured.
pub type SandboxResult<T> = Result<T, SandboxError>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Error as IoError, ErrorKind};

    #[test]
    fn kernel_missing_feature_display_includes_description() {
        let err = SandboxError::KernelMissingFeature("user namespaces disabled".into());
        assert_eq!(
            err.to_string(),
            "Kernel missing required feature: user namespaces disabled"
        );
    }

    #[test]
    fn resource_exhausted_display_includes_limit_name() {
        let err = SandboxError::ResourceExhausted("memory cap of 512MB".into());
        assert_eq!(
            err.to_string(),
            "Resource limit exceeded: memory cap of 512MB"
        );
    }

    #[test]
    fn timeout_display_includes_seconds() {
        let err = SandboxError::Timeout(30);
        assert_eq!(err.to_string(), "Sandbox execution timed out after 30s");
    }

    #[test]
    fn permission_denied_display_includes_reason() {
        let err = SandboxError::PermissionDenied("write outside workspace".into());
        assert_eq!(err.to_string(), "Permission denied: write outside workspace");
    }

    #[test]
    fn blocked_syscall_display_includes_syscall_name() {
        let err = SandboxError::BlockedSyscall("mount".into());
        assert_eq!(err.to_string(), "Blocked syscall attempted: mount");
    }

    #[test]
    fn filesystem_error_display_includes_path() {
        let err = SandboxError::FilesystemError("/proc not mounted".into());
        assert_eq!(err.to_string(), "Filesystem error: /proc not mounted");
    }

    #[test]
    fn process_error_display_includes_message() {
        let err = SandboxError::ProcessError("spawn failed".into());
        assert_eq!(err.to_string(), "Process execution failed: spawn failed");
    }

    #[test]
    fn child_error_display_includes_message() {
        let err = SandboxError::ChildError("panic after seccomp".into());
        assert_eq!(
            err.to_string(),
            "Child process error: panic after seccomp"
        );
    }

    #[test]
    fn unsupported_os_display_includes_platform() {
        let err = SandboxError::UnsupportedOS("plan9".into());
        assert_eq!(err.to_string(), "Sandbox not supported on this OS: plan9");
    }

    #[test]
    fn shell_not_found_display_includes_hint() {
        let err = SandboxError::ShellNotFound("/bin/sh missing from jail".into());
        assert_eq!(
            err.to_string(),
            "Shell not found in jail: /bin/sh missing from jail"
        );
    }

    #[test]
    fn seccomp_error_display_includes_cause() {
        let err = SandboxError::SeccompError("PR_SET_SECCOMP failed".into());
        assert_eq!(
            err.to_string(),
            "Seccomp filter error: PR_SET_SECCOMP failed"
        );
    }

    #[test]
    fn internal_display_includes_message() {
        let err = SandboxError::Internal("unexpected state".into());
        assert_eq!(err.to_string(), "Internal sandbox error: unexpected state");
    }

    #[test]
    fn network_config_display_includes_message() {
        let err = SandboxError::NetworkConfig("iptables not available".into());
        assert_eq!(
            err.to_string(),
            "Network configuration error: iptables not available"
        );
    }

    #[test]
    fn dns_resolution_display_includes_host() {
        let err = SandboxError::DnsResolution("registry.example.com".into());
        assert_eq!(
            err.to_string(),
            "DNS resolution failed: registry.example.com"
        );
    }

    #[test]
    fn io_error_converts_from_std_io_error() {
        let io = IoError::new(ErrorKind::NotFound, "file gone");
        let err: SandboxError = io.into();
        match err {
            SandboxError::IoError(inner) => {
                assert_eq!(inner.kind(), ErrorKind::NotFound);
                assert_eq!(inner.to_string(), "file gone");
            }
            other => panic!("expected IoError, got {:?}", other),
        }
    }

    #[test]
    fn io_error_display_wraps_inner_message() {
        let io = IoError::new(ErrorKind::PermissionDenied, "read only filesystem");
        let err = SandboxError::IoError(io);
        assert_eq!(err.to_string(), "I/O error: read only filesystem");
    }

    #[test]
    fn io_error_exposes_source_through_std_error() {
        use std::error::Error as StdError;
        let io = IoError::new(ErrorKind::Other, "boom");
        let err = SandboxError::IoError(io);
        let source = err.source().expect("IoError must expose a source");
        assert_eq!(source.to_string(), "boom");
    }

    #[test]
    fn non_io_variants_have_no_source() {
        use std::error::Error as StdError;
        let err = SandboxError::Timeout(10);
        assert!(err.source().is_none());
    }

    #[test]
    fn debug_format_includes_variant_and_payload() {
        let err = SandboxError::Timeout(42);
        let debug = format!("{:?}", err);
        assert!(debug.contains("Timeout"));
        assert!(debug.contains("42"));
    }

    #[test]
    fn is_retryable_flags_transient_failures() {
        assert!(SandboxError::ResourceExhausted("memory".into()).is_retryable());
        assert!(SandboxError::Timeout(5).is_retryable());
        assert!(SandboxError::IoError(IoError::new(ErrorKind::Interrupted, "x")).is_retryable());
        assert!(SandboxError::DnsResolution("host".into()).is_retryable());
    }

    #[test]
    fn is_retryable_rejects_permanent_failures() {
        assert!(!SandboxError::KernelMissingFeature("x".into()).is_retryable());
        assert!(!SandboxError::PermissionDenied("x".into()).is_retryable());
        assert!(!SandboxError::BlockedSyscall("x".into()).is_retryable());
        assert!(!SandboxError::UnsupportedOS("x".into()).is_retryable());
        assert!(!SandboxError::Internal("x".into()).is_retryable());
    }

    #[test]
    fn is_security_related_flags_policy_violations() {
        assert!(SandboxError::PermissionDenied("x".into()).is_security_related());
        assert!(SandboxError::BlockedSyscall("x".into()).is_security_related());
        assert!(SandboxError::SeccompError("x".into()).is_security_related());
    }

    #[test]
    fn is_security_related_rejects_operational_errors() {
        assert!(!SandboxError::Timeout(1).is_security_related());
        assert!(!SandboxError::IoError(IoError::new(ErrorKind::Other, "x")).is_security_related());
        assert!(!SandboxError::ProcessError("x".into()).is_security_related());
        assert!(!SandboxError::DnsResolution("x".into()).is_security_related());
    }

    #[test]
    fn category_returns_stable_label_for_every_variant() {
        let cases: Vec<(SandboxError, &'static str)> = vec![
            (SandboxError::KernelMissingFeature("x".into()), "kernel"),
            (SandboxError::ResourceExhausted("x".into()), "resource"),
            (SandboxError::Timeout(1), "timeout"),
            (SandboxError::PermissionDenied("x".into()), "permission"),
            (SandboxError::BlockedSyscall("x".into()), "syscall"),
            (SandboxError::FilesystemError("x".into()), "filesystem"),
            (SandboxError::ProcessError("x".into()), "process"),
            (SandboxError::ChildError("x".into()), "child"),
            (SandboxError::UnsupportedOS("x".into()), "platform"),
            (SandboxError::ShellNotFound("x".into()), "shell"),
            (SandboxError::SeccompError("x".into()), "seccomp"),
            (SandboxError::Internal("x".into()), "internal"),
            (
                SandboxError::IoError(IoError::new(ErrorKind::Other, "x")),
                "io",
            ),
            (SandboxError::NetworkConfig("x".into()), "network"),
            (SandboxError::DnsResolution("x".into()), "dns"),
        ];
        for (err, expected) in cases {
            assert_eq!(err.category(), expected, "mismatch for {:?}", err);
        }
    }

    #[test]
    fn exit_code_hint_maps_timeout_to_124() {
        assert_eq!(SandboxError::Timeout(5).exit_code_hint(), 124);
    }

    #[test]
    fn exit_code_hint_maps_security_failures_to_77() {
        assert_eq!(SandboxError::PermissionDenied("x".into()).exit_code_hint(), 77);
        assert_eq!(SandboxError::BlockedSyscall("x".into()).exit_code_hint(), 77);
    }

    #[test]
    fn exit_code_hint_maps_missing_feature_to_69() {
        assert_eq!(
            SandboxError::KernelMissingFeature("x".into()).exit_code_hint(),
            69
        );
        assert_eq!(SandboxError::UnsupportedOS("x".into()).exit_code_hint(), 69);
        assert_eq!(SandboxError::ShellNotFound("x".into()).exit_code_hint(), 69);
    }

    #[test]
    fn exit_code_hint_maps_network_errors_to_68() {
        assert_eq!(SandboxError::NetworkConfig("x".into()).exit_code_hint(), 68);
        assert_eq!(SandboxError::DnsResolution("x".into()).exit_code_hint(), 68);
    }

    #[test]
    fn exit_code_hint_defaults_to_one_for_generic_failures() {
        assert_eq!(SandboxError::Internal("x".into()).exit_code_hint(), 1);
        assert_eq!(SandboxError::ProcessError("x".into()).exit_code_hint(), 1);
        assert_eq!(SandboxError::ChildError("x".into()).exit_code_hint(), 1);
        assert_eq!(SandboxError::FilesystemError("x".into()).exit_code_hint(), 1);
        assert_eq!(SandboxError::ResourceExhausted("x".into()).exit_code_hint(), 1);
        assert_eq!(SandboxError::SeccompError("x".into()).exit_code_hint(), 1);
        assert_eq!(
            SandboxError::IoError(IoError::new(ErrorKind::Other, "x")).exit_code_hint(),
            1
        );
    }

    #[test]
    fn sandbox_result_ok_carries_value() {
        let result: SandboxResult<u32> = Ok(42);
        assert_eq!(result.unwrap(), 42);
    }

    #[test]
    fn sandbox_result_err_carries_variant() {
        let result: SandboxResult<()> = Err(SandboxError::Timeout(7));
        let err = result.unwrap_err();
        assert_eq!(err.category(), "timeout");
        assert!(matches!(err, SandboxError::Timeout(7)));
    }

    #[test]
    fn question_mark_propagates_io_errors_as_io_variant() {
        fn inner() -> SandboxResult<()> {
            let io = IoError::new(ErrorKind::BrokenPipe, "pipe closed");
            Err(io)?;
            #[allow(unreachable_code)]
            Ok(())
        }
        let result = inner();
        assert!(matches!(result, Err(SandboxError::IoError(_))));
    }

    #[test]
    fn all_variants_round_trip_through_display_and_back() {
        let variants: Vec<SandboxError> = vec![
            SandboxError::KernelMissingFeature("a".into()),
            SandboxError::ResourceExhausted("b".into()),
            SandboxError::Timeout(3),
            SandboxError::PermissionDenied("d".into()),
            SandboxError::BlockedSyscall("e".into()),
            SandboxError::FilesystemError("f".into()),
            SandboxError::ProcessError("g".into()),
            SandboxError::ChildError("h".into()),
            SandboxError::UnsupportedOS("i".into()),
            SandboxError::ShellNotFound("j".into()),
            SandboxError::SeccompError("k".into()),
            SandboxError::Internal("l".into()),
            SandboxError::NetworkConfig("m".into()),
            SandboxError::DnsResolution("n".into()),
        ];
        for err in variants {
            let message = err.to_string();
            assert!(!message.is_empty(), "empty display for {:?}", err);
            assert!(
                message.len() < 1024,
                "display too long for {:?}: {} bytes",
                err,
                message.len()
            );
        }
    }
}
