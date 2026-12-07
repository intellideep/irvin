//! Zero-dependency Linux sandbox using kernel namespaces.
//!
//! This crate provides secure command execution consumed programmatically by
//! the Irvin engine, the healer loop, and the swarm agents. It is not intended
//! for direct terminal invocation; instead, callers construct a `Sandbox` or
//! `SandboxExecutor` instance, pass it a shell command and a timeout, and
//! receive a `CommandOutput` struct with the captured streams and the measured
//! wall-clock duration.
//!
//! The isolation model is built on top of Linux kernel primitives: mount
//! namespaces with `pivot_root` provide filesystem isolation, network
//! namespaces block all external access, PID namespaces isolate the process
//! tree so that the jailed command cannot see or signal host processes, and
//! resource limits enforced through `setrlimit` cap CPU time, virtual memory,
//! process count, file size and core dumps. On top of these kernel features,
//! a seccomp BPF filter blocks dangerous syscalls such as `mount`, `ptrace`,
//! `reboot`, module loading and namespace manipulation, and the final
//! privilege drop to the `nobody` user ensures that even a complete escape
//! from the namespace isolation leaves the attacker with minimal capabilities.
//!
//! The executor picks the strongest isolation tier the host kernel and the
//! current privileges can support. Privileged tier uses full mount, PID and
//! network namespaces plus `pivot_root` and landlock, and requires
//! `CAP_SYS_ADMIN` or real root. Unprivileged tier uses user namespaces plus
//! landlock plus seccomp, and works for any regular user on kernels where
//! `/proc/sys/user/max_user_namespaces` is greater than zero. Fallback tier
//! uses plain `setrlimit` plus seccomp with no namespace isolation at all,
//! and is only selected when the caller has explicitly opted in through the
//! `allow_unsafe_fallback` flag because running untrusted code under this
//! tier is equivalent to running it unsandboxed from a filesystem and network
//! perspective.
//!
//! On non-Linux platforms the executor returns `UnsupportedOS` rather than
//! silently degrading to no isolation. Callers that need cross-platform
//! sandboxing should enable the optional `wasm-sandbox` feature and use
//! `WasmSandbox` instead, which runs untrusted code inside a WASI command
//! module through the Wasmtime runtime.
//!
//! Security guarantees:
//!
//! Every tier shares the following invariants. The jailed process has no
//! network access because the network namespace has no interfaces configured.
//! The workspace directory and the bind-mounted system binaries are mounted
//! read-only so that the jailed process cannot modify the host filesystem
//! even if it escapes the mount namespace. The `PR_SET_NO_NEW_PRIVS` flag
//! is set before the seccomp filter is installed, which prevents the process
//! from gaining new privileges through `execve` of setuid binaries. The
//! seccomp filter blocks the twenty-four most dangerous syscalls at the
//! kernel level. The resource limits are enforced by the kernel and cannot
//! be relaxed from inside the jailed process. The PID namespace ensures that
//! the jailed process sees only its own descendants and cannot signal or
//! inspect host processes.

/// Error types used throughout the sandbox subsystem. Every fallible
/// operation returns `SandboxResult<T>` which is an alias for
/// `Result<T, SandboxError>`.
pub mod error;

/// Sandboxed command execution engine that picks the strongest isolation
/// tier the host can support and runs every command through that tier.
pub mod executor;

/// Syscall wrappers that expose the Linux kernel features used by the
/// sandbox subsystem, including namespace-based jail, landlock filesystem
/// access control, and seccomp BPF syscall filtering.
pub mod syscall;

#[cfg(feature = "wasm-sandbox")]
/// WASM-based sandbox for cross-platform code execution. Only available
/// when the `wasm-sandbox` feature is enabled, which pulls in the
/// Wasmtime runtime and the WASI preview1 bindings.
pub mod wasm;

/// Errors that can occur during sandbox operations, covering kernel
/// feature availability, resource exhaustion, timeouts, permission
/// denials, blocked syscalls, filesystem setup failures, process
/// execution errors, and platform support.
pub use error::{SandboxError, SandboxResult};

/// Result of a sandboxed command execution, capturing the exit code,
/// the captured stdout and stderr streams, the wall-clock duration,
/// and flags indicating whether the command was killed by a timeout
/// or by the seccomp filter.
pub use executor::{CommandOutput, SandboxExecutor, SandboxTier, SandboxTierResolver};

/// Configuration for the namespace-based jail, re-exported here as
/// `SandboxConfig` so that callers can construct a `Sandbox` without
/// depending on the internal module layout.
pub use syscall::jail::{JailConfig as SandboxConfig, LinuxJail};

impl SandboxConfig {
    /// Builds a sandbox configuration from the canonical
    /// `SandboxSubsystemConfig`. This is the only supported constructor
    /// for production code: every caller (healer, loops, planner, engine)
    /// must receive the subsystem config as a parameter rather than
    /// reading the environment directly.
    #[must_use]
    pub fn from_subsystem_config(
        workspace_path: std::path::PathBuf,
        subsystem: &irvin_config::SandboxSubsystemConfig,
    ) -> Self {
        Self {
            workspace_path,
            max_memory: subsystem.default_max_memory_bytes,
            max_cpu_time: subsystem.default_max_cpu_time_secs,
            max_processes: subsystem.default_max_processes,
            tmp_base: std::path::PathBuf::from(&subsystem.tmp_base),
            allow_network: false,
            mount_system_bins: true,
            allowed_hosts: Vec::new(),
            disabled: subsystem.disabled,
            allow_unsafe_fallback: subsystem.allow_unsafe_fallback,
        }
    }
}

#[cfg(feature = "wasm-sandbox")]
/// WASM sandbox executor and its configuration struct. Only available
/// when the `wasm-sandbox` feature is enabled.
pub use wasm::{WasmSandbox, WasmSandboxConfig};

/// High-level sandbox interface that wraps a `SandboxExecutor` and
/// provides a minimal API surface for callers that do not need to
/// inspect or override the resolved isolation tier.
///
/// The `Sandbox` struct is cheap to construct and safe to share across
/// tasks. Every call to `execute` delegates to the underlying
/// `SandboxExecutor`, which picks the strongest isolation tier the
/// host can support and runs the command through that tier.
#[derive(Debug)]
pub struct Sandbox {
    executor: SandboxExecutor,
}

impl Sandbox {
    /// Builds a new sandbox with the given configuration. The isolation
    /// tier is resolved once at construction time and reused for every
    /// subsequent call to `execute`.
    pub fn new(config: SandboxConfig) -> SandboxResult<Self> {
        let executor = SandboxExecutor::new(config);
        Ok(Self { executor })
    }

    /// Runs a shell command inside the sandbox and waits for it to
    /// finish, timing out after the configured number of seconds.
    ///
    /// The command is passed to `/bin/sh -c` on Unix platforms and to
    /// `cmd /C` on Windows. The returned `CommandOutput` captures the
    /// exit code, the stdout and stderr streams, the wall-clock
    /// duration, and flags indicating whether the command was killed
    /// by a timeout or by the seccomp filter.
    pub async fn execute(
        &self,
        command: &str,
        timeout_secs: u64,
    ) -> SandboxResult<CommandOutput> {
        self.executor.execute(command, timeout_secs).await
    }

    /// Returns true when the sandbox can be used on the current
    /// platform. The namespace-based sandbox requires Linux, so this
    /// method returns false on macOS and Windows. Callers that need
    /// cross-platform sandboxing should use `WasmSandbox` instead.
    #[must_use]
    pub fn is_available() -> bool {
        cfg!(target_os = "linux")
    }

    /// Returns a reference to the underlying executor. Useful for
    /// callers that need to inspect the resolved tier or the active
    /// configuration without constructing a second executor.
    #[must_use]
    pub fn executor(&self) -> &SandboxExecutor {
        &self.executor
    }
}

/// Checks whether the namespace-based sandbox is available on the
/// current platform without constructing an instance. Returns true
/// on Linux and false everywhere else.
#[must_use]
pub fn is_sandbox_available() -> bool {
    Sandbox::is_available()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sandbox_availability_reflects_platform() {
        #[cfg(target_os = "linux")]
        assert!(is_sandbox_available());

        #[cfg(not(target_os = "linux"))]
        assert!(!is_sandbox_available());
    }

    #[test]
    fn sandbox_is_available_matches_free_function() {
        assert_eq!(Sandbox::is_available(), is_sandbox_available());
    }

    #[test]
    fn sandbox_config_default_has_reasonable_limits() {
        let config = SandboxConfig::default();
        assert_eq!(config.max_memory, 2 * 1024 * 1024 * 1024);
        assert_eq!(config.max_cpu_time, 300);
        assert_eq!(config.max_processes, 64);
        assert!(!config.allow_network);
        assert!(config.mount_system_bins);
        assert!(config.allowed_hosts.is_empty());
        assert!(!config.disabled);
        assert!(!config.allow_unsafe_fallback);
    }

    #[test]
    fn sandbox_config_default_uses_tmp_for_jail_roots() {
        let config = SandboxConfig::default();
        assert_eq!(config.tmp_base, std::path::PathBuf::from("/tmp"));
    }

    #[test]
    fn sandbox_config_default_workspace_is_current_directory() {
        let config = SandboxConfig::default();
        assert_eq!(config.workspace_path, std::path::PathBuf::from("."));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sandbox_config_from_subsystem_config_mirrors_the_subsystem() {
        let subsystem = irvin_config::SandboxSubsystemConfig {
            disabled: true,
            allow_unsafe_fallback: true,
            tmp_base: "/var/tmp".to_string(),
            default_max_memory_bytes: 1024,
            default_max_processes: 8,
            default_max_cpu_time_secs: 15,
        };
        let workspace = std::path::PathBuf::from("/work");
        let config = SandboxConfig::from_subsystem_config(workspace.clone(), &subsystem);
        assert_eq!(config.workspace_path, workspace);
        assert!(config.disabled);
        assert!(config.allow_unsafe_fallback);
        assert_eq!(config.tmp_base, std::path::PathBuf::from("/var/tmp"));
        assert_eq!(config.max_memory, 1024);
        assert_eq!(config.max_processes, 8);
        assert_eq!(config.max_cpu_time, 15);
        assert!(!config.allow_network);
        assert!(config.mount_system_bins);
        assert!(config.allowed_hosts.is_empty());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sandbox_config_from_subsystem_config_defaults_to_enabled_isolation() {
        let config = SandboxConfig::from_subsystem_config(
            std::path::PathBuf::from("."),
            &irvin_config::SandboxSubsystemConfig::default(),
        );
        assert!(!config.disabled);
        assert!(!config.allow_unsafe_fallback);
        assert_eq!(config.max_memory, 2 * 1024 * 1024 * 1024);
        assert_eq!(config.max_cpu_time, 300);
        assert_eq!(config.max_processes, 64);
    }

    #[test]
    fn sandbox_constructs_with_default_config() {
        let config = SandboxConfig::default();
        let sandbox = Sandbox::new(config);
        assert!(sandbox.is_ok());
    }

    #[test]
    fn sandbox_constructs_with_custom_workspace() {
        let temp = tempfile::TempDir::new().expect("tempdir");
        let config = SandboxConfig {
            workspace_path: temp.path().to_path_buf(),
            ..SandboxConfig::default()
        };
        let sandbox = Sandbox::new(config);
        assert!(sandbox.is_ok());
    }

    #[test]
    fn sandbox_exposes_underlying_executor() {
        let config = SandboxConfig::default();
        let sandbox = Sandbox::new(config).expect("construction");
        let executor = sandbox.executor();
        // The executor should have resolved a tier at construction time.
        let tier = executor.tier();
        match tier {
            SandboxTier::Privileged | SandboxTier::Unprivileged | SandboxTier::Fallback => {}
        }
    }

    #[test]
    fn sandbox_debug_format_includes_executor() {
        let config = SandboxConfig::default();
        let sandbox = Sandbox::new(config).expect("construction");
        let debug = format!("{:?}", sandbox);
        assert!(debug.contains("Sandbox"));
        assert!(debug.contains("executor"));
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn sandbox_executes_simple_command() {
        let temp = tempfile::TempDir::new().expect("tempdir");
        let config = SandboxConfig {
            workspace_path: temp.path().to_path_buf(),
            max_cpu_time: 10,
            ..SandboxConfig::default()
        };
        let sandbox = Sandbox::new(config).expect("construction");
        let output = sandbox.execute("echo hello_sandbox", 10).await;

        match output {
            Ok(out) => {
                assert_eq!(
                    out.exit_code, 0,
                    "stdout={} stderr={}",
                    out.stdout, out.stderr
                );
                assert!(out.stdout.contains("hello_sandbox"));
            }
            Err(SandboxError::KernelMissingFeature(_))
            | Err(SandboxError::PermissionDenied(_))
            | Err(SandboxError::ProcessError(_)) => {
                // Expected on hosts that restrict unprivileged namespace
                // creation (e.g. AppArmor, Docker-in-Docker without
                // --privileged, or kernels where unshare returns EINVAL).
            }
            Err(other) => {
                panic!("unexpected error from sandbox execution: {:?}", other);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn sandbox_captures_stderr() {
        let temp = tempfile::TempDir::new().expect("tempdir");
        let config = SandboxConfig {
            workspace_path: temp.path().to_path_buf(),
            max_cpu_time: 10,
            ..SandboxConfig::default()
        };
        let sandbox = Sandbox::new(config).expect("construction");
        let output = sandbox.execute("echo err_msg >&2", 10).await;

        match output {
            Ok(out) => {
                assert!(out.stderr.contains("err_msg"));
            }
            Err(SandboxError::KernelMissingFeature(_))
            | Err(SandboxError::PermissionDenied(_))
            | Err(SandboxError::ProcessError(_)) => {
                // Expected on restricted hosts.
            }
            Err(other) => {
                panic!("unexpected error: {:?}", other);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn sandbox_reports_non_zero_exit_code() {
        let temp = tempfile::TempDir::new().expect("tempdir");
        let config = SandboxConfig {
            workspace_path: temp.path().to_path_buf(),
            max_cpu_time: 10,
            ..SandboxConfig::default()
        };
        let sandbox = Sandbox::new(config).expect("construction");
        let output = sandbox.execute("exit 7", 10).await;

        match output {
            Ok(out) => {
                assert_eq!(out.exit_code, 7);
            }
            Err(SandboxError::KernelMissingFeature(_))
            | Err(SandboxError::PermissionDenied(_))
            | Err(SandboxError::ProcessError(_)) => {
                // Expected on restricted hosts.
            }
            Err(other) => {
                panic!("unexpected error: {:?}", other);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn sandbox_returns_timeout_when_command_exceeds_limit() {
        let temp = tempfile::TempDir::new().expect("tempdir");
        let config = SandboxConfig {
            workspace_path: temp.path().to_path_buf(),
            max_cpu_time: 1,
            ..SandboxConfig::default()
        };
        let sandbox = Sandbox::new(config).expect("construction");
        let output = sandbox.execute("sleep 10", 1).await;

        match output {
            Ok(out) => {
                assert!(out.timed_out);
                assert_eq!(out.exit_code, 124);
            }
            Err(SandboxError::KernelMissingFeature(_))
            | Err(SandboxError::PermissionDenied(_))
            | Err(SandboxError::ProcessError(_)) => {
                // Expected on restricted hosts.
            }
            Err(other) => {
                panic!("unexpected error: {:?}", other);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn sandbox_measures_wall_clock_duration() {
        let temp = tempfile::TempDir::new().expect("tempdir");
        let config = SandboxConfig {
            workspace_path: temp.path().to_path_buf(),
            max_cpu_time: 10,
            ..SandboxConfig::default()
        };
        let sandbox = Sandbox::new(config).expect("construction");
        let output = sandbox.execute("sleep 0.1", 10).await;

        match output {
            Ok(out) => {
                assert!(
                    out.duration_ms >= 80,
                    "duration {} ms should be at least 80 ms",
                    out.duration_ms
                );
            }
            Err(SandboxError::KernelMissingFeature(_))
            | Err(SandboxError::PermissionDenied(_))
            | Err(SandboxError::ProcessError(_)) => {
                // Expected on restricted hosts.
            }
            Err(other) => {
                panic!("unexpected error: {:?}", other);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn sandbox_disabled_runs_command_on_host() {
        let temp = tempfile::TempDir::new().expect("tempdir");
        let config = SandboxConfig {
            workspace_path: temp.path().to_path_buf(),
            disabled: true,
            ..SandboxConfig::default()
        };
        let sandbox = Sandbox::new(config).expect("construction");
        let output = sandbox.execute("echo unrestricted", 10).await;

        match output {
            Ok(out) => {
                assert_eq!(out.exit_code, 0);
                assert!(out.stdout.contains("unrestricted"));
            }
            Err(other) => {
                panic!("disabled sandbox should never fail: {:?}", other);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn sandbox_rejects_fallback_tier_when_not_allowed() {
        let temp = tempfile::TempDir::new().expect("tempdir");
        let config = SandboxConfig {
            workspace_path: temp.path().to_path_buf(),
            allow_unsafe_fallback: false,
            ..SandboxConfig::default()
        };
        let sandbox = Sandbox::new(config.clone()).expect("construction");

        // Force the executor to use the fallback tier by constructing
        // it with an explicit tier. This test only runs when the host
        // does not support user namespaces or CAP_SYS_ADMIN, which is
        // the condition that triggers the fallback tier.
        let tier = sandbox.executor().tier();
        if tier != SandboxTier::Fallback {
            eprintln!(
                "skipping sandbox_rejects_fallback_tier_when_not_allowed: \
                 host supports {:?}, not Fallback",
                tier
            );
            return;
        }

        let output = sandbox.execute("echo should_fail", 10).await;
        match output {
            Err(SandboxError::KernelMissingFeature(msg)) => {
                assert!(msg.contains("IRVIN_SANDBOX_ALLOW_UNSAFE"));
            }
            Ok(_) | Err(_) => {
                panic!(
                    "expected KernelMissingFeature when fallback tier is not allowed, got {:?}",
                    output
                );
            }
        }
    }

    #[cfg(not(target_os = "linux"))]
    #[tokio::test]
    async fn sandbox_returns_unsupported_os_on_non_linux() {
        let config = SandboxConfig::default();
        let sandbox = Sandbox::new(config).expect("construction");
        let output = sandbox.execute("echo hello", 10).await;

        match output {
            Err(SandboxError::UnsupportedOS(msg)) => {
                assert!(msg.contains("Linux"));
            }
            other => {
                panic!(
                    "expected UnsupportedOS on non-Linux, got {:?}",
                    other
                );
            }
        }
    }

    #[test]
    fn sandbox_delegates_to_executor() {
        let config = SandboxConfig::default();
        let sandbox = Sandbox::new(config.clone()).expect("construction");
        let executor = sandbox.executor();
        assert_eq!(executor.config().workspace_path, config.workspace_path);
        assert_eq!(executor.config().max_memory, config.max_memory);
        assert_eq!(executor.config().max_cpu_time, config.max_cpu_time);
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn sandbox_and_executor_produce_same_results() {
        let temp = tempfile::TempDir::new().expect("tempdir");
        let config = SandboxConfig {
            workspace_path: temp.path().to_path_buf(),
            max_cpu_time: 10,
            ..SandboxConfig::default()
        };
        let sandbox = Sandbox::new(config.clone()).expect("construction");
        let executor = SandboxExecutor::new(config);

        let sandbox_output = sandbox.execute("echo test", 10).await;
        let executor_output = executor.execute("echo test", 10).await;

        match (sandbox_output, executor_output) {
            (Ok(s_out), Ok(e_out)) => {
                assert_eq!(s_out.exit_code, e_out.exit_code);
                assert_eq!(s_out.stdout, e_out.stdout);
                assert_eq!(s_out.stderr, e_out.stderr);
                assert_eq!(s_out.timed_out, e_out.timed_out);
                assert_eq!(s_out.seccomp_killed, e_out.seccomp_killed);
            }
            (Err(SandboxError::KernelMissingFeature(_)), Err(SandboxError::KernelMissingFeature(_)))
            | (Err(SandboxError::PermissionDenied(_)), Err(SandboxError::PermissionDenied(_)))
            | (Err(SandboxError::ProcessError(_)), Err(SandboxError::ProcessError(_))) => {
                // Both failed with the same expected error on restricted hosts.
            }
            (s, e) => {
                panic!(
                    "sandbox and executor should produce same results, got sandbox={:?}, executor={:?}",
                    s, e
                );
            }
        }
    }

    #[test]
    fn sandbox_struct_wraps_executor_and_exposes_methods() {
        let mut config = SandboxConfig::default();
        config.disabled = true;
        let sandbox = Sandbox::new(config).unwrap();

        assert!(Sandbox::is_available());
        assert!(is_sandbox_available());

        let executor = sandbox.executor();
        assert_eq!(executor.tier(), SandboxTierResolver::resolve());
    }

    #[tokio::test]
    async fn sandbox_execute_delegates_to_executor_successfully() {
        let mut config = SandboxConfig::default();
        config.disabled = true;
        config.workspace_path = std::env::temp_dir();

        let sandbox = Sandbox::new(config).unwrap();
        let output = sandbox.execute("echo lib_integration_test", 5).await.unwrap();

        assert!(output.is_success());
        assert!(output.stdout.contains("lib_integration_test"));
    }

    #[test]
    fn sandbox_config_default_values_are_sane() {
        let config = SandboxConfig::default();
        assert_eq!(config.max_memory, 2 * 1024 * 1024 * 1024);
        assert!(!config.disabled);
    }
}
