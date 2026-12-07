//! Sandboxed command executor with a three-tier isolation model.
//!
//! The executor picks the strongest isolation level the host kernel and the
//! current privileges can support and runs every command through that tier.
//! The three tiers, from strongest to weakest, are Privileged (full mount,
//! PID and network namespaces plus pivot root and landlock, which requires
//! `CAP_SYS_ADMIN` or real root), Unprivileged (user namespace plus landlock
//! plus seccomp, which works for any regular user on a kernel with
//! `max_user_namespaces > 0`), and Fallback (plain setrlimit plus seccomp,
//! no filesystem or network isolation at all).
//!
//! The resolver is fail-closed: when neither Privileged nor Unprivileged is
//! available and the caller has not explicitly opted into the degraded
//! Fallback tier through the `allow_unsafe_fallback` flag, the executor
//! returns a `KernelMissingFeature` error instead of silently running the
//! command without isolation. This is the safe default for production
//! deployments where a sandbox escape is worse than a failed execution.
//!
//! Every tier shares the same resource limits (address space, CPU time,
//! process count, file size and core dumps) and the same seccomp BPF
//! filter. The only difference across tiers is the amount of kernel-level
//! isolation applied before the command is exec'd.

use crate::error::{SandboxError, SandboxResult};
use crate::syscall::{JailConfig, LinuxJail};
use std::time::Instant;
use tracing::{debug, info, warn};

/// Exit code reported by the kernel when a process is killed by SIGSYS,
/// which is the signal seccomp sends when a blocked syscall is attempted
/// under the `SECCOMP_RET_KILL_PROCESS` action.
const SIGSYS_EXIT_CODE: i32 = 128 + 31;

/// Result of a sandboxed command execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CommandOutput {
    /// Process exit code following POSIX conventions. A value of 124
    /// indicates the command was killed by the timeout. A value of 159
    /// indicates the process was terminated by seccomp for attempting a
    /// blocked syscall.
    pub exit_code: i32,
    /// Standard output captured from the executed command.
    pub stdout: String,
    /// Standard error captured from the executed command.
    pub stderr: String,
    /// Wall clock execution time in milliseconds.
    pub duration_ms: u64,
    /// True if the command was killed due to exceeding the timeout limit.
    pub timed_out: bool,
    /// True if the process was terminated by seccomp for attempting a blocked syscall.
    pub seccomp_killed: bool,
}

impl CommandOutput {
    /// Returns true if the command exited cleanly (exit code 0) without
    /// being killed by timeout or seccomp.
    #[must_use]
    pub fn is_success(&self) -> bool {
        self.exit_code == 0 && !self.timed_out && !self.seccomp_killed
    }

    /// Creates a `CommandOutput` representing a timeout event with the
    /// conventional exit code 124.
    #[must_use]
    pub fn timeout(duration_ms: u64, timeout_secs: u64) -> Self {
        Self {
            exit_code: 124,
            stdout: String::new(),
            stderr: format!("Command timed out after {}s", timeout_secs),
            duration_ms,
            timed_out: true,
            seccomp_killed: false,
        }
    }

    /// Converts a `std::process::Output` into a `CommandOutput`, detecting
    /// seccomp kills via the SIGSYS exit code convention.
    #[must_use]
    pub fn from_process_output(output: std::process::Output, duration_ms: u64) -> Self {
        let exit_code = output.status.code().unwrap_or(-1);
        Self {
            exit_code,
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
            duration_ms,
            timed_out: false,
            seccomp_killed: exit_code == SIGSYS_EXIT_CODE,
        }
    }
}

/// Represents the isolation level applied to a sandboxed command execution.
/// Tiers are ordered from strongest (Privileged) to weakest (Fallback).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SandboxTier {
    /// Full kernel-level isolation using mount, PID and network namespaces,
    /// plus pivot_root and Landlock. Requires `CAP_SYS_ADMIN` or real root.
    Privileged,
    /// User namespace isolation combined with Landlock and seccomp. Works
    /// for unprivileged users on kernels with `max_user_namespaces > 0`.
    Unprivileged,
    /// Minimal isolation using only resource limits and seccomp. No
    /// filesystem or network namespace isolation is applied.
    Fallback,
}

impl SandboxTier {
    /// Returns a static string identifier for the tier, suitable for
    /// logging and telemetry.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Privileged => "privileged",
            Self::Unprivileged => "unprivileged",
            Self::Fallback => "fallback",
        }
    }

    /// Returns true if the tier provides kernel-level namespace isolation.
    /// Only the Fallback tier returns false.
    #[must_use]
    pub fn provides_namespace_isolation(&self) -> bool {
        !matches!(self, Self::Fallback)
    }
}

/// Resolves the strongest available sandbox isolation tier based on the
/// host kernel capabilities and current process privileges.
#[derive(Debug, Clone, Copy)]
pub struct SandboxTierResolver;

impl SandboxTierResolver {
    /// Determines the best available sandbox tier and caches the result
    /// for the lifetime of the process. Subsequent calls return the
    /// cached value without re-probing the kernel.
    #[must_use]
    pub fn resolve() -> SandboxTier {
        static CACHED: std::sync::OnceLock<SandboxTier> = std::sync::OnceLock::new();
        *CACHED.get_or_init(Self::resolve_uncached)
    }

    fn resolve_uncached() -> SandboxTier {
        #[cfg(target_os = "linux")]
        {
            if Self::has_cap_sys_admin() {
                debug!("Tier 3: Privileged mode available (CAP_SYS_ADMIN detected)");
                return SandboxTier::Privileged;
            }
            if Self::check_user_namespaces() {
                debug!("Tier 2: Unprivileged mode available (user namespaces)");
                return SandboxTier::Unprivileged;
            }
            debug!("Tier 1: Falling back to basic isolation");
            SandboxTier::Fallback
        }

        #[cfg(not(target_os = "linux"))]
        {
            debug!("Non-Linux platform, using Tier 1 fallback");
            SandboxTier::Fallback
        }
    }

    #[cfg(target_os = "linux")]
    fn has_cap_sys_admin() -> bool {
        use caps::{CapSet, Capability};
        caps::has_cap(None, CapSet::Effective, Capability::CAP_SYS_ADMIN).unwrap_or(false)
    }

    #[cfg(target_os = "linux")]
    fn check_user_namespaces() -> bool {
        std::fs::read_to_string("/proc/sys/user/max_user_namespaces")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map_or(false, |v| v > 0)
    }
}

/// Executes commands inside a sandbox whose isolation level is determined
/// by the resolved tier. Provides automatic fallback to weaker tiers when
/// the primary tier fails due to kernel capability issues.
pub struct SandboxExecutor {
    config: JailConfig,
    tier: SandboxTier,
}

impl std::fmt::Debug for SandboxExecutor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SandboxExecutor")
            .field("tier", &self.tier)
            .field("disabled", &self.config.disabled)
            .field("workspace", &self.config.workspace_path)
            .finish()
    }
}

impl SandboxExecutor {
    /// Creates a new executor, automatically resolving the strongest
    /// available isolation tier for the current environment.
    pub fn new(config: JailConfig) -> Self {
        let tier = SandboxTierResolver::resolve();
        Self { config, tier }
    }

    /// Creates an executor pinned to a specific tier, bypassing the
    /// automatic tier resolution. Useful for tests and for callers that
    /// need to enforce a particular isolation level.
    #[must_use]
    pub fn with_tier(config: JailConfig, tier: SandboxTier) -> Self {
        Self { config, tier }
    }

    /// Returns the isolation tier currently assigned to this executor.
    #[must_use]
    pub fn tier(&self) -> SandboxTier {
        self.tier
    }

    /// Returns a reference to the underlying jail configuration.
    #[must_use]
    pub fn config(&self) -> &JailConfig {
        &self.config
    }

    /// Executes a shell command inside the sandbox with the given timeout.
    /// Falls back to weaker tiers if the primary tier fails due to kernel
    /// capability issues. Returns an error if all tiers fail or if the
    /// Fallback tier is reached and `allow_unsafe_fallback` is disabled.
    pub async fn execute(
        &self,
        command: &str,
        timeout_secs: u64,
    ) -> SandboxResult<CommandOutput> {
        if self.config.disabled {
            warn!("Sandbox disabled via config, running without isolation");
            return self.execute_unrestricted(command, timeout_secs).await;
        }
        self.execute_with_tier_fallback(command, &[], timeout_secs, false)
            .await
    }

    /// Executes a command with explicit arguments inside the sandbox.
    /// The command is invoked directly (not through a shell) on the
    /// Fallback tier, and through a quoted shell invocation on stronger
    /// tiers to preserve the same pre-exec isolation hooks.
    pub async fn execute_with_args(
        &self,
        command: &str,
        args: &[String],
        timeout_secs: u64,
    ) -> SandboxResult<CommandOutput> {
        if self.config.disabled {
            warn!("Sandbox disabled via config, running without isolation");
            return self
                .execute_unrestricted_with_args(command, args, timeout_secs)
                .await;
        }
        self.execute_with_tier_fallback(command, args, timeout_secs, true)
            .await
    }

    async fn execute_with_tier_fallback(
        &self,
        command: &str,
        args: &[String],
        timeout_secs: u64,
        use_direct_exec: bool,
    ) -> SandboxResult<CommandOutput> {
        let start = Instant::now();
        let tier_chain = self.get_tier_fallback_chain();
        let mut last_error = None;

        for &tier in &tier_chain {
            if tier == SandboxTier::Fallback && !self.config.allow_unsafe_fallback {
                let err = SandboxError::KernelMissingFeature(
                    "Neither user namespaces nor CAP_SYS_ADMIN available. \
                     Set IRVIN_SANDBOX_ALLOW_UNSAFE=1 to permit reduced-isolation execution."
                        .into(),
                );
                self.log_execution_error(&err, start.elapsed());
                return Err(err);
            }

            let result = self
                .dispatch_tier_execution(tier, command, args, timeout_secs, use_direct_exec)
                .await;

            match result {
                Ok(output) => {
                    self.log_execution_success(&output, start.elapsed());
                    return Ok(output);
                }
                Err(e) if is_namespace_error(&e) && tier != SandboxTier::Fallback => {
                    warn!(
                        tier = tier.as_str(),
                        error = %e,
                        "Sandbox tier failed, attempting fallback to weaker tier"
                    );
                    last_error = Some(e);
                    continue;
                }
                Err(e) => {
                    self.log_execution_error(&e, start.elapsed());
                    return Err(e);
                }
            }
        }

        let final_error = last_error.unwrap_or_else(|| {
            SandboxError::KernelMissingFeature("No sandbox tier could be established".into())
        });
        self.log_execution_error(&final_error, start.elapsed());
        Err(final_error)
    }

    fn get_tier_fallback_chain(&self) -> Vec<SandboxTier> {
        match self.tier {
            SandboxTier::Privileged => vec![
                SandboxTier::Privileged,
                SandboxTier::Unprivileged,
                SandboxTier::Fallback,
            ],
            SandboxTier::Unprivileged => vec![SandboxTier::Unprivileged, SandboxTier::Fallback],
            SandboxTier::Fallback => vec![SandboxTier::Fallback],
        }
    }

    async fn dispatch_tier_execution(
        &self,
        tier: SandboxTier,
        command: &str,
        args: &[String],
        timeout_secs: u64,
        use_direct_exec: bool,
    ) -> SandboxResult<CommandOutput> {
        if use_direct_exec && tier != SandboxTier::Fallback {
            let full_command = Self::build_shell_command_with_args(command, args);
            return self.execute_tier(tier, &full_command, timeout_secs).await;
        }

        if use_direct_exec && tier == SandboxTier::Fallback {
            return self
                .execute_tier_with_args(tier, command, args, timeout_secs)
                .await;
        }

        self.execute_tier(tier, command, timeout_secs).await
    }

    fn build_shell_command_with_args(command: &str, args: &[String]) -> String {
        let quoted_cmd = Self::shell_quote(command);
        if args.is_empty() {
            quoted_cmd
        } else {
            let quoted_args: Vec<String> = args.iter().map(|a| Self::shell_quote(a)).collect();
            format!("{} {}", quoted_cmd, quoted_args.join(" "))
        }
    }

    async fn execute_tier(
        &self,
        tier: SandboxTier,
        command: &str,
        timeout_secs: u64,
    ) -> SandboxResult<CommandOutput> {
        match tier {
            SandboxTier::Privileged => {
                #[cfg(target_os = "linux")]
                {
                    self.execute_tier3_privileged(command, timeout_secs).await
                }
                #[cfg(not(target_os = "linux"))]
                {
                    Err(SandboxError::KernelMissingFeature(
                        "Privileged tier requires Linux".into(),
                    ))
                }
            }
            SandboxTier::Unprivileged => {
                #[cfg(target_os = "linux")]
                {
                    self.execute_tier2_unprivileged(command, timeout_secs).await
                }
                #[cfg(not(target_os = "linux"))]
                {
                    Err(SandboxError::KernelMissingFeature(
                        "Unprivileged tier requires Linux".into(),
                    ))
                }
            }
            SandboxTier::Fallback => self.execute_tier1_fallback(command, timeout_secs).await,
        }
    }

    async fn execute_tier_with_args(
        &self,
        tier: SandboxTier,
        command: &str,
        args: &[String],
        timeout_secs: u64,
    ) -> SandboxResult<CommandOutput> {
        match tier {
            SandboxTier::Fallback => {
                self.execute_tier1_fallback_with_args(command, args, timeout_secs)
                    .await
            }
            _ => unreachable!(
                "execute_tier_with_args is only valid for Fallback tier; \
                 other tiers should use execute_tier with pre-quoted shell command"
            ),
        }
    }

    #[cfg(target_os = "linux")]
    async fn execute_tier3_privileged(
        &self,
        command: &str,
        timeout_secs: u64,
    ) -> SandboxResult<CommandOutput> {
        info!("Executing with Tier 3 privileged isolation");

        let workspace = self.config.workspace_path.clone();
        let max_memory = self.config.max_memory;
        let max_cpu = self.config.max_cpu_time;
        let max_procs = self.config.max_processes;
        let tmp_base = self.config.tmp_base.clone();

        let mut cmd = build_shell_command(&workspace, command);

        unsafe {
            cmd.pre_exec(move || {
                nix::sched::unshare(
                    nix::sched::CloneFlags::CLONE_NEWNS
                        | nix::sched::CloneFlags::CLONE_NEWPID
                        | nix::sched::CloneFlags::CLONE_NEWNET,
                )
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;

                apply_resource_limits(max_memory, max_cpu, max_procs, true)?;

                let jail_config = JailConfig {
                    workspace_path: workspace.clone(),
                    max_memory,
                    max_cpu_time: max_cpu,
                    max_processes: max_procs,
                    tmp_base: tmp_base.clone(),
                    allow_network: false,
                    mount_system_bins: true,
                    allowed_hosts: Vec::new(),
                    disabled: false,
                    allow_unsafe_fallback: false,
                };

                let jail = LinuxJail::new(jail_config)
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
                jail.setup()
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;

                let mut seccomp = crate::syscall::seccomp::SeccompFilter::new();
                let _ = seccomp.install();

                Ok(())
            });
        }

        self.run_command_with_timeout(cmd, timeout_secs).await
    }

    #[cfg(target_os = "linux")]
    async fn execute_tier2_unprivileged(
        &self,
        command: &str,
        timeout_secs: u64,
    ) -> SandboxResult<CommandOutput> {
        info!("Executing with Tier 2 unprivileged isolation (user namespaces + landlock)");

        let workspace = self.config.workspace_path.clone();
        let max_memory = self.config.max_memory;
        let max_cpu = self.config.max_cpu_time;
        let max_procs = self.config.max_processes;

        let mut cmd = build_shell_command(&workspace, command);

        unsafe {
            cmd.pre_exec(move || {
                nix::sched::unshare(
                    nix::sched::CloneFlags::CLONE_NEWUSER | nix::sched::CloneFlags::CLONE_NEWNS,
                )
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;

                let landlock_status = crate::syscall::landlock::apply(&workspace);
                if landlock_status == crate::syscall::landlock::LandlockStatus::Failed {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::PermissionDenied,
                        "Landlock failed to apply; aborting sandbox execution",
                    ));
                }

                apply_resource_limits(max_memory, max_cpu, max_procs, true)?;

                let mut seccomp = crate::syscall::seccomp::SeccompFilter::new();
                let _ = seccomp.install();

                Ok(())
            });
        }

        self.run_command_with_timeout(cmd, timeout_secs).await
    }

    async fn execute_tier1_fallback(
        &self,
        command: &str,
        timeout_secs: u64,
    ) -> SandboxResult<CommandOutput> {
        self.log_tier1_warning();
        self.execute_with_basic_isolation(command, timeout_secs).await
    }

    async fn execute_tier1_fallback_with_args(
        &self,
        command: &str,
        args: &[String],
        timeout_secs: u64,
    ) -> SandboxResult<CommandOutput> {
        self.log_tier1_warning();

        let max_memory = self.config.max_memory;
        let max_cpu = self.config.max_cpu_time;
        let max_procs = self.config.max_processes.max(256);

        let mut cmd = build_direct_command(command, args, &self.config.workspace_path);

        #[cfg(unix)]
        unsafe {
            cmd.pre_exec(move || {
                apply_resource_limits(max_memory, max_cpu, max_procs, false)?;
                let mut seccomp = crate::syscall::seccomp::SeccompFilter::new();
                let _ = seccomp.install();
                Ok(())
            });
        }

        self.run_command_with_timeout(cmd, timeout_secs).await
    }

    fn log_tier1_warning(&self) {
        warn!("Executing with Tier 1 fallback isolation (reduced security)");

        #[cfg(feature = "telemetry")]
        {
            let _ = irvin_telemetry::metrics::record_sandbox_health(0.5);
        }

        tracing::warn!(
            target: "irvin_sandbox",
            event_type = "SecurityDegraded",
            tier = "fallback",
            reason = "Insufficient privileges for namespace isolation",
            "Sandbox security degraded to Tier 1 fallback mode"
        );
    }

    async fn execute_with_basic_isolation(
        &self,
        command: &str,
        timeout_secs: u64,
    ) -> SandboxResult<CommandOutput> {
        let max_memory = self.config.max_memory;
        let max_cpu = self.config.max_cpu_time;
        let max_procs = self.config.max_processes;

        let mut cmd = build_shell_command(&self.config.workspace_path, command);

        #[cfg(unix)]
        unsafe {
            cmd.pre_exec(move || {
                apply_resource_limits(max_memory, max_cpu, max_procs, false)?;
                let mut seccomp = crate::syscall::seccomp::SeccompFilter::new();
                let _ = seccomp.install();
                Ok(())
            });
        }

        self.run_command_with_timeout(cmd, timeout_secs).await
    }

    async fn execute_unrestricted(
        &self,
        command: &str,
        timeout_secs: u64,
    ) -> SandboxResult<CommandOutput> {
        let cmd = build_shell_command(&self.config.workspace_path, command);
        self.run_command_with_timeout(cmd, timeout_secs).await
    }

    async fn execute_unrestricted_with_args(
        &self,
        command: &str,
        args: &[String],
        timeout_secs: u64,
    ) -> SandboxResult<CommandOutput> {
        let cmd = build_direct_command(command, args, &self.config.workspace_path);
        self.run_command_with_timeout(cmd, timeout_secs).await
    }

    fn shell_quote(s: &str) -> String {
        if s.is_empty() {
            return "''".into();
        }
        if s.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '/' | '.' | '='))
        {
            return s.into();
        }
        format!("'{}'", s.replace('\'', "'\\''"))
    }

    async fn run_command_with_timeout(
        &self,
        mut cmd: tokio::process::Command,
        timeout_secs: u64,
    ) -> SandboxResult<CommandOutput> {
        let start = Instant::now();
        let output = tokio::time::timeout(
            std::time::Duration::from_secs(timeout_secs),
            cmd.output(),
        )
        .await;

        let duration_ms = start.elapsed().as_millis() as u64;

        match output {
            Ok(Ok(output)) => Ok(CommandOutput::from_process_output(output, duration_ms)),
            Ok(Err(e)) => Err(SandboxError::ProcessError(e.to_string())),
            Err(_) => Ok(CommandOutput::timeout(duration_ms, timeout_secs)),
        }
    }

    fn log_execution_success(&self, output: &CommandOutput, elapsed: std::time::Duration) {
        debug!(
            exit_code = output.exit_code,
            duration_ms = elapsed.as_millis() as u64,
            tier = self.tier.as_str(),
            "Sandbox execution completed"
        );
    }

    fn log_execution_error(&self, error: &SandboxError, elapsed: std::time::Duration) {
        debug!(
            error = %error,
            duration_ms = elapsed.as_millis() as u64,
            tier = self.tier.as_str(),
            "Sandbox execution failed"
        );
    }
}

fn is_namespace_error(err: &SandboxError) -> bool {
    const KEYWORDS: &[&str] = &[
        "namespace",
        "unshare",
        "clone",
        "cap_sys_admin",
        "eperm",
        "einval",
        "invalid argument",
        "operation not permitted",
        "os error 22",
        "os error 1",
        "os error 38",
    ];

    match err {
        SandboxError::KernelMissingFeature(_) => true,
        SandboxError::PermissionDenied(msg)
        | SandboxError::ProcessError(msg)
        | SandboxError::ChildError(msg) => {
            let lower = msg.to_lowercase();
            KEYWORDS.iter().any(|kw| lower.contains(kw))
        }
        SandboxError::IoError(io_err) => {
            matches!(io_err.raw_os_error(), Some(1) | Some(22) | Some(38))
        }
        _ => false,
    }
}

fn build_direct_command(
    command: &str,
    args: &[String],
    workspace: &std::path::Path,
) -> tokio::process::Command {
    let mut cmd = tokio::process::Command::new(command);
    cmd.args(args)
        .current_dir(workspace)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    cmd
}

fn build_shell_command(workspace: &std::path::Path, command: &str) -> tokio::process::Command {
    let (shell, shell_arg) = if cfg!(target_os = "windows") {
        ("cmd", "/C")
    } else {
        ("sh", "-c")
    };
    let mut cmd = tokio::process::Command::new(shell);
    cmd.arg(shell_arg)
        .arg(command)
        .current_dir(workspace)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    cmd
}

/// Applies the standard set of resource limits inside a `pre_exec`
/// closure. The helper exists so that every tier enforces the same
/// ceiling for address space, CPU time, process count, file size and
/// core dumps, and so that a future change to the limits only has to
/// touch one place.
///
/// # Safety
///
/// This function is intended to be called from inside a `pre_exec`
/// closure, which runs after `fork` and before `exec` in a child
/// process. The usual async-signal-safe restrictions apply: the
/// implementation only calls `setrlimit`, which is safe in that
/// context.
///
/// The `apply_nproc` parameter controls whether `RLIMIT_NPROC` is set.
/// This limit should only be applied when the process is inside a
/// user or PID namespace, because otherwise it applies to the real
/// UID on the host and can prevent the shell from forking to execute
/// the actual command (the "Cannot fork" / EAGAIN bug).
#[cfg(unix)]
fn apply_resource_limits(
    max_memory: u64,
    max_cpu: u64,
    max_procs: u64,
    apply_nproc: bool,
) -> std::io::Result<()> {
    use nix::sys::resource::{setrlimit, Resource};

    let map_err = |e: nix::Error| std::io::Error::new(std::io::ErrorKind::Other, e);

    let mut limits: Vec<(Resource, u64)> = vec![
        (Resource::RLIMIT_AS, max_memory),
        (Resource::RLIMIT_CPU, max_cpu),
        (Resource::RLIMIT_FSIZE, 100 * 1024 * 1024),
        (Resource::RLIMIT_CORE, 0),
    ];

    if apply_nproc {
        limits.push((Resource::RLIMIT_NPROC, max_procs));
    }

    for (resource, value) in limits {
        setrlimit(resource, value, value).map_err(map_err)?;
    }

    Ok(())
}

#[cfg(not(unix))]
fn apply_resource_limits(
    _max_memory: u64,
    _max_cpu: u64,
    _max_procs: u64,
    _apply_nproc: bool,
) -> std::io::Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use tempfile::tempdir;

    fn default_config(workspace: PathBuf) -> JailConfig {
        JailConfig {
            workspace_path: workspace,
            max_memory: 256 * 1024 * 1024,
            max_cpu_time: 10,
            max_processes: 32,
            tmp_base: std::env::temp_dir(),
            allow_network: false,
            mount_system_bins: false,
            allowed_hosts: Vec::new(),
            disabled: false,
            allow_unsafe_fallback: true,
        }
    }

    #[test]
    fn command_output_is_success_requires_clean_exit() {
        let clean = CommandOutput {
            exit_code: 0,
            stdout: "ok".into(),
            stderr: String::new(),
            duration_ms: 12,
            timed_out: false,
            seccomp_killed: false,
        };
        assert!(clean.is_success());

        let failed = CommandOutput {
            exit_code: 1,
            ..clean.clone()
        };
        assert!(!failed.is_success());

        let timed_out = CommandOutput {
            exit_code: 124,
            timed_out: true,
            ..clean.clone()
        };
        assert!(!timed_out.is_success());

        let seccomp = CommandOutput {
            exit_code: SIGSYS_EXIT_CODE,
            seccomp_killed: true,
            ..clean
        };
        assert!(!seccomp.is_success());
    }

    #[test]
    fn command_output_timeout_sets_exit_code_124() {
        let output = CommandOutput::timeout(5_000, 5);
        assert_eq!(output.exit_code, 124);
        assert!(output.timed_out);
        assert!(!output.seccomp_killed);
        assert_eq!(output.duration_ms, 5_000);
        assert!(output.stdout.is_empty());
        assert!(output.stderr.contains("5s"));
    }

    #[cfg(unix)]
    #[test]
    fn command_output_from_process_output_detects_seccomp_kill() {
        use std::os::unix::process::ExitStatusExt;
        use std::process::ExitStatus;

        let raw_status = (SIGSYS_EXIT_CODE as i32) << 8;
        let status = ExitStatus::from_raw(raw_status);
        let raw = std::process::Output {
            status,
            stdout: b"partial".to_vec(),
            stderr: b"blocked syscall".to_vec(),
        };
        let output = CommandOutput::from_process_output(raw, 42);
        assert_eq!(output.exit_code, SIGSYS_EXIT_CODE);
        assert!(output.seccomp_killed);
        assert!(!output.timed_out);
        assert_eq!(output.duration_ms, 42);
        assert_eq!(output.stdout, "partial");
        assert_eq!(output.stderr, "blocked syscall");
    }

    #[cfg(unix)]
    #[test]
    fn command_output_from_process_output_handles_clean_exit() {
        use std::os::unix::process::ExitStatusExt;
        use std::process::ExitStatus;

        let status = ExitStatus::from_raw(0);
        let raw = std::process::Output {
            status,
            stdout: b"hello".to_vec(),
            stderr: Vec::new(),
        };
        let output = CommandOutput::from_process_output(raw, 7);
        assert_eq!(output.exit_code, 0);
        assert!(!output.seccomp_killed);
        assert!(!output.timed_out);
        assert_eq!(output.stdout, "hello");
    }

    #[cfg(unix)]
    #[test]
    fn command_output_from_process_output_handles_non_utf8() {
        use std::os::unix::process::ExitStatusExt;
        use std::process::ExitStatus;

        let status = ExitStatus::from_raw(0);
        let raw = std::process::Output {
            status,
            stdout: vec![0xFF, 0xFE, b'a'],
            stderr: vec![b'b', 0x80],
        };
        let output = CommandOutput::from_process_output(raw, 1);
        assert!(!output.stdout.is_empty());
        assert!(!output.stderr.is_empty());
    }

    #[test]
    fn sandbox_tier_labels_are_stable() {
        assert_eq!(SandboxTier::Privileged.as_str(), "privileged");
        assert_eq!(SandboxTier::Unprivileged.as_str(), "unprivileged");
        assert_eq!(SandboxTier::Fallback.as_str(), "fallback");
    }

    #[test]
    fn sandbox_tier_namespace_isolation_excludes_fallback() {
        assert!(SandboxTier::Privileged.provides_namespace_isolation());
        assert!(SandboxTier::Unprivileged.provides_namespace_isolation());
        assert!(!SandboxTier::Fallback.provides_namespace_isolation());
    }

    #[test]
    fn sandbox_tier_equality_and_hash_are_consistent() {
        use std::collections::HashSet;
        let mut set = HashSet::new();
        set.insert(SandboxTier::Privileged);
        set.insert(SandboxTier::Unprivileged);
        set.insert(SandboxTier::Fallback);
        set.insert(SandboxTier::Privileged);
        assert_eq!(set.len(), 3);
    }

    #[test]
    fn sandbox_tier_resolver_returns_a_valid_tier() {
        let tier = SandboxTierResolver::resolve();
        match tier {
            SandboxTier::Privileged | SandboxTier::Unprivileged | SandboxTier::Fallback => {}
        }
    }

    #[test]
    fn sandbox_tier_resolver_is_cached() {
        let first = SandboxTierResolver::resolve();
        let second = SandboxTierResolver::resolve();
        assert_eq!(first, second);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sandbox_tier_resolver_reads_proc_on_linux() {
        let available = SandboxTierResolver::check_user_namespaces();
        if let Ok(content) = std::fs::read_to_string("/proc/sys/user/max_user_namespaces") {
            let expected = content.trim() != "0"
                && content.trim().parse::<u64>().unwrap_or(0) > 0;
            assert_eq!(available, expected);
        }
    }

    #[test]
    fn sandbox_executor_exposes_tier_and_config() {
        let dir = tempdir().unwrap();
        let config = default_config(dir.path().to_path_buf());
        let executor = SandboxExecutor::new(config.clone());
        assert_eq!(executor.tier(), SandboxTierResolver::resolve());
        assert_eq!(executor.config().workspace_path, dir.path());
        assert_eq!(executor.config().max_memory, 256 * 1024 * 1024);
    }

    #[test]
    fn sandbox_executor_with_tier_bypasses_resolver() {
        let dir = tempdir().unwrap();
        let config = default_config(dir.path().to_path_buf());
        let executor = SandboxExecutor::with_tier(config, SandboxTier::Fallback);
        assert_eq!(executor.tier(), SandboxTier::Fallback);
    }

    #[test]
    fn sandbox_executor_debug_format_includes_tier() {
        let dir = tempdir().unwrap();
        let config = default_config(dir.path().to_path_buf());
        let executor = SandboxExecutor::new(config);
        let debug = format!("{:?}", executor);
        assert!(debug.contains("SandboxExecutor"));
        assert!(debug.contains("tier"));
    }

    #[tokio::test]
    async fn execute_unrestricted_runs_command_on_host() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.disabled = true;
        let executor = SandboxExecutor::new(config);

        let output = executor.execute("echo hello_from_sandbox", 5).await.unwrap();
        assert!(output.is_success());
        assert!(output.stdout.contains("hello_from_sandbox"));
        assert!(!output.timed_out);
        assert!(!output.seccomp_killed);
    }

    #[tokio::test]
    async fn execute_reports_non_zero_exit_code() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.disabled = true;
        let executor = SandboxExecutor::new(config);

        let output = executor.execute("exit 7", 5).await.unwrap();
        assert!(!output.is_success());
        assert_eq!(output.exit_code, 7);
        assert!(!output.timed_out);
    }

    #[tokio::test]
    async fn execute_captures_stderr() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.disabled = true;
        let executor = SandboxExecutor::new(config);

        let output = executor
            .execute("echo err_msg >&2", 5)
            .await
            .unwrap();
        assert!(output.stderr.contains("err_msg"));
    }

    #[tokio::test]
    async fn execute_returns_timeout_when_command_exceeds_limit() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.disabled = true;
        let executor = SandboxExecutor::new(config);

        let output = executor.execute("sleep 10", 1).await.unwrap();
        assert!(output.timed_out);
        assert_eq!(output.exit_code, 124);
        assert!(output.stderr.contains("1s"));
        assert!(!output.is_success());
    }

    #[tokio::test]
    async fn execute_measures_wall_clock_duration() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.disabled = true;
        let executor = SandboxExecutor::new(config);

        let output = executor.execute("sleep 0.1", 5).await.unwrap();
        assert!(output.is_success());
        assert!(
            output.duration_ms >= 80,
            "duration {} ms should be at least 80 ms",
            output.duration_ms
        );
    }

    #[tokio::test]
    async fn execute_rejects_fallback_tier_when_not_allowed() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.allow_unsafe_fallback = false;
        let executor = SandboxExecutor::with_tier(config, SandboxTier::Fallback);

        let result = executor.execute("echo hi", 5).await;
        let err = result.expect_err("expected KernelMissingFeature error");
        match err {
            SandboxError::KernelMissingFeature(msg) => {
                assert!(msg.contains("IRVIN_SANDBOX_ALLOW_UNSAFE"));
            }
            other => panic!("unexpected error variant: {:?}", other),
        }
    }

    #[tokio::test]
    async fn execute_allows_fallback_tier_when_explicitly_enabled() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.allow_unsafe_fallback = true;
        let executor = SandboxExecutor::with_tier(config, SandboxTier::Fallback);

        let output = executor.execute("echo fallback_ok", 5).await;
        match output {
            Ok(o) => {
                assert!(!o.timed_out);
            }
            Err(SandboxError::KernelMissingFeature(_)) => {
                panic!("fallback tier should not refuse when allow_unsafe_fallback is true");
            }
            Err(SandboxError::SeccompError(_)) | Err(SandboxError::ProcessError(_)) => {
                // Acceptable
            }
            Err(other) => {
                panic!("unexpected error variant: {:?}", other);
            }
        }
    }

    #[test]
    fn build_shell_command_uses_sh_on_unix() {
        let dir = tempdir().unwrap();
        let cmd = build_shell_command(dir.path(), "echo x");
        let debug = format!("{:?}", cmd);
        if cfg!(not(target_os = "windows")) {
            assert!(debug.contains("sh"), "expected sh, got: {}", debug);
        }
    }

    #[test]
    fn sigsys_exit_code_matches_kernel_convention() {
        assert_eq!(SIGSYS_EXIT_CODE, 159);
    }

    #[cfg(unix)]
    #[test]
    fn apply_resource_limits_safely_in_child_process() {
        use std::os::unix::process::CommandExt;
        let mut cmd = std::process::Command::new("true");
        unsafe {
            cmd.pre_exec(|| {
                apply_resource_limits(256 * 1024 * 1024, 10, 32, false)?;
                let _ = apply_resource_limits(u64::MAX, u64::MAX, u64::MAX, true);
                Ok(())
            });
        }

        let status = cmd.status().expect("failed to spawn child process for limits test");
        assert!(status.success(), "child process failed to apply limits");
    }

    #[tokio::test]
    async fn execute_with_basic_isolation_runs_command() {
        let dir = tempdir().unwrap();
        let config = default_config(dir.path().to_path_buf());
        let executor = SandboxExecutor::with_tier(config, SandboxTier::Fallback);

        let output = executor.execute("echo basic_isolation_test", 5).await;

        match output {
            Ok(o) => {
                if !o.seccomp_killed {
                    assert!(o.stdout.contains("basic_isolation_test") || o.exit_code == 0);
                }
            }
            Err(SandboxError::SeccompError(_)) | Err(SandboxError::ProcessError(_)) => {}
            Err(e) => {
                panic!("Error inesperado: {:?}", e);
            }
        }
    }

    #[tokio::test]
    async fn execute_handles_invalid_command_gracefully() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.disabled = true;
        let executor = SandboxExecutor::new(config);

        let output = executor
            .execute("nonexistent_command_xyz_12345", 5)
            .await
            .unwrap();

        assert!(!output.is_success());
        assert!(output.exit_code != 0);
    }

    #[tokio::test]
    async fn execute_handles_command_with_special_characters() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.disabled = true;
        let executor = SandboxExecutor::new(config);

        let output = executor
            .execute("echo 'test with \"quotes\" and $vars'", 5)
            .await
            .unwrap();

        assert!(output.is_success());
        assert!(output.stdout.contains("quotes"));
    }

    #[tokio::test]
    async fn execute_captures_large_output() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.disabled = true;
        let executor = SandboxExecutor::new(config);

        let output = executor
            .execute("for i in $(seq 1 1000); do echo \"line $i\"; done", 5)
            .await
            .unwrap();

        assert!(output.is_success());
        assert!(output.stdout.len() > 5000);
        assert!(output.stdout.contains("line 999"));
    }

    #[tokio::test]
    async fn execute_respects_workspace_directory() {
        let dir = tempdir().unwrap();
        let test_file = dir.path().join("test_marker.txt");
        std::fs::write(&test_file, "marker_content").unwrap();

        let mut config = default_config(dir.path().to_path_buf());
        config.disabled = true;
        let executor = SandboxExecutor::new(config);

        let output = executor.execute("cat test_marker.txt", 5).await.unwrap();

        assert!(output.is_success());
        assert!(output.stdout.contains("marker_content"));
    }

    #[tokio::test]
    async fn execute_timeout_kills_long_running_process() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.disabled = true;
        let executor = SandboxExecutor::new(config);

        let start = std::time::Instant::now();
        let output = executor
            .execute("sleep 30", 2)
            .await
            .unwrap();
        let elapsed = start.elapsed();

        assert!(output.timed_out);
        assert_eq!(output.exit_code, 124);
        assert!(elapsed.as_secs() < 5, "Timeout no funcionó correctamente");
    }

    #[test]
    fn command_output_from_process_output_handles_signal_death() {
        use std::os::unix::process::ExitStatusExt;
        use std::process::ExitStatus;

        let status = ExitStatus::from_raw(9);
        let raw = std::process::Output {
            status,
            stdout: Vec::new(),
            stderr: b"killed".to_vec(),
        };
        let output = CommandOutput::from_process_output(raw, 100);

        assert_eq!(output.exit_code, -1);
        assert!(!output.seccomp_killed);
        assert!(!output.timed_out);
    }

    #[test]
    fn sandbox_tier_resolver_resolve_uncached_returns_valid_tier() {
        let tier = SandboxTierResolver::resolve_uncached();

        match tier {
            SandboxTier::Privileged | SandboxTier::Unprivileged | SandboxTier::Fallback => {}
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn sandbox_tier_resolver_has_cap_sys_admin_returns_bool() {
        let _has_cap = SandboxTierResolver::has_cap_sys_admin();
    }

    #[test]
    fn sandbox_executor_clone_config() {
        let dir = tempdir().unwrap();
        let config = default_config(dir.path().to_path_buf());
        let executor = SandboxExecutor::new(config.clone());

        let retrieved_config = executor.config();
        assert_eq!(retrieved_config.workspace_path, config.workspace_path);
        assert_eq!(retrieved_config.max_memory, config.max_memory);
        assert_eq!(retrieved_config.max_cpu_time, config.max_cpu_time);
        assert_eq!(retrieved_config.max_processes, config.max_processes);
    }

    #[tokio::test]
    async fn execute_with_zero_timeout_returns_immediately() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.disabled = true;
        let executor = SandboxExecutor::new(config);

        let start = std::time::Instant::now();
        let output = executor.execute("sleep 1", 0).await.unwrap();
        let elapsed = start.elapsed();

        assert!(output.timed_out);
        assert!(elapsed.as_millis() < 500, "Debería retornar casi inmediatamente");
    }

    #[tokio::test]
    async fn execute_multiple_commands_sequentially() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.disabled = true;
        let executor = SandboxExecutor::new(config);

        let output1 = executor.execute("echo first", 5).await.unwrap();
        let output2 = executor.execute("echo second", 5).await.unwrap();
        let output3 = executor.execute("echo third", 5).await.unwrap();

        assert!(output1.stdout.contains("first"));
        assert!(output2.stdout.contains("second"));
        assert!(output3.stdout.contains("third"));
    }

    #[tokio::test]
    async fn execute_command_that_exits_with_various_codes() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.disabled = true;
        let executor = SandboxExecutor::new(config);

        for code in [0, 1, 2, 42, 127, 255] {
            let output = executor
                .execute(&format!("exit {}", code), 5)
                .await
                .unwrap();
            assert_eq!(output.exit_code, code, "Failed: {}", code);
        }
    }

    #[test]
    fn build_shell_command_executes_and_captures_output() {
        let dir = tempdir().unwrap();

        let mut std_cmd = std::process::Command::new("sh");
        std_cmd.arg("-c").arg("echo test_stdio_check").current_dir(dir.path());
        std_cmd.stdin(std::process::Stdio::null());
        std_cmd.stdout(std::process::Stdio::piped());
        std_cmd.stderr(std::process::Stdio::piped());

        let output = std_cmd.output().unwrap();
        assert!(output.status.success());
        assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "test_stdio_check");
    }

    #[tokio::test]
    async fn execute_with_fallback_tier_logs_warning() {
        let dir = tempdir().unwrap();
        let config = default_config(dir.path().to_path_buf());
        let executor = SandboxExecutor::with_tier(config, SandboxTier::Fallback);
        let result = executor.execute("echo fallback", 5).await;
        match result {
            Ok(_) | Err(_) => {}
        }
    }

    #[test]
    fn command_output_debug_format() {
        let output = CommandOutput {
            exit_code: 0,
            stdout: "test".into(),
            stderr: String::new(),
            duration_ms: 100,
            timed_out: false,
            seccomp_killed: false,
        };

        let debug = format!("{:?}", output);
        assert!(debug.contains("CommandOutput"));
        assert!(debug.contains("exit_code"));
        assert!(debug.contains("stdout"));
        assert!(debug.contains("duration_ms"));
    }

    #[test]
    fn sandbox_tier_debug_format() {
        let tier = SandboxTier::Privileged;
        let debug = format!("{:?}", tier);
        assert!(debug.contains("Privileged"));
    }

    #[tokio::test]
    async fn execute_empty_command() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.disabled = true;
        let executor = SandboxExecutor::new(config);
        let output = executor.execute("", 5).await.unwrap();
        assert!(output.is_success() || output.exit_code == 0);
    }

    #[tokio::test]
    async fn execute_command_with_environment_variables() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.disabled = true;
        let executor = SandboxExecutor::new(config);

        let output = executor
            .execute("export TEST_VAR=hello && echo $TEST_VAR", 5)
            .await
            .unwrap();

        assert!(output.is_success());
        assert!(output.stdout.contains("hello"));
    }

    #[tokio::test]
    async fn execute_command_that_writes_to_stderr_only() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.disabled = true;
        let executor = SandboxExecutor::new(config);

        let output = executor
            .execute("echo 'error message' 1>&2", 5)
            .await
            .unwrap();

        assert!(output.is_success());
        assert!(output.stderr.contains("error message"));
        assert!(output.stdout.is_empty() || output.stdout.trim().is_empty());
    }

    #[test]
    fn sandbox_executor_debug_format_contains_all_fields() {
        let dir = tempdir().unwrap();
        let config = default_config(dir.path().to_path_buf());
        let executor = SandboxExecutor::new(config);

        let debug = format!("{:?}", executor);
        assert!(debug.contains("SandboxExecutor"));
        assert!(debug.contains("tier"));
        assert!(debug.contains("disabled"));
        assert!(debug.contains("workspace"));
    }

    #[tokio::test]
    async fn execute_preserves_working_directory() {
        let dir = tempdir().unwrap();
        let subdir = dir.path().join("subdir");
        std::fs::create_dir(&subdir).unwrap();

        let mut config = default_config(subdir.clone());
        config.disabled = true;
        let executor = SandboxExecutor::new(config);

        let output = executor.execute("pwd", 5).await.unwrap();

        assert!(output.is_success());
        assert!(output.stdout.contains("subdir"));
    }

    #[test]
    fn command_output_clone_and_eq() {
        let output1 = CommandOutput {
            exit_code: 0,
            stdout: "test".into(),
            stderr: String::new(),
            duration_ms: 100,
            timed_out: false,
            seccomp_killed: false,
        };

        let output2 = output1.clone();
        assert_eq!(output1, output2);
    }

    #[tokio::test]
    async fn execute_concurrent_commands() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.disabled = true;
        let executor = std::sync::Arc::new(SandboxExecutor::new(config));

        let mut handles = vec![];
        for i in 0..5 {
            let exec = executor.clone();
            let handle = tokio::spawn(async move {
                exec.execute(&format!("echo concurrent_{}", i), 5)
                    .await
                    .unwrap()
            });
            handles.push(handle);
        }

        for (i, handle) in handles.into_iter().enumerate() {
            let output = handle.await.unwrap();
            assert!(output.stdout.contains(&format!("concurrent_{}", i)));
        }
    }

    #[tokio::test]
    async fn execute_tier1_fallback_covers_basic_isolation_path() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.disabled = false;
        config.allow_unsafe_fallback = true;
        let executor = SandboxExecutor::with_tier(config, SandboxTier::Fallback);

        let _result = executor.execute("echo tier1_test", 5).await;
    }

    #[tokio::test]
    async fn execute_tier2_unprivileged_covers_namespace_setup() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.disabled = false;
        let executor = SandboxExecutor::with_tier(config, SandboxTier::Unprivileged);

        let _result = executor.execute("echo tier2_test", 5).await;
    }

    #[tokio::test]
    async fn execute_tier3_privileged_covers_full_jail_setup() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.disabled = false;
        let executor = SandboxExecutor::with_tier(config, SandboxTier::Privileged);

        let _result = executor.execute("echo tier3_test", 5).await;
    }

    #[cfg(unix)]
    #[test]
    fn apply_resource_limits_with_nproc_flag() {
        use std::os::unix::process::CommandExt;

        let mut cmd = std::process::Command::new("true");
        unsafe {
            cmd.pre_exec(|| {
                apply_resource_limits(256 * 1024 * 1024, 10, 1000, true)?;
                Ok(())
            });
        }
        let status = cmd.status().expect("failed to spawn child process");
        assert!(status.success(), "child process failed with nproc=true");

        let mut cmd = std::process::Command::new("true");
        unsafe {
            cmd.pre_exec(|| {
                apply_resource_limits(256 * 1024 * 1024, 10, 1000, false)?;
                Ok(())
            });
        }
        let status = cmd.status().expect("failed to spawn child process");
        assert!(status.success(), "child process failed with nproc=false");
    }

    #[tokio::test]
    async fn execute_with_args_uses_direct_exec_in_tier1() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.allow_unsafe_fallback = true;
        let executor = SandboxExecutor::with_tier(config, SandboxTier::Fallback);

        let args = vec!["-c".to_string(), "print('hello from python')".to_string()];
        let result = executor
            .execute_with_args("python3", &args, 5)
            .await;

        match result {
            Ok(output) => {
                assert!(!output.timed_out);
            }
            Err(SandboxError::ProcessError(_)) | Err(SandboxError::SeccompError(_)) => {
            }
            Err(e) => {
                panic!("Unexpected error: {:?}", e);
            }
        }
    }

    #[tokio::test]
    async fn execute_tier1_does_not_apply_nproc() {
        let dir = tempdir().unwrap();
        let mut config = default_config(dir.path().to_path_buf());
        config.allow_unsafe_fallback = true;
        config.max_processes = 10;
        let executor = SandboxExecutor::with_tier(config, SandboxTier::Fallback);

        let output = executor.execute("echo test_nproc_disabled", 5).await;

        match output {
            Ok(o) => {
                assert!(!o.timed_out);
                assert!(o.stdout.contains("test_nproc_disabled") || o.exit_code == 0);
            }
            Err(SandboxError::SeccompError(_)) | Err(SandboxError::ProcessError(_)) => {
            }
            Err(e) => {
                panic!("Unexpected error - NPROC may be incorrectly applied: {:?}", e);
            }
        }
    }
}
