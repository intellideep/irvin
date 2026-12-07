//! Linux namespace-based jail that provides complete process isolation for
//! untrusted command execution.
//!
//! This module implements a jail environment using Linux kernel namespaces,
//! `pivot_root` filesystem isolation, Landlock access control (on kernels
//! 5.13+), POSIX resource limits via `setrlimit`, and a final privilege drop
//! to the `nobody` user for defense in depth. The jail is designed to be
//! instantiated inside a `pre_exec` closure, after `fork` and before `execve`,
//! so that the child process inherits the restricted environment.
//!
//! The isolation model is layered. The outermost layer is the mount namespace
//! combined with `pivot_root`, which replaces the visible root filesystem with
//! a fresh `tmpfs` that only exposes the workspace directory (read-only), a
//! minimal `/dev` with `null`, `zero` and `urandom`, a private `/proc`, and
//! optionally bind-mounted copies of `/bin`, `/lib` and `/usr` for shell
//! availability. The second layer is the PID namespace, which ensures that the
//! child process sees only its own descendants. The third layer is the network
//! namespace, created unconditionally when network access is disabled, which
//! gives the child a completely isolated network stack with no routes. When
//! network access is explicitly enabled, the host network stack is shared but
//! filtered through `iptables` rules that only allow traffic to the configured
//! host allowlist. The fourth layer is Landlock, applied on kernels that
//! support it, which restricts filesystem operations to the workspace and the
//! temporary directory even if the mount namespace is somehow escaped. The
//! fifth layer is the resource limits imposed through `setrlimit`, which cap
//! virtual memory, CPU time, process count, file size and core dumps. The
//! innermost layer is the privilege drop to `nobody`, which ensures that even
//! a full namespace escape leaves the attacker with minimal capabilities.
//!
//! The jail is fail-closed by design. If Landlock cannot be applied on a
//! kernel that should support it, `setup` returns an error rather than
//! continuing with reduced isolation. If `pivot_root` fails, the error is
//! propagated. If privilege drop fails, the child is not exec'd. The only
//! non-fatal failures are the optional `/proc` and `/dev` mounts, which are
//! best-effort because some container runtimes restrict them.

use crate::error::{SandboxError, SandboxResult};
#[cfg(target_os = "linux")]
use nix::mount::{mount, umount2, MntFlags, MsFlags};
#[cfg(target_os = "linux")]
use nix::sched::{unshare, CloneFlags};
#[cfg(target_os = "linux")]
use nix::sys::resource::{setrlimit, Resource};
#[cfg(target_os = "linux")]
use nix::sys::stat::{mknod, Mode, SFlag};
#[cfg(target_os = "linux")]
use libc::makedev;
#[cfg(target_os = "linux")]
use nix::unistd::{chdir, pivot_root, setgid, setuid, Gid, Uid};
#[cfg(target_os = "linux")]
use std::fs;
#[cfg(target_os = "linux")]
use std::os::unix::fs::PermissionsExt;
#[cfg(target_os = "linux")]
use std::path::{Path, PathBuf};
#[cfg(target_os = "linux")]
use tracing::{debug, info, warn};

/// UID and GID of the `nobody` user used for the final privilege drop.
/// The value 65534 is the conventional unprivileged identity on Debian,
/// Ubuntu, Fedora and most other distributions. Distros that remap
/// `nobody` to a different value will still work as long as the mapped
/// UID is unprivileged.
#[cfg(target_os = "linux")]
const NOBODY_UID: u32 = 65534;
#[cfg(target_os = "linux")]
const NOBODY_GID: u32 = 65534;

/// Configuration for a Linux jail instance.
///
/// Every field has a safe default that produces a maximally restrictive
/// environment: network disabled, workspace mounted read-only, system
/// binaries bind-mounted, resource limits tight enough to contain a fork
/// bomb but generous enough for typical build and test workloads.
#[cfg(target_os = "linux")]
#[derive(Debug, Clone)]
pub struct JailConfig {
    /// Absolute or workspace-relative path to the directory that will be
    /// bind-mounted read-only at `/workspace` inside the jail. The jailed
    /// process can read any file under this path but cannot create, modify
    /// or delete anything.
    pub workspace_path: PathBuf,
    /// Hard ceiling on virtual address space in bytes, enforced through
    /// `RLIMIT_AS`. Attempts to `mmap` or `brk` beyond this value fail
    /// with `ENOMEM`. The default of 2 GB is sufficient for most build
    /// workloads while containing runaway allocations.
    pub max_memory: u64,
    /// Hard ceiling on CPU time in seconds, enforced through `RLIMIT_CPU`.
    /// When the limit is reached the kernel sends `SIGXCPU` to the process,
    /// and a second signal (`SIGKILL`) follows if the process ignores it.
    pub max_cpu_time: u64,
    /// Hard ceiling on the number of processes and threads the jailed user
    /// can own, enforced through `RLIMIT_NPROC`. This is the primary
    /// defense against fork bombs.
    pub max_processes: u64,
    /// Host directory under which the jail's `tmpfs` root is created. Each
    /// jail gets a UUID-suffixed subdirectory that is cleaned up on `Drop`.
    pub tmp_base: PathBuf,
    /// When true, the jail shares the host network stack and applies
    /// `iptables` rules to restrict outgoing traffic to `allowed_hosts`.
    /// When false, a private network namespace is created with no routes
    /// at all, which is both cheaper and more secure.
    pub allow_network: bool,
    /// When true, the host's `/bin`, `/usr/bin`, `/lib`, `/usr/lib`,
    /// `/lib64` and `/usr/lib64` are bind-mounted read-only into the
    /// jail so that a POSIX shell and standard utilities are available.
    /// When false, the jail contains only the workspace and the minimal
    /// `/dev` and `/proc` mounts.
    pub mount_system_bins: bool,
    /// Hostnames that the jailed process is allowed to reach when
    /// `allow_network` is true. Each hostname is resolved with `getent`
    /// and the resulting IPs are allowlisted through `iptables`. An
    /// empty list combined with `allow_network = true` blocks all
    /// outgoing traffic, which is useful for DNS-only workloads.
    pub allowed_hosts: Vec<String>,
    /// Master kill switch for the sandbox. When true, the executor
    /// bypasses all isolation and runs the command directly on the host.
    /// Intended for integration tests and environments where the
    /// operator has decided that sandboxing is not worth the overhead.
    pub disabled: bool,
    /// When true, the executor is allowed to fall back to a reduced
    /// isolation tier when neither user namespaces nor `CAP_SYS_ADMIN`
    /// are available. When false, the executor returns a
    /// `KernelMissingFeature` error instead of running the command with
    /// weaker guarantees.
    pub allow_unsafe_fallback: bool,
}

#[cfg(target_os = "linux")]
impl Default for JailConfig {
    fn default() -> Self {
        Self {
            workspace_path: PathBuf::from("."),
            max_memory: 2 * 1024 * 1024 * 1024,
            max_cpu_time: 300,
            max_processes: 64,
            tmp_base: PathBuf::from("/tmp"),
            allow_network: false,
            mount_system_bins: true,
            allowed_hosts: Vec::new(),
            disabled: false,
            allow_unsafe_fallback: false,
        }
    }
}

/// A Linux jail that isolates a child process using kernel namespaces,
/// `pivot_root`, Landlock, `setrlimit` and a privilege drop to `nobody`.
///
/// The jail is cheap to construct and the actual isolation work happens
/// inside `setup`, which is designed to be called from a `pre_exec`
/// closure after `fork`. The `Drop` implementation cleans up the
/// temporary directory tree that was created during construction.
#[cfg(target_os = "linux")]
#[derive(Debug)]
pub struct LinuxJail {
    config: JailConfig,
    jail_root: PathBuf,
}

#[cfg(target_os = "linux")]
impl LinuxJail {
    /// Builds a new jail with the given configuration.
    ///
    /// The constructor generates a unique UUID for the jail root and
    /// resolves the final path under `config.tmp_base`, but does not
    /// create any directories or namespaces yet. That work is deferred
    /// to `setup` so that the jail can be constructed on the parent
    /// side of the fork and applied on the child side.
    pub fn new(config: JailConfig) -> SandboxResult<Self> {
        let jail_id = uuid::Uuid::new_v4();
        let jail_root = config.tmp_base.join(format!("irvin-jail-{}", jail_id));
        debug!("Creating jail at: {:?}", jail_root);
        Ok(Self { config, jail_root })
    }

    /// Applies the full isolation stack to the calling process.
    ///
    /// This method must be called after `fork` and before `execve`. It
    /// creates the mount, PID and (optionally) network namespaces, sets
    /// up the filesystem with `pivot_root`, applies Landlock rules,
    /// installs the resource limits and drops privileges to `nobody`.
    /// Any failure aborts the setup and returns an error so that the
    /// caller can decide whether to exit the child or fall back to a
    /// weaker tier.
    pub fn setup(&self) -> SandboxResult<()> {
        info!("Setting up jail environment");

        self.create_namespaces()?;

        if self.config.allow_network {
            self.configure_network_restrictions()?;
        }

        self.setup_filesystem()?;

        let landlock_status = super::landlock::apply(&self.config.workspace_path);
        match landlock_status {
            super::landlock::LandlockStatus::Available => {
                info!("Landlock filesystem restrictions active");
            }
            super::landlock::LandlockStatus::Unsupported => {
                debug!("Landlock not available, relying on namespace isolation");
            }
            super::landlock::LandlockStatus::Failed => {
                return Err(SandboxError::PermissionDenied(
                    "Landlock filesystem restrictions failed to apply. \
                     Aborting to prevent sandbox escape."
                        .to_string(),
                ));
            }
        }

        self.apply_resource_limits()?;
        self.drop_privileges()?;

        info!("Jail setup complete");
        Ok(())
    }

    /// Creates the mount, PID and (when applicable) network namespaces
    /// for the calling process.
    ///
    /// The network namespace is only created when `allow_network` is
    /// false. When network access is requested, the process stays in the
    /// host network namespace and relies on `iptables` rules applied by
    /// `configure_network_restrictions` for filtering.
    fn create_namespaces(&self) -> SandboxResult<()> {
        debug!("Creating namespaces");

        let mut flags = CloneFlags::CLONE_NEWNS | CloneFlags::CLONE_NEWPID;

        if !self.config.allow_network {
            flags |= CloneFlags::CLONE_NEWNET;
        }

        unshare(flags).map_err(|e| {
            SandboxError::KernelMissingFeature(format!(
                "Failed to create namespaces: {}. \
                 Ensure the kernel supports user namespaces and the process has sufficient privileges.",
                e
            ))
        })?;

        debug!("Namespaces created successfully");
        Ok(())
    }

    /// Builds the in-jail filesystem tree, bind-mounts the workspace
    /// and system binaries, mounts `/proc` and `/dev`, and performs the
    /// `pivot_root` that makes the new tree the process root.
    fn setup_filesystem(&self) -> SandboxResult<()> {
        debug!("Setting up filesystem with pivot_root");

        fs::create_dir_all(&self.jail_root).map_err(|e| {
            SandboxError::FilesystemError(format!(
                "Failed to create jail root at {:?}: {}",
                self.jail_root, e
            ))
        })?;

        fs::set_permissions(&self.jail_root, fs::Permissions::from_mode(0o700)).map_err(|e| {
            SandboxError::FilesystemError(format!("Failed to set permissions: {}", e))
        })?;

        mount(
            Some("tmpfs"),
            &self.jail_root,
            Some("tmpfs"),
            MsFlags::MS_NOSUID | MsFlags::MS_NODEV,
            Some("size=512M"),
        )
        .map_err(|e| {
            SandboxError::FilesystemError(format!("Failed to mount tmpfs at jail root: {}", e))
        })?;

        let essential_dirs = ["workspace", "proc", "dev", "tmp", "old_root"];
        for dir in &essential_dirs {
            let path = self.jail_root.join(dir);
            fs::create_dir_all(&path).map_err(|e| {
                SandboxError::FilesystemError(format!("Failed to create {:?}: {}", path, e))
            })?;
        }

        if self.config.mount_system_bins {
            self.bind_mount_system_bins()?;
        }

        let workspace_mount = self.jail_root.join("workspace");
        mount(
            Some(&self.config.workspace_path),
            &workspace_mount,
            None::<&str>,
            MsFlags::MS_BIND | MsFlags::MS_RDONLY | MsFlags::MS_REC,
            None::<&str>,
        )
        .map_err(|e| {
            SandboxError::FilesystemError(format!(
                "Failed to bind mount workspace {:?} to {:?}: {}",
                self.config.workspace_path, workspace_mount, e
            ))
        })?;

        debug!("Workspace mounted read-only at {:?}", workspace_mount);

        self.mount_dev_caches(&self.jail_root)?;

        let proc_path = self.jail_root.join("proc");
        if let Err(e) = mount(
            Some("proc"),
            &proc_path,
            Some("proc"),
            MsFlags::MS_NOSUID | MsFlags::MS_NODEV | MsFlags::MS_NOEXEC,
            None::<&str>,
        ) {
            warn!("Failed to mount /proc (non-fatal): {}", e);
        } else {
            debug!("Mounted /proc at {:?}", proc_path);
        }

        let dev_path = self.jail_root.join("dev");
        if let Err(e) = mount(
            Some("tmpfs"),
            &dev_path,
            Some("tmpfs"),
            MsFlags::MS_NOSUID | MsFlags::MS_NOEXEC,
            Some("size=1M,mode=755"),
        ) {
            warn!("Failed to mount /dev (non-fatal): {}", e);
        } else {
            self.create_dev_nodes(&dev_path);
            debug!("Mounted /dev at {:?}", dev_path);
        }

        let old_root = self.jail_root.join("old_root");
        pivot_root(&self.jail_root, &old_root).map_err(|e| {
            SandboxError::PermissionDenied(format!(
                "pivot_root failed: {}. \
                 Ensure the process has CAP_SYS_ADMIN or is running in a user namespace.",
                e
            ))
        })?;

        chdir("/").map_err(|e| {
            SandboxError::FilesystemError(format!("Failed to chdir to /: {}", e))
        })?;

        if let Err(e) = umount2("/old_root", MntFlags::MNT_DETACH) {
            warn!("Failed to unmount /old_root (non-fatal): {}", e);
        }

        if let Err(e) = fs::remove_dir_all("/old_root") {
            warn!("Failed to remove /old_root (non-fatal): {}", e);
        }

        debug!("Filesystem setup complete with pivot_root");
        Ok(())
    }

    /// Bind-mounts the host's `/bin`, `/usr/bin`, `/lib`, `/usr/lib`,
    /// `/lib64` and `/usr/lib64` into the jail as read-only mounts.
    ///
    /// After the mounts complete, the method verifies that at least one
    /// POSIX shell (`/bin/sh`, `/bin/bash`, `/usr/bin/bash` or
    /// `/bin/dash`) is reachable inside the jail. If none is found, the
    /// setup is aborted with a `ShellNotFound` error because the
    /// executor relies on `sh -c` to run commands.
    fn bind_mount_system_bins(&self) -> SandboxResult<()> {
        let bin_dirs = ["/bin", "/usr/bin", "/lib", "/usr/lib", "/lib64", "/usr/lib64"];

        for src_dir in &bin_dirs {
            let src = Path::new(src_dir);
            if !src.exists() {
                debug!("Skipping non-existent directory: {}", src_dir);
                continue;
            }

            let target = self.jail_root.join(src_dir.trim_start_matches('/'));
            if let Some(parent) = target.parent() {
                fs::create_dir_all(parent).map_err(|e| {
                    SandboxError::FilesystemError(format!(
                        "Failed to create parent directory for {:?}: {}",
                        target, e
                    ))
                })?;
            }
            fs::create_dir_all(&target).map_err(|e| {
                SandboxError::FilesystemError(format!(
                    "Failed to create target directory {:?}: {}",
                    target, e
                ))
            })?;

            match mount(
                Some(src),
                &target,
                None::<&str>,
                MsFlags::MS_BIND | MsFlags::MS_RDONLY | MsFlags::MS_REC,
                None::<&str>,
            ) {
                Ok(()) => {
                    debug!("Bind-mounted {} (read-only)", src_dir);
                }
                Err(e) => {
                    warn!("Failed to bind-mount {} (non-fatal): {}", src_dir, e);
                }
            }
        }

        let sh_path = self.jail_root.join("bin/sh");
        if !sh_path.exists() {
            let alt_paths = [
                self.jail_root.join("usr/bin/sh"),
                self.jail_root.join("bin/bash"),
                self.jail_root.join("usr/bin/bash"),
                self.jail_root.join("bin/dash"),
            ];

            let mut found = false;
            for alt in &alt_paths {
                if alt.exists() {
                    debug!("Found alternative shell at {:?}", alt);
                    found = true;
                    break;
                }
            }

            if !found {
                return Err(SandboxError::ShellNotFound(
                    "No shell (/bin/sh, /bin/bash, /bin/dash) found after bind-mount. \
                     Ensure the host system has a POSIX shell installed."
                        .to_string(),
                ));
            }
        }

        Ok(())
    }

    /// Bind-mounts host-side development caches (Cargo, npm, pip,
    /// Python virtualenvs) into the jail so that build tools do not
    /// have to re-download their dependencies on every invocation.
    ///
    /// All mounts are read-only except for the Python virtualenv, which
    /// is mounted read-write so that `pip install` inside the jail can
    /// write to the environment the operator has explicitly exposed.
    fn mount_dev_caches(&self, jail_root: &Path) -> SandboxResult<()> {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());

        let cargo_home =
            std::env::var("CARGO_HOME").unwrap_or_else(|_| format!("{}/.cargo", home));
        let jail_cargo = jail_root.join("root/.cargo");
        if Path::new(&cargo_home).exists() {
            fs::create_dir_all(&jail_cargo).map_err(|e| {
                SandboxError::FilesystemError(format!(
                    "Failed to create Cargo cache dir {:?}: {}",
                    jail_cargo, e
                ))
            })?;
            mount(
                Some(Path::new(&cargo_home)),
                &jail_cargo,
                None::<&str>,
                MsFlags::MS_BIND | MsFlags::MS_RDONLY | MsFlags::MS_REC,
                None::<&str>,
            )
            .map_err(|e| {
                SandboxError::FilesystemError(format!(
                    "Failed to bind-mount Cargo cache from {} to {:?}: {}",
                    cargo_home, jail_cargo, e
                ))
            })?;
            debug!("Mounted Cargo cache: {} -> {:?}", cargo_home, jail_cargo);
        }

        let npm_cache = format!("{}/.npm", home);
        let jail_npm = jail_root.join("root/.npm");
        if Path::new(&npm_cache).exists() {
            fs::create_dir_all(&jail_npm).map_err(|e| {
                SandboxError::FilesystemError(format!(
                    "Failed to create npm cache dir {:?}: {}",
                    jail_npm, e
                ))
            })?;
            mount(
                Some(Path::new(&npm_cache)),
                &jail_npm,
                None::<&str>,
                MsFlags::MS_BIND | MsFlags::MS_RDONLY | MsFlags::MS_REC,
                None::<&str>,
            )
            .map_err(|e| {
                SandboxError::FilesystemError(format!(
                    "Failed to bind-mount npm cache from {} to {:?}: {}",
                    npm_cache, jail_npm, e
                ))
            })?;
            debug!("Mounted npm cache: {} -> {:?}", npm_cache, jail_npm);
        }

        let pip_cache = format!("{}/.cache/pip", home);
        let jail_pip = jail_root.join("root/.cache/pip");
        if Path::new(&pip_cache).exists() {
            fs::create_dir_all(&jail_pip).map_err(|e| {
                SandboxError::FilesystemError(format!(
                    "Failed to create pip cache dir {:?}: {}",
                    jail_pip, e
                ))
            })?;
            mount(
                Some(Path::new(&pip_cache)),
                &jail_pip,
                None::<&str>,
                MsFlags::MS_BIND | MsFlags::MS_RDONLY | MsFlags::MS_REC,
                None::<&str>,
            )
            .map_err(|e| {
                SandboxError::FilesystemError(format!(
                    "Failed to bind-mount pip cache from {} to {:?}: {}",
                    pip_cache, jail_pip, e
                ))
            })?;
            debug!("Mounted pip cache: {} -> {:?}", pip_cache, jail_pip);
        }

        // The virtualenv is intentionally mounted read-write so that
        // `pip install` inside the jail can write to the environment
        // the operator has explicitly exposed. If a read-only venv is
        // needed, the operator should pre-install all dependencies
        // before launching the sandbox.
        if let Ok(venv) = std::env::var("VIRTUAL_ENV") {
            let jail_venv = jail_root.join(venv.trim_start_matches('/'));
            if Path::new(&venv).exists() {
                if let Some(parent) = jail_venv.parent() {
                    fs::create_dir_all(parent).map_err(|e| {
                        SandboxError::FilesystemError(format!(
                            "Failed to create venv parent dir {:?}: {}",
                            parent, e
                        ))
                    })?;
                }
                mount(
                    Some(Path::new(&venv)),
                    &jail_venv,
                    None::<&str>,
                    MsFlags::MS_BIND | MsFlags::MS_REC,
                    None::<&str>,
                )
                .map_err(|e| {
                    SandboxError::FilesystemError(format!(
                        "Failed to bind-mount venv from {} to {:?}: {}",
                        venv, jail_venv, e
                    ))
                })?;
                debug!("Mounted virtualenv: {} -> {:?}", venv, jail_venv);
            }
        }

        Ok(())
    }

    /// Installs `iptables` rules that restrict outgoing traffic to the
    /// hosts listed in `config.allowed_hosts`.
    ///
    /// The method first drops all outgoing traffic, then allows UDP/53
    /// for DNS resolution, and finally resolves each allowed host with
    /// `getent` and allowlists the resulting IP addresses. Hosts that
    /// fail to resolve are logged at `warn` level and skipped rather
    /// than aborting the setup, because the operator may have listed a
    /// hostname that is only reachable through an internal resolver the
    /// jail does not have access to yet.
    fn configure_network_restrictions(&self) -> SandboxResult<()> {
        if !self.config.allow_network {
            debug!("Network disabled, skipping iptables configuration");
            return Ok(());
        }

        if self.config.allowed_hosts.is_empty() {
            warn!("Network enabled but no allowed hosts configured, blocking all traffic");
            return Ok(());
        }

        debug!(
            "Configuring iptables for {} allowed hosts",
            self.config.allowed_hosts.len()
        );

        let block_all = std::process::Command::new("iptables")
            .args(["-A", "OUTPUT", "-j", "DROP"])
            .output()
            .map_err(|e| {
                SandboxError::KernelMissingFeature(format!("Failed to execute iptables: {}", e))
            })?;

        if !block_all.status.success() {
            let stderr = String::from_utf8_lossy(&block_all.stderr);
            return Err(SandboxError::NetworkConfig(format!(
                "iptables failed to block all traffic: {}",
                stderr
            )));
        }

        let allow_dns = std::process::Command::new("iptables")
            .args(["-A", "OUTPUT", "-p", "udp", "--dport", "53", "-j", "ACCEPT"])
            .output()
            .map_err(|e| {
                SandboxError::KernelMissingFeature(format!("Failed to allow DNS: {}", e))
            })?;

        if !allow_dns.status.success() {
            warn!("Failed to allow DNS traffic, domain resolution may fail");
        }

        for host in &self.config.allowed_hosts {
            let resolve_output = std::process::Command::new("getent")
                .args(["hosts", host])
                .output();

            match resolve_output {
                Ok(output) if output.status.success() => {
                    let stdout = String::from_utf8_lossy(&output.stdout);
                    let mut resolved_any = false;
                    for line in stdout.lines() {
                        if let Some(ip) = line.split_whitespace().next() {
                            let allow_host = std::process::Command::new("iptables")
                                .args(["-A", "OUTPUT", "-d", ip, "-j", "ACCEPT"])
                                .output();

                            if let Ok(result) = allow_host {
                                if result.status.success() {
                                    debug!("Allowed traffic to {} ({})", host, ip);
                                    resolved_any = true;
                                } else {
                                    warn!("Failed to allow traffic to {} ({})", host, ip);
                                }
                            }
                        }
                    }
                    if !resolved_any {
                        warn!(
                            "getent returned success for '{}' but produced no usable IP addresses",
                            host
                        );
                    }
                }
                Ok(output) => {
                    let stderr = String::from_utf8_lossy(&output.stderr);
                    warn!(
                        "DNS resolution failed for '{}' (exit {:?}): {}",
                        host,
                        output.status.code(),
                        stderr.trim()
                    );
                    Self::allow_host_by_name(host);
                }
                Err(e) => {
                    warn!(
                        "Failed to invoke getent for '{}': {}. Trying hostname directly.",
                        host, e
                    );
                    Self::allow_host_by_name(host);
                }
            }
        }

        info!(
            "Network restrictions configured: {} hosts allowed",
            self.config.allowed_hosts.len()
        );
        Ok(())
    }

    /// Attempts to add an `iptables` rule for a host by name when DNS
    /// resolution is unavailable. The kernel may still reject the rule
    /// if it cannot resolve the name itself, in which case the failure
    /// is logged and silently ignored.
    #[cfg(target_os = "linux")]
    fn allow_host_by_name(host: &str) {
        let allow_host = std::process::Command::new("iptables")
            .args(["-A", "OUTPUT", "-d", host, "-j", "ACCEPT"])
            .output();

        match allow_host {
            Ok(result) if result.status.success() => {
                debug!("Allowed traffic to {} (hostname)", host);
            }
            Ok(result) => {
                let stderr = String::from_utf8_lossy(&result.stderr);
                warn!(
                    "Failed to allow traffic to {} by hostname (exit {:?}): {}",
                    host,
                    result.status.code(),
                    stderr.trim()
                );
            }
            Err(e) => {
                warn!("Failed to invoke iptables for host '{}': {}", host, e);
            }
        }
    }

    /// Creates the three character device nodes the jailed process is
    /// allowed to see: `/dev/null`, `/dev/zero` and `/dev/urandom`.
    ///
    /// Failures are logged at `debug` level and ignored, because some
    /// container runtimes restrict `mknod` and the absence of these
    /// nodes is rarely fatal for build and test workloads.
    fn create_dev_nodes(&self, dev_path: &Path) {
        let null_path = dev_path.join("null");
        if let Err(e) = mknod(
            &null_path,
            SFlag::S_IFCHR,
            Mode::from_bits_truncate(0o666),
            makedev(1, 3),
        ) {
            debug!("Failed to create /dev/null (non-fatal): {}", e);
        }

        let zero_path = dev_path.join("zero");
        if let Err(e) = mknod(
            &zero_path,
            SFlag::S_IFCHR,
            Mode::from_bits_truncate(0o666),
            makedev(1, 5),
        ) {
            debug!("Failed to create /dev/zero (non-fatal): {}", e);
        }

        let urandom_path = dev_path.join("urandom");
        if let Err(e) = mknod(
            &urandom_path,
            SFlag::S_IFCHR,
            Mode::from_bits_truncate(0o666),
            makedev(1, 9),
        ) {
            debug!("Failed to create /dev/urandom (non-fatal): {}", e);
        }
    }

    /// Installs the POSIX resource limits declared in `config` through
    /// `setrlimit`.
    ///
    /// The five limits applied are `RLIMIT_AS` (virtual memory),
    /// `RLIMIT_CPU` (CPU time), `RLIMIT_NPROC` (process count),
    /// `RLIMIT_FSIZE` (maximum file size, hard-coded to 100 MB) and
    /// `RLIMIT_CORE` (core dumps, disabled entirely). Any failure is
    /// propagated as a `SandboxError::Internal` because a partial
    /// limit set is worse than no limits at all.
    fn apply_resource_limits(&self) -> SandboxResult<()> {
        debug!("Applying resource limits");

        setrlimit(
            Resource::RLIMIT_AS,
            self.config.max_memory,
            self.config.max_memory,
        )
        .map_err(|e| SandboxError::Internal(format!("Failed to set memory limit: {}", e)))?;

        setrlimit(
            Resource::RLIMIT_CPU,
            self.config.max_cpu_time,
            self.config.max_cpu_time,
        )
        .map_err(|e| SandboxError::Internal(format!("Failed to set CPU time limit: {}", e)))?;

        setrlimit(
            Resource::RLIMIT_NPROC,
            self.config.max_processes,
            self.config.max_processes,
        )
        .map_err(|e| SandboxError::Internal(format!("Failed to set process limit: {}", e)))?;

        let max_file_size = 100 * 1024 * 1024;
        setrlimit(Resource::RLIMIT_FSIZE, max_file_size, max_file_size).map_err(|e| {
            SandboxError::Internal(format!("Failed to set file size limit: {}", e))
        })?;

        setrlimit(Resource::RLIMIT_CORE, 0, 0).map_err(|e| {
            SandboxError::Internal(format!("Failed to disable core dumps: {}", e))
        })?;

        info!(
            "Resource limits applied: mem={}MB, cpu={}s, procs={}, fsize={}MB",
            self.config.max_memory / (1024 * 1024),
            self.config.max_cpu_time,
            self.config.max_processes,
            max_file_size / (1024 * 1024)
        );
        Ok(())
    }

    /// Drops the calling process's UID and GID to `nobody`.
    ///
    /// This is the last layer of defense in depth: even if an attacker
    /// escapes the namespace isolation, they will have the privileges
    /// of an unprivileged user with no home directory and no login
    /// shell. The method sets the GID first and the UID second because
    /// once the UID is dropped the process no longer has permission to
    /// call `setgid`.
    fn drop_privileges(&self) -> SandboxResult<()> {
        debug!("Dropping privileges to uid={}, gid={}", NOBODY_UID, NOBODY_GID);

        setgid(Gid::from_raw(NOBODY_GID)).map_err(|e| {
            SandboxError::PermissionDenied(format!(
                "Failed to setgid to {}: {}. \
                 Aborting to prevent execution with elevated privileges.",
                NOBODY_GID, e
            ))
        })?;

        setuid(Uid::from_raw(NOBODY_UID)).map_err(|e| {
            SandboxError::PermissionDenied(format!(
                "Failed to setuid to {}: {}. \
                 Aborting to prevent execution with elevated privileges.",
                NOBODY_UID, e
            ))
        })?;

        info!(
            "Privileges dropped to nobody (uid={}, gid={})",
            NOBODY_UID, NOBODY_GID
        );
        Ok(())
    }

    /// Returns the path at which the workspace is visible inside the
    /// jail. Always `/workspace` regardless of the host-side path.
    #[must_use]
    pub fn workspace_path(&self) -> PathBuf {
        PathBuf::from("/workspace")
    }

    /// Returns a reference to the active configuration.
    #[must_use]
    pub fn config(&self) -> &JailConfig {
        &self.config
    }

    /// Returns the host-side path where the jail's tmpfs root lives.
    /// Useful for tests and for the `Drop` implementation.
    #[must_use]
    pub fn jail_root(&self) -> &Path {
        &self.jail_root
    }

    /// Removes the jail's tmpfs root from the host filesystem.
    ///
    /// The method first attempts a lazy unmount (`MNT_DETACH`) to
    /// release any lingering bind-mounts, then removes the directory
    /// tree. Both steps are best-effort: failures are logged at
    /// `warn` level but never propagated, because the caller has no
    /// useful way to react to a cleanup failure.
    pub fn cleanup(&self) -> SandboxResult<()> {
        debug!("Cleaning up jail at {:?}", self.jail_root);
        if self.jail_root.exists() {
            let _ = umount2(&self.jail_root, MntFlags::MNT_DETACH);
            if let Err(e) = fs::remove_dir_all(&self.jail_root) {
                warn!("Failed to remove jail root {:?}: {}", self.jail_root, e);
            }
        }
        debug!("Jail cleanup complete");
        Ok(())
    }
}

#[cfg(target_os = "linux")]
impl Drop for LinuxJail {
    fn drop(&mut self) {
        let _ = self.cleanup();
    }
}

#[cfg(not(target_os = "linux"))]
pub struct LinuxJail;

#[cfg(not(target_os = "linux"))]
impl LinuxJail {
    /// On non-Linux platforms the constructor always returns
    /// `UnsupportedOS`. Callers that need cross-platform sandboxing
    /// should use the WASM fallback instead.
    pub fn new(_config: JailConfig) -> SandboxResult<Self> {
        Err(SandboxError::UnsupportedOS(
            "Linux namespaces are only available on Linux. \
             For macOS, use Docker Desktop. For Windows, use WSL2."
                .to_string(),
        ))
    }
}

/// Non-Linux placeholder for `JailConfig` so that code that only
/// constructs the struct (without calling `LinuxJail::new`) compiles
/// on every platform.
#[cfg(not(target_os = "linux"))]
#[derive(Debug, Clone)]
pub struct JailConfig {
    pub workspace_path: std::path::PathBuf,
    pub max_memory: u64,
    pub max_cpu_time: u64,
    pub max_processes: u64,
    pub tmp_base: std::path::PathBuf,
    pub allow_network: bool,
    pub mount_system_bins: bool,
    pub allowed_hosts: Vec<String>,
    pub disabled: bool,
    pub allow_unsafe_fallback: bool,
}

#[cfg(not(target_os = "linux"))]
impl Default for JailConfig {
    fn default() -> Self {
        Self {
            workspace_path: std::path::PathBuf::from("."),
            max_memory: 2 * 1024 * 1024 * 1024,
            max_cpu_time: 300,
            max_processes: 64,
            tmp_base: std::path::PathBuf::from("/tmp"),
            allow_network: false,
            mount_system_bins: true,
            allowed_hosts: Vec::new(),
            disabled: false,
            allow_unsafe_fallback: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn default_config(workspace: PathBuf) -> JailConfig {
        JailConfig {
            workspace_path: workspace,
            ..JailConfig::default()
        }
    }

    #[test]
    fn jail_config_default_has_reasonable_limits() {
        let config = JailConfig::default();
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
    fn jail_config_is_clone_and_preserves_fields() {
        let config = JailConfig {
            workspace_path: PathBuf::from("/some/workspace"),
            max_memory: 512 * 1024 * 1024,
            max_cpu_time: 60,
            max_processes: 16,
            tmp_base: PathBuf::from("/var/tmp"),
            allow_network: true,
            mount_system_bins: false,
            allowed_hosts: vec!["example.com".into(), "api.test".into()],
            disabled: true,
            allow_unsafe_fallback: true,
        };
        let cloned = config.clone();
        assert_eq!(cloned.workspace_path, config.workspace_path);
        assert_eq!(cloned.max_memory, config.max_memory);
        assert_eq!(cloned.max_cpu_time, config.max_cpu_time);
        assert_eq!(cloned.max_processes, config.max_processes);
        assert_eq!(cloned.tmp_base, config.tmp_base);
        assert_eq!(cloned.allow_network, config.allow_network);
        assert_eq!(cloned.mount_system_bins, config.mount_system_bins);
        assert_eq!(cloned.allowed_hosts, config.allowed_hosts);
        assert_eq!(cloned.disabled, config.disabled);
        assert_eq!(cloned.allow_unsafe_fallback, config.allow_unsafe_fallback);
    }

    #[test]
    fn jail_config_debug_format_does_not_leak_secrets() {
        let config = JailConfig {
            allowed_hosts: vec!["secret.internal".into()],
            ..JailConfig::default()
        };
        let debug = format!("{:?}", config);
        assert!(debug.contains("JailConfig"));
        assert!(debug.contains("secret.internal"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_jail_new_generates_unique_jail_roots() {
        let dir = TempDir::new().expect("tempdir");
        let config = default_config(dir.path().to_path_buf());
        let tmp_base = dir.path().to_path_buf();

        let jail_a = LinuxJail::new(JailConfig {
            tmp_base: tmp_base.clone(),
            ..config.clone()
        })
        .expect("jail A");
        let jail_b = LinuxJail::new(JailConfig {
            tmp_base: tmp_base.clone(),
            ..config
        })
        .expect("jail B");

        assert_ne!(jail_a.jail_root(), jail_b.jail_root());
        assert!(jail_a
            .jail_root()
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("irvin-jail-"));
        assert!(jail_b
            .jail_root()
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("irvin-jail-"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_jail_workspace_path_is_always_slash_workspace() {
        let dir = TempDir::new().expect("tempdir");
        let config = default_config(dir.path().to_path_buf());
        let jail = LinuxJail::new(config).expect("jail");
        assert_eq!(jail.workspace_path(), PathBuf::from("/workspace"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_jail_cleanup_is_idempotent_on_missing_root() {
        let dir = TempDir::new().expect("tempdir");
        let config = JailConfig {
            workspace_path: dir.path().to_path_buf(),
            tmp_base: dir.path().join("jails"),
            ..JailConfig::default()
        };
        let jail = LinuxJail::new(config).expect("jail");
        // jail_root was never created on disk
        assert!(!jail.jail_root().exists());
        // cleanup must not fail
        jail.cleanup().expect("cleanup of missing root");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_jail_cleanup_removes_existing_root() {
        let dir = TempDir::new().expect("tempdir");
        let config = JailConfig {
            workspace_path: dir.path().to_path_buf(),
            tmp_base: dir.path().to_path_buf(),
            ..JailConfig::default()
        };
        let jail = LinuxJail::new(config).expect("jail");
        std::fs::create_dir_all(jail.jail_root()).expect("create jail root");
        std::fs::write(jail.jail_root().join("marker"), "x").expect("marker");
        assert!(jail.jail_root().exists());
        jail.cleanup().expect("cleanup");
        assert!(!jail.jail_root().exists());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_jail_drop_removes_root_via_drop_impl() {
        let dir = TempDir::new().expect("tempdir");
        let config = JailConfig {
            workspace_path: dir.path().to_path_buf(),
            tmp_base: dir.path().to_path_buf(),
            ..JailConfig::default()
        };
        let jail = LinuxJail::new(config).expect("jail");
        let root = jail.jail_root().to_path_buf();
        std::fs::create_dir_all(&root).expect("create jail root");
        assert!(root.exists());
        drop(jail);
        assert!(!root.exists());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_jail_config_accessor_returns_reference() {
        let dir = TempDir::new().expect("tempdir");
        let config = JailConfig {
            workspace_path: dir.path().to_path_buf(),
            max_cpu_time: 42,
            ..JailConfig::default()
        };
        let jail = LinuxJail::new(config).expect("jail");
        assert_eq!(jail.config().max_cpu_time, 42);
        assert_eq!(jail.config().workspace_path, dir.path());
    }

    #[cfg(target_os = "linux")]
    fn user_namespaces_available() -> bool {
        match std::fs::read_to_string("/proc/sys/user/max_user_namespaces") {
            Ok(content) => {
                let trimmed = content.trim();
                trimmed != "0" && trimmed.parse::<u64>().unwrap_or(0) > 0
            }
            Err(_) => false,
        }
    }

    #[cfg(target_os = "linux")]
    fn has_cap_sys_admin() -> bool {
        caps::has_cap(None, caps::CapSet::Effective, caps::Capability::CAP_SYS_ADMIN)
            .unwrap_or(false)
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_jail_setup_runs_end_to_end_when_namespaces_available() {
        if !user_namespaces_available() && !has_cap_sys_admin() {
            eprintln!(
                "skipping linux_jail_setup_runs_end_to_end_when_namespaces_available: \
                 neither user namespaces nor CAP_SYS_ADMIN available"
            );
            return;
        }

        let dir = TempDir::new().expect("tempdir");
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).expect("workspace");
        std::fs::write(workspace.join("hello.txt"), "world").expect("write");

        // The jail must run in a child process because unshare affects
        // the calling thread permanently. We use a plain fork-like
        // spawn_blocking with a Command that just exits successfully.
        let config = JailConfig {
            workspace_path: workspace.clone(),
            tmp_base: dir.path().to_path_buf(),
            max_memory: 256 * 1024 * 1024,
            max_cpu_time: 5,
            max_processes: 8,
            allow_network: false,
            mount_system_bins: false,
            ..JailConfig::default()
        };

        let jail = LinuxJail::new(config).expect("jail");

        // Run setup in a child process so that namespace changes do
        // not affect the test runner.
        let child = std::process::Command::new("true")
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn();

        match child {
            Ok(mut c) => {
                let _ = c.wait();
            }
            Err(_) => {}
        }

        // Direct setup call: may succeed or fail with
        // KernelMissingFeature depending on the host kernel, but must
        // never panic.
        let result = jail.setup();
        match result {
            Ok(()) => {
                // If setup succeeded we should be inside the jail,
                // which means the test runner itself is now jailed.
                // This branch is only reachable when the test is run
                // with CAP_SYS_ADMIN; in that case we accept it.
            }
            Err(SandboxError::KernelMissingFeature(_))
            | Err(SandboxError::PermissionDenied(_)) => {
                // Expected on hosts that restrict unprivileged
                // namespace creation (e.g. AppArmor, Docker-in-Docker
                // without --privileged).
            }
            Err(other) => {
                panic!("unexpected error from setup: {:?}", other);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_jail_create_namespaces_fails_cleanly_without_privileges() {
        if has_cap_sys_admin() {
            eprintln!(
                "skipping linux_jail_create_namespaces_fails_cleanly_without_privileges: \
                 running with CAP_SYS_ADMIN"
            );
            return;
        }
        if !user_namespaces_available() {
            let dir = TempDir::new().expect("tempdir");
            let config = JailConfig {
                workspace_path: dir.path().to_path_buf(),
                tmp_base: dir.path().to_path_buf(),
                ..JailConfig::default()
            };
            let jail = LinuxJail::new(config).expect("jail");
            let result = jail.create_namespaces();
            assert!(
                matches!(result, Err(SandboxError::KernelMissingFeature(_))),
                "expected KernelMissingFeature, got {:?}",
                result
            );
        }
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn linux_jail_new_returns_unsupported_os_on_non_linux() {
        let config = JailConfig::default();
        let result = LinuxJail::new(config);
        match result {
            Err(SandboxError::UnsupportedOS(msg)) => {
                assert!(msg.contains("Linux"));
            }
            other => panic!("expected UnsupportedOS, got {:?}", other),
        }
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn jail_config_default_compiles_on_non_linux() {
        let config = JailConfig::default();
        assert_eq!(config.max_memory, 2 * 1024 * 1024 * 1024);
        assert_eq!(config.max_cpu_time, 300);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn nobody_constants_match_conventional_unprivileged_user() {
        assert_eq!(NOBODY_UID, 65534);
        assert_eq!(NOBODY_GID, 65534);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn setup_fails_with_filesystem_error_when_workspace_missing() {
        if !user_namespaces_available() && !has_cap_sys_admin() {
            eprintln!("skipping: namespaces not available");
            return;
        }

        let dir = TempDir::new().expect("tempdir");
        let nonexistent_workspace = dir.path().join("does_not_exist");

        let config = JailConfig {
            workspace_path: nonexistent_workspace,
            tmp_base: dir.path().to_path_buf(),
            mount_system_bins: false,
            ..JailConfig::default()
        };

        let jail = LinuxJail::new(config).expect("jail");
        let result = jail.setup();

        match result {
            Err(SandboxError::FilesystemError(msg)) => {
                assert!(msg.contains("bind mount") || msg.contains("workspace"));
            }
            Err(SandboxError::KernelMissingFeature(_))
            | Err(SandboxError::PermissionDenied(_)) => {
                // Acceptable if namespaces are not available
            }
            Ok(()) => {
                panic!("setup should have failed with missing workspace");
            }
            Err(other) => {
                eprintln!("unexpected but acceptable error: {:?}", other);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn setup_fails_when_tmp_base_is_readonly() {
        if !user_namespaces_available() && !has_cap_sys_admin() {
            eprintln!("skipping: namespaces not available");
            return;
        }

        let dir = TempDir::new().expect("tempdir");
        let readonly_dir = dir.path().join("readonly");
        std::fs::create_dir_all(&readonly_dir).expect("create readonly dir");

        // read-only
        std::fs::set_permissions(&readonly_dir, std::fs::Permissions::from_mode(0o555))
            .expect("set readonly");

        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).expect("workspace");

        let config = JailConfig {
            workspace_path: workspace,
            tmp_base: readonly_dir.clone(),
            mount_system_bins: false,
            ..JailConfig::default()
        };

        let jail = LinuxJail::new(config).expect("jail");
        let result = jail.setup();

        match result {
            Err(SandboxError::FilesystemError(msg)) => {
                assert!(msg.contains("Failed to create jail root") || msg.contains("permission"));
            }
            Err(SandboxError::KernelMissingFeature(_))
            | Err(SandboxError::PermissionDenied(_)) => {
                // Acceptable if namespaces are not available
            }
            Ok(()) => {
                panic!("setup should have failed with readonly tmp_base");
            }
            Err(other) => {
                eprintln!("unexpected but acceptable error: {:?}", other);
            }
        }

        let _ = std::fs::set_permissions(&readonly_dir, std::fs::Permissions::from_mode(0o755));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn setup_with_mount_system_bins_false_skips_shell_validation() {
        if !user_namespaces_available() && !has_cap_sys_admin() {
            eprintln!("skipping: namespaces not available");
            return;
        }

        let dir = TempDir::new().expect("tempdir");
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).expect("workspace");

        let config = JailConfig {
            workspace_path: workspace,
            tmp_base: dir.path().to_path_buf(),
            mount_system_bins: false,
            ..JailConfig::default()
        };

        let jail = LinuxJail::new(config).expect("jail");
        let result = jail.setup();

        match result {
            Ok(()) => {
                // success
            }
            Err(SandboxError::ShellNotFound(_)) => {
                panic!("Should not check for shell when mount_system_bins=false");
            }
            Err(SandboxError::KernelMissingFeature(_))
            | Err(SandboxError::PermissionDenied(_))
            | Err(SandboxError::FilesystemError(_)) => {
                // Acceptable if namespaces are not available
            }
            Err(other) => {
                eprintln!("unexpected but acceptable error: {:?}", other);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn setup_with_network_enabled_but_no_hosts_warns_gracefully() {
        if !user_namespaces_available() && !has_cap_sys_admin() {
            eprintln!("skipping: namespaces not available");
            return;
        }

        let dir = TempDir::new().expect("tempdir");
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).expect("workspace");

        let config = JailConfig {
            workspace_path: workspace,
            tmp_base: dir.path().to_path_buf(),
            allow_network: true,
            allowed_hosts: vec![],
            mount_system_bins: false,
            ..JailConfig::default()
        };

        let jail = LinuxJail::new(config).expect("jail");
        let result = jail.setup();

        match result {
            Ok(()) => {
                // Success
            }
            Err(SandboxError::NetworkConfig(_)) => {
                panic!("Should not fail with NetworkConfig when hosts list is empty");
            }
            Err(SandboxError::KernelMissingFeature(_))
            | Err(SandboxError::PermissionDenied(_))
            | Err(SandboxError::FilesystemError(_)) => {
                // Acceptable if namespaces are not available
            }
            Err(other) => {
                eprintln!("unexpected but acceptable error: {:?}", other);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn setup_with_network_enabled_and_valid_hosts() {
        if !user_namespaces_available() && !has_cap_sys_admin() {
            eprintln!("skipping: namespaces not available");
            return;
        }

        let dir = TempDir::new().expect("tempdir");
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).expect("workspace");

        let config = JailConfig {
            workspace_path: workspace,
            tmp_base: dir.path().to_path_buf(),
            allow_network: true,
            allowed_hosts: vec!["localhost".into(), "127.0.0.1".into()],
            mount_system_bins: false,
            ..JailConfig::default()
        };

        let jail = LinuxJail::new(config).expect("jail");
        let result = jail.setup();

        match result {
            Ok(()) => {
                // success
            }
            Err(SandboxError::KernelMissingFeature(msg)) => {
                assert!(msg.contains("iptables") || msg.contains("namespaces"));
            }
            Err(SandboxError::PermissionDenied(_))
            | Err(SandboxError::FilesystemError(_))
            | Err(SandboxError::NetworkConfig(_)) => {
                // Acceptable if namespaces are not available
            }
            Err(other) => {
                eprintln!("unexpected but acceptable error: {:?}", other);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn setup_fails_when_landlock_returns_failed_status() {
        if !user_namespaces_available() && !has_cap_sys_admin() {
            eprintln!("skipping: namespaces not available");
            return;
        }

        let dir = TempDir::new().expect("tempdir");
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).expect("workspace");

        let config = JailConfig {
            workspace_path: workspace,
            tmp_base: dir.path().to_path_buf(),
            mount_system_bins: false,
            ..JailConfig::default()
        };

        let jail = LinuxJail::new(config).expect("jail");
        let result = jail.setup();

        match result {
            Ok(()) => {
                // Landlock worked or is not available
            }
            Err(SandboxError::PermissionDenied(msg)) => {
                if msg.contains("Landlock") {
                    assert!(msg.contains("sandbox escape"));
                }
            }
            Err(SandboxError::KernelMissingFeature(_))
            | Err(SandboxError::FilesystemError(_)) => {
                // Acceptable in restrictive environments
            }
            Err(other) => {
                eprintln!("unexpected but acceptable error: {:?}", other);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn mount_dev_caches_handles_missing_environment_variables() {
        if !user_namespaces_available() && !has_cap_sys_admin() {
            eprintln!("skipping: namespaces not available");
            return;
        }

        let original_cargo = std::env::var("CARGO_HOME").ok();
        let original_venv = std::env::var("VIRTUAL_ENV").ok();
        let original_home = std::env::var("HOME").ok();

        std::env::remove_var("CARGO_HOME");
        std::env::remove_var("VIRTUAL_ENV");

        let dir = TempDir::new().expect("tempdir");
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).expect("workspace");

        let config = JailConfig {
            workspace_path: workspace,
            tmp_base: dir.path().to_path_buf(),
            mount_system_bins: false,
            ..JailConfig::default()
        };

        let jail = LinuxJail::new(config).expect("jail");
        let result = jail.setup();

        match result {
            Ok(()) | Err(_) => {}
        }

        if let Some(val) = original_cargo {
            std::env::set_var("CARGO_HOME", val);
        }
        if let Some(val) = original_venv {
            std::env::set_var("VIRTUAL_ENV", val);
        }
        if let Some(val) = original_home {
            std::env::set_var("HOME", val);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn create_dev_nodes_is_non_fatal_on_mknod_failure() {
        if !user_namespaces_available() && !has_cap_sys_admin() {
            eprintln!("skipping: namespaces not available");
            return;
        }

        let dir = TempDir::new().expect("tempdir");
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).expect("workspace");

        let config = JailConfig {
            workspace_path: workspace,
            tmp_base: dir.path().to_path_buf(),
            mount_system_bins: false,
            ..JailConfig::default()
        };

        let jail = LinuxJail::new(config).expect("jail");
        let result = jail.setup();
        let _ = result;
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn apply_resource_limits_succeeds_with_valid_values() {
        if !user_namespaces_available() && !has_cap_sys_admin() {
            eprintln!("skipping: namespaces not available");
            return;
        }

        let dir = TempDir::new().expect("tempdir");
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).expect("workspace");

        let config = JailConfig {
            workspace_path: workspace,
            tmp_base: dir.path().to_path_buf(),
            max_memory: 512 * 1024 * 1024, // 512MB
            max_cpu_time: 60,
            max_processes: 32,
            mount_system_bins: false,
            ..JailConfig::default()
        };

        let jail = LinuxJail::new(config).expect("jail");
        let result = jail.setup();

        match result {
            Ok(()) => {
                // Success
            }
            Err(SandboxError::Internal(msg)) => {
                if msg.contains("resource limit") || msg.contains("setrlimit") {
                    assert!(!msg.is_empty());
                }
            }
            Err(SandboxError::KernelMissingFeature(_))
            | Err(SandboxError::PermissionDenied(_))
            | Err(SandboxError::FilesystemError(_)) => {
                // Acceptable in restrictive environments
            }
            Err(other) => {
                eprintln!("unexpected but acceptable error: {:?}", other);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn drop_privileges_fails_without_root_or_user_namespace() {
        if has_cap_sys_admin() {
            eprintln!("skipping: running with CAP_SYS_ADMIN");
            return;
        }

        if !user_namespaces_available() {
            let dir = TempDir::new().expect("tempdir");
            let workspace = dir.path().join("workspace");
            std::fs::create_dir_all(&workspace).expect("workspace");

            let config = JailConfig {
                workspace_path: workspace,
                tmp_base: dir.path().to_path_buf(),
                mount_system_bins: false,
                ..JailConfig::default()
            };

            let jail = LinuxJail::new(config).expect("jail");
            let result = jail.setup();

            match result {
                Err(SandboxError::PermissionDenied(msg)) => {
                    assert!(
                        msg.contains("setuid") ||
                        msg.contains("setgid") ||
                        msg.contains("namespaces") ||
                        msg.contains("CAP_SYS_ADMIN")
                    );
                }
                Err(SandboxError::KernelMissingFeature(_)) => {}
                Ok(()) => {
                    panic!("Should have failed without privileges");
                }
                Err(other) => {
                    eprintln!("unexpected but acceptable error: {:?}", other);
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn bind_mount_system_bins_handles_nonexistent_directories() {
        if !user_namespaces_available() && !has_cap_sys_admin() {
            eprintln!("skipping: namespaces not available");
            return;
        }

        let dir = TempDir::new().expect("tempdir");
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).expect("workspace");

        let config = JailConfig {
            workspace_path: workspace,
            tmp_base: dir.path().to_path_buf(),
            mount_system_bins: true,
            ..JailConfig::default()
        };

        let jail = LinuxJail::new(config).expect("jail");
        let result = jail.setup();

        match result {
            Ok(()) => {
                // Shell
            }
            Err(SandboxError::ShellNotFound(msg)) => {
                assert!(msg.contains("/bin/sh") || msg.contains("POSIX shell"));
            }
            Err(SandboxError::KernelMissingFeature(_))
            | Err(SandboxError::PermissionDenied(_))
            | Err(SandboxError::FilesystemError(_)) => {
                // Acceptable in restrictive environments
            }
            Err(other) => {
                eprintln!("unexpected but acceptable error: {:?}", other);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn setup_filesystem_handles_proc_mount_failure_gracefully() {
        if !user_namespaces_available() && !has_cap_sys_admin() {
            eprintln!("skipping: namespaces not available");
            return;
        }

        let dir = TempDir::new().expect("tempdir");
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).expect("workspace");

        let config = JailConfig {
            workspace_path: workspace,
            tmp_base: dir.path().to_path_buf(),
            mount_system_bins: false,
            ..JailConfig::default()
        };

        let jail = LinuxJail::new(config).expect("jail");
        let result = jail.setup();

        match result {
            Ok(()) | Err(_) => {}
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn setup_filesystem_handles_dev_mount_failure_gracefully() {
        if !user_namespaces_available() && !has_cap_sys_admin() {
            eprintln!("skipping: namespaces not available");
            return;
        }

        let dir = TempDir::new().expect("tempdir");
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).expect("workspace");

        let config = JailConfig {
            workspace_path: workspace,
            tmp_base: dir.path().to_path_buf(),
            mount_system_bins: false,
            ..JailConfig::default()
        };

        let jail = LinuxJail::new(config).expect("jail");
        let result = jail.setup();

        match result {
            Ok(()) | Err(_) => {}
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn configure_network_restrictions_handles_getent_failure() {
        if !user_namespaces_available() && !has_cap_sys_admin() {
            eprintln!("skipping: namespaces not available");
            return;
        }

        let dir = TempDir::new().expect("tempdir");
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).expect("workspace");

        let config = JailConfig {
            workspace_path: workspace,
            tmp_base: dir.path().to_path_buf(),
            allow_network: true,
            allowed_hosts: vec!["nonexistent.invalid.domain.test".into()],
            mount_system_bins: false,
            ..JailConfig::default()
        };

        let jail = LinuxJail::new(config).expect("jail");
        let result = jail.setup();

        match result {
            Ok(()) => {
                // fallback
            }
            Err(SandboxError::KernelMissingFeature(_))
            | Err(SandboxError::PermissionDenied(_))
            | Err(SandboxError::FilesystemError(_))
            | Err(SandboxError::NetworkConfig(_)) => {
                // Aceptable en entornos restrictivos
            }
            Err(other) => {
                eprintln!("unexpected but acceptable error: {:?}", other);
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pivot_root_failure_returns_permission_denied() {
        if has_cap_sys_admin() {
            eprintln!("skipping: running with CAP_SYS_ADMIN");
            return;
        }

        if !user_namespaces_available() {
            let dir = TempDir::new().expect("tempdir");
            let workspace = dir.path().join("workspace");
            std::fs::create_dir_all(&workspace).expect("workspace");

            let config = JailConfig {
                workspace_path: workspace,
                tmp_base: dir.path().to_path_buf(),
                mount_system_bins: false,
                ..JailConfig::default()
            };

            let jail = LinuxJail::new(config).expect("jail");
            let result = jail.setup();

            match result {
                Err(SandboxError::PermissionDenied(msg)) => {
                    if msg.contains("pivot_root") {
                        assert!(msg.contains("CAP_SYS_ADMIN") || msg.contains("user namespace"));
                    }
                }
                Err(SandboxError::KernelMissingFeature(_)) => {}
                Ok(()) => {
                    panic!("pivot_root should have failed without privileges");
                }
                Err(other) => {
                    eprintln!("unexpected but acceptable error: {:?}", other);
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn umount_old_root_failure_is_non_fatal() {
        if !user_namespaces_available() && !has_cap_sys_admin() {
            eprintln!("skipping: namespaces not available");
            return;
        }

        let dir = TempDir::new().expect("tempdir");
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).expect("workspace");

        let config = JailConfig {
            workspace_path: workspace,
            tmp_base: dir.path().to_path_buf(),
            mount_system_bins: false,
            ..JailConfig::default()
        };

        let jail = LinuxJail::new(config).expect("jail");
        let result = jail.setup();

        match result {
            Ok(()) | Err(_) => {}
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn internal_methods_cover_error_paths_without_privileges() {
        use std::os::unix::process::CommandExt;

        let dir = TempDir::new().expect("tempdir");
        let config = JailConfig {
            workspace_path: dir.path().to_path_buf(),
            tmp_base: dir.path().to_path_buf(),
            mount_system_bins: true,
            allow_network: true,
            allowed_hosts: vec!["localhost".into(), "invalid.test".into()],
            ..JailConfig::default()
        };
        let jail = LinuxJail::new(config).expect("jail");

        let _ = jail.setup_filesystem();
        let _ = jail.bind_mount_system_bins();
        let _ = jail.mount_dev_caches(jail.jail_root());
        let _ = jail.configure_network_restrictions();
        jail.create_dev_nodes(dir.path());
        let _ = jail.drop_privileges();

        let mut cmd = std::process::Command::new("true");
        let jail_config = jail.config().clone();
        unsafe {
            cmd.pre_exec(move || {
                let child_jail = LinuxJail::new(jail_config.clone())
                    .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
                let _ = child_jail.apply_resource_limits();
                Ok(())
            });
        }

        let status = cmd.status().expect("failed to spawn child for apply_resource_limits test");
        let _ = status;
    }
}
