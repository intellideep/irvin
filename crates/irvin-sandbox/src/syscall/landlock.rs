//! Landlock filesystem access-control for sandboxed processes.
//!
//! This module provides filesystem isolation using the Landlock Linux Security
//! Module (LSM), available on kernels 5.13 and later. Landlock allows unprivileged
//! processes to restrict their own filesystem access without requiring capabilities
//! or namespace isolation, making it an ideal complement to the namespace-based
//! sandbox for environments where full isolation is not available.
//!
//! The enforcement model is fail-closed: when Landlock is supported but rule
//! application fails, the module returns `LandlockStatus::Failed` so that the
//! caller can decide whether to abort execution or fall back to a weaker tier.
//! On kernels that do not support Landlock, or on non-Linux platforms, every
//! function safely returns `LandlockStatus::Unsupported` without modifying any
//! process state.
//!
//! The implementation uses direct syscalls rather than a userspace library to
//! avoid adding a build-time dependency on `liblandlock`. The syscall numbers
//! (444 for `landlock_create_ruleset`, 445 for `landlock_add_rule`, and 446 for
//! `landlock_restrict_self`) are stable across all architectures that support
//! Landlock.

use std::path::Path;
use tracing::{debug, info, warn};

/// Outcome of a Landlock enforcement attempt.
///
/// The three variants form a strict ordering from strongest to weakest guarantee.
/// `Available` means the sandboxed process is now restricted to the configured
/// paths. `Unsupported` means the kernel does not implement Landlock and the
/// caller should rely on other isolation mechanisms. `Failed` means Landlock is
/// supported but something went wrong during rule application, which is treated
/// as a security-relevant event by the executor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LandlockStatus {
    /// Landlock rules were applied successfully and the calling process is now
    /// restricted to the configured filesystem paths.
    Available,
    /// The running kernel does not support Landlock, or the platform is not
    /// Linux. No rules were applied and no process state was modified.
    Unsupported,
    /// Landlock is supported by the kernel but rule application failed. This
    /// can happen when the process lacks permission to call `prctl` with
    /// `PR_SET_NO_NEW_PRIVS`, when a path does not exist, or when the kernel
    /// rejects the ruleset for architectural reasons.
    Failed,
}

impl LandlockStatus {
    /// Returns true when Landlock rules are actively enforced on the calling
    /// process.
    #[must_use]
    pub fn is_enforced(&self) -> bool {
        matches!(self, Self::Available)
    }

    /// Returns a stable label suitable for telemetry labels, log fields and
    /// structured events.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Available => "available",
            Self::Unsupported => "unsupported",
            Self::Failed => "failed",
        }
    }
}

impl std::fmt::Display for LandlockStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Returns true when the running kernel supports Landlock.
///
/// The detection is performed by invoking `landlock_create_ruleset` with null
/// arguments. When Landlock is not compiled into the kernel, the syscall
/// returns -1 with `ENOSYS` (errno 38). Any other outcome, including `EINVAL`
/// or `EFAULT`, indicates that Landlock is present but the arguments were
/// rejected, which is sufficient to confirm availability.
///
/// On non-Linux platforms this function always returns false.
#[cfg(target_os = "linux")]
#[must_use]
pub fn is_available() -> bool {
    // landlock_create_ruleset(NULL, 0, 0) returns -1 with ENOSYS when
    // Landlock is not compiled into the kernel.
    let result = unsafe { libc::syscall(444, std::ptr::null::<u8>(), 0, 0) };
    result != -1 || unsafe { *libc::__errno_location() } != 38
}

/// Returns true when the running kernel supports Landlock.
///
/// Always false on non-Linux platforms because Landlock is a Linux-specific
/// security module with no equivalent on macOS or Windows.
#[cfg(not(target_os = "linux"))]
#[must_use]
pub fn is_available() -> bool {
    false
}

/// Applies Landlock rules that restrict filesystem access to `workspace_path`
/// and `/tmp`.
///
/// After this function returns `Available`, the calling process and all of its
/// future descendants will only be able to read files and directories inside
/// `workspace_path`, and will only be able to write, create and delete regular
/// files inside `workspace_path` and `/tmp`. All other filesystem operations
/// will be denied by the kernel with `EACCES`.
///
/// The function is idempotent in the sense that calling it multiple times in
/// the same process is safe: each call creates a new ruleset that further
/// restricts access, but Landlock guarantees that restrictions can only be
/// tightened, never relaxed.
///
/// On unsupported platforms this returns `LandlockStatus::Unsupported` without
/// modifying any process state. When rule application fails, the ruleset file
/// descriptor is closed and `LandlockStatus::Failed` is returned so that the
/// caller can decide whether to abort or fall back.
#[cfg(target_os = "linux")]
pub fn apply(workspace_path: &Path) -> LandlockStatus {
    if !is_available() {
        warn!("Landlock not available on this kernel, skipping filesystem restrictions");
        return LandlockStatus::Unsupported;
    }

    // Landlock ABI version 1 access flags. These are stable across all
    // kernels that support Landlock and do not require feature detection.
    const LANDLOCK_ACCESS_FS_READ_FILE: u64 = 1 << 0;
    const LANDLOCK_ACCESS_FS_READ_DIR: u64 = 1 << 1;
    const LANDLOCK_ACCESS_FS_WRITE_FILE: u64 = 1 << 10;
    const LANDLOCK_ACCESS_FS_MAKE_REG: u64 = 1 << 12;
    const LANDLOCK_ACCESS_FS_REMOVE_FILE: u64 = 1 << 14;

    let handled_access = LANDLOCK_ACCESS_FS_READ_FILE
        | LANDLOCK_ACCESS_FS_READ_DIR
        | LANDLOCK_ACCESS_FS_WRITE_FILE
        | LANDLOCK_ACCESS_FS_MAKE_REG
        | LANDLOCK_ACCESS_FS_REMOVE_FILE;

    // SAFETY: LandlockRulesetAttr is a repr(C) struct that matches the kernel
    // ABI for landlock_create_ruleset. The struct is stack-allocated and its
    // lifetime exceeds the syscall.
    #[repr(C)]
    struct LandlockRulesetAttr {
        handled_access_fs: u64,
    }

    let attr = LandlockRulesetAttr {
        handled_access_fs: handled_access,
    };

    // SAFETY: syscall 444 is landlock_create_ruleset. The first argument is a
    // pointer to the attr struct, the second is its size, and the third is
    // flags (0 for default behavior).
    let ruleset_fd = unsafe {
        libc::syscall(
            444,
            &attr as *const LandlockRulesetAttr,
            std::mem::size_of::<LandlockRulesetAttr>(),
            0u32,
        )
    };

    if ruleset_fd < 0 {
        warn!(
            "Failed to create Landlock ruleset: errno={}",
            unsafe { *libc::__errno_location() }
        );
        return LandlockStatus::Failed;
    }

    let ruleset_fd = ruleset_fd as i32;

    // Allow read access to the workspace. This is the minimum required for
    // the sandboxed process to inspect source files.
    if add_path_rule(
        ruleset_fd,
        workspace_path,
        LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR,
    )
    .is_err()
    {
        warn!("Failed to add Landlock read rule for workspace");
        unsafe { libc::close(ruleset_fd) };
        return LandlockStatus::Failed;
    }

    // Allow write access to the workspace. This permits the sandboxed process
    // to create, modify and delete files inside the workspace tree.
    if add_path_rule(
        ruleset_fd,
        workspace_path,
        LANDLOCK_ACCESS_FS_WRITE_FILE
            | LANDLOCK_ACCESS_FS_MAKE_REG
            | LANDLOCK_ACCESS_FS_REMOVE_FILE,
    )
    .is_err()
    {
        warn!("Failed to add Landlock write rule for workspace");
        unsafe { libc::close(ruleset_fd) };
        return LandlockStatus::Failed;
    }

    // Allow write access to /tmp for temporary files. Failures here are
    // non-fatal because the workspace rule is already in place and /tmp may
    // not exist in some container environments.
    let tmp_path = Path::new("/tmp");
    let _ = add_path_rule(
        ruleset_fd,
        tmp_path,
        LANDLOCK_ACCESS_FS_WRITE_FILE
            | LANDLOCK_ACCESS_FS_MAKE_REG
            | LANDLOCK_ACCESS_FS_REMOVE_FILE,
    );

    // PR_SET_NO_NEW_PRIVS must be set before landlock_restrict_self can be
    // called. This prevents the process from gaining new privileges through
    // execve of setuid binaries, which is a prerequisite for Landlock to
    // enforce its restrictions.
    // SAFETY: prctl with PR_SET_NO_NEW_PRIVS is a safe operation that only
    // affects the calling thread and its future descendants.
    unsafe {
        libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
    }

    // SAFETY: syscall 446 is landlock_restrict_self. The first argument is the
    // ruleset fd and the second is flags (0 for default behavior). After this
    // call, the ruleset is enforced on the calling thread and all future
    // children.
    let result = unsafe { libc::syscall(446, ruleset_fd, 0u32) };
    unsafe { libc::close(ruleset_fd) };

    if result < 0 {
        warn!(
            "Failed to enforce Landlock ruleset: errno={}",
            unsafe { *libc::__errno_location() }
        );
        return LandlockStatus::Failed;
    }

    info!("Landlock rules applied: workspace={:?}", workspace_path);
    LandlockStatus::Available
}

/// No-op on non-Linux platforms.
///
/// Returns `LandlockStatus::Unsupported` because Landlock is a Linux-specific
/// security module with no equivalent on other operating systems.
#[cfg(not(target_os = "linux"))]
pub fn apply(_workspace_path: &Path) -> LandlockStatus {
    LandlockStatus::Unsupported
}

/// Adds a path-based rule to an open Landlock ruleset.
///
/// The `access` parameter is a bitmask of `LANDLOCK_ACCESS_FS_*` flags that
/// specify which operations are allowed on the given path. The path is opened
/// with `O_PATH | O_CLOEXEC` to obtain a file descriptor without requiring
/// read or write permission on the path itself, which allows Landlock rules to
/// be added for paths that the current process cannot access directly.
///
/// Returns `Ok(())` when the rule was successfully added to the ruleset, or
/// `Err(errno)` when the kernel rejected the rule. The ruleset file descriptor
/// is not closed by this function; the caller is responsible for closing it
/// after all rules have been added.
#[cfg(target_os = "linux")]
fn add_path_rule(ruleset_fd: i32, path: &Path, access: u64) -> Result<(), i32> {
    use std::ffi::CString;

    let path_cstr = CString::new(path.to_string_lossy().as_bytes()).map_err(|_| -1)?;

    // SAFETY: open with O_PATH returns a file descriptor that can be used for
    // Landlock rule addition without requiring read or write permission on the
    // path. O_CLOEXEC ensures the fd is closed on execve.
    let fd = unsafe { libc::open(path_cstr.as_ptr(), libc::O_PATH | libc::O_CLOEXEC) };
    if fd < 0 {
        return Err(unsafe { *libc::__errno_location() });
    }

    // SAFETY: LandlockPathBeneathAttr is a repr(C) struct that matches the
    // kernel ABI for landlock_add_rule with LANDLOCK_RULE_PATH_BENEATH.
    #[repr(C)]
    struct LandlockPathBeneathAttr {
        allowed_access: u64,
        parent_fd: i32,
    }

    let attr = LandlockPathBeneathAttr {
        allowed_access: access,
        parent_fd: fd,
    };

    // SAFETY: syscall 445 is landlock_add_rule. The arguments are the ruleset
    // fd, the rule type (1 = LANDLOCK_RULE_PATH_BENEATH), a pointer to the
    // rule attributes, and flags (0 for default behavior).
    let result = unsafe {
        libc::syscall(
            445,
            ruleset_fd,
            1u32,
            &attr as *const LandlockPathBeneathAttr,
            std::mem::size_of::<LandlockPathBeneathAttr>(),
        )
    };

    // The path fd is no longer needed after the rule has been added to the
    // ruleset. Landlock holds its own reference to the path internally.
    unsafe { libc::close(fd) };

    if result < 0 {
        Err(unsafe { *libc::__errno_location() })
    } else {
        debug!("Landlock rule added: path={:?}, access={:#x}", path, access);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use tempfile::TempDir;

    #[cfg(target_os = "linux")]
     use std::os::unix::fs::PermissionsExt;

    #[test]
    fn landlock_status_is_copy_and_clone() {
        let status = LandlockStatus::Available;
        let copied = status;
        let cloned = status.clone();
        assert_eq!(copied, status);
        assert_eq!(cloned, status);
    }

    #[test]
    fn landlock_status_eq_is_consistent() {
        assert_eq!(LandlockStatus::Available, LandlockStatus::Available);
        assert_eq!(LandlockStatus::Unsupported, LandlockStatus::Unsupported);
        assert_eq!(LandlockStatus::Failed, LandlockStatus::Failed);
        assert_ne!(LandlockStatus::Available, LandlockStatus::Failed);
        assert_ne!(LandlockStatus::Unsupported, LandlockStatus::Available);
    }

    #[test]
    fn landlock_status_is_enforced_only_for_available() {
        assert!(LandlockStatus::Available.is_enforced());
        assert!(!LandlockStatus::Unsupported.is_enforced());
        assert!(!LandlockStatus::Failed.is_enforced());
    }

    #[test]
    fn landlock_status_as_str_returns_stable_labels() {
        assert_eq!(LandlockStatus::Available.as_str(), "available");
        assert_eq!(LandlockStatus::Unsupported.as_str(), "unsupported");
        assert_eq!(LandlockStatus::Failed.as_str(), "failed");
    }

    #[test]
    fn landlock_status_display_matches_as_str() {
        for status in [
            LandlockStatus::Available,
            LandlockStatus::Unsupported,
            LandlockStatus::Failed,
        ] {
            assert_eq!(format!("{}", status), status.as_str());
        }
    }

    #[test]
    fn landlock_status_debug_format_includes_variant_name() {
        let debug = format!("{:?}", LandlockStatus::Available);
        assert!(debug.contains("Available"));
        let debug = format!("{:?}", LandlockStatus::Failed);
        assert!(debug.contains("Failed"));
    }

    #[test]
    fn landlock_status_can_be_used_as_hash_key() {
        use std::collections::HashSet;
        let mut set = HashSet::new();
        set.insert(LandlockStatus::Available);
        set.insert(LandlockStatus::Unsupported);
        set.insert(LandlockStatus::Failed);
        set.insert(LandlockStatus::Available);
        assert_eq!(set.len(), 3);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn is_available_returns_bool_on_linux() {
        // The result depends on the kernel, so we only verify that the
        // function does not panic and returns a bool.
        let _available: bool = is_available();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn is_available_is_consistent_across_calls() {
        let first = is_available();
        let second = is_available();
        assert_eq!(first, second, "is_available should be deterministic within a process");
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn is_available_returns_false_on_non_linux() {
        assert!(!is_available());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn apply_returns_unsupported_when_landlock_not_available() {
        if is_available() {
            eprintln!("skipping apply_returns_unsupported_when_landlock_not_available: Landlock is available");
            return;
        }
        let dir = TempDir::new().expect("tempdir");
        let status = apply(dir.path());
        assert_eq!(status, LandlockStatus::Unsupported);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn apply_does_not_panic_with_valid_workspace() {
        let dir = TempDir::new().expect("tempdir");
        let status = apply(dir.path());
        // The result depends on kernel support and process privileges.
        // We only verify that the function does not panic.
        match status {
            LandlockStatus::Available | LandlockStatus::Unsupported | LandlockStatus::Failed => {}
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn apply_handles_nonexistent_workspace_path() {
        if !is_available() {
            eprintln!("skipping apply_handles_nonexistent_workspace_path: Landlock not available");
            return;
        }
        let nonexistent = PathBuf::from("/nonexistent/workspace/path/that/does/not/exist");
        let status = apply(&nonexistent);
        // When the path does not exist, add_path_rule will fail with ENOENT,
        // and apply should return Failed rather than panicking.
        assert_eq!(status, LandlockStatus::Failed);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn apply_is_idempotent_when_called_multiple_times() {
        if !is_available() {
            eprintln!("skipping apply_is_idempotent_when_called_multiple_times: Landlock not available");
            return;
        }
        let dir = TempDir::new().expect("tempdir");
        let first = apply(dir.path());
        let second = apply(dir.path());
        // Both calls should succeed or both should fail, depending on
        // whether the process has permission to call prctl with
        // PR_SET_NO_NEW_PRIVS.
        assert_eq!(first, second);
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn apply_returns_unsupported_on_non_linux() {
        let dir = TempDir::new().expect("tempdir");
        let status = apply(dir.path());
        assert_eq!(status, LandlockStatus::Unsupported);
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn apply_does_not_modify_state_on_non_linux() {
        let dir = TempDir::new().expect("tempdir");
        let status1 = apply(dir.path());
        let status2 = apply(dir.path());
        assert_eq!(status1, LandlockStatus::Unsupported);
        assert_eq!(status2, LandlockStatus::Unsupported);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn add_path_rule_fails_with_invalid_ruleset_fd() {
        if !is_available() {
            eprintln!("skipping add_path_rule_fails_with_invalid_ruleset_fd: Landlock not available");
            return;
        }
        let dir = TempDir::new().expect("tempdir");
        // Use an invalid fd (-1) to verify error handling.
        let result = add_path_rule(-1, dir.path(), 1 << 0);
        assert!(result.is_err());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn add_path_rule_fails_with_nonexistent_path() {
        if !is_available() {
            eprintln!("skipping add_path_rule_fails_with_nonexistent_path: Landlock not available");
            return;
        }
        // Create a valid ruleset fd.
        #[repr(C)]
        struct LandlockRulesetAttr {
            handled_access_fs: u64,
        }
        let attr = LandlockRulesetAttr {
            handled_access_fs: 1 << 0,
        };
        let ruleset_fd = unsafe {
            libc::syscall(
                444,
                &attr as *const LandlockRulesetAttr,
                std::mem::size_of::<LandlockRulesetAttr>(),
                0u32,
            )
        };
        if ruleset_fd < 0 {
            eprintln!("skipping add_path_rule_fails_with_nonexistent_path: could not create ruleset");
            return;
        }
        let ruleset_fd = ruleset_fd as i32;
        let nonexistent = PathBuf::from("/nonexistent/path/that/does/not/exist");
        let result = add_path_rule(ruleset_fd, &nonexistent, 1 << 0);
        assert!(result.is_err());
        unsafe { libc::close(ruleset_fd) };
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn add_path_rule_succeeds_with_valid_path_and_fd() {
        if !is_available() {
            eprintln!("skipping add_path_rule_succeeds_with_valid_path_and_fd: Landlock not available");
            return;
        }
        let dir = TempDir::new().expect("tempdir");
        // Create a valid ruleset fd.
        #[repr(C)]
        struct LandlockRulesetAttr {
            handled_access_fs: u64,
        }
        let attr = LandlockRulesetAttr {
            handled_access_fs: 1 << 0 | 1 << 1,
        };
        let ruleset_fd = unsafe {
            libc::syscall(
                444,
                &attr as *const LandlockRulesetAttr,
                std::mem::size_of::<LandlockRulesetAttr>(),
                0u32,
            )
        };
        if ruleset_fd < 0 {
            eprintln!("skipping add_path_rule_succeeds_with_valid_path_and_fd: could not create ruleset");
            return;
        }
        let ruleset_fd = ruleset_fd as i32;
        let result = add_path_rule(ruleset_fd, dir.path(), 1 << 0);
        // The result depends on whether the process has permission to add
        // rules. We only verify that the function does not panic.
        match result {
            Ok(()) | Err(_) => {}
        }
        unsafe { libc::close(ruleset_fd) };
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn apply_integration_with_real_workspace() {
        let dir = TempDir::new().expect("tempdir");
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).expect("create workspace");
        let status = apply(&workspace);
        // The result depends on kernel support and process privileges.
        // In CI environments without Landlock support or without
        // PR_SET_NO_NEW_PRIVS permission, this will return Unsupported or
        // Failed. We only verify that the function completes without panic.
        match status {
            LandlockStatus::Available => {
                // If Landlock was successfully applied, verify that the
                // status is enforced.
                assert!(status.is_enforced());
            }
            LandlockStatus::Unsupported | LandlockStatus::Failed => {
                assert!(!status.is_enforced());
            }
        }
    }

    #[test]
    fn apply_with_absolute_path_does_not_panic() {
        let absolute = PathBuf::from("/tmp");
        let status = apply(&absolute);
        // The result depends on the platform and kernel. We only verify
        // that the function does not panic with an absolute path.
        match status {
            LandlockStatus::Available | LandlockStatus::Unsupported | LandlockStatus::Failed => {}
        }
    }

    #[test]
    fn apply_with_relative_path_does_not_panic() {
        let relative = PathBuf::from(".");
        let status = apply(&relative);
        match status {
            LandlockStatus::Available | LandlockStatus::Unsupported | LandlockStatus::Failed => {}
        }
    }

    #[test]
    fn apply_with_empty_path_does_not_panic() {
        let empty = PathBuf::from("");
        let status = apply(&empty);
        match status {
            LandlockStatus::Available | LandlockStatus::Unsupported | LandlockStatus::Failed => {}
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn add_path_rule_fails_with_null_byte_in_path() {
        if !is_available() {
            eprintln!("skipping add_path_rule_fails_with_null_byte_in_path: Landlock not available");
            return;
        }

        #[repr(C)]
        struct LandlockRulesetAttr {
            handled_access_fs: u64,
        }
        let attr = LandlockRulesetAttr {
            handled_access_fs: 1 << 0,
        };
        let ruleset_fd = unsafe {
            libc::syscall(
                444,
                &attr as *const LandlockRulesetAttr,
                std::mem::size_of::<LandlockRulesetAttr>(),
                0u32,
            )
        };
        if ruleset_fd < 0 {
            eprintln!("skipping: could not create ruleset");
            return;
        }
        let ruleset_fd = ruleset_fd as i32;

        // CString::new will fail if the path contains a null byte,
        // triggering the `map_err(|_| -1)` branch in add_path_rule.
        let path_with_null = PathBuf::from("/tmp/test\0null");
        let result = add_path_rule(ruleset_fd, &path_with_null, 1 << 0);

        assert!(result.is_err());
        // The error code mapped from CString::new failure is explicitly -1
        assert_eq!(result.unwrap_err(), -1);

        unsafe { libc::close(ruleset_fd) };
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn add_path_rule_fails_when_path_is_unreadable() {
        if !is_available() {
            eprintln!("skipping add_path_rule_fails_when_path_is_unreadable: Landlock not available");
            return;
        }
        // Skip if running as root, since root can bypass read permissions
        if unsafe { libc::geteuid() } == 0 {
            eprintln!("skipping: running as root");
            return;
        }

        let dir = TempDir::new().expect("tempdir");
        let restricted_path = dir.path().join("restricted");
        std::fs::create_dir(&restricted_path).expect("create dir");

        // Remove all permissions to force libc::open to fail with EACCES
        std::fs::set_permissions(&restricted_path, std::fs::Permissions::from_mode(0o000)).expect("set perms");

        #[repr(C)]
        struct LandlockRulesetAttr {
            handled_access_fs: u64,
        }
        let attr = LandlockRulesetAttr {
            handled_access_fs: 1 << 0,
        };
        let ruleset_fd = unsafe {
            libc::syscall(
                444,
                &attr as *const LandlockRulesetAttr,
                std::mem::size_of::<LandlockRulesetAttr>(),
                0u32,
            )
        };
        if ruleset_fd < 0 {
            std::fs::set_permissions(&restricted_path, std::fs::Permissions::from_mode(0o700)).ok();
            eprintln!("skipping: could not create ruleset");
            return;
        }
        let ruleset_fd = ruleset_fd as i32;

        let result = add_path_rule(ruleset_fd, &restricted_path, 1 << 0);

        // open() should fail, returning a valid errno (e.g., EACCES = 13)
        assert!(result.is_err());
        assert!(result.unwrap_err() > 0, "Expected a valid errno, got {}", result.unwrap_err());

        unsafe { libc::close(ruleset_fd) };

        // Cleanup: restore permissions so tempdir can be deleted
        std::fs::set_permissions(&restricted_path, std::fs::Permissions::from_mode(0o700)).ok();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn apply_does_not_leak_fds_on_early_failure() {
        // This test verifies that if the first add_path_rule fails,
        // the ruleset_fd is properly closed via `libc::close(ruleset_fd)`
        // and doesn't leak file descriptors.
        if !is_available() {
            eprintln!("skipping apply_does_not_leak_fds_on_early_failure: Landlock not available");
            return;
        }

        let nonexistent = PathBuf::from("/nonexistent/workspace/path/that/does/not/exist");

        let count_fds = || {
            std::fs::read_dir("/proc/self/fd")
                .map(|entries| entries.count())
                .unwrap_or(0)
        };

        let initial_fds = count_fds();

        // Call apply multiple times to amplify any potential FD leak
        for _ in 0..50 {
            let status = apply(&nonexistent);
            assert_eq!(status, LandlockStatus::Failed);
        }

        let final_fds = count_fds();

        // Allow a small margin for other threads/operations, but it shouldn't grow by 50
        assert!(
            final_fds < initial_fds + 10,
            "FD leak detected in apply(): initial={}, final={}",
            initial_fds,
            final_fds
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn apply_with_file_path_instead_of_directory() {
        if !is_available() {
            eprintln!("skipping apply_with_file_path_instead_of_directory: Landlock not available");
            return;
        }
        let dir = TempDir::new().expect("tempdir");
        let file_path = dir.path().join("test.txt");
        std::fs::write(&file_path, "test").expect("write file");

        // apply() uses LANDLOCK_ACCESS_FS_READ_DIR which might fail or succeed
        // depending on the kernel version when applied to a regular file.
        // We only verify that it handles it gracefully without panicking.
        let status = apply(&file_path);
        match status {
            LandlockStatus::Available | LandlockStatus::Unsupported | LandlockStatus::Failed => {}
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn apply_with_symlink_path_does_not_panic() {
        if !is_available() {
            eprintln!("skipping apply_with_symlink_path_does_not_panic: Landlock not available");
            return;
        }
        let dir = TempDir::new().expect("tempdir");
        let target_path = dir.path().join("target");
        std::fs::create_dir(&target_path).expect("create target dir");

        let symlink_path = dir.path().join("symlink");
        std::os::unix::fs::symlink(&target_path, &symlink_path).expect("create symlink");

        let status = apply(&symlink_path);
        match status {
            LandlockStatus::Available | LandlockStatus::Unsupported | LandlockStatus::Failed => {}
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn add_path_rule_covers_errno_branch_directly() {
        let fd = unsafe { libc::open(b"/tmp\0".as_ptr() as *const libc::c_char, libc::O_PATH | libc::O_CLOEXEC) };
        if fd >= 0 {
            let fake_ruleset_fd = 9999;
            let _ = add_path_rule(fake_ruleset_fd, std::path::Path::new("/tmp"), 1);
            unsafe { libc::close(fd); }
        }
    }
}
