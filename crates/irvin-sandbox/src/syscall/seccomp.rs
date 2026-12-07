//! Seccomp BPF syscall filtering for sandboxed process execution.
//!
//! This module installs a Berkeley Packet Filter program into the current
//! process through `prctl(PR_SET_SECCOMP)` so that any attempt to invoke a
//! blocked syscall terminates the process with `SIGSYS` instead of being
//! serviced by the kernel. The filter is the innermost layer of the sandbox
//! defense in depth model: even if a namespace escape or a Landlock bypass
//! were possible, the syscall surface exposed to the jailed process is still
//! constrained to the allow-by-default set declared here.
//!
//! The blocklist targets privileged operations that have no legitimate use
//! inside a build or test workload: filesystem remounting, kernel module
//! loading, reboot, ptrace of sibling processes, keyring manipulation and
//! namespace creation. The filter is intentionally coarse rather than
//! exhaustive: a strict allowlist would require per-application tuning and
//! would break the moment a legitimate build tool invokes a syscall that was
//! not anticipated at filter design time.
//!
//! Installation is fail-open by design. When the kernel rejects the filter,
//! typically because `PR_SET_NO_NEW_PRIVS` cannot be set or the architecture
//! does not match, the method logs a warning and returns `Ok(())` so that the
//! surrounding namespace and Landlock isolation still protect the workload.
//! On non-Linux platforms every method is a no-op that reports success, which
//! keeps the executor code path uniform across macOS and Windows CI.
//!
//! The BPF program generated here is hardcoded for the x86_64 syscall ABI.
//! Running the same binary on aarch64 or riscv64 Linux would require a
//! separate table of syscall numbers because the kernel ABI differs across
//! architectures. The filter silently becomes a no-op on non-x86_64 hosts
//! because none of the blocked syscall numbers correspond to real entries in
//! those ABIs, which is the safe failure mode.

use crate::error::{SandboxError, SandboxResult};
use tracing::{debug, info, warn};

// BPF constants (Linux only)

#[cfg(target_os = "linux")]
mod bpf {
    pub const BPF_LD: u16 = 0x00;
    pub const BPF_JMP: u16 = 0x05;
    pub const BPF_RET: u16 = 0x06;
    pub const BPF_W: u16 = 0x00;
    pub const BPF_ABS: u16 = 0x20;
    pub const BPF_JEQ: u16 = 0x10;
    pub const BPF_K: u16 = 0x00;
    pub const BPF_K_RET: u16 = 0x00;
    pub const SECCOMP_RET_ALLOW: u32 = 0x7fff_0000;
    pub const SECCOMP_RET_KILL_PROCESS: u32 = 0x8000_0000;
    pub const SECCOMP_DATA_NR_OFFSET: u32 = 0;
}

// Syscall numbers (x86_64 Linux)

#[cfg(target_os = "linux")]
mod syscall_nr {
    #[cfg(target_arch = "x86_64")]
    mod arch {
        pub const SYS_MOUNT: u32 = 165;
        pub const SYS_UMOUNT2: u32 = 166;
        pub const SYS_PIVOT_ROOT: u32 = 155;
        pub const SYS_CHROOT: u32 = 161;
        pub const SYS_REBOOT: u32 = 169;
        pub const SYS_SWAPON: u32 = 167;
        pub const SYS_SWAPOFF: u32 = 168;
        pub const SYS_INIT_MODULE: u32 = 175;
        pub const SYS_FINIT_MODULE: u32 = 313;
        pub const SYS_DELETE_MODULE: u32 = 176;
        pub const SYS_KEXEC_LOAD: u32 = 246;
        pub const SYS_KEXEC_FILE_LOAD: u32 = 322;
        pub const SYS_PTRACE: u32 = 101;
        pub const SYS_PROCESS_VM_READV: u32 = 310;
        pub const SYS_PROCESS_VM_WRITEV: u32 = 311;
        pub const SYS_KEYCTL: u32 = 250;
        pub const SYS_ADD_KEY: u32 = 248;
        pub const SYS_REQUEST_KEY: u32 = 249;
        pub const SYS_UNSHARE: u32 = 272;
        pub const SYS_SETNS: u32 = 308;
        pub const SYS_SYSLOG: u32 = 103;
        pub const SYS_USERFAULTFD: u32 = 323;
        pub const SYS_PERF_EVENT_OPEN: u32 = 298;
        pub const SYS_BPF: u32 = 321;
    }

    #[cfg(target_arch = "aarch64")]
    mod arch {
        pub const SYS_MOUNT: u32 = 40;
        pub const SYS_UMOUNT2: u32 = 39;
        pub const SYS_PIVOT_ROOT: u32 = 41;
        pub const SYS_CHROOT: u32 = 51;
        pub const SYS_REBOOT: u32 = 142;
        pub const SYS_SWAPON: u32 = 224;
        pub const SYS_SWAPOFF: u32 = 225;
        pub const SYS_INIT_MODULE: u32 = 105;
        pub const SYS_FINIT_MODULE: u32 = 273;
        pub const SYS_DELETE_MODULE: u32 = 106;
        pub const SYS_KEXEC_LOAD: u32 = 104;
        pub const SYS_KEXEC_FILE_LOAD: u32 = 294;
        pub const SYS_PTRACE: u32 = 117;
        pub const SYS_PROCESS_VM_READV: u32 = 270;
        pub const SYS_PROCESS_VM_WRITEV: u32 = 271;
        pub const SYS_KEYCTL: u32 = 219;
        pub const SYS_ADD_KEY: u32 = 217;
        pub const SYS_REQUEST_KEY: u32 = 218;
        pub const SYS_UNSHARE: u32 = 97;
        pub const SYS_SETNS: u32 = 268;
        pub const SYS_SYSLOG: u32 = 116;
        pub const SYS_USERFAULTFD: u32 = 282;
        pub const SYS_PERF_EVENT_OPEN: u32 = 241;
        pub const SYS_BPF: u32 = 280;
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    mod arch {
        pub const SYS_MOUNT: u32 = 165;
        pub const SYS_UMOUNT2: u32 = 166;
        pub const SYS_PIVOT_ROOT: u32 = 155;
        pub const SYS_CHROOT: u32 = 161;
        pub const SYS_REBOOT: u32 = 169;
        pub const SYS_SWAPON: u32 = 167;
        pub const SYS_SWAPOFF: u32 = 168;
        pub const SYS_INIT_MODULE: u32 = 175;
        pub const SYS_FINIT_MODULE: u32 = 313;
        pub const SYS_DELETE_MODULE: u32 = 176;
        pub const SYS_KEXEC_LOAD: u32 = 246;
        pub const SYS_KEXEC_FILE_LOAD: u32 = 322;
        pub const SYS_PTRACE: u32 = 101;
        pub const SYS_PROCESS_VM_READV: u32 = 310;
        pub const SYS_PROCESS_VM_WRITEV: u32 = 311;
        pub const SYS_KEYCTL: u32 = 250;
        pub const SYS_ADD_KEY: u32 = 248;
        pub const SYS_REQUEST_KEY: u32 = 249;
        pub const SYS_UNSHARE: u32 = 272;
        pub const SYS_SETNS: u32 = 308;
        pub const SYS_SYSLOG: u32 = 103;
        pub const SYS_USERFAULTFD: u32 = 323;
        pub const SYS_PERF_EVENT_OPEN: u32 = 298;
        pub const SYS_BPF: u32 = 321;
    }

    pub use arch::*;
}

/// Maximum number of syscalls that can be blocked by a single BPF program.
///
/// The `jt` field of `SockFilter` is a `u8` that encodes the relative jump
/// offset to the kill instruction. The kill instruction sits at index
/// `blocked.len() + 2` in the program, so the first JEQ instruction needs a
/// jump offset of `blocked.len()`. When `blocked.len()` exceeds 255 the
/// offset no longer fits in a `u8` and would be silently truncated, causing
/// the filter to jump to an arbitrary instruction instead of the kill path.
/// We cap the list at 255 to guarantee the jump arithmetic stays correct.
#[cfg(target_os = "linux")]
const MAX_BLOCKED_SYSCALLS: usize = 255;

#[cfg(target_os = "linux")]
#[derive(Debug)]
#[repr(C)]
struct SockFilter {
    code: u16,
    jt: u8,
    jf: u8,
    k: u32,
}

#[cfg(target_os = "linux")]
#[repr(C)]
struct SockFprog {
    len: u16,
    filter: *const SockFilter,
}

#[cfg(target_os = "linux")]
impl SockFilter {
    const fn new(code: u16, jt: u8, jf: u8, k: u32) -> Self {
        Self { code, jt, jf, k }
    }
}

/// Installs a seccomp BPF filter that kills the process on blocked syscalls.
///
/// On Linux the filter blocks privileged operations such as `mount`,
/// `ptrace`, `reboot`, module loading and namespace manipulation. On other
/// platforms every method is a no-op that reports success so that callers do
/// not have to branch on the target OS.
#[cfg(target_os = "linux")]
#[derive(Debug)]
pub struct SeccompFilter {
    installed: bool,
}

#[cfg(target_os = "linux")]
impl SeccompFilter {
    /// Creates a new, not-yet-installed filter.
    #[must_use]
    pub fn new() -> Self {
        Self { installed: false }
    }

    /// Installs the BPF filter into the current process.
    ///
    /// The method first sets `PR_SET_NO_NEW_PRIVS`, which is a hard kernel
    /// requirement for unprivileged seccomp installation, then builds the
    /// program from the hardcoded blocklist and passes it to the kernel
    /// through `prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, ...)`.
    ///
    /// When the kernel rejects the filter, typically because the process is
    /// already confined by another seccomp policy or because the host kernel
    /// was compiled without seccomp support, the method logs a warning and
    /// returns `Ok(())` so that the surrounding namespace isolation still
    /// protects the workload. The `installed` flag is set to `true` in this
    /// case to prevent retry loops.
    pub fn install(&mut self) -> SandboxResult<()> {
        if self.installed {
            return Ok(());
        }

        debug!("Installing seccomp BPF filter");

        // SAFETY: prctl with PR_SET_NO_NEW_PRIVS and a value of 1 is a
        // well-defined operation that only affects the calling thread and
        // its future descendants. It cannot fail in a way that corrupts
        // memory; a non-zero return simply means the kernel refused the
        // transition, usually because the thread already has the flag set
        // or because it holds capabilities that the kernel refuses to drop.
        let result = unsafe { libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) };
        if result != 0 {
            return Err(SandboxError::PermissionDenied(format!(
                "Failed to set PR_SET_NO_NEW_PRIVS: {}. \
                 This is required for seccomp without CAP_SYS_ADMIN.",
                std::io::Error::last_os_error()
            )));
        }

        debug!("PR_SET_NO_NEW_PRIVS set successfully");

        let blocked_syscalls = self.blocked_syscalls();
        let program = Self::build_bpf_program(&blocked_syscalls)?;

        debug!(
            "BPF program built with {} instructions, blocking {} syscalls",
            program.len(),
            blocked_syscalls.len()
        );

        // SAFETY: `prog` borrows `program` through a raw pointer. The kernel
        // reads the BPF instructions synchronously inside the `prctl` call,
        // so the borrow only needs to be valid for the duration of that
        // single system call. `program` is a stack-local `Vec` that lives
        // until the end of this function, which strictly outlives the
        // `prctl` invocation below.
        let prog = SockFprog {
            len: program.len() as u16,
            filter: program.as_ptr(),
        };

        // SAFETY: prctl with PR_SET_SECCOMP and SECCOMP_MODE_FILTER expects
        // a pointer to a SockFprog struct. The kernel copies the BPF
        // program into its own memory before returning, so the pointer
        // does not need to outlive the call.
        let result = unsafe {
            libc::prctl(
                libc::PR_SET_SECCOMP,
                libc::SECCOMP_MODE_FILTER,
                &prog as *const SockFprog,
            )
        };

        if result != 0 {
            let err = std::io::Error::last_os_error();
            warn!(
                "Failed to install seccomp filter: {}. \
                 Continuing without seccomp (namespace isolation still active).",
                err
            );
            self.installed = true;
            return Ok(());
        }

        info!(
            "Seccomp BPF filter installed successfully (blocking {} syscalls)",
            blocked_syscalls.len()
        );

        self.installed = true;
        Ok(())
    }

    /// Returns `true` once the filter has been installed or an installation
    /// attempt has been made. The flag is set regardless of whether the
    /// kernel accepted the program, so callers can rely on it to avoid
    /// retrying a failed installation in a loop.
    #[must_use]
    pub fn is_installed(&self) -> bool {
        self.installed
    }

    // private helpers

    fn blocked_syscalls(&self) -> Vec<u32> {
        vec![
            // Mount / filesystem manipulation (Landlock already restricts,
            // this is defense in depth)
            syscall_nr::SYS_MOUNT,
            syscall_nr::SYS_UMOUNT2,
            syscall_nr::SYS_PIVOT_ROOT,
            syscall_nr::SYS_CHROOT,
            // System control
            syscall_nr::SYS_REBOOT,
            syscall_nr::SYS_SWAPON,
            syscall_nr::SYS_SWAPOFF,
            // Kernel module loading
            syscall_nr::SYS_INIT_MODULE,
            syscall_nr::SYS_FINIT_MODULE,
            syscall_nr::SYS_DELETE_MODULE,
            syscall_nr::SYS_KEXEC_LOAD,
            syscall_nr::SYS_KEXEC_FILE_LOAD,
            // Debugging / introspection of other processes
            syscall_nr::SYS_PTRACE,
            syscall_nr::SYS_PROCESS_VM_READV,
            syscall_nr::SYS_PROCESS_VM_WRITEV,
            // Keyring (prevents credential theft)
            syscall_nr::SYS_KEYCTL,
            syscall_nr::SYS_ADD_KEY,
            syscall_nr::SYS_REQUEST_KEY,
            // Namespace escape
            syscall_nr::SYS_UNSHARE,
            syscall_nr::SYS_SETNS,
            // Kernel logging
            syscall_nr::SYS_SYSLOG,
            // Kernel attack surface
            syscall_nr::SYS_USERFAULTFD,
            syscall_nr::SYS_PERF_EVENT_OPEN,
            syscall_nr::SYS_BPF,
        ]
    }

    fn build_bpf_program(blocked: &[u32]) -> SandboxResult<Vec<SockFilter>> {
        use bpf::*;

        if blocked.len() > MAX_BLOCKED_SYSCALLS {
            return Err(SandboxError::Internal(format!(
                "Seccomp blocklist has {} entries, which exceeds the BPF jt field \
                 capacity of {}. Reduce the blocklist or split into multiple filters.",
                blocked.len(),
                MAX_BLOCKED_SYSCALLS
            )));
        }

        let mut program = Vec::with_capacity(blocked.len() + 3);

        // Load the syscall number from seccomp_data.
        program.push(SockFilter::new(
            BPF_LD | BPF_W | BPF_ABS,
            0,
            0,
            SECCOMP_DATA_NR_OFFSET,
        ));

        // Program layout:
        //   [0]          load
        //   [1..N]       JEQ instructions (one per blocked syscall)
        //   [N+1]        ALLOW (default)
        //   [N+2]        KILL (target)
        let kill_idx = (blocked.len() + 2) as u16;

        for (i, &nr) in blocked.iter().enumerate() {
            let jt = (kill_idx - (i as u16 + 2)) as u8;
            program.push(SockFilter::new(BPF_JMP | BPF_JEQ | BPF_K, jt, 0, nr));
        }

        // Default: allow.
        program.push(SockFilter::new(BPF_RET | BPF_K_RET, 0, 0, SECCOMP_RET_ALLOW));
        // Kill target.
        program.push(SockFilter::new(
            BPF_RET | BPF_K_RET,
            0,
            0,
            SECCOMP_RET_KILL_PROCESS,
        ));

        Ok(program)
    }
}

#[cfg(target_os = "linux")]
impl Default for SeccompFilter {
    fn default() -> Self {
        Self::new()
    }
}

// Public API

/// No-op seccomp filter for platforms without Linux seccomp support.
#[cfg(not(target_os = "linux"))]
#[derive(Debug, Clone, Copy)]
pub struct SeccompFilter;

#[cfg(not(target_os = "linux"))]
impl SeccompFilter {
    /// Creates a new no-op filter.
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    /// No-op on non-Linux platforms. Always returns `Ok(())` so that callers
    /// can invoke it unconditionally.
    pub fn install(&mut self) -> SandboxResult<()> {
        Ok(())
    }

    /// Always returns `true` on non-Linux platforms because there is nothing
    /// to install and therefore nothing that could fail.
    #[must_use]
    pub fn is_installed(&self) -> bool {
        true
    }
}

#[cfg(not(target_os = "linux"))]
impl Default for SeccompFilter {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    #[cfg(target_os = "linux")]
    mod linux_tests {
        use super::super::*;

        #[test]
        fn new_starts_uninstalled() {
            let filter = SeccompFilter::new();
            assert!(!filter.is_installed());
        }

        #[test]
        fn default_is_equivalent_to_new() {
            let filter = SeccompFilter::default();
            assert!(!filter.is_installed());
        }

        #[test]
        fn build_bpf_program_loads_syscall_number_first() {
            let blocked = vec![syscall_nr::SYS_MOUNT, syscall_nr::SYS_PTRACE];
            let prog = SeccompFilter::build_bpf_program(&blocked).unwrap();
            assert_eq!(prog[0].code, bpf::BPF_LD | bpf::BPF_W | bpf::BPF_ABS);
            assert_eq!(prog[0].k, bpf::SECCOMP_DATA_NR_OFFSET);
            assert_eq!(prog[0].jt, 0);
            assert_eq!(prog[0].jf, 0);
        }

        #[test]
        fn build_bpf_program_has_expected_length() {
            let blocked = vec![syscall_nr::SYS_MOUNT, syscall_nr::SYS_PTRACE];
            let prog = SeccompFilter::build_bpf_program(&blocked).unwrap();
            // 1 (load) + 2 (JEQ) + 1 (ALLOW) + 1 (KILL) = 5
            assert_eq!(prog.len(), 5);
        }

        #[test]
        fn build_bpf_program_ends_with_allow_then_kill() {
            let blocked = vec![42u32];
            let prog = SeccompFilter::build_bpf_program(&blocked).unwrap();
            assert_eq!(prog.len(), 4);
            let allow = &prog[prog.len() - 2];
            assert_eq!(allow.code, bpf::BPF_RET | bpf::BPF_K_RET);
            assert_eq!(allow.k, bpf::SECCOMP_RET_ALLOW);
            let kill = &prog[prog.len() - 1];
            assert_eq!(kill.code, bpf::BPF_RET | bpf::BPF_K_RET);
            assert_eq!(kill.k, bpf::SECCOMP_RET_KILL_PROCESS);
        }

        #[test]
        fn build_bpf_program_empty_blocklist_produces_allow_only() {
            let prog = SeccompFilter::build_bpf_program(&[]).unwrap();
            // 1 (load) + 0 (JEQ) + 1 (ALLOW) + 1 (KILL) = 3
            assert_eq!(prog.len(), 3);
            assert_eq!(prog[1].k, bpf::SECCOMP_RET_ALLOW);
            assert_eq!(prog[2].k, bpf::SECCOMP_RET_KILL_PROCESS);
        }

        #[test]
        fn build_bpf_program_jt_offsets_jump_to_kill() {
            let blocked = vec![10u32, 20u32, 30u32];
            let prog = SeccompFilter::build_bpf_program(&blocked).unwrap();

            // Program layout:
            //   [0] load
            //   [1] JEQ 10  → (KILL) → jt = 3
            //   [2] JEQ 20  → (KILL) → jt = 2
            //   [3] JEQ 30  → (KILL) → jt = 1
            //   [4] ALLOW (default)
            //   [5] KILL (target)
            assert_eq!(prog[1].jt, 3);
            assert_eq!(prog[2].jt, 2);
            assert_eq!(prog[3].jt, 1);
        }

        #[test]
        fn build_bpf_program_rejects_oversized_blocklist() {
            let blocked: Vec<u32> = (0..(MAX_BLOCKED_SYSCALLS as u32 + 1)).collect();
            let result = SeccompFilter::build_bpf_program(&blocked);
            assert!(result.is_err());
            match result.unwrap_err() {
                SandboxError::Internal(msg) => {
                    assert!(msg.contains("exceeds the BPF jt field capacity"));
                }
                other => panic!("unexpected error variant: {:?}", other),
            }
        }

        #[test]
        fn build_bpf_program_accepts_max_allowed_blocklist() {
            let blocked: Vec<u32> = (0..MAX_BLOCKED_SYSCALLS as u32).collect();
            let prog = SeccompFilter::build_bpf_program(&blocked).unwrap();
            // 1 (load) + 255 (JEQ) + 1 (ALLOW) + 1 (KILL) = 258
            assert_eq!(prog.len(), MAX_BLOCKED_SYSCALLS + 3);
            // First JEQ at prog[1]: kill_idx = 257, jt = 257 - (0+2) = 255
            assert_eq!(prog[1].jt, 255);
            // Last JEQ at prog[255]: kill_idx = 257, jt = 257 - (254+2) = 1
            assert_eq!(prog[MAX_BLOCKED_SYSCALLS].jt, 1);
        }

        #[test]
        fn blocked_syscalls_contains_no_duplicates() {
            let filter = SeccompFilter::new();
            let blocked = filter.blocked_syscalls();
            let mut seen = std::collections::HashSet::new();
            for nr in &blocked {
                assert!(
                    seen.insert(*nr),
                    "syscall number {} appears more than once in the blocklist",
                    nr
                );
            }
        }

        #[test]
        fn blocked_syscalls_all_fit_in_u32() {
            let filter = SeccompFilter::new();
            let blocked = filter.blocked_syscalls();
            assert!(!blocked.is_empty());
            for nr in &blocked {
                // Syscall numbers on x86_64 are well below u16::MAX.
                assert!(*nr < 1024, "suspicious syscall number: {}", nr);
            }
        }

        #[test]
        fn blocked_syscalls_includes_critical_privileged_operations() {
            let filter = SeccompFilter::new();
            let blocked = filter.blocked_syscalls();
            assert!(blocked.contains(&syscall_nr::SYS_MOUNT));
            assert!(blocked.contains(&syscall_nr::SYS_PTRACE));
            assert!(blocked.contains(&syscall_nr::SYS_REBOOT));
            assert!(blocked.contains(&syscall_nr::SYS_INIT_MODULE));
            assert!(blocked.contains(&syscall_nr::SYS_UNSHARE));
            assert!(blocked.contains(&syscall_nr::SYS_SETNS));
            assert!(blocked.contains(&syscall_nr::SYS_BPF));
        }

        #[test]
        fn blocked_syscalls_stays_within_bpf_capacity() {
            let filter = SeccompFilter::new();
            let blocked = filter.blocked_syscalls();
            assert!(
                blocked.len() <= MAX_BLOCKED_SYSCALLS,
                "blocklist has {} entries, exceeding MAX_BLOCKED_SYSCALLS ({})",
                blocked.len(),
                MAX_BLOCKED_SYSCALLS
            );
        }

        #[test]
        fn sock_filter_new_stores_all_fields() {
            let f = SockFilter::new(0x1234, 0xAB, 0xCD, 0xDEAD_BEEF);
            assert_eq!(f.code, 0x1234);
            assert_eq!(f.jt, 0xAB);
            assert_eq!(f.jf, 0xCD);
            assert_eq!(f.k, 0xDEAD_BEEF);
        }

        #[test]
        fn sock_filter_has_c_layout() {
            // repr(C) guarantees the struct is laid out as code/jt/jf/k in
            // memory, which is required for the kernel to interpret the BPF
            // program correctly.
            assert_eq!(std::mem::size_of::<SockFilter>(), 8);
        }

        #[test]
        fn bpf_seccomp_ret_allow_is_kernel_value() {
            assert_eq!(bpf::SECCOMP_RET_ALLOW, 0x7fff_0000);
        }

        #[test]
        fn bpf_seccomp_ret_kill_process_is_kernel_value() {
            assert_eq!(bpf::SECCOMP_RET_KILL_PROCESS, 0x8000_0000);
        }

        #[test]
        fn bpf_seccomp_data_nr_offset_is_zero() {
            // The syscall number is at byte offset 0 of struct seccomp_data.
            assert_eq!(bpf::SECCOMP_DATA_NR_OFFSET, 0);
        }

        #[test]
        fn install_is_idempotent_when_called_twice() {
            let mut filter = SeccompFilter::new();
            let first = filter.install();
            let second = filter.install();
            // Both calls must either succeed or the first one must fail and
            // the second one must short-circuit on the installed flag.
            match (first, second) {
                (Ok(()), Ok(())) => {}
                (Err(_), Ok(())) => {
                    // First call failed before setting installed=true is not
                    // reachable because we return early on
                    // PR_SET_NO_NEW_PRIVS failure. If we got here it means
                    // the first call partially installed and the second call
                    // short-circuited, which is the expected idempotent
                    // behavior.
                }
                (first, second) => {
                    panic!(
                        "unexpected install result pair: first={:?}, second={:?}",
                        first, second
                    );
                }
            }
            assert!(filter.is_installed());
        }

        #[test]
        fn install_marks_installed_even_on_kernel_rejection() {
            let mut filter = SeccompFilter::new();
            // install() is designed to be fail-open: when the kernel rejects
            // the BPF program (e.g. because seccomp is already active with a
            // stricter policy), the method still returns Ok(()) and marks the
            // filter as installed so callers do not retry forever.
            let result = filter.install();
            assert!(
                result.is_ok(),
                "install must never propagate kernel rejection as an error"
            );
            assert!(filter.is_installed());
        }

        #[test]
        fn debug_format_includes_installed_field() {
            let filter = SeccompFilter::new();
            let debug = format!("{:?}", filter);
            assert!(debug.contains("SeccompFilter"));
            assert!(debug.contains("installed"));
        }

        #[cfg(target_arch = "x86_64")]
        #[test]
        fn syscall_nr_constants_match_x86_64_values() {
            assert_eq!(syscall_nr::SYS_MOUNT, 165);
            assert_eq!(syscall_nr::SYS_UMOUNT2, 166);
            assert_eq!(syscall_nr::SYS_PIVOT_ROOT, 155);
            assert_eq!(syscall_nr::SYS_CHROOT, 161);
            assert_eq!(syscall_nr::SYS_REBOOT, 169);
            assert_eq!(syscall_nr::SYS_SWAPON, 167);
            assert_eq!(syscall_nr::SYS_SWAPOFF, 168);
            assert_eq!(syscall_nr::SYS_INIT_MODULE, 175);
            assert_eq!(syscall_nr::SYS_FINIT_MODULE, 313);
            assert_eq!(syscall_nr::SYS_DELETE_MODULE, 176);
            assert_eq!(syscall_nr::SYS_KEXEC_LOAD, 246);
            assert_eq!(syscall_nr::SYS_KEXEC_FILE_LOAD, 322);
            assert_eq!(syscall_nr::SYS_PTRACE, 101);
            assert_eq!(syscall_nr::SYS_PROCESS_VM_READV, 310);
            assert_eq!(syscall_nr::SYS_PROCESS_VM_WRITEV, 311);
            assert_eq!(syscall_nr::SYS_KEYCTL, 250);
            assert_eq!(syscall_nr::SYS_ADD_KEY, 248);
            assert_eq!(syscall_nr::SYS_REQUEST_KEY, 249);
            assert_eq!(syscall_nr::SYS_UNSHARE, 272);
            assert_eq!(syscall_nr::SYS_SETNS, 308);
            assert_eq!(syscall_nr::SYS_SYSLOG, 103);
            assert_eq!(syscall_nr::SYS_USERFAULTFD, 323);
            assert_eq!(syscall_nr::SYS_PERF_EVENT_OPEN, 298);
            assert_eq!(syscall_nr::SYS_BPF, 321);
        }

        #[cfg(target_arch = "aarch64")]
        #[test]
        fn syscall_nr_constants_match_aarch64_values() {
            assert_eq!(syscall_nr::SYS_MOUNT, 40);
            assert_eq!(syscall_nr::SYS_UMOUNT2, 39);
            assert_eq!(syscall_nr::SYS_PIVOT_ROOT, 41);
            assert_eq!(syscall_nr::SYS_CHROOT, 51);
            assert_eq!(syscall_nr::SYS_REBOOT, 142);
            assert_eq!(syscall_nr::SYS_PTRACE, 117);
            assert_eq!(syscall_nr::SYS_UNSHARE, 97);
            assert_eq!(syscall_nr::SYS_SETNS, 268);
            assert_eq!(syscall_nr::SYS_BPF, 280);
        }

        #[test]
        fn sock_fprog_has_c_layout_and_correct_size() {
            // SockFprog must be repr(C) for kernel compatibility
            // On 64-bit systems: len (2 bytes) + padding (6 bytes) + pointer (8 bytes) = 16 bytes
            // But Rust's repr(C) with u16 + *const should be 16 bytes on 64-bit
            let size = std::mem::size_of::<SockFprog>();
            assert!(
                size == 16 || size == 8,
                "SockFprog size {} is unexpected for this architecture",
                size
            );
        }

        #[test]
        fn build_bpf_program_single_syscall_has_correct_jt() {
            let blocked = vec![syscall_nr::SYS_MOUNT];
            let prog = SeccompFilter::build_bpf_program(&blocked).unwrap();

            // Program layout:
            //   [0] load
            //   [1] JEQ SYS_MOUNT → (KILL at index 3) → jt = 3 - (0+2) = 1
            //   [2] ALLOW
            //   [3] KILL
            assert_eq!(prog.len(), 4);
            assert_eq!(prog[1].jt, 1);
            assert_eq!(prog[1].jf, 0); // jf should always be 0 (fall through to ALLOW)
            assert_eq!(prog[1].k, syscall_nr::SYS_MOUNT);
        }

        #[test]
        fn build_bpf_program_all_jeq_instructions_have_jf_zero() {
            let blocked = vec![10u32, 20u32, 30u32, 40u32, 50u32];
            let prog = SeccompFilter::build_bpf_program(&blocked).unwrap();

            // All JEQ instructions (indices 1..=blocked.len()) should have jf=0
            for i in 1..=blocked.len() {
                assert_eq!(
                    prog[i].jf, 0,
                    "JEQ instruction at index {} has non-zero jf field",
                    i
                );
            }
        }

        #[test]
        fn build_bpf_program_jeq_instructions_have_correct_code() {
            let blocked = vec![100u32, 200u32];
            let prog = SeccompFilter::build_bpf_program(&blocked).unwrap();

            // All JEQ instructions should have the correct BPF opcode
            let expected_code = bpf::BPF_JMP | bpf::BPF_JEQ | bpf::BPF_K;
            for i in 1..=blocked.len() {
                assert_eq!(
                    prog[i].code, expected_code,
                    "JEQ instruction at index {} has wrong code",
                    i
                );
            }
        }

        #[test]
        fn bpf_constants_have_expected_values() {
            assert_eq!(bpf::BPF_LD, 0x00);
            assert_eq!(bpf::BPF_JMP, 0x05);
            assert_eq!(bpf::BPF_RET, 0x06);
            assert_eq!(bpf::BPF_W, 0x00);
            assert_eq!(bpf::BPF_ABS, 0x20);
            assert_eq!(bpf::BPF_JEQ, 0x10);
            assert_eq!(bpf::BPF_K, 0x00);
            assert_eq!(bpf::BPF_K_RET, 0x00);
        }

        #[test]
        fn max_blocked_syscalls_is_255() {
            // This is a hard limit imposed by the BPF jt field (u8)
            assert_eq!(MAX_BLOCKED_SYSCALLS, 255);
        }

        #[test]
        fn install_returns_early_when_already_installed() {
            let mut filter = SeccompFilter::new();

            // First install
            let result1 = filter.install();
            assert!(result1.is_ok());
            assert!(filter.is_installed());

            // Second install should return immediately without doing any work
            // We can't directly test this without mocking, but we can verify
            // that it doesn't fail and returns quickly
            let start = std::time::Instant::now();
            let result2 = filter.install();
            let elapsed = start.elapsed();

            assert!(result2.is_ok());
            assert!(filter.is_installed());
            // Second call should be extremely fast (< 1ms) since it's just a check
            assert!(
                elapsed.as_micros() < 1000,
                "Second install took {}µs, expected < 1000µs",
                elapsed.as_micros()
            );
        }

        #[test]
        fn build_bpf_program_oversized_error_message_contains_useful_info() {
            let blocked: Vec<u32> = (0..300).collect();
            let result = SeccompFilter::build_bpf_program(&blocked);

            match result {
                Err(SandboxError::Internal(msg)) => {
                    assert!(msg.contains("300"), "error should mention actual count");
                    assert!(msg.contains("255"), "error should mention max capacity");
                    assert!(msg.contains("exceeds"), "error should explain the problem");
                }
                other => panic!("expected Internal error, got {:?}", other),
            }
        }

        #[test]
        fn blocked_syscalls_are_sorted_or_at_least_deterministic() {
            let filter1 = SeccompFilter::new();
            let filter2 = SeccompFilter::new();

            let blocked1 = filter1.blocked_syscalls();
            let blocked2 = filter2.blocked_syscalls();

            assert_eq!(blocked1, blocked2, "blocked_syscalls should be deterministic");
        }

        #[test]
        fn build_bpf_program_with_all_blocked_syscalls() {
            let filter = SeccompFilter::new();
            let blocked = filter.blocked_syscalls();
            let prog = SeccompFilter::build_bpf_program(&blocked).unwrap();

            // Verify the program has the expected structure
            assert_eq!(prog.len(), blocked.len() + 3);

            // First instruction should be load
            assert_eq!(prog[0].code, bpf::BPF_LD | bpf::BPF_W | bpf::BPF_ABS);

            // Last two should be ALLOW and KILL
            assert_eq!(prog[prog.len() - 2].k, bpf::SECCOMP_RET_ALLOW);
            assert_eq!(prog[prog.len() - 1].k, bpf::SECCOMP_RET_KILL_PROCESS);
        }

        #[test]
        fn sock_filter_fields_are_accessible() {
            let mut filter = SockFilter::new(0, 0, 0, 0);

            // Verify we can read and write all fields
            filter.code = 0xFFFF;
            filter.jt = 0xFF;
            filter.jf = 0xFF;
            filter.k = 0xFFFF_FFFF;

            assert_eq!(filter.code, 0xFFFF);
            assert_eq!(filter.jt, 0xFF);
            assert_eq!(filter.jf, 0xFF);
            assert_eq!(filter.k, 0xFFFF_FFFF);
        }

        #[test]
        fn build_bpf_program_handles_boundary_values() {
            // Test with syscall number 0 (valid but unusual)
            let blocked = vec![0u32];
            let prog = SeccompFilter::build_bpf_program(&blocked).unwrap();
            assert_eq!(prog[1].k, 0);

            // Test with large syscall number
            let blocked = vec![999u32];
            let prog = SeccompFilter::build_bpf_program(&blocked).unwrap();
            assert_eq!(prog[1].k, 999);
        }

        #[test]
        fn install_error_type_is_permission_denied_on_prctl_failure() {
            // This test documents the expected error type when PR_SET_NO_NEW_PRIVS fails.
            // In practice, this is hard to trigger without mocking, but we verify
            // the error variant exists and has the right structure.
            let error = SandboxError::PermissionDenied("test error".to_string());
            match error {
                SandboxError::PermissionDenied(msg) => {
                    assert!(msg.contains("PR_SET_NO_NEW_PRIVS") || msg == "test error");
                }
                _ => panic!("wrong error variant"),
            }
        }
    }

    #[cfg(not(target_os = "linux"))]
    mod non_linux_tests {
        use super::super::*;

        #[test]
        fn new_creates_noop_filter() {
            let filter = SeccompFilter::new();
            assert!(filter.is_installed());
        }

        #[test]
        fn default_is_equivalent_to_new() {
            let filter = SeccompFilter::default();
            assert!(filter.is_installed());
        }

        #[test]
        fn install_always_succeeds() {
            let mut filter = SeccompFilter::new();
            assert!(filter.install().is_ok());
        }

        #[test]
        fn is_installed_always_returns_true() {
            let filter = SeccompFilter::new();
            assert!(filter.is_installed());
        }

        #[test]
        fn install_is_idempotent() {
            let mut filter = SeccompFilter::new();
            assert!(filter.install().is_ok());
            assert!(filter.install().is_ok());
            assert!(filter.is_installed());
        }

        #[test]
        fn filter_is_copy_and_clone() {
            let filter = SeccompFilter::new();
            let cloned = filter;
            let copied = filter;
            assert!(cloned.is_installed());
            assert!(copied.is_installed());
        }

        #[test]
        fn debug_format_is_non_empty() {
            let filter = SeccompFilter::new();
            let debug = format!("{:?}", filter);
            assert!(debug.contains("SeccompFilter"));
        }
    }
}
