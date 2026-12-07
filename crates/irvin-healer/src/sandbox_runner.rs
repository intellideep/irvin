//! Sandbox-based test execution for fix verification.
//!
//! The remediation loop uses this module to run the verification command
//! after applying a candidate patch. The command executes inside the
//! same sandbox that the rest of the project uses for untrusted code, so
//! a broken patch cannot escape the workspace, exfiltrate data over the
//! network or exceed its resource budget.
//!
//! The runner classifies the sandbox result into one of four outcomes.
//! `Passed` means the command exited with code zero and was not killed by
//! the sandbox. `Failed` means it exited with a non-zero code.
//! `TimedOut` means the sandbox aborted it after the configured timeout.
//! `SeccompKilled` means the sandbox's system call filter terminated it,
//! which usually points to the command attempting an operation that the
//! policy forbids.
//!
//! The runner also parses the captured output to identify individual
//! failed test names. The parsing is best effort and language specific,
//! because every test framework prints failures in its own format. A
//! failure to parse is not an error: the caller can still decide what to
//! do with the exit code alone.

use irvin_core::Result;
use irvin_sandbox::{CommandOutput, SandboxConfig, SandboxError, SandboxExecutor};
use regex::Regex;
use std::path::PathBuf;
use std::sync::OnceLock;
use tracing::{debug, info};

/// Outcome of a sandbox test execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TestOutcome {
    /// The command exited with code zero and was not killed by the
    /// sandbox.
    Passed,
    /// The command exited with a non-zero code.
    Failed,
    /// The sandbox aborted the command after the configured timeout.
    TimedOut,
    /// The sandbox's seccomp filter terminated the command.
    SeccompKilled,
}

impl std::fmt::Display for TestOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Passed => write!(f, "passed"),
            Self::Failed => write!(f, "failed"),
            Self::TimedOut => write!(f, "timed_out"),
            Self::SeccompKilled => write!(f, "seccomp_killed"),
        }
    }
}

/// Result of a sandbox test execution.
#[derive(Debug, Clone)]
pub struct TestResult {
    /// Classified outcome of the execution.
    pub outcome: TestOutcome,
    /// Everything the command wrote to standard output.
    pub stdout: String,
    /// Everything the command wrote to standard error. For test runners
    /// this is where the failure details usually live.
    pub stderr: String,
    /// Exit code reported by the sandbox. Always present, even when the
    /// command was killed by the sandbox itself.
    pub exit_code: i32,
    /// Wall clock duration of the execution in milliseconds, measured by
    /// the sandbox.
    pub duration_ms: u64,
}

impl TestResult {
    /// Returns true when the outcome is `Passed`.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.outcome == TestOutcome::Passed
    }

    /// Returns a one line summary suitable for logs.
    #[must_use]
    pub fn summary(&self) -> String {
        format!(
            "Test {}: exit_code={}, duration={}ms",
            self.outcome, self.exit_code, self.duration_ms
        )
    }
}

/// Runs test commands inside the sandbox and parses their output.
///
/// Construct once per workspace and reuse. The runner is stateless
/// between calls; the sandbox executor it wraps is itself designed to be
/// shared.
#[derive(Debug)]
pub struct SandboxRunner {
    executor: SandboxExecutor,
    default_timeout_secs: u64,
}

impl SandboxRunner {
    /// Convenience constructor used by tests and by callers that do not
    /// have access to the full subsystem config. Builds a runner with
    /// healer defaults and a freshly-resolved sandbox subsystem from the
    /// process environment.
    pub fn new(workspace_root: PathBuf, default_timeout_secs: u64) -> Result<Self> {
        Self::with_config(
            workspace_root,
            default_timeout_secs,
            &irvin_config::HealerSubsystemConfig::default(),
            &irvin_config::SandboxSubsystemConfig::from_env(),
        )
    }

    /// Creates a runner with limits taken from the healer subsystem
    /// configuration.
    ///
    /// The workspace root anchors the sandbox `pivot_root`. The default
    /// timeout applies whenever a call does not supply its own. Memory
    /// and process limits come from the configuration, as does the
    /// network policy. Isolation flags (disabled, unsafe fallback, tmp
    /// base) come from the canonical sandbox subsystem, never from the
    /// process environment directly.
    pub fn with_config(
        workspace_root: PathBuf,
        default_timeout_secs: u64,
        healer_config: &irvin_config::HealerSubsystemConfig,
        sandbox_config: &irvin_config::SandboxSubsystemConfig,
    ) -> Result<Self> {
        let mut config = SandboxConfig::from_subsystem_config(workspace_root, sandbox_config);
        config.max_memory = healer_config.sandbox_max_memory_bytes;
        config.max_cpu_time = default_timeout_secs;
        config.max_processes = healer_config.sandbox_max_processes;
        config.allow_network = healer_config.sandbox_allow_network;
        Ok(Self {
            executor: SandboxExecutor::new(config),
            default_timeout_secs,
        })
    }

    /// Runs a test command in the sandbox.
    ///
    /// The timeout is the caller supplied value when present, otherwise
    /// the default configured at construction time. The command runs
    /// with the memory and process limits captured in the sandbox
    /// config, and the outcome is classified into a `TestOutcome`.
    pub async fn run_test(
        &self,
        command: &str,
        timeout_secs: Option<u64>,
    ) -> Result<TestResult> {
        let timeout = timeout_secs.unwrap_or(self.default_timeout_secs);
        info!(command, timeout_secs = timeout, "running test in sandbox");

        let output = self
            .executor
            .execute(command, timeout)
            .await
            .map_err(map_sandbox_error)?;

        let outcome = classify_outcome(&output);
        debug!(
            outcome = %outcome,
            exit_code = output.exit_code,
            duration_ms = output.duration_ms,
            "test execution finished"
        );

        Ok(TestResult {
            outcome,
            stdout: output.stdout,
            stderr: output.stderr,
            exit_code: output.exit_code,
            duration_ms: output.duration_ms,
        })
    }

    /// Runs a single named test with the appropriate framework command.
    pub async fn run_specific_test(
        &self,
        test_name: &str,
        base_verify_command: &str,
        timeout_secs: Option<u64>,
    ) -> Result<TestResult> {
        let base = base_verify_command.trim();
        if base.is_empty() || base.starts_with("echo") {
            return Err(irvin_core::IrvinError::validation(
                "No usable verify command configured to run a specific test",
            ));
        }
        let command = derive_specific_test_command(base, test_name);
        self.run_test(&command, timeout_secs).await
    }

    /// Extracts the names of the tests that failed from the captured
    /// output.
    ///
    /// Each supported language has its own output format and the parsing
    /// is best effort. Returning an empty vector means either that no
    /// failure was found or that the format was not recognized. Callers
    /// should still consult the outcome and exit code to decide what to
    /// do.
    #[must_use]
    pub fn extract_failed_tests(&self, output: &TestResult, language: &str) -> Vec<String> {
        let patterns = failure_patterns();
        let regex = match language {
            "rust" => &patterns.rust,
            "python" => &patterns.python,
            "javascript" => &patterns.javascript,
            "go" => &patterns.go,
            _ => return Vec::new(),
        };

        regex
            .captures_iter(&output.stdout)
            .filter_map(|caps| {
                caps.iter()
                    .skip(1)
                    .flatten()
                    .next()
                    .map(|m| m.as_str().trim().to_string())
            })
            .collect()
    }
}

/// Classifies a sandbox execution into a `TestOutcome`.
///
/// The two sandbox specific flags take precedence over the exit code,
/// because a command that times out or is killed by seccomp usually
/// reports a synthetic non-zero code that would otherwise look like an
/// ordinary failure.
fn classify_outcome(output: &CommandOutput) -> TestOutcome {
    if output.timed_out {
        return TestOutcome::TimedOut;
    }
    if output.seccomp_killed {
        return TestOutcome::SeccompKilled;
    }
    if output.exit_code == 0 {
        TestOutcome::Passed
    } else {
        TestOutcome::Failed
    }
}

/// Maps a `SandboxError` into the equivalent `IrvinError`.
///
/// The mapping preserves the general category so that upstream code can
/// decide whether the failure is retryable, configurable or fatal.
/// Storage errors cover filesystem and permission problems, config
/// errors cover missing shells and unsupported platforms, everything
/// else maps to an internal error because it originates in the sandbox
/// itself rather than in the user's environment.
fn map_sandbox_error(err: SandboxError) -> irvin_core::IrvinError {
    use irvin_core::IrvinError;
    match err {
        SandboxError::KernelMissingFeature(msg) => {
            IrvinError::internal(format!("Sandbox kernel feature missing: {}", msg))
        }
        SandboxError::ResourceExhausted(msg) => {
            IrvinError::internal(format!("Sandbox resource exhausted: {}", msg))
        }
        SandboxError::Timeout(secs) => {
            IrvinError::internal(format!("Sandbox timeout after {}s", secs))
        }
        SandboxError::PermissionDenied(msg) => IrvinError::storage(msg),
        SandboxError::BlockedSyscall(msg) => {
            IrvinError::internal(format!("Blocked syscall: {}", msg))
        }
        SandboxError::FilesystemError(msg) => IrvinError::storage(msg),
        SandboxError::ProcessError(msg) => IrvinError::internal(msg),
        SandboxError::ChildError(msg) => IrvinError::internal(msg),
        SandboxError::UnsupportedOS(msg) => IrvinError::config(msg),
        SandboxError::ShellNotFound(msg) => IrvinError::config(msg),
        SandboxError::SeccompError(msg) => IrvinError::internal(msg),
        SandboxError::Internal(msg) => IrvinError::internal(msg),
        SandboxError::IoError(e) => {
            IrvinError::storage_with_source("Sandbox I/O error", e)
        }
        SandboxError::NetworkConfig(msg) => {
            IrvinError::config(format!("Sandbox network config: {}", msg))
        }
        SandboxError::DnsResolution(msg) => {
            IrvinError::internal(format!("Sandbox DNS resolution: {}", msg))
        }
    }
}

/// Regexes for extracting failed test names from framework output.
///
/// Compiled once per process through a `OnceLock` because the patterns
/// never change and regex compilation is not free.
struct FailurePatterns {
    rust: Regex,
    python: Regex,
    javascript: Regex,
    go: Regex,
}

fn failure_patterns() -> &'static FailurePatterns {
    static PATTERNS: OnceLock<FailurePatterns> = OnceLock::new();
    PATTERNS.get_or_init(|| FailurePatterns {
        rust: Regex::new(r"test\s+([\w:]+)\s+\.\.\.\s+FAILED")
            .expect("static rust test failure regex"),
        python: Regex::new(r"(?:FAILED\s+([\w/.]+::[\w]+))|(?:([\w/.]+::[\w]+)\s+FAILED)")
            .expect("static python test failure regex"),
        javascript: Regex::new(r"✕\s+(.+)")
            .expect("static javascript test failure regex"),
        go: Regex::new(r"---\s+FAIL:\s+(\w+)")
            .expect("static go test failure regex"),
    })
}

fn derive_specific_test_command(base_verify_command: &str, test_name: &str) -> String {
    let trimmed = base_verify_command.trim();
    let clean = trimmed
        .trim_end_matches("2>&1")
        .trim_end_matches("> /dev/null")
        .trim();
    let first_token = clean.split_whitespace().next().unwrap_or("");
    match first_token {
        "cargo" => format!("cargo test {} -- --nocapture", test_name),
        "pytest" | "python" if clean.contains("pytest") => {
            format!("pytest {} -v", test_name)
        }
        "npm" | "yarn" | "pnpm" => {
            format!("{} test -- {} --verbose", first_token, test_name)
        }
        "npx" if clean.contains("jest") => format!("npx jest {} --verbose", test_name),
        "go" => format!("go test -run {} -v", test_name),
        "mvn" => format!("mvn test -Dtest={}", test_name),
        "gradle" => format!("gradle test --tests {}", test_name),
        "make" => format!("{} TEST_FILTER={}", clean, test_name),
        _ => format!("{} {}", clean, test_name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_runner() -> SandboxRunner {
        SandboxRunner::with_config(
            PathBuf::from("/tmp"),
            60,
            &irvin_config::HealerSubsystemConfig::default(),
            &irvin_config::SandboxSubsystemConfig::default(),
        )
        .expect("test runner must be constructible")
    }

    fn result_with_stdout(stdout: &str, exit_code: i32, outcome: TestOutcome) -> TestResult {
        TestResult {
            outcome,
            stdout: stdout.to_string(),
            stderr: String::new(),
            exit_code,
            duration_ms: 100,
        }
    }

    #[test]
    fn test_outcome_display_is_stable() {
        assert_eq!(TestOutcome::Passed.to_string(), "passed");
        assert_eq!(TestOutcome::Failed.to_string(), "failed");
        assert_eq!(TestOutcome::TimedOut.to_string(), "timed_out");
        assert_eq!(TestOutcome::SeccompKilled.to_string(), "seccomp_killed");
    }

    #[test]
    fn test_result_passed_only_for_passed_outcome() {
        for outcome in [
            TestOutcome::Failed,
            TestOutcome::TimedOut,
            TestOutcome::SeccompKilled,
        ] {
            let result = result_with_stdout("", 1, outcome);
            assert!(!result.passed(), "outcome {:?} must not pass", outcome);
        }
        let result = result_with_stdout("", 0, TestOutcome::Passed);
        assert!(result.passed());
    }

    #[test]
    fn test_result_summary_includes_exit_code_and_duration() {
        let result = TestResult {
            outcome: TestOutcome::Failed,
            stdout: String::new(),
            stderr: String::new(),
            exit_code: 101,
            duration_ms: 1500,
        };
        let summary = result.summary();
        assert!(summary.contains("failed"));
        assert!(summary.contains("101"));
        assert!(summary.contains("1500"));
    }

    #[test]
    fn classify_outcome_returns_passed_for_zero_exit() {
        let output = CommandOutput {
            exit_code: 0,
            stdout: String::new(),
            stderr: String::new(),
            duration_ms: 100,
            timed_out: false,
            seccomp_killed: false,
        };
        assert_eq!(classify_outcome(&output), TestOutcome::Passed);
    }

    #[test]
    fn classify_outcome_returns_failed_for_non_zero_exit() {
        let output = CommandOutput {
            exit_code: 1,
            stdout: String::new(),
            stderr: String::new(),
            duration_ms: 100,
            timed_out: false,
            seccomp_killed: false,
        };
        assert_eq!(classify_outcome(&output), TestOutcome::Failed);
    }

    #[test]
    fn classify_outcome_returns_timed_out_when_flagged() {
        let output = CommandOutput {
            exit_code: 124,
            stdout: String::new(),
            stderr: String::new(),
            duration_ms: 60_000,
            timed_out: true,
            seccomp_killed: false,
        };
        assert_eq!(classify_outcome(&output), TestOutcome::TimedOut);
    }

    #[test]
    fn classify_outcome_returns_seccomp_killed_when_flagged() {
        let output = CommandOutput {
            exit_code: 159,
            stdout: String::new(),
            stderr: String::new(),
            duration_ms: 50,
            timed_out: false,
            seccomp_killed: true,
        };
        assert_eq!(classify_outcome(&output), TestOutcome::SeccompKilled);
    }

    #[test]
    fn classify_outcome_prefers_timeout_over_exit_code() {
        // A timed out command may still report a synthetic exit code.
        // The timeout flag must win so the caller does not treat the
        // failure as an ordinary test failure.
        let output = CommandOutput {
            exit_code: 0,
            stdout: String::new(),
            stderr: String::new(),
            duration_ms: 60_000,
            timed_out: true,
            seccomp_killed: false,
        };
        assert_eq!(classify_outcome(&output), TestOutcome::TimedOut);
    }

    #[test]
    fn extract_failed_tests_rust() {
        let runner = test_runner();
        let output = result_with_stdout(
            "running 3 tests\n\
             test test_one ... ok\n\
             test test_two ... FAILED\n\
             test test_three ... ok\n\
             \n\
             test result: FAILED. 2 passed; 1 failed",
            101,
            TestOutcome::Failed,
        );
        let failed = runner.extract_failed_tests(&output, "rust");
        assert_eq!(failed, vec!["test_two".to_string()]);
    }

    #[test]
    fn extract_failed_tests_rust_with_namespaced_test() {
        let runner = test_runner();
        let output = result_with_stdout(
            "test module::nested::test_name ... FAILED\n",
            101,
            TestOutcome::Failed,
        );
        let failed = runner.extract_failed_tests(&output, "rust");
        assert_eq!(failed, vec!["module::nested::test_name".to_string()]);
    }

    #[test]
    fn extract_failed_tests_python() {
        let runner = test_runner();
        let output = result_with_stdout(
            "tests/test_app.py::test_one PASSED\n\
             tests/test_app.py::test_two FAILED\n\
             tests/test_app.py::test_three PASSED",
            1,
            TestOutcome::Failed,
        );
        let failed = runner.extract_failed_tests(&output, "python");
        assert_eq!(failed, vec!["tests/test_app.py::test_two".to_string()]);
    }

    #[test]
    fn extract_failed_tests_javascript() {
        let runner = test_runner();
        let output = result_with_stdout(
            "✓ should pass\n\
             ✕ should fail when input is invalid\n\
             ✓ should pass again",
            1,
            TestOutcome::Failed,
        );
        let failed = runner.extract_failed_tests(&output, "javascript");
        assert_eq!(failed, vec!["should fail when input is invalid".to_string()]);
    }

    #[test]
    fn extract_failed_tests_go() {
        let runner = test_runner();
        let output = result_with_stdout(
            "=== RUN   TestAdd\n\
             --- FAIL: TestAdd (0.00s)\n\
             === RUN   TestSub\n\
             --- PASS: TestSub (0.00s)",
            1,
            TestOutcome::Failed,
        );
        let failed = runner.extract_failed_tests(&output, "go");
        assert_eq!(failed, vec!["TestAdd".to_string()]);
    }

    #[test]
    fn extract_failed_tests_multiple_entries() {
        let runner = test_runner();
        let output = result_with_stdout(
            "test a ... FAILED\n\
             test b ... FAILED\n\
             test c ... FAILED\n",
            101,
            TestOutcome::Failed,
        );
        let failed = runner.extract_failed_tests(&output, "rust");
        assert_eq!(failed.len(), 3);
        assert_eq!(failed, vec!["a", "b", "c"]);
    }

    #[test]
    fn extract_failed_tests_returns_empty_for_unknown_language() {
        let runner = test_runner();
        let output = result_with_stdout("test a ... FAILED\n", 101, TestOutcome::Failed);
        assert!(runner.extract_failed_tests(&output, "cobol").is_empty());
    }

    #[test]
    fn extract_failed_tests_returns_empty_for_passing_output() {
        let runner = test_runner();
        let output = result_with_stdout(
            "test test_one ... ok\n\
             test test_two ... ok\n",
            0,
            TestOutcome::Passed,
        );
        assert!(runner.extract_failed_tests(&output, "rust").is_empty());
    }

    #[test]
    fn extract_failed_tests_reads_only_stdout() {
        // Some runners write failures to stderr. The extractor today
        // reads stdout only, and this test documents that contract so
        // a future change to scan stderr is a conscious decision.
        let runner = test_runner();
        let output = TestResult {
            outcome: TestOutcome::Failed,
            stdout: String::new(),
            stderr: "test a ... FAILED\n".to_string(),
            exit_code: 101,
            duration_ms: 100,
        };
        assert!(runner.extract_failed_tests(&output, "rust").is_empty());
    }

    #[test]
    fn map_sandbox_error_preserves_category() {
        use irvin_core::IrvinError;

        let err = map_sandbox_error(SandboxError::UnsupportedOS("windows".to_string()));
        assert!(matches!(err, IrvinError::Config { .. }));

        let err = map_sandbox_error(SandboxError::ShellNotFound("/bin/sh".to_string()));
        assert!(matches!(err, IrvinError::Config { .. }));

        let err = map_sandbox_error(SandboxError::FilesystemError("permission".to_string()));
        assert!(matches!(err, IrvinError::Storage { .. }));

        let err = map_sandbox_error(SandboxError::Timeout(60));
        assert!(matches!(err, IrvinError::Internal { .. }));

        let err = map_sandbox_error(SandboxError::SeccompError("filter".to_string()));
        assert!(matches!(err, IrvinError::Internal { .. }));
    }

    #[test]
    fn map_sandbox_error_io_becomes_storage_with_source() {
        use irvin_core::IrvinError;
        let io_err = std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied");
        let err = map_sandbox_error(SandboxError::IoError(io_err));
        match err {
            IrvinError::Storage { source_description, .. } => {
                assert!(source_description.is_some());
            }
            other => panic!("expected Storage variant, got {:?}", other),
        }
    }

    #[test]
    fn with_config_captures_default_timeout() {
        let runner = SandboxRunner::with_config(
            PathBuf::from("/tmp"),
            42,
            &irvin_config::HealerSubsystemConfig::default(),
            &irvin_config::SandboxSubsystemConfig::default(),
        )
        .expect("runner");
        assert_eq!(runner.default_timeout_secs, 42);
    }

    #[test]
    fn new_uses_default_timeout_as_supplied() {
        let runner = SandboxRunner::new(PathBuf::from("/tmp"), 7).expect("runner");
        assert_eq!(runner.default_timeout_secs, 7);
    }

    #[tokio::test]
    async fn run_specific_test_rejects_empty_base_command() {
        let runner = test_runner();
        let err = runner
            .run_specific_test("test_x", "", None)
            .await
            .expect_err("must reject empty base command");
        assert!(
            err.to_string().contains("No usable verify command"),
            "unexpected error message: {}",
            err
        );
    }

    #[tokio::test]
    async fn run_specific_test_rejects_echo_base_command() {
        let runner = test_runner();
        let err = runner
            .run_specific_test("test_x", "echo ok", None)
            .await
            .expect_err("must reject echo base command");
        assert!(
            err.to_string().contains("No usable verify command"),
            "unexpected error message: {}",
            err
        );
    }

    #[test]
    fn map_sandbox_error_remaining_variants_preserve_category() {
        use irvin_core::IrvinError;

        let cases: &[(&str, fn(&IrvinError) -> bool)] = &[
            ("blocked_syscall", |e| matches!(e, IrvinError::Internal { .. })),
            ("resource", |e| matches!(e, IrvinError::Internal { .. })),
            ("kernel", |e| matches!(e, IrvinError::Internal { .. })),
            ("permission", |e| matches!(e, IrvinError::Storage { .. })),
            ("process", |e| matches!(e, IrvinError::Internal { .. })),
            ("child", |e| matches!(e, IrvinError::Internal { .. })),
            ("internal", |e| matches!(e, IrvinError::Internal { .. })),
            ("network", |e| matches!(e, IrvinError::Config { .. })),
            ("dns", |e| matches!(e, IrvinError::Internal { .. })),
        ];

        let errors = vec![
            map_sandbox_error(SandboxError::BlockedSyscall("ptrace".into())),
            map_sandbox_error(SandboxError::ResourceExhausted("mem".into())),
            map_sandbox_error(SandboxError::KernelMissingFeature("userns".into())),
            map_sandbox_error(SandboxError::PermissionDenied("cap".into())),
            map_sandbox_error(SandboxError::ProcessError("spawn".into())),
            map_sandbox_error(SandboxError::ChildError("wait".into())),
            map_sandbox_error(SandboxError::Internal("oops".into())),
            map_sandbox_error(SandboxError::NetworkConfig("bad".into())),
            map_sandbox_error(SandboxError::DnsResolution("nx".into())),
        ];

        for (err, (name, check)) in errors.iter().zip(cases.iter()) {
            assert!(check(err), "variant {} mapped to wrong category: {:?}", name, err);
        }
    }
}
