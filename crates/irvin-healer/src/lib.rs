//! Error diagnosis and self-healing remediation for Irvin.
//!
//! The healer consumes failing error output from a build, test run or
//! runtime crash and produces a fix without human intervention. The
//! process is split into four stages that live in their own modules.
//!
//! The `diagnosis` module turns a raw stacktrace into a structured
//! diagnosis: language detection, error classification, primary and
//! related locations, extracted keywords and a suggested fix strategy.
//!
//! The `sandbox_runner` module executes commands inside the same sandbox
//! used elsewhere in the project so that untrusted code cannot escape
//! the workspace. It classifies the outcome into passed, failed, timed
//! out or killed by the seccomp filter.
//!
//! The `loop_engine` module drives the actual remediation. It calls an
//! LLM to generate a candidate patch, applies it, runs the verification
//! command and rolls back on failure. Every step is recorded so the
//! session can be inspected later.
//!
//! The `store` module persists attempts to SQLite. It records the
//! diagnosis, the generated patch, the sandbox output and the final
//! status of every attempt, which lets the healer resume a session after
//! a restart and lets the CLI show a history of past fixes.
//!
//! The public API re-exported at the crate root is the complete surface
//! that the engine and the SDK are expected to consume. Submodule paths
//! remain public so that advanced callers can reach the helpers, but the
//! flat re-exports are the recommended entry point.

pub mod diagnosis;
pub mod loop_engine;
pub mod sandbox_runner;
pub mod store;

pub use diagnosis::{
    ErrorDiagnosis, ErrorLocation, ErrorType, FixStrategy, StacktraceAnalyzer,
};
pub use loop_engine::{
    HealerEvent, HealingAttempt, HealingConfig, HealingResult, RemediationLoop,
};
pub use sandbox_runner::{SandboxRunner, TestOutcome, TestResult};
pub use store::{AttemptStatus, HealerAttempt, HealerAttemptStore};

#[cfg(test)]
mod tests {
    //! Integration style tests for the crate contract.
    //!
    //! These tests exercise the public surface exactly as an external
    //! consumer would: they import from the crate root, construct the
    //! main types and verify that the combination produces the expected
    //! behaviour. They are not unit tests for any single module, which
    //! is why they live at the crate root rather than inside each
    //! submodule.

    use super::*;
    use std::path::PathBuf;

    #[test]
    fn error_type_display_is_human_readable() {
        assert_eq!(ErrorType::CompilationError.to_string(), "Compilation Error");
        assert_eq!(ErrorType::RuntimePanic.to_string(), "Runtime Panic");
        assert_eq!(ErrorType::TestFailure.to_string(), "Test Failure");
        assert_eq!(ErrorType::ImportError.to_string(), "Import Error");
        assert_eq!(ErrorType::Unknown.to_string(), "Unknown Error");
    }

    #[test]
    fn fix_strategy_description_is_available_for_every_variant() {
        for strategy in [
            FixStrategy::AddErrorHandling,
            FixStrategy::FixImport,
            FixStrategy::FixTypeMismatch,
            FixStrategy::FixAssertion,
            FixStrategy::FixBoundsCheck,
            FixStrategy::Generic,
        ] {
            assert!(
                !strategy.description().is_empty(),
                "variant {:?} must describe itself",
                strategy
            );
        }
    }

    #[test]
    fn stacktrace_analyzer_full_pipeline_rust_panic() {
        let analyzer = StacktraceAnalyzer::new(PathBuf::from("/workspace"));
        let error = "thread 'main' panicked at 'called `Option::unwrap()` on a `None` value', src/main.rs:42:13";
        let diagnosis = analyzer.analyze(error);

        assert_eq!(diagnosis.language, "rust");
        assert_eq!(diagnosis.error_type, ErrorType::RuntimePanic);
        assert_eq!(diagnosis.suggested_strategy, FixStrategy::AddErrorHandling);
        let loc = diagnosis.primary_location.expect("primary location");
        assert_eq!(loc.line, 42);
        assert_eq!(loc.column, Some(13));
    }

    #[test]
    fn stacktrace_analyzer_full_pipeline_python_traceback() {
        let analyzer = StacktraceAnalyzer::new(PathBuf::from("/workspace"));
        let error = "Traceback (most recent call last):\n  File \"app.py\", line 42, in main\nModuleNotFoundError: No module named 'foo'";
        let diagnosis = analyzer.analyze(error);

        assert_eq!(diagnosis.language, "python");
        assert_eq!(diagnosis.error_type, ErrorType::ImportError);
        assert_eq!(diagnosis.suggested_strategy, FixStrategy::FixImport);
    }

    #[test]
    fn healing_config_default_is_usable() {
        let config = HealingConfig::default();
        assert!(config.max_attempts > 0, "default must allow at least one attempt");
        assert!(
            config.attempt_timeout_secs > 0,
            "default timeout must be positive"
        );
    }

    #[test]
    fn attempt_status_roundtrips_through_string() {
        for status in [
            AttemptStatus::Pending,
            AttemptStatus::Applied,
            AttemptStatus::Failed,
            AttemptStatus::RolledBack,
        ] {
            let rendered = status.to_string();
            let parsed: AttemptStatus = rendered
                .parse()
                .unwrap_or_else(|_| panic!("status {:?} must parse back", status));
            assert_eq!(parsed, status);
        }
    }

    #[test]
    fn test_outcome_display_is_stable() {
        assert_eq!(TestOutcome::Passed.to_string(), "passed");
        assert_eq!(TestOutcome::Failed.to_string(), "failed");
        assert_eq!(TestOutcome::TimedOut.to_string(), "timed_out");
        assert_eq!(TestOutcome::SeccompKilled.to_string(), "seccomp_killed");
    }

    #[tokio::test]
    async fn healer_attempt_store_roundtrip_in_memory() {
        use irvin_storage::SqliteBackend;
        use std::sync::Arc;

        let backend = Arc::new(
            SqliteBackend::new_in_memory().expect("in-memory sqlite backend"),
        );
        let store = HealerAttemptStore::new(backend).expect("store");

        let id = store
            .record_attempt("session-1", 1, "diagnosis text")
            .expect("record");
        store
            .complete_attempt(
                id,
                AttemptStatus::Applied,
                Some("patch text"),
                None,
                Some("sandbox output"),
                Some(1234),
            )
            .expect("complete");

        let attempts = store
            .get_session_attempts("session-1")
            .expect("retrieve");
        assert_eq!(attempts.len(), 1);
        assert_eq!(attempts[0].status, AttemptStatus::Applied);
        assert_eq!(attempts[0].attempt_number, 1);
        assert_eq!(attempts[0].patch.as_deref(), Some("patch text"));

        assert_eq!(store.last_attempt_number("session-1").unwrap(), 1);
        assert_eq!(store.total_attempts().unwrap(), 1);
        assert_eq!(store.total_resolved().unwrap(), 1);
    }

    #[tokio::test]
    async fn healer_attempt_store_reports_zero_for_unknown_session() {
        use irvin_storage::SqliteBackend;
        use std::sync::Arc;

        let backend = Arc::new(
            SqliteBackend::new_in_memory().expect("in-memory sqlite backend"),
        );
        let store = HealerAttemptStore::new(backend).expect("store");

        assert_eq!(store.last_attempt_number("never-seen").unwrap(), 0);
        assert!(store
            .get_session_attempts("never-seen")
            .expect("retrieve")
            .is_empty());
        assert!(store.last_diagnosis("never-seen").unwrap().is_none());
    }

    #[test]
    fn healer_event_variants_carry_expected_data() {
        // Constructing each variant ensures the shapes are stable and
        // that no field was made private by accident.
        let _started = HealerEvent::AttemptStarted {
            session_id: "s".to_string(),
            attempt_number: 1,
            max_attempts: 3,
            diagnosis: "diag".to_string(),
        };
        let _progress = HealerEvent::Progress {
            session_id: "s".to_string(),
            attempt_number: 1,
            phase: "generating_patch".to_string(),
            progress_pct: 25.0,
        };
        let _completed = HealerEvent::AttemptCompleted {
            session_id: "s".to_string(),
            attempt_number: 1,
            success: true,
            patch: Some("patch".to_string()),
            error: None,
        };
        let _final = HealerEvent::Completed {
            session_id: "s".to_string(),
            success: true,
            total_attempts: 1,
            resolved: true,
        };
    }
}
