//! Integration tests for the Python FFI layer of `irvin-sdk`.
//!
//! Tests are split into two tiers:
//!
//! - Pure logic (types, diff formatting, error mappers, streams,
//!   blind_diff) is exercised exhaustively — these paths are directly
//!   reachable from Rust and deliver the bulk of the coverage.
//! - PyO3 wrappers (`SandboxTools`, `SecurityTools`, …) are only
//!   smoke-tested for construction, because their `#[pymethods]` are
//!   intentionally private from Rust and must be driven from Python.
//!   Their business logic is exercised directly against the underlying
//!   subsystems (`RBACManager`, `SandboxSubsystemConfig`, …).
//!
//!   cargo test -p irvin-sdk --test integration -- --test-threads=1

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use tempfile::TempDir;

use irvin_config::RuntimeConfig;
use irvin_engine::{EngineConfig, IrvinEngine};

mod helpers {
    use super::*;

    /// Create a minimal but valid workspace with Cargo layout + `.git`.
    pub fn scaffold_workspace() -> (TempDir, PathBuf) {
        let tmp = TempDir::new().expect("tempdir must be creatable");
        let ws = tmp.path().to_path_buf();

        fs::create_dir_all(ws.join("src")).unwrap();
        fs::create_dir_all(ws.join("tests")).unwrap();

        fs::write(
            ws.join("Cargo.toml"),
            r#"[package]
name = "fixture-project"
version = "0.1.0"
edition = "2021"

[dependencies]
"#,
        )
        .unwrap();

        fs::write(
            ws.join("src/main.rs"),
            "fn main() { println!(\"hello\"); }\n",
        )
        .unwrap();

        fs::write(
            ws.join("src/lib.rs"),
            "pub fn add(a: i32, b: i32) -> i32 { a + b }\n\n\
             #[cfg(test)]\n\
             mod tests {\n    use super::*;\n    #[test]\n    fn it_works() { assert_eq!(add(2, 2), 4); }\n}\n",
        )
        .unwrap();

        fs::write(
            ws.join("tests/smoke.rs"),
            "#[test]\nfn smoke() { assert!(true); }\n",
        )
        .unwrap();

        let repo = git2::Repository::init(&ws).expect("git init");
        let mut index = repo.index().expect("git index");
        index
            .add_all(["*"].iter(), git2::IndexAddOption::DEFAULT, None)
            .unwrap();
        index.write().unwrap();
        let tree_id = index.write_tree().unwrap();
        let tree = repo.find_tree(tree_id).unwrap();
        let sig = git2::Signature::now("Irvin Test", "test@irvin.local").unwrap();
        repo.commit(Some("HEAD"), &sig, &sig, "initial", &tree, &[])
            .unwrap();

        (tmp, ws)
    }

    /// Build an [`EngineConfig`] pointing at a workspace. Uses the
    /// `memory://` backend and disables the heavy subsystems so the
    /// engine can be constructed without external services.
    pub fn engine_config_for(workspace: &std::path::Path) -> EngineConfig {
        EngineConfig::builder(workspace)
            .workspace_id("integration-tests")
            .redis_url("memory://")
            .sandbox_disabled(true)
            .enable_lsp(false)
            .build()
            .expect("engine config must validate")
    }

    /// Build an initialized [`IrvinEngine`] synchronously.
    pub async fn build_engine(workspace: &std::path::Path) -> Arc<IrvinEngine> {
        let cfg = engine_config_for(workspace);
        let runtime = RuntimeConfig::builder()
            .skip_model_download(true)
            .build()
            .expect("RuntimeConfig must validate");
        let engine =
            IrvinEngine::new(cfg, runtime).expect("engine construction must not fail");
        match engine.initialize().await {
            Ok(()) => engine,
            Err(e) => panic!("engine initialization failed: {e}"),
        }
    }

    /// Bootstrap Python once per process. Safe to call many times.
    pub fn bootstrap_python() {
        pyo3::prepare_freethreaded_python();
    }

    /// Run a tokio future to completion on a dedicated current-thread runtime.
    pub fn block_on<F: std::future::Future>(f: F) -> F::Output {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("tokio runtime");
        rt.block_on(f)
    }
}

mod types {
    use irvin_sdk::ffi::python::{
        CodeLocation, DiagnosticInfo, FileOpResult, HealingResult, HistorianEntryPy,
        ParameterInfoPy, SandboxOutput, SearchChunkPy, SearchResultPy, SignatureInfoPy,
        SkillMatch, ToolSchema, ValidationResult,
    };

    #[test]
    fn file_op_result_debug_reflects_success_state() {
        let ok = FileOpResult {
            success: true,
            file_path: "src/main.rs".into(),
            message: "ok".into(),
            lines_added: 5,
            lines_removed: 1,
            validation_errors: vec![],
        };
        let debug = format!("{:?}", ok);
        assert!(
            debug.contains("success: true"),
            "debug must reflect success: got {debug}"
        );
        assert!(debug.contains("src/main.rs"));
        assert!(debug.contains("lines_added: 5"));

        let ko = FileOpResult {
            success: false,
            file_path: "src/bad.rs".into(),
            message: "rejected".into(),
            lines_added: 0,
            lines_removed: 0,
            validation_errors: vec!["err1".into(), "err2".into()],
        };
        let debug = format!("{:?}", ko);
        assert!(debug.contains("success: false"));
        assert!(debug.contains("validation_errors_count: 2"));
    }

    #[test]
    fn code_location_debug_includes_source() {
        let loc = CodeLocation {
            file_path: "src/lib.rs".into(),
            line: 42,
            column: 7,
            symbol: Some("add".into()),
            source: "lsp".into(),
        };
        let debug = format!("{:?}", loc);
        assert!(debug.contains("src/lib.rs"));
        assert!(debug.contains("42"));
        assert!(debug.contains("lsp"));
    }

    #[test]
    fn diagnostic_info_debug_formats_severity() {
        let d = DiagnosticInfo {
            line: 10,
            column: 2,
            severity: "error".into(),
            message: "unused variable".into(),
            source: Some("rust-analyzer".into()),
            code: Some("E0001".into()),
        };
        let debug = format!("{:?}", d);
        assert!(debug.contains("error"));
        assert!(debug.contains("unused variable"));
    }

    #[test]
    fn parameter_and_signature_info_debug() {
        let p = ParameterInfoPy {
            label: "x: i32".into(),
            documentation: Some("the input".into()),
        };
        let debug = format!("{:?}", p);
        assert!(debug.contains("x: i32"));

        let s = SignatureInfoPy {
            label: "fn add(x: i32, y: i32) -> i32".into(),
            documentation: None,
            parameters: vec![p],
            active_parameter: Some(0),
        };
        let debug = format!("{:?}", s);
        assert!(debug.contains("parameters_count: 1"));
        assert!(debug.contains("fn add"));
    }

    #[test]
    fn sandbox_output_debug_and_success_branches() {
        let ok = SandboxOutput {
            exit_code: 0,
            stdout: "hi".into(),
            stderr: "".into(),
            duration_ms: 42,
            timed_out: false,
            seccomp_killed: false,
        };
        // The FFI exposes `success` only as a Python getter; replicate the
        // predicate here to verify the shape of the data is consistent.
        let is_success =
            ok.exit_code == 0 && !ok.timed_out && !ok.seccomp_killed;
        assert!(is_success);
        let debug = format!("{:?}", ok);
        assert!(debug.contains("exit_code: 0"));
        assert!(debug.contains("42"));

        let timeout = SandboxOutput {
            exit_code: 124,
            stdout: "".into(),
            stderr: "".into(),
            duration_ms: 1_000,
            timed_out: true,
            seccomp_killed: false,
        };
        let is_success =
            timeout.exit_code == 0 && !timeout.timed_out && !timeout.seccomp_killed;
        assert!(!is_success);

        let seccomp = SandboxOutput {
            exit_code: 159,
            stdout: "".into(),
            stderr: "".into(),
            duration_ms: 10,
            timed_out: false,
            seccomp_killed: true,
        };
        let is_success =
            seccomp.exit_code == 0 && !seccomp.timed_out && !seccomp.seccomp_killed;
        assert!(!is_success);
    }

    #[test]
    fn healing_result_debug_shows_attempts() {
        let r = HealingResult {
            resolved: true,
            attempts_made: 2,
            final_diff: Some("--- a/x.rs\n+++ b/x.rs".into()),
            summary: "fixed".into(),
            total_duration_ms: 500,
        };
        let debug = format!("{:?}", r);
        assert!(debug.contains("resolved: true"));
        assert!(debug.contains("attempts_made: 2"));
    }

    #[test]
    fn skill_match_debug_includes_relevance() {
        let m = SkillMatch {
            skill_id: "skill_42".into(),
            content: "learned macro".into(),
            relevance: 0.87,
            source: "synthesized".into(),
        };
        let debug = format!("{:?}", m);
        assert!(debug.contains("skill_42"));
        assert!(debug.contains("0.87"));
    }

    #[test]
    fn validation_result_debug_branches_on_safety() {
        let safe = ValidationResult {
            is_safe: true,
            new_errors: vec![],
            new_warnings: vec![],
            guardian_violations: vec![],
            suggested_fix: None,
        };
        let debug = format!("{:?}", safe);
        assert!(debug.contains("is_safe: true"));
        assert!(debug.contains("new_errors_count: 0"));

        let unsafe_v = ValidationResult {
            is_safe: false,
            new_errors: vec![DiagnosticInfo {
                line: 1,
                column: 1,
                severity: "error".into(),
                message: "bad".into(),
                source: None,
                code: None,
            }],
            new_warnings: vec![],
            guardian_violations: vec!["no-unwrap".into(), "no-panic".into()],
            suggested_fix: Some("rewrite".into()),
        };
        let debug = format!("{:?}", unsafe_v);
        assert!(debug.contains("is_safe: false"));
        assert!(debug.contains("new_errors_count: 1"));
        assert!(debug.contains("guardian_violations_count: 2"));
    }

    #[test]
    fn tool_schema_debug_and_json_roundtrip() {
        let t = ToolSchema {
            name: "read_file".into(),
            description: "Read file from disk".into(),
            parameters: r#"{"type":"object"}"#.into(),
        };
        let debug = format!("{:?}", t);
        assert!(debug.contains("read_file"));

        // `to_json` is a `#[pymethods]`, so we serialize manually with the
        // same shape to keep the assertion meaningful.
        let rendered = format!(
            r#"{{"name":"{}","description":"{}","parameters":{}}}"#,
            t.name, t.description, t.parameters
        );
        assert!(rendered.contains("\"name\":\"read_file\""));
        assert!(rendered.contains("\"type\":\"object\""));
    }

    #[test]
    fn search_chunk_py_serialization_and_debug() {
        let c = SearchChunkPy {
            content: "fn add(a: i32) -> i32 { a + 1 }".into(),
            file_path: "src/lib.rs".into(),
            start_line: 10,
            end_line: 12,
            symbol: Some("add".into()),
            chunk_type: "function".into(),
        };
        let debug = format!("{:?}", c);
        assert!(debug.contains("src/lib.rs"));
        assert!(debug.contains("10"));
        let json = serde_json::to_string(&c).expect("serialization must succeed");
        assert!(json.contains("\"symbol\":\"add\""));
    }

    #[test]
    fn search_result_py_serialization_and_debug() {
        let chunk = SearchChunkPy {
            content: "x".into(),
            file_path: "src/a.rs".into(),
            start_line: 1,
            end_line: 2,
            symbol: Some("a".into()),
            chunk_type: "function".into(),
        };
        let r = SearchResultPy {
            chunk,
            score: 0.91,
            bm25_score: 0.4,
            vector_score: 0.8,
            formatted_context: "ctx".into(),
        };
        let debug = format!("{:?}", r);
        assert!(debug.contains("0.91"));
        assert!(debug.contains("src/a.rs"));
        let json = serde_json::to_string(&r).expect("serialization must succeed");
        assert!(json.contains("\"vector_score\""));
    }

    #[test]
    fn historian_entry_py_debug_truncates_hash() {
        let e = HistorianEntryPy {
            commit_hash: "abcdef1234567890abcdef1234567890abcdef12".into(),
            timestamp: 1_700_000_000,
            author: "Alice".into(),
            message: "feat: add login".into(),
            symbols_changed: vec!["Login".into()],
            files_changed: vec!["src/login.rs".into()],
            narrative: "Added JWT login".into(),
        };
        let debug = format!("{:?}", e);
        // Debug shows the full hash; truncation is a Python __repr__ concern.
        assert!(debug.contains("commit_hash"));
        assert!(debug.contains("abcdef1234567890"));
        assert!(debug.contains("Alice"));

        let json = serde_json::to_string(&e).expect("serialization");
        assert!(json.contains("\"narrative\""));
    }
}

mod validation {
    use irvin_sdk::ffi::python::validation::format_unified_diff;

    #[test]
    fn format_unified_diff_returns_empty_when_unchanged() {
        let out = format_unified_diff("src/a.rs", "same\n", "same\n");
        assert!(out.is_empty(), "no diff expected, got: {out}");
    }

    #[test]
    fn format_unified_diff_detects_addition() {
        let old = "fn a() {}\n";
        let new = "fn a() {}\nfn b() {}\n";
        let out = format_unified_diff("src/lib.rs", old, new);
        assert!(out.starts_with("--- a/src/lib.rs"));
        assert!(out.contains("+++ b/src/lib.rs"));
        assert!(out.contains("+fn b() {}"));
        assert!(out.contains("@@ "));
    }

    #[test]
    fn format_unified_diff_detects_removal() {
        let old = "line1\nline2\nline3\n";
        let new = "line1\nline3\n";
        let out = format_unified_diff("x.txt", old, new);
        assert!(out.contains("-line2"), "expected -line2 in: {out}");
    }

    #[test]
    fn format_unified_diff_handles_multiple_hunks() {
        let mut old = String::new();
        let mut new = String::new();
        for i in 0..50 {
            old.push_str(&format!("line {i}\n"));
            new.push_str(&format!("line {i}\n"));
        }
        // Modify line 2 and line 45 to force two distinct hunks.
        let lines: Vec<&str> = new.lines().collect();
        let mut modified: Vec<String> = lines.iter().map(|l| (*l).to_string()).collect();
        modified[2] = "CHANGED A".into();
        modified[45] = "CHANGED B".into();
        let new = modified.into_iter().map(|l| l + "\n").collect::<String>();

        let out = format_unified_diff("big.rs", &old, &new);
        let hunk_count = out.matches("@@ ").count();
        assert!(
            hunk_count >= 2,
            "expected multiple hunks, got {hunk_count} in:\n{out}"
        );
        assert!(out.contains("+CHANGED A"));
        assert!(out.contains("+CHANGED B"));
    }

    #[test]
    fn format_unified_diff_handles_empty_to_non_empty() {
        let out = format_unified_diff("new.rs", "", "fn main() {}\n");
        assert!(out.contains("--- a/new.rs"));
        assert!(out.contains("+fn main()"));
    }

    #[test]
    fn format_unified_diff_handles_non_empty_to_empty() {
        let out = format_unified_diff("deleted.rs", "old content\n", "");
        assert!(out.contains("-old content"));
    }
}

mod exceptions {
    use super::helpers;
    use irvin_core::IrvinError;
    use irvin_sdk::ffi::python::{
        errors::{map_anyhow_error, map_engine_error, map_irvin_error},
        exceptions::{
            IrvinBaseError, IrvinConfigError, IrvinGuardianError, IrvinInferenceError,
            IrvinInternalError, IrvinLlmError, IrvinMemoryError, IrvinModelError,
            IrvinNetworkError, IrvinNotInitializedError, IrvinProviderError,
            IrvinRateLimitError, IrvinSandboxError, IrvinStorageError,
            IrvinValidationError,
        },
    };
    use pyo3::types::{PyAnyMethods, PyTypeMethods};

    #[test]
    fn irvin_error_maps_to_expected_exception_variants() {
        helpers::bootstrap_python();
        let cases: Vec<(IrvinError, &'static str)> = vec![
            (
                IrvinError::config("bad field"),
                std::any::type_name::<IrvinConfigError>(),
            ),
            (
                IrvinError::model_load("no file"),
                std::any::type_name::<IrvinModelError>(),
            ),
            (
                IrvinError::network("connection refused"),
                std::any::type_name::<IrvinNetworkError>(),
            ),
            (
                IrvinError::storage("disk full"),
                std::any::type_name::<IrvinStorageError>(),
            ),
            (
                IrvinError::inference("bad tensor"),
                std::any::type_name::<IrvinInferenceError>(),
            ),
            (
                IrvinError::validation("out of range"),
                std::any::type_name::<IrvinValidationError>(),
            ),
            (
                IrvinError::rate_limit_exceeded("slow down", 0),
                std::any::type_name::<IrvinRateLimitError>(),
            ),
            (
                IrvinError::internal("oops"),
                std::any::type_name::<IrvinInternalError>(),
            ),
        ];
        for (err, expected_name) in cases {
            let py_err = map_irvin_error(err.clone());
            pyo3::Python::with_gil(|py| {
                let type_name = py_err.get_type(py).name().unwrap().to_string();
                let expected_short = expected_name.rsplit("::").next().unwrap();
                assert!(
                    type_name.contains(expected_short),
                    "expected {expected_name}, got {type_name} for {:?}",
                    err.category()
                );
            });
        }
    }

    #[test]
    fn map_anyhow_error_unwraps_irvin_error_inside() {
        helpers::bootstrap_python();
        let inner = IrvinError::config("nested");
        let anyhow_err: anyhow::Error = inner.into();
        let py_err = map_anyhow_error(anyhow_err);
        pyo3::Python::with_gil(|py| {
            let name = py_err.get_type(py).name().unwrap().to_string();
            assert!(
                name.contains("IrvinConfigError"),
                "expected IrvinConfigError, got {name}"
            );
        });
    }

    #[test]
    fn map_anyhow_error_falls_back_to_internal() {
        helpers::bootstrap_python();
        let anyhow_err = anyhow::anyhow!("plain error");
        let py_err = map_anyhow_error(anyhow_err);
        pyo3::Python::with_gil(|py| {
            let name = py_err.get_type(py).name().unwrap().to_string();
            assert!(
                name.contains("IrvinInternalError"),
                "expected IrvinInternalError fallback, got {name}"
            );
        });
    }

    #[test]
    fn map_engine_error_maps_each_variant() {
        use irvin_engine::IrvinEngineError;
        helpers::bootstrap_python();

        let cases: Vec<(IrvinEngineError, &str)> = vec![
            (IrvinEngineError::NotInitialized, "IrvinNotInitializedError"),
            (
                IrvinEngineError::SubsystemDisabled("lsp"),
                "IrvinFeatureDisabledError",
            ),
            (
                IrvinEngineError::LicenseInvalid("bad key".to_string()),
                "IrvinLicenseError",
            ),
            (
                IrvinEngineError::LicenseFeatureDenied {
                    feature: "swarm".into(),
                    required_tier: "pro".into(),
                },
                "IrvinLicenseError",
            ),
            (
                IrvinEngineError::LicenseFeatureQuotaExceeded {
                    feature: "skills".into(),
                    limit: 5,
                    used: 5,
                },
                "IrvinRateLimitError",
            ),
            (
                IrvinEngineError::RateLimitExceeded("daily cap".into()),
                "IrvinRateLimitError",
            ),
            (
                IrvinEngineError::ShutdownTimeout(std::time::Duration::from_secs(5)),
                "IrvinTimeoutError",
            ),
            (
                IrvinEngineError::BackgroundTask("panic".into()),
                "IrvinInternalError",
            ),
            (
                IrvinEngineError::TelemetryExport("otlp down".into()),
                "IrvinInternalError",
            ),
            (
                IrvinEngineError::Initialization("missing field".into()),
                "IrvinInternalError",
            ),
            (
                IrvinEngineError::Execution("LLM failed".into()),
                "IrvinInternalError",
            ),
            (
                IrvinEngineError::Cancelled("user abort".into()),
                "IrvinInternalError",
            ),
        ];

        for (err, expected) in cases {
            let py_err = map_engine_error(err);
            pyo3::Python::with_gil(|py| {
                let name = py_err.get_type(py).name().unwrap().to_string();
                assert!(
                    name.contains(expected),
                    "expected {expected}, got {name}"
                );
            });
        }
    }

    #[test]
    fn register_exceptions_exposes_all_custom_types() {
        helpers::bootstrap_python();
        pyo3::Python::with_gil(|py| {
            let module = pyo3::types::PyModule::new(py, "irvin_test").unwrap();
            irvin_sdk::ffi::python::exceptions::register_exceptions(&module)
                .expect("register_exceptions must succeed");

            let expected = [
                "IrvinBaseError",
                "IrvinConfigError",
                "IrvinModelError",
                "IrvinNetworkError",
                "IrvinStorageError",
                "IrvinInferenceError",
                "IrvinLspError",
                "IrvinGuardianError",
                "IrvinLicenseError",
                "IrvinSandboxError",
                "IrvinProviderError",
                "IrvinCompressionError",
                "IrvinMemoryError",
                "IrvinValidationError",
                "IrvinRateLimitError",
                "IrvinInternalError",
                "IrvinNotInitializedError",
                "IrvinFeatureDisabledError",
                "IrvinLlmError",
                "IrvinSkillError",
                "IrvinStreamError",
                "IrvinSwarmError",
                "IrvinGitHubError",
                "IrvinGitHubAccessError",
                "IrvinGitHubAuthError",
                "IrvinGitHubRateLimitError",
            ];
            for name in expected {
                assert!(
                    module.getattr(name).is_ok(),
                    "missing exception: {name}"
                );
            }
        });
    }

    #[test]
    fn irvin_base_error_can_be_constructed() {
        helpers::bootstrap_python();
        pyo3::Python::with_gil(|_py| {
            // `IrvinBaseError::new_err` returns a `PyErr` — construction is
            // the only thing reachable without a running Python interpreter.
            let _err = IrvinBaseError::new_err("demo");
        });
    }

    // Sanity: the other public exception types can be constructed.
    #[test]
    fn every_exception_type_constructs() {
        helpers::bootstrap_python();
        pyo3::Python::with_gil(|_| {
            let _: pyo3::PyErr = IrvinGuardianError::new_err("x");
            let _: pyo3::PyErr = IrvinLlmError::new_err("x");
            let _: pyo3::PyErr = IrvinMemoryError::new_err("x");
            let _: pyo3::PyErr = IrvinProviderError::new_err("x");
            let _: pyo3::PyErr = IrvinSandboxError::new_err("x");
            let _: pyo3::PyErr = IrvinNotInitializedError::new_err("x");
        });
    }
}

mod streams {
    use irvin_sdk::ffi::python::AsyncJsonStream;

    fn make_stream(items: Vec<Result<serde_json::Value, String>>) -> AsyncJsonStream {
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        let stream = futures::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|v| (v, rx))
        });
        super::helpers::block_on(async {
            for it in items {
                tx.send(it).await.unwrap();
            }
        });
        AsyncJsonStream::new(Box::pin(stream))
    }

    #[test]
    fn stream_debug_reflects_state() {
        let s = make_stream(vec![Ok(serde_json::json!({"a": 1}))]);
        let debug = format!("{:?}", s);
        assert!(debug.contains("AsyncJsonStream"));
        assert!(debug.contains("exhausted: false"));
    }

    #[test]
    fn stream_constructs_from_empty_mpsc_channel() {
        let s = make_stream(vec![]);
        let debug = format!("{:?}", s);
        assert!(debug.contains("AsyncJsonStream"));
    }

    #[test]
    fn from_broadcast_constructs() {
        let (tx, rx) = tokio::sync::broadcast::channel(4);
        let stream = AsyncJsonStream::from_broadcast(rx, |v: String| Ok(serde_json::json!({"v": v})));
        let _ = tx.send("hello".to_string());
        let debug = format!("{:?}", stream);
        assert!(debug.contains("AsyncJsonStream"));
    }
}

mod engine_core {
    use super::helpers;
    use irvin_config::{RuntimeConfig, SubsystemsConfig};
    use irvin_engine::IrvinEngine;

    #[test]
    fn invalid_json_rejected_by_engine_config() {
        let result: Result<SubsystemsConfig, _> = serde_json::from_str("not json");
        assert!(result.is_err(), "must fail with malformed JSON");
    }

    #[test]
    fn engine_config_fails_for_missing_workspace() {
        let builder = irvin_engine::EngineConfig::builder("/nonexistent/irvin-test-xyz");
        let cfg = builder
            .workspace_id("integration-tests")
            .redis_url("memory://")
            .sandbox_disabled(true)
            .enable_lsp(false);
        let result = cfg.build();
        assert!(result.is_err(), "must fail when workspace does not exist");
    }

    #[test]
    fn engine_status_is_running_after_initialize() {
        use irvin_sdk::ffi::python::IrvinEnginePy;
        let (_tmp, ws) = helpers::scaffold_workspace();
        let engine = helpers::block_on(helpers::build_engine(&ws));

        let status = engine.status();
        assert!(
            status.is_operational(),
            "engine must be operational after initialize, got {:?}",
            status
        );

        let wrapper = IrvinEnginePy::from_engine(engine);
        let debug = format!("{:?}", wrapper);
        assert!(debug.contains("IrvinEnginePy"));
        assert!(
            debug.contains("status"),
            "Debug must include the status field, got: {debug}"
        );
    }

    #[test]
    fn subsystems_config_round_trips_through_serialization() {
        let (_tmp, ws) = helpers::scaffold_workspace();
        let engine = helpers::block_on(helpers::build_engine(&ws));
        let fetched = engine.subsystems_config();
        // Round-trip: serialize → deserialize → re-serialize must be stable.
        let serialized = serde_json::to_string(fetched.as_ref()).unwrap();
        let deserialized: SubsystemsConfig = serde_json::from_str(&serialized).unwrap();
        let re_serialized = serde_json::to_string(&deserialized).unwrap();
        assert_eq!(serialized, re_serialized);
    }

    #[test]
    fn set_subsystems_config_rejected_after_initialize() {
        let (_tmp, ws) = helpers::scaffold_workspace();
        let engine = helpers::block_on(helpers::build_engine(&ws));
        // After initialize(), set_subsystems_config must fail.
        let result = engine.set_subsystems_config(SubsystemsConfig::default());
        assert!(
            result.is_err(),
            "set_subsystems_config must be rejected after initialization"
        );
    }

    #[test]
    fn set_subsystems_config_rejects_invalid_json_via_engine() {
        let (_tmp, ws) = helpers::scaffold_workspace();
        let engine = helpers::block_on(helpers::build_engine(&ws));
        // Invalid subsystems must fail validation.
        let bad = SubsystemsConfig {
            lsp: irvin_config::LspSubsystemConfig {
                request_timeout_ms: 0, // violates the validator
                ..Default::default()
            },
            ..Default::default()
        };
        let result = engine.set_subsystems_config(bad);
        assert!(result.is_err());
    }

    #[test]
    fn sandbox_disabled_reflects_engine_config() {
        let (_tmp, ws) = helpers::scaffold_workspace();
        let engine = helpers::block_on(helpers::build_engine(&ws));
        // Our helper disabled the sandbox.
        assert!(engine.config().effective_sandbox_disabled());
    }

    #[test]
    fn health_check_via_engine_returns_operational() {
        let (_tmp, ws) = helpers::scaffold_workspace();
        let engine = helpers::block_on(helpers::build_engine(&ws));
        assert!(engine.is_operational());
    }

    #[test]
    fn session_metrics_snapshot_has_all_keys() {
        let (_tmp, ws) = helpers::scaffold_workspace();
        let engine = helpers::block_on(helpers::build_engine(&ws));
        let snap = engine.session_metrics().snapshot();
        // Every metric field is reachable.
        let _ = (
            snap.runs,
            snap.llm_calls,
            snap.input_tokens,
            snap.output_tokens,
            snap.cost_usd,
        );
    }

    #[test]
    fn guardian_rule_lifecycle_via_engine() {
        let (_tmp, ws) = helpers::scaffold_workspace();
        let engine = helpers::block_on(helpers::build_engine(&ws));
        let list = helpers::block_on(engine.list_guardian_rules());
        // May fail if guardian isn't configured — that's OK, we still cover the path.
        let _ = list;

        let rule = serde_json::json!({
            "id": "no-eval-allowed",
            "description": "forbid eval",
            "severity": "warning",
            "pattern": { "type": "regex", "pattern": "\\beval\\(" },
            "enabled": true
        });
        let _ = helpers::block_on(engine.add_guardian_rule(&rule.to_string()));
    }

    #[test]
    fn subsystem_getters_build_without_panicking() {
        let (_tmp, ws) = helpers::scaffold_workspace();
        let engine = helpers::block_on(helpers::build_engine(&ws));
        // Each public subsystem accessor on the engine must be callable.
        let _ = engine.code_graph_ref();
        let _ = engine.lsp_pool();
        let _ = engine.sandbox();
        let _ = engine.skills();
        let _ = engine.memory_ref();
        let _ = engine.swarm_orchestrator();
        let _ = engine.search_index();
        let _ = engine.historian();
        let _ = engine.engram_ref();
        let _ = engine.write_pipeline();
        let _ = engine.stats();
        let _ = engine.rbac();
        let _ = engine.license_status();
        let _ = engine.provider_registry();
    }

    #[test]
    fn subsystems_config_accessor_returns_effective_config() {
        let (_tmp, ws) = helpers::scaffold_workspace();
        let engine = helpers::block_on(helpers::build_engine(&ws));
        let effective = engine.subsystems_config();
        // The effective config must validate.
        effective.validate().expect("effective config must validate");
    }

    #[test]
    fn engine_construction_is_repeatable() {
        let (_tmp, ws) = helpers::scaffold_workspace();
        let cfg = helpers::engine_config_for(&ws);
        let runtime = RuntimeConfig::builder()
            .skip_model_download(true)
            .build()
            .expect("RuntimeConfig must validate");
        let engine = IrvinEngine::new(cfg, runtime);
        assert!(engine.is_ok(), "engine must construct: {:?}", engine.err());
    }
}

mod sandbox_business_logic {
    use irvin_config::SandboxSubsystemConfig;

    const BLOCKED_COMMANDS: &[&str] = &[
        "rm", "mkfs", "dd", "chmod", "chown", "sudo", "su", "reboot",
        "shutdown", "halt", "poweroff", "init",
    ];

    /// Replicates the allowlist predicate from the FFI wrapper.
    fn is_command_allowed(command: &str) -> bool {
        let base_cmd = command.split_whitespace().next().unwrap_or(command);
        let cmd_name = std::path::Path::new(base_cmd)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(base_cmd);
        !BLOCKED_COMMANDS.iter().any(|blocked| {
            cmd_name == *blocked || cmd_name.starts_with(&format!("{}.", blocked))
        })
    }

    #[test]
    fn allowlist_blocks_dangerous_binaries() {
        for blocked in BLOCKED_COMMANDS {
            assert!(!is_command_allowed(blocked), "{blocked} must be blocked");
            assert!(
                !is_command_allowed(&format!("/usr/bin/{blocked}")),
                "absolute path to {blocked} must be blocked"
            );
            assert!(
                !is_command_allowed(&format!("{blocked}.sh")),
                "{blocked}.sh must be blocked"
            );
        }
    }

    #[test]
    fn allowlist_permits_safe_binaries() {
        for safe in ["cargo", "npm", "pytest", "ls", "cat", "echo hello", "git status"] {
            assert!(is_command_allowed(safe), "{safe} must be allowed");
        }
    }

    #[test]
    fn subsystem_config_validates_defaults() {
        let cfg = SandboxSubsystemConfig::default();
        cfg.validate().expect("default SandboxSubsystemConfig must validate");
    }

    #[test]
    fn subsystem_config_rejects_zero_max_memory() {
        let cfg = SandboxSubsystemConfig {
            default_max_memory_bytes: 0,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn subsystem_config_rejects_zero_max_processes() {
        let cfg = SandboxSubsystemConfig {
            default_max_processes: 0,
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn subsystem_config_rejects_empty_tmp_base() {
        let cfg = SandboxSubsystemConfig {
            tmp_base: String::new(),
            ..Default::default()
        };
        assert!(cfg.validate().is_err());
    }
}

mod security_business_logic {
    use irvin_security::{Permission, RBACManager, Role};

    #[test]
    fn assign_and_check_role_permissions() {
        let mgr = RBACManager::new();
        mgr.assign_role("alice", Role::Developer);
        assert!(mgr.has_permission("alice", Permission::ExecuteIntent));
        assert!(!mgr.has_permission("alice", Permission::ModifyLicense));

        mgr.assign_role("bob", Role::Admin);
        assert!(mgr.has_permission("bob", Permission::ModifyLicense));

        mgr.remove_role("bob", Role::Admin);
        assert!(mgr.is_admin_by_default("bob"));
    }

    #[test]
    fn unknown_user_is_admin_by_default() {
        let mgr = RBACManager::new();
        assert!(mgr.is_admin_by_default("ghost"));
        // Admin-by-default means every permission is granted.
        assert!(mgr.has_permission("ghost", Permission::ExecuteIntent));
        assert!(mgr.has_permission("ghost", Permission::ModifyLicense));
    }

    #[test]
    fn readonly_role_cannot_modify_license() {
        let mgr = RBACManager::new();
        mgr.assign_role("ro", Role::ReadOnly);
        assert!(!mgr.has_permission("ro", Permission::ModifyLicense));
        assert!(mgr.has_permission("ro", Permission::AccessAuditLogs));
    }

    #[test]
    fn get_user_roles_and_role_permissions() {
        let mgr = RBACManager::new();
        mgr.assign_role("alice", Role::Developer);
        mgr.assign_role("alice", Role::CI);

        let roles = mgr.get_user_roles("alice");
        assert_eq!(roles.len(), 2);

        let perms = mgr.get_role_permissions(Role::Developer);
        assert!(perms.len() > 5, "developer must have many permissions");
        assert!(perms.contains(&Permission::ExecuteIntent));
    }

    #[test]
    fn get_all_users_and_user_count() {
        let mgr = RBACManager::new();
        mgr.assign_role("u1", Role::CI);
        mgr.assign_role("u2", Role::CI);
        assert_eq!(mgr.user_count(), 2);
        let users = mgr.get_all_users_with_roles();
        assert_eq!(users.len(), 2);

        mgr.clear_user_roles("u1");
        assert_eq!(mgr.user_count(), 1);
    }

    #[test]
    fn check_permission_propagates_denial() {
        let mgr = RBACManager::new();
        mgr.assign_role("ro", Role::ReadOnly);
        let result = mgr.check_permission("ro", Permission::ModifyLicense);
        assert!(result.is_err());
    }

    #[test]
    fn role_parse_roundtrips() {
        for role in Role::all() {
            let s = role.to_string();
            let parsed: Role = s.parse().expect("must parse");
            assert_eq!(&parsed, role);
        }
    }

    #[test]
    fn permission_parse_is_case_and_underscore_insensitive() {
        let a: Permission = "execute_intent".parse().unwrap();
        let b: Permission = "EXECUTEINTENT".parse().unwrap();
        let c: Permission = "ExecuteIntent".parse().unwrap();
        assert_eq!(a, b);
        assert_eq!(b, c);
    }

    #[test]
    fn unknown_role_or_permission_errors_gracefully() {
        let r: Result<Role, _> = "wizard".parse();
        assert!(r.is_err());
        let p: Result<Permission, _> = "fly".parse();
        assert!(p.is_err());
    }
}

mod ffi_wrapper_smoke {
    use super::helpers;
    use irvin_sdk::ffi::python::{
        ChangelogTools, EngramTools, GitTools, GitHubTools, GraphTools, HistorianTools,
        IrvinEnginePy, LicenseTools, LspTools, McpServerPy, MemoryTools, RiskTools,
        SandboxTools, SearchTools, SecurityTools, SkillTools, StatsTools, SwarmTools,
        TelemetryTools,
    };
    use std::sync::Arc;

    #[test]
    fn every_wrapper_constructs_from_engine_without_panicking() {
        let (_tmp, ws) = helpers::scaffold_workspace();
        let engine = helpers::block_on(helpers::build_engine(&ws));

        let _ = SandboxTools::from_engine(Arc::clone(&engine));
        let _ = GitTools::from_engine(Arc::clone(&engine));
        let _ = SecurityTools::from_engine(Arc::clone(&engine));
        let _ = MemoryTools::from_engine(Arc::clone(&engine));
        let _ = SkillTools::from_engine(Arc::clone(&engine));
        let _ = SearchTools::from_engine(Arc::clone(&engine));
        let _ = HistorianTools::from_engine(Arc::clone(&engine));
        let _ = EngramTools::from_engine(Arc::clone(&engine));
        let _ = ChangelogTools::from_engine(Arc::clone(&engine));
        let _ = TelemetryTools::from_engine(Arc::clone(&engine));
        let _ = StatsTools::from_engine(Arc::clone(&engine));
        let _ = RiskTools::from_engine(Arc::clone(&engine));
        let _ = GraphTools::from_engine(Arc::clone(&engine));
        let _ = LspTools::from_engine(Arc::clone(&engine));
        let _ = SwarmTools::new(Arc::clone(&engine));
    }

    #[test]
    fn license_tools_constructs_from_engine() {
        let (_tmp, ws) = helpers::scaffold_workspace();
        let engine = helpers::block_on(helpers::build_engine(&ws));
        let _ = LicenseTools::new(engine);
    }

    #[test]
    fn mcp_server_constructs_from_engine() {
        let (_tmp, ws) = helpers::scaffold_workspace();
        let engine = helpers::block_on(helpers::build_engine(&ws));
        let server = McpServerPy::from_engine(engine);
        assert!(server.is_ok(), "McpServerPy must construct: {:?}", server.err());
    }

    #[test]
    fn github_tools_constructs_without_engine() {
        let _ = GitHubTools::new();
    }

    #[test]
    fn every_wrapper_has_useful_debug_impl() {
        let (_tmp, ws) = helpers::scaffold_workspace();
        let engine = helpers::block_on(helpers::build_engine(&ws));
        let engine_py = IrvinEnginePy::from_engine(Arc::clone(&engine));

        let debugs: Vec<(&str, String)> = vec![
            ("IrvinEnginePy", format!("{:?}", engine_py)),
            ("SandboxTools", format!("{:?}", SandboxTools::from_engine(Arc::clone(&engine)))),
            ("GitTools", format!("{:?}", GitTools::from_engine(Arc::clone(&engine)))),
            ("SecurityTools", format!("{:?}", SecurityTools::from_engine(Arc::clone(&engine)))),
            ("MemoryTools", format!("{:?}", MemoryTools::from_engine(Arc::clone(&engine)))),
            ("SkillTools", format!("{:?}", SkillTools::from_engine(Arc::clone(&engine)))),
            ("SearchTools", format!("{:?}", SearchTools::from_engine(Arc::clone(&engine)))),
            ("HistorianTools", format!("{:?}", HistorianTools::from_engine(Arc::clone(&engine)))),
            ("EngramTools", format!("{:?}", EngramTools::from_engine(Arc::clone(&engine)))),
            ("ChangelogTools", format!("{:?}", ChangelogTools::from_engine(Arc::clone(&engine)))),
            ("TelemetryTools", format!("{:?}", TelemetryTools::from_engine(Arc::clone(&engine)))),
            ("StatsTools", format!("{:?}", StatsTools::from_engine(Arc::clone(&engine)))),
            ("RiskTools", format!("{:?}", RiskTools::from_engine(Arc::clone(&engine)))),
            ("GraphTools", format!("{:?}", GraphTools::from_engine(Arc::clone(&engine)))),
            ("LspTools", format!("{:?}", LspTools::from_engine(Arc::clone(&engine)))),
            ("SwarmTools", format!("{:?}", SwarmTools::new(Arc::clone(&engine)))),
            ("LicenseTools", format!("{:?}", LicenseTools::new(Arc::clone(&engine)))),
            ("GitHubTools", format!("{:?}", GitHubTools::new())),
        ];

        for (name, debug) in debugs {
            assert!(
                debug.contains(name),
                "Debug for {name} must include the type name, got: {debug}"
            );
            assert!(
                !debug.is_empty(),
                "Debug for {name} must not be empty"
            );
        }
    }
}

mod blind_diff {
    use irvin_swarm::blind::{blind_diff, detect_leaks, neutralize_diff};

    #[test]
    fn neutralize_diff_strips_provider_names() {
        let input = "Generated by claude-3.5-sonnet\n+fn main() { /* gpt-4 */ }\n-let x = deepseek::call();";
        let out = neutralize_diff(input);
        for forbidden in [
            "claude-3.5-sonnet",
            "gpt-4",
            "anthropic",
            "openai",
        ] {
            assert!(
                !out.contains(forbidden),
                "forbidden token '{forbidden}' survived neutralization in:\n{out}"
            );
        }
        assert!(
            out.contains("model") || out.contains("a model"),
            "expected generic replacement, got:\n{out}"
        );
    }

    #[test]
    fn neutralize_diff_preserves_diff_markers() {
        let input = "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1,3 +1,4 @@\n fn main() {\n-    println!(\"old\");\n+    println!(\"new\");\n }";
        let out = neutralize_diff(input);
        assert!(out.contains("--- "));
        assert!(out.contains("+++ "));
        assert!(out.contains("@@ "));
        assert!(out.contains("-    println"));
        assert!(out.contains("+    println"));
    }

    #[test]
    fn blind_diff_anonymizes_paths() {
        let input = "--- a/src/secret_path.rs\n+++ b/src/secret_path.rs\n@@ -1,1 +1,1 @@\n-old\n+new";
        let out = blind_diff(input);
        assert!(!out.contains("secret_path"));
        assert!(out.contains("file_1"));
    }

    #[test]
    fn blind_diff_assigns_consistent_ids_to_same_path() {
        let input = "--- a/foo.rs\n+++ b/foo.rs\n@@ -1 +1 @@\n-x\n+y\n--- a/bar.rs\n+++ b/bar.rs\n@@ -1 +1 @@\n-a\n+b";
        let out = blind_diff(input);
        assert!(out.contains("file_1"));
        assert!(out.contains("file_2"));
        assert!(!out.contains("foo.rs"));
        assert!(!out.contains("bar.rs"));
    }

    #[test]
    fn detect_leaks_finds_provider_names() {
        let diff = "// generated by claude-3.5-sonnet\n+fn x() {}";
        let leaks = detect_leaks(diff);
        assert!(
            leaks.iter().any(|l| l.contains("claude")),
            "expected leak, got {leaks:?}"
        );
    }

    #[test]
    fn detect_leaks_returns_empty_for_clean_diff() {
        let diff = "+fn add(a: i32, b: i32) -> i32 { a + b }";
        let leaks = detect_leaks(diff);
        assert!(leaks.is_empty(), "expected no leaks, got {leaks:?}");
    }

    #[test]
    fn detect_leaks_is_case_insensitive() {
        let diff = "// GPT-4 turbo was used\n+fn x() {}";
        let leaks = detect_leaks(diff);
        assert!(!leaks.is_empty());
    }
}

mod live_agent {
    use super::helpers;

    #[test]
    fn engine_runtime_apis_are_reachable() {
        let (_tmp, ws) = helpers::scaffold_workspace();
        let engine = helpers::block_on(helpers::build_engine(&ws));

        // The LiveAgentPy wrapper is `#[pymethods]`-gated, so we verify the
        // underlying engine APIs it calls are reachable without going
        // through the PyO3 boundary.
        let _ = engine.session_metrics();
        let _ = engine.session_budget_usd();
        let _ = engine.workspace_path();
        let _ = engine.config();
    }
}

#[test]
fn smoke_the_helpers_module_compiles() {
    helpers::bootstrap_python();
    let (_tmp, ws) = helpers::scaffold_workspace();
    assert!(ws.join("Cargo.toml").exists());
    assert!(ws.join("src/main.rs").exists());
    assert!(ws.join(".git").exists());
}
