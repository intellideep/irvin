//! Typed error hierarchy for the Irvin SDK.
//!
//! Every error that crosses the FFI boundary is represented as a variant of
//! `SdkError`. The mapping to Python exceptions in `exceptions.rs` is 1:1:
//! each variant corresponds to exactly one Python exception class, and each
//! Python exception class is raised by exactly one variant. This invariant
//! is enforced by `errors::map_sdk_error` and the `register_exceptions`
//! function.
//!
//! The `From<IrvinError>` implementation translates domain errors from the
//! engine crates into the closest SDK category. When no specific category
//! matches, the error is wrapped as `Internal`.

use thiserror::Error;

/// Typed SDK error with 1:1 mapping to Python exception classes.
///
/// Each variant corresponds to a specific subsystem or failure mode. The
/// `#[error]` attribute defines the `Display` implementation, which is used
/// as the exception message when raised in Python.
///
/// # Classification
///
/// Errors can be classified using the `category()` and `is_retryable()`
/// methods. Network, storage, and inference errors are typically retryable;
/// configuration, validation, and license errors are not.
#[derive(Error, Debug, Clone)]
pub enum SdkError {
    /// Configuration is invalid, missing required fields, or cannot be parsed.
    #[error("configuration error: {0}")]
    Config(String),

    /// ONNX model files are missing, corrupted, or fail to load.
    #[error("model load error: {0}")]
    ModelLoad(String),

    /// Network request failed (timeout, DNS, connection refused, HTTP error).
    #[error("network error: {0}")]
    Network(String),

    /// Storage backend (SQLite, Redis) operation failed.
    #[error("storage error: {0}")]
    Storage(String),

    /// ONNX inference execution failed or produced invalid output.
    #[error("inference error: {0}")]
    Inference(String),

    /// LSP server unavailable, crashed, or returned invalid diagnostics.
    #[error("LSP error: {0}")]
    Lsp(String),

    /// Guardian rule violation or enforcer initialization failed.
    #[error("guardian error: {0}")]
    Guardian(String),

    /// License validation failed, expired, or feature not licensed.
    #[error("license error: {0}")]
    License(String),

    /// Sandbox (kernel isolation) unavailable or execution blocked.
    #[error("sandbox error: {0}")]
    Sandbox(String),

    /// LLM provider API returned an error or is not configured.
    #[error("provider error: {0}")]
    Provider(String),

    /// Context compression pipeline failed.
    #[error("compression error: {0}")]
    Compression(String),

    /// Memory indexer or engram store operation failed.
    #[error("memory error: {0}")]
    Memory(String),

    /// Input validation failed (paths, parameters, JSON schema).
    #[error("validation error: {0}")]
    Validation(String),

    /// Rate limit exceeded (LLM API or local quota).
    #[error("rate limit exceeded: {0}")]
    RateLimit(String),

    /// Internal engine error that does not fit other categories.
    #[error("internal error: {0}")]
    Internal(String),

    /// SDK or engine has not been initialized yet.
    #[error("SDK not initialized")]
    NotInitialized,

    /// Feature is gated by license tier and current tier does not include it.
    #[error("feature disabled: {0}")]
    FeatureDisabled(String),

    /// Operation exceeded the configured timeout.
    #[error("operation timed out: {0}")]
    Timeout(String),

    /// LLM generation produced invalid output or failed.
    #[error("LLM error: {0}")]
    Llm(String),

    /// Skill synthesizer or recall operation failed.
    #[error("skill error: {0}")]
    Skill(String),

    /// Async stream (swarm events, loop events) terminated with error.
    #[error("stream error: {0}")]
    Stream(String),

    /// Swarm orchestration or agent execution failed.
    #[error("swarm error: {0}")]
    Swarm(String),

    /// Usage statistics or telemetry operation failed.
    #[error("stats error: {0}")]
    Stats(String),
}

impl SdkError {
    /// Return the category string for telemetry and logging.
    ///
    /// Categories match the Python exception class names without the `Irvin`
    /// prefix, making it easy to correlate Rust errors with Python exceptions
    /// in distributed tracing systems.
    #[must_use]
    pub fn category(&self) -> &'static str {
        match self {
            Self::Config(_) => "config",
            Self::ModelLoad(_) => "model_load",
            Self::Network(_) => "network",
            Self::Storage(_) => "storage",
            Self::Inference(_) => "inference",
            Self::Lsp(_) => "lsp",
            Self::Guardian(_) => "guardian",
            Self::License(_) => "license",
            Self::Sandbox(_) => "sandbox",
            Self::Provider(_) => "provider",
            Self::Compression(_) => "compression",
            Self::Memory(_) => "memory",
            Self::Validation(_) => "validation",
            Self::RateLimit(_) => "rate_limit",
            Self::Internal(_) => "internal",
            Self::NotInitialized => "not_initialized",
            Self::FeatureDisabled(_) => "feature_disabled",
            Self::Timeout(_) => "timeout",
            Self::Llm(_) => "llm",
            Self::Skill(_) => "skill",
            Self::Stream(_) => "stream",
            Self::Swarm(_) => "swarm",
            Self::Stats(_) => "stats",
        }
    }

    /// Extract the error message without the category prefix.
    ///
    /// Useful for logging and telemetry where the category is already
    /// captured separately.
    #[must_use]
    pub fn message(&self) -> &str {
        match self {
            Self::Config(m)
            | Self::ModelLoad(m)
            | Self::Network(m)
            | Self::Storage(m)
            | Self::Inference(m)
            | Self::Lsp(m)
            | Self::Guardian(m)
            | Self::License(m)
            | Self::Sandbox(m)
            | Self::Provider(m)
            | Self::Compression(m)
            | Self::Memory(m)
            | Self::Validation(m)
            | Self::RateLimit(m)
            | Self::Internal(m)
            | Self::FeatureDisabled(m)
            | Self::Timeout(m)
            | Self::Llm(m)
            | Self::Skill(m)
            | Self::Stream(m)
            | Self::Swarm(m)
            | Self::Stats(m) => m.as_str(),
            Self::NotInitialized => "SDK not initialized",
        }
    }

    /// Check whether this error is typically transient and worth retrying.
    ///
    /// Network, storage, inference, and timeout errors are usually transient.
    /// Configuration, validation, and license errors are permanent and should
    /// not be retried without changing the input.
    #[must_use]
    pub fn is_retryable(&self) -> bool {
        matches!(
            self,
            Self::Network(_)
                | Self::Storage(_)
                | Self::Inference(_)
                | Self::Timeout(_)
                | Self::RateLimit(_)
                | Self::Provider(_)
        )
    }

    /// Check whether this error indicates a permanent condition.
    ///
    /// Permanent errors require user action (configuration change, license
    /// upgrade, code fix) rather than automatic retry.
    #[must_use]
    pub fn is_permanent(&self) -> bool {
        matches!(
            self,
            Self::Config(_)
                | Self::Validation(_)
                | Self::License(_)
                | Self::FeatureDisabled(_)
                | Self::NotInitialized
                | Self::ModelLoad(_)
        )
    }
}

/// Translate a domain `IrvinError` into the closest `SdkError` variant.
///
/// The mapping preserves the error message verbatim. When the domain error
/// does not have a direct SDK counterpart, it is wrapped as `Internal`.
impl From<irvin_core::IrvinError> for SdkError {
    fn from(err: irvin_core::IrvinError) -> Self {
        match err {
            irvin_core::IrvinError::ModelLoad { message, .. } => {
                SdkError::ModelLoad(message)
            }
            irvin_core::IrvinError::Inference { message, .. } => {
                SdkError::Inference(message)
            }
            irvin_core::IrvinError::Storage { message, .. } => {
                SdkError::Storage(message)
            }
            irvin_core::IrvinError::Parse { message, .. } => {
                SdkError::Validation(message)
            }
            irvin_core::IrvinError::Config { message, .. } => {
                SdkError::Config(message)
            }
            irvin_core::IrvinError::Network { message, .. } => {
                SdkError::Network(message)
            }
            irvin_core::IrvinError::Validation { message, .. } => {
                SdkError::Validation(message)
            }
            irvin_core::IrvinError::RateLimitExceeded { message, .. } => {
                SdkError::RateLimit(message)
            }
            irvin_core::IrvinError::Internal { message, .. } => {
                SdkError::Internal(message)
            }
        }
    }
}

impl From<std::io::Error> for SdkError {
    fn from(e: std::io::Error) -> Self {
        SdkError::Storage(e.to_string())
    }
}

impl From<serde_json::Error> for SdkError {
    fn from(e: serde_json::Error) -> Self {
        SdkError::Internal(format!("JSON: {e}"))
    }
}

impl From<reqwest::Error> for SdkError {
    fn from(e: reqwest::Error) -> Self {
        SdkError::Network(e.to_string())
    }
}

/// Convenience alias for `Result<T, SdkError>`.
pub type SdkResult<T> = Result<T, SdkError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_all_variants_have_display_messages() {
        let errors = vec![
            SdkError::Config("bad config".to_string()),
            SdkError::ModelLoad("model missing".to_string()),
            SdkError::Network("connection refused".to_string()),
            SdkError::Storage("disk full".to_string()),
            SdkError::Inference("tensor shape mismatch".to_string()),
            SdkError::Lsp("server crashed".to_string()),
            SdkError::Guardian("rule violation".to_string()),
            SdkError::License("expired".to_string()),
            SdkError::Sandbox("seccomp blocked".to_string()),
            SdkError::Provider("anthropic unavailable".to_string()),
            SdkError::Compression("integrity below threshold".to_string()),
            SdkError::Memory("embedding failed".to_string()),
            SdkError::Validation("missing field".to_string()),
            SdkError::RateLimit("quota exceeded".to_string()),
            SdkError::Internal("unexpected state".to_string()),
            SdkError::NotInitialized,
            SdkError::FeatureDisabled("swarm".to_string()),
            SdkError::Timeout("operation took too long".to_string()),
            SdkError::Llm("context window exceeded".to_string()),
            SdkError::Skill("synthesis failed".to_string()),
            SdkError::Stream("connection dropped".to_string()),
            SdkError::Swarm("agent crashed".to_string()),
            SdkError::Stats("query failed".to_string()),
        ];

        for err in &errors {
            let msg = err.to_string();
            assert!(
                !msg.is_empty(),
                "Error variant {:?} has empty Display message",
                err
            );
        }
    }

    #[test]
    fn test_category_matches_variant_name() {
        assert_eq!(SdkError::Config(String::new()).category(), "config");
        assert_eq!(
            SdkError::ModelLoad(String::new()).category(),
            "model_load"
        );
        assert_eq!(SdkError::Network(String::new()).category(), "network");
        assert_eq!(SdkError::Storage(String::new()).category(), "storage");
        assert_eq!(
            SdkError::Inference(String::new()).category(),
            "inference"
        );
        assert_eq!(SdkError::Lsp(String::new()).category(), "lsp");
        assert_eq!(
            SdkError::Guardian(String::new()).category(),
            "guardian"
        );
        assert_eq!(SdkError::License(String::new()).category(), "license");
        assert_eq!(SdkError::Sandbox(String::new()).category(), "sandbox");
        assert_eq!(
            SdkError::Provider(String::new()).category(),
            "provider"
        );
        assert_eq!(
            SdkError::Compression(String::new()).category(),
            "compression"
        );
        assert_eq!(SdkError::Memory(String::new()).category(), "memory");
        assert_eq!(
            SdkError::Validation(String::new()).category(),
            "validation"
        );
        assert_eq!(
            SdkError::RateLimit(String::new()).category(),
            "rate_limit"
        );
        assert_eq!(
            SdkError::Internal(String::new()).category(),
            "internal"
        );
        assert_eq!(
            SdkError::NotInitialized.category(),
            "not_initialized"
        );
        assert_eq!(
            SdkError::FeatureDisabled(String::new()).category(),
            "feature_disabled"
        );
        assert_eq!(SdkError::Timeout(String::new()).category(), "timeout");
        assert_eq!(SdkError::Llm(String::new()).category(), "llm");
        assert_eq!(SdkError::Skill(String::new()).category(), "skill");
        assert_eq!(SdkError::Stream(String::new()).category(), "stream");
        assert_eq!(SdkError::Swarm(String::new()).category(), "swarm");
        assert_eq!(SdkError::Stats(String::new()).category(), "stats");
    }

    #[test]
    fn test_message_extracts_inner_text() {
        assert_eq!(
            SdkError::Config("bad workspace path".to_string()).message(),
            "bad workspace path"
        );
        assert_eq!(
            SdkError::NotInitialized.message(),
            "SDK not initialized"
        );
        assert_eq!(
            SdkError::Swarm("agent timeout".to_string()).message(),
            "agent timeout"
        );
    }

    #[test]
    fn test_is_retryable_for_transient_errors() {
        assert!(SdkError::Network("timeout".to_string()).is_retryable());
        assert!(SdkError::Storage("locked".to_string()).is_retryable());
        assert!(
            SdkError::Inference("gpu oom".to_string()).is_retryable()
        );
        assert!(
            SdkError::Timeout("operation slow".to_string()).is_retryable()
        );
        assert!(
            SdkError::RateLimit("quota".to_string()).is_retryable()
        );
        assert!(
            SdkError::Provider("503".to_string()).is_retryable()
        );
    }

    #[test]
    fn test_is_retryable_false_for_permanent_errors() {
        assert!(
            !SdkError::Config("invalid json".to_string()).is_retryable()
        );
        assert!(
            !SdkError::Validation("missing field".to_string())
                .is_retryable()
        );
        assert!(
            !SdkError::License("expired".to_string()).is_retryable()
        );
        assert!(
            !SdkError::FeatureDisabled("swarm".to_string())
                .is_retryable()
        );
        assert!(!SdkError::NotInitialized.is_retryable());
        assert!(
            !SdkError::ModelLoad("corrupt file".to_string())
                .is_retryable()
        );
    }

    #[test]
    fn test_is_permanent_for_non_retryable_errors() {
        assert!(SdkError::Config("bad".to_string()).is_permanent());
        assert!(SdkError::Validation("invalid".to_string()).is_permanent());
        assert!(SdkError::License("expired".to_string()).is_permanent());
        assert!(
            SdkError::FeatureDisabled("swarm".to_string()).is_permanent()
        );
        assert!(SdkError::NotInitialized.is_permanent());
        assert!(
            SdkError::ModelLoad("missing".to_string()).is_permanent()
        );
    }

    #[test]
    fn test_is_permanent_false_for_transient_errors() {
        assert!(!SdkError::Network("timeout".to_string()).is_permanent());
        assert!(!SdkError::Storage("locked".to_string()).is_permanent());
        assert!(
            !SdkError::Inference("gpu oom".to_string()).is_permanent()
        );
        assert!(!SdkError::Timeout("slow".to_string()).is_permanent());
        assert!(
            !SdkError::RateLimit("quota".to_string()).is_permanent()
        );
    }

    #[test]
    fn test_from_irvin_error_model_load() {
        let irvin_err = irvin_core::IrvinError::model_load("ssm.onnx not found");
        let sdk_err: SdkError = irvin_err.into();
        assert!(matches!(sdk_err, SdkError::ModelLoad(_)));
        assert_eq!(sdk_err.message(), "ssm.onnx not found");
    }

    #[test]
    fn test_from_irvin_error_inference() {
        let irvin_err =
            irvin_core::IrvinError::inference("tensor shape mismatch");
        let sdk_err: SdkError = irvin_err.into();
        assert!(matches!(sdk_err, SdkError::Inference(_)));
        assert_eq!(sdk_err.message(), "tensor shape mismatch");
    }

    #[test]
    fn test_from_irvin_error_storage() {
        let irvin_err =
            irvin_core::IrvinError::storage("sqlite write failed");
        let sdk_err: SdkError = irvin_err.into();
        assert!(matches!(sdk_err, SdkError::Storage(_)));
        assert_eq!(sdk_err.message(), "sqlite write failed");
    }

    #[test]
    fn test_from_irvin_error_parse_maps_to_validation() {
        let irvin_err =
            irvin_core::IrvinError::parse("invalid JSON at line 42");
        let sdk_err: SdkError = irvin_err.into();
        assert!(matches!(sdk_err, SdkError::Validation(_)));
        assert_eq!(sdk_err.message(), "invalid JSON at line 42");
    }

    #[test]
    fn test_from_irvin_error_config() {
        let irvin_err = irvin_core::IrvinError::config(
            "workspace_path must not be empty",
        );
        let sdk_err: SdkError = irvin_err.into();
        assert!(matches!(sdk_err, SdkError::Config(_)));
        assert_eq!(
            sdk_err.message(),
            "workspace_path must not be empty"
        );
    }

    #[test]
    fn test_from_irvin_error_network() {
        let irvin_err =
            irvin_core::IrvinError::network("connection refused");
        let sdk_err: SdkError = irvin_err.into();
        assert!(matches!(sdk_err, SdkError::Network(_)));
        assert_eq!(sdk_err.message(), "connection refused");
    }

    #[test]
    fn test_from_irvin_error_validation() {
        let irvin_err =
            irvin_core::IrvinError::validation("path traversal detected");
        let sdk_err: SdkError = irvin_err.into();
        assert!(matches!(sdk_err, SdkError::Validation(_)));
        assert_eq!(sdk_err.message(), "path traversal detected");
    }

    #[test]
    fn test_from_irvin_error_rate_limit() {
        let irvin_err =
            irvin_core::IrvinError::rate_limit_exceeded("daily quota", 0);
        let sdk_err: SdkError = irvin_err.into();
        assert!(matches!(sdk_err, SdkError::RateLimit(_)));
    }

    #[test]
    fn test_from_irvin_error_internal() {
        let irvin_err =
            irvin_core::IrvinError::internal("unexpected panic");
        let sdk_err: SdkError = irvin_err.into();
        assert!(matches!(sdk_err, SdkError::Internal(_)));
        assert_eq!(sdk_err.message(), "unexpected panic");
    }

    #[test]
    fn test_from_io_error() {
        let io_err =
            std::io::Error::new(std::io::ErrorKind::NotFound, "file missing");
        let sdk_err: SdkError = io_err.into();
        assert!(matches!(sdk_err, SdkError::Storage(_)));
        assert!(sdk_err.message().contains("file missing"));
    }

    #[test]
    fn test_from_serde_json_error() {
        let json_err = serde_json::from_str::<serde_json::Value>("not json")
            .unwrap_err();
        let sdk_err: SdkError = json_err.into();
        assert!(matches!(sdk_err, SdkError::Internal(_)));
        assert!(sdk_err.message().starts_with("JSON:"));
    }

    #[test]
    fn test_from_reqwest_error() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let reqwest_err = rt.block_on(async {
            reqwest::get("http://localhost:99999/invalid-port")
                .await
                .unwrap_err()
        });
        let sdk_err: SdkError = reqwest_err.into();
        assert!(matches!(sdk_err, SdkError::Network(_)));
    }

    #[test]
    fn test_sdk_error_is_clone() {
        let err1 = SdkError::Config("test".to_string());
        let err2 = err1.clone();
        assert_eq!(err1.message(), err2.message());
        assert_eq!(err1.category(), err2.category());
    }

    #[test]
    fn test_sdk_error_is_debug() {
        let err = SdkError::Network("timeout".to_string());
        let debug_str = format!("{:?}", err);
        assert!(debug_str.contains("Network"));
        assert!(debug_str.contains("timeout"));
    }

    #[test]
    fn test_display_format_includes_category() {
        let err = SdkError::Config("bad value".to_string());
        let display = err.to_string();
        assert_eq!(display, "configuration error: bad value");
    }

    #[test]
    fn test_not_initialized_display() {
        let err = SdkError::NotInitialized;
        assert_eq!(err.to_string(), "SDK not initialized");
    }

    #[test]
    fn test_feature_disabled_display() {
        let err = SdkError::FeatureDisabled("swarm".to_string());
        assert_eq!(err.to_string(), "feature disabled: swarm");
    }

    #[test]
    fn test_rate_limit_display() {
        let err = SdkError::RateLimit("daily quota exceeded".to_string());
        assert_eq!(
            err.to_string(),
            "rate limit exceeded: daily quota exceeded"
        );
    }

    #[test]
    fn test_all_variants_are_distinct() {
        let variants = vec![
            SdkError::Config("a".to_string()),
            SdkError::ModelLoad("a".to_string()),
            SdkError::Network("a".to_string()),
            SdkError::Storage("a".to_string()),
            SdkError::Inference("a".to_string()),
            SdkError::Lsp("a".to_string()),
            SdkError::Guardian("a".to_string()),
            SdkError::License("a".to_string()),
            SdkError::Sandbox("a".to_string()),
            SdkError::Provider("a".to_string()),
            SdkError::Compression("a".to_string()),
            SdkError::Memory("a".to_string()),
            SdkError::Validation("a".to_string()),
            SdkError::RateLimit("a".to_string()),
            SdkError::Internal("a".to_string()),
            SdkError::NotInitialized,
            SdkError::FeatureDisabled("a".to_string()),
            SdkError::Timeout("a".to_string()),
            SdkError::Llm("a".to_string()),
            SdkError::Skill("a".to_string()),
            SdkError::Stream("a".to_string()),
            SdkError::Swarm("a".to_string()),
            SdkError::Stats("a".to_string()),
        ];

        let categories: Vec<&str> =
            variants.iter().map(|v| v.category()).collect();

        let unique: std::collections::HashSet<&str> =
            categories.iter().copied().collect();

        assert_eq!(
            categories.len(),
            unique.len(),
            "All variants must have distinct categories"
        );
    }

    #[test]
    fn test_retryable_and_permanent_are_mutually_exclusive() {
        let variants = vec![
            SdkError::Config("a".to_string()),
            SdkError::ModelLoad("a".to_string()),
            SdkError::Network("a".to_string()),
            SdkError::Storage("a".to_string()),
            SdkError::Inference("a".to_string()),
            SdkError::Lsp("a".to_string()),
            SdkError::Guardian("a".to_string()),
            SdkError::License("a".to_string()),
            SdkError::Sandbox("a".to_string()),
            SdkError::Provider("a".to_string()),
            SdkError::Compression("a".to_string()),
            SdkError::Memory("a".to_string()),
            SdkError::Validation("a".to_string()),
            SdkError::RateLimit("a".to_string()),
            SdkError::Internal("a".to_string()),
            SdkError::NotInitialized,
            SdkError::FeatureDisabled("a".to_string()),
            SdkError::Timeout("a".to_string()),
            SdkError::Llm("a".to_string()),
            SdkError::Skill("a".to_string()),
            SdkError::Stream("a".to_string()),
            SdkError::Swarm("a".to_string()),
            SdkError::Stats("a".to_string()),
        ];

        for err in &variants {
            let retryable = err.is_retryable();
            let permanent = err.is_permanent();
            assert!(
                !(retryable && permanent),
                "Error {:?} cannot be both retryable and permanent",
                err
            );
        }
    }

    #[test]
    fn test_sdk_result_type_alias() {
        let ok_result: SdkResult<i32> = Ok(42);
        assert_eq!(ok_result.unwrap(), 42);

        let err_result: SdkResult<i32> =
            Err(SdkError::Config("bad".to_string()));
        assert!(err_result.is_err());
    }
}
