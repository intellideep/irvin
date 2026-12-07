//! Irvin SDK — Enterprise LLM context compression and orchestration.
//!
//! This crate is the public entry point for consuming Irvin from Rust and
//! Python. It wires together the engine, configuration, and FFI layers into
//! a single dependency that downstream applications can import.
//!
//! The SDK is organized into three layers:
//!
//! - Error types (`error`): Typed error hierarchy with 1:1 mapping to
//!   Python exceptions via the FFI boundary.
//! - Runtime (`runtime`): Global Tokio runtime for native Rust consumers
//!   that call async engine methods without a Python interpreter.
//! - FFI (`ffi`): PyO3 bindings that expose every engine subsystem to
//!   Python as `irvin.irvin_core`.
//!
//! Python consumers:
//!
//! When compiled with the `python` feature, the `ffi::python` module
//! registers a `#[pymodule]` named `irvin_core` containing all tool classes
//! (`GraphTools`, `LspTools`, `MemoryTools`, etc.), shared types
//! (`FileOpResult`, `CodeLocation`, `SandboxOutput`), and custom exceptions
//! (`IrvinBaseError` and subclasses).
//!
//! Rust consumers
//!
//! Native Rust code imports `IrvinEngine`, `EngineConfig`, and `RuntimeConfig`
//! directly, then calls async methods via the global runtime returned by
//! `get_runtime()`.

pub mod error;
pub mod runtime;

#[cfg(feature = "python")]
pub mod ffi;

#[cfg(feature = "python")]
pub use ffi::*;

pub use error::{SdkError, SdkResult};

pub use runtime::get_runtime;

/// Runtime configuration controlling model download, telemetry, and logging.
///
/// Loaded from environment variables via `RuntimeConfig::from_env()` or
/// constructed explicitly with `RuntimeConfig::builder()`.
pub use irvin_config::RuntimeConfig;

/// Engine configuration defining workspace paths, Redis URL, and subsystem
/// settings.
///
/// Constructed via `EngineConfig::builder(workspace_path)` and validated
/// before engine initialization.
pub use irvin_engine::EngineConfig;

/// The core engine that orchestrates all subsystems: inference, code graph,
/// compression pipeline, LSP, memory, skills, swarm, loops, and more.
///
/// Created with `IrvinEngine::new(config, runtime)` and initialized via
/// `engine.initialize().await`.
pub use irvin_engine::IrvinEngine;

/// Classification of message blocks in the compression pipeline.
///
/// Determines which blocks are preserved as ledger (System, Constraint,
/// ToolCall) versus compressed as narrative (User, Assistant, ToolOutput).
pub use ::irvin_core::BlockType;

/// A single message block with role, content, token count, and metadata.
///
/// The fundamental unit processed by the compression pipeline. Blocks are
/// classified by `BlockType` and optionally marked as ledger entries that
/// bypass compression.
pub use ::irvin_core::MessageBlock;


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sdk_error_variants_are_accessible() {
        let err = SdkError::Config("test".to_string());
        assert!(matches!(err, SdkError::Config(_)));

        let err = SdkError::NotInitialized;
        assert!(matches!(err, SdkError::NotInitialized));

        let err = SdkError::Network("timeout".to_string());
        assert!(matches!(err, SdkError::Network(_)));
    }

    #[test]
    fn test_sdk_result_type_alias_works() {
        let ok: SdkResult<i32> = Ok(42);
        assert_eq!(ok.unwrap(), 42);

        let err: SdkResult<i32> = Err(SdkError::Internal("fail".to_string()));
        assert!(err.is_err());
    }

    #[test]
    fn test_get_runtime_returns_same_instance() {
        let rt1 = get_runtime().unwrap();
        let rt2 = get_runtime().unwrap();
        assert!(std::ptr::eq(rt1, rt2));
    }

    #[test]
    fn test_runtime_config_from_env() {
        let config = RuntimeConfig::from_env();
        assert!(!config.models_url.is_empty());
        assert!(!config.log_level.is_empty());
    }

    #[test]
    fn test_runtime_config_builder() {
        let config = RuntimeConfig::builder()
            .log_level("debug")
            .skip_model_download(true)
            .build()
            .unwrap();
        assert_eq!(config.log_level, "debug");
        assert!(config.skip_model_download);
    }

    #[test]
    fn test_engine_config_builder() {
        let temp_dir = tempfile::tempdir().unwrap();
        let config = EngineConfig::builder(temp_dir.path()).build_unchecked();
        assert_eq!(config.workspace_path, temp_dir.path());
        assert!(!config.workspace_id.is_empty());
    }

    #[test]
    fn test_block_type_variants() {
        assert_eq!(BlockType::System.as_str(), "system");
        assert_eq!(BlockType::User.as_str(), "user");
        assert_eq!(BlockType::Assistant.as_str(), "assistant");
        assert_eq!(BlockType::ToolCall.as_str(), "tool_call");
        assert_eq!(BlockType::ToolOutput.as_str(), "tool_output");
        assert_eq!(BlockType::Error.as_str(), "error");
        assert_eq!(BlockType::Constraint.as_str(), "constraint");
    }

    #[test]
    fn test_block_type_is_critical() {
        assert!(BlockType::System.is_critical());
        assert!(BlockType::Constraint.is_critical());
        assert!(BlockType::ToolCall.is_critical());
        assert!(!BlockType::User.is_critical());
        assert!(!BlockType::Assistant.is_critical());
        assert!(!BlockType::ToolOutput.is_critical());
        assert!(!BlockType::Error.is_critical());
    }

    #[test]
    fn test_message_block_creation() {
        let block = MessageBlock::new(
            "user".to_string(),
            "Hello, world!".to_string(),
            BlockType::User,
        );
        assert_eq!(block.role, "user");
        assert_eq!(block.content, "Hello, world!");
        assert_eq!(block.block_type, BlockType::User);
        assert!(!block.is_ledger);
        assert!(block.token_count > 0);
    }

    #[test]
    fn test_message_block_ledger_classification() {
        let system = MessageBlock::new(
            "system".to_string(),
            "You are helpful.".to_string(),
            BlockType::System,
        );
        assert!(system.is_ledger);
        assert!(system.should_preserve());

        let user = MessageBlock::new(
            "user".to_string(),
            "Hello".to_string(),
            BlockType::User,
        );
        assert!(!user.is_ledger);
        assert!(!user.should_preserve());

        let constraint = MessageBlock::new(
            "system".to_string(),
            "Do not use unwrap.".to_string(),
            BlockType::Constraint,
        );
        assert!(constraint.is_ledger);
        assert!(constraint.should_preserve());
    }

    #[test]
    fn test_message_block_with_session() {
        let block = MessageBlock::with_session(
            "user".to_string(),
            "test".to_string(),
            BlockType::User,
            "session-123",
        );
        assert_eq!(block.session_id, "session-123");
    }

    #[test]
    fn test_message_block_with_raw_content() {
        let block = MessageBlock::new(
            "user".to_string(),
            "compressed".to_string(),
            BlockType::User,
        )
        .with_raw_content("original full content");
        assert_eq!(
            block.raw_content.as_deref(),
            Some("original full content")
        );
    }

    #[test]
    fn test_message_block_with_metadata() {
        let block = MessageBlock::new(
            "system".to_string(),
            "context".to_string(),
            BlockType::Constraint,
        )
        .with_metadata("source", "code_graph")
        .with_metadata("file", "src/main.rs");
        assert_eq!(
            block.metadata.get("source").map(String::as_str),
            Some("code_graph")
        );
        assert_eq!(
            block.metadata.get("file").map(String::as_str),
            Some("src/main.rs")
        );
    }

    #[test]
    fn test_message_block_with_token_count() {
        let block = MessageBlock::new(
            "user".to_string(),
            "test".to_string(),
            BlockType::User,
        )
        .with_token_count(100);
        assert_eq!(block.token_count, 100);
    }

    #[test]
    fn test_block_type_from_str() {
        assert_eq!(
            "system".parse::<BlockType>().unwrap(),
            BlockType::System
        );
        assert_eq!("user".parse::<BlockType>().unwrap(), BlockType::User);
        assert_eq!(
            "assistant".parse::<BlockType>().unwrap(),
            BlockType::Assistant
        );
        assert_eq!(
            "tool_call".parse::<BlockType>().unwrap(),
            BlockType::ToolCall
        );
        assert_eq!(
            "constraint".parse::<BlockType>().unwrap(),
            BlockType::Constraint
        );
        assert!("invalid".parse::<BlockType>().is_err());
    }

    #[test]
    fn test_block_type_display() {
        assert_eq!(format!("{}", BlockType::System), "system");
        assert_eq!(format!("{}", BlockType::User), "user");
        assert_eq!(format!("{}", BlockType::Assistant), "assistant");
    }

    #[test]
    fn test_sdk_error_display_messages() {
        assert_eq!(
            SdkError::Config("bad value".to_string()).to_string(),
            "configuration error: bad value"
        );
        assert_eq!(
            SdkError::NotInitialized.to_string(),
            "SDK not initialized"
        );
        assert_eq!(
            SdkError::FeatureDisabled("swarm".to_string()).to_string(),
            "feature disabled: swarm"
        );
    }

    #[test]
    fn test_sdk_error_from_io_error() {
        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "file missing");
        let sdk_err: SdkError = io_err.into();
        assert!(matches!(sdk_err, SdkError::Storage(_)));
    }

    #[test]
    fn test_sdk_error_from_serde_json_error() {
        let json_err = serde_json::from_str::<serde_json::Value>("not json").unwrap_err();
        let sdk_err: SdkError = json_err.into();
        assert!(matches!(sdk_err, SdkError::Internal(_)));
    }
}
