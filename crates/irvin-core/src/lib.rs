//! Foundation crate for the Irvin workspace.
//!
//! This crate provides the shared types, error definitions, traits, and
//! primitives that every other crate in the workspace depends on. It does
//! not depend on any other Irvin crate so that the dependency graph stays
//! acyclic and every subsystem can consume the same vocabulary without
//! pulling in unrelated code.
//!
//! The crate exposes three families of items. The first family is the type
//! vocabulary: the message blocks, the code nodes, the graph snapshots, and
//! the compressed context produced by the compression pipeline. The second
//! family is the trait contracts that invert dependency edges between the
//! engine and its subsystems, for example the storage backend and the LSP
//! data provider. The third family is the infrastructure primitives that
//! more than one crate needs at once, such as the unified diff parser and
//! the license gate.
//!
//! Feature flags control which modules are compiled. The default set
//! enables the standard library and serde support. The async flag turns on
//! the trait definitions that require async-trait and tokio. The tiktoken
//! flag enables the precise tokenizer. The circuit-breaker flag enables
//! fault tolerance primitives. The stats flag enables the SQLite-backed
//! usage repository. The full flag enables every optional feature at once.

/// Inference configuration and model path resolution.
pub mod config;

/// Structured error types shared across the workspace.
pub mod error;

/// Language server types that do not depend on the lsp-types crate.
pub mod lsp_types;

/// SQLite-backed usage statistics enabled by the stats feature.
#[cfg(feature = "stats")]
pub mod stats;

/// Trait contracts that invert dependency edges between subsystems.
pub mod traits;

/// Core vocabulary types used by every other crate.
pub mod types;

/// Fault tolerance primitives enabled by the circuit-breaker feature.
#[cfg(feature = "circuit-breaker")]
pub mod circuit_breaker;

/// Unified diff parsing and application.
pub mod diff;

/// Feature gating by license tier.
pub mod license_gate;

/// Prompt builders for edit, fix, refactor, and plan operations.
pub mod prompt;

// Configuration and error types.
pub use config::{default_models_path, irvin_home_dir, InferenceConfig, InferenceConfigBuilder};
pub use error::{IrvinError, Result};

// Core vocabulary.
pub use types::{
    BlockType, CodeNode, CompressedContext, Embedding, EntityType, GraphSnapshot, MessageBlock,
    RelationType, ResponseFormat,
};

// Fault tolerance.
#[cfg(feature = "circuit-breaker")]
pub use circuit_breaker::{
    CircuitBreaker, CircuitBreakerConfig, CircuitBreakerError, CircuitBreakerState,
};

// Usage statistics.
#[cfg(feature = "stats")]
pub use stats::{SqliteStatsRepository, StatsRepository, UsageSummary};

// Tensor type aliases. These are shape preserving so callers can chain
// operations without reshaping intermediate results.
pub use ndarray::{
    Array1, Array2, Array3, ArrayD, ArrayView1, ArrayView2, ArrayView3
};


// Token counters.
pub use types::{CharacterBasedCounter, TokenCounter};

// Language server types.
pub use lsp_types::{
    DiffValidationReport, FileTextEdit, LspDiagnostic, LspNodeData, SafeWorkspaceEdit,
    SymbolImpact, TextEdit,
};

// Trait contracts enabled by the async feature.
#[cfg(feature = "async")]
pub use traits::{
    EmbedderBackend, EventEmitter, GraphStorageBackend, InferenceBackend, LspDataProvider,
    NoopEventEmitter, NoopLspDataProvider, NoopStatsRecorder, StatsRecorder, StorageBackend,
};

// Precise tokenizer.
#[cfg(feature = "tiktoken")]
pub use types::TiktokenCounter;

// Diff engine.
pub use diff::{DiffApplier, DiffError, DiffHunk, DiffLine, DiffParser, FileDiff, ParsedDiff};

// License gating.
pub use license_gate::{Feature, LicenseGate};

// Prompt builders.
pub use prompt::{
    AffectedFile, CodeSnippet, EditPromptContext, FixPromptContext, PromptBuilder,
    RefactorPromptContext, RefactorType,
};

/// Version of the crate as declared in Cargo.toml.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Name of the crate as declared in Cargo.toml.
pub const NAME: &str = env!("CARGO_PKG_NAME");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_constant_is_not_empty() {
        assert!(!VERSION.is_empty());
    }

    #[test]
    fn version_constant_matches_cargo_manifest() {
        assert_eq!(VERSION, env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn name_constant_matches_the_crate_name() {
        assert_eq!(NAME, "irvin-core");
    }

    #[test]
    fn message_block_is_reachable_through_the_crate_root() {
        let block = MessageBlock::new(
            "user".to_string(),
            "hello".to_string(),
            BlockType::User,
        );
        assert_eq!(block.role, "user");
        assert_eq!(block.block_type, BlockType::User);
        assert!(block.token_count > 0);
    }

    #[test]
    fn code_node_is_reachable_through_the_crate_root() {
        let node = CodeNode::new("id", EntityType::Function, "name", "src/lib.rs");
        assert_eq!(node.entity_type, EntityType::Function);
        assert_eq!(node.name, "name");
    }

    #[test]
    fn graph_snapshot_is_reachable_through_the_crate_root() {
        let snapshot = GraphSnapshot::new(vec![], vec![]);
        assert_eq!(snapshot.node_count(), 0);
        assert_eq!(snapshot.edge_count(), 0);
    }

    #[test]
    fn compressed_context_is_reachable_through_the_crate_root() {
        let ctx = CompressedContext::new(vec![], 100, 50, 0.9);
        assert_eq!(ctx.tokens_saved, 50);
        assert!(ctx.is_high_integrity(0.85));
    }

    #[test]
    fn relation_type_is_reachable_through_the_crate_root() {
        assert_eq!(RelationType::Contains.as_str(), "contains");
        assert_eq!(RelationType::Calls.to_string(), "calls");
    }

    #[test]
    fn entity_type_is_reachable_through_the_crate_root() {
        assert_eq!(EntityType::File.as_str(), "file");
        assert_eq!(EntityType::Function.to_string(), "function");
    }

    #[test]
    fn response_format_default_is_text() {
        assert_eq!(ResponseFormat::default(), ResponseFormat::Text);
    }

    #[test]
    fn irvin_error_is_reachable_through_the_crate_root() {
        let err = IrvinError::validation("test");
        assert_eq!(err.category(), "validation");
        assert_eq!(err.message(), "test");
    }

    #[test]
    fn result_alias_is_usable_from_the_crate_root() {
        fn returns_result() -> Result<i32> {
            Ok(42)
        }
        assert_eq!(returns_result().unwrap(), 42);
    }

    #[test]
    fn character_based_counter_is_reachable_through_the_crate_root() {
        let counter = CharacterBasedCounter;
        assert_eq!(counter.count(""), 0);
        assert!(counter.count("hello") > 0);
    }

    #[test]
    fn token_counter_trait_is_reachable_through_the_crate_root() {
        fn accepts_counter<T: TokenCounter>(_counter: &T) {}
        accepts_counter(&CharacterBasedCounter);
    }

    #[test]
    fn array_aliases_are_reachable_through_the_crate_root() {
        let a1: Array1<f32> = Array1::zeros(4);
        let a2: Array2<f32> = Array2::zeros((2, 3));
        let a3: Array3<f32> = Array3::zeros((1, 2, 3));
        assert_eq!(a1.len(), 4);
        assert_eq!(a2.dim(), (2, 3));
        assert_eq!(a3.dim(), (1, 2, 3));
    }

    #[test]
    fn license_gate_is_reachable_through_the_crate_root() {
        let free = LicenseGate::new(false);
        assert!(free.check_feature(Feature::Swarm).is_ok());
        assert!(free.check_feature(Feature::ParallelLsp).is_err());

        let pro = LicenseGate::new(true);
        assert!(pro.check_feature(Feature::ParallelLsp).is_ok());
    }

    // Diff engine

    #[test]
    fn diff_parser_is_reachable_through_the_crate_root() {
        let diff = "--- a/x\n+++ b/x\n@@ -1,1 +1,1 @@\n-old\n+new\n";
        let parsed = DiffParser::parse(diff, std::path::Path::new("/tmp"))
            .expect("parse must succeed");
        assert_eq!(parsed.files.len(), 1);
    }

    #[test]
    fn prompt_builder_is_reachable_through_the_crate_root() {
        let blocks = PromptBuilder::build_plan_prompt("goal", &[], &[]);
        assert_eq!(blocks.len(), 2);
    }

    #[test]
    fn prompt_context_types_are_reachable_through_the_crate_root() {
        // Verify the types are nameable through the crate root path
        // without constructing them, since construction requires many
        // fields that are irrelevant to this contract test.
        let _ = std::any::type_name::<EditPromptContext>();
        let _ = std::any::type_name::<FixPromptContext>();
        let _ = std::any::type_name::<RefactorPromptContext>();
        let _ = std::any::type_name::<CodeSnippet>();
        let _ = std::any::type_name::<AffectedFile>();
        assert_eq!(RefactorType::Rename.description(), "rename symbol");
    }

    // Config

    #[test]
    fn inference_config_is_reachable_through_the_crate_root() {
        let config = InferenceConfig::default();
        assert_eq!(config.workspace_id, "default");
    }

    #[test]
    fn model_path_helpers_are_reachable_through_the_crate_root() {
        let home = irvin_home_dir();
        assert!(home.ends_with(".irvin"));
        assert_eq!(default_models_path(), home.join("models"));
    }

    #[test]
    fn lsp_types_are_reachable_through_the_crate_root() {
        let data = LspNodeData::empty();
        assert!(!data.is_enriched());
        assert_eq!(data.impact(), SymbolImpact::Low);

        let report = DiffValidationReport::safe();
        assert!(report.is_safe);
        assert!(!report.has_critical_errors());

        let diagnostic = LspDiagnostic {
            severity: 1,
            message: "boom".to_string(),
            ..Default::default()
        };
        assert!(diagnostic.is_error());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn block_type_serde_is_reachable_through_the_crate_root() {
        let json = serde_json::to_string(&BlockType::ToolCall)
            .expect("serialization must succeed");
        assert_eq!(json, "\"tool_call\"");
    }

    #[cfg(feature = "async")]
    #[test]
    fn noop_event_emitter_is_reachable_through_the_crate_root() {
        let emitter = NoopEventEmitter;
        emitter.emit_event("lifecycle", serde_json::json!({"phase": "start"}));
    }

    #[cfg(feature = "async")]
    #[test]
    fn noop_lsp_provider_is_reachable_through_the_crate_root() {
        let provider = NoopLspDataProvider;
        assert!(provider
            .as_any()
            .downcast_ref::<NoopLspDataProvider>()
            .is_some());
    }

    #[cfg(feature = "async")]
    #[test]
    fn storage_backend_trait_is_reachable_through_the_crate_root() {
        // Reference the trait through its crate-root path so the test fails
        // to compile if the re-export is ever removed or renamed. The
        // function is never called; what matters is that the type checker
        // resolves the path successfully.
        let _: Option<&dyn StorageBackend> = None;
    }

    #[cfg(feature = "circuit-breaker")]
    #[test]
    fn circuit_breaker_state_is_reachable_through_the_crate_root() {
        assert_eq!(CircuitBreakerState::Closed.as_str(), "closed");
        assert_eq!(CircuitBreakerState::Open.as_str(), "open");
        assert_eq!(CircuitBreakerState::HalfOpen.as_str(), "half_open");
    }

    #[cfg(feature = "stats")]
    #[test]
    fn usage_summary_is_reachable_through_the_crate_root() {
        let summary = UsageSummary::default();
        assert_eq!(summary.tokens_saved, 0);
        assert_eq!(summary.skills_learned, 0);
    }

    #[cfg(feature = "stats")]
    #[test]
    fn stats_repository_trait_is_reachable_through_the_crate_root() {
        fn accepts_repository<T: StatsRepository>() {}
        accepts_repository::<SqliteStatsRepository>();
    }
}
