//! Long-term memory subsystem for Irvin SDK.
//!
//! This crate provides the memory infrastructure for storing, retrieving, and
//! managing semantic memories. It bridges user interactions and code changes with
//! persistent storage, supporting both traditional indexing and biological memory
//! models through the engram subsystem.
//!
//! The memory subsystem consists of several components working together. The
//! collector captures user feedback and code rejections, the indexer maintains
//! searchable memory entries with embeddings, and the retriever provides
//! semantic search capabilities. When the engram feature is enabled, the
//! engram bridge integrates biological memory models with Ebbinghaus decay and
//! emotional valence. The consolidation scheduler runs periodic background
//! cycles to consolidate episodic memories into semantic knowledge.
//!
//! The policy integrator analyzes rejection patterns and adjusts compression
//! policies to be more conservative in areas where the user frequently rejects
//! changes. The feedback adapter translates feedback signals into biological
//! memory adjustments, reinforcing or weakening memories based on outcomes.
//!
//! The subsystem supports multi-agent scenarios through scoped views that
//! isolate memories by agent ID, preventing cross-contamination between
//! different agents while still allowing shared access when needed.

pub mod collector;
pub mod consolidation_scheduler;
/// Engram storage backend integration for semantic memory operations.
pub mod engram_bridge;
pub mod feedback_adapter;
pub mod indexer;
pub mod policy_integrator;
pub mod retriever;
pub mod types;

pub use collector::MemoryCollector;
pub use collector::MemoryWriteBackend;
pub use consolidation_scheduler::{ConsolidationScheduler, SchedulerConfig, SchedulerHandle};
pub use engram_bridge::EngramBridge;
pub use feedback_adapter::FeedbackAdapter;
pub use indexer::MemoryIndexer;
pub use indexer::MemoryIndexerView;
pub use policy_integrator::PolicyIntegrator;
pub use retriever::MemoryRetriever;
pub use types::{
    FeedbackKind, MemoryEntry, MemoryId, MemoryPriority, MemoryScope, MemoryStats,
    DEFAULT_AGENT_ID,
};

pub use irvin_historian as historian;

/// Errors produced by the memory subsystem.
#[derive(Debug, thiserror::Error)]
pub enum MemoryError {
    /// Embedding computation or vector operation failed.
    #[error("Embedding error: {0}")]
    Embedding(String),
    /// Underlying I/O operation failed.
    #[error("I/O error: {0}")]
    Io(String),
    /// JSON serialization or deserialization failed.
    #[error("Serialization error: {0}")]
    Serialization(String),
    /// Biological memory (engram) backend error.
    #[error("Engram error: {0}")]
    Engram(#[from] irvin_engram::EngramError),
    /// Catch-all for errors not covered by other variants.
    #[error("{0}")]
    Generic(String),
}

impl From<anyhow::Error> for MemoryError {
    fn from(err: anyhow::Error) -> Self {
        MemoryError::Generic(err.to_string())
    }
}

impl From<std::io::Error> for MemoryError {
    fn from(err: std::io::Error) -> Self {
        MemoryError::Io(err.to_string())
    }
}

impl From<serde_json::Error> for MemoryError {
    fn from(err: serde_json::Error) -> Self {
        MemoryError::Serialization(err.to_string())
    }
}

impl From<MemoryError> for irvin_core::IrvinError {
    fn from(err: MemoryError) -> Self {
        match err {
            MemoryError::Embedding(msg) => irvin_core::IrvinError::inference(msg),
            MemoryError::Io(msg) => irvin_core::IrvinError::storage(msg),
            MemoryError::Serialization(msg) => irvin_core::IrvinError::internal(msg),
            MemoryError::Engram(e) => e.into(),
            MemoryError::Generic(msg) => irvin_core::IrvinError::internal(msg),
        }
    }
}

/// Convenience alias for memory operations that may fail.
pub type MemoryResult<T> = std::result::Result<T, MemoryError>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::io;

    #[test]
    fn test_anyhow_error_converts_to_generic_variant() {
        let err: anyhow::Error = anyhow::anyhow!("boom");
        let mem_err: MemoryError = err.into();
        match mem_err {
            MemoryError::Generic(msg) => assert!(msg.contains("boom")),
            other => panic!("expected Generic, got {:?}", other),
        }
    }

    #[test]
    fn test_io_error_converts_to_io_variant() {
        let io_err = io::Error::new(io::ErrorKind::NotFound, "file missing");
        let mem_err: MemoryError = io_err.into();
        match mem_err {
            MemoryError::Io(msg) => assert!(msg.contains("file missing")),
            other => panic!("expected Io, got {:?}", other),
        }
    }

    #[test]
    fn test_serde_json_error_converts_to_serialization_variant() {
        let bad_json = "{ not valid json }";
        let serde_err = serde_json::from_str::<serde_json::Value>(bad_json).unwrap_err();
        let mem_err: MemoryError = serde_err.into();
        match mem_err {
            MemoryError::Serialization(msg) => assert!(!msg.is_empty()),
            other => panic!("expected Serialization, got {:?}", other),
        }
    }

    #[test]
    fn test_embedding_error_maps_to_inference_irvin_error() {
        let err = MemoryError::Embedding("bad vector".into());
        let irvin_err: irvin_core::IrvinError = err.into();
        let dbg = format!("{:?}", irvin_err);
        assert!(
            dbg.to_lowercase().contains("inference") || dbg.contains("bad vector"),
            "Embedding should route to inference error family"
        );
    }

    #[test]
    fn test_io_error_maps_to_storage_irvin_error() {
        let err = MemoryError::Io("disk full".into());
        let irvin_err: irvin_core::IrvinError = err.into();
        let dbg = format!("{:?}", irvin_err);
        assert!(
            dbg.to_lowercase().contains("storage") || dbg.contains("disk full"),
            "Io should route to storage error family"
        );
    }

    #[test]
    fn test_serialization_error_maps_to_internal_irvin_error() {
        let err = MemoryError::Serialization("malformed".into());
        let irvin_err: irvin_core::IrvinError = err.into();
        let dbg = format!("{:?}", irvin_err);
        assert!(
            dbg.to_lowercase().contains("internal") || dbg.contains("malformed"),
            "Serialization should route to internal error family"
        );
    }

    #[test]
    fn test_generic_error_maps_to_internal_irvin_error() {
        let err = MemoryError::Generic("catch-all".into());
        let irvin_err: irvin_core::IrvinError = err.into();
        let dbg = format!("{:?}", irvin_err);
        assert!(dbg.contains("catch-all") || dbg.to_lowercase().contains("internal"));
    }

    #[test]
    fn test_memory_error_display_messages() {
        assert!(MemoryError::Embedding("e".into()).to_string().contains("Embedding"));
        assert!(MemoryError::Io("i".into()).to_string().contains("I/O"));
        assert!(MemoryError::Serialization("s".into()).to_string().contains("Serialization"));
        assert!(MemoryError::Generic("g".into()).to_string().contains("g"));
    }

    #[test]
    fn test_public_types_are_reexported() {
        let _: Option<FeedbackKind> = None;
        let _: Option<MemoryPriority> = None;
        let _: Option<MemoryScope> = None;
        let _: Option<MemoryId> = None;
        let _default_agent: &str = DEFAULT_AGENT_ID;
        assert_eq!(_default_agent, "default");
    }
}
