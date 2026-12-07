//! Error types and conversion mappings for the EngramDB subsystem.
//!
//! This module defines the central error enum for all biological memory
//! operations, covering database failures, serialization issues, missing
//! engrams, invalid embeddings, and consolidation errors. It also provides
//! a transparent conversion layer that maps these domain-specific errors
//! into the core IrvinError hierarchy, ensuring that failures propagate
//! correctly through the engine without leaking internal implementation
//! details.

use thiserror::Error;
use tokio::task::JoinError;

/// Central error type for the EngramDB subsystem. It encapsulates every
/// failure mode that can occur during memory storage, retrieval, and
/// biological consolidation, from low-level database and I/O errors to
/// high-level semantic and configuration failures.
#[derive(Error, Debug)]
pub enum EngramError {
    /// A low-level SQLite or storage backend operation failed.
    #[error("Database error: {0}")]
    Database(#[from] rusqlite::Error),

    /// JSON serialization or deserialization of an engram payload failed.
    #[error("Serialization error: {0}")]
    Serialization(#[from] serde_json::Error),

    /// A filesystem or network I/O operation failed.
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    /// The requested engram identifier does not exist in the active store.
    #[error("Engram not found: {0}")]
    NotFound(uuid::Uuid),

    /// The provided embedding vector does not match the expected dimensionality.
    #[error("Invalid embedding dimension: expected {expected}, got {actual}")]
    InvalidEmbeddingDimension {
        /// The dimensionality required by the current inference model.
        expected: usize,
        /// The dimensionality of the vector that was actually provided.
        actual: usize,
    },

    /// The sleep cycle or semantic clustering operation failed to complete.
    #[error("Consolidation error: {0}")]
    Consolidation(String),

    /// A schema migration or database upgrade failed.
    #[error("Migration error: {0}")]
    Migration(String),

    /// The subsystem configuration is invalid or missing required fields.
    #[error("Configuration error: {0}")]
    Config(String),

    /// A background Tokio task panicked or was cancelled unexpectedly.
    #[error("Task join error: {0}")]
    JoinError(#[from] JoinError),

    /// A generic internal error wrapper for unclassified failures.
    #[error("Internal error: {0}")]
    Internal(#[from] anyhow::Error),
}

/// Maps domain-specific EngramError variants into the global IrvinError
/// hierarchy. This allows the engine to handle memory subsystem failures
/// uniformly alongside other core components.
impl From<EngramError> for irvin_core::IrvinError {
    fn from(err: EngramError) -> Self {
        match err {
            EngramError::Database(e) => {
                irvin_core::IrvinError::storage_with_source("EngramDB database error", e)
            }
            EngramError::Serialization(e) => {
                irvin_core::IrvinError::internal_with_source("EngramDB serialization error", e)
            }
            EngramError::Io(e) => {
                irvin_core::IrvinError::storage_with_source("EngramDB IO error", e)
            }
            EngramError::NotFound(id) => {
                irvin_core::IrvinError::storage(format!("Engram not found: {}", id))
            }
            EngramError::InvalidEmbeddingDimension { expected, actual } => {
                irvin_core::IrvinError::validation(format!(
                    "Invalid embedding dimension: expected {}, got {}",
                    expected, actual
                ))
            }
            EngramError::Consolidation(msg) => {
                irvin_core::IrvinError::internal(format!("Consolidation error: {}", msg))
            }
            EngramError::Migration(msg) => {
                irvin_core::IrvinError::storage(format!("Migration error: {}", msg))
            }
            EngramError::Config(msg) => {
                irvin_core::IrvinError::config(format!("EngramDB config error: {}", msg))
            }
            EngramError::JoinError(e) => {
                irvin_core::IrvinError::internal_with_source("EngramDB background task join error", e)
            }
            EngramError::Internal(e) => {
                irvin_core::IrvinError::internal(format!("EngramDB internal error: {}", e))
            }
        }
    }
}

/// Convenience type alias for operations that may fail with an EngramError.
pub type Result<T> = std::result::Result<T, EngramError>;

#[cfg(test)]
mod coverage_tests {
    use super::*;
    use irvin_core::IrvinError;

    #[test]
    fn display_formats_database_error() {
        let err = EngramError::Database(rusqlite::Error::QueryReturnedNoRows);
        assert!(err.to_string().contains("Database error"));
    }

    #[test]
    fn display_formats_not_found_with_uuid() {
        let id = uuid::Uuid::new_v4();
        let err = EngramError::NotFound(id);
        let rendered = err.to_string();
        assert!(rendered.contains("Engram not found"));
        assert!(rendered.contains(&id.to_string()));
    }

    #[test]
    fn display_formats_invalid_embedding_dimension() {
        let err = EngramError::InvalidEmbeddingDimension { expected: 384, actual: 512 };
        let rendered = err.to_string();
        assert!(rendered.contains("384"));
        assert!(rendered.contains("512"));
    }

    #[test]
    fn conversion_maps_not_found_to_storage_category() {
        let err = EngramError::NotFound(uuid::Uuid::new_v4());
        let core_err: IrvinError = err.into();
        assert_eq!(core_err.category(), "storage");
    }

    #[test]
    fn conversion_maps_invalid_dimension_to_validation_category() {
        let err = EngramError::InvalidEmbeddingDimension { expected: 10, actual: 20 };
        let core_err: IrvinError = err.into();
        assert_eq!(core_err.category(), "validation");
        assert!(core_err.message().contains("10"));
        assert!(core_err.message().contains("20"));
    }

    #[test]
    fn conversion_maps_consolidation_to_internal_category() {
        let err = EngramError::Consolidation("cluster failed".to_string());
        let core_err: IrvinError = err.into();
        assert_eq!(core_err.category(), "internal");
        assert!(core_err.message().contains("cluster failed"));
    }

    #[test]
    fn conversion_maps_config_to_config_category() {
        let err = EngramError::Config("bad threshold".to_string());
        let core_err: IrvinError = err.into();
        assert_eq!(core_err.category(), "config");
    }
}
