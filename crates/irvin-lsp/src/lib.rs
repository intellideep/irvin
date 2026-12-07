//! LSP infrastructure providing connection pooling, caching, client management, and enrichment.
//!
//! This crate implements Language Server Protocol support as a standalone service consumed by
//! higher-level crates through trait abstractions defined in irvin-core. The architecture separates
//! concerns across specialized modules: connection pooling handles multiple language servers,
//! caching reduces latency through O(1) concurrent lookups, client management provides lifecycle
//! control with automatic restart capabilities, and enrichment augments code nodes with type
//! information, diagnostics, and semantic impact metrics.
//!
//! The crate operates independently of any specific language server implementation, supporting
//! multiple languages through the Language enum and providing a unified interface for IDE-like
//! features including symbol resolution, diagnostic retrieval, and workspace-wide semantic analysis.

pub mod cache;
pub mod client;
pub mod dependency_manager;
pub mod enricher;
pub mod hybrid;
pub mod pool;
pub mod reaper;
pub mod types;

pub use cache::LspCache;
pub use client::{LspClient, LspError};
pub use dependency_manager::{DependencyError, LspDependencyManager, LspLanguage};
pub use enricher::LspEnricher;
pub use hybrid::{HybridLocation, HybridResolver, ResolutionSource};
pub use pool::{Language, LspPool};
pub use reaper::LspReaper;
pub use types::{FileLspData, LspNodeData, SafeWorkspaceEdit, SymbolImpact};

/// Crate version of irvin-lsp.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod test_utils;
