//! Hybrid symbol resolver with cascading fallbacks.
//!
//! This module provides a hybrid symbol resolution strategy that attempts to resolve
//! symbols using multiple strategies in order of precision. The resolver first tries
//! the Language Server Protocol for exact resolution, then falls back to the code
//! graph for structural queries, and finally uses fuzzy name matching on the subgraph.
//!
//! The resolution strategy follows this cascade:
//!
//! LSP provides the highest precision using language server capabilities for exact
//! symbol resolution. Code Graph offers medium precision using tree-sitter parsed
//! dependency graphs. HybridSearch provides the lowest precision using fuzzy name
//! matching on the extracted subgraph.
//!
//! When a resolution attempt fails or times out, the resolver automatically falls
//! back to the next strategy in the cascade. This ensures robust symbol resolution
//! even when language servers are unavailable or unresponsive.

use crate::cache::LspCache;
use crate::pool::{Language, LspPool};
use irvin_graph::CodeGraph;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tracing::{debug, warn};

/// Result of a hybrid resolution operation.
#[derive(Debug, Clone)]
pub struct HybridLocation {
    /// Absolute file path.
    pub file_path: PathBuf,
    /// Line number (0-indexed).
    pub line: u32,
    /// Column number (0-indexed).
    pub column: u32,
    /// Symbol name at this location.
    pub symbol: Option<String>,
    /// Which resolver found this result.
    pub source: ResolutionSource,
}

/// Source of a resolution result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolutionSource {
    /// Resolved via LSP (highest precision).
    Lsp,
    /// Resolved via code graph (medium precision).
    CodeGraph,
    /// Resolved via hybrid search (lowest precision).
    HybridSearch,
    /// Resolution failed.
    NotFound,
}

impl std::fmt::Display for ResolutionSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Lsp => write!(f, "LSP"),
            Self::CodeGraph => write!(f, "CodeGraph"),
            Self::HybridSearch => write!(f, "HybridSearch"),
            Self::NotFound => write!(f, "NotFound"),
        }
    }
}

/// Hybrid symbol resolver with cascading fallbacks.
///
/// This resolver attempts to resolve symbols using multiple strategies in order
/// of precision. It first tries the Language Server Protocol for exact resolution,
/// then falls back to the code graph for structural queries, and finally uses
/// fuzzy name matching on the extracted subgraph.
///
/// The resolver is thread-safe and can be shared across multiple tasks. All
/// resolution operations are asynchronous and respect the configured timeout
/// for LSP queries.
#[derive(Debug)]
pub struct HybridResolver {
    /// LSP server pool.
    lsp_pool: Arc<LspPool>,
    /// LSP data cache.
    lsp_cache: Arc<LspCache>,
    /// Code graph for structural queries.
    code_graph: Arc<CodeGraph>,
    /// Timeout for LSP queries.
    timeout: Duration,
}

impl HybridResolver {
    /// Creates a new hybrid resolver using only LSP and Code Graph.
    ///
    /// The resolver will use a default timeout of 3 seconds for LSP queries.
    /// Use `with_timeout` to override this value.
    #[must_use]
    pub fn new(
        lsp_pool: Arc<LspPool>,
        lsp_cache: Arc<LspCache>,
        code_graph: Arc<CodeGraph>,
    ) -> Self {
        Self {
            lsp_pool,
            lsp_cache,
            code_graph,
            timeout: Duration::from_millis(3_000),
        }
    }

    /// Overrides the default timeout used in LSP queries.
    ///
    /// This method allows customization of the timeout duration for LSP
    /// operations. Shorter timeouts provide faster fallback to alternative
    /// resolution strategies, while longer timeouts allow more time for
    /// language servers to respond.
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Constructs a resolver taking the timeout from `LspSubsystemConfig`.
    ///
    /// This constructor reads the hybrid query timeout from the LSP subsystem
    /// configuration, providing a centralized way to configure timeout values
    /// across the application.
    #[must_use]
    pub fn from_config(
        lsp_pool: Arc<LspPool>,
        lsp_cache: Arc<LspCache>,
        code_graph: Arc<CodeGraph>,
        config: &irvin_config::LspSubsystemConfig,
    ) -> Self {
        Self {
            lsp_pool,
            lsp_cache,
            code_graph,
            timeout: config.hybrid_query_timeout(),
        }
    }

    /// Resolves the definition of a symbol.
    ///
    /// This method tries LSP first with the configured timeout, then falls back
    /// to the code graph if LSP fails or times out. The resolution cascade
    /// ensures robust symbol resolution even when language servers are
    /// unavailable.
    pub async fn resolve_definition(
        &self,
        symbol: &str,
        from_file: Option<&Path>,
    ) -> Option<HybridLocation> {
        let lsp_pool = &self.lsp_pool;
        let ext = from_file
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .unwrap_or("");

        if let Some(lang) = Language::from_extension(ext) {
            let lsp_result = tokio::time::timeout(
                self.timeout,
                self.resolve_via_lsp(symbol, from_file, lsp_pool, lang),
            )
            .await;

            match lsp_result {
                Ok(Some(location)) => {
                    debug!(
                        symbol = symbol,
                        source = "lsp",
                        "Definition resolved via LSP"
                    );
                    return Some(location);
                }
                Ok(None) => {
                    debug!(symbol = symbol, "LSP returned no definition");
                }
                Err(_) => {
                    warn!(
                        symbol = symbol,
                        timeout_ms = self.timeout.as_millis(),
                        "LSP definition query timed out, falling back to CodeGraph"
                    );
                }
            }
        }

        self.resolve_via_code_graph(symbol).await
    }

    /// Resolves all references to a symbol.
    ///
    /// This method attempts to find all locations where a symbol is referenced
    /// using the same cascading strategy as `resolve_definition`. It first
    /// tries LSP, then falls back to the code graph.
    pub async fn resolve_references(
        &self,
        symbol: &str,
        from_file: Option<&Path>,
    ) -> Vec<HybridLocation> {
        let lsp_pool = &self.lsp_pool;
        let ext = from_file
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .unwrap_or("");

        if let Some(lang) = Language::from_extension(ext) {
            let lsp_result = tokio::time::timeout(
                self.timeout,
                self.resolve_references_via_lsp(symbol, from_file, lsp_pool, lang),
            )
            .await;

            match lsp_result {
                Ok(references) if !references.is_empty() => {
                    debug!(
                        symbol = symbol,
                        count = references.len(),
                        source = "lsp",
                        "References resolved via LSP"
                    );
                    return references;
                }
                Ok(_) => {
                    debug!(symbol = symbol, "LSP returned no references");
                }
                Err(_) => {
                    warn!(
                        symbol = symbol,
                        timeout_ms = self.timeout.as_millis(),
                        "LSP references query timed out, falling back to CodeGraph"
                    );
                }
            }
        }

        self.resolve_references_via_code_graph(symbol).await
    }

    async fn resolve_via_code_graph(&self, symbol: &str) -> Option<HybridLocation> {
        let seeds = vec![symbol.to_string()];
        let subgraph = match self
            .code_graph
            .get_relevant_subgraph(&seeds, 1, false)
            .await
        {
            Ok(sg) => sg,
            Err(e) => {
                debug!("CodeGraph query failed for '{}': {}", symbol, e);
                return None;
            }
        };

        let symbol_upper = symbol.to_uppercase();
        for idx in subgraph.node_indices() {
            let node = &subgraph[idx];
            if node.name.to_uppercase() == symbol_upper
                && !matches!(node.entity_type, irvin_core::EntityType::File)
            {
                return Some(HybridLocation {
                    file_path: PathBuf::from(&node.file_path),
                    line: node.line_start as u32,
                    column: 0,
                    symbol: Some(node.name.clone()),
                    source: ResolutionSource::CodeGraph,
                });
            }
        }

        None
    }

    async fn resolve_references_via_code_graph(&self, symbol: &str) -> Vec<HybridLocation> {
        let seeds = vec![symbol.to_string()];
        let subgraph = match self
            .code_graph
            .get_relevant_subgraph(&seeds, 3, true)
            .await
        {
            Ok(sg) => sg,
            Err(e) => {
                debug!("CodeGraph query failed for '{}': {}", symbol, e);
                return Vec::new();
            }
        };

        let symbol_upper = symbol.to_uppercase();
        let mut locations = Vec::new();

        for idx in subgraph.node_indices() {
            let node = &subgraph[idx];
            if node.name.to_uppercase().contains(&symbol_upper)
                && !matches!(node.entity_type, irvin_core::EntityType::File)
            {
                locations.push(HybridLocation {
                    file_path: PathBuf::from(&node.file_path),
                    line: node.line_start as u32,
                    column: 0,
                    symbol: Some(node.name.clone()),
                    source: ResolutionSource::CodeGraph,
                });
            }
        }

        locations
    }

    async fn resolve_via_lsp(
        &self,
        symbol: &str,
        from_file: Option<&Path>,
        lsp_pool: &Arc<LspPool>,
        lang: Language,
    ) -> Option<HybridLocation> {
        let workspace_root = from_file
            .and_then(|p| p.parent())
            .unwrap_or_else(|| Path::new("."));

        let client = match lsp_pool.get_or_spawn(workspace_root, lang).await {
            Ok(c) => c,
            Err(e) => {
                debug!("Failed to get LSP client: {}", e);
                return None;
            }
        };

        if !client.is_initialized() {
            debug!("LSP client not initialized for {:?}", lang);
            return None;
        }

        let file_path = from_file?;
        let url = match lsp_types::Url::from_file_path(file_path) {
            Ok(u) => u,
            Err(_) => return None,
        };

        let symbols = self.lsp_cache.symbols(&url, &client).await;
        let symbols = match symbols {
            Ok(s) => s,
            Err(_) => return None,
        };

        let symbol_upper = symbol.to_uppercase();
        for sym in &symbols {
            if sym.name.to_uppercase() == symbol_upper {
                return Some(HybridLocation {
                    file_path: file_path.to_path_buf(),
                    line: sym.range.start.line,
                    column: sym.range.start.character,
                    symbol: Some(sym.name.clone()),
                    source: ResolutionSource::Lsp,
                });
            }
        }

        None
    }

    async fn resolve_references_via_lsp(
        &self,
        symbol: &str,
        from_file: Option<&Path>,
        lsp_pool: &Arc<LspPool>,
        lang: Language,
    ) -> Vec<HybridLocation> {
        let workspace_root = from_file
            .and_then(|p| p.parent())
            .unwrap_or_else(|| Path::new("."));

        let client = match lsp_pool.get_or_spawn(workspace_root, lang).await {
            Ok(c) => c,
            Err(e) => {
                debug!("Failed to get LSP client: {}", e);
                return Vec::new();
            }
        };

        if !client.is_initialized() {
            return Vec::new();
        }

        let file_path = match from_file {
            Some(p) => p,
            None => return Vec::new(),
        };

        let url = match lsp_types::Url::from_file_path(file_path) {
            Ok(u) => u,
            Err(_) => return Vec::new(),
        };

        let symbols = self.lsp_cache.symbols(&url, &client).await;
        let symbols = match symbols {
            Ok(s) => s,
            Err(_) => return Vec::new(),
        };

        let symbol_upper = symbol.to_uppercase();
        let mut locations = Vec::new();

        for sym in &symbols {
            if sym.name.to_uppercase().contains(&symbol_upper) {
                locations.push(HybridLocation {
                    file_path: file_path.to_path_buf(),
                    line: sym.range.start.line,
                    column: sym.range.start.character,
                    symbol: Some(sym.name.clone()),
                    source: ResolutionSource::Lsp,
                });
            }
        }

        locations
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_storage::MemoryBackend;
    use irvin_core::traits::StorageBackend;

    #[test]
    fn resolution_source_display_formats_correctly() {
        assert_eq!(ResolutionSource::Lsp.to_string(), "LSP");
        assert_eq!(ResolutionSource::CodeGraph.to_string(), "CodeGraph");
        assert_eq!(ResolutionSource::HybridSearch.to_string(), "HybridSearch");
        assert_eq!(ResolutionSource::NotFound.to_string(), "NotFound");
    }

    #[test]
    fn hybrid_location_stores_all_fields() {
        let loc = HybridLocation {
            file_path: PathBuf::from("/test/file.rs"),
            line: 10,
            column: 5,
            symbol: Some("my_func".to_string()),
            source: ResolutionSource::Lsp,
        };
        assert_eq!(loc.file_path, PathBuf::from("/test/file.rs"));
        assert_eq!(loc.line, 10);
        assert_eq!(loc.column, 5);
        assert_eq!(loc.symbol, Some("my_func".to_string()));
        assert_eq!(loc.source, ResolutionSource::Lsp);
    }

    #[tokio::test]
    async fn new_creates_resolver_with_default_timeout() {
        let storage: Arc<dyn StorageBackend> = Arc::new(MemoryBackend::new("test"));
        let code_graph = Arc::new(
            CodeGraph::new(storage, PathBuf::from("/workspace"), "test")
                .await
                .unwrap()
        );
        let resolver = HybridResolver::new(
            Arc::new(LspPool::new()),
            Arc::new(LspCache::new()),
            code_graph,
        );

        assert_eq!(resolver.timeout, Duration::from_millis(3_000));
    }

    #[tokio::test]
    async fn with_timeout_overrides_default() {
        let storage: Arc<dyn StorageBackend> = Arc::new(MemoryBackend::new("test"));
        let code_graph = Arc::new(
            CodeGraph::new(storage, PathBuf::from("/workspace"), "test")
                .await
                .unwrap()
        );
        let custom_timeout = Duration::from_secs(10);
        let resolver = HybridResolver::new(
            Arc::new(LspPool::new()),
            Arc::new(LspCache::new()),
            code_graph,
        )
        .with_timeout(custom_timeout);

        assert_eq!(resolver.timeout, custom_timeout);
    }

    #[tokio::test]
    async fn from_config_uses_config_timeout() {
        let storage: Arc<dyn StorageBackend> = Arc::new(MemoryBackend::new("test"));
        let code_graph = Arc::new(
            CodeGraph::new(storage, PathBuf::from("/workspace"), "test")
                .await
                .unwrap()
        );
        let config = irvin_config::LspSubsystemConfig {
            hybrid_query_timeout_ms: 5000,
            ..Default::default()
        };
        let resolver = HybridResolver::from_config(
            Arc::new(LspPool::new()),
            Arc::new(LspCache::new()),
            code_graph,
            &config,
        );

        assert_eq!(resolver.timeout, Duration::from_millis(5000));
    }

    #[tokio::test]
    async fn resolve_definition_returns_none_for_unknown_symbol() {
        let storage: Arc<dyn StorageBackend> = Arc::new(MemoryBackend::new("test"));
        let code_graph = Arc::new(
            CodeGraph::new(storage, PathBuf::from("/workspace"), "test")
                .await
                .unwrap()
        );
        let resolver = HybridResolver::new(
            Arc::new(LspPool::new()),
            Arc::new(LspCache::new()),
            code_graph,
        );

        let result = resolver.resolve_definition("nonexistent_symbol", None).await;
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn resolve_references_returns_empty_for_unknown_symbol() {
        let storage: Arc<dyn StorageBackend> = Arc::new(MemoryBackend::new("test"));
        let code_graph = Arc::new(
            CodeGraph::new(storage, PathBuf::from("/workspace"), "test")
                .await
                .unwrap()
        );
        let resolver = HybridResolver::new(
            Arc::new(LspPool::new()),
            Arc::new(LspCache::new()),
            code_graph,
        );

        let result = resolver.resolve_references("nonexistent_symbol", None).await;
        assert!(result.is_empty());
    }

    #[test]
    fn language_detection_works_for_common_extensions() {
        assert_eq!(
            Language::from_extension("rs"),
            Some(Language::Rust)
        );
        assert_eq!(
            Language::from_extension("py"),
            Some(Language::Python)
        );
        assert_eq!(
            Language::from_extension("ts"),
            Some(Language::TypeScript)
        );
        assert_eq!(
            Language::from_extension("js"),
            Some(Language::JavaScript)
        );
        assert_eq!(
            Language::from_extension("go"),
            Some(Language::Go)
        );
        assert_eq!(
            Language::from_extension("java"),
            Some(Language::Java)
        );
        assert_eq!(Language::from_extension("txt"), None);
        assert_eq!(Language::from_extension(""), None);
    }
}

#[cfg(test)]
mod production_tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::Duration;

    #[test]
    fn prod_resolution_source_display() {
        assert_eq!(format!("{}", ResolutionSource::Lsp), "LSP");
        assert_eq!(format!("{}", ResolutionSource::CodeGraph), "CodeGraph");
        assert_eq!(format!("{}", ResolutionSource::HybridSearch), "HybridSearch");
        assert_eq!(format!("{}", ResolutionSource::NotFound), "NotFound");
    }

    #[test]
    fn prod_resolution_source_equality() {
        assert_eq!(ResolutionSource::Lsp, ResolutionSource::Lsp);
        assert_ne!(ResolutionSource::Lsp, ResolutionSource::CodeGraph);
    }

    #[test]
    fn prod_resolution_source_clone() {
        let src = ResolutionSource::HybridSearch;
        let cloned = src;
        assert_eq!(src, cloned);
    }

    #[test]
    fn prod_hybrid_location_clone() {
        let loc = HybridLocation {
            file_path: PathBuf::from("/tmp/x.rs"),
            line: 10,
            column: 5,
            symbol: Some("foo".into()),
            source: ResolutionSource::Lsp,
        };
        let cloned = loc.clone();
        assert_eq!(cloned.line, 10);
        assert_eq!(cloned.column, 5);
        assert_eq!(cloned.symbol.as_deref(), Some("foo"));
        assert_eq!(cloned.source, ResolutionSource::Lsp);
        assert_eq!(cloned.file_path, PathBuf::from("/tmp/x.rs"));
    }

    #[test]
    fn prod_hybrid_location_debug_format() {
        let loc = HybridLocation {
            file_path: PathBuf::from("/tmp/x.rs"),
            line: 1,
            column: 0,
            symbol: None,
            source: ResolutionSource::NotFound,
        };
        let dbg = format!("{:?}", loc);
        assert!(dbg.contains("HybridLocation"));
        assert!(dbg.contains("NotFound"));
    }

    #[test]
    fn prod_hybrid_location_with_none_symbol() {
        let loc = HybridLocation {
            file_path: PathBuf::from("/a.rs"),
            line: 0,
            column: 0,
            symbol: None,
            source: ResolutionSource::CodeGraph,
        };
        assert!(loc.symbol.is_none());
    }

    #[test]
    fn prod_timeout_duration_semantics() {
        let t1 = Duration::from_millis(3_000);
        let t2 = Duration::from_secs(3);
        assert_eq!(t1, t2);

        let short = Duration::from_millis(50);
        assert!(short < t1);
    }

    #[test]
    fn prod_timeout_zero_is_valid() {
        let zero = Duration::from_millis(0);
        assert!(zero.is_zero());
    }

    #[test]
    fn prod_timeout_saturating_arithmetic() {
        let base = Duration::from_millis(100);
        let doubled = base.checked_mul(2).unwrap();
        assert_eq!(doubled.as_millis(), 200);
        let small = Duration::from_millis(50);
        let big = Duration::from_millis(100);
        assert_eq!(small.saturating_sub(big), Duration::ZERO);
    }
}
