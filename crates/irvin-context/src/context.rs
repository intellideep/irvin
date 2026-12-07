//! Code context management for prompts and navigation.
//!
//! This module sits between the code graph and the prompt builder. It
//! provides two capabilities that the rest of the engine uses. The
//! first is a navigation state machine that tracks where the user is
//! and lets the caller move backward through history. The second is a
//! context loader that reads a file from disk, queries the code graph
//! for its surrounding structure, and returns both the file content and
//! a set of formatted message blocks that can be injected into an LLM
//! prompt as constraints.
//!
//! When the `lsp` feature is enabled the manager can be constructed
//! with a language server pool and cache. In that configuration the
//! symbol lookup methods go through a hybrid resolver that consults the
//! language server first, using the currently navigated file as the
//! query context, and falls back to the code graph when the language
//! server cannot answer. Without the feature the same methods fall back
//! to the code graph directly, which is the historical behavior.
//!
//! The formatted blocks returned by the loader are marked as
//! `BlockType::Constraint` and `is_ledger = true` so the compression
//! pipeline preserves them verbatim. Structural context that survives
//! compression is the property the compressor relies on to keep
//! signatures and dependencies visible to the model even when the
//! narrative portion of the prompt is reduced.

use anyhow::{Context as AnyhowContext, Result};
use irvin_core::{BlockType, CodeNode, MessageBlock, RelationType};
use irvin_graph::CodeGraph;
use petgraph::graph::DiGraph;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::RwLock;
use tracing::{debug, info, warn};

#[cfg(feature = "lsp")]
use irvin_lsp::hybrid::HybridResolver;
#[cfg(feature = "lsp")]
use irvin_lsp::{LspCache, LspPool};

/// Default number of entries kept in the navigation history. Older
/// entries are dropped when a new one is pushed and the deque is already
/// at capacity.
const DEFAULT_MAX_HISTORY_SIZE: usize = 50;

/// Default timeout applied to subgraph formatting when the manager is
/// constructed without an explicit configuration.
const DEFAULT_LSP_TIMEOUT_MS: u64 = 3_000;

/// Fetches the structural dependencies reachable from the supplied
/// seeds and formats them as message blocks suitable for injection into
/// an LLM prompt.
///
/// The blocks are marked as `BlockType::Constraint` and `is_ledger` so
/// the compressor treats them as part of the ledger and preserves them
/// unchanged. An empty seed list returns an empty block list without
/// querying the code graph.
pub async fn gather_structural_context(
    code_graph: &Arc<CodeGraph>,
    seeds: &[String],
    max_depth: usize,
) -> Result<Vec<MessageBlock>> {
    if seeds.is_empty() {
        return Ok(Vec::new());
    }

    let subgraph = code_graph
        .get_relevant_subgraph(seeds, max_depth, true)
        .await?;

    let (blocks, _node_map) = code_graph
        .format_subgraph_for_compressor(&subgraph, true)
        .await?;

    let constrained_blocks = blocks
        .into_iter()
        .map(|mut b| {
            b.block_type = BlockType::Constraint;
            b.is_ledger = true;
            b
        })
        .collect();

    Ok(constrained_blocks)
}

/// A line and column pair inside a file. Both values are zero-indexed
/// to match the convention used by the language server protocol and by
/// the code graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Position {
    /// Zero-indexed line number.
    pub line: usize,
    /// Zero-indexed column number.
    pub column: usize,
}

impl Position {
    /// Creates a position from a line and a column.
    #[must_use]
    pub fn new(line: usize, column: usize) -> Self {
        Self { line, column }
    }
}

/// A location in the codebase, optionally with a position and a symbol
/// name attached.
#[derive(Debug, Clone)]
pub struct ContextLocation {
    /// Path to the file that the location refers to.
    pub file_path: PathBuf,
    /// Position inside the file, when known.
    pub position: Option<Position>,
    /// Symbol name at this location, when known.
    pub symbol: Option<String>,
}

impl ContextLocation {
    /// Creates a location that refers to a file without naming a
    /// position or a symbol inside it.
    #[must_use]
    pub fn new(file_path: PathBuf) -> Self {
        Self {
            file_path,
            position: None,
            symbol: None,
        }
    }

    /// Attaches a position to the location and returns it.
    #[must_use]
    pub fn with_position(mut self, position: Position) -> Self {
        self.position = Some(position);
        self
    }

    /// Attaches a symbol name to the location and returns it.
    #[must_use]
    pub fn with_symbol(mut self, symbol: String) -> Self {
        self.symbol = Some(symbol);
        self
    }
}

/// A file together with the structural context that surrounds it.
#[derive(Debug, Clone)]
pub struct EnrichedContext {
    /// Path to the file that was loaded.
    pub file_path: PathBuf,
    /// Raw text of the file as read from disk.
    pub content: String,
    /// Subgraph of nodes and relations relevant to the file.
    pub subgraph: DiGraph<CodeNode, RelationType>,
    /// Message blocks formatted for LLM consumption.
    pub formatted_blocks: Vec<MessageBlock>,
    /// Map from node identifier to the string content of that node.
    pub node_content_map: HashMap<String, String>,
}

/// Tracks the current location and the navigation history of a session.
///
/// The manager is safe to share across tasks. The two pieces of mutable
/// state, the current location and the history deque, are guarded by
/// independent asynchronous locks and no method holds both locks at the
/// same time, which prevents the lock order inversion that a naive
/// implementation would introduce.
#[derive(Debug)]
pub struct ContextManager {
    current_location: Arc<RwLock<Option<ContextLocation>>>,
    navigation_history: Arc<RwLock<VecDeque<ContextLocation>>>,
    max_history_size: usize,
    code_graph: Arc<CodeGraph>,
    lsp_timeout: Duration,
    /// Optional hybrid resolver that combines LSP results with the
    /// code graph. Present only when the manager was constructed with
    /// one of the LSP-enabled constructors.
    #[cfg(feature = "lsp")]
    resolver: Option<Arc<HybridResolver>>,
}

impl ContextManager {
    /// Creates a manager with the default history size and the default
    /// LSP timeout, without a hybrid resolver. Symbol lookups go
    /// directly to the code graph.
    #[must_use]
    pub fn new(code_graph: Arc<CodeGraph>) -> Self {
        Self {
            current_location: Arc::new(RwLock::new(None)),
            navigation_history: Arc::new(RwLock::new(VecDeque::new())),
            max_history_size: DEFAULT_MAX_HISTORY_SIZE,
            code_graph,
            lsp_timeout: Duration::from_millis(DEFAULT_LSP_TIMEOUT_MS),
            #[cfg(feature = "lsp")]
            resolver: None,
        }
    }

    /// Creates a manager that reads its timeout from the LSP subsystem
    /// configuration. No hybrid resolver is installed.
    #[must_use]
    pub fn with_config(
        code_graph: Arc<CodeGraph>,
        config: &irvin_config::LspSubsystemConfig,
    ) -> Self {
        Self {
            current_location: Arc::new(RwLock::new(None)),
            navigation_history: Arc::new(RwLock::new(VecDeque::new())),
            max_history_size: DEFAULT_MAX_HISTORY_SIZE,
            code_graph,
            lsp_timeout: config.context_lsp_timeout(),
            #[cfg(feature = "lsp")]
            resolver: None,
        }
    }

    /// Creates a manager that resolves symbol lookups through a hybrid
    /// resolver built from the supplied LSP pool and cache. The
    /// resolver consults the language server first, using the currently
    /// navigated file as the query context, and falls back to the code
    /// graph when the language server cannot answer.
    #[cfg(feature = "lsp")]
    #[must_use]
    pub fn with_lsp(
        code_graph: Arc<CodeGraph>,
        lsp_pool: Arc<LspPool>,
        lsp_cache: Arc<LspCache>,
    ) -> Self {
        let resolver = Arc::new(HybridResolver::new(
            lsp_pool,
            lsp_cache,
            Arc::clone(&code_graph),
        ));
        Self {
            current_location: Arc::new(RwLock::new(None)),
            navigation_history: Arc::new(RwLock::new(VecDeque::new())),
            max_history_size: DEFAULT_MAX_HISTORY_SIZE,
            code_graph,
            lsp_timeout: Duration::from_millis(DEFAULT_LSP_TIMEOUT_MS),
            resolver: Some(resolver),
        }
    }

    /// Creates a manager that resolves symbol lookups through a hybrid
    /// resolver and reads its timeout from the LSP subsystem
    /// configuration. This is the constructor the engine uses when both
    /// the LSP pool and the subsystem configuration are available.
    #[cfg(feature = "lsp")]
    #[must_use]
    pub fn with_lsp_and_config(
        code_graph: Arc<CodeGraph>,
        lsp_pool: Arc<LspPool>,
        lsp_cache: Arc<LspCache>,
        config: &irvin_config::LspSubsystemConfig,
    ) -> Self {
        let resolver = Arc::new(HybridResolver::from_config(
            lsp_pool,
            lsp_cache,
            Arc::clone(&code_graph),
            config,
        ));
        Self {
            current_location: Arc::new(RwLock::new(None)),
            navigation_history: Arc::new(RwLock::new(VecDeque::new())),
            max_history_size: DEFAULT_MAX_HISTORY_SIZE,
            code_graph,
            lsp_timeout: config.context_lsp_timeout(),
            resolver: Some(resolver),
        }
    }

    /// Returns the current location, if one has been set.
    #[must_use]
    pub async fn current_location(&self) -> Option<ContextLocation> {
        self.current_location.read().await.clone()
    }

    /// Sets a new current location. The previous location, when one was
    /// already set, is pushed onto the navigation history. If the
    /// history is at capacity the oldest entry is dropped to make room.
    ///
    /// The method does not hold both locks at the same time. The
    /// previous location is taken out under a short write lock on the
    /// current location, the write lock is dropped, and only then is
    /// the history lock acquired. That ordering is what prevents a
    /// deadlock when a concurrent `go_back` call is acquiring the same
    /// two locks in the opposite order.
    pub async fn navigate_to(&self, location: ContextLocation) -> Result<()> {
        info!("Navigating to: {:?}", location.file_path);

        let previous = {
            let mut current = self.current_location.write().await;
            current.replace(location)
        };

        if let Some(old_location) = previous {
            let mut history = self.navigation_history.write().await;
            history.push_back(old_location);
            while history.len() > self.max_history_size {
                history.pop_front();
            }
            debug!(
                "Navigation history size: {}, max: {}",
                history.len(),
                self.max_history_size
            );
        }

        Ok(())
    }

    /// Pops the most recent entry from the navigation history and makes
    /// it the current location. Returns `None` when the history is
    /// empty, in which case the current location is left untouched.
    ///
    /// The method follows the same single-lock-at-a-time discipline as
    /// `navigate_to`.
    pub async fn go_back(&self) -> Result<Option<ContextLocation>> {
        let previous = {
            let mut history = self.navigation_history.write().await;
            history.pop_back()
        };

        match previous {
            Some(previous_location) => {
                info!("Going back to: {:?}", previous_location.file_path);
                *self.current_location.write().await = Some(previous_location.clone());
                Ok(Some(previous_location))
            }
            None => {
                warn!("No previous location in history");
                Ok(None)
            }
        }
    }

    /// Reads the file at the given path, queries the code graph for the
    /// subgraph that surrounds it, and returns the file content together
    /// with the formatted structural blocks.
    ///
    /// The file read and the code graph query run concurrently because
    /// the query depends only on the file path, not on the file content.
    /// The overall latency is bounded by the slower of the two
    /// operations rather than by their sum.
    pub async fn load_file_with_context(&self, file_path: &Path) -> Result<EnrichedContext> {
        info!("Loading file with context: {:?}", file_path);

        let (content_result, subgraph) = tokio::join!(
            tokio::fs::read_to_string(file_path),
            self.compute_subgraph_for_file(file_path),
        );

        let content = content_result
            .with_context(|| format!("Failed to read file: {:?}", file_path))?;

        let (formatted_blocks, node_content_map) = if subgraph.node_count() > 0 {
            let format_result = tokio::time::timeout(
                self.lsp_timeout,
                self.code_graph
                    .format_subgraph_for_compressor(&subgraph, true),
            )
            .await;

            match format_result {
                Ok(Ok(result)) => result,
                Ok(Err(e)) => {
                    warn!("Failed to format subgraph: {}", e);
                    (Vec::new(), HashMap::new())
                }
                Err(_) => {
                    warn!(
                        "Subgraph formatting timed out after {}ms for {:?}",
                        self.lsp_timeout.as_millis(),
                        file_path
                    );
                    (Vec::new(), HashMap::new())
                }
            }
        } else {
            (Vec::new(), HashMap::new())
        };

        debug!(
            "Loaded file with {} graph blocks, {} nodes in subgraph",
            formatted_blocks.len(),
            subgraph.node_count()
        );

        Ok(EnrichedContext {
            file_path: file_path.to_path_buf(),
            content,
            subgraph,
            formatted_blocks,
            node_content_map,
        })
    }

    /// Builds the structural subgraph rooted at the given file.
    ///
    /// The parser indexes file nodes under the id `file:<absolute-path>`
    /// and symbol nodes under their declared name, so the natural seed
    /// for a file is its file node id. When the file node is absent,
    /// which happens when the caller loads a file that has not been
    /// indexed yet, the method gathers every node whose `file_path`
    /// matches and expands from there. If neither lookup finds anything
    /// the method returns an empty subgraph rather than an error,
    /// because a missing subgraph degrades the prompt but does not
    /// prevent the file from being read and edited.
    async fn compute_subgraph_for_file(
        &self,
        file_path: &Path,
    ) -> DiGraph<CodeNode, RelationType> {
        let path_str = file_path.display().to_string();
        let file_id = format!("file:{}", path_str);

        if let Ok(sg) = self
            .code_graph
            .get_relevant_subgraph_by_ids(std::slice::from_ref(&file_id), 2, true)
            .await
        {
            if sg.node_count() > 0 {
                return sg;
            }
        }

        let matching_ids: Vec<String> = self
            .code_graph
            .get_all_nodes()
            .into_iter()
            .filter(|node| node.file_path == path_str)
            .map(|node| node.id)
            .collect();

        if matching_ids.is_empty() {
            return DiGraph::new();
        }

        match self
            .code_graph
            .get_relevant_subgraph_by_ids(&matching_ids, 2, true)
            .await
        {
            Ok(sg) => sg,
            Err(e) => {
                warn!(
                    path = %path_str,
                    error = %e,
                    "code graph query failed during context load, continuing without structural context"
                );
                DiGraph::new()
            }
        }
    }

    /// Finds the definition of a symbol.
    ///
    /// When the manager was built with a hybrid resolver, the lookup
    /// goes through the resolver, which consults the language server
    /// first using the currently navigated file as the query context
    /// and falls back to the code graph when the language server cannot
    /// answer. Without a resolver, or when the resolver returns
    /// nothing, the lookup queries the code graph directly with a
    /// depth-one subgraph centered on the symbol name and returns the
    /// first node whose name matches case-insensitively.
    pub async fn find_definition(&self, symbol: &str) -> Result<Option<ContextLocation>> {
        info!("Finding definition for symbol: {}", symbol);

        #[cfg(feature = "lsp")]
        if let Some(ref resolver) = self.resolver {
            let from_file = self
                .current_location()
                .await
                .map(|loc| loc.file_path);
            if let Some(found) = resolver.resolve_definition(symbol, from_file.as_deref()).await {
                return Ok(Some(ContextLocation {
                    file_path: found.file_path,
                    position: Some(Position::new(found.line as usize, found.column as usize)),
                    symbol: found.symbol,
                }));
            }
            // The resolver already tried both the language server and
            // the code graph. A None result means neither found the
            // symbol, so the direct code graph lookup below is not
            // attempted again.
            warn!("Symbol not found via hybrid resolver: {}", symbol);
            return Ok(None);
        }

        let seeds = vec![symbol.to_string()];
        let subgraph = self
            .code_graph
            .get_relevant_subgraph(&seeds, 1, false)
            .await?;

        let symbol_upper = symbol.to_uppercase();
        for idx in subgraph.node_indices() {
            let node = &subgraph[idx];
            if node.name.to_uppercase() == symbol_upper {
                let location = ContextLocation::new(PathBuf::from(&node.file_path))
                    .with_position(Position::new(node.line_start, 0))
                    .with_symbol(symbol.to_string());
                debug!(
                    "Found definition of '{}' in {} at line {}",
                    symbol, node.file_path, node.line_start
                );
                return Ok(Some(location));
            }
        }

        warn!("Symbol not found in code graph: {}", symbol);
        Ok(None)
    }

    /// Finds every node in the code graph whose name contains the given
    /// symbol as a substring.
    ///
    /// When the manager was built with a hybrid resolver, the resolver
    /// is consulted first using the current location as context. When
    /// the resolver returns nothing, or when no resolver is installed,
    /// the lookup falls back to a flat scan across every node. The flat
    /// scan is the reliable path because the resolver and the seed-based
    /// subgraph query both require an exact name match on the seed, and
    /// a substring query such as `user` would find nothing if the only
    /// matching node is named `fetch_user_profile`. The match is
    /// case-insensitive.
    pub async fn find_references(&self, symbol: &str) -> Result<Vec<ContextLocation>> {
        info!("Finding references for symbol: {}", symbol);

        #[cfg(feature = "lsp")]
        if let Some(ref resolver) = self.resolver {
            let from_file = self.current_location().await.map(|loc| loc.file_path);
            let resolved = resolver
                .resolve_references(symbol, from_file.as_deref())
                .await;
            if !resolved.is_empty() {
                return Ok(resolved
                    .into_iter()
                    .map(|found| ContextLocation {
                        file_path: found.file_path,
                        position: Some(Position::new(found.line as usize, found.column as usize)),
                        symbol: found.symbol,
                    })
                    .collect());
            }
        }

        let symbol_upper = symbol.to_uppercase();
        let locations: Vec<ContextLocation> = self
            .code_graph
            .get_all_nodes()
            .into_iter()
            .filter(|node| node.name.to_uppercase().contains(&symbol_upper))
            .map(|node| {
                ContextLocation::new(PathBuf::from(&node.file_path))
                    .with_position(Position::new(node.line_start, 0))
                    .with_symbol(node.name.clone())
            })
            .collect();

        debug!(
            "Found {} references for symbol: {}",
            locations.len(),
            symbol
        );
        Ok(locations)
    }

    /// Returns a snapshot of the navigation history in the order the
    /// locations were visited, oldest first.
    #[must_use]
    pub async fn get_history(&self) -> Vec<ContextLocation> {
        self.navigation_history
            .read()
            .await
            .iter()
            .cloned()
            .collect()
    }

    /// Clears the navigation history. The current location is not
    /// affected, only the stack of previous locations.
    pub async fn clear_history(&self) {
        self.navigation_history.write().await.clear();
        info!("Navigation history cleared");
    }

    /// Returns a reference to the underlying code graph.
    #[must_use]
    pub fn code_graph(&self) -> &Arc<CodeGraph> {
        &self.code_graph
    }

    /// Reports whether the manager was built with a hybrid resolver.
    /// Useful for diagnostics and for callers that want to branch on
    /// whether LSP-backed resolution is available.
    #[cfg(feature = "lsp")]
    #[must_use]
    pub fn has_hybrid_resolver(&self) -> bool {
        self.resolver.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_core::traits::StorageBackend;
    use irvin_storage::MemoryBackend;
    use std::sync::Arc as StdArc;
    use tempfile::TempDir;

    async fn manager_for(workspace: &Path) -> ContextManager {
        let storage: StdArc<dyn StorageBackend> =
            StdArc::new(MemoryBackend::new("irvin-context-test"));
        let graph = StdArc::new(
            CodeGraph::new(storage, workspace.to_path_buf(), "irvin-context-test")
                .await
                .expect("CodeGraph construction must succeed"),
        );
        ContextManager::new(graph)
    }

    async fn write_and_index(
        manager: &ContextManager,
        workspace: &Path,
        name: &str,
        source: &str,
    ) -> PathBuf {
        let path = workspace.join(name);
        tokio::fs::write(&path, source)
            .await
            .expect("writing the fixture file must succeed");
        manager
            .code_graph()
            .index_file(&path)
            .await
            .expect("indexing the fixture file must succeed");
        path
    }

    fn location(path: &str) -> ContextLocation {
        ContextLocation::new(PathBuf::from(path))
    }

    #[test]
    fn position_stores_line_and_column_verbatim() {
        let pos = Position::new(10, 5);
        assert_eq!(pos.line, 10);
        assert_eq!(pos.column, 5);
    }

    #[test]
    fn location_builder_fills_the_optional_fields() {
        let loc = ContextLocation::new(PathBuf::from("/test/file.rs"))
            .with_position(Position::new(10, 5))
            .with_symbol("test_function".to_string());

        assert_eq!(loc.file_path, PathBuf::from("/test/file.rs"));
        assert_eq!(loc.position.unwrap().line, 10);
        assert_eq!(loc.symbol.unwrap(), "test_function");
    }

    #[test]
    fn location_starts_with_no_position_and_no_symbol() {
        let loc = ContextLocation::new(PathBuf::from("/test/file.rs"));
        assert!(loc.position.is_none());
        assert!(loc.symbol.is_none());
    }

    #[tokio::test]
    async fn current_location_is_none_before_any_navigation() {
        let temp = TempDir::new().unwrap();
        let manager = manager_for(temp.path()).await;
        assert!(manager.current_location().await.is_none());
    }

    #[tokio::test]
    async fn first_navigation_sets_current_without_pushing_history() {
        let temp = TempDir::new().unwrap();
        let manager = manager_for(temp.path()).await;

        manager.navigate_to(location("a.rs")).await.unwrap();

        assert_eq!(
            manager.current_location().await.unwrap().file_path,
            PathBuf::from("a.rs")
        );
        assert!(manager.get_history().await.is_empty());
    }

    #[tokio::test]
    async fn second_navigation_pushes_the_previous_location() {
        let temp = TempDir::new().unwrap();
        let manager = manager_for(temp.path()).await;

        manager.navigate_to(location("a.rs")).await.unwrap();
        manager.navigate_to(location("b.rs")).await.unwrap();

        let history = manager.get_history().await;
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].file_path, PathBuf::from("a.rs"));
        assert_eq!(
            manager.current_location().await.unwrap().file_path,
            PathBuf::from("b.rs")
        );
    }

    #[tokio::test]
    async fn go_back_returns_none_when_history_is_empty() {
        let temp = TempDir::new().unwrap();
        let manager = manager_for(temp.path()).await;

        assert!(manager.go_back().await.unwrap().is_none());

        manager.navigate_to(location("a.rs")).await.unwrap();
        assert!(manager.go_back().await.unwrap().is_none());
    }

    #[tokio::test]
    async fn go_back_restores_the_previous_location() {
        let temp = TempDir::new().unwrap();
        let manager = manager_for(temp.path()).await;

        manager.navigate_to(location("a.rs")).await.unwrap();
        manager.navigate_to(location("b.rs")).await.unwrap();
        manager.navigate_to(location("c.rs")).await.unwrap();

        let back = manager.go_back().await.unwrap().unwrap();
        assert_eq!(back.file_path, PathBuf::from("b.rs"));
        assert_eq!(
            manager.current_location().await.unwrap().file_path,
            PathBuf::from("b.rs")
        );

        let back_again = manager.go_back().await.unwrap().unwrap();
        assert_eq!(back_again.file_path, PathBuf::from("a.rs"));
        assert_eq!(
            manager.current_location().await.unwrap().file_path,
            PathBuf::from("a.rs")
        );
    }

    #[tokio::test]
    async fn history_respects_the_configured_capacity() {
        let temp = TempDir::new().unwrap();
        let manager = manager_for(temp.path()).await;

        let total = DEFAULT_MAX_HISTORY_SIZE + 10;
        for i in 0..total {
            manager
                .navigate_to(location(&format!("file_{i}.rs")))
                .await
                .unwrap();
        }

        let history = manager.get_history().await;
        assert_eq!(history.len(), DEFAULT_MAX_HISTORY_SIZE);
        assert!(
            !history
                .iter()
                .any(|l| l.file_path == PathBuf::from("file_0.rs")),
            "the oldest location must have been evicted"
        );
        let expected_second_to_last = format!("file_{}.rs", total - 2);
        assert!(
            history
                .iter()
                .any(|l| l.file_path == PathBuf::from(&expected_second_to_last)),
            "the second-to-last location must still be in the history"
        );
    }

    #[tokio::test]
    async fn clear_history_empties_the_stack_but_keeps_the_current_location() {
        let temp = TempDir::new().unwrap();
        let manager = manager_for(temp.path()).await;

        manager.navigate_to(location("a.rs")).await.unwrap();
        manager.navigate_to(location("b.rs")).await.unwrap();
        manager.navigate_to(location("c.rs")).await.unwrap();

        manager.clear_history().await;

        assert!(manager.get_history().await.is_empty());
        assert_eq!(
            manager.current_location().await.unwrap().file_path,
            PathBuf::from("c.rs")
        );
        assert!(manager.go_back().await.unwrap().is_none());
    }

    /// Regression test for the lock order inversion that existed before
    /// the fix. Two tasks drive `navigate_to` and `go_back`
    /// concurrently. If either method held both locks at the same time
    /// the run would deadlock and the timeout below would fire. The
    /// test asserts that the whole loop completes within a fixed budget.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn concurrent_navigation_does_not_deadlock() {
        let temp = TempDir::new().unwrap();
        let manager = StdArc::new(manager_for(temp.path()).await);

        let forward = {
            let manager = StdArc::clone(&manager);
            tokio::spawn(async move {
                for i in 0..500 {
                    manager
                        .navigate_to(location(&format!("fwd_{i}.rs")))
                        .await
                        .unwrap();
                }
            })
        };

        let backward = {
            let manager = StdArc::clone(&manager);
            tokio::spawn(async move {
                for _ in 0..500 {
                    manager.go_back().await.unwrap();
                }
            })
        };

        let completed = tokio::time::timeout(
            Duration::from_secs(10),
            async {
                forward.await.unwrap();
                backward.await.unwrap();
            },
        )
        .await;

        assert!(
            completed.is_ok(),
            "concurrent navigation deadlocked; the lock order fix regressed"
        );
    }

    #[tokio::test]
    async fn load_file_returns_the_content_of_the_file() {
        let temp = TempDir::new().unwrap();
        let manager = manager_for(temp.path()).await;
        let path =
            write_and_index(&manager, temp.path(), "single.rs", "fn single() {}\n").await;

        let enriched = manager.load_file_with_context(&path).await.unwrap();

        assert_eq!(enriched.file_path, path);
        assert_eq!(enriched.content, "fn single() {}\n");
    }

    #[tokio::test]
    async fn load_file_returns_an_error_for_a_missing_file() {
        let temp = TempDir::new().unwrap();
        let manager = manager_for(temp.path()).await;
        let missing = temp.path().join("does_not_exist.rs");

        let result = manager.load_file_with_context(&missing).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn load_file_records_the_subgraph_when_the_seed_is_indexed() {
        let temp = TempDir::new().unwrap();
        let manager = manager_for(temp.path()).await;
        let path = write_and_index(
            &manager,
            temp.path(),
            "with_context.rs",
            "fn alpha() {}\nfn beta() {}\n",
        )
        .await;

        let enriched = manager.load_file_with_context(&path).await.unwrap();
        assert!(enriched.subgraph.node_count() >= 1);
    }

    #[tokio::test]
    async fn load_file_on_a_dotfile_still_returns_the_content() {
        let temp = TempDir::new().unwrap();
        let manager = manager_for(temp.path()).await;
        let path = temp.path().join(".hidden");
        tokio::fs::write(&path, "content\n").await.unwrap();

        let enriched = manager.load_file_with_context(&path).await.unwrap();
        assert_eq!(enriched.content, "content\n");
    }

    #[tokio::test]
    async fn find_definition_returns_none_for_an_unknown_symbol() {
        let temp = TempDir::new().unwrap();
        let manager = manager_for(temp.path()).await;

        let result = manager.find_definition("never_indexed").await.unwrap();
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn find_definition_locates_an_indexed_function() {
        let temp = TempDir::new().unwrap();
        let manager = manager_for(temp.path()).await;
        write_and_index(&manager, temp.path(), "defs.rs", "fn my_function() {}\n").await;

        let result = manager
            .find_definition("my_function")
            .await
            .unwrap()
            .expect("the indexed function must be found");
        assert_eq!(result.symbol.as_deref(), Some("my_function"));
        assert!(result.position.is_some());
    }

    #[tokio::test]
    async fn find_definition_is_case_insensitive_on_the_symbol_name() {
        let temp = TempDir::new().unwrap();
        let manager = manager_for(temp.path()).await;
        write_and_index(&manager, temp.path(), "case.rs", "fn mixed_case() {}\n").await;

        assert!(manager.find_definition("mixed_case").await.unwrap().is_some());
        assert!(manager.find_definition("MIXED_CASE").await.unwrap().is_some());
        assert!(manager.find_definition("MiXeD_cAsE").await.unwrap().is_some());
    }

    #[tokio::test]
    async fn find_references_returns_an_empty_vec_for_an_unknown_symbol() {
        let temp = TempDir::new().unwrap();
        let manager = manager_for(temp.path()).await;

        let result = manager.find_references("never_indexed").await.unwrap();
        assert!(result.is_empty());
    }

    #[tokio::test]
    async fn find_references_matches_a_substring_of_an_indexed_symbol() {
        let temp = TempDir::new().unwrap();
        let manager = manager_for(temp.path()).await;
        write_and_index(
            &manager,
            temp.path(),
            "refs.rs",
            "fn fetch_user_profile() {}\n",
        )
        .await;

        let result = manager.find_references("user").await.unwrap();
        assert!(!result.is_empty());
    }

    #[tokio::test]
    async fn find_references_is_case_insensitive() {
        let temp = TempDir::new().unwrap();
        let manager = manager_for(temp.path()).await;
        write_and_index(
            &manager,
            temp.path(),
            "case_refs.rs",
            "fn mixed_case_symbol() {}\n",
        )
        .await;

        let lower = manager.find_references("mixed").await.unwrap();
        let upper = manager.find_references("MIXED").await.unwrap();
        assert_eq!(lower.len(), upper.len());
        assert!(!lower.is_empty());
    }

    #[tokio::test]
    async fn gather_structural_context_with_empty_seeds_returns_no_blocks() {
        let temp = TempDir::new().unwrap();
        let manager = manager_for(temp.path()).await;

        let blocks = gather_structural_context(manager.code_graph(), &[], 2)
            .await
            .unwrap();
        assert!(blocks.is_empty());
    }

    #[tokio::test]
    async fn gather_structural_context_marks_every_block_as_a_constraint() {
        let temp = TempDir::new().unwrap();
        let manager = manager_for(temp.path()).await;
        write_and_index(
            &manager,
            temp.path(),
            "gathered.rs",
            "fn gathered_function() {}\n",
        )
        .await;

        let blocks = gather_structural_context(
            manager.code_graph(),
            &["gathered_function".to_string()],
            2,
        )
        .await
        .unwrap();

        for block in &blocks {
            assert_eq!(block.block_type, BlockType::Constraint);
            assert!(block.is_ledger);
        }
    }

    #[cfg(feature = "lsp")]
    mod lsp_integration {
        use super::*;
        use irvin_lsp::Language;

        fn pool_with_dead_command() -> StdArc<LspPool> {
            let pool = LspPool::new();
            for lang in [
                Language::Rust,
                Language::Python,
                Language::TypeScript,
                Language::JavaScript,
                Language::Go,
                Language::Java,
            ] {
                pool.set_command(lang, "/nonexistent/irvin-context-test-lsp");
            }
            StdArc::new(pool)
        }

        async fn manager_with_lsp(workspace: &Path) -> ContextManager {
            let storage: StdArc<dyn StorageBackend> =
                StdArc::new(MemoryBackend::new("irvin-context-lsp-test"));
            let graph = StdArc::new(
                CodeGraph::new(storage, workspace.to_path_buf(), "irvin-context-lsp-test")
                    .await
                    .expect("CodeGraph construction must succeed"),
            );
            ContextManager::with_lsp(
                graph,
                pool_with_dead_command(),
                StdArc::new(LspCache::new()),
            )
        }

        #[tokio::test]
        async fn manager_reports_the_presence_of_a_hybrid_resolver() {
            let temp = TempDir::new().unwrap();
            let manager = manager_with_lsp(temp.path()).await;
            assert!(manager.has_hybrid_resolver());

            let plain = manager_for(temp.path()).await;
            assert!(!plain.has_hybrid_resolver());
        }

        #[tokio::test]
        async fn find_definition_falls_back_to_the_code_graph_when_lsp_is_unavailable() {
            let temp = TempDir::new().unwrap();
            let manager = manager_with_lsp(temp.path()).await;
            write_and_index(
                &manager,
                temp.path(),
                "hybrid_defs.rs",
                "fn hybrid_target() {}\n",
            )
            .await;

            // The LSP pool points at a missing binary, so the resolver
            // cannot start a language server. It must fall back to the
            // code graph and still find the indexed symbol.
            let found = manager
                .find_definition("hybrid_target")
                .await
                .unwrap()
                .expect("the code graph fallback must locate the indexed function");
            assert_eq!(found.symbol.as_deref(), Some("hybrid_target"));
        }

        #[tokio::test]
        async fn find_references_falls_back_to_the_code_graph_when_lsp_is_unavailable() {
            let temp = TempDir::new().unwrap();
            let manager = manager_with_lsp(temp.path()).await;
            write_and_index(
                &manager,
                temp.path(),
                "hybrid_refs.rs",
                "fn hybrid_caller() {}\n",
            )
            .await;

            let refs = manager.find_references("hybrid").await.unwrap();
            assert!(!refs.is_empty());
        }

        #[tokio::test]
        async fn find_definition_returns_none_when_neither_source_has_the_symbol() {
            let temp = TempDir::new().unwrap();
            let manager = manager_with_lsp(temp.path()).await;

            let result = manager.find_definition("never_indexed").await.unwrap();
            assert!(result.is_none());
        }
    }
}
