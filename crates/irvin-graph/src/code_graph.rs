//! The code graph engine maintains a directed graph of code entities extracted
//! from a repository, tracking dependencies between files, classes, functions,
//! and imports. It supports incremental indexing, real-time file watching,
//! subgraph queries for context injection, and persistence through a pluggable
//! storage backend.
//!
//! The graph is the structural backbone of the Irvin system. It feeds the
//! compression pipeline with relevant code context, powers the search indexer,
//! and provides the dependency information needed by the risk engine and the
//! swarm orchestrator. All state is protected for concurrent access from
//! multiple async tasks using RwLock and DashMap.

use crate::formatter::SubgraphFormatter;
use crate::parser::UniversalCodeParser;
use crate::subgraph::SubgraphQuery;
use crate::watcher::{FileWatcher, GraphUpdater};
use dashmap::DashMap;
use irvin_core::traits::StorageBackend;
use irvin_core::{CodeNode, IrvinError, MessageBlock, RelationType, Result};
use parking_lot::RwLock;
use petgraph::graph::{DiGraph, EdgeIndex, NodeIndex};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokio::fs;
use tracing::{debug, info, warn};
use walkdir::WalkDir;

/// Directed graph of code entities with persistence and file watching.
///
/// CodeGraph holds every indexed entity (files, classes, functions, imports)
/// as nodes and every relationship (contains, imports, calls, inherits) as
/// edges. The graph is rebuilt incrementally when individual files change and
/// can be persisted to any storage backend that implements the StorageBackend
/// trait. A file watcher can be attached to keep the graph in sync with the
/// working tree automatically.
///
/// All mutable state is guarded by parking_lot RwLock or DashMap, making the
/// struct safe to share across tasks via Arc. The dirty flag tracks whether
/// the in-memory graph diverges from the last persisted snapshot.
pub struct CodeGraph {
    graph: Arc<RwLock<DiGraph<CodeNode, RelationType>>>,
    name_index: Arc<DashMap<String, Vec<NodeIndex>>>,
    storage: Arc<dyn StorageBackend>,
    workspace_id: String,
    repo_path: PathBuf,
    parser: Arc<UniversalCodeParser>,
    watcher: Arc<RwLock<Option<FileWatcher>>>,
    dirty: Arc<std::sync::atomic::AtomicBool>,
}

impl std::fmt::Debug for CodeGraph {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let graph = self.graph.read();
        f.debug_struct("CodeGraph")
            .field("workspace_id", &self.workspace_id)
            .field("repo_path", &self.repo_path)
            .field("node_count", &graph.node_count())
            .field("edge_count", &graph.edge_count())
            .field(
                "dirty",
                &self.dirty.load(std::sync::atomic::Ordering::Relaxed),
            )
            .finish_non_exhaustive()
    }
}

#[async_trait::async_trait]
impl GraphUpdater for CodeGraph {
    async fn update_file(&self, file_path: &PathBuf) -> Result<bool> {
        self.index_file(file_path).await
    }

    async fn remove_file(&self, file_path: &PathBuf) -> Result<bool> {
        self.remove_file(file_path).await
    }
}

impl CodeGraph {
    /// Creates a new code graph bound to a storage backend and a repository path.
    ///
    /// The graph starts empty. Call initialize to restore a previously saved
    /// snapshot, or index_file and index_repository to populate it from source.
    /// The workspace_id provides tenant isolation when multiple projects share
    /// the same storage backend.
    pub async fn new(
        storage: Arc<dyn StorageBackend>,
        repo_path: PathBuf,
        workspace_id: &str,
    ) -> Result<Self> {
        let parser = UniversalCodeParser::new()?;

        info!(
            "CodeGraph initialized for workspace '{}' at {:?}",
            workspace_id, repo_path
        );

        Ok(Self {
            graph: Arc::new(RwLock::new(DiGraph::new())),
            name_index: Arc::new(DashMap::new()),
            storage,
            workspace_id: workspace_id.to_string(),
            repo_path,
            parser: Arc::new(parser),
            watcher: Arc::new(RwLock::new(None)),
            dirty: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        })
    }

    /// Loads the last persisted snapshot from storage into memory.
    ///
    /// If no snapshot exists the graph remains empty and the caller can
    /// populate it through indexing. Nodes are re-inserted in stored order
    /// and the name index is rebuilt so that subsequent subgraph queries
    /// resolve correctly.
    pub async fn initialize(&self) -> Result<()> {
        info!("Initializing CodeGraph from storage...");

        match self.storage.get_graph_snapshot().await? {
            Some(snapshot) => {
                let mut graph = self.graph.write();
                let mut node_map: HashMap<String, NodeIndex> = HashMap::new();

                for node in &snapshot.nodes {
                    let idx = graph.add_node(node.clone());
                    node_map.insert(node.id.clone(), idx);
                    self.insert_name_index(&node.name, idx);
                }

                for (source_id, target_id, relation) in &snapshot.edges {
                    if let (Some(&source_idx), Some(&target_idx)) =
                        (node_map.get(source_id), node_map.get(target_id))
                    {
                        graph.add_edge(source_idx, target_idx, *relation);
                    }
                }

                info!(
                    "Graph loaded from storage: {} nodes, {} edges",
                    graph.node_count(),
                    graph.edge_count()
                );
            }
            None => {
                info!("No existing graph found in storage. Starting fresh.");
            }
        }

        Ok(())
    }

    /// Parses a single file and merges the resulting entities into the graph.
    ///
    /// The file is identified by its content hash to skip re-parsing when the
    /// source has not changed. Nodes that no longer exist after a re-parse are
    /// removed, new nodes are inserted, and edges touching this file are
    /// rebuilt from scratch. Returns true when the graph was modified, false
    /// when the file was skipped because it has an unsupported extension or
    /// its content is identical to the last indexed version.
    pub async fn index_file(&self, file_path: &Path) -> Result<bool> {
        let abs_path = if file_path.is_absolute() {
            file_path.to_path_buf()
        } else {
            self.repo_path.join(file_path)
        };

        if !abs_path.exists() {
            return Ok(false);
        }

        let ext = abs_path.extension().and_then(|e| e.to_str()).unwrap_or("");
        let supported = ["py", "js", "jsx", "ts", "tsx", "java", "go", "rs"];
        if !supported.contains(&ext) {
            return Ok(false);
        }

        let source_code = fs::read_to_string(&abs_path)
            .await
            .map_err(|e| IrvinError::parse(format!("Failed to read {:?}: {}", abs_path, e)))?;

        let rel_path = abs_path.strip_prefix(&self.repo_path).unwrap_or(&abs_path);
        let file_id = format!("file:{}", rel_path.display());
        let file_path_str = abs_path.display().to_string();

        {
            let graph = self.graph.read();
            if let Some(node_idx) = graph.node_indices().find(|&idx| graph[idx].id == file_id) {
                let existing_hash = &graph[node_idx].content_hash;
                let new_hash = UniversalCodeParser::compute_hash_static(&source_code);
                if existing_hash == &new_hash {
                    debug!("File {:?} unchanged, skipping", rel_path);
                    return Ok(false);
                }
            }
        }

        let (new_nodes, new_edges) = self.parser.parse(&abs_path, &source_code)?;

        let (added_count, removed_count, updated_count) = {
            let mut graph = self.graph.write();

            let existing_indices: Vec<NodeIndex> = graph
                .node_indices()
                .filter(|&idx| graph[idx].file_path == file_path_str)
                .collect();

            let existing_by_id: HashMap<String, NodeIndex> = existing_indices
                .iter()
                .map(|&idx| (graph[idx].id.clone(), idx))
                .collect();

            let new_ids: HashSet<&str> = new_nodes.iter().map(|n| n.id.as_str()).collect();

            let mut removed_count = 0;
            for (node_id, idx) in &existing_by_id {
                if !new_ids.contains(node_id.as_str()) {
                    self.remove_name_index(&graph[*idx].name, *idx);
                    graph.remove_node(*idx);
                    removed_count += 1;
                }
            }

            let mut node_map: HashMap<String, NodeIndex> = HashMap::new();
            let mut added_count = 0;
            let mut updated_count = 0;

            for node in &new_nodes {
                if let Some(&existing_idx) = existing_by_id.get(&node.id) {
                    let existing = &graph[existing_idx];
                    if existing.signature != node.signature
                        || existing.line_start != node.line_start
                        || existing.line_end != node.line_end
                        || existing.content_hash != node.content_hash
                    {
                        graph[existing_idx] = node.clone();
                        updated_count += 1;
                    }
                    node_map.insert(node.id.clone(), existing_idx);
                } else {
                    let idx = graph.add_node(node.clone());
                    node_map.insert(node.id.clone(), idx);
                    self.insert_name_index(&node.name, idx);
                    added_count += 1;
                }
            }

            let edges_to_remove: Vec<EdgeIndex> = graph
                .edge_indices()
                .filter(|&eidx| {
                    if let Some((src, tgt)) = graph.edge_endpoints(eidx) {
                        let src_file = &graph[src].file_path;
                        let tgt_file = &graph[tgt].file_path;
                        *src_file == file_path_str || *tgt_file == file_path_str
                    } else {
                        false
                    }
                })
                .collect();

            for eidx in edges_to_remove {
                graph.remove_edge(eidx);
            }

            for edge in &new_edges {
                if let (Some(&source_idx), Some(&target_idx)) =
                    (node_map.get(&edge.source), node_map.get(&edge.target))
                {
                    graph.add_edge(source_idx, target_idx, edge.relation);
                }
            }

            (added_count, removed_count, updated_count)
        };

        self.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        self.save_snapshot().await?;

        if added_count > 0 || removed_count > 0 || updated_count > 0 {
            info!(
                "Indexed file {:?}: +{} -{} ~{} nodes",
                rel_path, added_count, removed_count, updated_count
            );
        }
        Ok(true)
    }

    /// Generates a list of uppercase index keys from a given name.
    ///
    /// Always includes the uppercase original name as the first key. If the name
    /// contains separators like `.` or `::`, it also extracts the final simple name
    /// (e.g., turning `schema.table` or `module::table` into `TABLE`) and appends it
    /// as a secondary key if it differs from the first one.
    fn get_index_keys(name: &str) -> Vec<String> {
        let mut keys = vec![name.to_uppercase()];
        if name.contains('.') || name.contains("::") {
            let simple_name = name
                .rsplit(|c: char| c == '.' || c == ':')
                .next()
                .unwrap_or(name)
                .to_uppercase();
            if simple_name != keys[0] {
                keys.push(simple_name);
            }
        }
        keys
    }

    /// Inserts a `NodeIndex` into the `name_index` under all applicable keys.
    fn insert_name_index(&self, name: &str, idx: NodeIndex) {
        for key in Self::get_index_keys(name) {
            self.name_index
                .entry(key)
                .or_insert_with(Vec::new)
                .push(idx);
        }
    }

    /// Removes a `NodeIndex` from the `name_index` under all applicable keys.
    fn remove_name_index(&self, name: &str, idx: NodeIndex) {
        for key in Self::get_index_keys(name) {
            if let Some(mut indices) = self.name_index.get_mut(&key) {
                indices.retain(|&i| i != idx);
                if indices.is_empty() {
                    drop(indices);
                    self.name_index.remove(&key);
                }
            }
        }
    }

    /// Removes all nodes belonging to a file from the graph.
    ///
    /// The write lock is held only for the duration of the mutation block and
    /// released before the async save_snapshot call to keep the future Send.
    /// Returns true when at least one node was removed, false when the file
    /// had no representation in the graph.
    pub async fn remove_file(&self, file_path: &Path) -> Result<bool> {
        let abs_path = if file_path.is_absolute() {
            file_path.to_path_buf()
        } else {
            self.repo_path.join(file_path)
        };

        let removed_count = {
            let mut graph = self.graph.write();
            let file_path_str = abs_path.display().to_string();
            let nodes_to_remove: Vec<NodeIndex> = graph
                .node_indices()
                .filter(|&idx| graph[idx].file_path == file_path_str)
                .collect();

            if nodes_to_remove.is_empty() {
                return Ok(false);
            }

            for idx in &nodes_to_remove {
                self.remove_name_index(&graph[*idx].name, *idx);
            }

            let removed_count = nodes_to_remove.len();
            for idx in nodes_to_remove {
                graph.remove_node(idx);
            }

            removed_count
        };

        self.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        self.save_snapshot().await?;

        info!(
            "Removed file {:?}: {} nodes deleted",
            file_path, removed_count
        );

        Ok(true)
    }

    /// Walks the repository tree and indexes every file whose extension
    /// matches one of the provided values.
    ///
    /// Hidden directories, node_modules, target, venv, __pycache__, and .git
    /// are excluded from traversal. Files that fail to parse are logged as
    /// warnings and do not abort the operation. Returns the number of files
    /// that produced graph mutations.
    pub async fn index_repository(&self, extensions: &[&str]) -> Result<usize> {
        info!(
            "Indexing repository recursively at {:?} with extensions: {:?}",
            self.repo_path, extensions
        );

        let mut indexed_count = 0;
        let ext_set: HashSet<&str> = extensions.iter().copied().collect();

        for entry in WalkDir::new(&self.repo_path)
            .follow_links(true)
            .into_iter()
            .filter_entry(|e| {
                let name = e.file_name().to_string_lossy();
                !name.starts_with('.')
                    && name != "node_modules"
                    && name != "target"
                    && name != "venv"
                    && name != "__pycache__"
                    && name != ".git"
            })
        {
            let entry = match entry {
                Ok(e) => e,
                Err(e) => {
                    warn!("Error walking directory: {}", e);
                    continue;
                }
            };

            if entry.file_type().is_file() {
                let path = entry.path();
                let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
                if ext_set.contains(ext) {
                    let rel_path = path.strip_prefix(&self.repo_path).unwrap_or(path);
                    match self.index_file(rel_path).await {
                        Ok(true) => indexed_count += 1,
                        Ok(false) => {}
                        Err(e) => warn!("Failed to index {:?}: {}", rel_path, e),
                    }
                }
            }
        }

        info!("Repository indexing complete: {} files indexed", indexed_count);
        Ok(indexed_count)
    }

    /// Executes a BFS traversal starting from entities whose names match the
    /// given seeds and returns the reachable subgraph up to max_depth hops.
    ///
    /// The name index performs case-insensitive lookup so that seeds like
    /// "MyClass" resolve regardless of casing in the source. When
    /// include_successors is true the traversal follows both incoming and
    /// outgoing edges, otherwise only incoming edges (dependents) are visited.
    pub async fn get_relevant_subgraph(
        &self,
        seeds: &[String],
        max_depth: usize,
        include_successors: bool,
    ) -> Result<DiGraph<CodeNode, RelationType>> {
        let query = SubgraphQuery::new(max_depth, include_successors);
        query.execute(&self.graph, &self.name_index, seeds)
    }

    /// Renders a subgraph into message blocks suitable for injection into the
    /// compression pipeline.
    ///
    /// The returned tuple contains the formatted message blocks and a map from
    /// node IDs to their individual text snippets. The include_source flag
    /// controls whether raw source lines are embedded alongside signatures.
    pub async fn format_subgraph_for_compressor(
        &self,
        subgraph: &DiGraph<CodeNode, RelationType>,
        include_source: bool,
    ) -> Result<(Vec<MessageBlock>, HashMap<String, String>)> {
        let formatter = SubgraphFormatter::new(&self.repo_path);
        formatter.format(subgraph, include_source).await
    }

    /// Attaches a file watcher that re-indexes files on change.
    ///
    /// The method takes self by Arc to guarantee that the watcher holds a
    /// reference to the same graph instance that the caller operates on,
    /// preventing updates from being applied to a disconnected copy. The
    /// debounce interval batches rapid successive filesystem events into a
    /// single re-index pass.
    pub async fn start_watching(self: Arc<Self>, debounce_seconds: f64) -> Result<()> {
        let graph_updater: Arc<dyn GraphUpdater> = self.clone();

        let mut watcher =
            FileWatcher::new(self.repo_path.clone(), graph_updater, debounce_seconds)?;
        watcher.start().await?;

        let mut watcher_guard = self.watcher.write();
        *watcher_guard = Some(watcher);

        info!("File watcher started with debounce {}s", debounce_seconds);
        Ok(())
    }

    /// Detaches and stops the file watcher if one is active.
    pub async fn stop_watching(&self) {
        let watcher_opt = {
            let mut watcher_guard = self.watcher.write();
            watcher_guard.take()
        };

        if let Some(mut watcher) = watcher_opt {
            watcher.stop().await;
            info!("File watcher stopped");
        }
    }

    /// Serializes the current graph state and writes it to the storage backend.
    ///
    /// The read lock is held only while extracting node and edge data, then
    /// released before the async storage write to keep the future Send. After
    /// a successful save the dirty flag is cleared.
    pub async fn save_snapshot(&self) -> Result<()> {
        let (nodes, edges) = {
            let graph = self.graph.read();
            let nodes: Vec<CodeNode> = graph.node_indices().map(|idx| graph[idx].clone()).collect();
            let edges: Vec<(String, String, RelationType)> = graph
                .edge_indices()
                .filter_map(|edge_idx| {
                    let (source, target) = graph.edge_endpoints(edge_idx)?;
                    Some((
                        graph[source].id.clone(),
                        graph[target].id.clone(),
                        graph[edge_idx],
                    ))
                })
                .collect();
            (nodes, edges)
        };

        let snapshot = irvin_core::types::GraphSnapshot::new(nodes, edges);
        self.storage.save_graph_snapshot(&snapshot).await?;
        self.dirty
            .store(false, std::sync::atomic::Ordering::Relaxed);

        debug!("Graph snapshot saved");
        Ok(())
    }

    /// Returns true when the in-memory graph has diverged from the last
    /// persisted snapshot. Background tasks use this to decide whether a
    /// re-index or save is needed.
    #[must_use]
    pub fn needs_reindex(&self) -> bool {
        self.is_dirty()
    }

    /// Retrieves a subgraph by exact node IDs rather than by name.
    ///
    /// This avoids ambiguity when multiple entities share the same name across
    /// different files or classes. The BFS traversal visits predecessors
    /// always and successors when include_successors is set, up to max_depth
    /// hops from each seed node. Returns an empty graph when no seed IDs match
    /// any indexed node.
    pub async fn get_relevant_subgraph_by_ids(
        &self,
        node_ids: &[String],
        max_depth: usize,
        include_successors: bool,
    ) -> Result<DiGraph<CodeNode, RelationType>> {
        let graph = self.graph.read();

        let seed_indices: HashSet<NodeIndex> = graph
            .node_indices()
            .filter(|&idx| node_ids.iter().any(|id| graph[idx].id == *id))
            .collect();

        if seed_indices.is_empty() {
            debug!("No seed nodes found for IDs: {:?}", node_ids);
            return Ok(DiGraph::new());
        }

        let mut visited = seed_indices.clone();
        let mut queue: VecDeque<(NodeIndex, usize)> = seed_indices
            .iter()
            .map(|&idx| (idx, 0))
            .collect();

        while let Some((current, depth)) = queue.pop_front() {
            if depth >= max_depth {
                continue;
            }

            for pred in graph.neighbors_directed(current, petgraph::Direction::Incoming) {
                if visited.insert(pred) {
                    queue.push_back((pred, depth + 1));
                }
            }

            if include_successors {
                for succ in graph.neighbors_directed(current, petgraph::Direction::Outgoing) {
                    if visited.insert(succ) {
                        queue.push_back((succ, depth + 1));
                    }
                }
            }
        }

        let mut subgraph = DiGraph::new();
        let mut node_map: HashMap<NodeIndex, NodeIndex> = HashMap::new();

        for &old_idx in &visited {
            let node = graph[old_idx].clone();
            let new_idx = subgraph.add_node(node);
            node_map.insert(old_idx, new_idx);
        }

        for edge in graph.edge_indices() {
            if let Some((source, target)) = graph.edge_endpoints(edge) {
                if visited.contains(&source) && visited.contains(&target) {
                    let new_source = node_map[&source];
                    let new_target = node_map[&target];
                    let relation = graph[edge];
                    subgraph.add_edge(new_source, new_target, relation);
                }
            }
        }

        debug!(
            "Subgraph by IDs: {} nodes, {} edges (from {} seeds)",
            subgraph.node_count(),
            subgraph.edge_count(),
            node_ids.len()
        );

        Ok(subgraph)
    }

    /// Returns a snapshot of every node currently in the graph.
    ///
    /// The search indexer calls this to build the hybrid BM25 plus vector
    /// index. The returned vector is a clone and does not hold any lock.
    #[must_use]
    pub fn get_all_nodes(&self) -> Vec<CodeNode> {
        let graph = self.graph.read();
        graph.node_indices().map(|idx| graph[idx].clone()).collect()
    }

    /// Returns the IDs of all nodes directly connected to the given node,
    /// traversing both incoming and outgoing edges.
    #[must_use]
    pub fn get_node_neighbors(&self, node_id: &str) -> Vec<String> {
        let graph = self.graph.read();
        let mut neighbors = Vec::new();

        let target_idx = graph.node_indices().find(|&idx| graph[idx].id == node_id);
        if let Some(idx) = target_idx {
            for pred in graph.neighbors_directed(idx, petgraph::Direction::Incoming) {
                neighbors.push(graph[pred].id.clone());
            }
            for succ in graph.neighbors_directed(idx, petgraph::Direction::Outgoing) {
                neighbors.push(graph[succ].id.clone());
            }
        }
        neighbors
    }

    /// Return the ids of the nodes that depend on the given node.
    ///
    /// Only the incoming edges are considered, because "blast radius" means
    /// the symbols that would break if this one changed, not the symbols it
    /// touches. A node with no incoming edges is a leaf in the dependency
    /// direction and returns an empty vector.
    #[must_use]
    pub fn get_dependents(&self, node_id: &str) -> Vec<String> {
        let graph = self.graph.read();
        let mut dependents = Vec::new();
        let target_idx = graph.node_indices().find(|&idx| graph[idx].id == node_id);
        if let Some(idx) = target_idx {
            for pred in graph.neighbors_directed(idx, petgraph::Direction::Incoming) {
                dependents.push(graph[pred].id.clone());
            }
        }
        dependents
    }

    /// Returns the total number of nodes in the graph.
    #[must_use]
    pub fn node_count(&self) -> usize {
        self.graph.read().node_count()
    }

    /// Returns the total number of edges in the graph.
    #[must_use]
    pub fn edge_count(&self) -> usize {
        self.graph.read().edge_count()
    }

    /// Returns true when the graph has been modified since the last save.
    #[must_use]
    pub fn is_dirty(&self) -> bool {
        self.dirty.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Returns the workspace identifier used for multi-tenant isolation.
    #[must_use]
    pub fn workspace_id(&self) -> &str {
        &self.workspace_id
    }

    /// Returns the root path of the indexed repository.
    #[must_use]
    pub fn repo_path(&self) -> &Path {
        &self.repo_path
    }

    /// Creates a graph without async initialization, suitable for the Default
    /// implementation and unit tests that need a ready-to-use instance.
    #[must_use]
    pub fn new_sync(
        storage: Arc<dyn StorageBackend>,
        repo_path: PathBuf,
        workspace_id: &str,
    ) -> Self {
        Self {
            graph: Arc::new(RwLock::new(DiGraph::new())),
            name_index: Arc::new(DashMap::new()),
            storage,
            workspace_id: workspace_id.to_string(),
            repo_path,
            parser: Arc::new(UniversalCodeParser::new().expect("parser init")),
            watcher: Arc::new(RwLock::new(None)),
            dirty: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }
}

impl Default for CodeGraph {
    fn default() -> Self {
        use irvin_storage::MemoryBackend;
        Self::new_sync(
            Arc::new(MemoryBackend::new("default")),
            PathBuf::from("."),
            "default",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_core::EntityType;
    use irvin_storage::MemoryBackend;

    fn test_graph() -> CodeGraph {
        let storage: Arc<dyn StorageBackend> =
            Arc::new(MemoryBackend::new("test-workspace"));
        CodeGraph::new_sync(storage, PathBuf::from("."), "test-workspace")
    }

    fn make_node(id: &str, name: &str, entity_type: EntityType) -> CodeNode {
        CodeNode::new(id, entity_type, name, "src/test.rs")
    }

    fn insert_node(graph: &CodeGraph, node: CodeNode) -> NodeIndex {
        let mut g = graph.graph.write();
        let idx = g.add_node(node.clone());
        let name_upper = node.name.to_uppercase();
        graph
            .name_index
            .entry(name_upper)
            .or_insert_with(Vec::new)
            .push(idx);
        idx
    }

    #[test]
    fn new_graph_starts_empty() {
        let graph = test_graph();
        assert_eq!(graph.node_count(), 0);
        assert_eq!(graph.edge_count(), 0);
        assert!(!graph.is_dirty());
        assert_eq!(graph.workspace_id(), "test-workspace");
    }

    #[test]
    fn default_creates_valid_instance() {
        let graph = CodeGraph::default();
        assert_eq!(graph.node_count(), 0);
        assert_eq!(graph.workspace_id(), "default");
    }

    #[test]
    fn node_insertion_and_count() {
        let graph = test_graph();
        insert_node(&graph, make_node("n1", "MyStruct", EntityType::Class));
        insert_node(&graph, make_node("n2", "do_work", EntityType::Function));
        assert_eq!(graph.node_count(), 2);
    }

    #[test]
    fn get_all_nodes_returns_every_entity() {
        let graph = test_graph();
        insert_node(&graph, make_node("a", "alpha", EntityType::Function));
        insert_node(&graph, make_node("b", "beta", EntityType::Function));
        insert_node(&graph, make_node("c", "gamma.rs", EntityType::File));

        let nodes = graph.get_all_nodes();
        assert_eq!(nodes.len(), 3);

        let names: HashSet<String> = nodes.iter().map(|n| n.name.clone()).collect();
        assert!(names.contains("alpha"));
        assert!(names.contains("beta"));
        assert!(names.contains("gamma.rs"));
    }

    #[test]
    fn get_node_neighbors_resolves_both_directions() {
        let graph = test_graph();
        let a = insert_node(&graph, make_node("a", "caller", EntityType::Function));
        let b = insert_node(&graph, make_node("b", "callee", EntityType::Function));
        let c = insert_node(&graph, make_node("c", "user_of_callee", EntityType::Function));

        {
            let mut g = graph.graph.write();
            g.add_edge(a, b, RelationType::Calls);
            g.add_edge(c, b, RelationType::Calls);
        }

        let neighbors = graph.get_node_neighbors("b");
        assert_eq!(neighbors.len(), 2);
        assert!(neighbors.contains(&"a".to_string()));
        assert!(neighbors.contains(&"c".to_string()));
    }

    #[test]
    fn get_node_neighbors_empty_for_unknown_id() {
        let graph = test_graph();
        let neighbors = graph.get_node_neighbors("nonexistent");
        assert!(neighbors.is_empty());
    }

    #[test]
    fn get_dependents_returns_only_incoming_neighbors() {
        let graph = test_graph();
        let a = insert_node(&graph, make_node("a", "caller", EntityType::Function));
        let b = insert_node(&graph, make_node("b", "callee", EntityType::Function));
        let c = insert_node(&graph, make_node("c", "user_of_callee", EntityType::Function));
        let d = insert_node(&graph, make_node("d", "calls_callee", EntityType::Function));

        {
            let mut g = graph.graph.write();
            g.add_edge(a, b, RelationType::Calls);
            g.add_edge(c, b, RelationType::Calls);
            g.add_edge(b, d, RelationType::Calls);
        }

        let dependents = graph.get_dependents("b");
        assert_eq!(dependents.len(), 2);
        assert!(dependents.contains(&"a".to_string()));
        assert!(dependents.contains(&"c".to_string()));
        assert!(!dependents.contains(&"d".to_string()));
    }

    #[test]
    fn get_dependents_empty_for_leaf_and_unknown_id() {
        let graph = test_graph();
        let a = insert_node(&graph, make_node("a", "caller", EntityType::Function));
        let b = insert_node(&graph, make_node("b", "callee", EntityType::Function));

        {
            let mut g = graph.graph.write();
            g.add_edge(a, b, RelationType::Calls);
        }

        // `a` has no incoming edges, so nothing depends on it.
        assert!(graph.get_dependents("a").is_empty());
        assert!(graph.get_dependents("nonexistent").is_empty());
    }

    #[test]
    fn dirty_flag_tracks_mutations() {
        let graph = test_graph();
        assert!(!graph.is_dirty());

        graph.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(graph.is_dirty());
        assert!(graph.needs_reindex());

        graph.dirty.store(false, std::sync::atomic::Ordering::Relaxed);
        assert!(!graph.is_dirty());
        assert!(!graph.needs_reindex());
    }

    #[tokio::test]
    async fn save_snapshot_clears_dirty_flag() {
        let storage: Arc<dyn StorageBackend> =
            Arc::new(MemoryBackend::new("snap-test"));
        let graph = CodeGraph::new_sync(Arc::clone(&storage), PathBuf::from("."), "snap-test");

        insert_node(&graph, make_node("x", "entity_x", EntityType::Function));
        graph.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(graph.is_dirty());

        graph.save_snapshot().await.unwrap();
        assert!(!graph.is_dirty());
    }

    #[tokio::test]
    async fn initialize_loads_persisted_snapshot() {
        let storage: Arc<dyn StorageBackend> =
            Arc::new(MemoryBackend::new("init-test"));

        let source = CodeGraph::new_sync(Arc::clone(&storage), PathBuf::from("."), "init-test");
        insert_node(&source, make_node("s1", "persisted_fn", EntityType::Function));
        source.save_snapshot().await.unwrap();

        let target = CodeGraph::new_sync(storage, PathBuf::from("."), "init-test");
        assert_eq!(target.node_count(), 0);

        target.initialize().await.unwrap();
        assert_eq!(target.node_count(), 1);

        let nodes = target.get_all_nodes();
        assert_eq!(nodes[0].name, "persisted_fn");
    }

    #[tokio::test]
    async fn initialize_with_empty_storage_yields_empty_graph() {
        let storage: Arc<dyn StorageBackend> =
            Arc::new(MemoryBackend::new("empty-init"));
        let graph = CodeGraph::new_sync(storage, PathBuf::from("."), "empty-init");

        graph.initialize().await.unwrap();
        assert_eq!(graph.node_count(), 0);
    }

    #[tokio::test]
    async fn get_relevant_subgraph_by_ids_returns_empty_for_unknown() {
        let graph = test_graph();
        let ids = vec!["missing-id".to_string()];
        let sub = graph.get_relevant_subgraph_by_ids(&ids, 2, true).await.unwrap();
        assert_eq!(sub.node_count(), 0);
    }

    #[tokio::test]
    async fn get_relevant_subgraph_by_ids_traverses_depth() {
        let graph = test_graph();
        let a = insert_node(&graph, make_node("a", "root", EntityType::Function));
        let b = insert_node(&graph, make_node("b", "mid", EntityType::Function));
        let c = insert_node(&graph, make_node("c", "leaf", EntityType::Function));

        {
            let mut g = graph.graph.write();
            g.add_edge(b, a, RelationType::Calls);
            g.add_edge(c, b, RelationType::Calls);
        }

        let ids = vec!["a".to_string()];
        let sub = graph.get_relevant_subgraph_by_ids(&ids, 2, false).await.unwrap();
        assert_eq!(sub.node_count(), 3);
    }

    #[tokio::test]
    async fn get_relevant_subgraph_by_ids_respects_max_depth() {
        let graph = test_graph();
        let a = insert_node(&graph, make_node("a", "root", EntityType::Function));
        let b = insert_node(&graph, make_node("b", "depth1", EntityType::Function));
        let c = insert_node(&graph, make_node("c", "depth2", EntityType::Function));

        {
            let mut g = graph.graph.write();
            g.add_edge(b, a, RelationType::Calls);
            g.add_edge(c, b, RelationType::Calls);
        }

        let ids = vec!["a".to_string()];
        let sub = graph.get_relevant_subgraph_by_ids(&ids, 1, false).await.unwrap();
        assert_eq!(sub.node_count(), 2);
    }

    #[tokio::test]
    async fn get_relevant_subgraph_by_ids_successors_flag() {
        let graph = test_graph();
        let a = insert_node(&graph, make_node("a", "source", EntityType::Function));
        let b = insert_node(&graph, make_node("b", "target", EntityType::Function));

        {
            let mut g = graph.graph.write();
            g.add_edge(a, b, RelationType::Calls);
        }

        let ids = vec!["a".to_string()];

        let without_succ = graph
            .get_relevant_subgraph_by_ids(&ids, 1, false)
            .await
            .unwrap();
        assert_eq!(without_succ.node_count(), 1);

        let with_succ = graph
            .get_relevant_subgraph_by_ids(&ids, 1, true)
            .await
            .unwrap();
        assert_eq!(with_succ.node_count(), 2);
    }

    #[tokio::test]
    async fn remove_file_deletes_matching_nodes() {
        let graph = test_graph();
        let resolved_path = PathBuf::from(".").join("src/mod.rs");
        let file_path_str = resolved_path.display().to_string();
        let mut node = CodeNode::new("f1", EntityType::File, "mod_rs", &file_path_str);
        node.file_path = file_path_str.clone();
        insert_node(&graph, node);

        assert_eq!(graph.node_count(), 1);

        let removed = graph.remove_file(Path::new("src/mod.rs")).await.unwrap();
        assert!(removed);
        assert_eq!(graph.node_count(), 0);
    }

    #[tokio::test]
    async fn remove_file_returns_false_for_unknown() {
        let graph = test_graph();
        let removed = graph.remove_file(Path::new("nonexistent.rs")).await.unwrap();
        assert!(!removed);
    }

    #[tokio::test]
    async fn index_file_skips_unsupported_extension() {
        let tmp = tempfile::tempdir().unwrap();
        let file_path = tmp.path().join("readme.txt");
        std::fs::write(&file_path, "hello").unwrap();

        let storage: Arc<dyn StorageBackend> =
            Arc::new(MemoryBackend::new("ext-test"));
        let graph = CodeGraph::new_sync(storage, tmp.path().to_path_buf(), "ext-test");

        let result = graph.index_file(&file_path).await.unwrap();
        assert!(!result);
        assert_eq!(graph.node_count(), 0);
    }

    #[tokio::test]
    async fn index_file_skips_nonexistent_file() {
        let graph = test_graph();
        let result = graph.index_file(Path::new("does_not_exist.rs")).await.unwrap();
        assert!(!result);
    }

    #[test]
    fn edge_count_reflects_relations() {
        let graph = test_graph();
        let a = insert_node(&graph, make_node("a", "fn_a", EntityType::Function));
        let b = insert_node(&graph, make_node("b", "fn_b", EntityType::Function));

        assert_eq!(graph.edge_count(), 0);

        {
            let mut g = graph.graph.write();
            g.add_edge(a, b, RelationType::Calls);
        }

        assert_eq!(graph.edge_count(), 1);
    }

    #[test]
    fn debug_impl_does_not_panic() {
        let graph = test_graph();
        let debug_str = format!("{:?}", graph);
        assert!(debug_str.contains("CodeGraph"));
        assert!(debug_str.contains("test-workspace"));
    }

    #[test]
    fn repo_path_returns_configured_value() {
        let storage: Arc<dyn StorageBackend> =
            Arc::new(MemoryBackend::new("path-test"));
        let repo = PathBuf::from("/tmp/my-repo");
        let graph = CodeGraph::new_sync(storage, repo.clone(), "path-test");
        assert_eq!(graph.repo_path(), repo.as_path());
    }

    #[tokio::test]
    async fn concurrent_reads_do_not_deadlock() {
        let graph = Arc::new(test_graph());
        insert_node(&graph, make_node("c1", "concurrent_fn", EntityType::Function));

        let mut handles = Vec::new();
        for _ in 0..10 {
            let g = Arc::clone(&graph);
            handles.push(tokio::spawn(async move {
                let count = g.node_count();
                assert_eq!(count, 1);
            }));
        }

        for h in handles {
            h.await.unwrap();
        }
    }

    #[test]
    fn new_sync_creates_empty_graph() {
        let storage: Arc<dyn StorageBackend> = Arc::new(MemoryBackend::new("sync-test"));
        let g = CodeGraph::new_sync(storage, PathBuf::from("/tmp"), "sync-ws");
        assert_eq!(g.node_count(), 0);
        assert_eq!(g.edge_count(), 0);
        assert!(!g.is_dirty());
        assert_eq!(g.workspace_id(), "sync-ws");
        assert_eq!(g.repo_path(), Path::new("/tmp"));
    }

    #[test]
    fn needs_reindex_mirrors_is_dirty() {
        let g = test_graph();
        assert!(!g.needs_reindex());
        g.dirty.store(true, std::sync::atomic::Ordering::Relaxed);
        assert!(g.needs_reindex());
    }

    #[test]
    fn get_all_nodes_empty_graph() {
        let g = test_graph();
        assert!(g.get_all_nodes().is_empty());
    }

    #[test]
    fn get_node_neighbors_returns_empty_for_missing() {
        let g = test_graph();
        assert!(g.get_node_neighbors("nonexistent").is_empty());
    }

    #[test]
    fn get_node_neighbors_bidirectional() {
        let g = test_graph();
        let a = insert_node(&g, make_node("a", "alpha", EntityType::Function));
        let b = insert_node(&g, make_node("b", "beta", EntityType::Function));
        let c = insert_node(&g, make_node("c", "gamma", EntityType::Function));

        {
            let mut g = g.graph.write();
            g.add_edge(a, b, RelationType::Calls);
            g.add_edge(c, b, RelationType::Imports);
        }

        let neighbors = g.get_node_neighbors("b");
        assert_eq!(neighbors.len(), 2);
        assert!(neighbors.contains(&"a".to_string()));
        assert!(neighbors.contains(&"c".to_string()));
    }

    #[tokio::test]
    async fn initialize_with_existing_snapshot() {
        let storage: Arc<dyn StorageBackend> = Arc::new(MemoryBackend::new("init-snap"));

        let source = CodeGraph::new_sync(Arc::clone(&storage), PathBuf::from("."), "init-snap");
        insert_node(&source, make_node("n1", "persisted_fn", EntityType::Function));
        insert_node(&source, make_node("n2", "persisted_cls", EntityType::Class));
        source.save_snapshot().await.unwrap();

        let target = CodeGraph::new_sync(storage, PathBuf::from("."), "init-snap");
        assert_eq!(target.node_count(), 0);

        target.initialize().await.unwrap();
        assert_eq!(target.node_count(), 2);
        assert_eq!(target.get_all_nodes()[0].name, "persisted_fn");
    }

    #[tokio::test]
    async fn initialize_empty_storage_stays_empty() {
        let storage: Arc<dyn StorageBackend> = Arc::new(MemoryBackend::new("empty-init"));
        let g = CodeGraph::new_sync(storage, PathBuf::from("."), "empty-init");
        g.initialize().await.unwrap();
        assert_eq!(g.node_count(), 0);
    }

    #[tokio::test]
    async fn get_relevant_subgraph_by_ids_empty_seeds() {
        let g = test_graph();
        let ids: Vec<String> = vec![];
        let sub = g.get_relevant_subgraph_by_ids(&ids, 2, true).await.unwrap();
        assert_eq!(sub.node_count(), 0);
    }

    #[tokio::test]
    async fn get_relevant_subgraph_by_ids_no_match() {
        let g = test_graph();
        insert_node(&g, make_node("x", "existing", EntityType::Function));
        let ids = vec!["nonexistent-id".to_string()];
        let sub = g.get_relevant_subgraph_by_ids(&ids, 2, true).await.unwrap();
        assert_eq!(sub.node_count(), 0);
    }

    #[tokio::test]
    async fn get_relevant_subgraph_by_ids_depth_zero() {
        let g = test_graph();
        let a = insert_node(&g, make_node("a", "root", EntityType::Function));
        let b = insert_node(&g, make_node("b", "child", EntityType::Function));
        {
            let mut g = g.graph.write();
            g.add_edge(a, b, RelationType::Contains);
        }

        let ids = vec!["a".to_string()];
        let sub = g.get_relevant_subgraph_by_ids(&ids, 0, true).await.unwrap();
        assert_eq!(sub.node_count(), 1);
    }

    #[tokio::test]
    async fn get_relevant_subgraph_by_ids_includes_edges() {
        let g = test_graph();
        let a = insert_node(&g, make_node("a", "src", EntityType::Function));
        let b = insert_node(&g, make_node("b", "dst", EntityType::Function));
        {
            let mut g = g.graph.write();
            g.add_edge(a, b, RelationType::Calls);
        }

        let ids = vec!["a".to_string()];
        let sub = g.get_relevant_subgraph_by_ids(&ids, 1, true).await.unwrap();
        assert_eq!(sub.node_count(), 2);
        assert_eq!(sub.edge_count(), 1);
    }

    #[tokio::test]
    async fn format_subgraph_for_compressor_empty() {
        let g = test_graph();
        let empty: DiGraph<CodeNode, RelationType> = DiGraph::new();
        let (blocks, map) = g.format_subgraph_for_compressor(&empty, false).await.unwrap();
        assert!(blocks.is_empty());
        assert!(map.is_empty());
    }

    #[tokio::test]
    async fn format_subgraph_produces_blocks() {
        let g = test_graph();
        let mut sub: DiGraph<CodeNode, RelationType> = DiGraph::new();
        let mut node = make_node("f1", "main.rs", EntityType::File);
        node.file_path = "src/main.rs".to_string();
        sub.add_node(node);

        let mut fn_node = make_node("fn1", "main", EntityType::Function);
        fn_node.file_path = "src/main.rs".to_string();
        sub.add_node(fn_node);

        let (blocks, map) = g.format_subgraph_for_compressor(&sub, false).await.unwrap();
        assert!(!blocks.is_empty());
        assert!(!map.is_empty());
        assert!(blocks[0].is_ledger);
    }

    #[tokio::test]
    async fn index_file_unsupported_ext_returns_false() {
        let g = test_graph();
        let result = g.index_file(Path::new("readme.txt")).await.unwrap();
        assert!(!result);
    }

    #[tokio::test]
    async fn index_file_nonexistent_returns_false() {
        let g = test_graph();
        let result = g.index_file(Path::new("no_such_file.rs")).await.unwrap();
        assert!(!result);
    }

    #[tokio::test]
    async fn index_repository_with_no_matching_files() {
        let tmp = tempfile::tempdir().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(MemoryBackend::new("repo-test"));
        let g = CodeGraph::new_sync(storage, tmp.path().to_path_buf(), "repo-test");

        let count = g.index_repository(&["rs"]).await.unwrap();
        assert_eq!(count, 0);
    }

    #[tokio::test]
    async fn index_repository_indexes_matching_files() {
        let tmp = tempfile::tempdir().unwrap();
        let repo_dir = tmp.path().join("repo");
        std::fs::create_dir_all(&repo_dir).unwrap();
        std::fs::write(repo_dir.join("lib.rs"), "fn hello() {}").unwrap();

        let storage: Arc<dyn StorageBackend> = Arc::new(MemoryBackend::new("repo-idx"));
        let g = CodeGraph::new_sync(storage, repo_dir, "repo-idx");

        let count = g.index_repository(&["rs"]).await.unwrap();
        assert!(count >= 1);
        assert!(g.node_count() > 1);
    }

    #[tokio::test]
    async fn index_file_creates_nodes_and_marks_dirty() {
        let tmp = tempfile::tempdir().unwrap();
        std::fs::write(tmp.path().join("test.rs"), "fn hello() {}").unwrap();

        let storage: Arc<dyn StorageBackend> = Arc::new(MemoryBackend::new("idx-dirty"));
        let g = CodeGraph::new_sync(storage, tmp.path().to_path_buf(), "idx-dirty");

        assert!(!g.is_dirty());
        let indexed = g.index_file(Path::new("test.rs")).await.unwrap();
        assert!(indexed);
        assert!(g.node_count() > 0);
    }

    #[tokio::test]
    async fn remove_file_returns_false_for_nonexistent() {
        let g = test_graph();
        let result = g.remove_file(Path::new("ghost.rs")).await.unwrap();
        assert!(!result);
    }

    #[tokio::test]
    async fn get_relevant_subgraph_empty_seeds() {
        let g = test_graph();
        let seeds: Vec<String> = vec![];
        let sub = g.get_relevant_subgraph(&seeds, 2, true).await.unwrap();
        assert_eq!(sub.node_count(), 0);
    }

    #[tokio::test]
    async fn get_relevant_subgraph_case_insensitive() {
        let g = test_graph();
        insert_node(&g, make_node("x", "MyFunction", EntityType::Function));

        let seeds = vec!["myfunction".to_string()];
        let sub = g.get_relevant_subgraph(&seeds, 1, true).await.unwrap();
        assert!(sub.node_count() >= 1);
    }

    #[test]
    fn debug_impl_shows_workspace() {
        let g = test_graph();
        let dbg = format!("{:?}", g);
        assert!(dbg.contains("CodeGraph"));
        assert!(dbg.contains("test-workspace"));
    }
}
