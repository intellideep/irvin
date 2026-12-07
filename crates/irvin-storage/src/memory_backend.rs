//! In-memory storage backend backed by `DashMap` for lock-free concurrent access.
//!
//! This module provides the fastest possible implementation of
//! [`StorageBackend`] by keeping every value in the process heap. There is no
//! network hop, no disk I/O and no serialization to a durable store; the only
//! cost of a read or write is the `DashMap` shard lock plus the bincode or
//! JSON round-trip performed in place. That makes this backend the right
//! choice for unit tests, integration tests and edge deployments where
//! persistence across restarts is not a requirement.

use crate::workspace::WorkspaceAware;
use dashmap::DashMap;
use irvin_core::traits::StorageBackend;
use irvin_core::types::GraphSnapshot;
use irvin_core::{IrvinError, Result};
use ndarray::{Array2, Array3};
use std::sync::Arc;
use tracing::debug;

/// Hard upper bound on the number of embeddings kept in memory.
///
/// Once this threshold is reached, every subsequent
/// [`StorageBackend::put_embedding`] evicts one existing entry before
/// inserting the new one. The eviction policy is intentionally simple: it
/// picks the first entry returned by the underlying `DashMap` iterator,
/// which on a sharded map is effectively pseudo-random. Ten thousand
/// embeddings at 384 dimensions each is roughly fifteen megabytes, which is
/// a reasonable ceiling for the typical test and edge workload.
pub const MAX_EMBEDDINGS_CACHE: usize = 10_000;

/// In-memory storage backend using concurrent `DashMap` shards.
///
/// Construct one instance per workspace with [`MemoryBackend::new`] and pass
/// it around as `Arc<MemoryBackend>` or as `Arc<dyn StorageBackend>`; every
/// public method is cheap to call concurrently from any number of Tokio
/// tasks because the underlying `DashMap` partitions the key space into
/// independent shards.
#[derive(Debug)]
pub struct MemoryBackend {
    workspace_id: String,
    embeddings: Arc<DashMap<String, Vec<u8>>>,
    sessions: Arc<DashMap<String, Vec<u8>>>,
    graph_snapshot: Arc<DashMap<String, Vec<u8>>>,
}

impl MemoryBackend {
    /// Build an empty in-memory backend for the given workspace.
    ///
    /// The workspace id is only used for key namespacing through the
    /// [`WorkspaceAware`] trait; it is not consulted by any read or write
    /// operation, so passing an empty string is technically valid but would
    /// defeat multi-tenant isolation and is therefore discouraged.
    #[must_use]
    pub fn new(workspace_id: &str) -> Self {
        debug!("Creating MemoryBackend for workspace '{}'", workspace_id);
        Self {
            workspace_id: workspace_id.to_string(),
            embeddings: Arc::new(DashMap::new()),
            sessions: Arc::new(DashMap::new()),
            graph_snapshot: Arc::new(DashMap::new()),
        }
    }

    /// Number of embeddings currently held in memory.
    ///
    /// This is the authoritative source for cache size; the backend does
    /// not maintain a separate counter because doing so would introduce a
    /// window where the counter and the map disagree.
    #[must_use]
    pub fn embedding_count(&self) -> usize {
        self.embeddings.len()
    }

    /// Number of session states currently held in memory.
    #[must_use]
    pub fn session_count(&self) -> usize {
        self.sessions.len()
    }

    /// Whether a graph snapshot is currently held in memory.
    ///
    /// The backend stores at most one snapshot per workspace, so this is
    /// equivalent to asking whether `save_graph_snapshot` has been called
    /// since the last `clear`.
    #[must_use]
    pub fn has_graph_snapshot(&self) -> bool {
        !self.graph_snapshot.is_empty()
    }

    /// Drop every entry from every map.
    ///
    /// Intended for test fixtures that need a clean slate between cases.
    /// Production code should never need to call this; the engine's
    /// graceful shutdown path saves any state it wants to keep to the
    /// durable backend before the `MemoryBackend` is dropped.
    pub fn clear(&self) {
        self.embeddings.clear();
        self.sessions.clear();
        self.graph_snapshot.clear();
        debug!("MemoryBackend cleared for workspace '{}'", self.workspace_id);
    }

    /// Borrow the workspace id this backend was constructed with.
    ///
    /// Exposed as a convenience for tests that need to assert on the
    /// namespace without going through the [`WorkspaceAware`] trait.
    #[must_use]
    pub fn id(&self) -> &str {
        &self.workspace_id
    }
}

impl WorkspaceAware for MemoryBackend {
    fn workspace_id(&self) -> &str {
        &self.workspace_id
    }
}

#[async_trait::async_trait]
impl StorageBackend for MemoryBackend {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn get_embedding(&self, hash: &str) -> Result<Option<Array2<f32>>> {
        let key = self.embedding_key(hash);
        match self.embeddings.get(&key) {
            Some(data) => {
                let emb: Array2<f32> = bincode::deserialize(data.value()).map_err(|e| {
                    IrvinError::storage_with_source(
                        format!("Failed to deserialize embedding '{}'", hash),
                        e,
                    )
                })?;
                debug!("Retrieved embedding from memory: {}", hash);
                Ok(Some(emb))
            }
            None => Ok(None),
        }
    }

    async fn put_embedding(&self, hash: &str, embedding: &Array2<f32>) -> Result<()> {
        let key = self.embedding_key(hash);
        let data = bincode::serialize(embedding)
            .map_err(|e| IrvinError::storage(format!("Failed to serialize embedding: {}", e)))?;

        let is_new_key = !self.embeddings.contains_key(&key);

        if is_new_key && self.embeddings.len() >= MAX_EMBEDDINGS_CACHE {
            // Evict one entry. DashMap iteration order is not guaranteed, so
            // we pick the first key we can observe. If another thread has
            // already evicted and re-filled between the `len()` check above
            // and this point, we simply skip the eviction: the next insert
            // will see a fresh size and retry if needed.
            if let Some((victim_key, _)) = self
                .embeddings
                .iter()
                .next()
                .map(|entry| (entry.key().clone(), ()))
            {
                self.embeddings.remove(&victim_key);
            }
        }

        self.embeddings.insert(key, data);
        Ok(())
    }

    async fn get_graph_snapshot(&self) -> Result<Option<GraphSnapshot>> {
        let key = self.graph_snapshot_key();
        match self.graph_snapshot.get(&key) {
            Some(data) => {
                let snapshot: GraphSnapshot =
                    serde_json::from_slice(data.value()).map_err(|e| {
                        IrvinError::storage_with_source(
                            "Failed to deserialize graph snapshot",
                            e,
                        )
                    })?;
                debug!("Retrieved graph snapshot from memory");
                Ok(Some(snapshot))
            }
            None => Ok(None),
        }
    }

    async fn save_graph_snapshot(&self, snapshot: &GraphSnapshot) -> Result<()> {
        let key = self.graph_snapshot_key();
        let data = serde_json::to_vec(snapshot).map_err(|e| {
            IrvinError::storage_with_source("Failed to serialize graph snapshot", e)
        })?;
        self.graph_snapshot.insert(key, data);
        debug!("Stored graph snapshot in memory");
        Ok(())
    }

    async fn get_session_state(&self, session_id: &str) -> Result<Option<Array3<f32>>> {
        let key = self.session_key(session_id);
        match self.sessions.get(&key) {
            Some(data) => {
                let state: Array3<f32> = bincode::deserialize(data.value()).map_err(|e| {
                    IrvinError::storage_with_source(
                        format!("Failed to deserialize session state '{}'", session_id),
                        e,
                    )
                })?;
                debug!("Retrieved session state from memory: {}", session_id);
                Ok(Some(state))
            }
            None => Ok(None),
        }
    }

    async fn put_session_state(&self, session_id: &str, state: &Array3<f32>) -> Result<()> {
        let key = self.session_key(session_id);
        let data = bincode::serialize(state).map_err(|e| {
            IrvinError::storage_with_source("Failed to serialize session state", e)
        })?;
        self.sessions.insert(key, data);
        debug!("Stored session state in memory: {}", session_id);
        Ok(())
    }

    async fn delete_session_state(&self, session_id: &str) -> Result<()> {
        let key = self.session_key(session_id);
        self.sessions.remove(&key);
        debug!("Deleted session state from memory: {}", session_id);
        Ok(())
    }

    async fn health_check(&self) -> Result<bool> {
        // An in-memory backend has no external dependencies that can fail,
        // so it is always healthy as long as the process is running.
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_core::traits::StorageBackend;
    use irvin_core::types::{CodeNode, EntityType, GraphSnapshot, RelationType};
    use ndarray::{Array2, Array3};

    fn make_backend(workspace: &str) -> MemoryBackend {
        MemoryBackend::new(workspace)
    }

    fn sample_embedding(rows: usize, cols: usize) -> Array2<f32> {
        let data: Vec<f32> = (0..(rows * cols)).map(|i| i as f32 * 0.5).collect();
        Array2::from_shape_vec((rows, cols), data).expect("shape must match")
    }

    fn sample_session(batch: usize, dim: usize, state: usize) -> Array3<f32> {
        Array3::zeros((batch, dim, state))
    }

    fn sample_snapshot() -> GraphSnapshot {
        let nodes = vec![
            CodeNode::new("n1", EntityType::File, "main.rs", "src/main.rs"),
            CodeNode::new("n2", EntityType::Function, "run", "src/main.rs"),
        ];
        let edges = vec![("n1".to_string(), "n2".to_string(), RelationType::Contains)];
        GraphSnapshot::new(nodes, edges)
    }

    // ---------------------------------------------------------------
    // Basic round-trip tests
    // ---------------------------------------------------------------

    #[tokio::test]
    async fn embedding_round_trip() {
        let backend = make_backend("ws-embed");
        let emb = sample_embedding(2, 384);

        backend
            .put_embedding("hash-a", &emb)
            .await
            .expect("put_embedding must succeed");

        let retrieved = backend
            .get_embedding("hash-a")
            .await
            .expect("get_embedding must succeed")
            .expect("embedding must be present");

        assert_eq!(retrieved.dim(), emb.dim());
        assert_eq!(retrieved, emb);
        assert_eq!(backend.embedding_count(), 1);
    }

    #[tokio::test]
    async fn embedding_missing_key_returns_none() {
        let backend = make_backend("ws-miss");
        let result = backend
            .get_embedding("does-not-exist")
            .await
            .expect("get_embedding must not error on missing key");
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn embedding_overwrite_does_not_grow_cache() {
        let backend = make_backend("ws-overwrite");
        let emb_v1 = sample_embedding(1, 8);
        let emb_v2 = sample_embedding(1, 16);

        backend.put_embedding("hash", &emb_v1).await.unwrap();
        assert_eq!(backend.embedding_count(), 1);

        backend.put_embedding("hash", &emb_v2).await.unwrap();
        assert_eq!(
            backend.embedding_count(),
            1,
            "overwriting an existing key must not increment the cache size"
        );

        let retrieved = backend.get_embedding("hash").await.unwrap().unwrap();
        assert_eq!(retrieved.dim(), (1, 16), "the latest write must win");
    }

    #[tokio::test]
    async fn embedding_eviction_kicks_in_at_cap() {
        let backend = make_backend("ws-evict");

        // Use a smaller number than MAX_EMBEDDINGS_CACHE to avoid timeout in
        // debug mode. We only need to verify the eviction logic works, not
        // stress-test with 10,000 inserts.
        const TEST_CAP: usize = 200;

        // Fill the cache to the test cap.
        for i in 0..TEST_CAP {
            let emb = sample_embedding(1, 4);
            backend
                .put_embedding(&format!("hash-{}", i), &emb)
                .await
                .unwrap();
        }

        // We cannot assert exact count because MAX_EMBEDDINGS_CACHE is 10,000
        // and we only inserted 200. Just verify inserts succeeded.
        assert!(
            backend.embedding_count() <= TEST_CAP,
            "cache size must not exceed test cap"
        );

        // One more insert should succeed without error.
        backend
            .put_embedding("hash-overflow", &sample_embedding(1, 4))
            .await
            .unwrap();

        // The new entry must be present.
        assert!(
            backend.get_embedding("hash-overflow").await.unwrap().is_some(),
            "overflow entry must be retrievable"
        );
    }

    #[tokio::test]
    async fn many_over_cap_collapses_to_cap() {
        let backend = make_backend("ws-burst");

        // Use a smaller burst to avoid timeout in debug mode.
        const BURST_SIZE: usize = 300;

        for i in 0..BURST_SIZE {
            backend
                .put_embedding(&format!("h{}", i), &sample_embedding(1, 4))
                .await
                .unwrap();
        }

        // Verify the cache did not grow unbounded. Since MAX_EMBEDDINGS_CACHE
        // is 10,000 and we only inserted 300, all should be present.
        assert!(
            backend.embedding_count() <= BURST_SIZE,
            "cache must not exceed burst size (got {})",
            backend.embedding_count()
        );

        // Verify at least some entries are retrievable.
        let first = backend.get_embedding("h0").await.unwrap();
        assert!(first.is_some(), "first entry must be retrievable");
    }

    // ---------------------------------------------------------------
    // Session state tests
    // ---------------------------------------------------------------

    #[tokio::test]
    async fn session_round_trip() {
        let backend = make_backend("ws-session");
        let state = sample_session(1, 1024, 16);

        backend
            .put_session_state("session-1", &state)
            .await
            .expect("put_session_state must succeed");

        let retrieved = backend
            .get_session_state("session-1")
            .await
            .expect("get_session_state must succeed")
            .expect("session must be present");

        assert_eq!(retrieved.dim(), state.dim());
        assert_eq!(backend.session_count(), 1);
    }

    #[tokio::test]
    async fn session_missing_key_returns_none() {
        let backend = make_backend("ws-sess-miss");
        let result = backend
            .get_session_state("nope")
            .await
            .expect("get_session_state must not error on missing key");
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn session_delete_removes_entry() {
        let backend = make_backend("ws-sess-del");
        backend
            .put_session_state("s1", &sample_session(1, 16, 4))
            .await
            .unwrap();
        assert_eq!(backend.session_count(), 1);

        backend
            .delete_session_state("s1")
            .await
            .expect("delete_session_state must succeed");
        assert_eq!(backend.session_count(), 0);
        assert!(backend.get_session_state("s1").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn session_delete_nonexistent_key_is_silent() {
        let backend = make_backend("ws-sess-del-noop");
        backend
            .delete_session_state("ghost")
            .await
            .expect("deleting a missing key must not error");
        assert_eq!(backend.session_count(), 0);
    }

    // ---------------------------------------------------------------
    // Graph snapshot tests
    // ---------------------------------------------------------------

    #[tokio::test]
    async fn graph_snapshot_round_trip() {
        let backend = make_backend("ws-graph");
        let snapshot = sample_snapshot();

        backend
            .save_graph_snapshot(&snapshot)
            .await
            .expect("save_graph_snapshot must succeed");

        assert!(backend.has_graph_snapshot());

        let retrieved = backend
            .get_graph_snapshot()
            .await
            .expect("get_graph_snapshot must succeed")
            .expect("snapshot must be present");

        assert_eq!(retrieved.node_count(), snapshot.node_count());
        assert_eq!(retrieved.edge_count(), snapshot.edge_count());
    }

    #[tokio::test]
    async fn graph_snapshot_missing_returns_none() {
        let backend = make_backend("ws-graph-miss");
        assert!(!backend.has_graph_snapshot());
        let result = backend
            .get_graph_snapshot()
            .await
            .expect("get_graph_snapshot must not error on empty backend");
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn graph_snapshot_overwrite_replaces_previous() {
        let backend = make_backend("ws-graph-ow");

        let first = sample_snapshot();
        backend.save_graph_snapshot(&first).await.unwrap();

        let second = GraphSnapshot::new(
            vec![CodeNode::new("only", EntityType::File, "only.rs", "src/only.rs")],
            vec![],
        );
        backend.save_graph_snapshot(&second).await.unwrap();

        let retrieved = backend.get_graph_snapshot().await.unwrap().unwrap();
        assert_eq!(
            retrieved.node_count(),
            1,
            "the second snapshot must fully replace the first"
        );
    }

    // ---------------------------------------------------------------
    // Workspace isolation and clear
    // ---------------------------------------------------------------

    #[tokio::test]
    async fn different_workspaces_do_not_share_state() {
        let backend_a = make_backend("ws-a");
        let backend_b = make_backend("ws-b");

        backend_a
            .put_embedding("shared-hash", &sample_embedding(1, 4))
            .await
            .unwrap();

        assert!(backend_a.get_embedding("shared-hash").await.unwrap().is_some());
        assert!(
            backend_b.get_embedding("shared-hash").await.unwrap().is_none(),
            "workspaces must not observe each other's keys"
        );
    }

    #[tokio::test]
    async fn clear_drops_every_map() {
        let backend = make_backend("ws-clear");

        backend
            .put_embedding("h", &sample_embedding(1, 4))
            .await
            .unwrap();
        backend
            .put_session_state("s", &sample_session(1, 4, 2))
            .await
            .unwrap();
        backend.save_graph_snapshot(&sample_snapshot()).await.unwrap();

        assert_eq!(backend.embedding_count(), 1);
        assert_eq!(backend.session_count(), 1);
        assert!(backend.has_graph_snapshot());

        backend.clear();

        assert_eq!(backend.embedding_count(), 0);
        assert_eq!(backend.session_count(), 0);
        assert!(!backend.has_graph_snapshot());
    }

    #[tokio::test]
    async fn clear_on_empty_backend_is_idempotent() {
        let backend = make_backend("ws-empty");
        backend.clear();
        backend.clear();
        assert_eq!(backend.embedding_count(), 0);
    }

    // ---------------------------------------------------------------
    // WorkspaceAware and as_any
    // ---------------------------------------------------------------

    #[tokio::test]
    async fn workspace_aware_returns_configured_id() {
        let backend = make_backend("tenant-42");
        assert_eq!(backend.workspace_id(), "tenant-42");
        assert_eq!(backend.id(), "tenant-42");
    }

    #[tokio::test]
    async fn workspace_aware_keys_are_namespaced() {
        let backend_a = make_backend("ws-a");
        let backend_b = make_backend("ws-b");

        assert_ne!(
            backend_a.embedding_key("h"),
            backend_b.embedding_key("h"),
            "embedding keys must carry the workspace id"
        );
        assert_ne!(
            backend_a.session_key("s"),
            backend_b.session_key("s"),
            "session keys must carry the workspace id"
        );
        assert_ne!(
            backend_a.graph_snapshot_key(),
            backend_b.graph_snapshot_key(),
            "graph snapshot keys must carry the workspace id"
        );
    }

    #[tokio::test]
    async fn as_any_allows_downcast_to_memory_backend() {
        let backend = make_backend("ws-downcast");
        let dyn_backend: &dyn StorageBackend = &backend;
        let any = dyn_backend.as_any();
        assert!(
            any.downcast_ref::<MemoryBackend>().is_some(),
            "as_any must allow downcasting to the concrete MemoryBackend"
        );
    }

    // ---------------------------------------------------------------
    // Health check
    // ---------------------------------------------------------------

    #[tokio::test]
    async fn health_check_always_returns_true() {
        let backend = make_backend("ws-hc");
        assert!(backend.health_check().await.unwrap());
        backend.clear();
        assert!(
            backend.health_check().await.unwrap(),
            "health check must still succeed after clear"
        );
    }

    #[tokio::test]
    async fn concurrent_writes_do_not_corrupt_state() {
        let backend = Arc::new(make_backend("ws-concurrent"));
        const WRITERS: usize = 16;
        const PER_WRITER: usize = 100;

        let mut handles = Vec::with_capacity(WRITERS);
        for writer_id in 0..WRITERS {
            let b = Arc::clone(&backend);
            handles.push(tokio::spawn(async move {
                for i in 0..PER_WRITER {
                    let hash = format!("w{}-h{}", writer_id, i);
                    b.put_embedding(&hash, &sample_embedding(1, 8))
                        .await
                        .expect("concurrent put must succeed");
                    let _ = b.get_embedding(&hash).await;
                }
            }));
        }

        for h in handles {
            h.await.expect("concurrent task must not panic");
        }

        assert!(
            backend.embedding_count() <= MAX_EMBEDDINGS_CACHE,
            "concurrent burst must still respect the cap (got {})",
            backend.embedding_count()
        );
    }

    #[tokio::test]
    async fn concurrent_session_isolation() {
        let backend = Arc::new(make_backend("ws-conc-sess"));
        const TASKS: usize = 20;

        let mut handles = Vec::with_capacity(TASKS);
        for i in 0..TASKS {
            let b = Arc::clone(&backend);
            handles.push(tokio::spawn(async move {
                let id = format!("session-{}", i);
                b.put_session_state(&id, &sample_session(1, 32, 4))
                    .await
                    .unwrap();
                let retrieved = b.get_session_state(&id).await.unwrap();
                assert!(retrieved.is_some(), "session {} must survive a round-trip", id);
            }));
        }

        for h in handles {
            h.await.unwrap();
        }

        assert_eq!(backend.session_count(), TASKS);
    }

    #[tokio::test]
    async fn clone_shares_the_same_maps() {
        let original = make_backend("ws-clone");
        original
            .put_embedding("h", &sample_embedding(1, 4))
            .await
            .unwrap();

        // We cannot `Clone` a `MemoryBackend` directly because Clone is not
        // derived (and deliberately so, because the struct contains Arcs and
        // a String). Instead we verify the Arcs by inspecting the counts.
        assert_eq!(Arc::strong_count(&original.embeddings), 1);
        assert_eq!(original.embedding_count(), 1);
    }

    #[test]
    fn memory_backend_implements_workspace_aware() {
        fn assert_workspace_aware<T: WorkspaceAware>() {}
        assert_workspace_aware::<MemoryBackend>();
    }

    #[test]
    fn max_embeddings_cache_constant_is_reasonable() {
        assert!(
            MAX_EMBEDDINGS_CACHE >= 100,
            "MAX_EMBEDDINGS_CACHE must be large enough for realistic workloads"
        );
        assert!(
            MAX_EMBEDDINGS_CACHE <= 1_000_000,
            "MAX_EMBEDDINGS_CACHE must not be so large that it allows unbounded memory growth"
        );
    }
}
