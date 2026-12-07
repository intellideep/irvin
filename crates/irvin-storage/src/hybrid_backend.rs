//! Hybrid storage backend that combines an in-memory cache with a Redis persistent store.
//!
//! This module implements a two-tier caching strategy where Redis serves as the authoritative
//! source of truth and the in-memory cache provides sub-microsecond access to hot data. The
//! backend uses a write-through strategy for writes and a read-through strategy for reads,
//! ensuring consistency while maximizing performance.

use crate::memory_backend::MemoryBackend;
use crate::redis_backend::RedisBackend;
use crate::workspace::WorkspaceAware;
use irvin_core::traits::StorageBackend;
use irvin_core::Result;
use irvin_core::types::GraphSnapshot;
use ndarray::{Array2, Array3};
use std::sync::Arc;
use tracing::{debug, warn};

/// Hybrid storage backend with in-memory cache and Redis persistent store.
///
/// This backend implements a two-tier caching strategy where Redis serves as the source of
/// truth and the in-memory cache provides fast access to frequently used data. All writes
/// go to Redis first, then to the in-memory cache. All reads check the in-memory cache first,
/// then fall back to Redis and populate the cache on hits.
#[derive(Debug)]
pub struct HybridBackend {
    /// In-memory cache layer providing sub-microsecond access to hot data.
    l1: Arc<MemoryBackend>,
    /// Redis persistent store serving as the authoritative source of truth.
    l2: Arc<RedisBackend>,
}

impl HybridBackend {
    /// Creates a new hybrid backend with the specified Redis instance and workspace isolation.
    ///
    /// The workspace identifier ensures that the in-memory cache is isolated per workspace,
    /// preventing cross-contamination between different projects or tenants.
    #[must_use]
    pub fn new(l2: RedisBackend, workspace_id: &str) -> Self {
        let l1 = Arc::new(MemoryBackend::new(workspace_id));
        let l2 = Arc::new(l2);

        debug!("HybridBackend initialized for workspace '{}' (L2-first write-through)", workspace_id);

        Self { l1, l2 }
    }

    /// Returns a reference to the in-memory cache layer.
    #[must_use]
    pub fn l1(&self) -> &MemoryBackend {
        &self.l1
    }

    /// Returns a reference to the Redis persistent store.
    #[must_use]
    pub fn l2(&self) -> &RedisBackend {
        &self.l2
    }

    /// Clears all data from the in-memory cache without affecting Redis.
    ///
    /// This method is useful for forcing cache invalidation when you know the Redis data
    /// has changed externally, or when you need to free memory without losing persistent data.
    pub fn clear_l1(&self) {
        self.l1.clear();
        debug!("L1 cache cleared (L2 unaffected)");
    }
}

impl WorkspaceAware for HybridBackend {
    fn workspace_id(&self) -> &str {
        self.l1.workspace_id()
    }
}

#[async_trait::async_trait]
impl StorageBackend for HybridBackend {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn get_embedding(&self, hash: &str) -> Result<Option<Array2<f32>>> {
        if let Some(emb) = self.l1.get_embedding(hash).await? {
            debug!("L1 cache hit for embedding: {}", hash);
            return Ok(Some(emb));
        }

        debug!("L1 cache miss for embedding: {}, checking L2", hash);
        if let Some(emb) = self.l2.get_embedding(hash).await? {
            if let Err(e) = self.l1.put_embedding(hash, &emb).await {
                warn!("Failed to populate L1 cache for embedding {}: {}", hash, e);
            }
            return Ok(Some(emb));
        }

        Ok(None)
    }

    async fn put_embedding(&self, hash: &str, embedding: &Array2<f32>) -> Result<()> {
        self.l2.put_embedding(hash, embedding).await?;

        if let Err(e) = self.l1.put_embedding(hash, embedding).await {
            warn!("Failed to populate L1 cache for embedding {} (L2 succeeded): {}", hash, e);
        }

        Ok(())
    }

    async fn get_graph_snapshot(&self) -> Result<Option<GraphSnapshot>> {
        if let Some(snapshot) = self.l1.get_graph_snapshot().await? {
            debug!("L1 cache hit for graph snapshot");
            return Ok(Some(snapshot));
        }

        debug!("L1 cache miss for graph snapshot, checking L2");
        if let Some(snapshot) = self.l2.get_graph_snapshot().await? {
            if let Err(e) = self.l1.save_graph_snapshot(&snapshot).await {
                warn!("Failed to populate L1 cache for graph snapshot: {}", e);
            }
            return Ok(Some(snapshot));
        }

        Ok(None)
    }

    async fn save_graph_snapshot(&self, snapshot: &GraphSnapshot) -> Result<()> {
        self.l2.save_graph_snapshot(snapshot).await?;

        if let Err(e) = self.l1.save_graph_snapshot(snapshot).await {
            warn!("Failed to populate L1 cache for graph snapshot (L2 succeeded): {}", e);
        }

        Ok(())
    }

    async fn get_session_state(&self, session_id: &str) -> Result<Option<Array3<f32>>> {
        if let Some(state) = self.l1.get_session_state(session_id).await? {
            debug!("L1 cache hit for session state: {}", session_id);
            return Ok(Some(state));
        }

        debug!("L1 cache miss for session state: {}, checking L2", session_id);
        if let Some(state) = self.l2.get_session_state(session_id).await? {
            if let Err(e) = self.l1.put_session_state(session_id, &state).await {
                warn!("Failed to populate L1 cache for session state {}: {}", session_id, e);
            }
            return Ok(Some(state));
        }

        Ok(None)
    }

    async fn put_session_state(&self, session_id: &str, state: &Array3<f32>) -> Result<()> {
        self.l2.put_session_state(session_id, state).await?;

        if let Err(e) = self.l1.put_session_state(session_id, state).await {
            warn!("Failed to populate L1 cache for session state {} (L2 succeeded): {}", session_id, e);
        }

        Ok(())
    }

    async fn delete_session_state(&self, session_id: &str) -> Result<()> {
        self.l2.delete_session_state(session_id).await?;

        if let Err(e) = self.l1.delete_session_state(session_id).await {
            warn!("Failed to delete session state from L1 {} (L2 succeeded): {}", session_id, e);
        }

        Ok(())
    }

    async fn health_check(&self) -> Result<bool> {
        let l1_healthy = self.l1.health_check().await?;

        let l2_healthy = match self.l2.health_check().await {
            Ok(healthy) => healthy,
            Err(e) => {
                warn!("L2 (Redis) health check failed: {}", e);
                false
            }
        };

        debug!("HybridBackend health: L1={}, L2={}", l1_healthy, l2_healthy);

        Ok(l1_healthy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::redis_backend::TtlConfig;
    use irvin_core::types::{CodeNode, EntityType, RelationType};

    fn requires_redis() -> bool {
        std::env::var("IRVIN_TEST_REDIS_URL").is_ok()
    }

    fn redis_url() -> String {
        std::env::var("IRVIN_TEST_REDIS_URL")
            .unwrap_or_else(|_| "redis://127.0.0.1:6379".to_string())
    }

    async fn create_test_backend() -> Option<HybridBackend> {
        if !requires_redis() {
            return None;
        }

        let redis = RedisBackend::new(&redis_url(), "test-workspace", TtlConfig::default())
            .await
            .ok()?;

        Some(HybridBackend::new(redis, "test-workspace"))
    }

    #[test]
    fn workspace_aware_trait_implementation() {
        fn assert_workspace_aware<T: WorkspaceAware>() {}
        assert_workspace_aware::<HybridBackend>();
    }

    #[test]
    fn debug_trait_implementation() {
        fn assert_debug<T: std::fmt::Debug>() {}
        assert_debug::<HybridBackend>();
    }

    #[tokio::test]
    #[ignore = "Requires Redis server - run with IRVIN_TEST_REDIS_URL=redis://localhost:6379"]
    async fn read_through_l1_miss_l2_hit() {
        let backend = create_test_backend().await.expect("Redis required");

        let embedding = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let hash = "test-embedding-read-through";

        backend.put_embedding(hash, &embedding).await.unwrap();

        backend.clear_l1();

        let result = backend.get_embedding(hash).await.unwrap();
        assert!(result.is_some(), "Should retrieve from L2 after L1 miss");

        let retrieved = result.unwrap();
        assert_eq!(retrieved, embedding);
    }

    #[tokio::test]
    #[ignore = "Requires Redis server - run with IRVIN_TEST_REDIS_URL=redis://localhost:6379"]
    async fn read_through_l1_hit() {
        let backend = create_test_backend().await.expect("Redis required");

        let embedding = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let hash = "test-embedding-l1-hit";

        backend.put_embedding(hash, &embedding).await.unwrap();

        let result = backend.get_embedding(hash).await.unwrap();
        assert!(result.is_some(), "Should retrieve from L1 cache");

        let retrieved = result.unwrap();
        assert_eq!(retrieved, embedding);
    }

    #[tokio::test]
    #[ignore = "Requires Redis server - run with IRVIN_TEST_REDIS_URL=redis://localhost:6379"]
    async fn read_through_l1_miss_l2_miss() {
        let backend = create_test_backend().await.expect("Redis required");

        let result = backend.get_embedding("nonexistent-hash").await.unwrap();
        assert!(result.is_none(), "Should return None when not in L1 or L2");
    }

    #[tokio::test]
    #[ignore = "Requires Redis server - run with IRVIN_TEST_REDIS_URL=redis://localhost:6379"]
    async fn write_through_l2_first() {
        let backend = create_test_backend().await.expect("Redis required");

        let embedding = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let hash = "test-write-through";

        backend.put_embedding(hash, &embedding).await.unwrap();

        backend.clear_l1();

        let result = backend.l2().get_embedding(hash).await.unwrap();
        assert!(result.is_some(), "Data should be in L2 (Redis)");
        assert_eq!(result.unwrap(), embedding);
    }

    #[tokio::test]
    #[ignore = "Requires Redis server - run with IRVIN_TEST_REDIS_URL=redis://localhost:6379"]
    async fn write_through_populates_l1() {
        let backend = create_test_backend().await.expect("Redis required");

        let embedding = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let hash = "test-write-populates-l1";

        backend.put_embedding(hash, &embedding).await.unwrap();

        let result = backend.l1().get_embedding(hash).await.unwrap();
        assert!(result.is_some(), "L1 should be populated after write");
        assert_eq!(result.unwrap(), embedding);
    }

    #[tokio::test]
    #[ignore = "Requires Redis server - run with IRVIN_TEST_REDIS_URL=redis://localhost:6379"]
    async fn session_state_read_through() {
        let backend = create_test_backend().await.expect("Redis required");

        let state = Array3::from_shape_vec((2, 2, 2), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
        let session_id = "test-session-read-through";

        backend.put_session_state(session_id, &state).await.unwrap();

        backend.clear_l1();

        let result = backend.get_session_state(session_id).await.unwrap();
        assert!(result.is_some());
        assert_eq!(result.unwrap(), state);
    }

    #[tokio::test]
    #[ignore = "Requires Redis server - run with IRVIN_TEST_REDIS_URL=redis://localhost:6379"]
    async fn session_state_delete() {
        let backend = create_test_backend().await.expect("Redis required");

        let state = Array3::from_shape_vec((2, 2, 2), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();
        let session_id = "test-session-delete";

        backend.put_session_state(session_id, &state).await.unwrap();

        backend.delete_session_state(session_id).await.unwrap();

        let result = backend.get_session_state(session_id).await.unwrap();
        assert!(result.is_none(), "Session should be deleted from both L1 and L2");
    }

    #[tokio::test]
    #[ignore = "Requires Redis server - run with IRVIN_TEST_REDIS_URL=redis://localhost:6379"]
    async fn graph_snapshot_read_through() {
        let backend = create_test_backend().await.expect("Redis required");

        let nodes = vec![
            CodeNode::new("node1", EntityType::File, "node1", "src/node1.rs"),
            CodeNode::new("node2", EntityType::File, "node2", "src/node2.rs"),
        ];
        let edges = vec![("node1".to_string(), "node2".to_string(), RelationType::Contains)];
        let snapshot = GraphSnapshot::new(nodes, edges);

        backend.save_graph_snapshot(&snapshot).await.unwrap();

        backend.clear_l1();

        let result = backend.get_graph_snapshot().await.unwrap();
        assert!(result.is_some());

        let retrieved = result.unwrap();
        assert_eq!(retrieved.nodes, snapshot.nodes);
        assert_eq!(retrieved.edges, snapshot.edges);
    }

    #[tokio::test]
    #[ignore = "Requires Redis server - run with IRVIN_TEST_REDIS_URL=redis://localhost:6379"]
    async fn clear_l1_does_not_affect_l2() {
        let backend = create_test_backend().await.expect("Redis required");

        let embedding = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let hash = "test-clear-l1";

        backend.put_embedding(hash, &embedding).await.unwrap();

        backend.clear_l1();

        let l1_result = backend.l1().get_embedding(hash).await.unwrap();
        assert!(l1_result.is_none(), "L1 should be empty after clear");

        let l2_result = backend.l2().get_embedding(hash).await.unwrap();
        assert!(l2_result.is_some(), "L2 should still have the data");
    }

    #[tokio::test]
    #[ignore = "Requires Redis server - run with IRVIN_TEST_REDIS_URL=redis://localhost:6379"]
    async fn health_check_l1_healthy() {
        let backend = create_test_backend().await.expect("Redis required");

        let healthy = backend.health_check().await.unwrap();
        assert!(healthy, "Backend should be healthy when L1 is operational");
    }

    #[test]
    fn workspace_id_isolation() {
        let workspace1 = "workspace-1";
        let workspace2 = "workspace-2";

        let l1_1 = MemoryBackend::new(workspace1);
        let l1_2 = MemoryBackend::new(workspace2);

        assert_eq!(l1_1.workspace_id(), workspace1);
        assert_eq!(l1_2.workspace_id(), workspace2);
        assert_ne!(l1_1.workspace_id(), l1_2.workspace_id());
    }

    #[test]
    fn l1_and_l2_accessors() {
        fn assert_types(backend: &HybridBackend) {
            let _: &MemoryBackend = backend.l1();
            let _: &RedisBackend = backend.l2();
        }

        // This test verifies the accessor methods exist and return correct types
        // We can't actually construct a HybridBackend without Redis, but the type
        // checking happens at compile time
        let _ = assert_types as fn(&HybridBackend);
    }
}
