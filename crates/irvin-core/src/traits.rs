//! Contract traits shared across the Irvin workspace.
//!
//! The interfaces in this module exist so the engine, storage, inference,
//! graph, pipeline, and license layers can cooperate without depending on
//! each other's concrete types. Each trait inverts a specific dependency
//! edge that would otherwise create a cycle in the crate graph. The stats
//! recorder is the canonical example: the pipeline needs to record usage
//! counters but must not depend on the license crate, so it consumes the
//! StatsRecorder trait and the engine injects a concrete implementation at
//! startup.
//!
//! Every trait that can be disabled at runtime ships with a Noop
//! implementation. The Noop types perform no I/O and return the neutral
//! value for their operation, so a subsystem can be turned off without
//! forcing its callers to change.
use crate::error::Result;
use crate::types::{CodeNode, GraphSnapshot, RelationType};
#[cfg(feature = "stats")]
pub use crate::stats::UsageSummary;
use ndarray::{Array1, Array2, Array3};

#[cfg(feature = "async")]
use async_trait::async_trait;

/// Receives low level metrics produced by the storage layer.
///
/// The storage crate cannot depend on telemetry because telemetry depends
/// on storage, so this trait inverts the dependency. The engine wires in a
/// Prometheus exporter during initialization while the storage code only
/// knows about an opaque sink. Implementations are called from worker
/// threads and must be safe under concurrent access.
pub trait StorageMetricsSink: Send + Sync + std::fmt::Debug {
    /// Updates the number of reader connections that are currently busy.
    fn set_reader_active(&self, count: i64);
    /// Updates the depth of the writer queue.
    fn set_writer_queue_depth(&self, depth: i64);
    /// Records the size of a batch that was flushed to storage.
    fn observe_batch_size(&self, size: usize);
    /// Records a dropped event caused by backpressure.
    fn increment_dropped_events(&self);
}

/// A StorageMetricsSink that discards every observation.
///
/// It is the default used by tests and by any consumer that runs the
/// storage layer without a telemetry backend.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopStorageMetricsSink;

impl StorageMetricsSink for NoopStorageMetricsSink {
    fn set_reader_active(&self, _count: i64) {}
    fn set_writer_queue_depth(&self, _depth: i64) {}
    fn observe_batch_size(&self, _size: usize) {}
    fn increment_dropped_events(&self) {}
}

/// Persists and retrieves the runtime state that the engine keeps between
/// calls.
///
/// The trait covers three families of data. Embeddings are keyed by their
/// content hash and avoid recomputing vectors for text the workspace has
/// already seen. Session state is the SSM hidden state for a given session
/// and makes recurrent compression work across calls. Graph snapshots are
/// the serialized code graph reloaded at startup.
///
/// All methods are async because concrete implementations may perform
/// network I/O. Embedding tensors are two dimensional with shape
/// (batch, embedding_dim). Session state tensors are three dimensional
/// with shape (batch, d_inner, d_state).
#[cfg(feature = "async")]
#[async_trait]
pub trait StorageBackend: Send + Sync {
    /// Returns a reference that can be downcast to the concrete backend.
    ///
    /// Callers use this to reach backend specific handles such as the
    /// SQLite writer or the Redis pool without widening the trait.
    fn as_any(&self) -> &dyn std::any::Any;

    /// Retrieves an embedding by its content hash.
    async fn get_embedding(&self, hash: &str) -> Result<Option<Array2<f32>>>;

    /// Stores an embedding under its content hash.
    async fn put_embedding(&self, hash: &str, embedding: &Array2<f32>) -> Result<()>;

    /// Loads the most recent graph snapshot.
    async fn get_graph_snapshot(&self) -> Result<Option<GraphSnapshot>>;

    /// Persists a graph snapshot.
    async fn save_graph_snapshot(&self, snapshot: &GraphSnapshot) -> Result<()>;

    /// Loads the SSM hidden state for a session.
    async fn get_session_state(&self, session_id: &str) -> Result<Option<Array3<f32>>>;

    /// Persists the SSM hidden state for a session.
    async fn put_session_state(&self, session_id: &str, state: &Array3<f32>) -> Result<()>;

    /// Deletes the SSM hidden state for a session.
    async fn delete_session_state(&self, session_id: &str) -> Result<()>;

    /// Performs a lightweight connectivity check.
    async fn health_check(&self) -> Result<bool>;
}

/// Runs the ONNX models that power compression.
///
/// The trait exposes three operations. encode_ssm runs the SSM encoder over
/// a sequence and returns both the output sequence and the updated hidden
/// state. predict_policy runs the policy network that decides which blocks
/// to keep. verify_integrity compares the original and compressed embedding
/// spaces and returns a per sample score. Every method preserves the shapes
/// of its inputs so callers can chain them without reshaping.
///
/// The SSM input has shape (batch, seq_len, d_model), the previous hidden
/// state has shape (batch, d_inner, d_state), the policy input has shape
/// (batch, state_dim), and the policy output is a one dimensional tensor of
/// survival probabilities in [0, 1].
#[cfg(feature = "async")]
#[async_trait]
pub trait InferenceBackend: Send + Sync {
    /// Runs the SSM encoder and returns the output sequence together with
    /// the final hidden state.
    async fn encode_ssm(
        &self,
        input: &Array3<f32>,
        h_prev: Option<&Array3<f32>>,
    ) -> Result<(Array3<f32>, Array3<f32>)>;

    /// Runs the policy network and returns survival probabilities.
    async fn predict_policy(&self, state: &Array2<f32>) -> Result<Array1<f32>>;

    /// Compares original and compressed embeddings and returns a per sample
    /// integrity score.
    async fn verify_integrity(
        &self,
        original: &Array2<f32>,
        compressed: &Array2<f32>,
    ) -> Result<Array1<f32>>;

    /// Performs a lightweight connectivity check.
    async fn health_check(&self) -> Result<bool>;
}

/// Converts text into embedding vectors.
///
/// Implementations wrap a SentenceTransformer ONNX model or an equivalent
/// provider. The batch method returns a matrix of shape
/// (batch, embedding_dim). The single text helper delegates to the batch
/// method with a one element slice so implementations only need to provide
/// the batch version.
#[cfg(feature = "async")]
#[async_trait]
pub trait EmbedderBackend: Send + Sync {
    /// Encodes a batch of texts and returns a matrix of shape
    /// (batch, embedding_dim).
    async fn encode_batch(&self, texts: &[String]) -> Result<Array2<f32>>;

    /// Encodes a single text and returns a matrix of shape
    /// (1, embedding_dim).
    async fn encode(&self, text: &str) -> Result<Array2<f32>> {
        self.encode_batch(&[text.to_string()]).await
    }

    /// Returns the dimensionality of the embeddings produced by this
    /// backend.
    fn embedding_dim(&self) -> usize;

    /// Performs a lightweight connectivity check.
    async fn health_check(&self) -> Result<bool>;
}

/// Persists code graph entities and the relationships between them.
#[cfg(feature = "async")]
#[async_trait]
pub trait GraphStorageBackend: Send + Sync {
    /// Looks up a node by identifier.
    async fn get_node(&self, node_id: &str) -> Result<Option<CodeNode>>;

    /// Inserts a node or replaces the existing node with the same id.
    async fn upsert_node(&self, node: &CodeNode) -> Result<()>;

    /// Removes a node together with its incident edges.
    async fn delete_node(&self, node_id: &str) -> Result<()>;

    /// Adds an edge between two nodes.
    async fn add_edge(&self, source: &str, target: &str, relation: RelationType) -> Result<()>;

    /// Returns the edges leaving a node.
    async fn get_outgoing_edges(&self, node_id: &str) -> Result<Vec<(String, RelationType)>>;

    /// Returns the edges arriving at a node.
    async fn get_incoming_edges(&self, node_id: &str) -> Result<Vec<(String, RelationType)>>;

    /// Returns the nodes whose name contains the given string.
    async fn query_nodes_by_name(&self, name: &str) -> Result<Vec<CodeNode>>;

    /// Returns every node that belongs to a file.
    async fn get_nodes_in_file(&self, file_path: &str) -> Result<Vec<CodeNode>>;
}

/// Records the usage counters that the engine displays and gates.
///
/// The pipeline consumes this trait so it can record statistics without
/// depending on the license crate. The engine wires in a concrete
/// implementation at startup. Implementations are called from async tasks
/// and must be safe under concurrent access.
#[cfg(feature = "async")]
#[async_trait]
pub trait StatsRecorder: Send + Sync + std::fmt::Debug {
    /// Records the number of tokens a compression saved.
    async fn record_tokens_saved(&self, tokens: u64);

    /// Records that a new skill was synthesized.
    async fn record_skill_learned(&self);

    /// Records that a task reached a successful conclusion.
    async fn record_task_resolved(&self);

    /// Records a new session.
    async fn record_session(&self);

    /// Records that a compression fell back to the uncompressed context.
    async fn record_fallback(&self);

    /// Records that a premium request was consumed.
    async fn record_premium_request(&self);

    /// Returns a snapshot of the current usage counters.
    ///
    /// The default implementation returns None so recorders that do not
    /// support querying do not need to override it. Implementations backed
    /// by a persistent store return the aggregated counters.
    #[cfg(feature = "stats")]
    async fn get_usage_summary(&self) -> Option<UsageSummary> {
        None
    }
}

/// A StatsRecorder that discards every event.
#[cfg(feature = "async")]
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopStatsRecorder;

#[cfg(feature = "async")]
#[async_trait]
impl StatsRecorder for NoopStatsRecorder {
    async fn record_tokens_saved(&self, _tokens: u64) {}
    async fn record_skill_learned(&self) {}
    async fn record_task_resolved(&self) {}
    async fn record_session(&self) {}
    async fn record_fallback(&self) {}
    async fn record_premium_request(&self) {}

    #[cfg(feature = "stats")]
    async fn get_usage_summary(&self) -> Option<UsageSummary> {
        None
    }
}

/// Supplies the LSP derived signals that the compression pipeline consumes.
///
/// The trait decouples the pipeline from the concrete LSP client so the
/// compressor can query symbol impact and diagnostics without knowing how
/// the servers are managed. Implementations are called from async tasks and
/// must be safe under concurrent access.
///
/// When no language server is running, implementations should return
/// SymbolImpact::Medium and an empty diagnostics list so the compressor
/// defers to the reinforcement learning policy.
#[cfg(feature = "async")]
#[async_trait::async_trait]
pub trait LspDataProvider: Send + Sync + std::fmt::Debug {
    /// Returns the impact classification for the symbol at the given
    /// position.
    async fn symbol_impact(
        &self,
        file_path: &str,
        line: u32,
    ) -> crate::lsp_types::SymbolImpact;

    /// Returns the active diagnostics for a file.
    async fn diagnostics_for_file(
        &self,
        file_path: &str,
    ) -> Vec<crate::lsp_types::LspDiagnostic>;

    /// Reports whether an LSP server is currently reachable.
    async fn is_available(&self) -> bool;

    /// Returns the number of files the provider has cached.
    fn cached_file_count(&self) -> usize {
        0
    }

    /// Returns a reference that can be downcast to the concrete provider.
    fn as_any(&self) -> &dyn std::any::Any;
}

/// An LspDataProvider that reports no information.
///
/// Every call returns SymbolImpact::Medium or an empty diagnostic list so
/// the compressor falls back to the reinforcement learning policy as if no
/// language server were available.
#[cfg(feature = "async")]
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopLspDataProvider;

#[cfg(feature = "async")]
#[async_trait::async_trait]
impl LspDataProvider for NoopLspDataProvider {
    async fn symbol_impact(
        &self,
        _file_path: &str,
        _line: u32,
    ) -> crate::lsp_types::SymbolImpact {
        crate::lsp_types::SymbolImpact::Medium
    }

    async fn diagnostics_for_file(
        &self,
        _file_path: &str,
    ) -> Vec<crate::lsp_types::LspDiagnostic> {
        Vec::new()
    }

    async fn is_available(&self) -> bool {
        false
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Publishes lifecycle events to the host application.
///
/// This trait is intentionally synchronous because events are emitted from
/// the hot path of the engine and must not block on I/O. Implementations
/// that need to forward events to an asynchronous consumer should buffer
/// them internally.
pub trait EventEmitter: Send + Sync {
    /// Emits an event with the given type and payload.
    fn emit_event(&self, event_type: &str, data: serde_json::Value);
}

/// An EventEmitter that discards every event.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopEventEmitter;

impl EventEmitter for NoopEventEmitter {
    fn emit_event(&self, _event_type: &str, _data: serde_json::Value) {}
}

#[cfg(all(test, feature = "async"))]
mod integration_tests {
    use super::*;
    use crate::types::EntityType;
    use std::collections::HashMap;
    use std::sync::Arc;
    use tokio::sync::RwLock;
    use tokio::task::JoinSet;

    /// Storage backend backed by in memory maps for concurrency tests.
    struct MockStorage {
        embeddings: Arc<RwLock<HashMap<String, Array2<f32>>>>,
        session_states: Arc<RwLock<HashMap<String, Array3<f32>>>>,
        snapshots: Arc<RwLock<Option<GraphSnapshot>>>,
    }

    impl MockStorage {
        fn new() -> Self {
            Self {
                embeddings: Arc::new(RwLock::new(HashMap::new())),
                session_states: Arc::new(RwLock::new(HashMap::new())),
                snapshots: Arc::new(RwLock::new(None)),
            }
        }
    }

    #[async_trait]
    impl StorageBackend for MockStorage {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        async fn get_embedding(&self, hash: &str) -> Result<Option<Array2<f32>>> {
            let map = self.embeddings.read().await;
            Ok(map.get(hash).cloned())
        }

        async fn put_embedding(&self, hash: &str, embedding: &Array2<f32>) -> Result<()> {
            let mut map = self.embeddings.write().await;
            map.insert(hash.to_string(), embedding.clone());
            Ok(())
        }

        async fn get_graph_snapshot(&self) -> Result<Option<GraphSnapshot>> {
            let snap = self.snapshots.read().await;
            Ok(snap.clone())
        }

        async fn save_graph_snapshot(&self, snapshot: &GraphSnapshot) -> Result<()> {
            let mut snap = self.snapshots.write().await;
            *snap = Some(snapshot.clone());
            Ok(())
        }

        async fn get_session_state(&self, session_id: &str) -> Result<Option<Array3<f32>>> {
            let map = self.session_states.read().await;
            Ok(map.get(session_id).cloned())
        }

        async fn put_session_state(&self, session_id: &str, state: &Array3<f32>) -> Result<()> {
            let mut map = self.session_states.write().await;
            map.insert(session_id.to_string(), state.clone());
            Ok(())
        }

        async fn delete_session_state(&self, session_id: &str) -> Result<()> {
            let mut map = self.session_states.write().await;
            map.remove(session_id);
            Ok(())
        }

        async fn health_check(&self) -> Result<bool> {
            Ok(true)
        }
    }

    #[tokio::test]
    async fn storage_basic_operations() {
        let storage = MockStorage::new();

        let embedding = Array2::<f32>::zeros((1, 384));
        storage.put_embedding("hash1", &embedding).await.unwrap();
        let retrieved = storage.get_embedding("hash1").await.unwrap();
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap().dim(), (1, 384));

        let state = Array3::<f32>::zeros((1, 1024, 16));
        storage.put_session_state("session1", &state).await.unwrap();
        let retrieved = storage.get_session_state("session1").await.unwrap();
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap().dim(), (1, 1024, 16));

        storage.delete_session_state("session1").await.unwrap();
        let retrieved = storage.get_session_state("session1").await.unwrap();
        assert!(retrieved.is_none());

        assert!(storage.health_check().await.unwrap());
    }

    #[tokio::test]
    async fn storage_as_any_downs_to_the_concrete_type() {
        let storage = MockStorage::new();
        let any: &dyn std::any::Any = storage.as_any();
        assert!(any.downcast_ref::<MockStorage>().is_some());
    }

    #[tokio::test]
    async fn concurrent_storage_access_does_not_lose_writes() {
        let storage = Arc::new(MockStorage::new());
        let mut join_set = JoinSet::new();

        for i in 0..100 {
            let storage = Arc::clone(&storage);
            join_set.spawn(async move {
                let key = format!("key_{}", i % 10);
                let embedding = Array2::<f32>::zeros((1, 384));

                storage.put_embedding(&key, &embedding).await.unwrap();

                let retrieved = storage.get_embedding(&key).await.unwrap();
                assert!(retrieved.is_some());

                let emb = retrieved.unwrap();
                assert_eq!(emb.dim(), (1, 384));
            });
        }

        let mut success_count = 0;
        while let Some(result) = join_set.join_next().await {
            result.unwrap();
            success_count += 1;
        }

        assert_eq!(success_count, 100);
    }

    #[tokio::test]
    async fn concurrent_session_state_isolates_sessions() {
        let storage = Arc::new(MockStorage::new());
        let mut join_set = JoinSet::new();

        for i in 0..50 {
            let storage = Arc::clone(&storage);
            join_set.spawn(async move {
                let session_id = format!("session_{}", i);
                let state = Array3::<f32>::zeros((1, 1024, 16));

                storage.put_session_state(&session_id, &state).await.unwrap();
                let retrieved = storage.get_session_state(&session_id).await.unwrap();
                assert!(retrieved.is_some());
            });
        }

        while let Some(result) = join_set.join_next().await {
            result.unwrap();
        }
    }

    #[tokio::test]
    async fn graph_snapshot_roundtrip_preserves_counts() {
        let storage = MockStorage::new();

        assert!(storage.get_graph_snapshot().await.unwrap().is_none());

        let nodes = vec![CodeNode::new("n1", EntityType::File, "main.rs", "src/main.rs")];
        let edges = vec![("n1".to_string(), "n2".to_string(), RelationType::Contains)];
        let snapshot = GraphSnapshot::new(nodes, edges);

        storage.save_graph_snapshot(&snapshot).await.unwrap();

        let retrieved = storage.get_graph_snapshot().await.unwrap();
        assert!(retrieved.is_some());
        let snap = retrieved.unwrap();
        assert_eq!(snap.node_count(), 1);
        assert_eq!(snap.edge_count(), 1);
    }

    /// Inference backend that returns zeroed tensors of the expected shape.
    struct MockInference {
        d_model: usize,
        d_inner: usize,
        d_state: usize,
    }

    impl MockInference {
        fn new() -> Self {
            Self {
                d_model: 512,
                d_inner: 1024,
                d_state: 16,
            }
        }
    }

    #[async_trait]
    impl InferenceBackend for MockInference {
        async fn encode_ssm(
            &self,
            input: &Array3<f32>,
            _h_prev: Option<&Array3<f32>>,
        ) -> Result<(Array3<f32>, Array3<f32>)> {
            let batch = input.dim().0;
            let seq_len = input.dim().1;

            let output = Array3::<f32>::zeros((batch, seq_len, self.d_model));
            let h_final = Array3::<f32>::zeros((batch, self.d_inner, self.d_state));

            Ok((output, h_final))
        }

        async fn predict_policy(&self, state: &Array2<f32>) -> Result<Array1<f32>> {
            let batch = state.dim().0;
            Ok(Array1::from_elem(batch, 0.5))
        }

        async fn verify_integrity(
            &self,
            original: &Array2<f32>,
            _compressed: &Array2<f32>,
        ) -> Result<Array1<f32>> {
            let batch = original.dim().0;
            Ok(Array1::from_elem(batch, 0.95))
        }

        async fn health_check(&self) -> Result<bool> {
            Ok(true)
        }
    }

    #[tokio::test]
    async fn inference_ssm_preserves_input_shapes() {
        let inference = MockInference::new();

        let input = Array3::<f32>::zeros((2, 128, 512));
        let h_prev = Array3::<f32>::zeros((2, 1024, 16));

        let (output, h_final) = inference.encode_ssm(&input, Some(&h_prev)).await.unwrap();

        assert_eq!(output.dim(), (2, 128, 512));
        assert_eq!(h_final.dim(), (2, 1024, 16));
    }

    #[tokio::test]
    async fn inference_policy_matches_batch_size() {
        let inference = MockInference::new();

        let state = Array2::<f32>::zeros((4, 517));
        let probs = inference.predict_policy(&state).await.unwrap();

        assert_eq!(probs.dim(), 4);
        assert!(probs.iter().all(|&p| (0.0..=1.0).contains(&p)));
    }

    #[tokio::test]
    async fn inference_integrity_matches_batch_size() {
        let inference = MockInference::new();

        let original = Array2::<f32>::zeros((4, 384));
        let compressed = Array2::<f32>::zeros((4, 384));

        let scores = inference.verify_integrity(&original, &compressed).await.unwrap();
        assert_eq!(scores.dim(), 4);
        assert!(scores.iter().all(|&s| (s - 0.95).abs() < 0.01));
    }

    #[tokio::test]
    async fn inference_integrity_handles_single_sample() {
        let inference = MockInference::new();

        let original = Array2::<f32>::zeros((1, 384));
        let compressed = Array2::<f32>::zeros((1, 384));

        let scores = inference.verify_integrity(&original, &compressed).await.unwrap();
        assert_eq!(scores.dim(), 1);
        assert!((scores[0] - 0.95).abs() < 0.01);
    }

    /// Embedder backend that returns zeroed embeddings of the expected shape.
    struct MockEmbedder {
        dim: usize,
    }

    impl MockEmbedder {
        fn new(dim: usize) -> Self {
            Self { dim }
        }
    }

    #[async_trait]
    impl EmbedderBackend for MockEmbedder {
        async fn encode_batch(&self, texts: &[String]) -> Result<Array2<f32>> {
            let batch = texts.len();
            Ok(Array2::<f32>::zeros((batch, self.dim)))
        }

        fn embedding_dim(&self) -> usize {
            self.dim
        }

        async fn health_check(&self) -> Result<bool> {
            Ok(true)
        }
    }

    #[tokio::test]
    async fn embedder_batch_shape() {
        let embedder = MockEmbedder::new(384);

        let texts = vec!["hello".to_string(), "world".to_string()];
        let embeddings = embedder.encode_batch(&texts).await.unwrap();

        assert_eq!(embeddings.dim(), (2, 384));
        assert_eq!(embedder.embedding_dim(), 384);
    }

    #[tokio::test]
    async fn embedder_single_delegates_to_batch() {
        let embedder = MockEmbedder::new(384);

        let embedding = embedder.encode("hello").await.unwrap();
        assert_eq!(embedding.dim(), (1, 384));
    }

    #[tokio::test]
    async fn concurrent_inference_preserves_shapes() {
        let inference = Arc::new(MockInference::new());
        let mut join_set = JoinSet::new();

        for _ in 0..50 {
            let inference = Arc::clone(&inference);
            join_set.spawn(async move {
                let input = Array3::<f32>::zeros((1, 64, 512));
                let (output, h_final) = inference.encode_ssm(&input, None).await.unwrap();
                assert_eq!(output.dim(), (1, 64, 512));
                assert_eq!(h_final.dim(), (1, 1024, 16));
            });
        }

        while let Some(result) = join_set.join_next().await {
            result.unwrap();
        }
    }

    #[tokio::test]
    async fn noop_stats_recorder_accepts_every_event() {
        let recorder = NoopStatsRecorder;
        recorder.record_tokens_saved(1_000).await;
        recorder.record_skill_learned().await;
        recorder.record_task_resolved().await;
        recorder.record_session().await;
        recorder.record_fallback().await;
        recorder.record_premium_request().await;
        #[cfg(feature = "stats")]
        assert!(recorder.get_usage_summary().await.is_none());
    }

    #[tokio::test]
    async fn noop_lsp_provider_reports_neutral_values() {
        let provider = NoopLspDataProvider;
        assert_eq!(
            provider.symbol_impact("src/lib.rs", 0).await,
            crate::lsp_types::SymbolImpact::Medium
        );
        assert!(provider.diagnostics_for_file("src/lib.rs").await.is_empty());
        assert!(!provider.is_available().await);
        assert_eq!(provider.cached_file_count(), 0);
        assert!(provider
            .as_any()
            .downcast_ref::<NoopLspDataProvider>()
            .is_some());
    }

    #[test]
    fn noop_event_emitter_accepts_any_payload() {
        let emitter = NoopEventEmitter;
        emitter.emit_event("lifecycle", serde_json::json!({"phase": "start"}));
    }

    #[test]
    fn noop_storage_metrics_sink_accepts_every_observation() {
        let sink = NoopStorageMetricsSink;
        sink.set_reader_active(3);
        sink.set_writer_queue_depth(7);
        sink.observe_batch_size(128);
        sink.increment_dropped_events();
    }
}
