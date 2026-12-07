//! Circuit-breaker decorator for any StorageBackend.
//!
//! This module implements the Decorator pattern from the Gang of Four catalog.
//! It wraps an existing storage backend and interposes two independent circuit
//! breakers between the caller and the inner implementation, one for reads and
//! one for writes. The typical composition chain inside the engine is
//! `HybridBackend` on the outside, `CircuitBreakerBackend` in the middle, and
//! a concrete backend such as `RedisBackend` or `SqliteBackend` on the inside.

#[cfg(feature = "circuit-breaker")]
use irvin_core::circuit_breaker::{CircuitBreaker, CircuitBreakerError};
#[cfg(feature = "circuit-breaker")]
use irvin_core::types::GraphSnapshot;
#[cfg(feature = "circuit-breaker")]
use irvin_core::{Array2, Array3, Result};
use irvin_core::traits::StorageBackend;
use std::sync::Arc;

use crate::workspace::WorkspaceAware;

/// Storage backend protected by two independent circuit breakers, one for
/// reads and one for writes.
///
/// Construct an instance with [`CircuitBreakerBackend::new`] and hand it an
/// `Arc<dyn StorageBackend>` to wrap. Every method of the [`StorageBackend`]
/// trait is then funneled through the appropriate circuit breaker before
/// reaching the inner implementation.
pub struct CircuitBreakerBackend {
    inner: Arc<dyn StorageBackend>,
    workspace_id: String,
    #[cfg(feature = "circuit-breaker")]
    read_cb: Arc<CircuitBreaker>,
    #[cfg(feature = "circuit-breaker")]
    write_cb: Arc<CircuitBreaker>,
}

impl std::fmt::Debug for CircuitBreakerBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CircuitBreakerBackend")
            .field("workspace_id", &self.workspace_id)
            .field("inner", &"<StorageBackend>")
            .finish()
    }
}

impl CircuitBreakerBackend {
    /// Wrap an existing storage backend with read and write circuit breakers.
    ///
    /// Two separate breakers are required because reads are idempotent and can
    /// be retried aggressively, while writes must preserve ordering and
    /// at-most-once semantics. Sharing a single breaker would either make
    /// reads too conservative or writes too permissive.
    pub fn new(
        inner: Arc<dyn StorageBackend>,
        workspace_id: String,
        #[cfg(feature = "circuit-breaker")] read_cb: Arc<CircuitBreaker>,
        #[cfg(feature = "circuit-breaker")] write_cb: Arc<CircuitBreaker>,
    ) -> Self {
        Self {
            inner,
            workspace_id,
            #[cfg(feature = "circuit-breaker")]
            read_cb,
            #[cfg(feature = "circuit-breaker")]
            write_cb,
        }
    }

    /// Translate a [`CircuitBreakerError`] into an [`irvin_core::IrvinError`]
    /// with enough context for the caller to decide whether to retry.
    ///
    /// An open or half-open-exhausted circuit becomes a network error because
    /// from the caller's point of view the backing store is unreachable. An
    /// execution failure is reclassified as a storage error so the retry
    /// policy in `irvin_storage::retry` treats it as a backend-side problem
    /// rather than a connectivity problem.
    #[cfg(feature = "circuit-breaker")]
    fn map_cb_error(&self, err: CircuitBreakerError, operation: &str) -> irvin_core::IrvinError {
        match err {
            CircuitBreakerError::Open { name } => irvin_core::IrvinError::network(format!(
                "Circuit '{}' is open ({})",
                name, operation
            )),
            CircuitBreakerError::HalfOpenMaxAttempts { name } => {
                irvin_core::IrvinError::network(format!(
                    "Circuit '{}' half-open limit reached",
                    name
                ))
            }
            CircuitBreakerError::ExecutionFailed(inner) => {
                irvin_core::IrvinError::storage(format!("{}: {}", operation, inner))
            }
            other => irvin_core::IrvinError::storage(format!("{}: {}", operation, other)),
        }
    }

    /// Borrow the wrapped backend.
    ///
    /// Exposed so the engine can downcast through `as_any` and reach
    /// backend-specific APIs (for instance, `RedisBackend::connection_manager`
    /// when wiring up the circuit state store).
    pub fn inner(&self) -> &Arc<dyn StorageBackend> {
        &self.inner
    }

    /// Borrow the read-side circuit breaker, if the feature is enabled.
    #[cfg(feature = "circuit-breaker")]
    pub fn read_circuit(&self) -> &Arc<CircuitBreaker> {
        &self.read_cb
    }

    /// Borrow the write-side circuit breaker, if the feature is enabled.
    #[cfg(feature = "circuit-breaker")]
    pub fn write_circuit(&self) -> &Arc<CircuitBreaker> {
        &self.write_cb
    }
}

impl WorkspaceAware for CircuitBreakerBackend {
    fn workspace_id(&self) -> &str {
        &self.workspace_id
    }
}

#[cfg(feature = "circuit-breaker")]
#[async_trait::async_trait]
impl StorageBackend for CircuitBreakerBackend {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn get_embedding(&self, hash: &str) -> Result<Option<Array2<f32>>> {
        let inner = Arc::clone(&self.inner);
        let hash = hash.to_string();
        self.read_cb
            .call(|| {
                let inner = Arc::clone(&inner);
                let hash = hash.clone();
                async move {
                    inner.get_embedding(&hash).await.map_err(|e| {
                        std::io::Error::new(std::io::ErrorKind::Other, e.to_string())
                    })
                }
            })
            .await
            .map_err(|e| self.map_cb_error(e, "get_embedding"))
    }

    async fn put_embedding(&self, hash: &str, embedding: &Array2<f32>) -> Result<()> {
        let inner = Arc::clone(&self.inner);
        let hash = hash.to_string();
        let embedding = embedding.clone();
        self.write_cb
            .call(|| {
                let inner = Arc::clone(&inner);
                let hash = hash.clone();
                let embedding = embedding.clone();
                async move {
                    inner.put_embedding(&hash, &embedding).await.map_err(|e| {
                        std::io::Error::new(std::io::ErrorKind::Other, e.to_string())
                    })
                }
            })
            .await
            .map_err(|e| self.map_cb_error(e, "put_embedding"))
    }

    async fn get_session_state(&self, session_id: &str) -> Result<Option<Array3<f32>>> {
        let inner = Arc::clone(&self.inner);
        let sid = session_id.to_string();
        self.read_cb
            .call(|| {
                let inner = Arc::clone(&inner);
                let sid = sid.clone();
                async move {
                    inner.get_session_state(&sid).await.map_err(|e| {
                        std::io::Error::new(std::io::ErrorKind::Other, e.to_string())
                    })
                }
            })
            .await
            .map_err(|e| self.map_cb_error(e, "get_session_state"))
    }

    async fn put_session_state(&self, session_id: &str, state: &Array3<f32>) -> Result<()> {
        let inner = Arc::clone(&self.inner);
        let sid = session_id.to_string();
        let state = state.clone();
        self.write_cb
            .call(|| {
                let inner = Arc::clone(&inner);
                let sid = sid.clone();
                let state = state.clone();
                async move {
                    inner.put_session_state(&sid, &state).await.map_err(|e| {
                        std::io::Error::new(std::io::ErrorKind::Other, e.to_string())
                    })
                }
            })
            .await
            .map_err(|e| self.map_cb_error(e, "put_session_state"))
    }

    async fn get_graph_snapshot(&self) -> Result<Option<GraphSnapshot>> {
        let inner = Arc::clone(&self.inner);
        self.read_cb
            .call(|| {
                let inner = Arc::clone(&inner);
                async move {
                    inner.get_graph_snapshot().await.map_err(|e| {
                        std::io::Error::new(std::io::ErrorKind::Other, e.to_string())
                    })
                }
            })
            .await
            .map_err(|e| self.map_cb_error(e, "get_graph_snapshot"))
    }

    async fn save_graph_snapshot(&self, snapshot: &GraphSnapshot) -> Result<()> {
        let inner = Arc::clone(&self.inner);
        let snapshot = snapshot.clone();
        self.write_cb
            .call(|| {
                let inner = Arc::clone(&inner);
                async move {
                    inner.save_graph_snapshot(&snapshot).await.map_err(|e| {
                        std::io::Error::new(std::io::ErrorKind::Other, e.to_string())
                    })
                }
            })
            .await
            .map_err(|e| self.map_cb_error(e, "save_graph_snapshot"))
    }

    async fn delete_session_state(&self, session_id: &str) -> Result<()> {
        let inner = Arc::clone(&self.inner);
        let sid = session_id.to_string();
        self.write_cb
            .call(|| {
                let inner = Arc::clone(&inner);
                let sid = sid.clone();
                async move {
                    inner.delete_session_state(&sid).await.map_err(|e| {
                        std::io::Error::new(std::io::ErrorKind::Other, e.to_string())
                    })
                }
            })
            .await
            .map_err(|e| self.map_cb_error(e, "delete_session_state"))
    }

    async fn health_check(&self) -> Result<bool> {
        self.inner.health_check().await
    }
}

#[cfg(all(test, feature = "circuit-breaker"))]
mod tests {
    use super::*;
    use irvin_core::circuit_breaker::{
        CircuitBreaker, CircuitBreakerConfig, CircuitBreakerState, NoopMetricsSink,
    };
    use irvin_core::traits::StorageBackend;
    use irvin_core::types::GraphSnapshot;
    use irvin_core::{IrvinError, Result};
    use ndarray::{Array2, Array3};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    /// In-memory backend whose failure mode and call counters are fully
    /// controllable from the test. Every trait method increments its own
    /// counter so tests can assert that the decorator actually reached the
    /// inner implementation the expected number of times.
    #[derive(Debug)]
    struct MockBackend {
        fail: Arc<AtomicBool>,
        get_embedding_calls: AtomicUsize,
        put_embedding_calls: AtomicUsize,
        get_session_calls: AtomicUsize,
        put_session_calls: AtomicUsize,
        delete_session_calls: AtomicUsize,
        get_snapshot_calls: AtomicUsize,
        save_snapshot_calls: AtomicUsize,
        health_calls: AtomicUsize,
    }

    impl MockBackend {
        fn new() -> Self {
            Self {
                fail: Arc::new(AtomicBool::new(false)),
                get_embedding_calls: AtomicUsize::new(0),
                put_embedding_calls: AtomicUsize::new(0),
                get_session_calls: AtomicUsize::new(0),
                put_session_calls: AtomicUsize::new(0),
                delete_session_calls: AtomicUsize::new(0),
                get_snapshot_calls: AtomicUsize::new(0),
                save_snapshot_calls: AtomicUsize::new(0),
                health_calls: AtomicUsize::new(0),
            }
        }

        fn set_fail(&self, fail: bool) {
            self.fail.store(fail, Ordering::SeqCst);
        }

        fn fail_arc(&self) -> Arc<AtomicBool> {
            Arc::clone(&self.fail)
        }
    }

    fn storage_err(msg: &str) -> IrvinError {
        IrvinError::storage(msg.to_string())
    }

    #[async_trait::async_trait]
    impl StorageBackend for MockBackend {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        async fn get_embedding(&self, _hash: &str) -> Result<Option<Array2<f32>>> {
            self.get_embedding_calls.fetch_add(1, Ordering::SeqCst);
            if self.fail.load(Ordering::SeqCst) {
                return Err(storage_err("simulated get_embedding failure"));
            }
            Ok(Some(Array2::<f32>::zeros((1, 4))))
        }

        async fn put_embedding(&self, _hash: &str, _embedding: &Array2<f32>) -> Result<()> {
            self.put_embedding_calls.fetch_add(1, Ordering::SeqCst);
            if self.fail.load(Ordering::SeqCst) {
                return Err(storage_err("simulated put_embedding failure"));
            }
            Ok(())
        }

        async fn get_session_state(&self, _sid: &str) -> Result<Option<Array3<f32>>> {
            self.get_session_calls.fetch_add(1, Ordering::SeqCst);
            if self.fail.load(Ordering::SeqCst) {
                return Err(storage_err("simulated get_session_state failure"));
            }
            Ok(Some(Array3::<f32>::zeros((1, 2, 3))))
        }

        async fn put_session_state(&self, _sid: &str, _state: &Array3<f32>) -> Result<()> {
            self.put_session_calls.fetch_add(1, Ordering::SeqCst);
            if self.fail.load(Ordering::SeqCst) {
                return Err(storage_err("simulated put_session_state failure"));
            }
            Ok(())
        }

        async fn delete_session_state(&self, _sid: &str) -> Result<()> {
            self.delete_session_calls.fetch_add(1, Ordering::SeqCst);
            if self.fail.load(Ordering::SeqCst) {
                return Err(storage_err("simulated delete_session_state failure"));
            }
            Ok(())
        }

        async fn get_graph_snapshot(&self) -> Result<Option<GraphSnapshot>> {
            self.get_snapshot_calls.fetch_add(1, Ordering::SeqCst);
            if self.fail.load(Ordering::SeqCst) {
                return Err(storage_err("simulated get_graph_snapshot failure"));
            }
            Ok(None)
        }

        async fn save_graph_snapshot(&self, _snapshot: &GraphSnapshot) -> Result<()> {
            self.save_snapshot_calls.fetch_add(1, Ordering::SeqCst);
            if self.fail.load(Ordering::SeqCst) {
                return Err(storage_err("simulated save_graph_snapshot failure"));
            }
            Ok(())
        }

        async fn health_check(&self) -> Result<bool> {
            self.health_calls.fetch_add(1, Ordering::SeqCst);
            if self.fail.load(Ordering::SeqCst) {
                return Err(storage_err("simulated health_check failure"));
            }
            Ok(true)
        }
    }

    /// Build a circuit breaker whose threshold is one failure, so the very
    /// first failed call flips it to Open. The retry timeout is set far into
    /// the future so the circuit stays open for the whole test.
    async fn make_breaker(name: &str) -> Arc<CircuitBreaker> {
        let config = CircuitBreakerConfig {
            name: name.to_string(),
            failure_threshold: 1,
            timeout_window: Duration::from_secs(60),
            retry_timeout: Duration::from_secs(3600),
            half_open_max_attempts: 1,
        };
        Arc::new(
            CircuitBreaker::with_metrics(config, None, Arc::new(NoopMetricsSink))
                .await
                .expect("circuit breaker must build"),
        )
    }

    /// Assemble a decorator around a shared mock, returning every piece the
    /// test might need to assert on.
    async fn make_backend() -> (Arc<CircuitBreakerBackend>, Arc<MockBackend>) {
        let mock = Arc::new(MockBackend::new());
        let inner: Arc<dyn StorageBackend> = Arc::clone(&mock) as Arc<dyn StorageBackend>;
        let read_cb = make_breaker("test_read").await;
        let write_cb = make_breaker("test_write").await;
        let backend = Arc::new(CircuitBreakerBackend::new(
            inner,
            "ws-test".to_string(),
            read_cb,
            write_cb,
        ));
        (backend, mock)
    }

    #[tokio::test]
    async fn closed_circuit_passes_reads_through() {
        let (backend, mock) = make_backend().await;

        let result = backend.get_embedding("h1").await;
        assert!(result.is_ok(), "read must succeed when circuit is closed");
        assert!(
            result.unwrap().is_some(),
            "mock returns a real embedding, not None"
        );
        assert_eq!(mock.get_embedding_calls.load(Ordering::SeqCst), 1);

        let state = backend.get_session_state("s1").await;
        assert!(state.is_ok());
        assert_eq!(mock.get_session_calls.load(Ordering::SeqCst), 1);

        let snapshot = backend.get_graph_snapshot().await;
        assert!(snapshot.is_ok());
        assert_eq!(mock.get_snapshot_calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn closed_circuit_passes_writes_through() {
        let (backend, mock) = make_backend().await;

        let emb = Array2::<f32>::zeros((1, 4));
        backend.put_embedding("h1", &emb).await.expect("put_embedding must succeed");
        assert_eq!(mock.put_embedding_calls.load(Ordering::SeqCst), 1);

        let state = Array3::<f32>::zeros((1, 2, 3));
        backend.put_session_state("s1", &state).await.expect("put_session_state must succeed");
        assert_eq!(mock.put_session_calls.load(Ordering::SeqCst), 1);

        backend.delete_session_state("s1").await.expect("delete_session_state must succeed");
        assert_eq!(mock.delete_session_calls.load(Ordering::SeqCst), 1);

        let snapshot = GraphSnapshot::new(vec![], vec![]);
        backend.save_graph_snapshot(&snapshot).await.expect("save_graph_snapshot must succeed");
        assert_eq!(mock.save_snapshot_calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn open_read_circuit_blocks_reads_with_network_error() {
        let (backend, mock) = make_backend().await;

        // First failing call flips the read CB to Open (threshold = 1).
        mock.set_fail(true);
        let first = backend.get_embedding("h1").await;
        assert!(first.is_err(), "inner failure must surface on the first call");

        // Circuit is now open. Disable the failure mode on the mock to prove
        // that the decorator — not the inner backend — is rejecting the call.
        mock.set_fail(false);
        let before = mock.get_embedding_calls.load(Ordering::SeqCst);
        let second = backend.get_embedding("h2").await;

        let err = second.expect_err("open circuit must reject reads");
        let msg = err.message();
        assert!(
            msg.contains("Circuit 'test_read' is open"),
            "expected open-circuit message, got: {}",
            msg
        );
        assert_eq!(
            err.category(),
            "network",
            "open circuit must be classified as a network error"
        );
        assert_eq!(
            mock.get_embedding_calls.load(Ordering::SeqCst),
            before,
            "inner backend must not be invoked while the read circuit is open"
        );
    }

    #[tokio::test]
    async fn open_write_circuit_blocks_writes_with_network_error() {
        let (backend, mock) = make_backend().await;

        mock.set_fail(true);
        let emb = Array2::<f32>::zeros((1, 4));
        let _ = backend.put_embedding("h1", &emb).await;

        mock.set_fail(false);
        let before = mock.put_embedding_calls.load(Ordering::SeqCst);
        let second = backend.put_embedding("h2", &emb).await;

        let err = second.expect_err("open circuit must reject writes");
        assert!(
            err.message().contains("Circuit 'test_write' is open"),
            "expected open-circuit message for writes, got: {}",
            err.message()
        );
        assert_eq!(
            mock.put_embedding_calls.load(Ordering::SeqCst),
            before,
            "inner backend must not be invoked while the write circuit is open"
        );

        // Same story for session-state writes and snapshot writes.
        let state = Array3::<f32>::zeros((1, 2, 3));
        backend
            .put_session_state("s", &state)
            .await
            .expect_err("put_session_state must also be blocked");
        backend
            .delete_session_state("s")
            .await
            .expect_err("delete_session_state must also be blocked");
        backend
            .save_graph_snapshot(&GraphSnapshot::new(vec![], vec![]))
            .await
            .expect_err("save_graph_snapshot must also be blocked");
    }

    #[tokio::test]
    async fn health_check_bypasses_both_circuits() {
        let (backend, mock) = make_backend().await;

        // Open both circuits by forcing one failure on each side.
        mock.set_fail(true);
        let _ = backend.get_embedding("h").await; // opens read_cb
        let emb = Array2::<f32>::zeros((1, 4));
        let _ = backend.put_embedding("h", &emb).await; // opens write_cb
        mock.set_fail(false);

        assert_eq!(
            backend.read_circuit().state().await,
            CircuitBreakerState::Open
        );
        assert_eq!(
            backend.write_circuit().state().await,
            CircuitBreakerState::Open
        );

        // Health check must still reach the inner backend.
        let healthy = backend.health_check().await.expect("health check must not go through CB");
        assert!(healthy);
        assert_eq!(
            mock.health_calls.load(Ordering::SeqCst),
            1,
            "health_check must have reached the inner backend despite both circuits being open"
        );

        // And health check failures must surface as a plain storage error,
        // never as an open-circuit error.
        mock.set_fail(true);
        let err = backend
            .health_check()
            .await
            .expect_err("inner failure must propagate");
        assert!(
            !err.message().contains("Circuit"),
            "health_check errors must not be attributed to the circuit breaker, got: {}",
            err.message()
        );
    }

    #[tokio::test]
    async fn map_cb_error_translates_open_variant_to_network() {
        let (backend, _mock) = make_backend().await;

        let err = backend.map_cb_error(
            CircuitBreakerError::Open {
                name: "redis_read".to_string(),
            },
            "get_embedding",
        );
        assert_eq!(err.category(), "network");
        assert!(err.message().contains("redis_read"));
        assert!(err.message().contains("get_embedding"));
    }

    #[tokio::test]
    async fn map_cb_error_translates_half_open_to_network() {
        let (backend, _mock) = make_backend().await;

        let err = backend.map_cb_error(
            CircuitBreakerError::HalfOpenMaxAttempts {
                name: "redis_write".to_string(),
            },
            "put_embedding",
        );
        assert_eq!(err.category(), "network");
        assert!(err.message().contains("half-open"));
    }

    #[tokio::test]
    async fn map_cb_error_translates_execution_failure_to_storage() {
        let (backend, _mock) = make_backend().await;

        let inner_err: Box<dyn std::error::Error + Send + Sync> =
            Box::new(std::io::Error::new(std::io::ErrorKind::Other, "boom"));
        let err = backend.map_cb_error(
            CircuitBreakerError::ExecutionFailed(inner_err),
            "save_graph_snapshot",
        );
        assert_eq!(err.category(), "storage");
        assert!(
            err.message().contains("boom"),
            "inner error message must survive the translation, got: {}",
            err.message()
        );
    }

    #[tokio::test]
    async fn map_cb_error_falls_back_to_storage_for_other_variants() {
        let (backend, _mock) = make_backend().await;

        let err = backend.map_cb_error(
            CircuitBreakerError::StateStoreError("redis unreachable".to_string()),
            "any_op",
        );
        assert_eq!(err.category(), "storage");
        assert!(err.message().contains("redis unreachable"));

        let err2 = backend.map_cb_error(
            CircuitBreakerError::SerializationError("bad json".to_string()),
            "any_op",
        );
        assert_eq!(err2.category(), "storage");
        assert!(err2.message().contains("bad json"));
    }

    #[tokio::test]
    async fn inner_execution_failure_propagates_as_storage_error() {
        let (backend, mock) = make_backend().await;

        // The mock fails but the CB is still closed; the error must come
        // from ExecutionFailed → IrvinError::storage, not from Open.
        mock.set_fail(true);
        let err = backend
            .get_embedding("h")
            .await
            .expect_err("mock failure must propagate");
        assert_eq!(
            err.category(),
            "storage",
            "first-time inner failure must be classified as storage, got: {}",
            err.category()
        );
        assert!(
            err.message().contains("simulated"),
            "original mock message must survive, got: {}",
            err.message()
        );
    }

    #[tokio::test]
    async fn workspace_aware_returns_configured_id() {
        let (backend, _mock) = make_backend().await;
        assert_eq!(backend.workspace_id(), "ws-test");
    }

    #[tokio::test]
    async fn inner_accessor_exposes_wrapped_backend() {
        let (backend, _mock) = make_backend().await;
        let inner_any = backend.inner().as_any();
        assert!(
            inner_any.downcast_ref::<MockBackend>().is_some(),
            "inner() must hand back the exact mock we wrapped"
        );
    }

    #[tokio::test]
    async fn as_any_downcasts_to_circuit_breaker_backend() {
        let (backend, _mock) = make_backend().await;
        let dyn_backend: &dyn StorageBackend = backend.as_ref();
        let any = dyn_backend.as_any();
        assert!(
            any.downcast_ref::<CircuitBreakerBackend>().is_some(),
            "as_any must allow downcast to the decorator itself"
        );
    }

    #[tokio::test]
    async fn debug_impl_does_not_leak_inner_details() {
        let (backend, _mock) = make_backend().await;
        let rendered = format!("{:?}", backend);
        assert!(rendered.contains("CircuitBreakerBackend"));
        assert!(rendered.contains("ws-test"));
        assert!(
            rendered.contains("<StorageBackend>"),
            "debug output must redact the inner backend"
        );
    }

    #[tokio::test]
    async fn read_and_write_circuits_are_independent() {
        let (backend, mock) = make_backend().await;

        // Fail only reads; writes must keep working.
        let fail_flag = mock.fail_arc();
        fail_flag.store(true, Ordering::SeqCst);
        let _ = backend.get_embedding("h").await;
        fail_flag.store(false, Ordering::SeqCst);

        assert_eq!(
            backend.read_circuit().state().await,
            CircuitBreakerState::Open,
            "read circuit must be open after the failing read"
        );
        assert_eq!(
            backend.write_circuit().state().await,
            CircuitBreakerState::Closed,
            "write circuit must stay closed because no write has failed"
        );

        let emb = Array2::<f32>::zeros((1, 4));
        backend
            .put_embedding("h", &emb)
            .await
            .expect("writes must still succeed while the read circuit is open");

        // Symmetric check: fail only writes.
        fail_flag.store(true, Ordering::SeqCst);
        let _ = backend.put_embedding("h", &emb).await;
        fail_flag.store(false, Ordering::SeqCst);

        assert_eq!(backend.write_circuit().state().await, CircuitBreakerState::Open);

        // Reads were already open from before; we only assert the write side
        // transitioned. Reset the read circuit by rebuilding the backend in a
        // separate test if needed — the point here is that each side moves
        // independently.
    }

    #[tokio::test]
    async fn graph_snapshot_round_trip_through_decorator() {
        let (backend, mock) = make_backend().await;

        let none = backend
            .get_graph_snapshot()
            .await
            .expect("snapshot read must succeed");
        assert!(none.is_none(), "mock returns None for snapshots");
        assert_eq!(mock.get_snapshot_calls.load(Ordering::SeqCst), 1);

        let snapshot = GraphSnapshot::new(vec![], vec![]);
        backend
            .save_graph_snapshot(&snapshot)
            .await
            .expect("snapshot save must succeed");
        assert_eq!(mock.save_snapshot_calls.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn session_state_round_trip_through_decorator() {
        let (backend, mock) = make_backend().await;

        let state = Array3::<f32>::zeros((2, 3, 4));
        backend
            .put_session_state("sess-1", &state)
            .await
            .expect("session write must succeed");
        assert_eq!(mock.put_session_calls.load(Ordering::SeqCst), 1);

        let read = backend
            .get_session_state("sess-1")
            .await
            .expect("session read must succeed")
            .expect("mock returns Some");
        assert_eq!(read.dim(), (1, 2, 3), "mock returns a fixed-shape array");
        assert_eq!(mock.get_session_calls.load(Ordering::SeqCst), 1);

        backend
            .delete_session_state("sess-1")
            .await
            .expect("session delete must succeed");
        assert_eq!(mock.delete_session_calls.load(Ordering::SeqCst), 1);
    }
}
