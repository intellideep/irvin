//! Persistent state stores for circuit breakers.
//!
//! This module provides the two concrete implementations of
//! [`CircuitStateStore`] that the engine uses to persist circuit breaker
//! states across restarts. The trait itself lives in `irvin_core` under the
//! `circuit-breaker` feature flag, and every type in this module is gated
//! behind the same flag so that downstream crates without circuit breakers
//! do not pay for the dependency.

#[cfg(feature = "circuit-breaker")]
use irvin_core::circuit_breaker::{CircuitBreakerError, CircuitStateStore};
#[cfg(feature = "circuit-breaker")]
use std::fmt;

/// Redis-backed state store for circuit breaker states.
///
/// Every state transition is persisted as a Redis key shaped
/// `circuit_breaker:<name>` with the serialized state as the value and the
/// `retry_timeout + 10s` passed by the circuit breaker as the `EX` TTL.
/// This guarantees that even if the engine process crashes right after a
/// transition, the next process to boot will see the persisted state when
/// it calls [`CircuitBreaker::sync_from_store`](irvin_core::circuit_breaker::CircuitBreaker::sync_from_store).
#[cfg(feature = "circuit-breaker")]
pub struct RedisCircuitStateStore {
    client: redis::aio::ConnectionManager,
}

#[cfg(feature = "circuit-breaker")]
impl fmt::Debug for RedisCircuitStateStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RedisCircuitStateStore")
            .field("client", &"<ConnectionManager>")
            .finish()
    }
}

#[cfg(feature = "circuit-breaker")]
impl RedisCircuitStateStore {
    /// Build a new Redis-backed state store around an existing
    /// [`ConnectionManager`].
    ///
    /// The caller is responsible for constructing the connection manager
    /// (typically via [`crate::RedisBackend::connection_manager`]) and for
    /// ensuring it points at the same Redis instance used by the rest of
    /// the engine, otherwise different instances would see divergent
    /// circuit states.
    pub fn new(client: redis::aio::ConnectionManager) -> Self {
        Self { client }
    }
}

#[cfg(feature = "circuit-breaker")]
#[async_trait::async_trait]
impl CircuitStateStore for RedisCircuitStateStore {
    async fn get_state(&self, name: &str) -> Result<Option<String>, CircuitBreakerError> {
        let mut conn = self.client.clone();
        let key = format!("circuit_breaker:{}", name);
        redis::cmd("GET")
            .arg(&key)
            .query_async(&mut conn)
            .await
            .map_err(|e| CircuitBreakerError::StateStoreError(e.to_string()))
    }

    async fn set_state(
        &self,
        name: &str,
        state: &str,
        ttl_secs: u64,
    ) -> Result<(), CircuitBreakerError> {
        let mut conn = self.client.clone();
        let key = format!("circuit_breaker:{}", name);
        redis::cmd("SET")
            .arg(&key)
            .arg(state)
            .arg("EX")
            .arg(ttl_secs)
            .query_async(&mut conn)
            .await
            .map_err(|e| CircuitBreakerError::StateStoreError(e.to_string()))
    }
}

/// In-memory state store for circuit breakers, used when Redis is not
/// available.
///
/// Unlike the Redis backend, this store does not survive process restarts,
/// so it is only appropriate for single-instance deployments or for tests.
/// The TTL passed to [`CircuitStateStore::set_state`] is honored on the
/// read side: [`CircuitStateStore::get_state`] treats an entry as missing
/// once its expiry instant has passed, and lazily removes it from the
/// underlying map.
#[cfg(feature = "circuit-breaker")]
pub struct InMemoryCircuitStateStore {
    entries: dashmap::DashMap<String, ExpiringEntry>,
}

#[cfg(feature = "circuit-breaker")]
impl fmt::Debug for InMemoryCircuitStateStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InMemoryCircuitStateStore")
            .field("entries", &format_args!("<{} entries>", self.entries.len()))
            .finish()
    }
}

/// A single entry in the in-memory store, bundling the serialized state
/// with the wall-clock instant at which it should be considered expired.
#[cfg(feature = "circuit-breaker")]
#[derive(Debug, Clone)]
struct ExpiringEntry {
    state: String,
    expires_at: std::time::Instant,
}

#[cfg(feature = "circuit-breaker")]
impl InMemoryCircuitStateStore {
    /// Build an empty in-memory store.
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: dashmap::DashMap::new(),
        }
    }

    /// Number of entries currently held in memory, including expired
    /// entries that have not yet been lazily reaped by a `get_state` call.
    ///
    /// Exposed for tests and for the `/metrics` endpoint; production code
    /// should not depend on this number for correctness.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the store currently holds zero entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Drop every entry from the store, regardless of TTL.
    ///
    /// Intended for test fixtures that need a clean slate between cases;
    /// production code should never need to call this because the TTL
    /// mechanism handles expiration automatically.
    pub fn clear(&self) {
        self.entries.clear();
    }
}

#[cfg(feature = "circuit-breaker")]
impl Default for InMemoryCircuitStateStore {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "circuit-breaker")]
#[async_trait::async_trait]
impl CircuitStateStore for InMemoryCircuitStateStore {
    async fn get_state(
        &self,
        name: &str,
    ) -> std::result::Result<Option<String>, CircuitBreakerError> {
        let now = std::time::Instant::now();
        match self.entries.get(name) {
            Some(entry) => {
                if now >= entry.expires_at {
                    // Entry has expired. Drop the read guard before taking
                    // a write lock to avoid holding two locks on the same
                    // shard simultaneously, which would deadlock DashMap.
                    drop(entry);
                    self.entries.remove(name);
                    Ok(None)
                } else {
                    Ok(Some(entry.state.clone()))
                }
            }
            None => Ok(None),
        }
    }

    async fn set_state(
        &self,
        name: &str,
        state: &str,
        ttl_secs: u64,
    ) -> std::result::Result<(), CircuitBreakerError> {
        let expires_at =
            std::time::Instant::now() + std::time::Duration::from_secs(ttl_secs);
        self.entries.insert(
            name.to_string(),
            ExpiringEntry {
                state: state.to_string(),
                expires_at,
            },
        );
        Ok(())
    }
}

#[cfg(all(test, feature = "circuit-breaker"))]
mod tests {
    use super::*;
    use irvin_core::circuit_breaker::CircuitStateStore;
    use std::time::Duration;

    /// Build a fresh in-memory store for each test so there is no cross
    /// contamination between cases.
    fn make_store() -> InMemoryCircuitStateStore {
        InMemoryCircuitStateStore::new()
    }

    #[tokio::test]
    async fn get_state_returns_none_for_unknown_key() {
        let store = make_store();
        let value = store
            .get_state("never_written")
            .await
            .expect("get_state must not error on an empty store");
        assert!(
            value.is_none(),
            "get_state on an empty store must return None, got {:?}",
            value
        );
    }

    #[tokio::test]
    async fn set_then_get_round_trip() {
        let store = make_store();
        store
            .set_state("redis_read", "open", 3600)
            .await
            .expect("set_state must succeed");

        let value = store
            .get_state("redis_read")
            .await
            .expect("get_state must succeed");
        assert_eq!(
            value.as_deref(),
            Some("open"),
            "state must survive a set/get round trip"
        );
    }

    #[tokio::test]
    async fn overwrite_updates_state() {
        let store = make_store();
        store.set_state("cb", "closed", 3600).await.unwrap();
        store.set_state("cb", "open", 3600).await.unwrap();

        let value = store.get_state("cb").await.unwrap();
        assert_eq!(
            value.as_deref(),
            Some("open"),
            "the latest set_state call must win"
        );
    }

    #[tokio::test]
    async fn ttl_zero_expires_immediately() {
        let store = make_store();
        store
            .set_state("cb", "open", 0)
            .await
            .expect("set_state with ttl=0 must succeed");

        // A zero-second TTL means the entry expires the very next
        // instant. Give the scheduler one tick so Instant::now() advances
        // past the stored expires_at.
        tokio::time::sleep(Duration::from_millis(1)).await;

        let value = store.get_state("cb").await.unwrap();
        assert!(
            value.is_none(),
            "entry with ttl=0 must be invisible to get_state, got {:?}",
            value
        );
    }

    #[tokio::test]
    async fn ttl_is_honored_on_read_side() {
        let store = make_store();

        // Write with a 100ms TTL.
        store
            .set_state("cb", "open", 0)
            .await
            .expect("set_state must succeed");

        // The previous call used ttl=0; overwrite with a real TTL.
        // We compute the expires_at manually by going through the trait
        // again with a longer value.
        store.set_state("cb", "open", 1).await.unwrap();

        // Still visible before the TTL elapses.
        let before = store.get_state("cb").await.unwrap();
        assert_eq!(before.as_deref(), Some("open"));

        // Wait past the TTL and verify the entry is gone.
        tokio::time::sleep(Duration::from_millis(1100)).await;

        let after = store.get_state("cb").await.unwrap();
        assert!(
            after.is_none(),
            "entry must be invisible after its TTL elapses, got {:?}",
            after
        );
    }

    #[tokio::test]
    async fn different_keys_are_independent() {
        let store = make_store();
        store.set_state("a", "open", 3600).await.unwrap();
        store.set_state("b", "closed", 3600).await.unwrap();
        store.set_state("c", "half_open", 3600).await.unwrap();

        assert_eq!(store.get_state("a").await.unwrap().as_deref(), Some("open"));
        assert_eq!(
            store.get_state("b").await.unwrap().as_deref(),
            Some("closed")
        );
        assert_eq!(
            store.get_state("c").await.unwrap().as_deref(),
            Some("half_open")
        );
        assert!(store.get_state("d").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn expired_entry_is_reaped_from_underlying_map() {
        let store = make_store();
        store.set_state("cb", "open", 0).await.unwrap();
        assert_eq!(store.len(), 1, "entry must be present in the map");

        tokio::time::sleep(Duration::from_millis(1)).await;

        // The get_state call must lazily remove the expired entry.
        let _ = store.get_state("cb").await.unwrap();

        assert_eq!(
            store.len(),
            0,
            "expired entry must be removed from the map after get_state"
        );
        assert!(
            store.is_empty(),
            "is_empty must reflect the reaped state"
        );
    }

    #[tokio::test]
    async fn clear_removes_every_entry() {
        let store = make_store();
        store.set_state("a", "open", 3600).await.unwrap();
        store.set_state("b", "open", 3600).await.unwrap();
        store.set_state("c", "open", 3600).await.unwrap();
        assert_eq!(store.len(), 3);

        store.clear();

        assert!(store.is_empty());
        assert!(store.get_state("a").await.unwrap().is_none());
        assert!(store.get_state("b").await.unwrap().is_none());
        assert!(store.get_state("c").await.unwrap().is_none());
    }

    #[tokio::test]
    async fn concurrent_set_get_does_not_lose_writes() {
        use std::sync::Arc;

        let store = Arc::new(make_store());
        const TASKS: usize = 32;
        const WRITES_PER_TASK: usize = 50;

        let mut handles = Vec::with_capacity(TASKS);
        for task_id in 0..TASKS {
            let s = Arc::clone(&store);
            handles.push(tokio::spawn(async move {
                for i in 0..WRITES_PER_TASK {
                    let key = format!("cb-{}", task_id);
                    let state = format!("state-{}", i);
                    s.set_state(&key, &state, 60).await.unwrap();
                    let read = s.get_state(&key).await.unwrap();
                    // We may read our own write or a later one from the
                    // same task; we must never read a stale value from a
                    // different task.
                    if let Some(value) = read {
                        assert!(
                            value.starts_with("state-"),
                            "unexpected value shape: {}",
                            value
                        );
                    }
                }
            }));
        }

        for h in handles {
            h.await.expect("concurrent task must not panic");
        }

        // Every task must have left its latest write visible.
        for task_id in 0..TASKS {
            let key = format!("cb-{}", task_id);
            let value = store.get_state(&key).await.unwrap();
            assert!(
                value.is_some(),
                "latest write for task {} must still be readable",
                task_id
            );
        }
    }

    #[tokio::test]
    async fn default_trait_method_matches_new() {
        let a = InMemoryCircuitStateStore::new();
        let b = InMemoryCircuitStateStore::default();
        assert!(a.is_empty());
        assert!(b.is_empty());
    }

    #[tokio::test]
    async fn debug_impl_does_not_leak_entries() {
        let store = make_store();
        store
            .set_state("secret_cb", "open", 3600)
            .await
            .unwrap();

        let rendered = format!("{:?}", store);
        assert!(
            rendered.contains("InMemoryCircuitStateStore"),
            "debug output must include the type name"
        );
        assert!(
            !rendered.contains("secret_cb"),
            "debug output must not dump raw entries: {}",
            rendered
        );
    }
}
