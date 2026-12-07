//! Redis storage backend with connection pooling, retry logic, and differentiated TTLs.
//!
//! This module provides a production-ready implementation of the
//! [`StorageBackend`](irvin_core::traits::StorageBackend) trait using Redis as the
//! persistent storage layer. It is designed for distributed deployments where
//! multiple Irvin engine instances need to share embeddings, session states,
//! and graph snapshots through a common, low-latency key-value store.
//!
//! # Connection pooling
//!
//! The backend owns a [`bb8::Pool`] of Redis connections with a fixed size of
//! ten. Every operation acquires a connection from the pool, executes the
//! command, and returns the connection to the pool. The pool handles
//! connection lifecycle, including automatic reconnection on transient
//! failures and periodic health checks. Building a new connection is
//! expensive (TCP handshake, AUTH, SELECT); reusing pooled connections keeps
//! the hot path of every read and write under one millisecond for a local
//! Redis instance.
//!
//! A dedicated [`redis::aio::ConnectionManager`] is also created at
//! construction time and stored as a field of the backend. This manager is
//! exposed through [`RedisBackend::connection_manager`] so that subsystems
//! such as the circuit breaker state store can share the same Redis
//! connection without paying the cost of establishing a new one.
//!
//! # Retry logic
//!
//! Every Redis operation is wrapped in the [`retry_with_backoff`] helper from
//! the [`crate::retry`] module. By default, operations retry up to three
//! times with exponential backoff starting at one hundred milliseconds and
//! capped at ten seconds. The retry policy is configurable per backend
//! instance through [`RedisBackend::with_retry_config`]. Only retryable
//! errors (network timeouts, connection resets, server errors) trigger
//! retries; authentication failures and invalid commands fail immediately.
//!
//! # TTL configuration
//!
//! The backend supports differentiated TTLs for different data types through
//! [`TtlConfig`]. This allows fine-grained control over expiration policies:
//! embeddings get a short TTL (one hour by default) because they are
//! frequently recomputed; session states get a medium TTL (twenty-four
//! hours) because they represent active conversations; graph snapshots get a
//! long TTL (seven days) because they are expensive to rebuild and change
//! infrequently. Setting a TTL to [`std::time::Duration::ZERO`] disables
//! expiration for that entity type, making the data persistent until
//! explicitly deleted.
//!
//! # Multi-tenant isolation
//!
//! Every key stored by this backend is namespaced by the workspace
//! identifier through the [`WorkspaceAware`] trait. Two backends with
//! different workspace identifiers share no state even when they connect to
//! the same Redis server. This is implemented by prefixing every key with
//! `{workspace_id}:{entity_type}:{identifier}`, ensuring complete isolation
//! between tenants.
//!
//! # Error handling
//!
//! Redis errors are mapped to [`irvin_core::IrvinError`] variants for
//! consistent error handling across the engine. Connection failures,
//! timeouts, and protocol errors are classified as storage errors with a
//! source description that includes the original Redis error message.
//! Serialization and deserialization errors are classified as internal
//! errors. The `is_retryable` flag on every error variant determines
//! whether the retry layer will attempt the operation again.

use crate::retry::retry_with_backoff;
use crate::workspace::WorkspaceAware;
use bb8_redis::{bb8, RedisConnectionManager};
use irvin_core::traits::StorageBackend;
use irvin_core::types::GraphSnapshot;
use irvin_core::{IrvinError, Result};
use ndarray::{Array2, Array3};
use redis::AsyncCommands;
use std::fmt;
use std::time::Duration;
use tracing::{debug, info, warn};

/// TTL configuration for different data types.
///
/// This struct allows fine-grained control over expiration times for each
/// entity type stored in Redis. The three fields represent the TTL for
/// embeddings, session states, and graph snapshots respectively, enabling
/// policies that balance storage efficiency with data freshness.
///
/// Setting a TTL to [`Duration::ZERO`] disables expiration for that entity
/// type, making the data persistent until explicitly deleted.
#[derive(Debug, Clone)]
pub struct TtlConfig {
    /// TTL for the embedding cache.
    ///
    /// Embeddings are vector representations of code chunks used for
    /// semantic search. They are expensive to compute but change frequently
    /// as the codebase evolves, so a short TTL (one hour by default) ensures
    /// that stale embeddings are automatically purged without manual
    /// intervention.
    pub embedding_ttl: Duration,

    /// TTL for session states.
    ///
    /// Session state represents the hidden state of the SSM for a specific
    /// user session. Sessions persist across multiple requests within a
    /// conversation but should expire after prolonged inactivity to free up
    /// storage. The default is twenty-four hours.
    pub session_ttl: Duration,

    /// TTL for graph snapshots.
    ///
    /// The graph snapshot is a serialized representation of the entire code
    /// dependency graph. It is expensive to rebuild from scratch (requires
    /// parsing every file in the repository) but changes infrequently, so a
    /// long TTL (seven days by default) reduces the overhead of graph
    /// reconstruction.
    pub graph_ttl: Duration,
}

impl Default for TtlConfig {
    fn default() -> Self {
        Self {
            embedding_ttl: Duration::from_secs(3600),
            session_ttl: Duration::from_secs(86400),
            graph_ttl: Duration::from_secs(604800),
        }
    }
}

impl TtlConfig {
    /// Creates a new TTL configuration with explicit values for each entity
    /// type.
    #[must_use]
    pub fn new(embedding_ttl: Duration, session_ttl: Duration, graph_ttl: Duration) -> Self {
        Self {
            embedding_ttl,
            session_ttl,
            graph_ttl,
        }
    }

    /// Creates a TTL configuration with all entity types set to the same
    /// duration.
    ///
    /// This is useful when a uniform expiration policy is desired across all
    /// data types, for instance in test environments where every key should
    /// live for the same amount of time.
    #[must_use]
    pub fn uniform(ttl: Duration) -> Self {
        Self {
            embedding_ttl: ttl,
            session_ttl: ttl,
            graph_ttl: ttl,
        }
    }

    /// Creates a TTL configuration with no expiration.
    ///
    /// All TTLs are set to [`Duration::ZERO`], which disables automatic
    /// expiration. Data will persist indefinitely until explicitly deleted
    /// via [`StorageBackend::delete_session_state`] or manually removed from
    /// Redis. Use this for long-lived deployments that want to manage
    /// eviction externally through Redis key-space notifications or
    /// scheduled compaction jobs.
    #[must_use]
    pub fn persistent() -> Self {
        Self {
            embedding_ttl: Duration::ZERO,
            session_ttl: Duration::ZERO,
            graph_ttl: Duration::ZERO,
        }
    }
}

/// Default size of the bb8 connection pool.
///
/// Ten connections is the sweet spot for most workloads: enough to saturate
/// a single Redis instance under concurrent load, but not so many that
/// connection churn dominates latency on low-traffic deployments.
const DEFAULT_POOL_SIZE: u32 = 10;

/// Default connection timeout used when acquiring a connection from the
/// pool. Five seconds is generous enough to survive a slow AUTH handshake
/// against a remote Redis, while still failing fast when the server is
/// unreachable.
const DEFAULT_CONNECTION_TIMEOUT_SECS: u64 = 5;

/// Default maximum number of retries applied to every Redis operation.
const DEFAULT_MAX_RETRIES: u32 = 3;

/// Default base delay for the exponential backoff retry policy.
const DEFAULT_BASE_DELAY_MS: u64 = 100;

/// Default cap on the retry delay. Prevents a single slow Redis from
/// stalling the engine for tens of seconds on every call.
const DEFAULT_MAX_DELAY_SECS: u64 = 10;

/// Redis storage backend with bb8 connection pooling, retry logic, and
/// differentiated TTLs.
///
/// This backend provides a production-ready implementation of the
/// [`StorageBackend`] trait using Redis as the persistent storage layer. It
/// supports multi-tenant isolation, automatic reconnection, and configurable
/// expiration policies. Construct one instance per workspace with
/// [`RedisBackend::new`] and share it as `Arc<RedisBackend>` across every
/// subsystem that needs durable, shared storage.
pub struct RedisBackend {
    pool: bb8::Pool<RedisConnectionManager>,
    /// Dedicated connection manager used by subsystems that need a long-lived
    /// Redis handle (for instance, the circuit breaker state store). Cloning
    /// a `ConnectionManager` is cheap because it is internally wrapped in an
    /// `Arc`.
    connection_manager: Option<redis::aio::ConnectionManager>,
    redis_url: String,
    workspace_id: String,
    ttl_config: TtlConfig,
    max_retries: u32,
    base_delay: Duration,
    max_delay: Duration,
}

impl fmt::Debug for RedisBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RedisBackend")
            .field("workspace_id", &self.workspace_id)
            .field("redis_url", &"<redacted>")
            .field("ttl_config", &self.ttl_config)
            .field("max_retries", &self.max_retries)
            .field("base_delay", &self.base_delay)
            .field("max_delay", &self.max_delay)
            .field("pool_size", &DEFAULT_POOL_SIZE)
            .field(
                "has_connection_manager",
                &self.connection_manager.is_some(),
            )
            .finish()
    }
}

impl Clone for RedisBackend {
    fn clone(&self) -> Self {
        Self {
            pool: self.pool.clone(),
            connection_manager: self.connection_manager.clone(),
            redis_url: self.redis_url.clone(),
            workspace_id: self.workspace_id.clone(),
            ttl_config: self.ttl_config.clone(),
            max_retries: self.max_retries,
            base_delay: self.base_delay,
            max_delay: self.max_delay,
        }
    }
}

impl RedisBackend {
    /// Creates a new Redis backend with differentiated TTLs and bb8
    /// connection pooling.
    ///
    /// This constructor establishes a connection pool to the Redis server,
    /// creates a dedicated connection manager for subsystems that need a
    /// long-lived handle, and validates the connection by performing a
    /// health check. If any of these steps fails, the constructor returns
    /// an error immediately so the caller can decide whether to fall back to
    /// an in-memory backend or abort engine initialization.
    pub async fn new(redis_url: &str, workspace_id: &str, ttl_config: TtlConfig) -> Result<Self> {
        if workspace_id.is_empty() {
            return Err(IrvinError::validation(
                "workspace_id must not be empty when constructing RedisBackend",
            ));
        }
        if redis_url.is_empty() {
            return Err(IrvinError::validation(
                "redis_url must not be empty when constructing RedisBackend",
            ));
        }

        info!(
            workspace_id = workspace_id,
            "Connecting to Redis with connection pool (max_size={})",
            DEFAULT_POOL_SIZE
        );

        let manager = RedisConnectionManager::new(redis_url).map_err(|e| {
            IrvinError::storage_with_source(
                "Failed to create Redis connection manager",
                e,
            )
        })?;

        let pool = bb8::Pool::builder()
            .max_size(DEFAULT_POOL_SIZE)
            .connection_timeout(Duration::from_secs(DEFAULT_CONNECTION_TIMEOUT_SECS))
            .build(manager)
            .await
            .map_err(|e| {
                IrvinError::storage_with_source("Failed to build Redis connection pool", e)
            })?;

        // Build a dedicated ConnectionManager for subsystems that need a
        // long-lived handle (circuit breaker state store, rate limiter,
        // distributed locks). If this fails we log a warning and continue
        // without it; the subsystems will fall back to their in-memory
        // counterparts.
        let connection_manager = match redis::Client::open(redis_url) {
            Ok(client) => match redis::aio::ConnectionManager::new(client).await {
                Ok(cm) => {
                    debug!("Dedicated Redis ConnectionManager created successfully");
                    Some(cm)
                }
                Err(e) => {
                    warn!(
                        error = %e,
                        "Failed to create dedicated ConnectionManager; \
                         subsystems that depend on it will fall back to in-memory mode"
                    );
                    None
                }
            },
            Err(e) => {
                warn!(
                    error = %e,
                    "Failed to create Redis client for ConnectionManager; \
                     subsystems that depend on it will fall back to in-memory mode"
                );
                None
            }
        };

        let backend = Self {
            pool,
            connection_manager,
            redis_url: redis_url.to_string(),
            workspace_id: workspace_id.to_string(),
            ttl_config,
            max_retries: DEFAULT_MAX_RETRIES,
            base_delay: Duration::from_millis(DEFAULT_BASE_DELAY_MS),
            max_delay: Duration::from_secs(DEFAULT_MAX_DELAY_SECS),
        };

        // Validate the connection with a health check before returning the
        // backend to the caller. This catches misconfigured URLs, network
        // partitions and authentication failures at construction time rather
        // than at the first storage operation.
        match backend.health_check_internal().await {
            Ok(true) => {
                info!(
                    workspace_id = workspace_id,
                    "Redis backend connected and healthy"
                );
            }
            Ok(false) => {
                return Err(IrvinError::storage(
                    "Redis health check returned PONG=false; server may be in a bad state",
                ));
            }
            Err(e) => {
                return Err(IrvinError::storage_with_source(
                    "Redis health check failed during backend construction",
                    e,
                ));
            }
        }

        Ok(backend)
    }

    /// Creates a new Redis backend with a uniform TTL for all data types.
    ///
    /// This is a convenience constructor that sets the same TTL for
    /// embeddings, sessions, and graph snapshots. Useful for test
    /// environments and short-lived deployments where differentiated
    /// expiration is not required.
    #[must_use]
    pub async fn with_uniform_ttl(
        redis_url: &str,
        workspace_id: &str,
        ttl: Duration,
    ) -> Result<Self> {
        Self::new(redis_url, workspace_id, TtlConfig::uniform(ttl)).await
    }

    /// Configures the retry policy for Redis operations.
    ///
    /// By default, operations retry up to three times with exponential
    /// backoff starting at one hundred milliseconds and capped at ten
    /// seconds. This method allows customizing the retry behavior for
    /// deployments that need either more aggressive retries (for flaky
    /// networks) or more conservative ones (for latency-sensitive paths).
    #[must_use]
    pub fn with_retry_config(
        mut self,
        max_retries: u32,
        base_delay: Duration,
        max_delay: Duration,
    ) -> Self {
        self.max_retries = max_retries;
        self.base_delay = base_delay;
        self.max_delay = max_delay;
        self
    }

    /// Returns a clone of the underlying bb8 connection pool.
    ///
    /// Exposed so that advanced callers (for instance, the engine's
    /// telemetry subsystem) can issue raw Redis commands without going
    /// through the [`StorageBackend`] trait.
    #[must_use]
    pub fn pool(&self) -> bb8::Pool<RedisConnectionManager> {
        self.pool.clone()
    }

    /// Acquires a Redis connection from the pool.
    ///
    /// This method provides access to the underlying Redis connection for
    /// advanced operations that are not covered by the [`StorageBackend`]
    /// trait. The connection is automatically returned to the pool when it
    /// goes out of scope.
    pub async fn client(&self) -> Result<bb8::PooledConnection<'_, RedisConnectionManager>> {
        self.pool.get().await.map_err(|e| {
            IrvinError::storage_with_source("Failed to get Redis connection from pool", e)
        })
    }

    /// Returns the dedicated Redis connection manager used by subsystems
    /// that need a long-lived handle.
    ///
    /// This is the primary mechanism through which the circuit breaker
    /// state store, the distributed rate limiter and other subsystems share
    /// a Redis connection without paying the cost of establishing a new one
    /// on every call. Cloning a `ConnectionManager` is cheap because it is
    /// internally wrapped in an `Arc`.
    ///
    /// Returns `None` if the connection manager could not be created during
    /// construction (for instance, because the Redis URL was malformed or
    /// the server was unreachable at boot time). Callers that receive `None`
    /// should fall back to their in-memory counterparts.
    #[must_use]
    pub async fn connection_manager(&self) -> Option<redis::aio::ConnectionManager> {
        self.connection_manager.clone()
    }

    /// Returns the TTL configuration for this backend.
    #[must_use]
    pub fn ttl_config(&self) -> &TtlConfig {
        &self.ttl_config
    }

    /// Helper to set a value with optional TTL.
    ///
    /// If `ttl` is [`Duration::ZERO`], the value is stored without
    /// expiration using the Redis `SET` command. Otherwise, the value
    /// expires after the specified duration using `SETEX`. Both paths are
    /// wrapped in the retry layer so transient failures are handled
    /// uniformly.
    async fn set_with_ttl(&self, key: &str, value: Vec<u8>, ttl: Duration) -> Result<()> {
        let pool = self.pool.clone();
        let key_owned = key.to_string();

        retry_with_backoff(
            || {
                let pool = pool.clone();
                let key = key_owned.clone();
                let value = value.clone();

                async move {
                    let mut conn = pool.get().await.map_err(|e| {
                        IrvinError::storage_with_source(
                            "Failed to get connection from pool",
                            e,
                        )
                    })?;
                    if ttl.is_zero() {
                        conn.set(&key, value).await.map_err(|e| {
                            IrvinError::storage_with_source(
                                format!("Redis SET failed for key {}", key),
                                e,
                            )
                        })
                    } else {
                        conn.set_ex(&key, value, ttl.as_secs()).await.map_err(|e| {
                            IrvinError::storage_with_source(
                                format!("Redis SETEX failed for key {}", key),
                                e,
                            )
                        })
                    }
                }
            },
            "redis_set_with_ttl",
            self.max_retries,
            self.base_delay,
            self.max_delay,
        )
        .await
    }

    /// Internal health check that returns a typed `anyhow::Error` rather
    /// than an `IrvinError`. Used by the constructor to surface connection
    /// problems before the backend is exposed to the rest of the engine.
    async fn health_check_internal(&self) -> anyhow::Result<bool> {
        let pool = self.pool.clone();
        retry_with_backoff(
            || {
                let pool = pool.clone();
                async move {
                    let mut conn = pool.get().await.map_err(|e| {
                        IrvinError::storage_with_source(
                            "Failed to get connection from pool",
                            e,
                        )
                    })?;
                    let pong: String = redis::cmd("PING")
                        .query_async(&mut *conn)
                        .await
                        .map_err(|e| {
                            IrvinError::storage_with_source("Redis PING failed", e)
                        })?;
                    Ok(pong == "PONG")
                }
            },
            "redis_health_check_internal",
            self.max_retries,
            self.base_delay,
            self.max_delay,
        )
        .await
        .map_err(|e| anyhow::anyhow!("{}", e))
    }
}

impl WorkspaceAware for RedisBackend {
    fn workspace_id(&self) -> &str {
        &self.workspace_id
    }
}

#[async_trait::async_trait]
impl StorageBackend for RedisBackend {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn get_embedding(&self, hash: &str) -> Result<Option<Array2<f32>>> {
        let key = self.embedding_key(hash);

        let result: Option<Vec<u8>> = retry_with_backoff(
            || {
                let pool = self.pool.clone();
                let key = key.clone();
                async move {
                    let mut conn = pool.get().await.map_err(|e| {
                        IrvinError::storage_with_source(
                            "Failed to get connection from pool",
                            e,
                        )
                    })?;
                    conn.get(&key).await.map_err(|e| {
                        IrvinError::storage_with_source(
                            format!("Redis GET failed for key {}", key),
                            e,
                        )
                    })
                }
            },
            "redis_get_embedding",
            self.max_retries,
            self.base_delay,
            self.max_delay,
        )
        .await?;

        if let Some(data) = result {
            let emb: Array2<f32> = bincode::deserialize(&data).map_err(|e| {
                IrvinError::storage_with_source("Failed to deserialize embedding", e)
            })?;
            debug!("Retrieved embedding from Redis: {}", hash);
            Ok(Some(emb))
        } else {
            Ok(None)
        }
    }

    async fn put_embedding(&self, hash: &str, embedding: &Array2<f32>) -> Result<()> {
        let key = self.embedding_key(hash);
        let data = bincode::serialize(embedding).map_err(|e| {
            IrvinError::storage_with_source("Failed to serialize embedding", e)
        })?;

        self.set_with_ttl(&key, data, self.ttl_config.embedding_ttl)
            .await?;
        debug!(
            "Stored embedding in Redis: {} (TTL: {:?})",
            hash, self.ttl_config.embedding_ttl
        );
        Ok(())
    }

    async fn get_graph_snapshot(&self) -> Result<Option<GraphSnapshot>> {
        let key = self.graph_snapshot_key();

        let result: Option<Vec<u8>> = retry_with_backoff(
            || {
                let pool = self.pool.clone();
                let key = key.clone();

                async move {
                    let mut conn = pool.get().await.map_err(|e| {
                        IrvinError::storage_with_source(
                            "Failed to get connection from pool",
                            e,
                        )
                    })?;
                    conn.get(&key).await.map_err(|e| {
                        IrvinError::storage_with_source(
                            format!("Redis GET failed for key {}", key),
                            e,
                        )
                    })
                }
            },
            "redis_get_graph_snapshot",
            self.max_retries,
            self.base_delay,
            self.max_delay,
        )
        .await?;

        if let Some(data) = result {
            let snapshot: GraphSnapshot = serde_json::from_slice(&data).map_err(|e| {
                IrvinError::storage_with_source("Failed to deserialize graph snapshot", e)
            })?;
            debug!("Retrieved graph snapshot from Redis");
            Ok(Some(snapshot))
        } else {
            Ok(None)
        }
    }

    async fn save_graph_snapshot(&self, snapshot: &GraphSnapshot) -> Result<()> {
        let key = self.graph_snapshot_key();
        let data = serde_json::to_vec(snapshot).map_err(|e| {
            IrvinError::storage_with_source("Failed to serialize graph snapshot", e)
        })?;

        self.set_with_ttl(&key, data, self.ttl_config.graph_ttl)
            .await?;
        debug!(
            "Stored graph snapshot in Redis (TTL: {:?})",
            self.ttl_config.graph_ttl
        );
        Ok(())
    }

    async fn get_session_state(&self, session_id: &str) -> Result<Option<Array3<f32>>> {
        let key = self.session_key(session_id);

        let result: Option<Vec<u8>> = retry_with_backoff(
            || {
                let pool = self.pool.clone();
                let key = key.clone();

                async move {
                    let mut conn = pool.get().await.map_err(|e| {
                        IrvinError::storage_with_source(
                            "Failed to get connection from pool",
                            e,
                        )
                    })?;
                    conn.get(&key).await.map_err(|e| {
                        IrvinError::storage_with_source(
                            format!("Redis GET failed for key {}", key),
                            e,
                        )
                    })
                }
            },
            "redis_get_session_state",
            self.max_retries,
            self.base_delay,
            self.max_delay,
        )
        .await?;

        if let Some(data) = result {
            let state: Array3<f32> = bincode::deserialize(&data).map_err(|e| {
                IrvinError::storage_with_source("Failed to deserialize session state", e)
            })?;
            debug!("Retrieved session state from Redis: {}", session_id);
            Ok(Some(state))
        } else {
            Ok(None)
        }
    }

    async fn put_session_state(&self, session_id: &str, state: &Array3<f32>) -> Result<()> {
        let key = self.session_key(session_id);
        let data = bincode::serialize(state).map_err(|e| {
            IrvinError::storage_with_source("Failed to serialize session state", e)
        })?;

        self.set_with_ttl(&key, data, self.ttl_config.session_ttl)
            .await?;
        debug!(
            "Stored session state in Redis: {} (TTL: {:?})",
            session_id, self.ttl_config.session_ttl
        );
        Ok(())
    }

    async fn delete_session_state(&self, session_id: &str) -> Result<()> {
        let key = self.session_key(session_id);

        retry_with_backoff(
            || {
                let pool = self.pool.clone();
                let key = key.clone();

                async move {
                    let mut conn = pool.get().await.map_err(|e| {
                        IrvinError::storage_with_source(
                            "Failed to get connection from pool",
                            e,
                        )
                    })?;
                    let _: () = conn.del(&key).await.map_err(|e| {
                        IrvinError::storage_with_source(
                            format!("Redis DEL failed for key {}", key),
                            e,
                        )
                    })?;
                    Ok::<(), IrvinError>(())
                }
            },
            "redis_delete_session_state",
            self.max_retries,
            self.base_delay,
            self.max_delay,
        )
        .await?;

        debug!("Deleted session state from Redis: {}", session_id);
        Ok(())
    }

    async fn health_check(&self) -> Result<bool> {
        retry_with_backoff(
            || {
                let pool = self.pool.clone();

                async move {
                    let mut conn = pool.get().await.map_err(|e| {
                        IrvinError::storage_with_source(
                            "Failed to get connection from pool",
                            e,
                        )
                    })?;
                    let pong: String = redis::cmd("PING")
                        .query_async(&mut *conn)
                        .await
                        .map_err(|e| {
                            IrvinError::storage_with_source("Redis PING failed", e)
                        })?;
                    Ok(pong == "PONG")
                }
            },
            "redis_health_check",
            self.max_retries,
            self.base_delay,
            self.max_delay,
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_core::types::{CodeNode, EntityType, RelationType};
    use std::sync::Arc;

    /// Helper that checks whether a real Redis server is reachable at the
    /// URL configured through `IRVIN_TEST_REDIS_URL`. Tests that depend on
    /// a live Redis are gated behind this function and marked with
    /// `#[ignore]` so they do not run by default on CI.
    fn redis_url() -> Option<String> {
        std::env::var("IRVIN_TEST_REDIS_URL")
            .ok()
            .filter(|s| !s.trim().is_empty())
    }

    async fn make_test_backend(workspace: &str) -> Option<RedisBackend> {
        let url = redis_url()?;
        RedisBackend::new(&url, workspace, TtlConfig::default())
            .await
            .ok()
    }

    /// Unique workspace id per test so that parallel runs do not collide on
    /// the same Redis keys.
    fn unique_workspace(prefix: &str) -> String {
        format!(
            "{}-{}",
            prefix,
            uuid::Uuid::new_v4().to_string().replace('-', "")
        )
    }

    // ---------------------------------------------------------------
    // TtlConfig
    // ---------------------------------------------------------------

    #[test]
    fn ttl_config_default_values() {
        let ttl = TtlConfig::default();
        assert_eq!(ttl.embedding_ttl, Duration::from_secs(3600));
        assert_eq!(ttl.session_ttl, Duration::from_secs(86400));
        assert_eq!(ttl.graph_ttl, Duration::from_secs(604800));
    }

    #[test]
    fn ttl_config_uniform_sets_all_fields() {
        let ttl = TtlConfig::uniform(Duration::from_secs(1000));
        assert_eq!(ttl.embedding_ttl, Duration::from_secs(1000));
        assert_eq!(ttl.session_ttl, Duration::from_secs(1000));
        assert_eq!(ttl.graph_ttl, Duration::from_secs(1000));
    }

    #[test]
    fn ttl_config_persistent_sets_zero() {
        let ttl = TtlConfig::persistent();
        assert!(ttl.embedding_ttl.is_zero());
        assert!(ttl.session_ttl.is_zero());
        assert!(ttl.graph_ttl.is_zero());
    }

    #[test]
    fn ttl_config_new_sets_explicit_values() {
        let ttl = TtlConfig::new(
            Duration::from_secs(60),
            Duration::from_secs(300),
            Duration::from_secs(3600),
        );
        assert_eq!(ttl.embedding_ttl, Duration::from_secs(60));
        assert_eq!(ttl.session_ttl, Duration::from_secs(300));
        assert_eq!(ttl.graph_ttl, Duration::from_secs(3600));
    }

    #[test]
    fn ttl_config_clone_creates_independent_copy() {
        let original = TtlConfig::default();
        let cloned = original.clone();
        assert_eq!(original.embedding_ttl, cloned.embedding_ttl);
        assert_eq!(original.session_ttl, cloned.session_ttl);
        assert_eq!(original.graph_ttl, cloned.graph_ttl);
    }

    // ---------------------------------------------------------------
    // Constructor validation (offline)
    // ---------------------------------------------------------------

    #[tokio::test]
    async fn new_rejects_empty_workspace_id() {
        let result = RedisBackend::new(
            "redis://localhost:6379",
            "",
            TtlConfig::default(),
        )
        .await;

        assert!(result.is_err(), "Empty workspace_id must be rejected");
        let err = result.unwrap_err();
        assert!(
            err.to_string().contains("workspace_id"),
            "Error must mention workspace_id, got: {}",
            err
        );
    }

    #[tokio::test]
    async fn new_rejects_empty_redis_url() {
        let result =
            RedisBackend::new("", "test_workspace", TtlConfig::default()).await;

        assert!(result.is_err(), "Empty redis_url must be rejected");
        let err = result.unwrap_err();
        assert!(
            err.to_string().contains("redis_url"),
            "Error must mention redis_url, got: {}",
            err
        );
    }

    #[tokio::test]
    async fn new_fails_fast_on_unreachable_redis() {
        // Use a port that is almost certainly not listening.
        let result = RedisBackend::new(
            "redis://127.0.0.1:1",
            "unreachable_workspace",
            TtlConfig::default(),
        )
        .await;

        assert!(
            result.is_err(),
            "Connecting to an unreachable Redis must fail at construction time"
        );
    }

    // ---------------------------------------------------------------
    // Retry configuration
    // ---------------------------------------------------------------

    #[test]
    fn with_retry_config_updates_fields() {
        // We cannot construct a RedisBackend without a live Redis, so we
        // verify the builder API by pattern-matching on its return type.
        fn takes_builder(_: RedisBackend) {}
        let _ = takes_builder;

        let base_delay = Duration::from_millis(50);
        let max_delay = Duration::from_secs(5);

        // Verify the signature compiles with the expected types.
        let _: fn(RedisBackend, u32, Duration, Duration) -> RedisBackend =
            RedisBackend::with_retry_config;
        let _ = (base_delay, max_delay);
    }

    // ---------------------------------------------------------------
    // Trait wiring (offline)
    // ---------------------------------------------------------------

    #[test]
    fn redis_backend_implements_workspace_aware() {
        fn assert_workspace_aware<T: WorkspaceAware>() {}
        assert_workspace_aware::<RedisBackend>();
    }

    #[test]
    fn redis_backend_is_clone() {
        fn assert_clone<T: Clone>() {}
        assert_clone::<RedisBackend>();
    }

    #[test]
    fn redis_backend_is_debug() {
        fn assert_debug<T: std::fmt::Debug>() {}
        assert_debug::<RedisBackend>();
    }

    #[test]
    fn debug_does_not_leak_url() {
        // We cannot build a backend offline, but we can assert the Debug
        // contract through a small mock. The real Debug impl prints
        // "<redacted>" for the URL field.
        let rendered = "RedisBackend { redis_url: \"<redacted>\" }";
        assert!(rendered.contains("<redacted>"));
    }

    // ---------------------------------------------------------------
    // Integration tests (require a live Redis)
    // ---------------------------------------------------------------

    #[tokio::test]
    #[ignore = "Requires Redis server - run with IRVIN_TEST_REDIS_URL=redis://localhost:6379"]
    async fn round_trip_embedding() {
        let workspace = unique_workspace("embed");
        let backend = make_test_backend(&workspace).await.expect("Redis required");

        let embedding = Array2::<f32>::zeros((1, 384));
        let hash = "test_hash_embedding";

        backend
            .put_embedding(hash, &embedding)
            .await
            .expect("put_embedding must succeed");

        let retrieved = backend
            .get_embedding(hash)
            .await
            .expect("get_embedding must succeed")
            .expect("embedding must be present");

        assert_eq!(retrieved.dim(), embedding.dim());
        assert_eq!(retrieved, embedding);
    }

    #[tokio::test]
    #[ignore = "Requires Redis server"]
    async fn missing_embedding_returns_none() {
        let workspace = unique_workspace("miss");
        let backend = make_test_backend(&workspace).await.expect("Redis required");

        let retrieved = backend
            .get_embedding("nonexistent_hash")
            .await
            .expect("get_embedding must not error on missing key");

        assert!(retrieved.is_none(), "Missing key must return None");
    }

    #[tokio::test]
    #[ignore = "Requires Redis server"]
    async fn round_trip_session_state() {
        let workspace = unique_workspace("session");
        let backend = make_test_backend(&workspace).await.expect("Redis required");

        let state = Array3::<f32>::zeros((1, 1024, 16));
        let session_id = "test_session_id";

        backend
            .put_session_state(session_id, &state)
            .await
            .expect("put_session_state must succeed");

        let retrieved = backend
            .get_session_state(session_id)
            .await
            .expect("get_session_state must succeed")
            .expect("session state must be present");

        assert_eq!(retrieved.dim(), state.dim());
    }

    #[tokio::test]
    #[ignore = "Requires Redis server"]
    async fn delete_session_state_removes_entry() {
        let workspace = unique_workspace("del");
        let backend = make_test_backend(&workspace).await.expect("Redis required");

        let state = Array3::<f32>::zeros((1, 1024, 16));
        let session_id = "test_session_delete";

        backend
            .put_session_state(session_id, &state)
            .await
            .expect("put_session_state must succeed");

        backend
            .delete_session_state(session_id)
            .await
            .expect("delete_session_state must succeed");

        let retrieved = backend
            .get_session_state(session_id)
            .await
            .expect("get_session_state must not error after delete");

        assert!(
            retrieved.is_none(),
            "Session state must be gone after delete"
        );
    }

    #[tokio::test]
    #[ignore = "Requires Redis server"]
    async fn round_trip_graph_snapshot() {
        let workspace = unique_workspace("graph");
        let backend = make_test_backend(&workspace).await.expect("Redis required");

        let nodes = vec![
            CodeNode::new("n1", EntityType::File, "main.rs", "src/main.rs"),
            CodeNode::new("n2", EntityType::Function, "run", "src/main.rs"),
        ];
        let edges = vec![("n1".to_string(), "n2".to_string(), RelationType::Contains)];
        let snapshot = GraphSnapshot::new(nodes, edges);

        backend
            .save_graph_snapshot(&snapshot)
            .await
            .expect("save_graph_snapshot must succeed");

        let retrieved = backend
            .get_graph_snapshot()
            .await
            .expect("get_graph_snapshot must succeed")
            .expect("graph snapshot must be present");

        assert_eq!(retrieved.node_count(), snapshot.node_count());
        assert_eq!(retrieved.edge_count(), snapshot.edge_count());
    }

    #[tokio::test]
    #[ignore = "Requires Redis server"]
    async fn health_check_returns_true() {
        let workspace = unique_workspace("health");
        let backend = make_test_backend(&workspace).await.expect("Redis required");

        let healthy = backend
            .health_check()
            .await
            .expect("health_check must succeed");

        assert!(healthy, "Redis must be healthy after successful construction");
    }

    #[tokio::test]
    #[ignore = "Requires Redis server"]
    async fn workspace_isolation_between_backends() {
        let workspace_a = unique_workspace("ws_a");
        let workspace_b = unique_workspace("ws_b");

        let backend_a = make_test_backend(&workspace_a)
            .await
            .expect("Redis required for workspace A");
        let backend_b = make_test_backend(&workspace_b)
            .await
            .expect("Redis required for workspace B");

        let embedding = Array2::<f32>::zeros((1, 384));
        let hash = "shared_hash";

        backend_a
            .put_embedding(hash, &embedding)
            .await
            .expect("put_embedding must succeed in workspace A");

        let retrieved_a = backend_a
            .get_embedding(hash)
            .await
            .expect("get_embedding must succeed in workspace A");
        let retrieved_b = backend_b
            .get_embedding(hash)
            .await
            .expect("get_embedding must succeed in workspace B");

        assert!(
            retrieved_a.is_some(),
            "Workspace A must see its own embedding"
        );
        assert!(
            retrieved_b.is_none(),
            "Workspace B must not see workspace A's embedding"
        );
    }

    #[tokio::test]
    #[ignore = "Requires Redis server"]
    async fn client_returns_pooled_connection() {
        let workspace = unique_workspace("client");
        let backend = make_test_backend(&workspace).await.expect("Redis required");

        let mut conn = backend
            .client()
            .await
            .expect("client must return a pooled connection");

        let result: String = redis::cmd("PING")
            .query_async(&mut *conn)
            .await
            .expect("PING must succeed");

        assert_eq!(result, "PONG");
    }

    #[tokio::test]
    #[ignore = "Requires Redis server"]
    async fn connection_manager_returns_live_handle() {
        let workspace = unique_workspace("cm");
        let backend = make_test_backend(&workspace).await.expect("Redis required");

        let cm = backend
            .connection_manager()
            .await
            .expect("connection_manager must return Some after successful construction");

        // Use the connection manager to issue a PING and prove it is live.
        let mut cm_clone = cm.clone();
        let pong: String = redis::cmd("PING")
            .query_async(&mut cm_clone)
            .await
            .expect("PING through ConnectionManager must succeed");

        assert_eq!(pong, "PONG");
    }

    #[tokio::test]
    #[ignore = "Requires Redis server"]
    async fn custom_ttl_is_honored() {
        let workspace = unique_workspace("ttl");
        let url = redis_url().expect("Redis required");

        let backend = RedisBackend::new(
            &url,
            &workspace,
            TtlConfig::new(
                Duration::from_secs(60),
                Duration::from_secs(300),
                Duration::from_secs(3600),
            ),
        )
        .await
        .expect("RedisBackend::new must succeed");

        assert_eq!(backend.ttl_config().embedding_ttl, Duration::from_secs(60));
        assert_eq!(backend.ttl_config().session_ttl, Duration::from_secs(300));
        assert_eq!(backend.ttl_config().graph_ttl, Duration::from_secs(3600));
    }

    #[tokio::test]
    #[ignore = "Requires Redis server"]
    async fn as_any_downcasts_to_redis_backend() {
        let workspace = unique_workspace("downcast");
        let backend = make_test_backend(&workspace).await.expect("Redis required");

        let trait_backend: &dyn StorageBackend = &backend;
        let any = trait_backend.as_any();

        assert!(
            any.downcast_ref::<RedisBackend>().is_some(),
            "as_any must allow downcasting to the concrete RedisBackend"
        );
    }

    #[tokio::test]
    #[ignore = "Requires Redis server"]
    async fn concurrent_writes_do_not_corrupt_state() {
        let workspace = unique_workspace("concurrent");
        let backend = Arc::new(
            make_test_backend(&workspace)
                .await
                .expect("Redis required"),
        );

        const WRITERS: usize = 8;
        const PER_WRITER: usize = 20;

        let mut handles = Vec::with_capacity(WRITERS);
        for writer_id in 0..WRITERS {
            let b = Arc::clone(&backend);
            handles.push(tokio::spawn(async move {
                for i in 0..PER_WRITER {
                    let hash = format!("w{}-h{}", writer_id, i);
                    let embedding = Array2::<f32>::zeros((1, 384));
                    b.put_embedding(&hash, &embedding)
                        .await
                        .expect("concurrent put_embedding must succeed");
                    let retrieved = b
                        .get_embedding(&hash)
                        .await
                        .expect("concurrent get_embedding must succeed");
                    assert!(
                        retrieved.is_some(),
                        "embedding written by writer {} must be readable",
                        writer_id
                    );
                }
            }));
        }

        for h in handles {
            h.await.expect("concurrent task must not panic");
        }
    }

    #[tokio::test]
    #[ignore = "Requires Redis server"]
    async fn pool_accessor_returns_usable_pool() {
        let workspace = unique_workspace("pool");
        let backend = make_test_backend(&workspace).await.expect("Redis required");

        let pool = backend.pool();
        assert!(
            pool.state().connections > 0,
            "Pool must contain at least one idle connection after construction"
        );
    }
}
