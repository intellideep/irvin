//! Storage backend for the Irvin.
//!
//! This crate provides a unified storage abstraction with multiple backend
//! implementations, multi-tenant isolation via workspace-scoped keys, and
//! resilience patterns including circuit breakers and exponential backoff
//! retry logic.

/// Circuit breaker backend for resilient storage operations.
///
/// Implements the Decorator pattern to add circuit breaker protection to any
/// [`StorageBackend`](irvin_core::traits::StorageBackend). Uses two
/// independent circuit breakers (one for reads, one for writes) to allow
/// graceful degradation when the underlying storage backend is unavailable.
pub mod circuit_breaker_backend;

/// Circuit breaker factory for creating a complete suite of circuit breakers.
///
/// Provides [`CircuitBreakerSuite`], which creates and configures four
/// independent circuit breakers (redis_read, redis_write, llm, lsp) with
/// shared state store and metrics integration. Supports configuration from
/// environment variables or explicit [`irvin_config::SubsystemsConfig`].
#[cfg(feature = "circuit-breaker")]
pub mod circuit_breaker_factory;

/// Circuit state stores for persisting circuit breaker state.
///
/// Provides two implementations of the
/// [`CircuitStateStore`](irvin_core::circuit_breaker::CircuitStateStore)
/// trait: [`RedisCircuitStateStore`] for multi-instance deployments where
/// circuit state must survive process restarts, and
/// [`InMemoryCircuitStateStore`] for single-instance deployments or testing.
pub mod circuit_state_store;

/// Hybrid backend combining in-memory cache with Redis persistent storage.
///
/// Implements a two-tier caching strategy where Redis serves as the
/// authoritative source of truth and the in-memory cache provides
/// sub-microsecond access to hot data. Uses write-through (writes go to
/// Redis first, then populate the cache) and read-through (reads check the
/// cache first, falling back to Redis on miss) strategies.
pub mod hybrid_backend;

/// In-memory backend using `DashMap` for lock-free concurrent access.
///
/// Provides the fastest possible storage implementation with zero network
/// latency but no persistence across restarts. Suitable for testing,
/// development, and edge deployments where durability is not required.
pub mod memory_backend;

/// Redis backend with connection pooling, retry logic, and configurable TTLs.
///
/// Production-ready backend using `bb8` for connection pooling (max 10
/// connections), exponential backoff retry logic for transient failures, and
/// differentiated TTLs per data type (embeddings, sessions, graph snapshots).
/// Suitable for distributed deployments where multiple Irvin instances need
/// to share state.
pub mod redis_backend;

/// Retry utilities with exponential backoff and jitter.
///
/// Provides [`retry_with_backoff`], a generic retry mechanism for operations
/// that may fail due to transient issues such as network blips, Redis
/// reconnections, or temporary service unavailability. Uses exponential
/// backoff with jitter to prevent thundering herd problems.
pub mod retry;

/// Schema and migrations for SQLite databases.
///
/// Defines the master SQL schema applied when initializing a
/// [`SqliteBackend`]. Includes table definitions for embeddings, session
/// states, graph snapshots, memories, healer attempts, statistics, engrams,
/// swarms, loops, plans, and skills. The schema is idempotent and tracks
/// its version in the `irvin_metadata` table.
pub mod schema;

/// SQLite backend with WAL mode and read/write split.
///
/// Primary storage backend for most deployments. Uses a single SQLite
/// database file with WAL (Write-Ahead Logging) mode for concurrent reads
/// and a dedicated writer connection protected by a mutex for mutations.
/// Provides persistent storage with ACID guarantees and is the recommended
/// choice for production workloads that do not require Redis.
pub mod sqlite_backend;

/// Workspace-aware key management for multi-tenant isolation.
///
/// Defines the [`WorkspaceAware`] trait, which all storage backends
/// implement to provide key-generation methods that automatically prefix
/// every storage key with the workspace identifier. Ensures strict tenant
/// isolation across all backends.
pub mod workspace;

pub use circuit_breaker_backend::CircuitBreakerBackend;
#[cfg(feature = "circuit-breaker")]
pub use circuit_breaker_factory::CircuitBreakerSuite;
#[cfg(feature = "circuit-breaker")]
pub use circuit_state_store::{InMemoryCircuitStateStore, RedisCircuitStateStore};
pub use hybrid_backend::HybridBackend;
pub use memory_backend::MemoryBackend;
pub use redis_backend::{RedisBackend, TtlConfig};
pub use retry::retry_with_backoff;
pub use schema::{ensure_schema, schema_exists, MASTER_SCHEMA, SCHEMA_VERSION};
pub use sqlite_backend::SqliteBackend;
pub use workspace::WorkspaceAware;
