//! Persistent storage backend backed by a single SQLite database file.
//!
//! This module provides the durable storage layer for the entire Irvin engine.
//! Every subsystem that needs to persist state (embeddings, session states,
//! graph snapshots, memories, healer attempts, statistics, engrams, swarm
//! conflicts, plans, skills) writes to the same database file located at
//! `<workspace>/.irvin/irvin.db`.

use anyhow::{Context, Result};
use parking_lot::Mutex;
use rusqlite::Connection;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing::Instrument;
use tracing::{debug, info, instrument, Span};

use crate::schema::{ensure_schema, SCHEMA_VERSION};
use irvin_core::traits::StorageMetricsSink;

/// Internal representation of a serialized session state.
///
/// The `shape` field stores the three dimensions of the original `Array3` so
/// that non-cubic states (the common case for SSM hidden states) survive a
/// round trip through SQLite. The `data` field is the flattened row-major
/// representation of the array values.
#[derive(serde::Serialize, serde::Deserialize)]
struct SessionStatePayload {
    shape: [usize; 3],
    data: Vec<f32>,
}

/// Source of reader connections for the [`ReaderPool`].
enum ReaderSource {
    /// File-backed pool: each connection is an independent handle to the
    /// same WAL-mode database file, allowing true concurrent reads.
    FilePool(Mutex<Vec<Connection>>),
    /// In-memory mode: a single shared connection wrapped in `Arc<Mutex>`.
    /// Every `Connection::open_in_memory()` call creates a private database,
    /// so sharing is mandatory.
    Shared(Arc<Mutex<Connection>>),
}

/// Pool of reader connections for concurrent read operations.
///
/// The pool borrows connections on demand via [`ReaderPool::with_reader`],
/// runs the caller's closure, and returns the connection. If the closure
/// returns an error, the connection is discarded and replaced with a fresh
/// one so the pool never shrinks over time.
pub struct ReaderPool {
    source: ReaderSource,
    db_path: PathBuf,
    active_count: std::sync::atomic::AtomicUsize,
    metrics: Arc<dyn StorageMetricsSink>,
}

impl std::fmt::Debug for ReaderPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (mode, conn_count) = match &self.source {
            ReaderSource::FilePool(pool) => ("file", pool.lock().len()),
            ReaderSource::Shared(_) => ("shared", 1),
        };
        let active = self.active_count.load(std::sync::atomic::Ordering::Relaxed);
        f.debug_struct("ReaderPool")
            .field("mode", &mode)
            .field("connections", &conn_count)
            .field("active_count", &active)
            .field("metrics", &"<dyn StorageMetricsSink>")
            .finish()
    }
}

impl ReaderPool {
    /// Build a file-backed pool with `pool_size` independent connections.
    ///
    /// Every connection is opened against `db_path` with WAL, busy timeout,
    /// cache size and foreign keys configured identically to the writer.
    pub fn new(db_path: &Path, pool_size: usize) -> Result<Self> {
        let mut connections = Vec::with_capacity(pool_size);
        for _ in 0..pool_size {
            let conn =
                Connection::open(db_path).context("Failed to open reader connection")?;
            conn.execute_batch(
                "PRAGMA journal_mode=WAL;
                 PRAGMA synchronous=NORMAL;
                 PRAGMA busy_timeout=5000;
                 PRAGMA cache_size=-20000;
                 PRAGMA foreign_keys=ON;",
            )
            .context("Failed to set reader PRAGMAs")?;
            connections.push(conn);
        }
        Ok(Self {
            source: ReaderSource::FilePool(Mutex::new(connections)),
            db_path: db_path.to_path_buf(),
            active_count: std::sync::atomic::AtomicUsize::new(0),
            metrics: Arc::new(irvin_core::traits::NoopStorageMetricsSink),
        })
    }

    /// Build an in-memory pool wrapping a shared connection.
    ///
    /// All reads and writes serialize on the same mutex because each
    /// `Connection::open_in_memory()` creates a private database that no
    /// other connection can see.
    pub fn in_memory(shared: Arc<Mutex<Connection>>) -> Self {
        Self {
            source: ReaderSource::Shared(shared),
            db_path: PathBuf::from(":memory:"),
            active_count: std::sync::atomic::AtomicUsize::new(0),
            metrics: Arc::new(irvin_core::traits::NoopStorageMetricsSink),
        }
    }

    /// Replace the metrics sink used to report active reader count.
    ///
    /// Called by [`SqliteBackend::with_metrics_sink`] so that the pool and
    /// the backend share the same Prometheus gauge.
    fn set_metrics_sink(&mut self, sink: Arc<dyn StorageMetricsSink>) {
        self.metrics = sink;
    }

    /// Run `f` against a pooled connection, returning it afterwards.
    ///
    /// If `f` returns an error the connection is discarded and a fresh one
    /// is opened so the pool does not shrink over time. The active reader
    /// count is reported to the metrics sink for the entire duration of the
    /// call.
    #[instrument(skip(self, f), fields(active_readers))]
    pub fn with_reader<F, R>(&self, f: F) -> Result<R>
    where
        F: FnOnce(&Connection) -> Result<R>,
    {
        let active = self.active_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        self.metrics.set_reader_active(active as i64);

        let result = match &self.source {
            ReaderSource::Shared(shared) => {
                let guard = shared.lock();
                f(&guard)
            }
            ReaderSource::FilePool(pool) => {
                let mut guard = pool.lock();
                let conn = guard
                    .pop()
                    .ok_or_else(|| anyhow::anyhow!("Reader pool exhausted"))?;
                drop(guard);

                let result = f(&conn);

                let mut guard = pool.lock();
                if result.is_ok() {
                    guard.push(conn);
                } else if let Ok(new_conn) = Connection::open(&self.db_path) {
                    guard.push(new_conn);
                }
                result
            }
        };

        let active = self.active_count.fetch_sub(1, std::sync::atomic::Ordering::Relaxed) - 1;
        self.metrics.set_reader_active(active as i64);
        result
    }

    /// Number of callers currently inside [`ReaderPool::with_reader`].
    #[must_use]
    pub fn active_readers(&self) -> usize {
        self.active_count.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// SQLite-backed storage backend providing persistent, workspace-scoped
/// storage for every subsystem of the Irvin engine.
///
/// Construct one instance per workspace with [`SqliteBackend::new`] and share
/// it as `Arc<SqliteBackend>` across every subsystem that needs durable
/// storage. The backend owns a dedicated writer connection and a pool of
/// reader connections; all public methods are safe to call concurrently from
/// any number of Tokio tasks.
pub struct SqliteBackend {
    writer: Arc<Mutex<Connection>>,
    reader_pool: Arc<ReaderPool>,
    path: PathBuf,
    workspace_id: String,
    metrics: Arc<dyn StorageMetricsSink>,
}

impl std::fmt::Debug for SqliteBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SqliteBackend")
            .field("path", &self.path)
            .field("workspace_id", &self.workspace_id)
            .field("reader_pool", &self.reader_pool)
            .finish()
    }
}

impl SqliteBackend {
    /// Create a new handle that shares the same underlying connections.
    ///
    /// This is cheaper than cloning the `Arc<SqliteBackend>` when you need
    /// an owned `SqliteBackend` value (for instance, to pass to a subsystem
    /// that does not accept `Arc`). The writer mutex, reader pool and
    /// metrics sink are all shared via `Arc`.
    pub fn clone_instance(other: &Self) -> Self {
        Self {
            writer: Arc::clone(&other.writer),
            reader_pool: Arc::clone(&other.reader_pool),
            path: other.path.clone(),
            workspace_id: other.workspace_id.clone(),
            metrics: Arc::clone(&other.metrics),
        }
    }

    /// Open the database at `<workspace>/.irvin/irvin.db`, apply pragmas and
    /// run any pending schema migrations.
    ///
    /// The reader pool size defaults to twice the number of available CPU
    /// threads, which is the sweet spot for read-heavy workloads under WAL
    /// mode.
    pub fn new(workspace_path: &Path, workspace_id: &str) -> Result<Self> {
        let irvin_dir = workspace_path.join(".irvin");
        std::fs::create_dir_all(&irvin_dir).context("Failed to create .irvin directory")?;

        let db_path = irvin_dir.join("irvin.db");

        let writer_conn =
            Connection::open(&db_path).context("Failed to open SQLite database")?;

        writer_conn
            .execute_batch(
                "PRAGMA journal_mode=WAL;
                 PRAGMA synchronous=NORMAL;
                 PRAGMA busy_timeout=5000;
                 PRAGMA cache_size=-20000;
                 PRAGMA foreign_keys=ON;",
            )
            .context("Failed to set writer PRAGMAs")?;

        ensure_schema(&writer_conn).context("Failed to initialize database schema")?;

        let pool_size = std::thread::available_parallelism()
            .map(|p| p.get() * 2)
            .unwrap_or(4);

        let reader_pool =
            ReaderPool::new(&db_path, pool_size).context("Failed to create reader pool")?;

        info!(
            path = %db_path.display(),
            workspace_id = workspace_id,
            schema_version = SCHEMA_VERSION,
            reader_pool_size = pool_size,
            "SQLite backend initialized with WAL mode and read/write split"
        );

        Ok(Self {
            writer: Arc::new(Mutex::new(writer_conn)),
            reader_pool: Arc::new(reader_pool),
            path: db_path,
            workspace_id: workspace_id.to_string(),
            metrics: Arc::new(irvin_core::traits::NoopStorageMetricsSink),
        })
    }

    /// Open an in-memory database where reads and writes share a single
    /// connection.
    ///
    /// This is the right choice for test suites and for single-tenant edge
    /// deployments that do not need persistence across restarts.
    pub fn new_in_memory() -> Result<Self> {
        let writer_conn = Connection::open_in_memory()
            .context("Failed to open in-memory SQLite database")?;
        writer_conn
            .execute_batch(
                "PRAGMA foreign_keys=ON;
                 PRAGMA busy_timeout=5000;
                 PRAGMA cache_size=-20000;",
            )
            .context("Failed to set in-memory PRAGMAs")?;
        ensure_schema(&writer_conn).context("Failed to initialize in-memory schema")?;

        let writer = Arc::new(Mutex::new(writer_conn));
        let reader_pool = Arc::new(ReaderPool::in_memory(Arc::clone(&writer)));

        info!(
            workspace_id = "in-memory",
            schema_version = SCHEMA_VERSION,
            "In-memory SQLite backend initialized (shared-connection mode)"
        );

        Ok(Self {
            writer,
            reader_pool,
            path: PathBuf::from(":memory:"),
            workspace_id: "in-memory".to_string(),
            metrics: Arc::new(irvin_core::traits::NoopStorageMetricsSink),
        })
    }

    /// Inject a custom metrics sink for observability.
    ///
    /// The sink is propagated to both the backend and the reader pool so
    /// that `set_reader_active` and `set_writer_queue_depth` are reported
    /// through the same Prometheus registry.
    pub fn with_metrics_sink(mut self, sink: Arc<dyn StorageMetricsSink>) -> Self {
        let reader_pool = Arc::get_mut(&mut self.reader_pool)
            .expect("with_metrics_sink must be called before the reader pool is shared");
        reader_pool.set_metrics_sink(Arc::clone(&sink));
        self.metrics = sink;
        self
    }

    /// Workspace identifier this backend is scoped to.
    #[must_use]
    pub fn workspace_id(&self) -> &str {
        &self.workspace_id
    }

    /// Filesystem path of the underlying database file, or `:memory:` for
    /// in-memory backends.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Verify database connectivity by executing a trivial query.
    pub async fn health_check(&self) -> Result<bool> {
        let reader_pool = Arc::clone(&self.reader_pool);
        let span = Span::current();

        let result = tokio::task::spawn_blocking(move || {
            reader_pool.with_reader(|conn| {
                conn.query_row("SELECT 1", [], |row| row.get::<_, i32>(0))
                    .map(|_| true)
                    .map_err(|e| anyhow::anyhow!("SQLite health check failed: {}", e))
            })
        })
        .instrument(span)
        .await
        .context("Health check task panicked")??;

        debug!("SQLite health check passed");
        Ok(result)
    }

    /// Run the closure inside a single transaction on the writer connection,
    /// committing on success and rolling back on failure.
    ///
    /// This is the primary mechanism for batching multiple writes atomically.
    /// The `irvin-stats` crate uses it to flush an entire batch of telemetry
    /// events in one round trip.
    pub fn transaction<F, T>(&self, f: F) -> Result<T>
    where
        F: FnOnce(&Connection) -> Result<T>,
    {
        let guard = self.writer.lock();
        guard.execute_batch("BEGIN TRANSACTION")?;
        let result = f(&guard);
        if result.is_ok() {
            guard.execute_batch("COMMIT")?;
        } else {
            guard.execute_batch("ROLLBACK")?;
        }
        result
    }

    /// Reclaim unused space and defragment the database file.
    ///
    /// This is an expensive operation that rewrites the entire database. Call
    /// it during maintenance windows or after large deletions, never on the
    /// hot path.
    pub async fn vacuum(&self) -> Result<()> {
        let writer = Arc::clone(&self.writer);
        let span = Span::current();

        tokio::task::spawn_blocking(move || {
            let guard = writer.lock();
            guard.execute_batch("VACUUM").context("Failed to vacuum database")
        })
        .instrument(span)
        .await
        .context("Vacuum task panicked")?
    }

    /// Run a blocking closure on a dedicated thread using the writer
    /// connection.
    pub async fn with_writer<F, T>(&self, f: F) -> Result<T>
    where
        F: FnOnce(&Connection) -> Result<T> + Send + 'static,
        T: Send + 'static,
    {
        let writer = Arc::clone(&self.writer);
        let span = Span::current();

        tokio::task::spawn_blocking(move || {
            let guard = writer.lock();
            f(&guard)
        })
        .instrument(span)
        .await
        .context("Database operation panicked")?
    }

    /// Run a blocking closure on a dedicated thread using a reader
    /// connection from the pool.
    pub async fn with_reader_async<F, T>(&self, f: F) -> Result<T>
    where
        F: FnOnce(&Connection) -> Result<T> + Send + 'static,
        T: Send + 'static,
    {
        let reader_pool = Arc::clone(&self.reader_pool);
        let span = Span::current();

        tokio::task::spawn_blocking(move || reader_pool.with_reader(f))
            .instrument(span)
            .await
            .context("Database operation panicked")?
    }

    /// Read a value from the `irvin_metadata` key-value table.
    pub fn metadata_get(&self, key: &str) -> Result<Option<String>> {
        self.reader_pool.with_reader(|conn| {
            let result = conn.query_row(
                "SELECT value FROM irvin_metadata WHERE key = ?1",
                [key],
                |row| row.get::<_, String>(0),
            );
            match result {
                Ok(value) => Ok(Some(value)),
                Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
                Err(e) => Err(anyhow::anyhow!("Failed to get metadata: {}", e)),
            }
        })
    }

    /// Insert or replace a value in the `irvin_metadata` key-value table.
    pub fn metadata_set(&self, key: &str, value: &str) -> Result<()> {
        let guard = self.writer.lock();
        guard
            .execute(
                "INSERT OR REPLACE INTO irvin_metadata (key, value, updated_at) VALUES (?1, ?2, unixepoch())",
                rusqlite::params![key, value],
            )
            .context("Failed to set metadata")?;
        Ok(())
    }

    /// Atomically increment a counter in `stats_aggregates`, inserting the
    /// key when absent.
    pub fn aggregate_increment(&self, key: &str, amount: i64) -> Result<()> {
        let guard = self.writer.lock();
        guard
            .execute(
                "INSERT INTO stats_aggregates (key, value, updated_at) VALUES (?1, ?2, unixepoch())
                 ON CONFLICT(key) DO UPDATE SET value = value + ?2, updated_at = unixepoch()",
                rusqlite::params![key, amount],
            )
            .context("Failed to increment aggregate")?;
        Ok(())
    }

    /// Read a counter from `stats_aggregates`, returning zero when the key
    /// is absent.
    pub fn aggregate_get(&self, key: &str) -> Result<i64> {
        self.reader_pool.with_reader(|conn| {
            let result = conn.query_row(
                "SELECT value FROM stats_aggregates WHERE key = ?1",
                [key],
                |row| row.get::<_, i64>(0),
            );
            match result {
                Ok(value) => Ok(value),
                Err(rusqlite::Error::QueryReturnedNoRows) => Ok(0),
                Err(e) => Err(anyhow::anyhow!("Failed to get aggregate: {}", e)),
            }
        })
    }

    /// Reset every counter in `stats_aggregates` to zero.
    pub fn aggregate_reset(&self) -> Result<()> {
        let guard = self.writer.lock();
        guard
            .execute_batch("UPDATE stats_aggregates SET value = 0, updated_at = unixepoch()")
            .context("Failed to reset aggregates")?;
        Ok(())
    }

    /// Borrow the reader pool for external use.
    ///
    /// Exposed so that `irvin-stats` can run its own queries against the
    /// same pool without going through the `StorageBackend` trait.
    #[must_use]
    pub fn reader_pool(&self) -> Arc<ReaderPool> {
        Arc::clone(&self.reader_pool)
    }

    /// Borrow the writer connection for direct operations.
    ///
    /// Exposed so that subsystems that need to run complex write batches
    /// (for instance, `irvin-engram` or `irvin-loops`) can do so without
    /// going through the `StorageBackend` trait.
    #[must_use]
    pub fn writer(&self) -> Arc<Mutex<Connection>> {
        Arc::clone(&self.writer)
    }

    /// Alias for [`SqliteBackend::writer`], kept for backward compatibility
    /// with subsystems that were written before the read/write split.
    #[must_use]
    pub fn connection(&self) -> Arc<Mutex<Connection>> {
        Arc::clone(&self.writer)
    }
}

#[async_trait::async_trait]
impl irvin_core::traits::StorageBackend for SqliteBackend {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    async fn get_session_state(
        &self,
        session_id: &str,
    ) -> irvin_core::Result<Option<ndarray::Array3<f32>>> {
        let key = format!("session_state:{}", session_id);
        let data = self
            .metadata_get(&key)
            .map_err(|e| irvin_core::IrvinError::storage(e.to_string()))?;

        match data {
            Some(json_str) => {
                // Try the new shape-preserving format first.
                if let Ok(payload) = serde_json::from_str::<SessionStatePayload>(&json_str) {
                    let arr = ndarray::Array3::from_shape_vec(payload.shape, payload.data)
                        .map_err(|e| {
                            irvin_core::IrvinError::storage(format!(
                                "Failed to create array from payload: {}",
                                e
                            ))
                        })?;
                    return Ok(Some(arr));
                }

                // Fall back to the legacy flat-array format, which assumed
                // cubic dimensions. This path is only hit for databases
                // written by older versions of the engine.
                let values: Vec<f32> = serde_json::from_str(&json_str).map_err(|e| {
                    irvin_core::IrvinError::storage(format!("Failed to deserialize state: {}", e))
                })?;

                let shape_len = (values.len() as f64).cbrt().round() as usize;
                if shape_len == 0 || values.len() != shape_len * shape_len * shape_len {
                    return Err(irvin_core::IrvinError::storage(
                        "Invalid state dimensions in legacy format",
                    ));
                }

                let arr = ndarray::Array3::from_shape_vec(
                    (shape_len, shape_len, shape_len),
                    values,
                )
                .map_err(|e| {
                    irvin_core::IrvinError::storage(format!("Failed to create array: {}", e))
                })?;
                Ok(Some(arr))
            }
            None => Ok(None),
        }
    }

    async fn put_session_state(
        &self,
        session_id: &str,
        state: &ndarray::Array3<f32>,
    ) -> irvin_core::Result<()> {
        let key = format!("session_state:{}", session_id);
        let (d0, d1, d2) = state.dim();
        let payload = SessionStatePayload {
            shape: [d0, d1, d2],
            data: state.iter().copied().collect(),
        };
        let json_str = serde_json::to_string(&payload).map_err(|e| {
            irvin_core::IrvinError::storage(format!("Failed to serialize state: {}", e))
        })?;

        self.metadata_set(&key, &json_str)
            .map_err(|e| irvin_core::IrvinError::storage(e.to_string()))
    }

    async fn get_embedding(
        &self,
        hash: &str,
    ) -> irvin_core::Result<Option<ndarray::Array2<f32>>> {
        let reader_pool = Arc::clone(&self.reader_pool);
        let hash = hash.to_string();
        let span = Span::current();

        let result = tokio::task::spawn_blocking(move || {
            reader_pool.with_reader(|conn| {
                let query_result = conn.query_row(
                    "SELECT embedding FROM embeddings WHERE hash = ?1",
                    [&hash],
                    |row| row.get::<_, Vec<u8>>(0),
                );

                match query_result {
                    Ok(blob) => {
                        let arr: ndarray::Array2<f32> = bincode::deserialize(&blob)
                            .map_err(|e| anyhow::anyhow!("Failed to deserialize embedding: {}", e))?;
                        Ok(Some(arr))
                    }
                    Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
                    Err(e) => Err(anyhow::anyhow!("Failed to get embedding: {}", e)),
                }
            })
        })
        .instrument(span)
        .await
        .map_err(|e| irvin_core::IrvinError::storage(format!("Task panicked: {}", e)))?
        .map_err(|e| {
            irvin_core::IrvinError::storage_with_source("embedding retrieval failed", e)
        })?;

        Ok(result)
    }

    async fn put_embedding(
        &self,
        hash: &str,
        embedding: &ndarray::Array2<f32>,
    ) -> irvin_core::Result<()> {
        let writer = Arc::clone(&self.writer);
        let hash = hash.to_string();
        let hash_debug = hash.clone();
        let data = bincode::serialize(embedding).map_err(|e| {
            irvin_core::IrvinError::storage_with_source("failed to serialize embedding", e)
        })?;
        let span = Span::current();

        tokio::task::spawn_blocking(move || {
            let guard = writer.lock();
            guard
                .execute(
                    "INSERT OR REPLACE INTO embeddings (hash, embedding, created_at) VALUES (?1, ?2, unixepoch())",
                    rusqlite::params![hash, data],
                )
                .context("Failed to save embedding")
        })
        .instrument(span)
        .await
        .map_err(|e| irvin_core::IrvinError::storage(format!("Task panicked: {}", e)))?
        .map_err(|e| {
            irvin_core::IrvinError::storage_with_source("embedding storage failed", e)
        })?;

        debug!(hash = %hash_debug, "Saved embedding");
        Ok(())
    }

    async fn delete_session_state(&self, session_id: &str) -> irvin_core::Result<()> {
        let writer = Arc::clone(&self.writer);
        let session_id = session_id.to_string();
        let span = Span::current();

        tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
            let guard = writer.lock();
            // Delete from both the metadata table (current format) and the
            // dedicated session_states table (legacy format) so that old
            // rows written by previous engine versions are also cleaned up.
            guard
                .execute(
                    "DELETE FROM irvin_metadata WHERE key = ?1",
                    rusqlite::params![format!("session_state:{}", session_id)],
                )
                .context("Failed to delete session state from metadata")?;
            guard
                .execute(
                    "DELETE FROM session_states WHERE session_id = ?1",
                    rusqlite::params![session_id],
                )
                .context("Failed to delete session state from session_states table")?;
            Ok(())
        })
        .instrument(span)
        .await
        .map_err(|e| irvin_core::IrvinError::storage(format!("Task panicked: {}", e)))?
        .map_err(|e: anyhow::Error| {
            irvin_core::IrvinError::storage_with_source("session state deletion failed", e)
        })?;

        Ok(())
    }

    async fn get_graph_snapshot(
        &self,
    ) -> irvin_core::Result<Option<irvin_core::types::GraphSnapshot>> {
        let reader_pool = Arc::clone(&self.reader_pool);
        let workspace_id = self.workspace_id.clone();
        let span = Span::current();

        let result = tokio::task::spawn_blocking(move || {
            reader_pool.with_reader(|conn| {
                let query_result = conn.query_row(
                    "SELECT snapshot_blob, node_count, edge_count, serialized_at
                     FROM graph_snapshots WHERE workspace_id = ?1",
                    [&workspace_id],
                    |row| {
                        Ok((
                            row.get::<_, Vec<u8>>(0)?,
                            row.get::<_, i64>(1)?,
                            row.get::<_, i64>(2)?,
                            row.get::<_, i64>(3)?,
                        ))
                    },
                );

                match query_result {
                    Ok((blob, _node_count, _edge_count, _serialized_at)) => {
                        let snapshot: irvin_core::types::GraphSnapshot = serde_json::from_slice(&blob)
                            .map_err(|e| anyhow::anyhow!("Failed to deserialize graph snapshot: {}", e))?;

                        debug!(
                            workspace_id = %workspace_id,
                            nodes = snapshot.node_count(),
                            edges = snapshot.edge_count(),
                            "Loaded graph snapshot"
                        );

                        Ok(Some(snapshot))
                    }
                    Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
                    Err(e) => Err(anyhow::anyhow!("Failed to get graph snapshot: {}", e)),
                }
            })
        })
        .instrument(span)
        .await
        .map_err(|e| irvin_core::IrvinError::storage(format!("Task panicked: {}", e)))?
        .map_err(|e| irvin_core::IrvinError::storage(e.to_string()))?;

        Ok(result)
    }

    async fn save_graph_snapshot(
        &self,
        snapshot: &irvin_core::types::GraphSnapshot,
    ) -> irvin_core::Result<()> {
        let writer = Arc::clone(&self.writer);
        let workspace_id = self.workspace_id.clone();
        let data = serde_json::to_vec(snapshot).map_err(|e| {
            irvin_core::IrvinError::storage_with_source("failed to serialize graph snapshot", e)
        })?;
        let node_count = snapshot.node_count() as i64;
        let edge_count = snapshot.edge_count() as i64;
        let span = Span::current();

        tokio::task::spawn_blocking(move || {
            let guard = writer.lock();
            guard
                .execute(
                    "INSERT OR REPLACE INTO graph_snapshots (workspace_id, snapshot_blob, node_count, edge_count, serialized_at)
                     VALUES (?1, ?2, ?3, ?4, unixepoch())",
                    rusqlite::params![workspace_id, data, node_count, edge_count],
                )
                .context("Failed to save graph snapshot")
        })
        .instrument(span)
        .await
        .map_err(|e| irvin_core::IrvinError::storage(format!("Task panicked: {}", e)))?
        .map_err(|e| irvin_core::IrvinError::storage(e.to_string()))?;

        debug!(
            nodes = node_count,
            edges = edge_count,
            "Saved graph snapshot"
        );
        Ok(())
    }

    async fn health_check(&self) -> irvin_core::Result<bool> {
        self.health_check()
            .await
            .map_err(|e| irvin_core::IrvinError::storage(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_core::traits::StorageBackend;
    use irvin_core::types::{CodeNode, EntityType, GraphSnapshot, RelationType};
    use ndarray::{Array2, Array3};
    use tempfile::TempDir;

    /// Build a file-backed backend in a temporary directory.
    fn make_file_backend() -> (SqliteBackend, TempDir) {
        let dir = TempDir::new().expect("tempdir must create");
        let backend =
            SqliteBackend::new(dir.path(), "test-workspace").expect("file backend must build");
        (backend, dir)
    }

    /// Build an in-memory backend.
    fn make_memory_backend() -> SqliteBackend {
        SqliteBackend::new_in_memory().expect("in-memory backend must build")
    }

    #[test]
    fn new_creates_database_file() {
        let (backend, dir) = make_file_backend();
        assert!(dir.path().join(".irvin").join("irvin.db").exists());
        assert_eq!(backend.workspace_id(), "test-workspace");
        assert!(backend.path().ends_with("irvin.db"));
    }

    #[test]
    fn new_in_memory_uses_memory_path() {
        let backend = make_memory_backend();
        assert_eq!(backend.path(), Path::new(":memory:"));
        assert_eq!(backend.workspace_id(), "in-memory");
    }

    #[test]
    fn clone_instance_shares_connections() {
        let (backend, _dir) = make_file_backend();
        let cloned = SqliteBackend::clone_instance(&backend);
        assert!(Arc::ptr_eq(&backend.writer, &cloned.writer));
        // reader_pool is an Arc<ReaderPool> field; verify both backends
        // point to the same allocation by comparing the inner pointers.
        assert_eq!(
            Arc::as_ptr(&backend.reader_pool()),
            Arc::as_ptr(&cloned.reader_pool()),
            "cloned backend must share the same ReaderPool Arc"
        );
    }

    #[test]
    fn connection_is_alias_for_writer() {
        let backend = make_memory_backend();
        assert!(Arc::ptr_eq(&backend.writer(), &backend.connection()));
    }

    #[tokio::test]
    async fn health_check_succeeds_on_valid_database() {
        let backend = make_memory_backend();
        assert!(backend.health_check().await.expect("health check must succeed"));
    }

    #[tokio::test]
    async fn health_check_via_trait_succeeds() {
        let backend = make_memory_backend();
        let trait_backend: &dyn StorageBackend = &backend;
        assert!(trait_backend
            .health_check()
            .await
            .expect("trait health check must succeed"));
    }

    #[test]
    fn metadata_round_trip() {
        let backend = make_memory_backend();
        assert!(backend
            .metadata_get("missing")
            .expect("get must not error")
            .is_none());

        backend
            .metadata_set("key1", "value1")
            .expect("set must succeed");
        assert_eq!(
            backend.metadata_get("key1").expect("get must succeed"),
            Some("value1".to_string())
        );

        backend
            .metadata_set("key1", "value2")
            .expect("overwrite must succeed");
        assert_eq!(
            backend.metadata_get("key1").expect("get must succeed"),
            Some("value2".to_string())
        );
    }

    #[test]
    fn aggregate_increment_creates_and_bumps() {
        let backend = make_memory_backend();
        assert_eq!(
            backend.aggregate_get("counter").expect("get must succeed"),
            0
        );

        backend
            .aggregate_increment("counter", 5)
            .expect("increment must succeed");
        assert_eq!(backend.aggregate_get("counter").expect("get must succeed"), 5);

        backend
            .aggregate_increment("counter", 3)
            .expect("increment must succeed");
        assert_eq!(backend.aggregate_get("counter").expect("get must succeed"), 8);
    }

    #[test]
    fn aggregate_reset_zeroes_everything() {
        let backend = make_memory_backend();
        backend.aggregate_increment("a", 10).expect("inc a");
        backend.aggregate_increment("b", 20).expect("inc b");
        backend.aggregate_reset().expect("reset must succeed");

        assert_eq!(backend.aggregate_get("a").expect("get a"), 0);
        assert_eq!(backend.aggregate_get("b").expect("get b"), 0);
    }

    #[test]
    fn transaction_commits_on_success() {
        let backend = make_memory_backend();
        let result = backend.transaction(|conn| {
            conn.execute(
                "INSERT INTO irvin_metadata (key, value) VALUES ('tx_key', 'tx_value')",
                [],
            )?;
            Ok(42)
        });
        assert_eq!(result.expect("transaction must succeed"), 42);
        assert_eq!(
            backend.metadata_get("tx_key").expect("get must succeed"),
            Some("tx_value".to_string())
        );
    }

    #[test]
    fn transaction_rolls_back_on_failure() {
        let backend = make_memory_backend();
        let result: Result<i32> = backend.transaction(|conn| {
            conn.execute(
                "INSERT INTO irvin_metadata (key, value) VALUES ('rollback_key', 'should_not_persist')",
                [],
            )?;
            Err(anyhow::anyhow!("intentional failure"))
        });
        assert!(result.is_err());
        assert!(backend
            .metadata_get("rollback_key")
            .expect("get must succeed")
            .is_none());
    }

    #[tokio::test]
    async fn vacuum_succeeds_on_empty_database() {
        let backend = make_memory_backend();
        backend.vacuum().await.expect("vacuum must succeed");
    }

    #[tokio::test]
    async fn embedding_round_trip() {
        let backend = make_memory_backend();
        let embedding = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
            .expect("shape must match");

        backend
            .put_embedding("hash-1", &embedding)
            .await
            .expect("put must succeed");

        let retrieved = backend
            .get_embedding("hash-1")
            .await
            .expect("get must succeed")
            .expect("embedding must exist");

        assert_eq!(retrieved.dim(), (2, 3));
        assert_eq!(retrieved, embedding);
    }

    #[tokio::test]
    async fn embedding_missing_returns_none() {
        let backend = make_memory_backend();
        let result = backend
            .get_embedding("nonexistent")
            .await
            .expect("get must not error");
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn embedding_overwrite_replaces_previous() {
        let backend = make_memory_backend();
        let v1 = Array2::from_shape_vec((1, 2), vec![1.0, 2.0]).expect("v1");
        let v2 = Array2::from_shape_vec((1, 2), vec![3.0, 4.0]).expect("v2");

        backend.put_embedding("h", &v1).await.expect("put v1");
        backend.put_embedding("h", &v2).await.expect("put v2");

        let retrieved = backend
            .get_embedding("h")
            .await
            .expect("get")
            .expect("must exist");
        assert_eq!(retrieved, v2);
    }

    #[tokio::test]
    async fn session_state_round_trip_cubic() {
        let backend = make_memory_backend();
        let state = Array3::<f32>::zeros((2, 2, 2));

        backend
            .put_session_state("sess-1", &state)
            .await
            .expect("put must succeed");

        let retrieved = backend
            .get_session_state("sess-1")
            .await
            .expect("get must succeed")
            .expect("state must exist");

        assert_eq!(retrieved.dim(), (2, 2, 2));
    }

    #[tokio::test]
    async fn session_state_round_trip_non_cubic() {
        // This is the critical test: the SSM hidden state is typically
        // (batch=1, d_inner=1024, d_state=16), which is NOT cubic.
        let backend = make_memory_backend();
        let state = Array3::<f32>::zeros((1, 64, 16));

        backend
            .put_session_state("ssm-state", &state)
            .await
            .expect("put must succeed");

        let retrieved = backend
            .get_session_state("ssm-state")
            .await
            .expect("get must succeed")
            .expect("state must exist");

        assert_eq!(
            retrieved.dim(),
            (1, 64, 16),
            "non-cubic dimensions must survive the round trip"
        );
    }

    #[tokio::test]
    async fn session_state_missing_returns_none() {
        let backend = make_memory_backend();
        let result = backend
            .get_session_state("nonexistent")
            .await
            .expect("get must not error");
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn session_state_delete_removes_entry() {
        let backend = make_memory_backend();
        let state = Array3::<f32>::zeros((2, 2, 2));

        backend
            .put_session_state("to-delete", &state)
            .await
            .expect("put");
        assert!(backend
            .get_session_state("to-delete")
            .await
            .expect("get")
            .is_some());

        backend
            .delete_session_state("to-delete")
            .await
            .expect("delete must succeed");

        assert!(backend
            .get_session_state("to-delete")
            .await
            .expect("get after delete")
            .is_none());
    }

    #[tokio::test]
    async fn session_state_delete_nonexistent_is_silent() {
        let backend = make_memory_backend();
        backend
            .delete_session_state("ghost")
            .await
            .expect("delete of missing key must not error");
    }

    #[tokio::test]
    async fn graph_snapshot_round_trip() {
        let backend = make_memory_backend();
        let nodes = vec![
            CodeNode::new("n1", EntityType::File, "main.rs", "src/main.rs"),
            CodeNode::new("n2", EntityType::Function, "run", "src/main.rs"),
        ];
        let edges = vec![("n1".to_string(), "n2".to_string(), RelationType::Contains)];
        let snapshot = GraphSnapshot::new(nodes, edges);

        backend
            .save_graph_snapshot(&snapshot)
            .await
            .expect("save must succeed");

        let retrieved = backend
            .get_graph_snapshot()
            .await
            .expect("get must succeed")
            .expect("snapshot must exist");

        assert_eq!(retrieved.node_count(), 2);
        assert_eq!(retrieved.edge_count(), 1);
    }

    #[tokio::test]
    async fn graph_snapshot_missing_returns_none() {
        let backend = make_memory_backend();
        let result = backend
            .get_graph_snapshot()
            .await
            .expect("get must not error");
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn graph_snapshot_overwrite_replaces_previous() {
        let backend = make_memory_backend();

        let snap1 = GraphSnapshot::new(
            vec![CodeNode::new("a", EntityType::File, "a.rs", "a.rs")],
            vec![],
        );
        backend.save_graph_snapshot(&snap1).await.expect("save 1");

        let snap2 = GraphSnapshot::new(
            vec![
                CodeNode::new("b", EntityType::File, "b.rs", "b.rs"),
                CodeNode::new("c", EntityType::File, "c.rs", "c.rs"),
            ],
            vec![],
        );
        backend.save_graph_snapshot(&snap2).await.expect("save 2");

        let retrieved = backend
            .get_graph_snapshot()
            .await
            .expect("get")
            .expect("must exist");
        assert_eq!(retrieved.node_count(), 2);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn reader_pool_active_count_tracks_concurrent_readers() {
        let backend = make_memory_backend();
        let pool = backend.reader_pool();
        assert_eq!(pool.active_readers(), 0);
        const NUM_READERS: usize = 3;
        let barrier = Arc::new(tokio::sync::Barrier::new(NUM_READERS + 1));
        let mut handles = Vec::new();
        for _ in 0..NUM_READERS {
            let pool = Arc::clone(&pool);
            let barrier = Arc::clone(&barrier);
            handles.push(tokio::spawn(async move {
                barrier.wait().await;
                pool.with_reader(|conn| {
                    std::thread::sleep(std::time::Duration::from_millis(100));
                    conn.query_row("SELECT 1", [], |row| row.get::<_, i32>(0))
                        .map_err(|e| anyhow::anyhow!("{}", e))
                })
            }));
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        barrier.wait().await;
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        let active = pool.active_readers();
        assert!(
            active >= 1,
            "at least one reader must be active, got {}",
            active
        );
        for h in handles {
            h.await.expect("task must not panic").expect("query must succeed");
        }
        assert_eq!(pool.active_readers(), 0);
    }

    #[test]
    fn reader_pool_with_reader_propagates_errors() {
        let backend = make_memory_backend();
        let pool = backend.reader_pool();

        let result: Result<i32> = pool.with_reader(|_conn| Err(anyhow::anyhow!("intentional error")));
        assert!(result.is_err());
        assert_eq!(
            result.unwrap_err().to_string(),
            "intentional error"
        );
    }

    #[derive(Debug, Default)]
    struct MockMetricsSink {
        reader_active: std::sync::atomic::AtomicI64,
        writer_depth: std::sync::atomic::AtomicI64,
        batch_sizes: Mutex<Vec<usize>>,
        dropped: std::sync::atomic::AtomicU64,
    }

    impl StorageMetricsSink for MockMetricsSink {
        fn set_reader_active(&self, count: i64) {
            self.reader_active
                .store(count, std::sync::atomic::Ordering::Relaxed);
        }
        fn set_writer_queue_depth(&self, depth: i64) {
            self.writer_depth
                .store(depth, std::sync::atomic::Ordering::Relaxed);
        }
        fn observe_batch_size(&self, size: usize) {
            self.batch_sizes.lock().push(size);
        }
        fn increment_dropped_events(&self) {
            self.dropped
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    #[test]
    fn with_metrics_sink_propagates_to_reader_pool() {
        let sink = Arc::new(MockMetricsSink::default());
        let backend = SqliteBackend::new_in_memory()
            .expect("backend must build")
            .with_metrics_sink(Arc::clone(&sink) as Arc<dyn StorageMetricsSink>);

        // Run a read and verify the sink was called.
        backend
            .reader_pool()
            .with_reader(|conn| {
                conn.query_row("SELECT 1", [], |row| row.get::<_, i32>(0))
                    .map_err(|e| anyhow::anyhow!("{}", e))
            })
            .expect("query must succeed");

        // After the query completes, active readers should be back to 0.
        assert_eq!(
            sink.reader_active
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );
    }

    #[tokio::test]
    async fn with_writer_runs_on_blocking_thread() {
        let backend = make_memory_backend();
        let result = backend
            .with_writer(|conn| {
                conn.execute(
                    "INSERT INTO irvin_metadata (key, value) VALUES ('async_key', 'async_value')",
                    [],
                )
                .map_err(|e| anyhow::anyhow!("{}", e))
            })
            .await
            .expect("with_writer must succeed");

        assert_eq!(result, 1);
        assert_eq!(
            backend.metadata_get("async_key").expect("get"),
            Some("async_value".to_string())
        );
    }

    #[tokio::test]
    async fn with_reader_async_runs_on_blocking_thread() {
        let backend = make_memory_backend();
        backend
            .metadata_set("async_read", "hello")
            .expect("set must succeed");

        let result = backend
            .with_reader_async(|conn| {
                conn.query_row(
                    "SELECT value FROM irvin_metadata WHERE key = 'async_read'",
                    [],
                    |row| row.get::<_, String>(0),
                )
                .map_err(|e| anyhow::anyhow!("{}", e))
            })
            .await
            .expect("with_reader_async must succeed");

        assert_eq!(result, "hello");
    }

    #[test]
    fn debug_impl_includes_path_and_workspace() {
        let backend = make_memory_backend();
        let debug_str = format!("{:?}", backend);
        assert!(debug_str.contains("SqliteBackend"));
        assert!(debug_str.contains(":memory:"));
        assert!(debug_str.contains("in-memory"));
    }

    #[test]
    fn as_any_downcasts_to_sqlite_backend() {
        let backend = make_memory_backend();
        let trait_backend: &dyn StorageBackend = &backend;
        let any = trait_backend.as_any();
        assert!(any.downcast_ref::<SqliteBackend>().is_some());
    }

    #[tokio::test]
    async fn file_backend_persists_across_instances() {
        let dir = TempDir::new().expect("tempdir");

        {
            let backend =
                SqliteBackend::new(dir.path(), "persist-test").expect("backend must build");
            backend
                .metadata_set("persist_key", "persist_value")
                .expect("set must succeed");
        }

        // Open a new backend against the same directory.
        let backend2 =
            SqliteBackend::new(dir.path(), "persist-test").expect("second backend must build");
        assert_eq!(
            backend2
                .metadata_get("persist_key")
                .expect("get must succeed"),
            Some("persist_value".to_string())
        );
    }

    #[test]
    fn schema_version_is_written_on_construction() {
        let backend = make_memory_backend();
        let version = backend
            .metadata_get("schema_version")
            .expect("get must succeed")
            .expect("schema_version must be present");
        assert_eq!(version, SCHEMA_VERSION.to_string());
    }

    #[tokio::test]
    async fn session_state_legacy_cubic_format_is_readable() {
        let backend = make_memory_backend();

        // Manually write a legacy-format entry (flat array, no shape field).
        let values: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]; // 2x2x2
        let json_str = serde_json::to_string(&values).expect("serialize");
        backend
            .metadata_set("session_state:legacy", &json_str)
            .expect("set must succeed");

        let retrieved = backend
            .get_session_state("legacy")
            .await
            .expect("get must succeed")
            .expect("state must exist");

        assert_eq!(retrieved.dim(), (2, 2, 2));
    }
}
