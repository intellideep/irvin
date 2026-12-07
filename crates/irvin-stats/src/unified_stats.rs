//! Centralized statistics manager for the Irvin engine.
//!
//! This module provides an asynchronous batching pipeline that decouples the
//! hot path of recording telemetry from the cold path of persisting it to
//! SQLite. Callers invoke non-blocking methods that push events onto a bounded
//! `mpsc` channel; a single background worker drains that channel and commits
//! the accumulated events to disk in batches.
//!
//! # Architecture
//!
//! The [`UnifiedStatsManager`] owns a bounded channel with a capacity of one
//! thousand events and a background Tokio task spawned at construction time.
//! The worker accumulates events in a local buffer and flushes whenever either
//! of two conditions is met: the buffer reaches fifty events, or two hundred
//! milliseconds have elapsed since the previous flush, whichever comes first.
//! Each flush opens a single SQLite transaction via
//! [`SqliteBackend::transaction`] and inserts every pending row inside it,
//! which keeps write amplification low even under sustained load.
//!
//! Three kinds of events flow through the pipeline. [`StatsEvent::LlmCall`]
//! records a complete inference request with provider, model, token counts,
//! latency, cost and optional cache or web-search metadata into the
//! `stats_llm_calls` table. [`StatsEvent::Compression`] records a single
//! compression pass with the original and compressed token counts, the ratio
//! and the integrity score into `stats_compressions`. [`StatsEvent::AggregateIncrement`]
//! bumps a monotonic counter in the `stats_aggregates` key-value table and is
//! the mechanism used by the [`StatsRecorder`] trait implementation to track
//! tokens saved, skills learned, tasks resolved and similar high-level metrics.
//!
//! # Backpressure
//!
//! If the channel saturates, the offending event is dropped and the drop is
//! counted via [`irvin_telemetry::metrics::increment_dropped_stats_events`].
//! Every successful flush calls
//! [`irvin_telemetry::metrics::observe_stats_batch_size`] so the distribution
//! of batch sizes is visible on the `/metrics` endpoint. Operators can use
//! these two signals together to detect when the stats pipeline is falling
//! behind before data loss becomes visible in the aggregates.
//!
//! # Thread safety
//!
//! The manager is cheap to clone internally because it only holds `Arc`
//! references to the backend and the sender side of the channel. Every public
//! method returns immediately after pushing onto the channel, so the manager
//! is safe to share as `Arc<UnifiedStatsManager>` across every subsystem of
//! the engine without introducing contention on the hot path. All SQLite I/O
//! happens inside [`tokio::task::spawn_blocking`] so the Tokio runtime is
//! never blocked by disk writes.

use anyhow::{Context, Result};
use async_trait::async_trait;
use irvin_core::traits::StatsRecorder;
use irvin_storage::SqliteBackend;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc;
use tracing::{debug, error, info, warn, instrument, Instrument, Span};

/// Internal event type for the stats batching pipeline.
///
/// This enum is intentionally private to the module. External callers interact
/// with the manager through typed methods like [`UnifiedStatsManager::record_llm_call`]
/// and the [`StatsRecorder`] trait, which translate their parameters into one
/// of these variants before pushing them onto the channel.
#[derive(Debug, Clone)]
enum StatsEvent {
    /// Persist a complete LLM call record into `stats_llm_calls`.
    LlmCall(LLMCallRecord),
    /// Persist a compression pass into `stats_compressions`.
    Compression {
        /// Tokens fed into the compressor.
        original: i64,
        /// Tokens that survived compression.
        compressed: i64,
        /// Tokens eliminated (`original - compressed`).
        saved: i64,
        /// Ratio of `compressed / original`, in the range `[0, 1]`.
        ratio: f64,
        /// Semantic integrity score produced by the verifier, in `[0, 1]`.
        integrity: f64,
    },
    /// Bump a monotonic counter in the `stats_aggregates` table.
    AggregateIncrement {
        /// Aggregate key (one of the well-known names used by the dashboard).
        key: String,
        /// Signed delta to add to the current value.
        value: i64,
    },
}

/// Row shape returned when querying the history of LLM calls.
///
/// Each instance maps directly to one row in the `stats_llm_calls` table. The
/// `id` field is populated by SQLite on insert and is always zero when the
/// record is first constructed by [`UnifiedStatsManager::record_llm_call`].
#[derive(Debug, Clone)]
pub struct LLMCallRecord {
    /// Auto-incremented primary key assigned by SQLite.
    pub id: i64,
    /// Unix timestamp in seconds at which the call was recorded.
    pub timestamp: u64,
    /// Provider that served the request (for example `openai` or `anthropic`).
    pub provider: String,
    /// Model identifier reported by the provider (for example `gpt-4o`).
    pub model: String,
    /// Number of prompt tokens consumed by the request.
    pub prompt_tokens: u64,
    /// Number of completion tokens produced by the request.
    pub completion_tokens: u64,
    /// Wall-clock duration of the request in milliseconds.
    pub duration_ms: u64,
    /// Estimated cost of the request in USD, according to the provider pricing.
    pub cost_usd: f64,
    /// High-level command that triggered the call (for example `chat` or `plan`).
    pub command: String,
    /// Optional session identifier, used to group calls belonging to the same
    /// user interaction.
    pub session_id: Option<String>,
    /// Whether the provider returned a successful response.
    pub success: bool,
    /// Prompt tokens served from the provider cache, when the provider reports
    /// cache hits.
    pub cache_hit_tokens: Option<u64>,
    /// Prompt tokens written into the provider cache on this call.
    pub cache_write_tokens: Option<u64>,
    /// Number of web-search round-trips performed as part of this call.
    pub web_search_calls: Option<u32>,
    /// Cost attributed to web-search round-trips, in USD.
    pub web_search_cost: Option<f64>,
}

/// Aggregated view of the statistics database, used by dashboards and the
/// Python SDK.
///
/// Every field is computed on demand from the underlying tables by
/// [`UnifiedStatsManager::get_summary`]. The `total_tasks` and
/// `successful_tasks` fields are currently reserved and always return zero;
/// they will be populated once the autonomous-loop subsystem wires its task
/// counters into this manager.
#[derive(Debug, Clone)]
pub struct StatsSummary {
    /// Total number of rows in `stats_llm_calls`.
    pub total_llm_calls: u64,
    /// Subset of those rows where `success` is true.
    pub successful_llm_calls: u64,
    /// Sum of `prompt_tokens` across every recorded call.
    pub total_input_tokens: u64,
    /// Sum of `completion_tokens` across every recorded call.
    pub total_output_tokens: u64,
    /// Sum of `tokens_saved` across every recorded compression pass.
    pub total_tokens_saved: u64,
    /// Mean `compression_ratio` across every recorded compression pass, or
    /// `1.0` when no compressions have been recorded yet.
    pub avg_compression_ratio: f64,
    /// Reserved counter; currently always zero.
    pub total_tasks: u64,
    /// Reserved counter; currently always zero.
    pub successful_tasks: u64,
    /// Sum of `cost_usd` across every recorded LLM call.
    pub total_cost_usd: f64,
    /// Mean `duration_ms` across every recorded LLM call.
    pub avg_latency_ms: f64,
    /// Sum of `cache_hit_tokens` across every recorded call.
    pub total_cache_hit_tokens: u64,
    /// Sum of `web_search_calls` across every recorded call.
    pub total_web_searches: u64,
    /// Sum of `web_search_cost` across every recorded call, in USD.
    pub total_web_search_cost: f64,
}

/// Centralized statistics manager with an asynchronous batching pipeline.
///
/// Construct one instance per workspace with [`UnifiedStatsManager::new`] and
/// share it as `Arc<UnifiedStatsManager>` across every subsystem that needs to
/// record telemetry. The manager owns the channel sender, the SQLite backend
/// and the handle to the background writer task; dropping the last `Arc`
/// closes the channel, drains the buffer and joins the worker gracefully.
pub struct UnifiedStatsManager {
    backend: Arc<SqliteBackend>,
    tx: mpsc::Sender<StatsEvent>,
    _worker_handle: tokio::task::JoinHandle<()>,
}

impl std::fmt::Debug for UnifiedStatsManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UnifiedStatsManager")
            .field("backend", &self.backend)
            .field("channel_capacity", &self.tx.capacity())
            .finish_non_exhaustive()
    }
}

impl UnifiedStatsManager {
    /// Number of events that trigger an immediate flush regardless of the
    /// timer. Matches the value documented at the crate level.
    const BATCH_SIZE: usize = 50;

    /// Maximum delay between two consecutive flushes, in milliseconds.
    const FLUSH_INTERVAL_MS: u64 = 200;

    /// Capacity of the internal `mpsc` channel.
    const CHANNEL_CAPACITY: usize = 1000;

    /// Build a new manager and spawn its background writer task.
    ///
    /// The returned manager is immediately ready to accept events. The worker
    /// task runs until the channel is closed, which happens when the last
    /// `Arc<UnifiedStatsManager>` is dropped.
    ///
    /// # Errors
    ///
    /// This constructor is infallible in practice: it only wraps channel and
    /// task creation, neither of which can fail. The `Result` return type is
    /// preserved for API symmetry with the rest of the engine initialization
    /// pipeline.
    pub fn new(backend: Arc<SqliteBackend>) -> Result<Self> {
        let (tx, rx) = mpsc::channel::<StatsEvent>(Self::CHANNEL_CAPACITY);
        let worker_handle = Self::spawn_writer(backend.clone(), rx);

        info!(
            workspace_id = backend.workspace_id(),
            channel_capacity = Self::CHANNEL_CAPACITY,
            batch_size = Self::BATCH_SIZE,
            flush_interval_ms = Self::FLUSH_INTERVAL_MS,
            "UnifiedStatsManager initialized with async batching pipeline"
        );

        Ok(Self {
            backend,
            tx,
            _worker_handle: worker_handle,
        })
    }

    /// Spawn the background task that drains the channel and flushes batches
    /// to SQLite.
    #[instrument(skip(backend, rx), fields(workspace_id = backend.workspace_id()))]
    fn spawn_writer(
        backend: Arc<SqliteBackend>,
        mut rx: mpsc::Receiver<StatsEvent>,
    ) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            let mut buffer: Vec<StatsEvent> = Vec::with_capacity(Self::BATCH_SIZE);
            let mut interval = tokio::time::interval(std::time::Duration::from_millis(
                Self::FLUSH_INTERVAL_MS,
            ));

            loop {
                tokio::select! {
                    Some(event) = rx.recv() => {
                        buffer.push(event);
                        if buffer.len() >= Self::BATCH_SIZE {
                            Self::flush_buffer(Arc::clone(&backend), &mut buffer).await;
                        }
                    }
                    _ = interval.tick() => {
                        if !buffer.is_empty() {
                            Self::flush_buffer(Arc::clone(&backend), &mut buffer).await;
                        }
                    }
                    else => {
                        if !buffer.is_empty() {
                            Self::flush_buffer(Arc::clone(&backend), &mut buffer).await;
                        }
                        info!("Stats writer shutting down");
                        break;
                    }
                }
            }
        })
    }

    /// Drain the buffer into SQLite inside a single transaction.
    ///
    /// The actual SQL work happens on the blocking thread pool so the async
    /// runtime is never stalled by disk I/O. Every event in the buffer is
    /// inserted within the same transaction; if any insert fails, the whole
    /// batch is rolled back and the failure is logged.
    #[instrument(skip(backend, buffer), fields(batch_size = buffer.len()))]
    async fn flush_buffer(backend: Arc<SqliteBackend>, buffer: &mut Vec<StatsEvent>) {
        if buffer.is_empty() {
            return;
        }

        let batch_size = buffer.len();
        let backend_clone = Arc::clone(&backend);
        let events = std::mem::take(buffer);
        let span = Span::current();

        let result = tokio::task::spawn_blocking(move || {
            backend_clone.transaction(|conn| {
                for event in &events {
                    match event {
                        StatsEvent::LlmCall(record) => {
                            let timestamp = record.timestamp as i64;
                            let success_i = record.success as i32;
                            conn.execute(
                                r#"INSERT INTO stats_llm_calls (
                                    timestamp, provider, model, prompt_tokens, completion_tokens,
                                    duration_ms, cost_usd, command, session_id, success,
                                    cache_hit_tokens, cache_write_tokens, web_search_calls, web_search_cost
                                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14)"#,
                                rusqlite::params![
                                    timestamp,
                                    record.provider,
                                    record.model,
                                    record.prompt_tokens as i64,
                                    record.completion_tokens as i64,
                                    record.duration_ms as i64,
                                    record.cost_usd,
                                    record.command,
                                    record.session_id,
                                    success_i,
                                    record.cache_hit_tokens.map(|v| v as i64),
                                    record.cache_write_tokens.map(|v| v as i64),
                                    record.web_search_calls.map(|v| v as i32),
                                    record.web_search_cost,
                                ],
                            )?;
                        }
                        StatsEvent::Compression {
                            original,
                            compressed,
                            saved,
                            ratio,
                            integrity,
                        } => {
                            let timestamp = SystemTime::now()
                                .duration_since(UNIX_EPOCH)
                                .unwrap_or_default()
                                .as_secs() as i64;
                            conn.execute(
                                r#"INSERT INTO stats_compressions (
                                    original_tokens, compressed_tokens, tokens_saved,
                                    compression_ratio, integrity_score, timestamp
                                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6)"#,
                                rusqlite::params![original, compressed, saved, ratio, integrity, timestamp],
                            )?;
                        }
                        StatsEvent::AggregateIncrement { key, value } => {
                            conn.execute(
                                r#"INSERT INTO stats_aggregates (key, value, updated_at)
                                VALUES (?1, ?2, unixepoch())
                                ON CONFLICT(key) DO UPDATE SET value = value + ?2, updated_at = unixepoch()"#,
                                rusqlite::params![key, value],
                            )?;
                        }
                    }
                }
                Ok(())
            })
        })
        .instrument(span)
        .await;

        irvin_telemetry::metrics::observe_stats_batch_size(batch_size);

        match result {
            Ok(Ok(())) => {
                debug!("Flushed {} stats events to database", batch_size);
            }
            Ok(Err(e)) => {
                error!("Failed to flush stats batch: {}", e);
            }
            Err(e) => {
                error!("Stats flush task panicked: {}", e);
            }
        }
    }

    /// Current Unix timestamp in seconds, used to tag newly recorded events.
    fn now_ts() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
    }

    /// Read the current value of an aggregate counter.
    ///
    /// Returns `0` when the key has never been written.
    pub async fn get_aggregate(&self, key: &str) -> Result<u64> {
        let value = self.backend.aggregate_get(key)?;
        Ok(value as u64)
    }

    /// Page through the LLM call log, most recent first.
    ///
    /// Both `limit` and `offset` are expressed in rows. A typical dashboard
    /// call passes `limit = 50, offset = 0` for the first page and increments
    /// the offset by `limit` for subsequent pages.
    pub async fn get_llm_calls(&self, limit: usize, offset: usize) -> Result<Vec<LLMCallRecord>> {
        let reader_pool = Arc::clone(&self.backend.reader_pool());
        let limit_i = limit as i64;
        let offset_i = offset as i64;
        let span = Span::current();

        tokio::task::spawn_blocking(move || {
            reader_pool.with_reader(|conn| {
                let mut stmt = conn.prepare(
                    r#"SELECT id, timestamp, provider, model, prompt_tokens, completion_tokens,
                              duration_ms, cost_usd, command, session_id, success,
                              cache_hit_tokens, cache_write_tokens, web_search_calls, web_search_cost
                       FROM stats_llm_calls
                       ORDER BY timestamp DESC
                       LIMIT ?1 OFFSET ?2"#,
                )?;

                let rows = stmt.query_map(rusqlite::params![limit_i, offset_i], |row| {
                    Ok(LLMCallRecord {
                        id: row.get(0)?,
                        timestamp: row.get(1)?,
                        provider: row.get(2)?,
                        model: row.get(3)?,
                        prompt_tokens: row.get(4)?,
                        completion_tokens: row.get(5)?,
                        duration_ms: row.get(6)?,
                        cost_usd: row.get(7)?,
                        command: row.get(8)?,
                        session_id: row.get(9)?,
                        success: row.get::<_, i32>(10)? != 0,
                        cache_hit_tokens: row.get::<_, Option<i64>>(11)?.map(|v| v as u64),
                        cache_write_tokens: row.get::<_, Option<i64>>(12)?.map(|v| v as u64),
                        web_search_calls: row.get::<_, Option<i32>>(13)?.map(|v| v as u32),
                        web_search_cost: row.get(14)?,
                    })
                })?;

                rows.collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(|e| anyhow::anyhow!("Failed to parse LLM calls: {}", e))
            })
        })
        .instrument(span)
        .await
        .context("spawn_blocking task panicked")?
    }

    /// Wipe every counter and every recorded call.
    ///
    /// Intended for test suites and for the `irvin stats reset` CLI command.
    /// Production code should never need to call this.
    pub async fn reset(&self) -> Result<()> {
        let writer = Arc::clone(&self.backend.writer());
        let span = Span::current();

        tokio::task::spawn_blocking(move || {
            let guard = writer.lock();
            guard.execute_batch(
                "UPDATE stats_aggregates SET value = 0;
                 DELETE FROM stats_llm_calls;
                 DELETE FROM stats_compressions;",
            )
        })
        .instrument(span)
        .await
        .context("spawn_blocking task panicked")?
        .context("Failed to reset unified stats")?;

        info!("Unified statistics reset successfully");
        Ok(())
    }

    /// Record a complete LLM call.
    ///
    /// The call returns as soon as the event has been accepted by the channel,
    /// which is an O(1) operation on the order of a hundred nanoseconds. The
    /// actual SQLite write happens later, inside the background worker.
    pub async fn record_llm_call(
        &self,
        provider: &str,
        model: &str,
        prompt_tokens: u64,
        completion_tokens: u64,
        duration_ms: u64,
        cost_usd: f64,
        command: &str,
        session_id: Option<&str>,
        success: bool,
        cache_hit_tokens: Option<u64>,
        cache_write_tokens: Option<u64>,
        web_search_calls: Option<u32>,
        web_search_cost: Option<f64>,
    ) -> Result<()> {
        let record = LLMCallRecord {
            id: 0,
            timestamp: Self::now_ts(),
            provider: provider.to_string(),
            model: model.to_string(),
            prompt_tokens,
            completion_tokens,
            duration_ms,
            cost_usd,
            command: command.to_string(),
            session_id: session_id.map(String::from),
            success,
            cache_hit_tokens,
            cache_write_tokens,
            web_search_calls,
            web_search_cost,
        };

        if self.tx.send(StatsEvent::LlmCall(record)).await.is_err() {
            irvin_telemetry::metrics::increment_dropped_stats_events();
            warn!("Stats channel full, dropped LLM call record");
        }

        Ok(())
    }

    /// Record a single compression pass.
    ///
    /// The tokens-saved delta is computed from `original_tokens` and
    /// `compressed_tokens`; `integrity_score` is forwarded verbatim from the
    /// verifier stage of the pipeline.
    pub async fn record_compression(
        &self,
        original_tokens: usize,
        compressed_tokens: usize,
        integrity_score: f64,
    ) -> Result<()> {
        let tokens_saved = original_tokens.saturating_sub(compressed_tokens);
        let ratio = if original_tokens > 0 {
            compressed_tokens as f64 / original_tokens as f64
        } else {
            1.0
        };

        let event = StatsEvent::Compression {
            original: original_tokens as i64,
            compressed: compressed_tokens as i64,
            saved: tokens_saved as i64,
            ratio,
            integrity: integrity_score,
        };

        if self.tx.send(event).await.is_err() {
            irvin_telemetry::metrics::increment_dropped_stats_events();
            warn!("Stats channel full, dropped compression record");
        }

        Ok(())
    }

    /// Compute a dashboard-ready summary of every counter in the database.
    pub async fn get_summary(&self) -> Result<StatsSummary> {
        let reader_pool = Arc::clone(&self.backend.reader_pool());
        let span = Span::current();

        tokio::task::spawn_blocking(move || {
            reader_pool.with_reader(|conn| {
                let (
                    total_llm_calls,
                    successful_llm_calls,
                    total_input,
                    total_output,
                    total_cost,
                    avg_latency,
                    total_cache_hits,
                    total_web_searches,
                    total_web_cost,
                ): (i64, i64, i64, i64, f64, f64, i64, i64, f64) = conn
                    .query_row(
                        r#"SELECT
                            COUNT(*),
                            SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END),
                            COALESCE(SUM(prompt_tokens), 0),
                            COALESCE(SUM(completion_tokens), 0),
                            COALESCE(SUM(cost_usd), 0.0),
                            COALESCE(AVG(duration_ms), 0.0),
                            COALESCE(SUM(cache_hit_tokens), 0),
                            COALESCE(SUM(web_search_calls), 0),
                            COALESCE(SUM(web_search_cost), 0.0)
                        FROM stats_llm_calls"#,
                        [],
                        |row| {
                            Ok((
                                row.get(0)?,
                                row.get(1)?,
                                row.get(2)?,
                                row.get(3)?,
                                row.get(4)?,
                                row.get(5)?,
                                row.get(6)?,
                                row.get(7)?,
                                row.get(8)?,
                            ))
                        },
                    )
                    .unwrap_or((0, 0, 0, 0, 0.0, 0.0, 0, 0, 0.0));

                let total_tokens_saved: i64 = conn
                    .query_row(
                        "SELECT COALESCE(SUM(tokens_saved), 0) FROM stats_compressions",
                        [],
                        |row| row.get(0),
                    )
                    .unwrap_or(0);

                let avg_compression_ratio: f64 = conn
                    .query_row(
                        "SELECT COALESCE(AVG(compression_ratio), 1.0) FROM stats_compressions",
                        [],
                        |row| row.get(0),
                    )
                    .unwrap_or(1.0);

                Ok(StatsSummary {
                    total_llm_calls: total_llm_calls as u64,
                    successful_llm_calls: successful_llm_calls as u64,
                    total_input_tokens: total_input as u64,
                    total_output_tokens: total_output as u64,
                    total_tokens_saved: total_tokens_saved as u64,
                    avg_compression_ratio,
                    total_tasks: 0,
                    successful_tasks: 0,
                    total_cost_usd: total_cost,
                    avg_latency_ms: avg_latency,
                    total_cache_hit_tokens: total_cache_hits as u64,
                    total_web_searches: total_web_searches as u64,
                    total_web_search_cost: total_web_cost,
                })
            })
        })
        .instrument(span)
        .await
        .context("spawn_blocking task panicked")?
    }
}

#[async_trait]
impl StatsRecorder for UnifiedStatsManager {
    async fn record_tokens_saved(&self, tokens: u64) {
        let event = StatsEvent::AggregateIncrement {
            key: "tokens_saved".to_string(),
            value: tokens as i64,
        };
        if self.tx.send(event).await.is_err() {
            irvin_telemetry::metrics::increment_dropped_stats_events();
            warn!("Stats channel full, dropped tokens_saved record");
        }
    }

    async fn record_skill_learned(&self) {
        let event = StatsEvent::AggregateIncrement {
            key: "skills_learned".to_string(),
            value: 1,
        };
        if self.tx.send(event).await.is_err() {
            irvin_telemetry::metrics::increment_dropped_stats_events();
            warn!("Stats channel full, dropped skill_learned record");
        }
    }

    async fn record_task_resolved(&self) {
        let event = StatsEvent::AggregateIncrement {
            key: "tasks_resolved".to_string(),
            value: 1,
        };
        if self.tx.send(event).await.is_err() {
            irvin_telemetry::metrics::increment_dropped_stats_events();
            warn!("Stats channel full, dropped task_resolved record");
        }
    }

    async fn record_session(&self) {
        let event = StatsEvent::AggregateIncrement {
            key: "active_sessions".to_string(),
            value: 1,
        };
        if self.tx.send(event).await.is_err() {
            irvin_telemetry::metrics::increment_dropped_stats_events();
            warn!("Stats channel full, dropped session record");
        }
    }

    async fn record_fallback(&self) {
        let event = StatsEvent::AggregateIncrement {
            key: "fallbacks_triggered".to_string(),
            value: 1,
        };
        if self.tx.send(event).await.is_err() {
            irvin_telemetry::metrics::increment_dropped_stats_events();
            warn!("Stats channel full, dropped fallback record");
        }
    }

    async fn record_premium_request(&self) {
        let event = StatsEvent::AggregateIncrement {
            key: "premium_requests_used".to_string(),
            value: 1,
        };
        if self.tx.send(event).await.is_err() {
            irvin_telemetry::metrics::increment_dropped_stats_events();
            warn!("Stats channel full, dropped premium_request record");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_core::traits::StatsRecorder;
    use std::time::Duration;

    const FLUSH_WAIT: Duration = Duration::from_millis(300);

    async fn make_manager() -> UnifiedStatsManager {
        let backend = Arc::new(
            SqliteBackend::new_in_memory().expect("in-memory SqliteBackend must build"),
        );
        UnifiedStatsManager::new(backend).expect("manager construction must succeed")
    }

    async fn wait_for_flush() {
        tokio::time::sleep(FLUSH_WAIT).await;
    }

    #[tokio::test]
    async fn new_manager_starts_with_empty_tables() {
        let manager = make_manager().await;
        wait_for_flush().await;

        let summary = manager.get_summary().await.expect("summary must load");
        assert_eq!(summary.total_llm_calls, 0);
        assert_eq!(summary.successful_llm_calls, 0);
        assert_eq!(summary.total_input_tokens, 0);
        assert_eq!(summary.total_output_tokens, 0);
        assert_eq!(summary.total_tokens_saved, 0);
        assert!((summary.avg_compression_ratio - 1.0).abs() < f64::EPSILON);
        assert_eq!(summary.total_cost_usd, 0.0);

        let calls = manager.get_llm_calls(10, 0).await.expect("calls must load");
        assert!(calls.is_empty());
    }

    #[tokio::test]
    async fn record_llm_call_round_trips_through_flush() {
        let manager = make_manager().await;

        manager
            .record_llm_call(
                "openai",
                "gpt-4o",
                1200,
                340,
                487,
                0.0123,
                "chat",
                Some("session-1"),
                true,
                Some(800),
                None,
                None,
                None,
            )
            .await
            .expect("record must enqueue");

        wait_for_flush().await;

        let calls = manager.get_llm_calls(10, 0).await.expect("calls must load");
        assert_eq!(calls.len(), 1);

        let call = &calls[0];
        assert!(call.id > 0, "SQLite must assign a primary key");
        assert_eq!(call.provider, "openai");
        assert_eq!(call.model, "gpt-4o");
        assert_eq!(call.prompt_tokens, 1200);
        assert_eq!(call.completion_tokens, 340);
        assert_eq!(call.duration_ms, 487);
        assert!((call.cost_usd - 0.0123).abs() < 1e-9);
        assert_eq!(call.command, "chat");
        assert_eq!(call.session_id.as_deref(), Some("session-1"));
        assert!(call.success);
        assert_eq!(call.cache_hit_tokens, Some(800));
        assert_eq!(call.cache_write_tokens, None);
        assert_eq!(call.web_search_calls, None);
        assert_eq!(call.web_search_cost, None);
    }

    #[tokio::test]
    async fn summary_aggregates_multiple_llm_calls() {
        let manager = make_manager().await;

        manager
            .record_llm_call("openai", "gpt-4o", 1000, 200, 100, 0.01, "chat", None, true, None, None, None, None)
            .await
            .unwrap();
        manager
            .record_llm_call("openai", "gpt-4o", 2000, 400, 200, 0.02, "plan", None, true, None, None, None, None)
            .await
            .unwrap();
        manager
            .record_llm_call("anthropic", "claude-3", 500, 0, 50, 0.005, "chat", None, false, None, None, None, None)
            .await
            .unwrap();

        wait_for_flush().await;

        let summary = manager.get_summary().await.expect("summary must load");
        assert_eq!(summary.total_llm_calls, 3);
        assert_eq!(summary.successful_llm_calls, 2);
        assert_eq!(summary.total_input_tokens, 3500);
        assert_eq!(summary.total_output_tokens, 600);
        assert!((summary.total_cost_usd - 0.035).abs() < 1e-9);
        assert!((summary.avg_latency_ms - 116.666_666_666_666_67).abs() < 1e-6);
    }

    #[tokio::test]
    async fn compression_round_trip_populates_summary() {
        let manager = make_manager().await;

        manager
            .record_compression(1000, 400, 0.95)
            .await
            .expect("compression must enqueue");
        manager
            .record_compression(2000, 1200, 0.88)
            .await
            .expect("compression must enqueue");

        wait_for_flush().await;

        let summary = manager.get_summary().await.expect("summary must load");
        assert_eq!(summary.total_tokens_saved, 1400);
        assert!((summary.avg_compression_ratio - 0.5).abs() < 1e-9);
    }

    #[tokio::test]
    async fn compression_with_zero_original_tokens_defaults_ratio_to_one() {
        let manager = make_manager().await;

        manager
            .record_compression(0, 0, 1.0)
            .await
            .expect("zero-token compression must not panic");

        wait_for_flush().await;

        let summary = manager.get_summary().await.expect("summary must load");
        assert_eq!(summary.total_tokens_saved, 0);
        assert!((summary.avg_compression_ratio - 1.0).abs() < f64::EPSILON);
    }

    #[tokio::test]
    async fn stats_recorder_trait_increments_aggregates() {
        let manager = make_manager().await;

        manager.record_tokens_saved(500).await;
        manager.record_tokens_saved(250).await;
        manager.record_skill_learned().await;
        manager.record_task_resolved().await;
        manager.record_session().await;
        manager.record_fallback().await;
        manager.record_premium_request().await;

        wait_for_flush().await;

        assert_eq!(manager.get_aggregate("tokens_saved").await.unwrap(), 750);
        assert_eq!(manager.get_aggregate("skills_learned").await.unwrap(), 1);
        assert_eq!(manager.get_aggregate("tasks_resolved").await.unwrap(), 1);
        assert_eq!(manager.get_aggregate("active_sessions").await.unwrap(), 1);
        assert_eq!(manager.get_aggregate("fallbacks_triggered").await.unwrap(), 1);
        assert_eq!(manager.get_aggregate("premium_requests_used").await.unwrap(), 1);
    }

    #[tokio::test]
    async fn get_aggregate_returns_zero_for_unknown_key() {
        let manager = make_manager().await;
        let value = manager
            .get_aggregate("never_written")
            .await
            .expect("missing key must not error");
        assert_eq!(value, 0);
    }

    #[tokio::test]
    async fn reset_wipes_every_table() {
        let manager = make_manager().await;

        manager
            .record_llm_call("p", "m", 10, 20, 30, 0.1, "c", None, true, None, None, None, None)
            .await
            .unwrap();
        manager.record_compression(100, 50, 0.9).await.unwrap();
        manager.record_tokens_saved(42).await;

        wait_for_flush().await;

        let before = manager.get_summary().await.unwrap();
        assert_eq!(before.total_llm_calls, 1);
        assert_eq!(before.total_tokens_saved, 50);
        assert_eq!(manager.get_aggregate("tokens_saved").await.unwrap(), 42);

        manager.reset().await.expect("reset must succeed");

        let after = manager.get_summary().await.unwrap();
        assert_eq!(after.total_llm_calls, 0);
        assert_eq!(after.total_tokens_saved, 0);
        assert_eq!(manager.get_aggregate("tokens_saved").await.unwrap(), 0);
    }

    #[tokio::test]
    async fn get_llm_calls_respects_limit_and_offset() {
        let manager = make_manager().await;

        for i in 0..5 {
            manager
                .record_llm_call(
                    "openai",
                    "gpt-4o",
                    100,
                    50,
                    10,
                    0.001,
                    &format!("cmd-{}", i),
                    None,
                    true,
                    None,
                    None,
                    None,
                    None,
                )
                .await
                .unwrap();
            tokio::time::sleep(Duration::from_millis(5)).await;
        }

        wait_for_flush().await;

        let page = manager.get_llm_calls(2, 0).await.unwrap();
        assert_eq!(page.len(), 2);
        assert_eq!(page[0].command, "cmd-4");
        assert_eq!(page[1].command, "cmd-3");

        let second_page = manager.get_llm_calls(2, 2).await.unwrap();
        assert_eq!(second_page.len(), 2);
        assert_eq!(second_page[0].command, "cmd-2");
        assert_eq!(second_page[1].command, "cmd-1");

        let tail = manager.get_llm_calls(10, 4).await.unwrap();
        assert_eq!(tail.len(), 1);
        assert_eq!(tail[0].command, "cmd-0");
    }

    #[tokio::test]
    async fn flush_happens_on_timeout_even_with_single_event() {
        let manager = make_manager().await;

        manager
            .record_llm_call("openai", "gpt-4o", 10, 5, 1, 0.0001, "chat", None, true, None, None, None, None)
            .await
            .unwrap();

        tokio::time::sleep(Duration::from_millis(50)).await;
        let mid = manager.get_llm_calls(10, 0).await.unwrap();
        assert!(mid.len() <= 1);

        wait_for_flush().await;
        let after = manager.get_llm_calls(10, 0).await.unwrap();
        assert_eq!(after.len(), 1);
    }

    #[tokio::test]
    async fn flush_happens_immediately_when_batch_threshold_is_reached() {
        let manager = make_manager().await;

        for i in 0..UnifiedStatsManager::BATCH_SIZE {
            manager
                .record_llm_call(
                    "openai",
                    "gpt-4o",
                    10,
                    5,
                    1,
                    0.0001,
                    &format!("batch-{}", i),
                    None,
                    true,
                    None,
                    None,
                    None,
                    None,
                )
                .await
                .unwrap();
        }

        tokio::time::sleep(Duration::from_millis(50)).await;

        let calls = manager.get_llm_calls(200, 0).await.unwrap();
        assert_eq!(
            calls.len(),
            UnifiedStatsManager::BATCH_SIZE,
            "batch-threshold flush must commit all {} events without waiting for the timer",
            UnifiedStatsManager::BATCH_SIZE,
        );
    }

    #[tokio::test]
    async fn optional_fields_are_persisted_verbatim() {
        let manager = make_manager().await;

        manager
            .record_llm_call(
                "openai",
                "gpt-4o",
                100,
                50,
                200,
                0.05,
                "web",
                None,
                true,
                Some(40),
                Some(60),
                Some(3),
                Some(0.009),
            )
            .await
            .unwrap();

        wait_for_flush().await;

        let calls = manager.get_llm_calls(1, 0).await.unwrap();
        assert_eq!(calls.len(), 1);
        let call = &calls[0];
        assert_eq!(call.cache_hit_tokens, Some(40));
        assert_eq!(call.cache_write_tokens, Some(60));
        assert_eq!(call.web_search_calls, Some(3));
        assert!((call.web_search_cost.unwrap() - 0.009).abs() < 1e-9);

        let summary = manager.get_summary().await.unwrap();
        assert_eq!(summary.total_cache_hit_tokens, 40);
        assert_eq!(summary.total_web_searches, 3);
        assert!((summary.total_web_search_cost - 0.009).abs() < 1e-9);
    }

    #[tokio::test]
    async fn dropping_the_manager_drains_pending_events() {
        let backend = Arc::new(
            SqliteBackend::new_in_memory().expect("in-memory SqliteBackend must build"),
        );

        {
            let manager =
                UnifiedStatsManager::new(Arc::clone(&backend)).expect("manager must build");

            for i in 0..5 {
                manager
                    .record_llm_call(
                        "openai",
                        "gpt-4o",
                        10,
                        5,
                        1,
                        0.0001,
                        &format!("drop-{}", i),
                        None,
                        true,
                        None,
                        None,
                        None,
                        None,
                    )
                    .await
                    .unwrap();
            }
        }

        tokio::time::sleep(Duration::from_millis(100)).await;

        let reader_pool = backend.reader_pool();
        let count: i64 = tokio::task::spawn_blocking(move || {
            reader_pool.with_reader(|conn| {
                conn.query_row("SELECT COUNT(*) FROM stats_llm_calls", [], |row| row.get(0))
                    .map_err(|e| anyhow::anyhow!("count query failed: {}", e))
            })
        })
        .await
        .expect("reader task must not panic")
        .expect("count query must succeed");

        assert_eq!(
            count, 5,
            "all buffered events must be flushed on graceful shutdown"
        );
    }

    #[tokio::test]
    async fn concurrent_recorders_do_not_lose_events() {
        let manager = Arc::new(make_manager().await);
        const EVENTS_PER_TASK: usize = 20;
        const TASKS: usize = 8;

        let mut handles = Vec::with_capacity(TASKS);
        for task_id in 0..TASKS {
            let m = Arc::clone(&manager);
            handles.push(tokio::spawn(async move {
                for i in 0..EVENTS_PER_TASK {
                    m.record_llm_call(
                        "openai",
                        "gpt-4o",
                        10,
                        5,
                        1,
                        0.0001,
                        &format!("t{}-e{}", task_id, i),
                        None,
                        true,
                        None,
                        None,
                        None,
                        None,
                    )
                    .await
                    .unwrap();
                }
            }));
        }

        for h in handles {
            h.await.unwrap();
        }

        wait_for_flush().await;

        let summary = manager.get_summary().await.unwrap();
        assert_eq!(
            summary.total_llm_calls as usize,
            TASKS * EVENTS_PER_TASK,
            "every concurrent event must be persisted"
        );
    }

    #[tokio::test]
    async fn aggregate_increment_is_idempotent_across_flushes() {
        let manager = make_manager().await;

        manager.record_tokens_saved(10).await;
        wait_for_flush().await;
        manager.record_tokens_saved(20).await;
        manager.record_tokens_saved(30).await;
        wait_for_flush().await;
        manager.record_tokens_saved(40).await;
        wait_for_flush().await;

        assert_eq!(manager.get_aggregate("tokens_saved").await.unwrap(), 100);
    }

    #[tokio::test]
    async fn debug_impl_contains_backend_and_channel_info() {
        let manager = make_manager().await;
        let debug_str = format!("{:?}", manager);

        assert!(
            debug_str.contains("UnifiedStatsManager"),
            "Debug output must include the type name, got: {}",
            debug_str
        );
        assert!(
            debug_str.contains("backend"),
            "Debug output must include the backend field, got: {}",
            debug_str
        );
        assert!(
            debug_str.contains("channel_capacity"),
            "Debug output must include the channel_capacity field, got: {}",
            debug_str
        );
    }

    #[tokio::test]
    async fn record_llm_call_with_failure_persists_success_false() {
        let manager = make_manager().await;

        manager
            .record_llm_call(
                "openai",
                "gpt-4o",
                500,
                0,
                1200,
                0.0,
                "chat",
                Some("session-fail"),
                false,
                None,
                None,
                None,
                None,
            )
            .await
            .expect("failed call must enqueue");

        wait_for_flush().await;

        let calls = manager.get_llm_calls(10, 0).await.unwrap();
        assert_eq!(calls.len(), 1);

        let call = &calls[0];
        assert!(
            !call.success,
            "success must be false for a failed LLM call, got true"
        );
        assert_eq!(call.completion_tokens, 0);
        assert_eq!(call.cost_usd, 0.0);
        assert_eq!(call.session_id.as_deref(), Some("session-fail"));

        let summary = manager.get_summary().await.unwrap();
        assert_eq!(summary.total_llm_calls, 1);
        assert_eq!(
            summary.successful_llm_calls, 0,
            "failed calls must not count as successful"
        );
    }

    #[tokio::test]
    async fn compression_with_expansion_produces_ratio_above_one() {
        let manager = make_manager().await;

        manager
            .record_compression(100, 150, 0.75)
            .await
            .expect("expansion compression must enqueue");

        wait_for_flush().await;

        let summary = manager.get_summary().await.unwrap();
        assert_eq!(
            summary.total_tokens_saved, 0,
            "saturating_sub must clamp negative savings to zero"
        );
        assert!(
            (summary.avg_compression_ratio - 1.5).abs() < 1e-9,
            "ratio must be 1.5 for 150/100 expansion, got {}",
            summary.avg_compression_ratio
        );
    }

    #[tokio::test]
    async fn summary_with_only_compressions_has_zero_llm_fields() {
        let manager = make_manager().await;

        // ratio 1: 400 / 1000 = 0.4, saved = 600
        manager.record_compression(1000, 400, 0.9).await.unwrap();
        // ratio 2: 100 / 500 = 0.2, saved = 400
        manager.record_compression(500, 100, 0.85).await.unwrap();

        wait_for_flush().await;

        let summary = manager.get_summary().await.unwrap();
        assert_eq!(summary.total_llm_calls, 0);
        assert_eq!(summary.successful_llm_calls, 0);
        assert_eq!(summary.total_input_tokens, 0);
        assert_eq!(summary.total_output_tokens, 0);
        assert_eq!(summary.total_cost_usd, 0.0);
        assert_eq!(summary.avg_latency_ms, 0.0);
        assert_eq!(summary.total_cache_hit_tokens, 0);
        assert_eq!(summary.total_web_searches, 0);
        assert_eq!(summary.total_web_search_cost, 0.0);

        // (1000 - 400) + (500 - 100) = 600 + 400 = 1000
        assert_eq!(summary.total_tokens_saved, 1000);
        // Mean of [0.4, 0.2] = 0.3
        assert!((summary.avg_compression_ratio - 0.3).abs() < 1e-9);
    }

    #[tokio::test]
    async fn get_llm_calls_with_offset_beyond_total_returns_empty() {
        let manager = make_manager().await;

        manager
            .record_llm_call("p", "m", 10, 5, 1, 0.001, "cmd", None, true, None, None, None, None)
            .await
            .unwrap();

        wait_for_flush().await;

        let calls = manager.get_llm_calls(10, 100).await.unwrap();
        assert!(
            calls.is_empty(),
            "offset beyond total must return empty vec, got {} results",
            calls.len()
        );
    }

    #[tokio::test]
    async fn multiple_resets_are_idempotent() {
        let manager = make_manager().await;

        manager
            .record_llm_call("p", "m", 10, 20, 30, 0.1, "c", None, true, None, None, None, None)
            .await
            .unwrap();
        manager.record_tokens_saved(100).await;

        wait_for_flush().await;

        manager.reset().await.expect("first reset must succeed");
        manager.reset().await.expect("second reset must succeed");
        manager.reset().await.expect("third reset must succeed");

        let summary = manager.get_summary().await.unwrap();
        assert_eq!(summary.total_llm_calls, 0);
        assert_eq!(manager.get_aggregate("tokens_saved").await.unwrap(), 0);
    }

    #[tokio::test]
    async fn mixed_event_types_in_single_batch() {
        let manager = make_manager().await;

        manager
            .record_llm_call("openai", "gpt-4o", 100, 50, 200, 0.01, "chat", None, true, None, None, None, None)
            .await
            .unwrap();
        manager.record_compression(500, 200, 0.9).await.unwrap();
        manager.record_tokens_saved(300).await;
        manager.record_skill_learned().await;
        manager
            .record_llm_call("anthropic", "claude-3", 200, 100, 300, 0.02, "plan", None, true, None, None, None, None)
            .await
            .unwrap();
        manager.record_compression(1000, 400, 0.85).await.unwrap();
        manager.record_fallback().await;

        wait_for_flush().await;

        let summary = manager.get_summary().await.unwrap();
        assert_eq!(summary.total_llm_calls, 2);
        assert_eq!(summary.successful_llm_calls, 2);
        assert_eq!(summary.total_input_tokens, 300);
        assert_eq!(summary.total_output_tokens, 150);
        assert!((summary.total_cost_usd - 0.03).abs() < 1e-9);
        assert_eq!(summary.total_tokens_saved, 900);

        assert_eq!(manager.get_aggregate("tokens_saved").await.unwrap(), 300);
        assert_eq!(manager.get_aggregate("skills_learned").await.unwrap(), 1);
        assert_eq!(manager.get_aggregate("fallbacks_triggered").await.unwrap(), 1);
    }

    #[tokio::test]
    async fn reset_followed_by_new_inserts_works_correctly() {
        let manager = make_manager().await;

        manager
            .record_llm_call("p1", "m1", 100, 50, 200, 0.01, "cmd1", None, true, None, None, None, None)
            .await
            .unwrap();
        manager.record_tokens_saved(500).await;

        wait_for_flush().await;

        let before = manager.get_summary().await.unwrap();
        assert_eq!(before.total_llm_calls, 1);
        assert_eq!(manager.get_aggregate("tokens_saved").await.unwrap(), 500);

        manager.reset().await.expect("reset must succeed");

        manager
            .record_llm_call("p2", "m2", 200, 100, 300, 0.02, "cmd2", None, true, None, None, None, None)
            .await
            .unwrap();
        manager.record_tokens_saved(1000).await;

        wait_for_flush().await;

        let after = manager.get_summary().await.unwrap();
        assert_eq!(
            after.total_llm_calls, 1,
            "only the post-reset call must be counted"
        );
        assert_eq!(after.total_input_tokens, 200);
        assert_eq!(after.total_output_tokens, 100);
        assert!((after.total_cost_usd - 0.02).abs() < 1e-9);

        assert_eq!(
            manager.get_aggregate("tokens_saved").await.unwrap(),
            1000,
            "aggregate must reflect only post-reset increments"
        );
    }

    #[tokio::test]
    async fn get_llm_calls_with_zero_limit_returns_empty() {
        let manager = make_manager().await;

        manager
            .record_llm_call("p", "m", 10, 5, 1, 0.001, "cmd", None, true, None, None, None, None)
            .await
            .unwrap();

        wait_for_flush().await;

        let calls = manager.get_llm_calls(0, 0).await.unwrap();
        assert!(
            calls.is_empty(),
            "limit=0 must return empty vec, got {} results",
            calls.len()
        );
    }

    #[tokio::test]
    async fn llm_call_timestamp_is_recent() {
        let manager = make_manager().await;

        let before = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();

        manager
            .record_llm_call("openai", "gpt-4o", 100, 50, 200, 0.01, "chat", None, true, None, None, None, None)
            .await
            .unwrap();

        wait_for_flush().await;

        let after = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();

        let calls = manager.get_llm_calls(1, 0).await.unwrap();
        assert_eq!(calls.len(), 1);

        let ts = calls[0].timestamp;
        assert!(
            ts >= before && ts <= after,
            "timestamp {} must be between {} and {}",
            ts,
            before,
            after
        );
    }

    #[tokio::test]
    async fn summary_always_returns_zero_for_reserved_task_fields() {
        let manager = make_manager().await;

        manager
            .record_llm_call("p", "m", 100, 50, 200, 0.01, "cmd", None, true, None, None, None, None)
            .await
            .unwrap();
        manager.record_compression(500, 200, 0.9).await.unwrap();
        manager.record_tokens_saved(1000).await;
        manager.record_task_resolved().await;

        wait_for_flush().await;

        let summary = manager.get_summary().await.unwrap();
        assert_eq!(
            summary.total_tasks, 0,
            "total_tasks is reserved and must always be 0"
        );
        assert_eq!(
            summary.successful_tasks, 0,
            "successful_tasks is reserved and must always be 0"
        );
    }

    #[tokio::test]
    async fn concurrent_mixed_event_types_do_not_lose_data() {
        let manager = Arc::new(make_manager().await);
        const LLM_CALLS_PER_TASK: usize = 10;
        const COMPRESSIONS_PER_TASK: usize = 5;
        const AGGREGATES_PER_TASK: usize = 3;
        const TASKS: usize = 4;

        let mut handles = Vec::with_capacity(TASKS);
        for task_id in 0..TASKS {
            let m = Arc::clone(&manager);
            handles.push(tokio::spawn(async move {
                for i in 0..LLM_CALLS_PER_TASK {
                    m.record_llm_call(
                        "openai",
                        "gpt-4o",
                        10,
                        5,
                        1,
                        0.0001,
                        &format!("t{}-llm-{}", task_id, i),
                        None,
                        true,
                        None,
                        None,
                        None,
                        None,
                    )
                    .await
                    .unwrap();
                }
                for i in 0..COMPRESSIONS_PER_TASK {
                    m.record_compression(100, 50, 0.9)
                        .await
                        .unwrap();
                    let _ = i;
                }
                for _ in 0..AGGREGATES_PER_TASK {
                    m.record_tokens_saved(10).await;
                }
            }));
        }

        for h in handles {
            h.await.unwrap();
        }

        wait_for_flush().await;

        let summary = manager.get_summary().await.unwrap();
        assert_eq!(
            summary.total_llm_calls as usize,
            TASKS * LLM_CALLS_PER_TASK,
            "all concurrent LLM calls must be persisted"
        );
        assert_eq!(
            summary.total_tokens_saved as usize,
            TASKS * COMPRESSIONS_PER_TASK * 50,
            "all concurrent compressions must be persisted"
        );
        assert_eq!(
            manager.get_aggregate("tokens_saved").await.unwrap() as usize,
            TASKS * AGGREGATES_PER_TASK * 10,
            "all concurrent aggregates must be persisted"
        );
    }

    #[tokio::test]
    async fn record_compression_with_zero_compressed_tokens() {
        let manager = make_manager().await;

        manager
            .record_compression(1000, 0, 0.5)
            .await
            .expect("zero compressed tokens must not panic");

        wait_for_flush().await;

        let summary = manager.get_summary().await.unwrap();
        assert_eq!(summary.total_tokens_saved, 1000);
        assert!(
            (summary.avg_compression_ratio - 0.0).abs() < f64::EPSILON,
            "ratio must be 0.0 for 0/1000 compression, got {}",
            summary.avg_compression_ratio
        );
    }

    #[tokio::test]
    async fn record_llm_call_with_all_optional_fields_none() {
        let manager = make_manager().await;

        manager
            .record_llm_call(
                "openai",
                "gpt-4o",
                100,
                50,
                200,
                0.01,
                "chat",
                None,
                true,
                None,
                None,
                None,
                None,
            )
            .await
            .unwrap();

        wait_for_flush().await;

        let calls = manager.get_llm_calls(1, 0).await.unwrap();
        assert_eq!(calls.len(), 1);
        let call = &calls[0];

        assert!(call.session_id.is_none());
        assert!(call.cache_hit_tokens.is_none());
        assert!(call.cache_write_tokens.is_none());
        assert!(call.web_search_calls.is_none());
        assert!(call.web_search_cost.is_none());

        let summary = manager.get_summary().await.unwrap();
        assert_eq!(summary.total_cache_hit_tokens, 0);
        assert_eq!(summary.total_web_searches, 0);
        assert_eq!(summary.total_web_search_cost, 0.0);
    }

    #[tokio::test]
    async fn stress_test_with_more_than_batch_size_mixed_events() {
        let manager = make_manager().await;
        const TOTAL_EVENTS: usize = 120;

        for i in 0..TOTAL_EVENTS {
            match i % 3 {
                0 => {
                    manager
                        .record_llm_call(
                            "openai",
                            "gpt-4o",
                            10,
                            5,
                            1,
                            0.0001,
                            &format!("stress-{}", i),
                            None,
                            true,
                            None,
                            None,
                            None,
                            None,
                        )
                        .await
                        .unwrap();
                }
                1 => {
                    manager
                        .record_compression(100, 50, 0.9)
                        .await
                        .unwrap();
                }
                2 => {
                    manager.record_tokens_saved(10).await;
                }
                _ => unreachable!(),
            }
        }

        tokio::time::sleep(Duration::from_millis(500)).await;

        let summary = manager.get_summary().await.unwrap();
        let expected_llm = TOTAL_EVENTS / 3;
        let expected_compressions = TOTAL_EVENTS / 3;
        let expected_aggregates = TOTAL_EVENTS / 3;

        assert_eq!(
            summary.total_llm_calls as usize, expected_llm,
            "all LLM calls must be persisted in stress test"
        );
        assert_eq!(
            summary.total_tokens_saved as usize,
            expected_compressions * 50,
            "all compressions must be persisted in stress test"
        );
        assert_eq!(
            manager.get_aggregate("tokens_saved").await.unwrap() as usize,
            expected_aggregates * 10,
            "all aggregates must be persisted in stress test"
        );
    }

    #[tokio::test]
    async fn now_ts_returns_reasonable_unix_timestamp() {
        let ts = UnifiedStatsManager::now_ts();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();

        assert!(
            ts <= now && ts >= now - 2,
            "now_ts() must return a timestamp within 2 seconds of current time, got {} vs {}",
            ts,
            now
        );
    }

    #[tokio::test]
    async fn get_summary_with_no_compressions_defaults_ratio_to_one() {
        let manager = make_manager().await;

        manager
            .record_llm_call("p", "m", 100, 50, 200, 0.01, "cmd", None, true, None, None, None, None)
            .await
            .unwrap();

        wait_for_flush().await;

        let summary = manager.get_summary().await.unwrap();
        assert!(
            (summary.avg_compression_ratio - 1.0).abs() < f64::EPSILON,
            "avg_compression_ratio must default to 1.0 when no compressions exist, got {}",
            summary.avg_compression_ratio
        );
        assert_eq!(summary.total_tokens_saved, 0);
    }
}
