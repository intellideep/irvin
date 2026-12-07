//! Background scheduler for the EngramDB sleep cycle.
//!
//! The sleep cycle is the core differentiator of EngramDB. It is a periodic
//! background process that consolidates episodic memories into semantic
//! knowledge, applies Ebbinghaus decay, and prunes memories that have fallen
//! below the retention threshold. The scheduler owns the cadence; the heavy
//! lifting is delegated to the `ConsolidationEngine` from `irvin-engram`.
//!
//! The scheduler runs as a Tokio background task triggered at a configurable
//! interval, which defaults to every six hours. It supports two execution
//! modes. When an agent identifier is supplied, the cycle consolidates only
//! the memories belonging to that agent. When no agent is specified, the
//! scheduler iterates over every registered agent and accumulates the
//! individual reports into a single cross-agent summary.
//!
//! Integration with the rest of the engine is straightforward. The scheduler
//! shares the `EngramStore` instance owned by the engine and optionally
//! receives an `LLMProvider` for LLM-assisted semantic summarization when the
//! `llm-summary` feature is enabled. Graceful shutdown is handled through a
//! `CancellationToken`: the scheduler completes the current cycle before
//! exiting when the token is cancelled.

#[cfg(feature = "engram")]
use irvin_engram::{ConsolidationConfig, ConsolidationEngine, ConsolidationReport, EngramStore};

#[cfg(all(feature = "engram", feature = "llm-summary"))]
use irvin_providers::traits::LLMProvider;

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::RwLock;
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, warn};

const DEFAULT_SLEEP_INTERVAL_SECS: u64 = 6 * 60 * 60;

/// Configuration for the consolidation scheduler.
#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    /// Interval between sleep cycles.
    pub interval: Duration,
    /// Whether the scheduler is enabled.
    pub enabled: bool,
    /// Maximum number of episodic memories to process per cycle.
    pub max_memories_per_cycle: usize,
    /// Whether to emit telemetry events.
    pub emit_telemetry: bool,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            interval: Duration::from_secs(DEFAULT_SLEEP_INTERVAL_SECS),
            enabled: true,
            max_memories_per_cycle: 100,
            emit_telemetry: true,
        }
    }
}

/// Background scheduler that runs the EngramDB sleep cycle periodically.
#[derive(Debug)]
pub struct ConsolidationScheduler {
    #[cfg(feature = "engram")]
    engine: ConsolidationEngine,
    #[cfg(all(feature = "engram", feature = "llm-summary"))]
    engram_store: Arc<EngramStore>,
    config: SchedulerConfig,
    cancellation_token: CancellationToken,
    known_agents: Arc<RwLock<HashSet<String>>>,
}

impl ConsolidationScheduler {
    /// Create a new consolidation scheduler backed by the given engram store.
    ///
    /// The scheduler builds its internal `ConsolidationEngine` from the store
    /// and the interval declared in `config`. The LLM provider is not set
    /// here; use `with_llm_provider` to attach one when the `llm-summary`
    /// feature is enabled.
    #[cfg(feature = "engram")]
    pub fn new(engram_store: Arc<EngramStore>, config: SchedulerConfig) -> Self {
        let consolidation_config = Self::build_consolidation_config(&config);

        #[cfg(feature = "llm-summary")]
        let engine =
            ConsolidationEngine::new(Arc::clone(&engram_store), consolidation_config, None);
        #[cfg(not(feature = "llm-summary"))]
        let engine = ConsolidationEngine::new(Arc::clone(&engram_store), consolidation_config);

        Self {
            engine,
            #[cfg(feature = "llm-summary")]
            engram_store,
            config,
            cancellation_token: CancellationToken::new(),
            known_agents: Arc::new(RwLock::new(HashSet::new())),
        }
    }

    #[cfg(feature = "engram")]
    fn build_consolidation_config(
        config: &SchedulerConfig,
    ) -> ConsolidationConfig {
        ConsolidationConfig {
            similarity_threshold: 0.80,
            min_cluster_size: 3,
            max_age_hours: 48,
            min_importance_threshold: 0.1,
            max_days_since_access: 30,
            emotional_valence_threshold: 0.5,
            emotional_importance_boost: 0.1,
            apply_decay: true,
            enable_pruning: true,
            cycle_interval_hours: config.interval.as_secs() / 3600,
            #[cfg(feature = "llm-summary")]
            llm_summary_max_tokens: 256,
            #[cfg(feature = "llm-summary")]
            llm_summary_temperature: 0.2,
            #[cfg(feature = "llm-summary")]
            llm_summary_timeout_ms: 10_000,
            #[cfg(feature = "llm-summary")]
            fallback_to_concatenation: true,
        }
    }

    /// Register an agent so the cross-agent cycle includes it.
    pub async fn register_agent(&self, agent_id: &str) {
        self.known_agents
            .write()
            .await
            .insert(agent_id.to_string());
        debug!(agent_id, "Agent registered with consolidation scheduler");
    }

    /// Remove an agent from the cross-agent cycle.
    pub async fn unregister_agent(&self, agent_id: &str) {
        self.known_agents.write().await.remove(agent_id);
        debug!(agent_id, "Agent unregistered from consolidation scheduler");
    }

    /// Return the list of agents currently known to the scheduler.
    pub async fn get_known_agents(&self) -> Vec<String> {
        self.known_agents.read().await.iter().cloned().collect()
    }

    /// Attach an LLM provider for semantic summarization during consolidation.
    ///
    /// This method is only available when the `llm-summary` feature is
    /// enabled. It rebuilds the internal `ConsolidationEngine` with the
    /// supplied provider. Pass `None` to fall back to extractive
    /// summarization.
    #[cfg(all(feature = "engram", feature = "llm-summary"))]
    pub fn with_llm_provider(mut self, llm_provider: Option<Arc<dyn LLMProvider>>) -> Self {
        let consolidation_config = Self::build_consolidation_config(&self.config);

        self.engine = ConsolidationEngine::new(
            Arc::clone(&self.engram_store),
            consolidation_config,
            llm_provider,
        );
        self
    }

    /// Start the scheduler as a background Tokio task.
    ///
    /// Returns a `SchedulerHandle` that can be used to stop the scheduler
    /// gracefully and to query whether the background task is still alive.
    pub fn start(self: Arc<Self>) -> SchedulerHandle {
        let self_clone = Arc::clone(&self);
        let handle = tokio::spawn(async move {
            self_clone.run_loop().await;
        });

        info!(
            interval_secs = self.config.interval.as_secs(),
            "Consolidation scheduler started"
        );

        let token = self.cancellation_token.clone();
        SchedulerHandle {
            cancellation_token: token,
            join_handle: handle,
        }
    }

    async fn run_loop(&self) {
        if !self.config.enabled {
            debug!("Consolidation scheduler disabled via config");
            return;
        }

        let mut interval = tokio::time::interval(self.config.interval);
        interval.tick().await;

        loop {
            tokio::select! {
                _ = interval.tick() => {
                    if let Err(e) = self.run_cycle().await {
                        error!(error = %e, "Consolidation cycle failed");
                    }
                }
                _ = self.cancellation_token.cancelled() => {
                    info!("Consolidation scheduler shutting down");
                    break;
                }
            }
        }
    }

    /// Run a single consolidation cycle across all known agents.
    #[cfg(feature = "engram")]
    async fn run_cycle(&self) -> crate::MemoryResult<ConsolidationReport> {
        self.run_cycle_scoped(None).await
    }

    /// Run a consolidation cycle, optionally scoped to a single agent.
    ///
    /// When `agent_id` is `Some`, only that agent's memories are processed
    /// and the report reflects a single-agent cycle. When `agent_id` is
    /// `None`, the scheduler iterates over every registered agent and
    /// accumulates the results into a combined report.
    #[cfg(feature = "engram")]
    async fn run_cycle_scoped(
        &self,
        agent_id: Option<&str>,
    ) -> crate::MemoryResult<ConsolidationReport> {
        if let Some(aid) = agent_id {
            info!(agent_id = aid, "Starting consolidation cycle (sleep phase)");
            let start = std::time::Instant::now();

            let report = self.engine.sleep_cycle_for_agent(Some(aid)).await?;

            let duration = start.elapsed();
            info!(
                agent_id = aid,
                episodic_processed = report.episodic_processed,
                semantic_created = report.semantic_created,
                decayed = report.decayed,
                pruned = report.pruned,
                duration_ms = duration.as_millis(),
                "Consolidation cycle completed for agent"
            );

            return Ok(report);
        }

        let agents = self.known_agents.read().await.clone();
        let mut total = ConsolidationReport {
            episodic_processed: 0,
            semantic_created: 0,
            decayed: 0,
            pruned: 0,
            emotional_reinforced: 0,
            duration_ms: 0,
            completed_at: chrono::Utc::now(),
        };

        for aid in &agents {
            let start = std::time::Instant::now();
            let report = self
                .engine
                .sleep_cycle_for_agent(Some(aid.as_str()))
                .await?;

            total.episodic_processed += report.episodic_processed;
            total.semantic_created += report.semantic_created;
            total.decayed += report.decayed;
            total.pruned += report.pruned;
            total.emotional_reinforced += report.emotional_reinforced;
            total.duration_ms += start.elapsed().as_millis() as u64;
        }

        total.completed_at = chrono::Utc::now();

        info!(
            agents_processed = agents.len(),
            episodic_processed = total.episodic_processed,
            semantic_created = total.semantic_created,
            decayed = total.decayed,
            pruned = total.pruned,
            duration_ms = total.duration_ms,
            "Cross-agent consolidation cycle completed"
        );

        Ok(total)
    }

    /// Trigger an immediate consolidation cycle across all known agents.
    #[cfg(feature = "engram")]
    pub async fn trigger_now(&self) -> crate::MemoryResult<ConsolidationReport> {
        info!("Manual consolidation cycle triggered");
        self.run_cycle().await
    }

    /// Trigger an immediate consolidation cycle for a specific agent.
    #[cfg(feature = "engram")]
    pub async fn trigger_now_for_agent(
        &self,
        agent_id: &str,
    ) -> crate::MemoryResult<ConsolidationReport> {
        info!(agent_id, "Manual consolidation cycle triggered for agent");
        self.run_cycle_scoped(Some(agent_id)).await
    }
}

/// Handle for controlling a running scheduler.
///
/// The handle holds a clone of the cancellation token and the join handle of
/// the background task. Dropping the handle does not stop the scheduler; call
/// `stop` explicitly to request a graceful shutdown.
#[derive(Debug)]
pub struct SchedulerHandle {
    cancellation_token: CancellationToken,
    join_handle: tokio::task::JoinHandle<()>,
}

impl SchedulerHandle {
    /// Request a graceful shutdown and wait for the background task to finish.
    pub async fn stop(self) {
        self.cancellation_token.cancel();
        if let Err(e) = self.join_handle.await {
            warn!(error = %e, "Scheduler task panicked during shutdown");
        }
        info!("Consolidation scheduler stopped");
    }

    /// Check whether the background task is still running.
    pub fn is_running(&self) -> bool {
        !self.join_handle.is_finished()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_engram::EngramStore;
    use irvin_storage::SqliteBackend;
    use std::sync::Arc;

    async fn make_store() -> Arc<EngramStore> {
        let backend = Arc::new(SqliteBackend::new_in_memory().expect("in-memory sqlite backend"));
        Arc::new(EngramStore::new(backend).expect("engram store creation"))
    }

    fn short_interval_config() -> SchedulerConfig {
        SchedulerConfig {
            interval: Duration::from_millis(50),
            enabled: true,
            max_memories_per_cycle: 100,
            emit_telemetry: false,
        }
    }

    #[test]
    fn default_config_has_six_hour_interval() {
        let config = SchedulerConfig::default();
        assert!(config.enabled);
        assert_eq!(config.interval, Duration::from_secs(6 * 60 * 60));
        assert_eq!(config.max_memories_per_cycle, 100);
        assert!(config.emit_telemetry);
    }

    #[tokio::test]
    async fn register_and_unregister_agents() {
        let store = make_store().await;
        let scheduler = ConsolidationScheduler::new(store, SchedulerConfig::default());

        assert!(scheduler.get_known_agents().await.is_empty());

        scheduler.register_agent("agent_alpha").await;
        scheduler.register_agent("agent_beta").await;
        scheduler.register_agent("agent_gamma").await;

        let agents = scheduler.get_known_agents().await;
        assert_eq!(agents.len(), 3);
        assert!(agents.contains(&"agent_alpha".to_string()));
        assert!(agents.contains(&"agent_beta".to_string()));
        assert!(agents.contains(&"agent_gamma".to_string()));

        scheduler.unregister_agent("agent_beta").await;
        let agents = scheduler.get_known_agents().await;
        assert_eq!(agents.len(), 2);
        assert!(!agents.contains(&"agent_beta".to_string()));
    }

    #[tokio::test]
    async fn register_same_agent_twice_is_idempotent() {
        let store = make_store().await;
        let scheduler = ConsolidationScheduler::new(store, SchedulerConfig::default());

        scheduler.register_agent("agent_x").await;
        scheduler.register_agent("agent_x").await;
        scheduler.register_agent("agent_x").await;

        let agents = scheduler.get_known_agents().await;
        assert_eq!(agents.len(), 1);
        assert_eq!(agents[0], "agent_x");
    }

    #[tokio::test]
    async fn unregister_unknown_agent_does_not_panic() {
        let store = make_store().await;
        let scheduler = ConsolidationScheduler::new(store, SchedulerConfig::default());

        scheduler.unregister_agent("nonexistent").await;
        assert!(scheduler.get_known_agents().await.is_empty());
    }

    #[cfg(feature = "engram")]
    #[tokio::test]
    async fn run_cycle_scoped_single_agent_returns_report() {
        let store = make_store().await;
        let config = SchedulerConfig::default();
        let scheduler = ConsolidationScheduler::new(store, config);

        scheduler.register_agent("agent_one").await;
        scheduler.register_agent("agent_two").await;

        let report = scheduler
            .run_cycle_scoped(Some("agent_one"))
            .await
            .expect("single-agent cycle should succeed");

        assert_eq!(report.episodic_processed, 0);
        assert_eq!(report.semantic_created, 0);
        assert_eq!(report.decayed, 0);
        assert_eq!(report.pruned, 0);
        assert_eq!(report.emotional_reinforced, 0);
    }

    #[cfg(feature = "engram")]
    #[tokio::test]
    async fn run_cycle_scoped_cross_agent_accumulates_reports() {
        let store = make_store().await;
        let config = SchedulerConfig::default();
        let scheduler = ConsolidationScheduler::new(store, config);

        scheduler.register_agent("agent_m").await;
        scheduler.register_agent("agent_n").await;
        scheduler.register_agent("agent_o").await;

        let report = scheduler
            .run_cycle_scoped(None)
            .await
            .expect("cross-agent cycle should succeed");

        assert_eq!(report.episodic_processed, 0);
        assert_eq!(report.semantic_created, 0);
    }

    #[cfg(feature = "engram")]
    #[tokio::test]
    async fn trigger_now_delegates_to_run_cycle() {
        let store = make_store().await;
        let scheduler = ConsolidationScheduler::new(store, SchedulerConfig::default());

        scheduler.register_agent("agent_trigger").await;

        let report = scheduler
            .trigger_now()
            .await
            .expect("trigger_now should succeed");

        assert_eq!(report.episodic_processed, 0);
    }

    #[cfg(feature = "engram")]
    #[tokio::test]
    async fn trigger_now_for_agent_scopes_correctly() {
        let store = make_store().await;
        let scheduler = ConsolidationScheduler::new(store, SchedulerConfig::default());

        scheduler.register_agent("agent_scoped").await;

        let report = scheduler
            .trigger_now_for_agent("agent_scoped")
            .await
            .expect("trigger_now_for_agent should succeed");

        assert_eq!(report.episodic_processed, 0);
        assert_eq!(report.semantic_created, 0);
    }

    #[tokio::test]
    async fn disabled_scheduler_exits_immediately() {
        let store = make_store().await;
        let config = SchedulerConfig {
            enabled: false,
            interval: Duration::from_millis(10),
            max_memories_per_cycle: 100,
            emit_telemetry: false,
        };
        let scheduler = Arc::new(ConsolidationScheduler::new(store, config));
        let handle = scheduler.start();

        tokio::time::sleep(Duration::from_millis(100)).await;

        assert!(
            !handle.is_running(),
            "Disabled scheduler should exit immediately after start"
        );
    }

    #[tokio::test]
    async fn scheduler_handle_stop_cancels_token() {
        let store = make_store().await;
        let config = short_interval_config();
        let scheduler = Arc::new(ConsolidationScheduler::new(store, config));
        let handle = scheduler.start();

        assert!(handle.is_running());

        let token = handle.cancellation_token.clone();
        assert!(!token.is_cancelled(), "Token should not be cancelled before stop()");

        handle.stop().await;

        assert!(token.is_cancelled(), "Token should be cancelled after stop()");
    }

    #[cfg(feature = "engram")]
    #[tokio::test]
    async fn scheduler_executes_cycles_periodically() {
        let store = make_store().await;
        let config = SchedulerConfig {
            interval: Duration::from_millis(50),
            enabled: true,
            max_memories_per_cycle: 100,
            emit_telemetry: false,
        };
        let scheduler = Arc::new(ConsolidationScheduler::new(store, config));

        scheduler.register_agent("periodic_agent").await;

        let handle = scheduler.start();

        tokio::time::sleep(Duration::from_millis(180)).await;

        assert!(handle.is_running(), "Scheduler should still be running");

        handle.stop().await;
    }

    #[cfg(feature = "engram")]
    #[tokio::test]
    async fn cross_agent_cycle_with_no_agents_produces_empty_report() {
        let store = make_store().await;
        let scheduler = ConsolidationScheduler::new(store, SchedulerConfig::default());

        let report = scheduler
            .run_cycle_scoped(None)
            .await
            .expect("cross-agent cycle with no agents should succeed");

        assert_eq!(report.episodic_processed, 0);
        assert_eq!(report.semantic_created, 0);
        assert_eq!(report.decayed, 0);
        assert_eq!(report.pruned, 0);
        assert_eq!(report.emotional_reinforced, 0);
        assert_eq!(report.duration_ms, 0);
    }

    #[tokio::test]
    async fn scheduler_responds_to_cancellation_token() {
        let store = make_store().await;
        let config = short_interval_config();
        let scheduler = Arc::new(ConsolidationScheduler::new(store, config));
        let handle = scheduler.start();

        assert!(handle.is_running());

        handle.cancellation_token.cancel();

        let join_handle = handle.join_handle;

        let join_result = join_handle.await;
        assert!(
            join_result.is_ok(),
            "Scheduler task should not panic on cancel"
        );
    }

    #[test]
    fn test_default_config_six_hour_interval() {
        let config = SchedulerConfig::default();
        assert_eq!(config.interval.as_secs(), 6 * 60 * 60);
        assert!(config.enabled);
        assert_eq!(config.max_memories_per_cycle, 100);
        assert!(config.emit_telemetry);
    }

    #[test]
    fn test_config_clone_preserves_values() {
        let original = SchedulerConfig {
            interval: Duration::from_secs(120),
            enabled: false,
            max_memories_per_cycle: 42,
            emit_telemetry: false,
        };
        let cloned = original.clone();
        assert_eq!(cloned.interval, original.interval);
        assert_eq!(cloned.enabled, original.enabled);
        assert_eq!(cloned.max_memories_per_cycle, original.max_memories_per_cycle);
    }

    #[cfg(feature = "engram")]
    async fn build_scheduler() -> ConsolidationScheduler {
        let backend = Arc::new(irvin_storage::SqliteBackend::new_in_memory().unwrap());
        let store = Arc::new(irvin_engram::EngramStore::new(backend).unwrap());
        ConsolidationScheduler::new(store, SchedulerConfig::default())
    }

    #[tokio::test]
    #[cfg(feature = "engram")]
    async fn test_register_agent_adds_to_known_set() {
        let scheduler = build_scheduler().await;

        scheduler.register_agent("agent-alpha").await;
        scheduler.register_agent("agent-beta").await;

        let agents = scheduler.get_known_agents().await;
        assert_eq!(agents.len(), 2);
        assert!(agents.contains(&"agent-alpha".to_string()));
        assert!(agents.contains(&"agent-beta".to_string()));
    }

    #[tokio::test]
    #[cfg(feature = "engram")]
    async fn test_register_agent_is_idempotent() {
        let scheduler = build_scheduler().await;

        scheduler.register_agent("agent-alpha").await;
        scheduler.register_agent("agent-alpha").await;
        scheduler.register_agent("agent-alpha").await;

        assert_eq!(scheduler.get_known_agents().await.len(), 1);
    }

    #[tokio::test]
    #[cfg(feature = "engram")]
    async fn test_unregister_agent_removes_from_set() {
        let scheduler = build_scheduler().await;

        scheduler.register_agent("agent-alpha").await;
        scheduler.register_agent("agent-beta").await;
        scheduler.unregister_agent("agent-alpha").await;

        let agents = scheduler.get_known_agents().await;
        assert_eq!(agents.len(), 1);
        assert!(agents.contains(&"agent-beta".to_string()));
    }

    #[tokio::test]
    #[cfg(feature = "engram")]
    async fn test_unregister_unknown_agent_is_silent() {
        let scheduler = build_scheduler().await;
        scheduler.unregister_agent("non-existent").await;
        assert!(scheduler.get_known_agents().await.is_empty());
    }

    #[test]
    #[cfg(feature = "engram")]
    fn test_build_consolidation_config_uses_scheduler_interval() {
        let config = SchedulerConfig {
            interval: Duration::from_secs(7200), // 2 horas
            enabled: true,
            max_memories_per_cycle: 50,
            emit_telemetry: true,
        };
        let consolidation = ConsolidationScheduler::build_consolidation_config(&config);
        assert_eq!(consolidation.cycle_interval_hours, 2);
        assert!(consolidation.apply_decay);
        assert!(consolidation.enable_pruning);
    }

    #[test]
    #[cfg(feature = "engram")]
    fn test_consolidation_config_thresholds_are_reasonable() {
        let config = SchedulerConfig::default();
        let consolidation = ConsolidationScheduler::build_consolidation_config(&config);

        assert!(consolidation.similarity_threshold > 0.7);
        assert!(consolidation.min_cluster_size >= 2);
        assert!(consolidation.max_age_hours > 0);
        assert!(consolidation.min_importance_threshold > 0.0);
    }

    #[tokio::test]
    #[cfg(feature = "engram")]
    async fn test_trigger_now_on_empty_store_returns_zero_report() {
        let scheduler = build_scheduler().await;
        scheduler.register_agent("agent-empty").await;

        let report = scheduler.trigger_now().await.unwrap();

        assert_eq!(report.episodic_processed, 0);
        assert_eq!(report.semantic_created, 0);
        assert_eq!(report.decayed, 0);
        assert_eq!(report.pruned, 0);
    }

    #[tokio::test]
    #[cfg(feature = "engram")]
    async fn test_trigger_now_for_agent_isolates_scope() {
        let scheduler = build_scheduler().await;
        scheduler.register_agent("agent-a").await;
        scheduler.register_agent("agent-b").await;

        let report = scheduler.trigger_now_for_agent("agent-a").await.unwrap();
        assert_eq!(report.episodic_processed, 0);
    }

    #[tokio::test]
    #[cfg(feature = "engram")]
    async fn test_handle_reports_running_state() {
        let scheduler = Arc::new({
            let backend = Arc::new(irvin_storage::SqliteBackend::new_in_memory().unwrap());
            let store = Arc::new(irvin_engram::EngramStore::new(backend).unwrap());
            ConsolidationScheduler::new(
                store,
                SchedulerConfig {
                    interval: Duration::from_secs(3600),
                    enabled: true,
                    max_memories_per_cycle: 100,
                    emit_telemetry: false,
                },
            )
        });

        let handle = scheduler.start();
        assert!(handle.is_running(), "background task should be alive right after start");

        let was_running = handle.is_running();
        handle.stop().await;

        assert!(was_running, "handle should have been running before stop");
    }

    #[tokio::test]
    #[cfg(feature = "engram")]
    async fn test_disabled_scheduler_exits_immediately() {
        let scheduler = Arc::new({
            let backend = Arc::new(irvin_storage::SqliteBackend::new_in_memory().unwrap());
            let store = Arc::new(irvin_engram::EngramStore::new(backend).unwrap());
            ConsolidationScheduler::new(
                store,
                SchedulerConfig {
                    enabled: false,
                    interval: Duration::from_secs(60),
                    ..SchedulerConfig::default()
                },
            )
        });

        let handle = scheduler.start();
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert!(!handle.is_running());
    }
}
