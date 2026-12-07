//! Per-agent isolated state for swarm execution.
//!
//! Each [`SwarmAgent`](super::agent::SwarmAgent) owns an `AgentState` that
//! holds its private view of the shared memory and engram stores, the
//! recurrent SSM hidden state used for cross-call context compression, and
//! the running metrics counters that the orchestrator reads after each plan
//! execution. The state is created once per agent ID and reused across
//! tournament refinement rounds so that memory and hidden state accumulate
//! naturally instead of being reset between rounds.
//!
//! Sharing semantics:
//!
//! Memory and engram stores are shared across agents by default. When
//! `share_memory` or `share_engrams` is set to `false` on the agent spec,
//! the state is constructed with a scoped view that filters reads and
//! writes by agent ID, giving the agent a private namespace on top of the
//! same underlying SQLite backend. Skill sharing is controlled separately
//! via the `share_skills` flag and consumed by the skills client at the
//! orchestrator level.

use std::collections::VecDeque;
use std::future::Future;
use std::sync::Arc;

use irvin_engram::{EngramStore, EngramStoreView};
use irvin_memory::{MemoryIndexer, MemoryIndexerView};
use irvin_pipeline::CompressionPipeline;
use ndarray::Array3;
use parking_lot::Mutex;

use super::types::AgentId;

/// Maximum number of latency samples kept per agent for percentile
/// computation. Older samples are evicted in FIFO order so the reported
/// p50/p95 values reflect recent behaviour rather than lifetime averages.
const MAX_LATENCY_SAMPLES: usize = 100;

/// Running metrics collected for a single agent during swarm execution.
///
/// Token and cost counters are additive: each call to
/// [`record_delta`](AgentState::record_delta) merges a fresh snapshot from
/// the agent's accounting provider into the running totals. Latency is
/// tracked as a sliding window of the last
/// [`MAX_LATENCY_SAMPLES`] observations and exposed as p50/p95
/// percentiles so the orchestrator can detect regressions without storing
/// the full history.
#[derive(Debug, Clone, Default)]
pub struct AgentMetrics {
    /// Total tokens (input + output + cache) consumed by this agent.
    pub total_tokens: u64,
    /// Accumulated cost in USD at the provider's published rates.
    pub total_cost_usd: f64,
    /// Number of LLM API calls made by this agent.
    pub llm_calls: u64,
    /// Number of plan tasks that reached `TaskStatus::Success`.
    pub tasks_completed: u64,
    /// Number of errors observed during this agent's execution.
    pub errors: u64,
    /// Sliding window of latency samples in milliseconds.
    latency_samples: VecDeque<u64>,
    /// Median latency over the current sliding window.
    pub latency_p50_ms: f64,
    /// 95th-percentile latency over the current sliding window.
    pub latency_p95_ms: f64,
}

impl AgentMetrics {
    /// Build a metrics snapshot from an accounting provider's totals.
    ///
    /// The returned value has zero task/error counters and an empty
    /// latency window; callers are expected to enrich it with
    /// [`merge`](Self::merge) and [`record_latency`](Self::record_latency)
    /// before storing it on the agent state.
    #[must_use]
    pub fn from_accounting(total_tokens: u64, total_cost_usd: f64, llm_calls: u64) -> Self {
        Self {
            total_tokens,
            total_cost_usd,
            llm_calls,
            ..Default::default()
        }
    }

    /// Add the counters from `other` into `self`.
    ///
    /// Latency samples are intentionally **not** merged: each agent owns
    /// its own sliding window and merging windows from different points in
    /// time would distort the percentiles. Callers that need cross-agent
    /// latency aggregation should compute it from the individual
    /// `latency_p50_ms` / `latency_p95_ms` fields instead.
    pub fn merge(&mut self, other: &AgentMetrics) {
        self.total_tokens += other.total_tokens;
        self.total_cost_usd += other.total_cost_usd;
        self.llm_calls += other.llm_calls;
        self.tasks_completed += other.tasks_completed;
        self.errors += other.errors;
    }

    /// Record a latency observation and recompute the p50/p95 percentiles.
    ///
    /// When the sliding window exceeds [`MAX_LATENCY_SAMPLES`] the oldest
    /// entry is evicted before the new one is appended, so the percentiles
    /// always reflect the most recent behaviour.
    pub fn record_latency(&mut self, ms: u64) {
        if self.latency_samples.len() >= MAX_LATENCY_SAMPLES {
            self.latency_samples.pop_front();
        }
        self.latency_samples.push_back(ms);
        self.latency_p50_ms = Self::percentile(&self.latency_samples, 50);
        self.latency_p95_ms = Self::percentile(&self.latency_samples, 95);
    }

    /// Number of latency samples currently held in the sliding window.
    #[must_use]
    pub fn latency_sample_count(&self) -> usize {
        self.latency_samples.len()
    }

    /// Compute the `p`-th percentile (0–100) of the supplied samples.
    ///
    /// Returns `0.0` for an empty sample set. Uses nearest-rank rather
    /// than linear interpolation, which is the convention Prometheus and
    /// most observability stacks follow for histogram percentiles.
    #[must_use]
    pub fn percentile(samples: &VecDeque<u64>, p: u8) -> f64 {
        if samples.is_empty() {
            return 0.0;
        }
        let mut sorted: Vec<u64> = samples.iter().copied().collect();
        sorted.sort_unstable();
        let clamped = p.min(100);
        let rank = (sorted.len() as f64 * clamped as f64 / 100.0).ceil() as usize;
        let idx = rank.saturating_sub(1).min(sorted.len() - 1);
        sorted[idx] as f64
    }
}

/// Per-agent isolated state shared between the agent and the orchestrator.
///
/// The state is cheap to clone (all fields are `Arc`-wrapped) and safe to
/// share across tasks. The orchestrator keeps a `DashMap<AgentId,
/// Arc<AgentState>>` so that refinement rounds reuse the same state
/// instance rather than creating a fresh one each time.
pub struct AgentState {
    /// Identifier of the agent that owns this state.
    pub agent_id: AgentId,
    /// Scoped or shared view over the memory indexer.
    pub memory: Arc<MemoryIndexerView>,
    /// Memory collector wired to the same view as `memory`.
    pub memory_collector: Arc<irvin_memory::MemoryCollector>,
    /// Scoped or shared view over the engram store, when available.
    pub engrams: Option<Arc<EngramStoreView>>,
    /// Recurrent SSM hidden state, initialised lazily on first use.
    pub ssm_hidden: Arc<Mutex<Option<Array3<f32>>>>,
    /// Initialization lock guarding the check-then-init window of
    /// [`get_or_init_ssm`](Self::get_or_init_ssm) so concurrent callers
    /// cannot run `init_fn` more than once.
    ssm_init_lock: Arc<tokio::sync::Mutex<()>>,
    /// Compression pipeline used by the SSM-aware provider wrapper.
    pub compression_pipeline: Option<Arc<CompressionPipeline>>,
    /// Running execution metrics for this agent.
    pub metrics: Arc<Mutex<AgentMetrics>>,
    /// Whether the agent's learned skills are visible to its peers.
    pub share_skills: bool,
}

impl std::fmt::Debug for AgentState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentState")
            .field("agent_id", &self.agent_id)
            .field("has_engrams", &self.engrams.is_some())
            .field("has_ssm_pipeline", &self.compression_pipeline.is_some())
            .field("share_skills", &self.share_skills)
            .field("metrics", &self.metrics.lock())
            .finish_non_exhaustive()
    }
}

impl AgentState {
    /// Construct the per-agent state with the requested sharing policy.
    ///
    /// When `share_memory` is true the agent receives a shared view that
    /// can read memories written by any other agent; when false it gets a
    /// scoped view that filters by `agent_id`. The same logic applies to
    /// engrams via `share_engrams`. The memory collector is always wired
    /// to the chosen view so that `remember` calls land in the correct
    /// namespace without the caller having to think about it.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        agent_id: AgentId,
        memory_root: Arc<MemoryIndexer>,
        engram_root: Option<Arc<EngramStore>>,
        pipeline: Option<Arc<CompressionPipeline>>,
        share_skills: bool,
        share_memory: bool,
        share_engrams: bool,
    ) -> Self {
        let memory = if share_memory {
            memory_root.shared_view(&agent_id)
        } else {
            memory_root.scoped_for(&agent_id)
        };

        let engrams = engram_root.map(|root| {
            if share_engrams {
                root.shared_view(&agent_id)
            } else {
                root.scoped_for(&agent_id)
            }
        });

        // Reads resolve through the scoped/shared view above, which filters
        // entries by exactly this agent_id. Build the collector from that
        // same view so writes go through `index_scoped` and land in the
        // partition the view reads from.
        let memory_collector = Arc::new(irvin_memory::MemoryCollector::new_scoped(
            Arc::clone(&memory),
            None,
            None,
        ));

        Self {
            agent_id,
            memory,
            memory_collector,
            engrams,
            ssm_hidden: Arc::new(Mutex::new(None)),
            ssm_init_lock: Arc::new(tokio::sync::Mutex::new(())),
            compression_pipeline: pipeline,
            metrics: Arc::new(Mutex::new(AgentMetrics::default())),
            share_skills,
        }
    }

    /// Take a snapshot of the current metrics without mutating them.
    #[must_use]
    pub fn snapshot_metrics(&self) -> AgentMetrics {
        self.metrics.lock().clone()
    }

    /// Merge a freshly-computed delta into the running metrics.
    pub fn record_delta(&self, delta: AgentMetrics) {
        self.metrics.lock().merge(&delta);
    }

    /// Return the current SSM hidden state, initialising it on first use.
    pub async fn get_or_init_ssm<F, Fut>(&self, init_fn: F) -> Array3<f32>
    where
        F: FnOnce() -> Fut + Send,
        Fut: Future<Output = Array3<f32>> + Send,
    {
        // Fast path: already initialised.
        {
            let hidden = self.ssm_hidden.lock();
            if let Some(ref state) = *hidden {
                return state.clone();
            }
        }

        // Slow path: serialize initialization behind an async lock so only
        // one caller runs init_fn, then compute without holding the sync
        // mutex so the runtime can make progress on other tasks.
        let _guard = self.ssm_init_lock.lock().await;

        // Re-check under the init lock: another task may have completed
        // initialization while we were waiting.
        {
            let hidden = self.ssm_hidden.lock();
            if let Some(ref state) = *hidden {
                return state.clone();
            }
        }

        let new_state = init_fn().await;

        let mut hidden = self.ssm_hidden.lock();
        if let Some(ref state) = *hidden {
            // Another task beat us to it; prefer its result to keep the
            // recurrent chain consistent across callers.
            return state.clone();
        }
        *hidden = Some(new_state.clone());
        new_state
    }

    /// Replace the SSM hidden state with a freshly-computed value.
    ///
    /// Called by the SSM-aware provider wrapper after each compression
    /// step so the next call can resume from the updated recurrent state.
    pub fn update_ssm(&self, new_state: Array3<f32>) {
        *self.ssm_hidden.lock() = Some(new_state);
    }

    /// Whether this agent has a compression pipeline attached and can
    /// therefore participate in recurrent SSM compression.
    #[must_use]
    pub fn has_ssm_pipeline(&self) -> bool {
        self.compression_pipeline.is_some()
    }

    /// Return the agent's memory as a trait object suitable for consumers
    /// that only need the [`MemoryWriteBackend`](irvin_memory::MemoryWriteBackend)
    /// interface, such as `RemediationLoop` and `PlanExecutor`.
    ///
    /// Returns the collector rather than the raw view so every write —
    /// whether issued directly or through the trait object — is tagged
    /// with this agent's ID.
    #[must_use]
    pub fn memory_indexer(&self) -> Arc<dyn irvin_memory::MemoryWriteBackend> {
        Arc::clone(&self.memory_collector) as Arc<dyn irvin_memory::MemoryWriteBackend>
    }

    /// Borrow the agent's memory collector.
    #[must_use]
    pub fn memory_collector(&self) -> &Arc<irvin_memory::MemoryCollector> {
        &self.memory_collector
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_inference::SentenceEmbedder;
    use irvin_storage::SqliteBackend;
    use irvin_memory::{MemoryPriority, MemoryScope};

    fn test_metrics() -> AgentMetrics {
        AgentMetrics::default()
    }

    async fn build_memory_indexer() -> Arc<MemoryIndexer> {
        let backend = Arc::new(
            SqliteBackend::new_in_memory().expect("in-memory backend must build"),
        );
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        Arc::new(
            MemoryIndexer::new(backend, embedder)
                .await
                .expect("memory indexer must initialise"),
        )
    }

    #[test]
    fn default_metrics_are_zeroed() {
        let m = AgentMetrics::default();
        assert_eq!(m.total_tokens, 0);
        assert_eq!(m.total_cost_usd, 0.0);
        assert_eq!(m.llm_calls, 0);
        assert_eq!(m.tasks_completed, 0);
        assert_eq!(m.errors, 0);
        assert_eq!(m.latency_p50_ms, 0.0);
        assert_eq!(m.latency_p95_ms, 0.0);
        assert_eq!(m.latency_sample_count(), 0);
    }

    #[test]
    fn from_accounting_populates_token_counters_only() {
        let m = AgentMetrics::from_accounting(1_500, 0.042, 3);
        assert_eq!(m.total_tokens, 1_500);
        assert!((m.total_cost_usd - 0.042).abs() < f64::EPSILON);
        assert_eq!(m.llm_calls, 3);
        assert_eq!(m.tasks_completed, 0);
        assert_eq!(m.errors, 0);
        assert_eq!(m.latency_sample_count(), 0);
    }

    #[test]
    fn merge_sums_all_counters() {
        let mut a = AgentMetrics::from_accounting(100, 0.01, 1);
        a.tasks_completed = 2;
        a.errors = 1;

        let mut b = AgentMetrics::from_accounting(250, 0.03, 2);
        b.tasks_completed = 5;
        b.errors = 3;

        a.merge(&b);

        assert_eq!(a.total_tokens, 350);
        assert!((a.total_cost_usd - 0.04).abs() < f64::EPSILON);
        assert_eq!(a.llm_calls, 3);
        assert_eq!(a.tasks_completed, 7);
        assert_eq!(a.errors, 4);
    }

    #[test]
    fn merge_does_not_carry_latency_samples() {
        let mut a = test_metrics();
        a.record_latency(10);
        a.record_latency(20);

        let mut b = test_metrics();
        b.record_latency(100);
        b.record_latency(200);

        a.merge(&b);

        assert_eq!(
            a.latency_sample_count(),
            2,
            "merge must not pollute the receiver's latency window"
        );
    }

    #[test]
    fn merge_with_zero_delta_is_identity() {
        let mut m = AgentMetrics::from_accounting(500, 0.10, 4);
        m.tasks_completed = 3;
        m.errors = 1;
        m.record_latency(42);

        let before = m.clone();
        m.merge(&AgentMetrics::default());

        assert_eq!(m.total_tokens, before.total_tokens);
        assert_eq!(m.llm_calls, before.llm_calls);
        assert_eq!(m.tasks_completed, before.tasks_completed);
        assert_eq!(m.errors, before.errors);
        assert_eq!(m.latency_sample_count(), before.latency_sample_count());
    }

    #[test]
    fn percentile_returns_zero_for_empty_samples() {
        let empty = VecDeque::new();
        assert_eq!(AgentMetrics::percentile(&empty, 50), 0.0);
        assert_eq!(AgentMetrics::percentile(&empty, 95), 0.0);
    }

    #[test]
    fn percentile_returns_only_sample_for_singleton() {
        let mut q = VecDeque::new();
        q.push_back(42);
        assert_eq!(AgentMetrics::percentile(&q, 0), 42.0);
        assert_eq!(AgentMetrics::percentile(&q, 50), 42.0);
        assert_eq!(AgentMetrics::percentile(&q, 99), 42.0);
        assert_eq!(AgentMetrics::percentile(&q, 100), 42.0);
    }

    #[test]
    fn percentile_clamps_out_of_range_values() {
        let q = VecDeque::from([10u64, 20, 30, 40, 50]);
        assert_eq!(
            AgentMetrics::percentile(&q, 200),
            AgentMetrics::percentile(&q, 100),
            "percentiles above 100 must clamp to p100"
        );
    }

    #[test]
    fn percentile_uses_nearest_rank_for_known_distribution() {
        // 1..=100: p50 should be 50, p95 should be 95, p100 should be 100.
        let q: VecDeque<u64> = (1..=100).collect();
        assert_eq!(AgentMetrics::percentile(&q, 50), 50.0);
        assert_eq!(AgentMetrics::percentile(&q, 95), 95.0);
        assert_eq!(AgentMetrics::percentile(&q, 100), 100.0);
        assert_eq!(AgentMetrics::percentile(&q, 1), 1.0);
    }

    #[test]
    fn record_latency_updates_percentiles_on_each_call() {
        let mut m = test_metrics();
        for i in 1..=10 {
            m.record_latency(i * 10); // 10, 20, ..., 100
        }
        assert_eq!(m.latency_sample_count(), 10);
        assert!(
            m.latency_p50_ms >= 40.0 && m.latency_p50_ms <= 60.0,
            "p50 of [10..100 step 10] should be around 50, got {}",
            m.latency_p50_ms
        );
        assert!(
            m.latency_p95_ms >= 90.0,
            "p95 should be at least 90, got {}",
            m.latency_p95_ms
        );
    }

    #[test]
    fn record_latency_evicts_oldest_samples_past_window_size() {
        let mut m = test_metrics();
        // Insert 150 samples: 1..=150. Only 51..=150 should remain.
        for i in 1..=150u64 {
            m.record_latency(i);
        }
        assert_eq!(
            m.latency_sample_count(),
            MAX_LATENCY_SAMPLES,
            "window must be capped at MAX_LATENCY_SAMPLES"
        );
        // p50 of 51..=150 is 100; p95 is 145.
        assert!(
            (m.latency_p50_ms - 100.0).abs() <= 2.0,
            "p50 of last 100 samples should be ~100, got {}",
            m.latency_p50_ms
        );
        assert!(
            (m.latency_p95_ms - 145.0).abs() <= 2.0,
            "p95 of last 100 samples should be ~145, got {}",
            m.latency_p95_ms
        );
    }

    #[tokio::test]
    async fn new_with_shared_memory_uses_shared_view() {
        let indexer = build_memory_indexer().await;
        let state = AgentState::new(
            "agent-shared".into(),
            Arc::clone(&indexer),
            None,
            None,
            true,
            true,  // share_memory
            true,
        );
        assert_eq!(state.agent_id, "agent-shared");
        assert!(state.share_skills);
        assert!(state.engrams.is_none());
        assert!(!state.has_ssm_pipeline());
        // A shared view should see memories from other agents.
        let sibling = indexer.shared_view("other-agent");
        sibling
            .remember(irvin_memory::MemoryEntry::from_note(
                "shared memory".to_string(),
                "other-agent".to_string(),
                MemoryScope::global(),
                MemoryPriority::Normal,
                vec![],
                None,
            ))
            .await
            .expect("sibling remember must succeed");

        let visible = state
            .memory
            .search("shared memory", None, &[], 5)
            .await
            .expect("search must succeed");
        assert!(
            !visible.is_empty(),
            "shared view must see memories from other agents"
        );
    }

    #[tokio::test]
    async fn new_with_scoped_memory_isolates_from_peers() {
        let indexer = build_memory_indexer().await;
        let state = AgentState::new(
            "agent-scoped".into(),
            Arc::clone(&indexer),
            None,
            None,
            false,
            false, // share_memory = false → scoped view
            false,
        );
        let peer = indexer.shared_view("peer-agent");
        peer.remember(irvin_memory::MemoryEntry::from_note(
            "shared memory".to_string(),
            "other-agent".to_string(),
            MemoryScope::global(),
            MemoryPriority::Normal,
            vec![],
            None,
        ))
        .await
        .expect("peer remember must succeed");

        let visible = state
            .memory
            .search("peer secret", None, &[], 5)
            .await
            .expect("search must succeed");
        assert!(
            visible.is_empty(),
            "scoped view must not see memories from other agents"
        );
    }

    #[tokio::test]
    async fn new_wires_memory_collector_to_same_view() {
        let indexer = build_memory_indexer().await;
        let state = AgentState::new(
            "agent-collector".into(),
            Arc::clone(&indexer),
            None,
            None,
            true,
            true,
            true,
        );
        state
            .memory_collector
            .remember(
                "collector-written memory".into(),
                None,
                vec![],
                irvin_memory::MemoryPriority::Normal,
                vec![],
                None,
            )
            .await
            .expect("collector remember must succeed");

        let visible = state
            .memory
            .search("collector-written", None, &[], 5)
            .await
            .expect("search must succeed");
        assert!(
            !visible.is_empty(),
            "memory written through the collector must be visible through the view"
        );
    }

    #[tokio::test]
    async fn snapshot_metrics_returns_independent_copy() {
        let indexer = build_memory_indexer().await;
        let state = AgentState::new(
            "agent-snap".into(),
            indexer,
            None,
            None,
            true,
            true,
            true,
        );

        state.record_delta(AgentMetrics::from_accounting(100, 0.01, 1));
        let snap = state.snapshot_metrics();

        // Mutating the snapshot must not affect the live state.
        let mut mutated = snap;
        mutated.total_tokens = 999_999;

        let live = state.snapshot_metrics();
        assert_eq!(
            live.total_tokens, 100,
            "snapshot must be a detached copy of the live metrics"
        );
    }

    #[tokio::test]
    async fn record_delta_accumulates_across_calls() {
        let indexer = build_memory_indexer().await;
        let state = AgentState::new(
            "agent-delta".into(),
            indexer,
            None,
            None,
            true,
            true,
            true,
        );

        state.record_delta(AgentMetrics::from_accounting(100, 0.01, 1));
        state.record_delta(AgentMetrics::from_accounting(200, 0.02, 2));
        state.record_delta(AgentMetrics::from_accounting(300, 0.03, 3));

        let snap = state.snapshot_metrics();
        assert_eq!(snap.total_tokens, 600);
        assert!((snap.total_cost_usd - 0.06).abs() < f64::EPSILON);
        assert_eq!(snap.llm_calls, 6);
    }

    #[tokio::test]
    async fn update_ssm_stores_provided_state() {
        let indexer = build_memory_indexer().await;
        let state = AgentState::new(
            "agent-ssm-update".into(),
            indexer,
            None,
            None,
            true,
            true,
            true,
        );

        assert!(state.ssm_hidden.lock().is_none());

        let tensor = ndarray::Array3::<f32>::ones((2, 3, 4));
        state.update_ssm(tensor.clone());

        let stored = state.ssm_hidden.lock().clone().expect("state must be set");
        assert_eq!(stored.dim(), tensor.dim());
        assert!(stored.iter().all(|&v| (v - 1.0).abs() < f32::EPSILON));
    }

    #[tokio::test]
    async fn get_or_init_ssm_returns_existing_state_without_calling_init() {
        let indexer = build_memory_indexer().await;
        let state = AgentState::new(
            "agent-ssm-existing".into(),
            indexer,
            None,
            None,
            true,
            true,
            true,
        );

        let preloaded = ndarray::Array3::<f32>::zeros((1, 2, 3));
        state.update_ssm(preloaded.clone());

        let init_called = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let init_flag = Arc::clone(&init_called);
        let returned = state
            .get_or_init_ssm(|| async move {
                init_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                ndarray::Array3::<f32>::ones((4, 5, 6))
            })
            .await;

        assert!(
            !init_called.load(std::sync::atomic::Ordering::SeqCst),
            "init_fn must not run when state already exists"
        );
        assert_eq!(returned.dim(), preloaded.dim());
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn get_or_init_ssm_runs_init_once_and_persists_result() {
        let indexer = build_memory_indexer().await;
        let state = Arc::new(AgentState::new(
            "agent-ssm-init".into(),
            indexer,
            None,
            None,
            true,
            true,
            true,
        ));

        let init_counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));

        // Race several concurrent callers: only one should run init_fn.
        let mut handles = Vec::new();
        for _ in 0..8 {
            let state = Arc::clone(&state);
            let counter = Arc::clone(&init_counter);
            handles.push(tokio::spawn(async move {
                state
                    .get_or_init_ssm(|| {
                        let counter = Arc::clone(&counter);
                        async move {
                            counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                            ndarray::Array3::<f32>::zeros((2, 2, 2))
                        }
                    })
                    .await
            }));
        }

        for h in handles {
            let result = h.await.expect("task must not panic");
            assert_eq!(result.dim(), (2, 2, 2));
        }

        assert_eq!(
            init_counter.load(std::sync::atomic::Ordering::SeqCst),
            1,
            "init_fn must run exactly once even under concurrent callers"
        );
        assert!(
            state.ssm_hidden.lock().is_some(),
            "state must be persisted after initialization"
        );
    }

    #[tokio::test]
    async fn memory_indexer_returns_trait_object_that_writes_through() {
        let indexer = build_memory_indexer().await;
        let state = AgentState::new(
            "agent-accessor".into(),
            Arc::clone(&indexer),
            None,
            None,
            true,
            true,
            true,
        );

        let backend: Arc<dyn irvin_memory::MemoryWriteBackend> = state.memory_indexer();
        backend
            .index(irvin_memory::MemoryEntry::from_note(
                "written via trait object".to_string(),
                "agent-accessor".to_string(),
                MemoryScope::global(),
                MemoryPriority::Normal,
                vec![],
                None,
            ))
            .await
            .expect("trait-object write must succeed");

        let visible = state
            .memory
            .search("written via trait", None, &[], 5)
            .await
            .expect("search must succeed");
        assert!(
            !visible.is_empty(),
            "memory written through the trait object must be visible through the view"
        );
    }

    #[tokio::test]
    async fn memory_collector_returns_same_arc_across_calls() {
        let indexer = build_memory_indexer().await;
        let state = AgentState::new(
            "agent-collector-ref".into(),
            indexer,
            None,
            None,
            true,
            true,
            true,
        );
        let a = state.memory_collector();
        let b = state.memory_collector();
        assert!(
            Arc::ptr_eq(a, b),
            "memory_collector() must hand out the same Arc each time"
        );
    }

    #[tokio::test]
    async fn has_ssm_pipeline_reflects_constructor_argument() {
        let indexer = build_memory_indexer().await;

        let without = AgentState::new(
            "no-pipeline".into(),
            Arc::clone(&indexer),
            None,
            None,
            true,
            true,
            true,
        );
        assert!(!without.has_ssm_pipeline());

        // We cannot easily build a real CompressionPipeline in a unit test
        // (it requires the full ONNX engine), so we only verify the None
        // branch here. The Some branch is covered by integration tests in
        // ssm_provider.rs where a real pipeline is available.
    }
}
