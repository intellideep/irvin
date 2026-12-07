//! Multi-agent swarm orchestration.
//!
//! The [`Orchestrator`] coordinates the execution of multiple agents working
//! in parallel on isolated git worktrees. It handles agent assignment,
//! worktree lifecycle, tournament-based refinement, semantic merging, and
//! optional GitHub PR creation.
//!
//! Three execution modes are supported: `Parallel` runs all agents
//! concurrently and merges their outputs at the end, `Tournament` adds
//! cross-family LLM judging and iterative refinement, and `Sequential`
//! runs agents one at a time with incremental merging.

use super::agent::{AgentMessage, SwarmAgent};
use super::context_assigner::ContextAssigner;
use super::persistence::ConflictStore;
use super::semantic_merger::SemanticMerger;
use super::state::AgentState;
use super::tournament::LlmVerdict;
use super::types::{
    AgentId, AgentResult, AgentStatus, FileChange, MergeConflict,
    MergeResult, SwarmConfig, WorkspaceContext,
};
use super::worktree_pool::GitWorktreePool;
use crate::referee::{compute_diff_hash, Referee, RefereeConfig, RefereeVerdict};
use dashmap::DashMap;
use irvin_contracts::BudgetTracker;
use irvin_context::ContextManager;
use irvin_github::{CreatePullRequest, GitHubClient};
use irvin_git::{GitRepo, MergeResult as GitMergeResult};
use irvin_graph::CodeGraph;
use irvin_guardian::interceptor::GuardianInterceptor;
use irvin_lsp::{LspCache, LspPool};
use irvin_memory::{MemoryCollector, MemoryIndexer, MemoryRetriever};
use irvin_planner::planner::Planner;
use irvin_providers::provider_family::ProviderFamily;
use irvin_providers::traits::LLMProvider;
use irvin_sandbox::SandboxExecutor;
use irvin_skills::SkillsClient;
use irvin_storage::SqliteBackend;
use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::broadcast;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, warn};

#[cfg(feature = "engram")]
use irvin_engram::ConsolidationEngine;

/// Events emitted during swarm execution.
///
/// The orchestrator broadcasts these events through a `broadcast` channel so
/// that external consumers (the FFI layer, telemetry, CLI progress bars) can
/// observe the swarm's lifecycle without polling.
#[derive(Debug, Clone)]
pub enum SwarmEvent {
    /// The swarm has been created and agent specs have been assigned.
    Started {
        /// Unique identifier for this swarm run.
        swarm_id: String,
        /// The user-supplied goal the swarm is working toward.
        goal: String,
        /// Number of agents that will execute in parallel.
        max_agents: usize,
    },
    /// An individual agent task has been spawned.
    AgentStarted {
        /// Unique identifier for this swarm run.
        swarm_id: String,
        /// Identifier of the agent that just started.
        agent_id: String,
        /// Human-readable label of the agent's role.
        role: String,
    },
    /// An agent reports intermediate progress during plan execution.
    AgentProgress {
        /// Unique identifier for this swarm run.
        swarm_id: String,
        /// Identifier of the reporting agent.
        agent_id: String,
        /// Progress percentage in the `[0, 100]` range.
        progress: u8,
        /// Human-readable description of what the agent just completed.
        message: String,
    },
    /// An agent finished its plan successfully.
    AgentCompleted {
        /// Unique identifier for this swarm run.
        swarm_id: String,
        /// Identifier of the agent that completed.
        agent_id: String,
        /// Summary of the agent's output (change count, duration, tasks).
        result: String,
    },
    /// An agent finished with an error or was cancelled.
    AgentFailed {
        /// Unique identifier for this swarm run.
        swarm_id: String,
        /// Identifier of the agent that failed.
        agent_id: String,
        /// Error message or cancellation reason.
        error: String,
    },
    /// The semantic merger detected a structural conflict.
    ConflictDetected {
        /// Unique identifier for this swarm run.
        swarm_id: String,
        /// Kind of conflict (orphaned symbol, duplicate definition, etc.).
        conflict_type: String,
        /// Name of the symbol involved in the conflict.
        symbol: String,
        /// File paths affected by the conflict.
        files: Vec<String>,
    },
    /// The swarm finished successfully and its changes were committed.
    Completed {
        /// Unique identifier for this swarm run.
        swarm_id: String,
        /// Full execution report including agent results and merge outcome.
        report: SwarmReport,
    },
    /// The swarm finished with an unrecoverable error.
    Failed {
        /// Unique identifier for this swarm run.
        swarm_id: String,
        /// Error message describing why the swarm failed.
        error: String,
    },
}

/// Summary report of a completed swarm execution.
///
/// Produced by the orchestrator after the merge phase and persisted to
/// SQLite via the `SwarmStore`. Contains enough information for the FFI
/// layer to render a human-readable report and for the tournament judge
/// to identify the winning candidate.
#[derive(Debug, Clone)]
pub struct SwarmReport {
    /// The user-supplied goal the swarm was working toward.
    pub goal: String,
    /// Whether the swarm produced a clean merge that was committed.
    pub success: bool,
    /// Per-agent execution results, one entry per spawned agent.
    pub agent_results: Vec<AgentResult>,
    /// Outcome of the merge phase (clean or with conflicts).
    pub merge_result: MergeResult,
    /// Whether the referee and LSP validation passed after merge.
    pub verification_passed: bool,
    /// Number of auto-fix attempts the healer made across all agents.
    pub fix_attempts: u32,
    /// Wall-clock duration of the entire swarm run in seconds.
    pub total_duration_secs: f64,
    /// Git branch where the merged changes were committed, if any.
    pub committed_branch: Option<String>,
    /// Whether the completed swarm was recorded as a reusable skill.
    pub recorded_as_skill: bool,
    /// Human-readable summary of the swarm outcome.
    pub summary: String,
    /// Agent ID of the tournament winner, when tournament mode was used.
    pub winner: Option<String>,
}

impl SwarmReport {
    /// Convert agent_results to serializable format with change summaries.
    pub fn serialized_agent_results(&self) -> Vec<serde_json::Value> {
        self.agent_results
            .iter()
            .map(|r| {
                let r_with_summaries = r.clone().with_change_summaries();
                serde_json::to_value(&r_with_summaries).unwrap_or_else(|e| {
                    warn!("Failed to serialize AgentResult: {}", e);
                    serde_json::json!({
                        "agent_id": r.agent_id,
                        "role": format!("{:?}", r.role),
                        "status": format!("{:?}", r.status),
                        "error": r.error,
                        "duration_secs": r.duration_secs,
                        "tasks_completed": r.tasks_completed,
                        "files_changed_count": 0,
                        "lines_added_count": 0,
                        "lines_removed_count": 0,
                    })
                })
            })
            .collect()
    }

    /// Return tournament summary as JSON when a winner exists.
    pub fn tournament_summary_as_json(&self) -> Option<serde_json::Value> {
        self.winner.as_ref().map(|winner| {
            serde_json::json!({
                "mode": "tournament",
                "winner": winner,
                "total_candidates": self.agent_results.len(),
            })
        })
    }
}

/// Orchestrates multi-agent swarm execution.
///
/// The orchestrator owns the shared infrastructure (code graph, LSP pool,
/// memory indexer, provider registry) and coordinates the lifecycle of
/// each swarm run: agent assignment, worktree acquisition, parallel
/// execution, tournament refinement, semantic merging, and git commit.
pub struct Orchestrator {
    code_graph: Arc<CodeGraph>,
    workspace_path: PathBuf,
    context_manager: Arc<ContextManager>,
    skills_client: Arc<SkillsClient>,
    _memory_retriever: Option<Arc<MemoryRetriever>>,
    llm_provider: Option<Arc<dyn LLMProvider>>,
    guardian_enforcer: Option<Arc<GuardianInterceptor>>,
    lsp_pool: Option<Arc<LspPool>>,
    lsp_cache: Option<Arc<LspCache>>,
    sandbox_executor: Option<Arc<SandboxExecutor>>,
    memory_indexer: Option<Arc<MemoryIndexer>>,
    memory_collector: Option<Arc<MemoryCollector>>,
    embedder: Option<Arc<irvin_inference::SentenceEmbedder>>,
    config: SwarmConfig,
    _conflict_store: Option<Arc<ConflictStore>>,
    event_senders: DashMap<String, broadcast::Sender<SwarmEvent>>,
    license_gate: Option<Arc<irvin_core::license_gate::LicenseGate>>,
    backend: Arc<SqliteBackend>,
    cancellation_tokens: DashMap<String, CancellationToken>,
    worktree_base: PathBuf,
    provider_registry: Arc<irvin_providers::MultiProviderRegistry>,
    judge: Option<Arc<crate::tournament::Judge>>,
    active_specs: DashMap<String, super::types::SwarmAgentSpec>,
    referee: Option<Arc<tokio::sync::Mutex<Referee>>>,
    agent_worktrees: DashMap<AgentId, crate::worktree_pool::WorktreeId>,
    agent_states: DashMap<AgentId, Arc<AgentState>>,
    compression_pipeline: Option<Arc<irvin_pipeline::CompressionPipeline>>,
    /// Healer subsystem default for the verification command, propagated
    /// from the engine configuration. `None` keeps per-worktree detection.
    healer_verify_command_default: Option<String>,
    #[cfg(feature = "engram")]
    consolidation_engine: Option<Arc<ConsolidationEngine>>,
    budget_tracker: Option<Arc<dyn BudgetTracker>>,
}

impl std::fmt::Debug for Orchestrator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Orchestrator")
            .field("workspace_path", &self.workspace_path)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

/// Strategy for generating agent specifications.
enum SpecStrategy<'a> {
    AutoAssign { goal: &'a str },
    ExplicitDeclarations {
        goal: &'a str,
        declarations: Vec<crate::context_assigner::AgentDeclaration>,
    },
}

impl Orchestrator {
    /// Build an orchestrator from the full set of shared subsystems.
    ///
    /// Every subsystem is optional except for the code graph, workspace
    /// path, and SQLite backend. Missing subsystems degrade gracefully:
    /// the orchestrator skips tournament judging when no LLM provider is
    /// configured, skips guardian enforcement when no interceptor is
    /// present, and so on.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        code_graph: Arc<CodeGraph>,
        workspace_path: PathBuf,
        context_manager: Arc<ContextManager>,
        skills_client: Arc<SkillsClient>,
        memory_retriever: Option<Arc<MemoryRetriever>>,
        llm_provider: Option<Arc<dyn LLMProvider>>,
        guardian_enforcer: Option<Arc<GuardianInterceptor>>,
        lsp_pool: Option<Arc<LspPool>>,
        lsp_cache: Option<Arc<LspCache>>,
        sandbox_executor: Option<Arc<SandboxExecutor>>,
        memory_indexer: Option<Arc<MemoryIndexer>>,
        memory_collector: Option<Arc<MemoryCollector>>,
        embedder: Option<Arc<irvin_inference::SentenceEmbedder>>,
        config: SwarmConfig,
        conflict_store: Option<Arc<ConflictStore>>,
        backend: Arc<SqliteBackend>,
        provider_registry: Arc<irvin_providers::MultiProviderRegistry>,
        judge: Option<Arc<crate::tournament::Judge>>,
        compression_pipeline: Option<Arc<irvin_pipeline::CompressionPipeline>>,
        healer_verify_command_default: Option<String>,
        #[cfg(feature = "engram")] consolidation_engine: Option<Arc<ConsolidationEngine>>,
        budget_tracker: Option<Arc<dyn BudgetTracker>>,
    ) -> Self {
        let worktree_base = workspace_path.join(".irvin").join("swarm-worktrees");

        Self {
            code_graph,
            workspace_path,
            context_manager,
            skills_client,
            _memory_retriever: memory_retriever,
            llm_provider,
            guardian_enforcer,
            lsp_pool,
            lsp_cache,
            sandbox_executor,
            memory_indexer,
            memory_collector,
            embedder,
            config,
            _conflict_store: conflict_store,
            event_senders: DashMap::new(),
            license_gate: None,
            backend,
            cancellation_tokens: DashMap::new(),
            worktree_base,
            provider_registry,
            judge,
            active_specs: DashMap::new(),
            referee: Some(Arc::new(tokio::sync::Mutex::new(Referee::new(
                RefereeConfig::default(),
            )))),
            agent_worktrees: DashMap::new(),
            agent_states: DashMap::new(),
            compression_pipeline,
            healer_verify_command_default,
            #[cfg(feature = "engram")]
            consolidation_engine,
            budget_tracker,
        }
    }

    /// Attach a license gate so the orchestrator can enforce feature
    /// gating before spawning agents.
    pub fn with_license_gate(
        mut self,
        gate: Arc<irvin_core::license_gate::LicenseGate>,
    ) -> Self {
        self.license_gate = Some(gate);
        self
    }

    /// Subscribe to the event stream of an already-running swarm.
    pub fn subscribe_to_swarm(&self, swarm_id: &str) -> Option<broadcast::Receiver<SwarmEvent>> {
        self.event_senders.get(swarm_id).map(|tx| tx.subscribe())
    }

    /// Build a `SwarmStore` backed by the orchestrator's SQLite backend.
    pub fn swarm_store(&self) -> super::persistence::SwarmStore {
        super::persistence::SwarmStore::new(Arc::clone(&self.backend))
            .expect("SwarmStore initialization from SqliteBackend")
    }

    /// Register a cancellation token for a swarm so it can be aborted
    pub fn register_cancellation_token(&self, swarm_id: &str, token: CancellationToken) {
        self.cancellation_tokens.insert(swarm_id.to_string(), token);
    }

    fn remove_cancellation_token(&self, swarm_id: &str) {
        self.cancellation_tokens.remove(swarm_id);
    }

    /// Borrow the orchestrator's swarm configuration.
    ///
    /// Returns a reference to the active `SwarmConfig` that controls
    /// agent limits, timeouts, and tournament parameters.
    pub fn config(&self) -> &super::types::SwarmConfig {
        &self.config
    }

    /// Run a swarm to completion using auto-assigned agent specs.
    ///
    /// This is the simplest entry point: the orchestrator extracts
    /// keywords from the goal, partitions them into agent specs via
    /// the context assigner, and runs the full lifecycle including
    /// tournament judging and semantic merging. A fresh swarm ID is
    /// generated internally.
    pub async fn orchestrate(
        self: &Arc<Self>,
        goal: &str,
    ) -> Result<SwarmReport, irvin_core::IrvinError> {
        let swarm_id = format!("swarm_{}", uuid::Uuid::new_v4());
        self.orchestrate_with_events(&swarm_id, goal, None, CancellationToken::new(), None)
            .await
    }

    /// Run a swarm with an explicit cap on the number of concurrent agents.
    ///
    /// Similar to [`orchestrate`](Self::orchestrate) but allows overriding
    /// the maximum agent count from the configuration. Useful when the
    /// caller wants to limit resource consumption for a specific run.
    pub async fn orchestrate_with_max_agents(
        self: &Arc<Self>,
        goal: &str,
        max_agents: usize,
    ) -> Result<SwarmReport, irvin_core::IrvinError> {
        let swarm_id = format!("swarm_{}", uuid::Uuid::new_v4());
        self.orchestrate_with_events(
            &swarm_id,
            goal,
            None,
            CancellationToken::new(),
            Some(max_agents),
        )
        .await
    }

    /// Spawn a swarm as a background Tokio task and return its ID
    /// together with a broadcast receiver for live events.
    ///
    /// The returned receiver can be consumed by a progress bar, CLI
    /// output, or forwarded to the FFI layer. The swarm runs to
    /// completion independently of the caller. Events are emitted
    /// for agent lifecycle, progress updates, conflicts, and final
    /// completion or failure.
    pub fn spawn_orchestrate(
        self: &Arc<Self>,
        goal: &str,
        max_agents: Option<usize>,
    ) -> (String, broadcast::Receiver<SwarmEvent>) {
        let swarm_id = format!("swarm_{}", uuid::Uuid::new_v4());
        let (tx, rx) = broadcast::channel(256);
        let orchestrator = Arc::clone(self);
        let goal_owned = goal.to_string();
        let cancel_token = CancellationToken::new();
        let swarm_id_clone = swarm_id.clone();

        orchestrator
            .event_senders
            .insert(swarm_id_clone.clone(), tx.clone());
        self.register_cancellation_token(&swarm_id, cancel_token.clone());

        tokio::spawn(async move {
            let effective_max = max_agents
                .unwrap_or_else(|| orchestrator.config.effective_max_agents());
            let result = orchestrator
                .orchestrate_with_events(
                    &swarm_id_clone,
                    &goal_owned,
                    Some(tx),
                    cancel_token,
                    Some(effective_max),
                )
                .await;
            if let Err(e) = result {
                error!(
                    swarm_id = %swarm_id_clone,
                    error = %e,
                    "Background swarm orchestration failed"
                );
            }
            orchestrator.event_senders.remove(&swarm_id_clone);
        });

        (swarm_id, rx)
    }

    /// Spawn a swarm with explicit agent declarations as a background
    /// Tokio task.
    ///
    /// Used by the FFI layer when the caller supplies per-agent
    /// provider configuration rather than relying on auto-assignment.
    /// Supports all three execution modes (parallel, tournament,
    /// sequential) and allows overriding the judge provider, the
    /// number of refinement rounds, and the top-k selection.
    pub fn spawn_orchestrate_with_agents(
        self: &Arc<Self>,
        goal: &str,
        declarations: Vec<crate::context_assigner::AgentDeclaration>,
        judge_provider_id: Option<String>,
        max_rounds: Option<usize>,
        use_llm_judge: Option<bool>,
        top_k_for_refinement: Option<usize>,
        mode: crate::SwarmMode,
    ) -> (String, broadcast::Receiver<SwarmEvent>) {
        let swarm_id = format!("swarm_{}", uuid::Uuid::new_v4());
        let (tx, rx) = broadcast::channel(256);
        let orchestrator = Arc::clone(self);
        let goal_owned = goal.to_string();
        let cancel_token = CancellationToken::new();
        let swarm_id_clone = swarm_id.clone();

        orchestrator
            .event_senders
            .insert(swarm_id_clone.clone(), tx.clone());
        self.register_cancellation_token(&swarm_id, cancel_token.clone());

        tokio::spawn(async move {
            let result = orchestrator
                .orchestrate_with_agents(
                    &swarm_id_clone,
                    &goal_owned,
                    declarations,
                    judge_provider_id,
                    max_rounds,
                    use_llm_judge,
                    top_k_for_refinement,
                    mode,
                    Some(tx),
                    cancel_token,
                )
                .await;
            if let Err(e) = result {
                error!(
                    swarm_id = %swarm_id_clone,
                    error = %e,
                    "Background swarm orchestration with agents failed"
                );
            }
            orchestrator.event_senders.remove(&swarm_id_clone);
        });

        (swarm_id, rx)
    }

    /// Run a swarm with full control over the event channel, cancellation
    /// token, and agent count.
    ///
    /// This is the internal entry point that both [`orchestrate`](Self::orchestrate)
    /// and [`spawn_orchestrate`](Self::spawn_orchestrate) delegate to.
    /// It handles the complete lifecycle: license gate check, spec
    /// generation, worktree pool creation, parallel agent execution,
    /// tournament judging, semantic merging, git commit, and cleanup.
    pub async fn orchestrate_with_events(
        self: &Arc<Self>,
        swarm_id: &str,
        goal: &str,
        event_sender: Option<broadcast::Sender<SwarmEvent>>,
        cancel_token: CancellationToken,
        max_agents_override: Option<usize>,
    ) -> Result<SwarmReport, irvin_core::IrvinError> {
        self.run_swarm(
            swarm_id,
            SpecStrategy::AutoAssign { goal },
            event_sender,
            cancel_token,
            max_agents_override,
            None,
            None,
            None,
            None,
            crate::SwarmMode::Parallel,
        )
        .await
    }

    /// Run a swarm with explicit agent declarations and optional tournament
    /// configuration.
    ///
    /// Supports all three execution modes (parallel, tournament,
    /// sequential) and allows overriding the judge provider, the
    /// number of refinement rounds, and the top-k selection. This
    /// method is called by [`spawn_orchestrate_with_agents`](Self::spawn_orchestrate_with_agents)
    /// and is also available for direct use when the caller wants
    /// to await the result synchronously.
    #[allow(clippy::too_many_arguments)]
    pub async fn orchestrate_with_agents(
        self: &Arc<Self>,
        swarm_id: &str,
        goal: &str,
        declarations: Vec<crate::context_assigner::AgentDeclaration>,
        judge_provider_id: Option<String>,
        max_rounds: Option<usize>,
        use_llm_judge: Option<bool>,
        top_k_for_refinement: Option<usize>,
        mode: crate::SwarmMode,
        event_sender: Option<broadcast::Sender<SwarmEvent>>,
        cancel_token: CancellationToken,
    ) -> Result<SwarmReport, irvin_core::IrvinError> {
        self.run_swarm(
            swarm_id,
            SpecStrategy::ExplicitDeclarations {
                goal,
                declarations,
            },
            event_sender,
            cancel_token,
            None,
            judge_provider_id,
            max_rounds,
            use_llm_judge,
            top_k_for_refinement,
            mode,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_swarm(
        self: &Arc<Self>,
        swarm_id: &str,
        spec_strategy: SpecStrategy<'_>,
        event_sender: Option<broadcast::Sender<SwarmEvent>>,
        cancel_token: CancellationToken,
        max_agents_override: Option<usize>,
        judge_provider_id: Option<String>,
        max_rounds: Option<usize>,
        use_llm_judge: Option<bool>,
        top_k_for_refinement: Option<usize>,
        mode: crate::SwarmMode,
    ) -> Result<SwarmReport, irvin_core::IrvinError> {
        if let Some(ref gate) = self.license_gate {
            gate.check_feature(irvin_core::license_gate::Feature::Swarm)
                .map_err(|e| {
                    irvin_core::IrvinError::validation(format!("Swarm feature blocked: {}", e))
                })?;
        }

        let start = Instant::now();
        let goal = match &spec_strategy {
            SpecStrategy::AutoAssign { goal } => *goal,
            SpecStrategy::ExplicitDeclarations { goal, .. } => *goal,
        };

        info!(swarm_id = %swarm_id, goal = %goal, "Swarm orchestration started");

        let store = self.swarm_store();
        self.persist_initial_record(&store, swarm_id, goal, max_agents_override, &spec_strategy)
            .await;

        if cancel_token.is_cancelled() {
            let _ = store.update_swarm_status(swarm_id, "cancelled", None).await;
            self.remove_cancellation_token(swarm_id);
            return Err(irvin_core::IrvinError::validation(
                "Swarm cancelled before start",
            ));
        }

        let specs = self
            .generate_specs(&spec_strategy, max_agents_override)
            .await?;

        if specs.is_empty() {
            return Err(irvin_core::IrvinError::validation(
                "No agent specs generated",
            ));
        }

        // Propagate the healer subsystem defaults into specs that do not
        // carry an explicit verify command. The built-in default is Rust
        // oriented, so it is only injected when the user overrode it;
        // otherwise agents fall through to per-worktree detection.
        let builtin_default = irvin_config::HealerSubsystemConfig::default().verify_command;
        let subsystem_verify = self
            .healer_verify_command_default
            .clone()
            .filter(|c| !c.trim().is_empty() && c.trim() != builtin_default.as_str());
        let specs: Vec<super::types::SwarmAgentSpec> = specs
            .into_iter()
            .map(|mut s| {
                if s.verify_command.is_none() {
                    s.verify_command = subsystem_verify.clone();
                }
                // Carry the raw subsystem default so per-agent resolution
                // can prefer it over worktree detection when the user set it.
                if s.healer_verify_command_default.is_none() {
                    s.healer_verify_command_default =
                        self.healer_verify_command_default.clone();
                }
                s
            })
            .collect();

        for spec in &specs {
            self.active_specs.insert(spec.id.clone(), spec.clone());
        }

        let agent_count = specs.len();
        self.emit_event(
            &event_sender,
            SwarmEvent::Started {
                swarm_id: swarm_id.to_string(),
                goal: goal.to_string(),
                max_agents: agent_count,
            },
        )
        .await;

        let top_k = top_k_for_refinement
            .or_else(|| Some(self.config.judge_config.top_k_for_refinement))
            .unwrap_or(2);
        let effective_max = max_agents_override.unwrap_or(agent_count) + top_k;
        let worktree_pool = Arc::new(
            GitWorktreePool::new(
                self.workspace_path.clone(),
                self.worktree_base.clone(),
                effective_max,
            )
            .map_err(|e| {
                irvin_core::IrvinError::internal(format!("Could not create worktree pool: {}", e))
            })?,
        );

        let repo = GitRepo::open(&self.workspace_path).map_err(|e| {
            irvin_core::IrvinError::storage(format!("Failed to open repo: {}", e))
        })?;
        let original_branch = repo
            .current_branch()
            .unwrap_or_else(|_| "main".to_string());
        let swarm_branch = format!("irvin/swarm/{}", &swarm_id[..swarm_id.len().min(12)]);
        repo.create_and_switch_branch(&swarm_branch)
            .map_err(|e| {
                irvin_core::IrvinError::internal(format!(
                    "Failed to create swarm branch: {}",
                    e
                ))
            })?;

        let shared_ctx = WorkspaceContext::new();
        let shutdown_token = CancellationToken::new();

        let report = if mode == crate::SwarmMode::Sequential {
            self.run_sequential(
                swarm_id,
                goal,
                specs,
                &event_sender,
                &shutdown_token,
                Arc::clone(&worktree_pool),
                Arc::clone(&shared_ctx),
                &original_branch,
                &swarm_branch,
                start,
            )
            .await?
        } else {
            self.run_parallel_or_tournament(
                swarm_id,
                goal,
                specs,
                &event_sender,
                &shutdown_token,
                Arc::clone(&worktree_pool),
                Arc::clone(&shared_ctx),
                &original_branch,
                &swarm_branch,
                start,
                judge_provider_id,
                max_rounds,
                use_llm_judge,
                top_k_for_refinement,
                mode,
            )
            .await?
        };

        self.persist_final_status(&store, swarm_id, &report).await;
        self.remove_cancellation_token(swarm_id);
        self.release_all_worktrees(&agent_results_from_report(&report), &worktree_pool);
        self.cleanup_empty_worktree_base();

        info!(
            swarm_id = %swarm_id,
            success = report.success,
            duration_secs = report.total_duration_secs,
            "Swarm orchestration finished"
        );

        #[cfg(feature = "engram")]
        if report.success {
            self.run_post_swarm_consolidation(&report.agent_results).await;
        }

        Ok(report)
    }

    async fn persist_initial_record(
        &self,
        store: &super::persistence::SwarmStore,
        swarm_id: &str,
        goal: &str,
        max_agents_override: Option<usize>,
        spec_strategy: &SpecStrategy<'_>,
    ) {
        let max_agents = match spec_strategy {
            SpecStrategy::AutoAssign { .. } => max_agents_override
                .unwrap_or_else(|| self.config.effective_max_agents()),
            SpecStrategy::ExplicitDeclarations { declarations, .. } => declarations.len(),
        };
        let record = super::persistence::SwarmRecord {
            swarm_id: swarm_id.to_string(),
            goal: goal.to_string(),
            status: "running".to_string(),
            max_agents,
            created_at: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            completed_at: None,
            report_json: None,
        };
        if let Err(e) = store.save_swarm(&record).await {
            warn!(swarm_id = %swarm_id, error = %e, "Failed to persist initial swarm record");
        }
    }

    async fn generate_specs(
        &self,
        spec_strategy: &SpecStrategy<'_>,
        max_agents_override: Option<usize>,
    ) -> Result<Vec<super::types::SwarmAgentSpec>, irvin_core::IrvinError> {
        let planner = Arc::new(Planner::new(
            Arc::clone(&self.code_graph),
            Some(self.skills_client.synthesizer()),
        ));

        let mut temp_config = self.config.clone();
        if let Some(max) = max_agents_override {
            temp_config.max_agents = max;
        }

        let assigner =
            ContextAssigner::new(Arc::clone(&self.code_graph), planner, temp_config);

        match spec_strategy {
            SpecStrategy::AutoAssign { goal } => {
                let specs = match assigner.assign(goal).await {
                    Ok(s) if !s.is_empty() => s,
                    Ok(_) => {
                        warn!("No agent specs generated, falling back to single agent");
                        self.fallback_single_agent_spec(goal).await?
                    }
                    Err(e) => {
                        error!(error = %e, "Agent assignment failed");
                        return Err(irvin_core::IrvinError::internal(format!(
                            "Agent assignment failed: {}",
                            e
                        )));
                    }
                };
                Ok(specs)
            }
            SpecStrategy::ExplicitDeclarations { goal, declarations } => {
                assigner
                    .assign_from_declarations(goal, declarations.clone())
                    .await
                    .map_err(|e| {
                        irvin_core::IrvinError::internal(format!(
                            "Agent assignment from declarations failed: {}",
                            e
                        ))
                    })
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_parallel_or_tournament(
        self: &Arc<Self>,
        swarm_id: &str,
        goal: &str,
        specs: Vec<super::types::SwarmAgentSpec>,
        event_sender: &Option<broadcast::Sender<SwarmEvent>>,
        shutdown_token: &CancellationToken,
        worktree_pool: Arc<GitWorktreePool>,
        shared_ctx: Arc<WorkspaceContext>,
        original_branch: &str,
        swarm_branch: &str,
        start: Instant,
        judge_provider_id: Option<String>,
        max_rounds: Option<usize>,
        use_llm_judge: Option<bool>,
        top_k_for_refinement: Option<usize>,
        mode: crate::SwarmMode,
    ) -> Result<SwarmReport, irvin_core::IrvinError> {
        let agent_results = self
            .execute_swarm_agents(
                specs.clone(),
                goal,
                swarm_id,
                event_sender,
                shutdown_token,
                Arc::clone(&worktree_pool),
                Arc::clone(&shared_ctx),
            )
            .await?;

        let success_count = agent_results
            .iter()
            .filter(|r| r.status == AgentStatus::Success)
            .count();

        info!(
            swarm_id = %swarm_id,
            success = success_count,
            failed = agent_results.len() - success_count,
            "Agent execution finished"
        );

        if success_count == 0 {
            self.release_all_worktrees(&agent_results, &worktree_pool);
            let report = self.build_failure_report(
                goal,
                agent_results,
                start,
                "All agents failed; swarm aborted.".to_string(),
            );
            self.rollback_branch(original_branch).await;
            self.emit_event(
                event_sender,
                SwarmEvent::Failed {
                    swarm_id: swarm_id.to_string(),
                    error: "All agents failed".to_string(),
                },
            )
            .await;
            return Ok(report);
        }

        let candidates = self.collect_candidates(&agent_results);

        let tournament_report = if mode == crate::SwarmMode::Tournament {
            self.run_tournament(
                swarm_id,
                goal,
                candidates,
                &specs,
                judge_provider_id,
                max_rounds,
                use_llm_judge,
                top_k_for_refinement,
                Arc::clone(&worktree_pool),
                Arc::clone(&shared_ctx),
                shutdown_token.clone(),
            )
            .await
        } else {
            None
        };

        let changes_to_merge: Vec<FileChange> = match &tournament_report {
            Some(r) => r.winning_changes.clone(),
            None => agent_results.iter().flat_map(|r| r.changes.clone()).collect(),
        };

        if changes_to_merge.is_empty() {
            info!(swarm_id = %swarm_id, "No file changes produced by agents");
            self.rollback_branch(original_branch).await;
            let report = SwarmReport {
                goal: goal.to_string(),
                success: true,
                agent_results: agent_results.clone(),
                merge_result: MergeResult::clean(Vec::new()),
                verification_passed: true,
                fix_attempts: 0,
                total_duration_secs: start.elapsed().as_secs_f64(),
                committed_branch: None,
                recorded_as_skill: false,
                summary: "Agents completed but produced no file changes.".to_string(),
                winner: None,
            };
            self.emit_event(
                event_sender,
                SwarmEvent::Completed {
                    swarm_id: swarm_id.to_string(),
                    report: report.clone(),
                },
            )
            .await;
            return Ok(report);
        }

        let (merge_result, committed_branch) = self
            .merge_and_commit(
                changes_to_merge,
                &agent_results,
                swarm_id,
                original_branch,
                swarm_branch,
                event_sender,
                shared_ctx.clone(),
                tournament_report.as_ref().and_then(|r| r.winner_verdict.as_ref()),
            )
            .await?;

        if let Some(ref branch) = committed_branch {
            if let Err(e) = self
                .try_create_github_pr(swarm_id, goal, branch, original_branch)
                .await
            {
                warn!(swarm_id = %swarm_id, error = %e, "Failed to create GitHub PR (non-fatal)");
            }
        }

        let success = merge_result.clean && committed_branch.is_some();
        let total_duration = start.elapsed().as_secs_f64();

        let summary = if success {
            format!(
                "Swarm completed: {} agents, {} files merged, committed to '{}'.",
                specs.len(),
                merge_result.merged_changes.len(),
                committed_branch.as_deref().unwrap_or("unknown"),
            )
        } else {
            format!(
                "Swarm failed: {} text conflicts, {} semantic conflicts detected.",
                merge_result.conflicts.len(),
                merge_result.conflicts.len(),
            )
        };

        let report = SwarmReport {
            goal: goal.to_string(),
            success,
            agent_results: agent_results.clone(),
            merge_result,
            verification_passed: success,
            fix_attempts: 0,
            total_duration_secs: total_duration,
            committed_branch,
            recorded_as_skill: false,
            summary: summary.clone(),
            winner: tournament_report
                .as_ref()
                .map(|r| r.winner_agent_id.clone()),
        };

        if success {
            self.emit_event(
                event_sender,
                SwarmEvent::Completed {
                    swarm_id: swarm_id.to_string(),
                    report: report.clone(),
                },
            )
            .await;
        } else {
            self.emit_event(
                event_sender,
                SwarmEvent::Failed {
                    swarm_id: swarm_id.to_string(),
                    error: summary,
                },
            )
            .await;
        }

        Ok(report)
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_sequential(
        self: &Arc<Self>,
        swarm_id: &str,
        goal: &str,
        specs: Vec<super::types::SwarmAgentSpec>,
        event_sender: &Option<broadcast::Sender<SwarmEvent>>,
        shutdown_token: &CancellationToken,
        worktree_pool: Arc<GitWorktreePool>,
        shared_ctx: Arc<WorkspaceContext>,
        original_branch: &str,
        swarm_branch: &str,
        start: Instant,
    ) -> Result<SwarmReport, irvin_core::IrvinError> {
        info!(swarm_id = %swarm_id, "Sequential mode: agents run one at a time, merged after each");
        let mut accumulated: Vec<AgentResult> = Vec::with_capacity(specs.len());

        for spec in specs.clone() {
            let single = vec![spec];
            let mut results = self
                .execute_swarm_agents(
                    single,
                    goal,
                    swarm_id,
                    event_sender,
                    shutdown_token,
                    Arc::clone(&worktree_pool),
                    Arc::clone(&shared_ctx),
                )
                .await?;

            if let Some(result) = results.pop() {
                if result.status == AgentStatus::Success {
                    if let Some(branch) = &result.worktree_branch {
                        let repo = GitRepo::open(&self.workspace_path).map_err(|e| {
                            irvin_core::IrvinError::storage(format!(
                                "Sequential merge: open repo failed: {}",
                                e
                            ))
                        })?;
                        match repo.merge_branch(branch) {
                            Ok(GitMergeResult::Success) | Ok(GitMergeResult::UpToDate) => {
                                debug!(agent = %result.agent_id, "Sequential agent merged");
                            }
                            Ok(GitMergeResult::Conflicts(files)) => {
                                warn!(
                                    agent = %result.agent_id,
                                    files = ?files,
                                    "Sequential merge conflict; aborting sequence"
                                );
                                for r in accumulated.iter().chain(std::iter::once(&result)) {
                                    if let Some(wt) = &r.worktree_id {
                                        let _ = worktree_pool.release(wt);
                                    }
                                }
                                self.rollback_branch(original_branch).await;
                                return Ok(SwarmReport {
                                    goal: goal.to_string(),
                                    success: false,
                                    agent_results: accumulated,
                                    merge_result: MergeResult::clean(Vec::new()),
                                    verification_passed: false,
                                    fix_attempts: 0,
                                    total_duration_secs: start.elapsed().as_secs_f64(),
                                    committed_branch: None,
                                    recorded_as_skill: false,
                                    summary: format!(
                                        "Sequential merge conflict: {:?}",
                                        files
                                    ),
                                    winner: None,
                                });
                            }
                            Err(e) => {
                                warn!(
                                    agent = %result.agent_id,
                                    error = %e,
                                    "Sequential merge failed"
                                );
                            }
                        }
                    }
                    if let Some(wt) = &result.worktree_id {
                        let _ = worktree_pool.release(wt);
                    }
                }
                accumulated.push(result);
            }
        }

        let summary = format!(
            "Sequential swarm completed: {} agents, merged incrementally",
            accumulated.len()
        );
        let report = SwarmReport {
            goal: goal.to_string(),
            success: accumulated.iter().all(|r| r.status == AgentStatus::Success),
            agent_results: accumulated.clone(),
            merge_result: MergeResult::clean(Vec::new()),
            verification_passed: true,
            fix_attempts: 0,
            total_duration_secs: start.elapsed().as_secs_f64(),
            committed_branch: Some(swarm_branch.to_string()),
            recorded_as_skill: false,
            summary: summary.clone(),
            winner: None,
        };

        self.emit_event(
            event_sender,
            SwarmEvent::Completed {
                swarm_id: swarm_id.to_string(),
                report: report.clone(),
            },
        )
        .await;

        Ok(report)
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_tournament(
        self: &Arc<Self>,
        swarm_id: &str,
        goal: &str,
        candidates: Vec<crate::tournament::Candidate>,
        specs: &[super::types::SwarmAgentSpec],
        judge_provider_id: Option<String>,
        max_rounds: Option<usize>,
        use_llm_judge: Option<bool>,
        top_k_for_refinement: Option<usize>,
        worktree_pool: Arc<GitWorktreePool>,
        shared_ctx: Arc<WorkspaceContext>,
        shutdown_token: CancellationToken,
    ) -> Option<crate::tournament::TournamentReport> {
        let mut judge_config = crate::tournament::JudgeConfig::default();
        if let Some(mr) = max_rounds {
            judge_config.max_rounds = mr;
        }
        if let Some(ullm) = use_llm_judge {
            judge_config.use_llm_judge = ullm;
        }
        if let Some(tk) = top_k_for_refinement {
            judge_config.top_k_for_refinement = tk;
        }

        let effective_judge_provider_id = judge_provider_id.or_else(|| {
            let agent_families: HashSet<ProviderFamily> = specs
                .iter()
                .filter_map(|s| s.provider_id.as_deref())
                .map(ProviderFamily::from_provider_id)
                .collect();

            if agent_families.len() >= 2 {
                self.provider_registry
                    .list_providers()
                    .into_iter()
                    .find(|id| {
                        !agent_families.contains(&ProviderFamily::from_provider_id(id))
                    })
            } else {
                None
            }
        });

        let judge = if let Some(ref provider_id) = effective_judge_provider_id {
            if let Some(provider) = self.provider_registry.get_provider(provider_id) {
                Some(Arc::new(crate::tournament::Judge::new(
                    judge_config,
                    Some(provider),
                    self.guardian_enforcer.clone(),
                )))
            } else {
                warn!(
                    provider = %provider_id,
                    "Requested judge provider not found, using default"
                );
                self.judge.clone()
            }
        } else {
            self.judge.clone()
        };

        let judge = judge?;

        let orchestrator_arc = Arc::clone(self);
        let goal_owned = goal.to_string();
        let wp = Arc::clone(&worktree_pool);
        let sc = Arc::clone(&shared_ctx);
        let st = shutdown_token.clone();

        Some(
            judge
                .run_tournament(candidates, move |cand, directive| {
                    let orchestrator_arc = Arc::clone(&orchestrator_arc);
                    let goal = goal_owned.clone();
                    let wp = Arc::clone(&wp);
                    let sc = Arc::clone(&sc);
                    let st = st.clone();
                    async move {
                        orchestrator_arc
                            .refine_with_directive(
                                cand, directive, &goal, wp, sc, st, swarm_id,
                            )
                            .await
                    }
                })
                .await,
        )
    }

    async fn execute_swarm_agents(
        &self,
        specs: Vec<super::types::SwarmAgentSpec>,
        goal: &str,
        swarm_id: &str,
        event_sender: &Option<broadcast::Sender<SwarmEvent>>,
        shutdown_token: &CancellationToken,
        worktree_pool: Arc<GitWorktreePool>,
        shared_ctx: Arc<WorkspaceContext>,
    ) -> Result<Vec<AgentResult>, irvin_core::IrvinError> {
        let mut receivers: Vec<mpsc::Receiver<AgentMessage>> =
            Vec::with_capacity(specs.len());

        for spec in specs {
            if let Some(ref tracker) = self.budget_tracker {
                if let Err(reason) = tracker.check() {
                    warn!(
                        swarm_id = %swarm_id,
                        reason = %reason,
                        "Swarm cancelled: session budget exceeded"
                    );
                    shutdown_token.cancel();
                    break;
                }
            }

            self.emit_event(
                event_sender,
                SwarmEvent::AgentStarted {
                    swarm_id: swarm_id.to_string(),
                    agent_id: spec.id.clone(),
                    role: spec.role.label().to_string(),
                },
            )
            .await;

            let agent_provider = self.build_agent_provider(&spec);

            if agent_provider.is_none() {
                    let provider_id = spec.provider_id.as_deref().unwrap_or("unspecified");
                    error!(
                        agent = %spec.id,
                        provider = %provider_id,
                        "Agent skipped: provider not available. \
                         Check that the provider is registered and has valid credentials."
                    );

                    self.emit_event(
                        event_sender,
                        SwarmEvent::AgentFailed {
                            swarm_id: swarm_id.to_string(),
                            agent_id: spec.id.clone(),
                            error: format!(
                                "Provider '{}' not available for this agent",
                                provider_id
                            ),
                        },
                    )
                    .await;

                    continue;
                }

            // Select skills client based on share_skills flag
            let agent_skills_client = if spec.share_skills {
                Arc::clone(&self.skills_client)
            } else {
                Arc::new(SkillsClient::no_op())
            };

            let agent_state = self
                .agent_states
                .entry(spec.id.clone())
                .or_insert_with(|| {
                    Arc::new(AgentState::new(
                        spec.id.clone(),
                        self.memory_indexer
                            .clone()
                            .expect("memory_indexer must be Some before execute_swarm_agents"),
                        None,
                        self.compression_pipeline.clone(),
                        spec.share_skills,
                        spec.share_memory,
                        spec.share_engrams,
                    ))
                })
                .clone();

            let mut agent = SwarmAgent::new(
                spec,
                Arc::clone(&self.code_graph),
                Arc::clone(&self.context_manager),
                agent_skills_client,
                shared_ctx.clone(),
                Arc::clone(&self.backend),
                agent_provider,
                self.guardian_enforcer.clone(),
                self.lsp_pool.clone(),
                self.lsp_cache.clone(),
                self.sandbox_executor.clone(),
                self.memory_indexer.clone(),
                self.memory_collector.clone(),
                self.embedder.clone(),
                Arc::clone(&worktree_pool),
                Some(agent_state),
            );

            agent = if let Some(ref sender) = event_sender {
                agent.with_event_sender(sender.clone(), swarm_id.to_string())
            } else {
                agent
            };

            receivers.push(agent.spawn(goal.to_string(), shutdown_token.clone()));
        }

        let mut results = Vec::with_capacity(receivers.len());
        for mut rx in receivers {
            match rx.recv().await {
                Some(msg) => {
                    let result = msg.result;

                    if let Some(ref tracker) = self.budget_tracker {
                        tracker.record(
                            result.tokens_in,
                            result.tokens_out,
                            result.llm_calls,
                            result.cost_usd,
                        );
                    }

                    match result.status {
                        AgentStatus::Success => {
                            self.emit_event(
                                event_sender,
                                SwarmEvent::AgentCompleted {
                                    swarm_id: swarm_id.to_string(),
                                    agent_id: result.agent_id.clone(),
                                    result: format!(
                                        "{} changes in {:.1}s, {} tasks",
                                        result.changes.len(),
                                        result.duration_secs,
                                        result.tasks_completed,
                                    ),
                                },
                            )
                            .await;
                        }
                        AgentStatus::Failed => {
                            self.emit_event(
                                event_sender,
                                SwarmEvent::AgentFailed {
                                    swarm_id: swarm_id.to_string(),
                                    agent_id: result.agent_id.clone(),
                                    error: result.error.clone().unwrap_or_default(),
                                },
                            )
                            .await;
                        }
                        AgentStatus::Cancelled => {
                            self.emit_event(
                                event_sender,
                                SwarmEvent::AgentFailed {
                                    swarm_id: swarm_id.to_string(),
                                    agent_id: result.agent_id.clone(),
                                    error: "Agent cancelled by orchestrator".to_string(),
                                },
                            )
                            .await;
                        }
                        _ => {}
                    }
                    results.push(result);
                }
                None => {
                    warn!(swarm_id = %swarm_id, "Agent channel closed without result");
                }
            }
        }

        Ok(results)
    }

    fn build_agent_provider(
        &self,
        spec: &super::types::SwarmAgentSpec,
    ) -> Option<Arc<dyn LLMProvider>> {
        use irvin_providers::provider_family::ProviderFamily;

        let provider_id = spec.provider_id.as_deref().unwrap_or("openai");

        let base_provider = match self.provider_registry.build_scoped_provider(
            provider_id,
            spec.api_key.as_deref(),
            spec.model.as_deref(),
            spec.base_url.as_deref(),
        ) {
            Ok(p) => {
                if spec.api_key.is_some() {
                    tracing::debug!(
                        agent = %spec.id,
                        provider = %provider_id,
                        family = %ProviderFamily::from_provider_id(provider_id),
                        "Agent using scoped provider with spec-level api_key"
                    );
                } else {
                    tracing::debug!(
                        agent = %spec.id,
                        provider = %provider_id,
                        family = %ProviderFamily::from_provider_id(provider_id),
                        "Agent using scoped provider with global credentials \
                         (model/base_url overrides applied)"
                    );
                }
                p
            }
            Err(e) => {
                tracing::error!(
                    agent = %spec.id,
                    provider = %provider_id,
                    error = %e,
                    "Failed to build scoped provider for agent. \
                     Check that the provider is registered and has valid credentials \
                     (either in AgentSpec or ProviderConfig)."
                );
                return None;
            }
        };

        if !spec.ssm_recurrent {
            return Some(base_provider);
        }

        let agent_state = self
            .agent_states
            .entry(spec.id.clone())
            .or_insert_with(|| {
                let memory_indexer = self.memory_indexer.clone().unwrap_or_else(|| {
                    use irvin_inference::SentenceEmbedder;
                    let dummy = Arc::new(SentenceEmbedder::new_empty());
                    Arc::new(irvin_memory::MemoryIndexer::new_empty(dummy))
                });
                Arc::new(super::state::AgentState::new(
                    spec.id.clone(),
                    memory_indexer,
                    None,
                    self.compression_pipeline.clone(),
                    spec.share_skills,
                    spec.share_memory,
                    spec.share_engrams,
                ))
            })
            .clone();

        if agent_state.has_ssm_pipeline() {
            tracing::info!(
                agent = %spec.id,
                provider = %provider_id,
                "Wrapping provider with SsmAwareProvider for recurrent state"
            );
            Some(Arc::new(crate::ssm_provider::SsmAwareProvider::new(
                base_provider,
                agent_state,
            )))
        } else {
            tracing::warn!(
                agent = %spec.id,
                "ssm_recurrent=true requested but AgentState has no compression pipeline; \
                 continuing without SSM wrapping"
            );
            Some(base_provider)
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn merge_and_commit(
        &self,
        all_changes: Vec<FileChange>,
        agent_results: &[AgentResult],
        swarm_id: &str,
        original_branch: &str,
        swarm_branch: &str,
        event_sender: &Option<broadcast::Sender<SwarmEvent>>,
        shared_ctx: Arc<WorkspaceContext>,
        winner_verdict: Option<&LlmVerdict>,
    ) -> Result<(MergeResult, Option<String>), irvin_core::IrvinError> {
        info!(
            swarm_id = %swarm_id,
            changes = all_changes.len(),
            agents = agent_results.len(),
            "Merging agent changes"
        );

        if let Some(conflict) = self
            .check_referee(&all_changes, swarm_id, winner_verdict)
            .await?
        {
            self.rollback_branch(original_branch).await;
            let merge_result = MergeResult::with_conflicts(Vec::new(), vec![conflict]);
            return Ok((merge_result, None));
        }

        if let Some(conflicts) = self
            .perform_git_merges(agent_results, swarm_id, original_branch)
            .await?
        {
            let merge_result = MergeResult::with_conflicts(Vec::new(), conflicts);
            return Ok((merge_result, None));
        }

        let semantic_result = self
            .perform_semantic_merge(
                all_changes,
                swarm_id,
                event_sender,
                shared_ctx,
            )
            .await?;

        let merge_result = semantic_result.to_merge_result();

        if !merge_result.clean {
            warn!(
                swarm_id = %swarm_id,
                text_conflicts = merge_result.conflicts.len(),
                semantic_conflicts = semantic_result.semantic_conflicts.len(),
                "Merge produced conflicts, rolling back"
            );
            self.rollback_branch(original_branch).await;
            return Ok((merge_result, None));
        }

        let committed = self
            .commit_merged_changes(swarm_id, &merge_result, swarm_branch)
            .await?;

        Ok((merge_result, committed))
    }

    async fn check_referee(
        &self,
        all_changes: &[FileChange],
        swarm_id: &str,
        winner_verdict: Option<&LlmVerdict>,
    ) -> Result<Option<MergeConflict>, irvin_core::IrvinError> {
        let Some(referee_mutex) = &self.referee else {
            return Ok(None);
        };

        let synthetic_candidate = crate::tournament::Candidate {
            agent_id: "winner".to_string(),
            round: 0,
            changes: all_changes.to_vec(),
            metrics: crate::tournament::CandidateMetrics::default(),
        };

        let diff_hash = compute_diff_hash(&synthetic_candidate.changes);
        let mut referee = referee_mutex.lock().await;
        let verdict = referee.judge(&synthetic_candidate, winner_verdict, &diff_hash);

        match verdict {
            RefereeVerdict::Allow => {
                debug!(swarm_id = %swarm_id, "Referee allowed merge");
                Ok(None)
            }
            RefereeVerdict::Downgrade { reason } => {
                warn!(swarm_id = %swarm_id, reason = %reason, "Referee downgraded merge");
                Ok(Some(self.build_referee_conflict(reason)))
            }
            RefereeVerdict::ForceRevert { reason } => {
                warn!(swarm_id = %swarm_id, reason = %reason, "Referee forced revert");
                Ok(Some(self.build_referee_conflict(reason)))
            }
            RefereeVerdict::AbortSwarm { reason } => {
                error!(swarm_id = %swarm_id, reason = %reason, "Referee aborted swarm");
                Err(irvin_core::IrvinError::validation(format!(
                    "Swarm aborted by referee: {}",
                    reason
                )))
            }
        }
    }

    fn build_referee_conflict(&self, reason: String) -> MergeConflict {
        MergeConflict {
            file_path: self.workspace_path.join("referee"),
            agent_a: "winner".to_string(),
            agent_b: "referee".to_string(),
            conflict_lines: vec![],
            conflict_markers: reason,
        }
    }

    async fn perform_git_merges(
        &self,
        agent_results: &[AgentResult],
        swarm_id: &str,
        original_branch: &str,
    ) -> Result<Option<Vec<MergeConflict>>, irvin_core::IrvinError> {
        let repo = GitRepo::open(&self.workspace_path).map_err(|e| {
            irvin_core::IrvinError::storage(format!("Failed to open repo: {}", e))
        })?;

        let mut git_merge_conflicts: Vec<MergeConflict> = Vec::new();
        for result in agent_results
            .iter()
            .filter(|r| r.status == AgentStatus::Success)
        {
            if let Some(ref branch_name) = result.worktree_branch {
                match repo.merge_branch(branch_name) {
                    Ok(GitMergeResult::Success) => {
                        info!(
                            agent = %result.agent_id,
                            branch = %branch_name,
                            "Worktree branch merged successfully"
                        );
                    }
                    Ok(GitMergeResult::Conflicts(files)) => {
                        warn!(
                            agent = %result.agent_id,
                            branch = %branch_name,
                            conflicts = ?files,
                            "Git merge produced conflicts"
                        );
                        for file in files {
                            git_merge_conflicts.push(MergeConflict {
                                file_path: self.workspace_path.join(&file),
                                agent_a: result.agent_id.clone(),
                                agent_b: "HEAD".to_string(),
                                conflict_lines: vec![],
                                conflict_markers: format!("CONFLICT in {}", file),
                            });
                        }
                    }
                    Ok(GitMergeResult::UpToDate) => {
                        debug!(
                            agent = %result.agent_id,
                            "Worktree branch already up-to-date"
                        );
                    }
                    Err(e) => {
                        error!(
                            agent = %result.agent_id,
                            branch = %branch_name,
                            error = %e,
                            "Git merge failed"
                        );
                    }
                }
            }
        }

        if !git_merge_conflicts.is_empty() {
            warn!(
                swarm_id = %swarm_id,
                conflicts = git_merge_conflicts.len(),
                "Git merge produced conflicts, rolling back"
            );
            self.rollback_branch(original_branch).await;
            return Ok(Some(git_merge_conflicts));
        }

        Ok(None)
    }

    async fn perform_semantic_merge(
        &self,
        all_changes: Vec<FileChange>,
        swarm_id: &str,
        event_sender: &Option<broadcast::Sender<SwarmEvent>>,
        shared_ctx: Arc<WorkspaceContext>,
    ) -> Result<crate::semantic_merger::SemanticMergeResult, irvin_core::IrvinError> {
        let semantic_merger = SemanticMerger::new(
            Arc::clone(&self.code_graph),
            None,
            None,
            self.llm_provider.clone(),
            Some(shared_ctx.clone()),
        )
        .map_err(|e| {
            irvin_core::IrvinError::internal(format!("Failed to create SemanticMerger: {}", e))
        })?;

        let semantic_result = semantic_merger
            .merge_semantic(all_changes, &self.workspace_path, swarm_id)
            .await
            .map_err(|e| {
                irvin_core::IrvinError::internal(format!("Semantic merge failed: {}", e))
            })?;

        for conflict in &semantic_result.semantic_conflicts {
            let (conflict_type, symbol, files) = self.extract_conflict_info(conflict);
            self.emit_event(
                event_sender,
                SwarmEvent::ConflictDetected {
                    swarm_id: swarm_id.to_string(),
                    conflict_type,
                    symbol,
                    files,
                },
            )
            .await;
        }

        Ok(semantic_result)
    }

    fn extract_conflict_info(
        &self,
        conflict: &crate::semantic_merger::SemanticConflict,
    ) -> (String, String, Vec<String>) {
        match conflict {
            crate::semantic_merger::SemanticConflict::OrphanedSymbol {
                symbol_name,
                removed_in,
                referenced_in,
            } => {
                let mut file_list = vec![removed_in.to_string_lossy().to_string()];
                file_list.extend(
                    referenced_in
                        .iter()
                        .map(|p| p.to_string_lossy().to_string()),
                );
                ("orphaned_symbol".to_string(), symbol_name.clone(), file_list)
            }
            crate::semantic_merger::SemanticConflict::DuplicateDefinition {
                symbol_name,
                entity_type,
                definitions,
            } => {
                let file_list: Vec<String> = definitions
                    .iter()
                    .map(|p| p.to_string_lossy().to_string())
                    .collect();
                (
                    format!("duplicate_{}", entity_type.as_str()),
                    symbol_name.clone(),
                    file_list,
                )
            }
            crate::semantic_merger::SemanticConflict::SignatureMismatch {
                symbol_name,
                defined_in,
                callers,
                ..
            } => {
                let mut file_list = vec![defined_in.display().to_string()];
                file_list.extend(callers.iter().map(|p| p.display().to_string()));
                (
                    "signature_mismatch".to_string(),
                    symbol_name.clone(),
                    file_list,
                )
            }
            crate::semantic_merger::SemanticConflict::MissingImport {
                symbol_name,
                required_in,
                imported_from,
            } => (
                "missing_import".to_string(),
                symbol_name.clone(),
                vec![required_in.display().to_string(), imported_from.clone()],
            ),
            crate::semantic_merger::SemanticConflict::TypeMismatch {
                symbol_name, ..
            } => (
                "type_mismatch".to_string(),
                symbol_name.clone(),
                Vec::new(),
            ),
        }
    }

    async fn commit_merged_changes(
        &self,
        swarm_id: &str,
        merge_result: &MergeResult,
        swarm_branch: &str,
    ) -> Result<Option<String>, irvin_core::IrvinError> {
        let repo = GitRepo::open(&self.workspace_path).map_err(|e| {
            irvin_core::IrvinError::storage(format!("Failed to open repo: {}", e))
        })?;

        let message = format!(
            "swarm: {} ({} agents, {} files)",
            swarm_id,
            self.config.effective_max_agents(),
            merge_result.merged_changes.len(),
        );

        match repo.commit_all(&message) {
            Ok(oid) => {
                info!(swarm_id = %swarm_id, commit = %oid, "Swarm changes committed");
                Ok(Some(swarm_branch.to_string()))
            }
            Err(e) => {
                let err_msg = e.to_string();
                if err_msg.contains("No changes to commit") {
                    info!(swarm_id = %swarm_id, "No changes to commit after merge");
                    Ok(Some(swarm_branch.to_string()))
                } else {
                    error!(swarm_id = %swarm_id, error = %e, "Failed to commit swarm changes");
                    Ok(None)
                }
            }
        }
    }

    async fn rollback_branch(&self, branch: &str) {
        match GitRepo::open(&self.workspace_path) {
            Ok(repo) => {
                if let Err(e) = repo.checkout_branch(branch) {
                    error!(branch = %branch, error = %e, "Failed to rollback");
                } else {
                    info!(branch = %branch, "Rolled back to original branch");
                }
            }
            Err(e) => {
                error!(error = %e, "Failed to open repo for rollback");
            }
        }
    }

    async fn try_create_github_pr(
        &self,
        swarm_id: &str,
        goal: &str,
        head_branch: &str,
        base_branch: &str,
    ) -> Result<(), irvin_core::IrvinError> {
        let client = match GitHubClient::from_keychain().await {
            Ok(c) => c,
            Err(e) => {
                warn!(
                    swarm_id = %swarm_id,
                    error = %e,
                    "GitHub authentication not found. Run 'irvin github login' to enable auto-PR creation."
                );
                return Ok(());
            }
        };

        let repo = GitRepo::open(&self.workspace_path).map_err(|e| {
            irvin_core::IrvinError::storage(format!("Failed to open repo: {}", e))
        })?;

        let pr_title = if goal.len() > 80 {
            format!("{}...", &goal[..77])
        } else {
            goal.to_string()
        };

        let pr_body = format!(
            r#"## 🧠 Irvin Swarm Auto-PR

**Goal:** {}

This pull request was automatically created by an Irvin Swarm execution.

- **Swarm ID:** `{}`
- **Branch:** `{}`
- **Base:** `{}`

---
*Created by Irvin - Autonomous Agent Orchestration*"#,
            goal, swarm_id, head_branch, base_branch,
        );

        let pr_request = CreatePullRequest {
            title: pr_title,
            body: pr_body,
            head: head_branch.to_string(),
            base: base_branch.to_string(),
            draft: false,
        };

        if let Err(e) = repo.push("origin", head_branch) {
            warn!(
                swarm_id = %swarm_id,
                error = %e,
                "Failed to push swarm branch to remote; PR creation will be skipped"
            );
            return Ok(());
        }

        match client.create_pull_request(pr_request).await {
            Ok(pr) => {
                info!(
                    swarm_id = %swarm_id,
                    pr_number = pr.number,
                    pr_url = %pr.html_url,
                    "GitHub PR created successfully"
                );
                Ok(())
            }
            Err(e) => {
                let err_msg = e.to_string();
                if err_msg.contains("Unauthorized") || err_msg.contains("authentication") {
                    warn!(
                        swarm_id = %swarm_id,
                        error = %e,
                        "GitHub authentication failed. Run 'irvin github login' to re-authenticate."
                    );
                } else if err_msg.contains("Forbidden") || err_msg.contains("access denied") {
                    warn!(
                        swarm_id = %swarm_id,
                        error = %e,
                        "GitHub access denied. Verify token permissions for repo access."
                    );
                } else {
                    warn!(
                        swarm_id = %swarm_id,
                        error = %e,
                        "Failed to create GitHub PR"
                    );
                }
                Ok(())
            }
        }
    }

    async fn fallback_single_agent_spec(
        &self,
        goal: &str,
    ) -> Result<Vec<super::types::SwarmAgentSpec>, irvin_core::IrvinError> {
        let planner = Planner::new(
            Arc::clone(&self.code_graph),
            Some(self.skills_client.synthesizer()),
        );
        let plan = planner
            .generate_plan(goal)
            .await
            .map_err(|e| {
                irvin_core::IrvinError::internal(format!("Plan generation failed: {}", e))
            })?;

        Ok(vec![super::types::SwarmAgentSpec {
            id: format!("agent-fallback-{}", uuid::Uuid::new_v4()),
            role: super::types::AgentRole::Custom("Generic".to_string()),
            subgraph_seeds: Vec::new(),
            plan,
            subgraph_depth: self.config.subgraph_depth,
            structural_constraints: Vec::new(),
            ..Default::default()
        }])
    }

    async fn emit_event(
        &self,
        sender: &Option<broadcast::Sender<SwarmEvent>>,
        event: SwarmEvent,
    ) {
        if let Some(ref tx) = sender {
            let _ = tx.send(event);
        }
    }


    /// Cancel a running swarm by its ID.
    ///
    /// Fires the cancellation token registered for the swarm, updates
    /// its status to `cancelled` in the persistence store, and cleans
    /// up any orphaned worktree directories. Agents that are currently
    /// executing will receive the cancellation signal and abort
    /// gracefully, reporting `AgentStatus::Cancelled` in their results.
    pub async fn cancel(&self, swarm_id: &str) -> Result<(), irvin_core::IrvinError> {
        info!(swarm_id = %swarm_id, "Swarm cancellation requested");
        if let Some(entry) = self.cancellation_tokens.get(swarm_id) {
            entry.value().cancel();
        }
        let store = self.swarm_store();
        store
            .update_swarm_status(swarm_id, "cancelled", None)
            .await
            .map_err(|e| {
                irvin_core::IrvinError::storage(format!(
                    "Failed to update swarm status: {}",
                    e
                ))
            })?;

        if self.worktree_base.exists() {
            if let Ok(entries) = std::fs::read_dir(&self.worktree_base) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.is_dir() {
                        let _ = std::fs::remove_dir_all(&path);
                    }
                }
            }
        }

        self.remove_cancellation_token(swarm_id);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn refine_with_directive(
        &self,
        previous: crate::tournament::Candidate,
        directive: crate::directive::Directive,
        goal: &str,
        worktree_pool: Arc<GitWorktreePool>,
        shared_ctx: Arc<WorkspaceContext>,
        shutdown_token: CancellationToken,
        swarm_id: &str,
    ) -> Option<crate::tournament::Candidate> {
        let spec = {
            let mut s = match self.active_specs.get(&directive.agent_id) {
                Some(s) => s.clone(),
                None => {
                    warn!(
                        agent = %directive.agent_id,
                        "No spec found in active_specs, cannot refine"
                    );
                    return None;
                }
            };
            // Re-apply the subsystem default so refinement rounds resolve
            // the verify command identically to the first round.
            if s.verify_command.is_none() {
                let builtin_default =
                    irvin_config::HealerSubsystemConfig::default().verify_command;
                s.verify_command = self
                    .healer_verify_command_default
                    .clone()
                    .filter(|c| !c.trim().is_empty() && c.trim() != builtin_default.as_str());
            }
            if s.healer_verify_command_default.is_none() {
                s.healer_verify_command_default =
                    self.healer_verify_command_default.clone();
            }
            s
        };

        if let Some(old_worktree_id) = self
            .agent_worktrees
            .remove(&directive.agent_id)
            .map(|(_, wt)| wt)
        {
            if let Err(e) = worktree_pool.release(&old_worktree_id) {
                warn!(
                    agent = %directive.agent_id,
                    worktree = %old_worktree_id,
                    error = %e,
                    "Failed to release old worktree"
                );
            }
        }

        let agent_state = self
            .agent_states
            .entry(directive.agent_id.clone())
            .or_insert_with(|| {
                Arc::new(AgentState::new(
                    directive.agent_id.clone(),
                    self.memory_indexer
                        .as_ref()
                        .expect("memory_indexer must be Some before refinement")
                        .clone(),
                    None,
                    self.compression_pipeline.clone(),
                    true,
                    true,
                    true,
                ))
            })
            .clone();

        let provider = spec
            .provider_id
            .as_deref()
            .and_then(|id| self.provider_registry.get_provider(id))
            .or_else(|| self.llm_provider.clone());

        // Select skills client based on share_skills flag
        let agent_skills_client = if spec.share_skills {
            Arc::clone(&self.skills_client)
        } else {
            Arc::new(SkillsClient::no_op())
        };

        let mut agent = SwarmAgent::new(
            spec,
            Arc::clone(&self.code_graph),
            Arc::clone(&self.context_manager),
            agent_skills_client,
            shared_ctx,
            Arc::clone(&self.backend),
            provider,
            self.guardian_enforcer.clone(),
            self.lsp_pool.clone(),
            self.lsp_cache.clone(),
            self.sandbox_executor.clone(),
            self.memory_indexer.clone(),
            self.memory_collector.clone(),
            self.embedder.clone(),
            worktree_pool,
            Some(agent_state),
        );

        let result = tokio::select! {
            _ = shutdown_token.cancelled() => {
                info!(swarm_id = %swarm_id, "Refinement cancelled by shutdown token");
                return None;
            }
            r = agent.execute_with_directive(goal, &directive) => r,
        };

        let result = match result {
            Ok(r) if r.status == crate::types::AgentStatus::Success => r,
            _ => return None,
        };

        let metrics = result.metrics?;

        Some(crate::tournament::Candidate {
            agent_id: result.agent_id,
            round: previous.round + 1,
            changes: result.changes,
            metrics,
        })
    }

    fn collect_candidates(
        &self,
        agent_results: &[AgentResult],
    ) -> Vec<crate::tournament::Candidate> {
        agent_results
            .iter()
            .filter(|r| r.status == crate::types::AgentStatus::Success)
            .filter_map(|r| {
                r.metrics.as_ref().map(|m| crate::tournament::Candidate {
                    agent_id: r.agent_id.clone(),
                    round: 0,
                    changes: r.worktree_path.as_ref().map_or_else(
                        || r.changes.clone(),
                        |wt| {
                            r.changes
                                .iter()
                                .map(|c| c.remap_to_workspace(wt, &self.workspace_path))
                                .collect()
                        },
                    ),
                    metrics: m.clone(),
                })
            })
            .collect()
    }

    fn build_failure_report(
        &self,
        goal: &str,
        agent_results: Vec<AgentResult>,
        start: Instant,
        summary: String,
    ) -> SwarmReport {
        SwarmReport {
            goal: goal.to_string(),
            success: false,
            agent_results,
            merge_result: MergeResult::clean(Vec::new()),
            verification_passed: false,
            fix_attempts: 0,
            total_duration_secs: start.elapsed().as_secs_f64(),
            committed_branch: None,
            recorded_as_skill: false,
            summary,
            winner: None,
        }
    }

    async fn persist_final_status(
        &self,
        store: &super::persistence::SwarmStore,
        swarm_id: &str,
        report: &SwarmReport,
    ) {
        let final_status = if report.success {
            "completed"
        } else {
            "failed"
        };
        let report_json = serde_json::to_string(&serde_json::json!({
            "success": report.success,
            "summary": report.summary,
            "total_duration_secs": report.total_duration_secs,
            "committed_branch": report.committed_branch,
            "verification_passed": report.verification_passed,
        }))
        .ok();
        if let Err(e) = store
            .update_swarm_status(swarm_id, final_status, report_json)
            .await
        {
            warn!(
                swarm_id = %swarm_id,
                error = %e,
                "Failed to persist final swarm status"
            );
        }
    }

    fn release_all_worktrees(
        &self,
        agent_results: &[AgentResult],
        worktree_pool: &Arc<GitWorktreePool>,
    ) {
        for result in agent_results {
            if let Some(ref wt_id) = result.worktree_id {
                match worktree_pool.release(wt_id) {
                    Ok(_) => {
                        debug!(
                            agent = %result.agent_id,
                            worktree = %wt_id.0,
                            "Worktree released after merge"
                        );
                    }
                    Err(e) => {
                        warn!(
                            agent = %result.agent_id,
                            worktree = %wt_id.0,
                            error = %e,
                            "Error releasing worktree post-merge (non-critical)"
                        );
                    }
                }
            }
        }
    }

    fn cleanup_empty_worktree_base(&self) {
        if self.worktree_base.exists() {
            if let Ok(entries) = std::fs::read_dir(&self.worktree_base) {
                if entries.count() == 0 {
                    let _ = std::fs::remove_dir(&self.worktree_base);
                }
            }
        }
    }

    #[cfg(feature = "engram")]
    async fn run_post_swarm_consolidation(&self, agent_results: &[AgentResult]) {
        let should_consolidate = self.config.consolidate_on_finish
            || agent_results.iter().any(|r| r.consolidate_on_finish);

        if !should_consolidate {
            return;
        }

        if let Some(ref consolidation) = self.consolidation_engine {
            for result in agent_results {
                if result.status == AgentStatus::Success {
                    if let Err(e) = consolidation
                        .sleep_cycle_for_agent(Some(&result.agent_id))
                        .await
                    {
                        warn!(
                            agent_id = %result.agent_id,
                            error = %e,
                            "Post-swarm consolidation failed"
                        );
                    } else {
                        info!(
                            agent_id = %result.agent_id,
                            "Post-swarm consolidation completed"
                        );
                    }
                }
            }
        }
    }
}

fn agent_results_from_report(report: &SwarmReport) -> Vec<AgentResult> {
    report.agent_results.clone()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::AgentRole;

    #[test]
    fn swarm_report_serialized_agent_results_handles_empty() {
        let report = SwarmReport {
            goal: "test goal".to_string(),
            success: true,
            agent_results: vec![],
            merge_result: MergeResult::clean(vec![]),
            verification_passed: true,
            fix_attempts: 0,
            total_duration_secs: 1.0,
            committed_branch: None,
            recorded_as_skill: false,
            summary: "test".to_string(),
            winner: None,
        };
        let serialized = report.serialized_agent_results();
        assert!(serialized.is_empty());
    }

    #[test]
    fn swarm_report_tournament_summary_returns_none_when_no_winner() {
        let report = SwarmReport {
            goal: "test goal".to_string(),
            success: true,
            agent_results: vec![],
            merge_result: MergeResult::clean(vec![]),
            verification_passed: true,
            fix_attempts: 0,
            total_duration_secs: 1.0,
            committed_branch: None,
            recorded_as_skill: false,
            summary: "test".to_string(),
            winner: None,
        };
        assert!(report.tournament_summary_as_json().is_none());
    }

    #[test]
    fn swarm_report_tournament_summary_returns_json_when_winner_exists() {
        let report = SwarmReport {
            goal: "test goal".to_string(),
            success: true,
            agent_results: vec![
                create_test_agent_result("agent-1"),
                create_test_agent_result("agent-2"),
            ],
            merge_result: MergeResult::clean(vec![]),
            verification_passed: true,
            fix_attempts: 0,
            total_duration_secs: 1.0,
            committed_branch: Some("irvin/swarm/test".to_string()),
            recorded_as_skill: false,
            summary: "test".to_string(),
            winner: Some("agent-1".to_string()),
        };
        let json = report.tournament_summary_as_json();
        assert!(json.is_some());
        let value = json.unwrap();
        assert_eq!(value["mode"], "tournament");
        assert_eq!(value["winner"], "agent-1");
        assert_eq!(value["total_candidates"], 2);
    }

    #[test]
    fn spec_strategy_auto_assign_stores_goal() {
        let strategy = SpecStrategy::AutoAssign { goal: "test goal" };
        match strategy {
            SpecStrategy::AutoAssign { goal } => assert_eq!(goal, "test goal"),
            _ => panic!("Expected AutoAssign"),
        }
    }

    #[test]
    fn spec_strategy_explicit_declarations_stores_goal_and_declarations() {
        let declarations = vec![];
        let strategy = SpecStrategy::ExplicitDeclarations {
            goal: "test goal",
            declarations,
        };
        match strategy {
            SpecStrategy::ExplicitDeclarations { goal, declarations } => {
                assert_eq!(goal, "test goal");
                assert!(declarations.is_empty());
            }
            _ => panic!("Expected ExplicitDeclarations"),
        }
    }

    #[test]
    fn build_failure_report_produces_correct_structure() {
        let orchestrator = create_minimal_orchestrator();
        let agent_results = vec![create_test_agent_result("agent-1")];
        let start = Instant::now();
        let report = orchestrator.build_failure_report(
            "test goal",
            agent_results,
            start,
            "All agents failed".to_string(),
        );
        assert!(!report.success);
        assert_eq!(report.goal, "test goal");
        assert_eq!(report.summary, "All agents failed");
        assert!(report.committed_branch.is_none());
        assert!(report.winner.is_none());
    }

    #[test]
    fn collect_candidates_filters_successful_agents_only() {
        let orchestrator = create_minimal_orchestrator();
        let mut success_result = create_test_agent_result("agent-1");
        success_result.status = AgentStatus::Success;
        success_result.metrics = Some(crate::tournament::CandidateMetrics::default());

        let mut failed_result = create_test_agent_result("agent-2");
        failed_result.status = AgentStatus::Failed;
        failed_result.metrics = Some(crate::tournament::CandidateMetrics::default());

        let results = vec![success_result, failed_result];
        let candidates = orchestrator.collect_candidates(&results);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].agent_id, "agent-1");
    }

    #[test]
    fn collect_candidates_skips_agents_without_metrics() {
        let orchestrator = create_minimal_orchestrator();
        let mut result = create_test_agent_result("agent-1");
        result.status = AgentStatus::Success;
        result.metrics = None;

        let candidates = orchestrator.collect_candidates(&[result]);
        assert!(candidates.is_empty());
    }

    #[test]
    fn build_referee_conflict_uses_correct_structure() {
        let orchestrator = create_minimal_orchestrator();
        let conflict = orchestrator.build_referee_conflict("test reason".to_string());
        assert_eq!(conflict.agent_a, "winner");
        assert_eq!(conflict.agent_b, "referee");
        assert_eq!(conflict.conflict_markers, "test reason");
        assert!(conflict.conflict_lines.is_empty());
    }

    #[test]
    fn extract_conflict_info_handles_orphaned_symbol() {
        let orchestrator = create_minimal_orchestrator();
        let conflict = crate::semantic_merger::SemanticConflict::OrphanedSymbol {
            symbol_name: "test_symbol".to_string(),
            removed_in: PathBuf::from("src/removed.rs"),
            referenced_in: vec![
                PathBuf::from("src/ref1.rs"),
                PathBuf::from("src/ref2.rs"),
            ],
        };
        let (conflict_type, symbol, files) = orchestrator.extract_conflict_info(&conflict);
        assert_eq!(conflict_type, "orphaned_symbol");
        assert_eq!(symbol, "test_symbol");
        assert_eq!(files.len(), 3);
    }

    #[test]
    fn extract_conflict_info_handles_duplicate_definition() {
        let orchestrator = create_minimal_orchestrator();
        let conflict = crate::semantic_merger::SemanticConflict::DuplicateDefinition {
            symbol_name: "duplicate_func".to_string(),
            entity_type: irvin_core::EntityType::Function,
            definitions: vec![
                PathBuf::from("src/file1.rs"),
                PathBuf::from("src/file2.rs"),
            ],
        };
        let (conflict_type, symbol, files) = orchestrator.extract_conflict_info(&conflict);
        assert_eq!(conflict_type, "duplicate_function");
        assert_eq!(symbol, "duplicate_func");
        assert_eq!(files.len(), 2);
    }

    #[test]
    fn extract_conflict_info_handles_missing_import() {
        let orchestrator = create_minimal_orchestrator();
        let conflict = crate::semantic_merger::SemanticConflict::MissingImport {
            symbol_name: "missing_type".to_string(),
            required_in: PathBuf::from("src/consumer.rs"),
            imported_from: "external_crate".to_string(),
        };
        let (conflict_type, symbol, files) = orchestrator.extract_conflict_info(&conflict);
        assert_eq!(conflict_type, "missing_import");
        assert_eq!(symbol, "missing_type");
        assert_eq!(files.len(), 2);
        assert!(files.contains(&"src/consumer.rs".to_string()));
        assert!(files.contains(&"external_crate".to_string()));
    }

    #[test]
    fn agent_results_from_report_clones_correctly() {
        let report = SwarmReport {
            goal: "test".to_string(),
            success: true,
            agent_results: vec![
                create_test_agent_result("agent-1"),
                create_test_agent_result("agent-2"),
            ],
            merge_result: MergeResult::clean(vec![]),
            verification_passed: true,
            fix_attempts: 0,
            total_duration_secs: 1.0,
            committed_branch: None,
            recorded_as_skill: false,
            summary: "test".to_string(),
            winner: None,
        };
        let results = agent_results_from_report(&report);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].agent_id, "agent-1");
        assert_eq!(results[1].agent_id, "agent-2");
    }

    fn create_test_agent_result(agent_id: &str) -> AgentResult {
        AgentResult {
            agent_id: agent_id.to_string(),
            role: AgentRole::Backend,
            status: AgentStatus::Success,
            changes: vec![],
            error: None,
            duration_secs: 1.0,
            tasks_completed: 1,
            subgraph_stats: crate::types::SubgraphStats::default(),
            worktree_branch: None,
            worktree_id: None,
            worktree_path: None,
            metrics: None,
            consolidate_on_finish: false,
            files_changed_count: 0,
            lines_added_count: 0,
            lines_removed_count: 0,
            cost_usd: 0.0,
            tokens_in: 0,
            tokens_out: 0,
            llm_calls: 0,
        }
    }

    #[test]
    fn test_swarm_report_serialized_agent_results() {
        use crate::types::{AgentResult, AgentRole, SubgraphStats};
        let report = super::SwarmReport {
            goal: "test".into(),
            success: true,
            agent_results: vec![AgentResult::empty_success("agent-1".into(), AgentRole::Backend, SubgraphStats::default(), 1.0)],
            merge_result: crate::types::MergeResult::clean(vec![]),
            verification_passed: true,
            fix_attempts: 0,
            total_duration_secs: 1.0,
            committed_branch: Some("main".into()),
            recorded_as_skill: false,
            summary: "ok".into(),
            winner: None,
        };

        let serialized = report.serialized_agent_results();
        assert_eq!(serialized.len(), 1);
        assert_eq!(serialized[0]["agent_id"], "agent-1");
        assert_eq!(serialized[0]["status"], "Success");
    }

    #[test]
    fn test_swarm_report_tournament_summary() {
        let mut report = super::SwarmReport {
            goal: "test".into(),
            success: true,
            agent_results: vec![],
            merge_result: crate::types::MergeResult::clean(vec![]),
            verification_passed: true,
            fix_attempts: 0,
            total_duration_secs: 1.0,
            committed_branch: None,
            recorded_as_skill: false,
            summary: "ok".into(),
            winner: None,
        };
        assert!(report.tournament_summary_as_json().is_none());

        report.winner = Some("agent-winner".into());
        let json = report.tournament_summary_as_json().unwrap();
        assert_eq!(json["winner"], "agent-winner");
        assert_eq!(json["mode"], "tournament");
    }

    #[test]
    fn test_agent_results_from_report() {
        use crate::types::{AgentResult, AgentRole, SubgraphStats};
        let report = super::SwarmReport {
            goal: "test".into(),
            success: true,
            agent_results: vec![AgentResult::empty_success("a1".into(), AgentRole::Backend, SubgraphStats::default(), 1.0)],
            merge_result: crate::types::MergeResult::clean(vec![]),
            verification_passed: true,
            fix_attempts: 0,
            total_duration_secs: 1.0,
            committed_branch: None,
            recorded_as_skill: false,
            summary: "ok".into(),
            winner: None,
        };
        let results = super::agent_results_from_report(&report);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].agent_id, "a1");
    }

    #[test]
    fn test_swarm_event_clone_and_debug() {
        use super::SwarmEvent;

        let event = SwarmEvent::Started {
            swarm_id: "swarm-123".into(),
            goal: "test goal".into(),
            max_agents: 3,
        };

        let cloned = event.clone();
        let debug_str = format!("{:?}", cloned);
        assert!(debug_str.contains("Started"));
        assert!(debug_str.contains("swarm-123"));
    }

    #[test]
    fn test_swarm_event_agent_progress() {
        use super::SwarmEvent;

        let event = SwarmEvent::AgentProgress {
            swarm_id: "swarm-456".into(),
            agent_id: "agent-1".into(),
            progress: 50,
            message: "Halfway done".into(),
        };

        let cloned = event.clone();
        if let SwarmEvent::AgentProgress { progress, .. } = cloned {
            assert_eq!(progress, 50);
        } else {
            panic!("Expected AgentProgress variant");
        }
    }

    #[test]
    fn test_swarm_event_conflict_detected() {
        use super::SwarmEvent;

        let event = SwarmEvent::ConflictDetected {
            swarm_id: "swarm-789".into(),
            conflict_type: "orphaned_symbol".into(),
            symbol: "old_func".into(),
            files: vec!["src/a.rs".into(), "src/b.rs".into()],
        };

        let debug_str = format!("{:?}", event);
        assert!(debug_str.contains("ConflictDetected"));
        assert!(debug_str.contains("orphaned_symbol"));
    }

    #[test]
    fn test_swarm_report_serialized_empty_results() {
        let report = super::SwarmReport {
            goal: "empty test".into(),
            success: false,
            agent_results: vec![],
            merge_result: crate::types::MergeResult::clean(vec![]),
            verification_passed: false,
            fix_attempts: 0,
            total_duration_secs: 0.0,
            committed_branch: None,
            recorded_as_skill: false,
            summary: "No agents ran".into(),
            winner: None,
        };

        let serialized = report.serialized_agent_results();
        assert_eq!(serialized.len(), 0);
    }

    #[test]
    fn test_swarm_report_multiple_agents() {
        use crate::types::{AgentResult, AgentRole, SubgraphStats, AgentStatus};

        let report = super::SwarmReport {
            goal: "multi-agent test".into(),
            success: true,
            agent_results: vec![
                AgentResult {
                    agent_id: "agent-1".into(),
                    role: AgentRole::Backend,
                    status: AgentStatus::Success,
                    changes: vec![],
                    error: None,
                    duration_secs: 1.5,
                    tasks_completed: 3,
                    subgraph_stats: SubgraphStats::default(),
                    worktree_branch: None,
                    worktree_id: None,
                    worktree_path: None,
                    metrics: None,
                    consolidate_on_finish: false,
                    files_changed_count: 0,
                    lines_added_count: 0,
                    lines_removed_count: 0,
                    cost_usd: 0.0,
                    tokens_in: 0,
                    tokens_out: 0,
                    llm_calls: 0,
                },
                AgentResult::empty_success(
                    "agent-2".into(),
                    AgentRole::Frontend,
                    SubgraphStats::default(),
                    2.0,
                ),
            ],
            merge_result: crate::types::MergeResult::clean(vec![]),
            verification_passed: true,
            fix_attempts: 0,
            total_duration_secs: 3.5,
            committed_branch: Some("feature/test".into()),
            recorded_as_skill: false,
            summary: "Success".into(),
            winner: None,
        };

        let serialized = report.serialized_agent_results();
        assert_eq!(serialized.len(), 2);
        assert_eq!(serialized[0]["agent_id"], "agent-1");
        assert_eq!(serialized[1]["agent_id"], "agent-2");
    }

    #[test]
    fn test_agent_results_from_report_multiple() {
        use crate::types::{AgentResult, AgentRole, SubgraphStats, AgentStatus};

        let report = super::SwarmReport {
            goal: "test".into(),
            success: true,
            agent_results: vec![
                AgentResult::empty_success("a1".into(), AgentRole::Backend, SubgraphStats::default(), 1.0),
                AgentResult::empty_success("a2".into(), AgentRole::Frontend, SubgraphStats::default(), 2.0),
                AgentResult::failed("a3".into(), AgentRole::Tests, "error".into(), SubgraphStats::default()),
            ],
            merge_result: crate::types::MergeResult::clean(vec![]),
            verification_passed: true,
            fix_attempts: 0,
            total_duration_secs: 3.0,
            committed_branch: None,
            recorded_as_skill: false,
            summary: "ok".into(),
            winner: None,
        };

        let results = super::agent_results_from_report(&report);
        assert_eq!(results.len(), 3);
        assert_eq!(results[0].agent_id, "a1");
        assert_eq!(results[0].status, AgentStatus::Success);
        assert_eq!(results[2].agent_id, "a3");
        assert_eq!(results[2].status, AgentStatus::Failed);
    }

    #[test]
    fn test_swarm_report_tournament_summary_none() {
        let report = super::SwarmReport {
            goal: "test".into(),
            success: true,
            agent_results: vec![],
            merge_result: crate::types::MergeResult::clean(vec![]),
            verification_passed: true,
            fix_attempts: 0,
            total_duration_secs: 1.0,
            committed_branch: None,
            recorded_as_skill: false,
            summary: "ok".into(),
            winner: None,
        };

        assert!(report.tournament_summary_as_json().is_none());
    }

    fn create_minimal_orchestrator() -> Orchestrator {
        use irvin_storage::MemoryBackend;

        let storage: Arc<dyn irvin_core::traits::StorageBackend> =
            Arc::new(MemoryBackend::new("test"));
        let code_graph = Arc::new(
            irvin_graph::CodeGraph::new_sync(storage, PathBuf::from("."), "test"),
        );
        let context_manager = Arc::new(ContextManager::new(Arc::clone(&code_graph)));
        let skills_client = Arc::new(SkillsClient::no_op());
        let backend = Arc::new(
            SqliteBackend::new_in_memory().expect("in-memory backend must build"),
        );
        let provider_registry = Arc::new(irvin_providers::MultiProviderRegistry::default());

        Orchestrator {
            code_graph,
            workspace_path: PathBuf::from("."),
            context_manager,
            skills_client,
            _memory_retriever: None,
            llm_provider: None,
            guardian_enforcer: None,
            lsp_pool: None,
            lsp_cache: None,
            sandbox_executor: None,
            memory_indexer: None,
            memory_collector: None,
            embedder: None,
            config: SwarmConfig::default(),
            _conflict_store: None,
            event_senders: DashMap::new(),
            license_gate: None,
            backend,
            cancellation_tokens: DashMap::new(),
            worktree_base: PathBuf::from(".irvin/swarm-worktrees"),
            provider_registry,
            judge: None,
            active_specs: DashMap::new(),
            referee: None,
            agent_worktrees: DashMap::new(),
            agent_states: DashMap::new(),
            compression_pipeline: None,
            healer_verify_command_default: None,
            #[cfg(feature = "engram")]
            consolidation_engine: None,
            budget_tracker: None,
        }
    }
}
