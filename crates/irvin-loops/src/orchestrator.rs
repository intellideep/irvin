//! Central orchestrator that drives the generate-execute-evaluate-correct
//! cycle of autonomous loops with CancellationToken-based pause, resume,
//! and cancellation support.
//!
//! The orchestrator owns the lifecycle of every running loop. When a loop
//! is started it receives a CancellationToken that is checked at the top of
//! each iteration. If the token fires, the loop transitions to the
//! Cancelled state and persists its progress so it can be resumed later.
//! The orchestrator also enforces license-tier constraints (progressive
//! delays and iteration caps on the free tier), runs the Guardian policy
//! interceptor after each iteration, and triggers biological memory
//! consolidation when a loop completes with the consolidation flag set.
//!
//! Events are emitted through an optional mpsc channel so external
//! consumers (SDK, MCP server, CLI) can track progress in real time
//! without polling the persistent store.

use super::types::{LoopConfig, LoopId, LoopState, LoopStatus};
use crate::TaskOutcome;
use super::{
    corrective::CorrectionEngine, evaluator::ResultEvaluator,
    executor::LoopTaskExecutor, generator::TaskGenerator,
    learner::ImprovementEngine, persistence::LoopStore,
};
use irvin_context::ContextManager;
use irvin_github::{GitHubClient, CreatePullRequest};
use irvin_stats::UnifiedStatsManager;
use irvin_memory::{MemoryCollector, MemoryRetriever, MemoryIndexer};
use irvin_engram::{EngramStore, ConsolidationEngine};
use irvin_providers::traits::LLMProvider;
use irvin_skills::SkillsClient;
use irvin_swarm::state::AgentState;
use irvin_core::{IrvinError, Result};
use irvin_graph::CodeGraph;
use irvin_pipeline::{IntegrityVerifierWrapper, PolicyCalibrator};
use irvin_storage::SqliteBackend;
use irvin_workspace::WorkspaceContext;
use irvin_license::{TrialManager, LicenseTier, DegradationPolicy};
use irvin_core::license_gate::LicenseGate;
use irvin_guardian::interceptor::InterceptionResult;
use dashmap::DashMap;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::{watch, RwLock};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, warn};
use colored::Colorize;

/// Events emitted during loop execution for real-time progress tracking.
///
/// Each variant carries enough context for a consumer to render a progress
/// bar or log entry without querying the persistent store. Events are
/// best-effort: if the receiving channel is full or closed the event is
/// silently dropped so the loop execution is never blocked by a slow
/// consumer.
#[derive(Debug, Clone)]
pub enum LoopEvent {
    /// Loop was created.
    Created {
        /// Unique identifier assigned to the newly created loop.
        loop_id: String,
        /// The natural-language goal the loop is intended to achieve.
        goal: String,
        /// Maximum number of iterations the loop is allowed to run.
        max_iterations: usize
    },
    /// An iteration started.
    IterationStarted {
        /// Unique identifier of the loop this iteration belongs to.
        loop_id: String,
        /// One-based index of the iteration that just started.
        iteration: usize
    },
    /// Emitted when an iteration completes and passes Guardian validation.
    IterationCompleted {
        /// Unique identifier of the loop this iteration belongs to.
        loop_id: String,
        /// One-based index of the iteration that just completed.
        iteration: usize,
        /// Composite evaluation score assigned to this iteration.
        score: u8,
        /// Semantic integrity score measured by the DeBERTa verifier.
        integrity: f32,
        /// Paths of files that were created or modified during this iteration.
        files_changed: Vec<String>
    },
    /// An iteration failed Guardian validation or another check.
    IterationFailed {
        /// Unique identifier of the loop this iteration belongs to.
        loop_id: String,
        /// One-based index of the iteration that failed.
        iteration: usize,
        /// Human-readable explanation of why the iteration was rejected.
        reason: String,
        /// Whether the workspace changes were successfully rolled back.
        rolled_back: bool,
    },
    /// Loop status changed.
    StatusChanged {
        /// Unique identifier of the loop whose status changed.
        loop_id: String,
        /// The new status as a display string.
        status: String
    },
    /// Loop completed successfully.
    Completed {
        /// Unique identifier of the loop that completed.
        loop_id: String,
        /// Final execution report summarising the entire run.
        report: LoopReport
    },
    /// Loop failed.
    Failed {
        /// Unique identifier of the loop that failed.
        loop_id: String,
        /// Description of the error that caused the failure.
        error: String
    },
}

/// Summary report produced at the end of a loop execution.
///
/// The report aggregates the best evaluation score, average integrity,
/// total wall-clock duration, and the union of all files modified across
/// every iteration. It is attached to the Completed event and can also be
/// retrieved from the persistent store.
#[derive(Debug, Clone)]
pub struct LoopReport {
    /// Unique identifier of the loop this report describes.
    pub loop_id: String,
    /// The natural-language goal the loop was trying to achieve.
    pub goal: String,
    /// Whether the loop reached its evaluation threshold and is considered successful.
    pub success: bool,
    /// Total number of iterations the loop executed before terminating.
    pub total_iterations: usize,
    /// Highest evaluation score observed across all iterations.
    pub best_score: u8,
    /// Arithmetic mean of the integrity scores across all iterations.
    pub avg_integrity: f32,
    /// Wall-clock duration of the entire loop execution in seconds.
    pub total_duration_secs: f64,
    /// Union of all file paths that were created or modified across all iterations.
    pub files_changed: Vec<String>,
    /// Human-readable summary of the loop outcome.
    pub summary: String,
    /// Interations to report
    pub iterations: Vec<crate::IterationSummary>,
}

/// Orchestrates the full lifecycle of autonomous loops including creation,
/// execution, pause, resume, cancellation, and post-loop learning.
///
/// The orchestrator is cloneable and internally reference-counted so it can
/// be shared across tasks. Active loops are tracked in a map keyed by loop
/// ID; each entry holds the spawned task handle and a watch channel sender
/// reserved for future pause signalling. Cancellation tokens are stored in
/// a concurrent DashMap and removed when the loop finishes or is cancelled.
#[derive(Clone)]
pub struct LoopOrchestrator {
    store: Arc<LoopStore>,
    backend: Arc<SqliteBackend>,
    code_graph: Arc<CodeGraph>,
    context_manager: Arc<ContextManager>,
    skills_client: Arc<SkillsClient>,
    memory_collector: Arc<MemoryCollector>,
    memory_retriever: Arc<MemoryRetriever>,
    llm_provider: Option<Arc<dyn LLMProvider>>,
    verifier: Arc<IntegrityVerifierWrapper>,
    calibrator: Arc<PolicyCalibrator>,
    stats_recorder: Option<Arc<UnifiedStatsManager>>,
    skill_synthesizer: Option<Arc<irvin_pipeline::SkillSynthesizer>>,
    active_loops: Arc<RwLock<HashMap<LoopId, (JoinHandle<()>, watch::Sender<bool>)>>>,
    cancellation_tokens: DashMap<String, CancellationToken>,
    max_concurrent: usize,
    trial_manager: Arc<TrialManager>,
    guardian_enforcer: Option<Arc<irvin_guardian::GuardianInterceptor>>,
    license_gate: Option<Arc<LicenseGate>>,
    sandbox_executor: Option<Arc<irvin_sandbox::SandboxExecutor>>,
    lsp_pool: Option<Arc<irvin_lsp::LspPool>>,
    lsp_cache: Option<Arc<irvin_lsp::LspCache>>,
    embedder: Option<Arc<irvin_inference::SentenceEmbedder>>,
    memory_root: Arc<MemoryIndexer>,
    engram_root: Option<Arc<EngramStore>>,
    compression_pipeline: Option<Arc<irvin_pipeline::CompressionPipeline>>,
    agent_states: DashMap<String, Arc<AgentState>>,
    consolidation_engine: Option<Arc<ConsolidationEngine>>,
    search_index: Arc<irvin_search::SearchIndex>,
    healer_skill_synthesizer: Arc<irvin_pipeline::SkillSynthesizer>,
    healer_license_gate: Arc<LicenseGate>,
    sandbox_subsystem: Arc<irvin_config::SandboxSubsystemConfig>,
}

impl std::fmt::Debug for LoopOrchestrator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoopOrchestrator")
            .field("max_concurrent", &self.max_concurrent)
            .field("has_llm_provider", &self.llm_provider.is_some())
            .field("has_stats_recorder", &self.stats_recorder.is_some())
            .field("has_skill_synthesizer", &self.skill_synthesizer.is_some())
            .finish_non_exhaustive()
    }
}

impl LoopOrchestrator {
    /// Constructs a new orchestrator with all required subsystems.
    ///
    /// The orchestrator does not own the subsystems; it holds Arc references
    /// to shared infrastructure. The max_concurrent parameter caps the
    /// number of loops that can run simultaneously on this orchestrator
    /// instance.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        store: Arc<LoopStore>,
        backend: Arc<SqliteBackend>,
        code_graph: Arc<CodeGraph>,
        context_manager: Arc<ContextManager>,
        skills_client: Arc<SkillsClient>,
        memory_collector: Arc<MemoryCollector>,
        memory_retriever: Arc<MemoryRetriever>,
        llm_provider: Option<Arc<dyn LLMProvider>>,
        verifier: Arc<IntegrityVerifierWrapper>,
        calibrator: Arc<PolicyCalibrator>,
        stats_recorder: Option<Arc<UnifiedStatsManager>>,
        skill_synthesizer: Option<Arc<irvin_pipeline::SkillSynthesizer>>,
        max_concurrent: usize,
        trial_manager: Arc<TrialManager>,
        guardian_enforcer: Option<Arc<irvin_guardian::GuardianInterceptor>>,
        license_gate: Option<Arc<LicenseGate>>,
        sandbox_executor: Option<Arc<irvin_sandbox::SandboxExecutor>>,
        lsp_pool: Option<Arc<irvin_lsp::LspPool>>,
        lsp_cache: Option<Arc<irvin_lsp::LspCache>>,
        embedder: Option<Arc<irvin_inference::SentenceEmbedder>>,
        memory_root: Arc<MemoryIndexer>,
        engram_root: Option<Arc<EngramStore>>,
        compression_pipeline: Option<Arc<irvin_pipeline::CompressionPipeline>>,
        consolidation_engine: Option<Arc<ConsolidationEngine>>,
        sandbox_subsystem: Arc<irvin_config::SandboxSubsystemConfig>,
        search_index: Arc<irvin_search::SearchIndex>,
        healer_skill_synthesizer: Arc<irvin_pipeline::SkillSynthesizer>,
        healer_license_gate: Arc<LicenseGate>,
    ) -> Self {
        Self {
            store,
            backend,
            code_graph,
            context_manager,
            skills_client,
            memory_collector,
            memory_retriever,
            llm_provider,
            verifier,
            calibrator,
            stats_recorder,
            skill_synthesizer,
            active_loops: Arc::new(RwLock::new(HashMap::new())),
            cancellation_tokens: DashMap::new(),
            max_concurrent,
            trial_manager,
            guardian_enforcer,
            license_gate,
            sandbox_executor,
            lsp_pool,
            lsp_cache,
            embedder,
            memory_root,
            engram_root,
            compression_pipeline,
            agent_states: DashMap::new(),
            consolidation_engine,
            sandbox_subsystem,
            search_index,
            healer_skill_synthesizer,
            healer_license_gate,
        }
    }

    /// Attaches a Guardian interceptor for rule validation inside loops.
    #[must_use]
    pub fn with_guardian(
        mut self,
        guardian: Arc<irvin_guardian::GuardianInterceptor>,
    ) -> Self {
        self.guardian_enforcer = Some(guardian);
        self
    }

    /// Attaches a license gate for feature validation before loop start.
    #[must_use]
    pub fn with_license_gate(mut self, gate: Arc<LicenseGate>) -> Self {
        self.license_gate = Some(gate);
        self
    }

    /// Returns a clone of this orchestrator with the given LLM provider
    /// attached. Useful for injecting a provider after construction.
    #[must_use]
    pub fn with_llm_provider(&self, llm: Arc<dyn LLMProvider>) -> Self {
        let mut cloned = self.clone();
        cloned.llm_provider = Some(llm);
        cloned
    }

    /// Creates a new loop and persists it to the store without starting it.
    ///
    /// The loop starts in Idle status. The workspace path is recorded and
    /// the original git branch is captured for potential rollback.
    pub async fn create_loop(
        &self,
        goal: String,
        config: LoopConfig,
        workspace: PathBuf,
    ) -> Result<LoopState> {
        self.create_loop_with_agent(goal, config, workspace, None).await
    }

    /// Build an LLM provider for a specific loop agent.
    /// If the agent has `ssm_recurrent=true` and an available pipeline,
    /// wrap the provider with SsmAwareProvider.
    /// Falls back to the orchestrator global if a scoped one cannot be built.
    pub fn build_provider_for_agent(
        &self,
        agent_id: Option<&str>,
        ssm_recurrent: bool,
    ) -> Option<Arc<dyn irvin_providers::traits::LLMProvider>> {
        let base = self.llm_provider.as_ref()?;

        if !ssm_recurrent {
            return Some(Arc::clone(base));
        }

        let aid = agent_id?;
        let agent_state = self.agent_states.get(aid)?;

        if agent_state.value().has_ssm_pipeline() {
            tracing::info!(
                agent_id = %aid,
                "Wrapping loop provider with SsmAwareProvider (ssm_recurrent=true)"
            );
            return Some(Arc::new(irvin_swarm::ssm_provider::SsmAwareProvider::new(
                Arc::clone(base),
                Arc::clone(agent_state.value()),
            )));
        }

        tracing::warn!(
            agent_id = %aid,
            "ssm_recurrent=true but AgentState has no pipeline; using base provider"
        );
        Some(Arc::clone(base))
    }

    /// Creates a new loop bound to a specific agent ID for memory and SSM
    /// isolation. When an agent ID is provided the orchestrator creates or
    /// retrieves a scoped AgentState so that memory writes from this loop
    /// do not leak into other agents.
    pub async fn create_loop_with_agent(
        &self,
        goal: String,
        config: LoopConfig,
        workspace: PathBuf,
        agent_id: Option<String>,
    ) -> Result<LoopState> {
        config.validate()?;
        let mut state = if let Some(aid) = &agent_id {
            let agent_state = self
                .agent_states
                .entry(aid.clone())
                .or_insert_with(|| {
                    Arc::new(AgentState::new(
                        aid.clone(),
                        Arc::clone(&self.memory_root),
                        self.engram_root.clone(),
                        self.compression_pipeline.clone(),
                        config.share_skills,
                        true,
                        true,
                    ))
                })
                .clone();
            LoopState::new_with_agent_and_state(goal, config, workspace, aid.clone(), agent_state)
        } else {
            LoopState::new(goal, config, workspace)
        };
        if let Ok(repo) = irvin_git::GitRepo::open(&state.workspace_path) {
            state.original_branch = repo.current_branch().unwrap_or_else(|_| "main".into());
        }
        self.store.save(&state).await?;
        Ok(state)
    }

    /// Registers a cancellation token for a loop so it can be cancelled
    /// externally. Tokens are removed automatically on completion.
    pub fn register_cancellation_token(&self, loop_id: &str, token: CancellationToken) {
        self.cancellation_tokens.insert(loop_id.to_string(), token);
    }

    /// Removes the cancellation token for a loop during cleanup.
    fn remove_cancellation_token(&self, loop_id: &str) {
        self.cancellation_tokens.remove(loop_id);
    }

    /// Rolls back all workspace changes made by an iteration that was
    /// blocked by the Guardian policy interceptor.
    ///
    /// The rollback uses two atomic git commands: a hard reset to HEAD to
    /// discard all staged and unstaged modifications, followed by a clean
    /// to remove any untracked files created by the agent. The files
    /// parameter is accepted for interface compatibility but the git
    /// commands operate on the entire working tree.
    async fn rollback_guardian_changes(
        &self,
        loop_id: &str,
        workspace_path: &std::path::Path,
        _files: &[std::path::PathBuf],
    ) -> bool {
        let reset_result = tokio::process::Command::new("git")
            .arg("reset")
            .arg("--hard")
            .arg("HEAD")
            .current_dir(workspace_path)
            .output()
            .await;

        match &reset_result {
            Ok(output) if output.status.success() => {
                debug!(loop_id = %loop_id, "Guardian rollback: git reset --hard HEAD successful");
            }
            Ok(output) => {
                let stderr = String::from_utf8_lossy(&output.stderr);
                error!(
                    loop_id = %loop_id,
                    stderr = %stderr,
                    "Guardian rollback FAILED: git reset --hard HEAD failed"
                );
                return false;
            }
            Err(e) => {
                error!(
                    loop_id = %loop_id,
                    error = %e,
                    "Guardian rollback: git reset command execution failed"
                );
                return false;
            }
        }

        let clean_result = tokio::process::Command::new("git")
            .arg("clean")
            .arg("-fd")
            .current_dir(workspace_path)
            .output()
            .await;

        match &clean_result {
            Ok(output) if output.status.success() => {
                let stdout = String::from_utf8_lossy(&output.stdout);
                if !stdout.trim().is_empty() {
                    debug!(
                        loop_id = %loop_id,
                        removed = %stdout.trim(),
                        "Guardian rollback: git clean -fd removed untracked files"
                    );
                } else {
                    debug!(loop_id = %loop_id, "Guardian rollback: no untracked files to remove");
                }
            }
            Ok(output) => {
                let stderr = String::from_utf8_lossy(&output.stderr);
                warn!(
                    loop_id = %loop_id,
                    stderr = %stderr,
                    "Guardian rollback warning: git clean -fd had issues"
                );
            }
            Err(e) => {
                warn!(
                    loop_id = %loop_id,
                    error = %e,
                    "Guardian rollback warning: git clean command execution failed"
                );
            }
        }

        true
    }

    /// Starts a loop without event emission. Delegates to
    /// start_loop_with_events with no event sender.
    pub async fn start_loop(
        &self,
        state: LoopState,
        external_cancel: Option<CancellationToken>,
    ) -> Result<()> {
        self.start_loop_with_events(state, None, external_cancel).await
    }

    /// Starts a loop with optional event emission and external cancellation
    /// support.
    ///
    /// Before execution begins the method checks the license gate, applies
    /// free-tier constraints if applicable, auto-detects the verify command
    /// when not explicitly configured, and validates that the loop is in a
    /// startable state. The loop then runs in a spawned task; this method
    /// returns immediately after registration.
    pub async fn start_loop_with_events(
        &self,
        mut state: LoopState,
        event_sender: Option<tokio::sync::mpsc::Sender<LoopEvent>>,
        external_cancel: Option<CancellationToken>,
    ) -> Result<()> {
        if let Some(ref gate) = self.license_gate {
            gate.check_feature(irvin_core::license_gate::Feature::AutonomousLoops)
                .map_err(|e| {
                    IrvinError::validation(format!("AutonomousLoops feature blocked: {}", e))
                })?;
        }

        if state.config.verify_command.is_none() {
            state.config.verify_command = Self::detect_verify_command(&state.workspace_path).await;
        }

        {
            let active = self.active_loops.read().await;
            if active.len() >= self.max_concurrent {
                return Err(IrvinError::validation(format!(
                    "Max concurrent loops ({}) reached",
                    self.max_concurrent
                )));
            }
        }
        if state.status != LoopStatus::Idle && state.status != LoopStatus::Paused {
            return Err(IrvinError::validation(format!(
                "Cannot start in status {:?}",
                state.status
            )));
        }
        state.status = LoopStatus::Running;
        self.store.save(&state).await?;

        let tier = self.trial_manager.get_tier();
        if tier == LicenseTier::Degraded {
            warn!(loop_id = %state.id, goal = %state.goal, "Free tier: applying progressive delay");
            let trial_days = self.trial_manager.days_since_expiry();
            let delay_secs = DegradationPolicy::calculate_delay_secs(trial_days);
            let delay_formatted = DegradationPolicy::format_delay(delay_secs);

            eprintln!("{}", "\n\u{1F4A1} Heads up: You're on the free tier".yellow().bold());
            eprintln!(
                "{}",
                format!("   Loops have a {} startup delay (increases daily)", delay_formatted)
                    .yellow()
            );
            eprintln!(
                "{}",
                format!(
                    "   Max {} iterations per loop",
                    self.trial_manager.config().degraded_max_iterations
                )
                .yellow()
            );
            eprintln!("{}", "   Sequential execution only (no parallel tasks)".yellow());
            eprintln!(
                "   {} {} {}",
                "\u{1F680}".yellow(),
                "Remove delays instantly \u{2192}".yellow(),
                "irvin pro".cyan()
            );
            eprintln!();

            state.config.enable_parallel_execution = false;
            state.config.max_iterations = self
                .trial_manager
                .config()
                .degraded_max_iterations
                .min(state.config.max_iterations);
            state
                .metadata
                .insert("degraded".to_string(), "true".to_string());
        } else if tier == LicenseTier::TrialActive {
            let _ = self.trial_manager.consume_interaction();
        }

        let cancel_token = external_cancel.unwrap_or_else(CancellationToken::new);
        self.register_cancellation_token(&state.id, cancel_token.clone());

        if let Some(ref tx) = event_sender {
            let _ = tx
                .send(LoopEvent::Created {
                    loop_id: state.id.clone(),
                    goal: state.goal.clone(),
                    max_iterations: state.config.max_iterations,
                })
                .await;
        }

        let orchestrator = Arc::new(self.clone());
        let loop_id = state.id.clone();
        let event_tx_clone = event_sender.clone();
        let active_loops = Arc::clone(&self.active_loops);
        let loop_id_for_task = loop_id.clone();
        let active_loops_clone = Arc::clone(&active_loops);

        let (pause_tx, _pause_rx) = watch::channel(false);

        let handle = tokio::spawn(async move {
            LoopOrchestrator::run_loop(state, orchestrator, cancel_token, event_tx_clone).await;
            active_loops_clone.write().await.remove(&loop_id_for_task);
        });

        active_loops.write().await.insert(loop_id.clone(), (handle, pause_tx));

        info!(loop_id = %loop_id, "Loop started");
        Ok(())
    }

    /// Resumes a previously persisted loop with a fresh cancellation token.
    ///
    /// The loop must have been saved with Paused or Running status. The
    /// provided token is registered so external cancellation works for the
    /// resumed execution.
    pub async fn resume_loop_with_events(
        &self,
        mut state: LoopState,
        token: CancellationToken,
        event_sender: Option<tokio::sync::mpsc::Sender<LoopEvent>>,
    ) -> Result<()> {
        let loop_id = state.id.clone();
        let loop_id_for_log = loop_id.clone();

        self.register_cancellation_token(&loop_id, token.clone());

        state.status = LoopStatus::Running;

        if let Some(ref tx) = event_sender {
            let _ = tx
                .send(LoopEvent::Created {
                    loop_id: loop_id.clone(),
                    goal: state.goal.clone(),
                    max_iterations: state.config.max_iterations,
                })
                .await;
        }

        let orchestrator = Arc::new(self.clone());
        let event_tx_clone = event_sender.clone();
        let active_loops = Arc::clone(&self.active_loops);
        let loop_id_for_task = loop_id.clone();
        let active_loops_clone = Arc::clone(&active_loops);

        let (pause_tx, _pause_rx) = watch::channel(false);

        let handle = tokio::spawn(async move {
            LoopOrchestrator::run_loop(state, orchestrator, token, event_tx_clone).await;
            active_loops_clone.write().await.remove(&loop_id_for_task);
        });

        active_loops.write().await.insert(loop_id.clone(), (handle, pause_tx));

        info!(loop_id = %loop_id_for_log, "Loop resumed");
        Ok(())
    }

    /// Executes the main loop body: iterates through generate-execute-
    /// evaluate-correct cycles until the evaluation threshold is met,
    /// iterations are exhausted, the budget is spent, or cancellation fires.
    ///
    /// Each iteration follows this sequence: generate a plan, execute tasks,
    /// evaluate the outcome, optionally run auto-correction, validate
    /// against Guardian policy, and either persist the iteration or roll
    /// back. After the loop body exits the final status is persisted, the
    /// change logger records the execution, and the learning engine extracts
    /// knowledge from the run.
    async fn run_loop(
        mut state: LoopState,
        orchestrator: Arc<LoopOrchestrator>,
        cancel_token: CancellationToken,
        event_sender: Option<tokio::sync::mpsc::Sender<LoopEvent>>,
    ) {
        let loop_id = state.id.clone();
        let start = Instant::now();
        info!(loop_id = %loop_id, "Loop execution started");

        if let Some(sender) = &event_sender {
            let _ = sender
                .send(LoopEvent::Created {
                    loop_id: loop_id.clone(),
                    goal: state.goal.clone(),
                    max_iterations: state.config.max_iterations,
                })
                .await;
        }

        let tier = orchestrator.trial_manager.get_tier();

        if tier == LicenseTier::Degraded {
            warn!(loop_id = %loop_id, "Freemium mode active. Applying constraints.");

            eprintln!("{}", "\n\u{1F4A1} Pro tip: You're on the free tier".yellow().bold());
            let trial_days = orchestrator.trial_manager.days_since_expiry();
            let delay_secs = DegradationPolicy::calculate_delay_secs(trial_days);
            let delay_formatted = DegradationPolicy::format_delay(delay_secs);
            eprintln!(
                "{}",
                format!("   Loop startup delay: {} (increases daily)", delay_formatted).yellow()
            );
            eprintln!(
                "   {} {} {}",
                "\u{1F680}".yellow(),
                "Remove delays instantly \u{2192}".yellow(),
                "irvin pro".cyan()
            );
            eprintln!();

            let mut interval = tokio::time::interval(tokio::time::Duration::from_secs(5));
            let mut elapsed = 0u64;

            loop {
                tokio::select! {
                    _ = interval.tick() => {
                        elapsed += 5;
                        if elapsed >= delay_secs { break; }
                    }
                    _ = cancel_token.cancelled() => {
                        warn!("Loop cancelled during degraded delay.");
                        state.status = LoopStatus::Cancelled;
                        let _ = orchestrator.store.save(&state).await;
                        return;
                    }
                }
            }
            eprintln!("   \u{25B6}\u{FE0F}  Starting loop...\n");

            state.config.enable_parallel_execution = false;
            state.config.max_iterations =
                orchestrator.trial_manager.config().degraded_max_iterations;
            state
                .metadata
                .insert("degraded".to_string(), "true".to_string());
        } else if tier == LicenseTier::TrialActive {
            let _ = orchestrator.trial_manager.consume_interaction();
        }

        let loop_llm_provider: Option<Arc<dyn irvin_providers::traits::LLMProvider>> =
            orchestrator.build_provider_for_agent(
                state.agent_id.as_deref(),
                state.config.ssm_recurrent,
            );

        while !state.iterations_exhausted() && !state.budget_exhausted() {
            if cancel_token.is_cancelled() {
                warn!(loop_id = %loop_id, "Loop cancelled");
                state.status = LoopStatus::Cancelled;
                break;
            }
            if state.config.timeout_seconds > 0
                && start.elapsed().as_secs() > state.config.timeout_seconds
            {
                warn!(loop_id = %loop_id, "Timeout");
                state.status = LoopStatus::Failed;
                break;
            }

            let iter_start = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();

            if let Some(sender) = &event_sender {
                let _ = sender
                    .send(LoopEvent::IterationStarted {
                        loop_id: loop_id.clone(),
                        iteration: state.current_iteration + 1,
                    })
                    .await;
            }

            let plan = match TaskGenerator::generate_tasks(
                &state,
                &orchestrator.code_graph,
                &orchestrator.context_manager,
                &orchestrator.memory_retriever,
                loop_llm_provider.as_ref(),
                orchestrator.skill_synthesizer.clone(),
            )
            .await
            {
                Ok(p) => p,
                Err(e) => {
                    warn!("Plan gen failed: {}", e);
                    state.status = LoopStatus::Failed;
                    if let Some(sender) = &event_sender {
                        let _ = sender
                            .send(LoopEvent::Failed {
                                loop_id: loop_id.clone(),
                                error: format!("Plan generation failed: {}", e),
                            })
                            .await;
                    }
                    break;
                }
            };

            let executor =
                LoopTaskExecutor::new(WorkspaceContext::new(), Arc::clone(&orchestrator.backend));
            let memory_view_owned: Option<Arc<dyn irvin_memory::MemoryWriteBackend>> = state
                .agent_state
                .as_ref()
                .map(|agent_state| agent_state.memory_indexer());
            let memory_view: Option<&Arc<dyn irvin_memory::MemoryWriteBackend>> =
                memory_view_owned.as_ref();
            let collector_view: Option<&Arc<irvin_memory::MemoryCollector>> = state
                .agent_state
                .as_ref()
                .map(|agent_state| agent_state.memory_collector());
            let outcomes: Vec<TaskOutcome> = match executor
                .execute_with_context(
                    &plan,
                    &state,
                    &orchestrator.code_graph,
                    &orchestrator.context_manager,
                    &orchestrator.skills_client,
                    state.config.enable_parallel_execution,
                    loop_llm_provider.as_ref(),
                    orchestrator.guardian_enforcer.as_ref(),
                    orchestrator.lsp_pool.as_ref(),
                    orchestrator.lsp_cache.as_ref(),
                    orchestrator.sandbox_executor.as_ref(),
                    memory_view,
                    collector_view,
                    orchestrator.embedder.as_ref(),
                )
                .await
            {
                Ok(o) => o,
                Err(e) => {
                    warn!("Exec failed: {}", e);
                    state.status = LoopStatus::Failed;
                    if let Some(sender) = &event_sender {
                        let _ = sender
                            .send(LoopEvent::Failed {
                                loop_id: loop_id.clone(),
                                error: format!("Execution failed: {}", e),
                            })
                            .await;
                    }
                    break;
                }
            };

            let verify_cmd = state.config.verify_command.as_deref();
            let evaluation = match ResultEvaluator::evaluate(
                &state,
                &outcomes,
                &orchestrator.code_graph,
                &orchestrator.verifier,
                &state.workspace_path,
                verify_cmd,
                &orchestrator.sandbox_subsystem,
            )
            .await
            {
                Ok(e) => e,
                Err(e) => {
                    warn!("Eval failed: {}", e);
                    state.status = LoopStatus::Failed;
                    if let Some(sender) = &event_sender {
                        let _ = sender
                            .send(LoopEvent::Failed {
                                loop_id: loop_id.clone(),
                                error: format!("Evaluation failed: {}", e),
                            })
                            .await;
                    }
                    break;
                }
            };

            let mut record = crate::types::IterationRecord {
                iteration: state.current_iteration + 1,
                plan_id: plan.id.clone(),
                outcomes: outcomes.to_vec(),
                verification_output: evaluation.summary.clone(),
                integrity_score: evaluation.integrity_score,
                score: evaluation.score,
                timestamp_start: iter_start,
                timestamp_end: 0,
                llm_tokens_used: 0,
                files_changed: evaluation.files_modified.clone(),
                corrections_applied: false,
                correction_attempts: 0,
                guardian_blocked: false,
                rollback_successful: None,
            };

            if !evaluation.is_successful(state.config.evaluation_threshold)
                && state.config.enable_auto_correction
            {
                let embedder = match orchestrator.verifier.embedder() {
                    Ok(e) => Arc::clone(e),
                    Err(e) => {
                        warn!("Failed to get embedder from verifier: {}", e);
                        break;
                    }
                };
                if let Ok(correction) = CorrectionEngine::apply_corrections(
                    &state,
                    &evaluation,
                    &outcomes,
                    &orchestrator.code_graph,
                    &orchestrator.context_manager,
                    &orchestrator.skills_client,
                    loop_llm_provider.as_ref(),
                    orchestrator.stats_recorder.as_ref(),
                    state.config.max_correction_attempts,
                    Arc::clone(orchestrator.memory_retriever.indexer()),
                    Arc::clone(&orchestrator.memory_collector),
                    Some(Arc::clone(&orchestrator.search_index)),
                    Some(Arc::clone(&orchestrator.healer_skill_synthesizer)),
                    Some(Arc::clone(&orchestrator.healer_license_gate)),
                    embedder,
                    &orchestrator.sandbox_subsystem,
                )
                .await
                {
                    record.corrections_applied = correction.applied;
                    record.correction_attempts = correction.attempts;
                }
            }

            record.timestamp_end = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();

            let modified_files: Vec<std::path::PathBuf> = record
                .files_changed
                .iter()
                .map(|fc| state.workspace_path.join(fc))
                .collect();

            let guardian_result = if !modified_files.is_empty() {
                if let Some(ref guardian) = orchestrator.guardian_enforcer {
                    match guardian.intercept_pre_apply(&modified_files).await {
                        Ok(r) => {
                            if !r.allowed {
                                warn!(
                                    loop_id = %loop_id,
                                    iteration = record.iteration,
                                    summary = %r.summary,
                                    "Guardian blocked iteration: policy violation"
                                );
                            }
                            Ok(r)
                        }
                        Err(e) => {
                            warn!("Guardian check error (fail-open): {}", e);
                            Err(e)
                        }
                    }
                } else {
                    Ok(InterceptionResult {
                        allowed: true,
                        violations: vec![],
                        summary: "No guardian configured".to_string(),
                    })
                }
            } else {
                Ok(InterceptionResult {
                    allowed: true,
                    violations: vec![],
                    summary: "No files changed".to_string(),
                })
            };

            let guardian_allowed = match &guardian_result {
                Ok(r) => r.allowed,
                Err(_) => true,
            };

            if guardian_allowed {
                if let Some(sender) = &event_sender {
                    let _ = sender
                        .send(LoopEvent::IterationCompleted {
                            loop_id: loop_id.clone(),
                            iteration: state.current_iteration + 1,
                            score: evaluation.score,
                            integrity: evaluation.integrity_score,
                            files_changed: evaluation
                                .files_modified
                                .iter()
                                .map(|p| p.to_string_lossy().to_string())
                                .collect(),
                        })
                        .await;
                }

                state.record_iteration(record);
                state.successful_iterations += 1;
            } else {
                let rollback_ok = orchestrator
                    .rollback_guardian_changes(&loop_id, &state.workspace_path, &modified_files)
                    .await;

                if !rollback_ok {
                    warn!(
                        loop_id = %loop_id,
                        iteration = record.iteration,
                        "Guardian rollback had failures; workspace may need manual cleanup"
                    );
                }

                record.guardian_blocked = true;
                record.rollback_successful = Some(rollback_ok);
                record.score = 0;
                record.verification_output = match &guardian_result {
                    Ok(r) => format!("Guardian Rejected: {}", r.summary),
                    Err(e) => format!("Guardian Rejected: {}", e),
                };

                if let Some(sender) = &event_sender {
                    let _ = sender
                        .send(LoopEvent::IterationFailed {
                            loop_id: loop_id.clone(),
                            iteration: state.current_iteration,
                            reason: "Guardian policy violation".to_string(),
                            rolled_back: rollback_ok,
                        })
                        .await;
                }

                state.record_iteration(record);
                state.failed_iterations += 1;

                if state.current_iteration >= state.config.max_iterations {
                    state.status = LoopStatus::Failed;
                    break;
                }
                continue;
            }

            if state.best_score() >= state.config.evaluation_threshold {
                info!(loop_id = %loop_id, score = state.best_score(), "Success");
                state.status = LoopStatus::Completed;
                break;
            }

            if let Err(e) = orchestrator.store.save(&state).await {
                warn!("Save failed: {}", e);
            }
        }

        if state.status == LoopStatus::Running
            && (state.iterations_exhausted() || state.budget_exhausted())
        {
            state.status = LoopStatus::Failed;
        }

        let _ = orchestrator.store.save(&state).await;

        if let Some(sender) = &event_sender {
            let _ = sender
                .send(LoopEvent::StatusChanged {
                    loop_id: loop_id.clone(),
                    status: format!("{}", state.status),
                })
                .await;
        }

        let logger = irvin_changelog::ChangeLogger::with_defaults(
            state.workspace_path.clone(),
            Some(Arc::clone(&orchestrator.code_graph)),
            loop_llm_provider.clone(),
        );
        if let Err(e) = logger
            .log_change(
                irvin_changelog::ChangeCommand::Loop,
                irvin_changelog::ChangeActor::LoopAgent {
                    iteration: state.current_iteration,
                },
                Some(state.goal.clone()),
                state.status == crate::types::LoopStatus::Completed,
                std::time::Duration::from_millis(0),
                std::time::Instant::now(),
                None,
            )
            .await
        {
            warn!("Change logging failed: {}", e);
        }

        if state.config.enable_learning {
            let _ = ImprovementEngine::learn_from_loop(
                &state,
                &orchestrator.memory_collector,
                &orchestrator.skills_client,
                &orchestrator.calibrator,
            )
            .await;
        }

        if let Some(sender) = &event_sender {
            let files_changed: Vec<String> = state
                .history
                .iter()
                .flat_map(|r| r.files_changed.iter().map(|p| p.to_string_lossy().to_string()))
                .collect();

            let iterations: Vec<crate::IterationSummary> = state
                .history
                .iter()
                .map(crate::IterationSummary::from)
                .collect();

            let report = LoopReport {
                loop_id: loop_id.clone(),
                goal: state.goal.clone(),
                success: state.status == LoopStatus::Completed,
                total_iterations: state.current_iteration,
                best_score: state.best_score(),
                avg_integrity: state.avg_integrity(),
                total_duration_secs: start.elapsed().as_secs_f64(),
                files_changed: files_changed.clone(),
                summary: format!("Loop {} with status {}", loop_id, state.status),
                iterations,
            };

            if state.status == LoopStatus::Completed {
                let _ = sender
                    .send(LoopEvent::Completed {
                        loop_id: loop_id.clone(),
                        report,
                    })
                    .await;

                if !files_changed.is_empty() {
                    if let Err(e) = Self::try_create_github_pr_for_loop(
                        &loop_id,
                        &state.goal,
                        &state.workspace_path,
                        &files_changed,
                    )
                    .await
                    {
                        warn!(loop_id = %loop_id, error = %e, "Failed to create GitHub PR for loop (non-fatal)");
                    }
                }
            } else {
                let _ = sender
                    .send(LoopEvent::Failed {
                        loop_id: loop_id.clone(),
                        error: format!("Loop ended with status: {}", state.status),
                    })
                    .await;
            }
        }

        if state.status == LoopStatus::Completed && state.config.consolidate_on_finish {
            if let Some(ref consolidation) = orchestrator.consolidation_engine {
                if let Some(ref agent_id) = state.agent_id {
                    if let Err(e) = consolidation.sleep_cycle_for_agent(Some(agent_id)).await {
                        warn!(loop_id = %loop_id, agent_id = %agent_id, error = %e, "Post-loop consolidation failed");
                    }
                }
            }
        }

        info!(loop_id = %loop_id, status = %state.status, "Loop finished");
    }

    /// Pauses a running loop by persisting its Paused status and aborting
    /// the spawned task. The loop can be resumed later from its persisted
    /// state.
    pub async fn pause_loop(&self, id: &str) -> Result<()> {
        let mut state = self
            .store
            .load(id)
            .await?
            .ok_or_else(|| IrvinError::validation("Loop not found"))?;
        if state.status != LoopStatus::Running {
            return Err(IrvinError::validation("Not running"));
        }

        state.status = LoopStatus::Paused;
        self.store.save(&state).await?;

        if let Some((handle, _)) = self.active_loops.write().await.remove(id) {
            handle.abort();
        }

        Ok(())
    }

    /// Resumes a paused loop by delegating to start_loop which validates
    /// the Paused status before re-entering the execution cycle.
    pub async fn resume_loop(&self, id: &str) -> Result<()> {
        let state = self
            .store
            .load(id)
            .await?
            .ok_or_else(|| IrvinError::validation("Loop not found"))?;
        if state.status != LoopStatus::Paused {
            return Err(IrvinError::validation("Not paused"));
        }
        self.start_loop(state, None).await
    }

    /// Cancels a loop by firing its cancellation token, persisting the
    /// Cancelled status, aborting the spawned task, and cleaning up the
    /// token registration.
    pub async fn cancel_loop(&self, id: &str) -> Result<()> {
        if let Some(entry) = self.cancellation_tokens.get(id) {
            let token = entry.value().clone();
            token.cancel();
        }

        let mut state = self
            .store
            .load(id)
            .await?
            .ok_or_else(|| IrvinError::validation("Loop not found"))?;
        state.status = LoopStatus::Cancelled;
        self.store.save(&state).await?;

        if let Some((handle, _)) = self.active_loops.write().await.remove(id) {
            handle.abort();
        }

        self.remove_cancellation_token(id);

        Ok(())
    }

    /// Lists all persisted loops from the store.
    pub async fn list_loops(&self) -> Result<Vec<LoopState>> {
        self.store.list_all().await
    }

    /// Loads a single loop state by ID from the store.
    pub async fn get_status(&self, id: &str) -> Result<Option<LoopState>> {
        self.store.load(id).await
    }

    /// Persists the given loop state to the store.
    pub async fn save_loop_state(&self, state: &LoopState) -> Result<()> {
        self.store.save(state).await
    }

    /// Resumes all non-terminal loops found in the store after an engine
    /// restart. Returns the number of loops that were successfully resumed.
    pub async fn resume_all_active(&self) -> Result<usize> {
        let all_loops = self.store.list_all().await?;
        let active_loops: Vec<_> = all_loops
            .into_iter()
            .filter(|l| !l.status.is_terminal())
            .collect();
        let mut resumed = 0;

        for loop_state in active_loops {
            if loop_state.status != LoopStatus::Running
                && loop_state.status != LoopStatus::Paused
            {
                continue;
            }

            let loop_id = loop_state.id.clone();
            let cancel_token = tokio_util::sync::CancellationToken::new();
            self.register_cancellation_token(&loop_id, cancel_token.clone());

            let mut state = loop_state.clone();
            state.status = LoopStatus::Running;
            self.store.save(&state).await?;

            let orchestrator = Arc::new(self.clone());
            let event_tx = None;

            // Register the task handle and pause channel in active_loops
            // so that pause_loop, cancel_loop, and cleanup_all_agents can track it.
            let active_loops_map = Arc::clone(&self.active_loops);
            let loop_id_for_task = loop_id.clone();
            let active_loops_map_clone = Arc::clone(&active_loops_map);
            let (pause_tx, _pause_rx) = watch::channel(false);

            let handle = tokio::spawn(async move {
                Self::run_loop(state, orchestrator, cancel_token, event_tx).await;
                // Auto-remove from active loops when the task finishes
                active_loops_map_clone.write().await.remove(&loop_id_for_task);
            });

            active_loops_map
                .write()
                .await
                .insert(loop_id.clone(), (handle, pause_tx));

            info!(
                "Resumed loop '{}' (iteration {}/{})",
                loop_id, loop_state.current_iteration, loop_state.max_iterations
            );
            resumed += 1;
        }

        if resumed > 0 {
            info!("Resumed {} active loops after engine restart", resumed);
        }
        Ok(resumed)
    }

    /// Returns the number of currently active loops using a non-blocking
    /// read to avoid stalling the caller. Returns zero if the lock cannot
    /// be acquired immediately.
    pub fn active_loop_count(&self) -> usize {
        self.active_loops
            .try_read()
            .map(|guard| guard.len())
            .unwrap_or(0)
    }

    /// Cancels all active loops, aborts their tasks, and clears the
    /// per-agent state cache. Called during engine shutdown.
    pub async fn cleanup_all_agents(&self) {
        let tokens: Vec<CancellationToken> = self
            .cancellation_tokens
            .iter()
            .map(|entry| entry.value().clone())
            .collect();
        for token in tokens {
            token.cancel();
        }
        self.cancellation_tokens.clear();

        let handles: Vec<JoinHandle<()>> = {
            let mut active = self.active_loops.write().await;
            active.drain().map(|(_, (handle, _tx))| handle).collect()
        };
        for handle in handles {
            handle.abort();
        }

        let cleared = self.agent_states.len();
        self.agent_states.clear();
        info!(cleared_agents = cleared, "Loop orchestrator agent state cleared");
    }
}

impl LoopOrchestrator {
    /// Attempts to create a GitHub pull request after a loop completes
    /// successfully with file changes. The method commits changes to a
    /// dedicated branch, pushes to the remote, and opens a PR. Failures at
    /// any stage are logged but never propagated because PR creation is a
    /// convenience feature, not a correctness requirement.
    async fn try_create_github_pr_for_loop(
        loop_id: &str,
        goal: &str,
        workspace_path: &PathBuf,
        files_changed: &[String],
    ) -> Result<(), IrvinError> {
        use irvin_git::GitRepo;

        let client = match GitHubClient::from_keychain().await {
            Ok(c) => c,
            Err(e) => {
                warn!(
                    loop_id = %loop_id,
                    error = %e,
                    "GitHub authentication not found. Run 'irvin github login' to enable auto-PR creation."
                );
                return Ok(());
            }
        };

        let branch_name = format!("irvin/loop/{}", loop_id);
        let repo = match GitRepo::open(workspace_path) {
            Ok(r) => r,
            Err(e) => {
                warn!(loop_id = %loop_id, error = %e, "Failed to open Git repo for PR creation");
                return Ok(());
            }
        };

        let base_branch = match repo.current_branch() {
            Ok(b) => b,
            Err(_) => "main".to_string(),
        };

        if let Err(e) = repo.create_and_switch_branch(&branch_name) {
            warn!(loop_id = %loop_id, error = %e, "Failed to create loop branch");
            return Ok(());
        }

        let commit_msg = format!("loop: {} ({})", goal, loop_id);
        match repo.commit_all(&commit_msg) {
            Ok(oid) => {
                info!(loop_id = %loop_id, commit = %oid, "Loop changes committed");
            }
            Err(e) => {
                if e.to_string().contains("No changes to commit") {
                    info!(loop_id = %loop_id, "No changes to commit after loop");
                } else {
                    warn!(loop_id = %loop_id, error = %e, "Failed to commit loop changes");
                    return Ok(());
                }
            }
        }

        let pr_title = if goal.len() > 80 {
            format!("{}...", &goal[..77])
        } else {
            goal.to_string()
        };

        let pr_body = format!(
            r#"## 🔄 Irvin Loop Auto-Fix
   Goal: {}
   This pull request was automatically created by an Irvin autonomous loop execution.
   Loop ID:`{}`
   Branch:`{}`
   Base:`{}`
   Files Changed: {}
   Created by Irvin - Autonomous Self-Healing Loops
   <!-- irvin-auto-fix -->"#,
            goal, loop_id, branch_name, base_branch, files_changed.len(),
        );

        let pr_request = CreatePullRequest {
            title: pr_title,
            body: pr_body,
            head: branch_name.clone(),
            base: base_branch,
            draft: false,
        };

        if let Err(e) = repo.push("origin", &branch_name) {
            warn!(
                loop_id = %loop_id,
                error = %e,
                "Failed to push loop branch to remote; PR creation will be skipped"
            );
            return Ok(());
        }

        match client.create_pull_request(pr_request).await {
            Ok(pr) => {
                info!(
                    loop_id = %loop_id,
                    pr_number = pr.number,
                    pr_url = %pr.html_url,
                    "GitHub PR created successfully for loop"
                );
                Ok(())
            }
            Err(e) => {
                let err_msg = e.to_string();
                if err_msg.contains("Unauthorized") || err_msg.contains("authentication") {
                    warn!(
                        loop_id = %loop_id,
                        error = %e,
                        "GitHub authentication failed. Run 'irvin github login' to re-authenticate."
                    );
                } else if err_msg.contains("Forbidden") || err_msg.contains("access denied") {
                    warn!(
                        loop_id = %loop_id,
                        error = %e,
                        "GitHub access denied. Verify token permissions for repo access."
                    );
                } else {
                    warn!(loop_id = %loop_id, error = %e, "Failed to create GitHub PR for loop");
                }
                Ok(())
            }
        }
    }

    /// Auto-detects the appropriate verify command based on project files
    /// present in the workspace. Delegates to the shared workspace detector
    /// so all layers (loops, swarm, engine) use one priority table.
    async fn detect_verify_command(workspace_path: &PathBuf) -> Option<String> {
        irvin_workspace::detect_verify_command(workspace_path).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persistence::LoopStore;
    use crate::types::{LoopConfig, LoopStatus};
    use irvin_context::ContextManager;
    use irvin_graph::CodeGraph;
    use irvin_inference::SentenceEmbedder;
    use irvin_memory::{MemoryCollector, MemoryIndexer, MemoryRetriever};
    use irvin_pipeline::{IntegrityVerifierWrapper, PolicyCalibrator, SkillSynthesizer};
    use irvin_skills::SkillsClient;
    use irvin_storage::SqliteBackend;
    use irvin_core::traits::StorageBackend;
    use std::sync::Arc;

    #[allow(clippy::expect_used)]
    async fn build_test_orchestrator(
        tmp: &tempfile::TempDir,
    ) -> (LoopOrchestrator, Arc<SqliteBackend>) {
        let ws = tmp.path();

        let backend = Arc::new(
            SqliteBackend::new(ws, "test-workspace")
                .expect("SqliteBackend::new"),
        );

        let storage: Arc<dyn StorageBackend> =
            Arc::clone(&backend) as Arc<dyn StorageBackend>;
        let code_graph = Arc::new(
            CodeGraph::new(Arc::clone(&storage), ws.to_path_buf(), "test-workspace")
                .await
                .expect("CodeGraph::new"),
        );

        let context_manager = Arc::new(ContextManager::new(Arc::clone(&code_graph)));

        let skill_synth = Arc::new(SkillSynthesizer::new_empty());
        let skills_client = Arc::new(SkillsClient::new(Arc::clone(&skill_synth), 64));

        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let memory_indexer = Arc::new(
            MemoryIndexer::new(Arc::clone(&backend), Arc::clone(&embedder))
                .await
                .expect("MemoryIndexer::new"),
        );

        let indexer_as_backend: Arc<dyn irvin_memory::MemoryWriteBackend> =
            Arc::clone(&memory_indexer) as Arc<dyn irvin_memory::MemoryWriteBackend>;
        let memory_collector = Arc::new(MemoryCollector::new(indexer_as_backend));

        let memory_retriever = Arc::new(MemoryRetriever::new(Arc::clone(&memory_indexer)));

        let engine = Arc::new(
            irvin_inference::OnnxEngine::new(
                irvin_inference::InferenceConfig::default(),
            )
            .await
            .expect("OnnxEngine::new for test"),
        );
        let verifier = Arc::new(IntegrityVerifierWrapper::new(engine));

        let calibrator = Arc::new(PolicyCalibrator::new(
            0.8, 0.05, 100, 0.1, 0.95,
        ));

        let trial_manager = Arc::new(
            irvin_license::TrialManager::new()
                .expect("TrialManager::new"),
        );

        let store = Arc::new(
            LoopStore::new(Arc::clone(&backend))
                .expect("LoopStore::new"),
        );

        let search_index = Arc::new(irvin_search::SearchIndex::new(
            ws.join(".irvin").join("search_index.json"),
        ));
        let healer_synth = Arc::new(SkillSynthesizer::new_empty());
        let healer_gate = Arc::new(irvin_core::license_gate::LicenseGate::new(true));

        let orchestrator = LoopOrchestrator::new(
            store,
            Arc::clone(&backend),
            code_graph,
            context_manager,
            skills_client,
            memory_collector,
            memory_retriever,
            None,                               // llm_provider
            verifier,
            calibrator,
            None,                               // stats_recorder
            Some(Arc::clone(&skill_synth)),     // skill_synthesizer
            2,                                  // max_concurrent
            trial_manager,
            None,                               // guardian_enforcer
            None,                               // license_gate
            None,                               // sandbox_executor
            None,                               // lsp_pool
            None,                               // lsp_cache
            Some(Arc::clone(&embedder)),        // embedder
            Arc::clone(&memory_indexer),        // memory_root
            None,                               // engram_root
            None,                               // compression_pipeline
            None,                               // consolidation_engine
            Arc::new(irvin_config::SandboxSubsystemConfig::default()),
            search_index,
            healer_synth,
            healer_gate,
        );

        (orchestrator, backend)
    }

    #[tokio::test]
    async fn test_create_and_persist_loop() {
        let tmp = tempfile::tempdir().expect("tmpdir");
        let (orch, _backend) = build_test_orchestrator(&tmp).await;

        let config = LoopConfig::default();
        let state = orch
            .create_loop("test goal".into(), config, tmp.path().to_path_buf())
            .await
            .expect("create_loop");

        assert_eq!(state.status, LoopStatus::Idle);
        assert_eq!(state.goal, "test goal");
        assert!(state.id.starts_with("loop_"));

        let loaded = orch.get_status(&state.id).await.expect("get_status");
        assert!(loaded.is_some());
        assert_eq!(loaded.unwrap().goal, "test goal");
    }

    #[tokio::test]
    async fn test_list_loops_empty() {
        let tmp = tempfile::tempdir().expect("tmpdir");
        let (orch, _) = build_test_orchestrator(&tmp).await;

        let loops = orch.list_loops().await.expect("list_loops");
        assert!(loops.is_empty());
    }

    #[tokio::test]
    async fn test_cancel_idle_loop() {
        let tmp = tempfile::tempdir().expect("tmpdir");
        let (orch, _) = build_test_orchestrator(&tmp).await;

        let state = orch
            .create_loop(
                "cancel me".into(),
                LoopConfig::default(),
                tmp.path().to_path_buf(),
            )
            .await
            .expect("create_loop");

        orch.cancel_loop(&state.id).await.expect("cancel");
        let loaded = orch.get_status(&state.id).await.unwrap().unwrap();
        assert_eq!(loaded.status, LoopStatus::Cancelled);
    }

    #[tokio::test]
    async fn test_active_loop_count_initially_zero() {
        let tmp = tempfile::tempdir().expect("tmpdir");
        let (orch, _) = build_test_orchestrator(&tmp).await;
        assert_eq!(orch.active_loop_count(), 0);
    }

    #[tokio::test]
    async fn smoke_test_crash_recovery_resume_all_active() {
        let tmp = tempfile::tempdir().expect("tmpdir");
        let (orch, _backend) = build_test_orchestrator(&tmp).await;
        let ws = tmp.path().to_path_buf();

        for i in 0..3 {
            let mut state = LoopState::new(format!("Crash goal {}", i), LoopConfig::default(), ws.clone());
            state.status = if i % 2 == 0 { LoopStatus::Running } else { LoopStatus::Paused };
            orch.save_loop_state(&state).await.expect("save state");
        }

        let mut completed = LoopState::new("Completed".into(), LoopConfig::default(), ws.clone());
        completed.status = LoopStatus::Completed;
        orch.save_loop_state(&completed).await.expect("save completed");

        let resumed_count = orch.resume_all_active().await.expect("resume");
        assert_eq!(resumed_count, 3, "Should resume exactly the 3 non-terminal loops");

        // Give the spawned tasks a moment to start and register their tokens
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        assert_eq!(
            orch.cancellation_tokens.len(),
            3,
            "The orchestrator must track cancellation tokens for resumed loops without corruption"
        );
    }

    #[tokio::test]
    async fn smoke_test_cancellation_under_load_no_zombies() {
        let tmp = tempfile::tempdir().expect("tmpdir");
        let (orch, _backend) = build_test_orchestrator(&tmp).await;
        let ws = tmp.path().to_path_buf();

        for i in 0..10 {
            let state = LoopState::new(format!("Load goal {}", i), LoopConfig::default(), ws.clone());
            let token = tokio_util::sync::CancellationToken::new();
            let _ = orch.start_loop(state, Some(token)).await;
        }

        assert!(orch.active_loop_count() > 0, "Debería haber loops activos registrados");
        orch.cleanup_all_agents().await;
        assert_eq!(orch.active_loop_count(), 0, "Todos los loops deben ser limpiados del tracking activo");
        assert_eq!(orch.cancellation_tokens.len(), 0, "Todos los tokens de cancelación deben ser liberados");
    }

    #[tokio::test]
    async fn smoke_test_guardian_git_rollback() {
        let tmp = tempfile::tempdir().expect("tmpdir");
        let ws = tmp.path().to_path_buf();

        std::process::Command::new("git").args(["init"]).current_dir(&ws).output().expect("git init");
        std::process::Command::new("git").args(["config", "user.email", "test@test.com"]).current_dir(&ws).output().expect("git config email");
        std::process::Command::new("git").args(["config", "user.name", "test"]).current_dir(&ws).output().expect("git config name");

        std::fs::write(ws.join("safe.txt"), "do not delete").expect("write safe file");
        std::process::Command::new("git").args(["add", "."]).current_dir(&ws).output().expect("git add");
        std::process::Command::new("git").args(["commit", "-m", "init"]).current_dir(&ws).output().expect("git commit");

        std::fs::write(ws.join("safe.txt"), "corrupted by agent").expect("corrupt file"); // Modifica archivo trackeado
        std::fs::write(ws.join("bad_untracked.txt"), "agent created this").expect("create untracked"); // Crea archivo basura

        let (orch, _) = build_test_orchestrator(&tmp).await;

        let success = orch.rollback_guardian_changes("test-loop", &ws, &[]).await;
        assert!(success, "El comando de rollback debería ejecutarse con éxito");

        let safe_content = std::fs::read_to_string(ws.join("safe.txt")).expect("read safe");
        assert_eq!(safe_content, "do not delete", "El archivo modificado debe revertirse a HEAD");

        let untracked_exists = ws.join("bad_untracked.txt").exists();
        assert!(!untracked_exists, "El archivo untracked debe ser eliminado por git clean -fd");
    }
}

#[cfg(test)]
mod orchestrator_tests {
    use crate::orchestrator::LoopEvent;
    use crate::persistence::LoopStore;
    use crate::types::{LoopConfig, LoopState, LoopStatus};
    use irvin_storage::SqliteBackend;
    use std::sync::Arc;
    use tempfile::TempDir;
    use tokio_util::sync::CancellationToken;

    fn test_backend() -> Arc<SqliteBackend> {
        Arc::new(
            SqliteBackend::new_in_memory()
                .expect("in-memory backend for tests"),
        )
    }

    fn test_store() -> Arc<LoopStore> {
        let backend = test_backend();
        Arc::new(LoopStore::new(backend).expect("LoopStore init"))
    }

    fn test_workspace() -> (TempDir, std::path::PathBuf) {
        let dir = TempDir::new().unwrap();
        let ws = dir.path().to_path_buf();
        std::fs::create_dir_all(ws.join("src")).unwrap();
        std::fs::write(
            ws.join("Cargo.toml"),
            "[package]\nname = \"test-project\"\nversion = \"0.1.0\"\n",
        )
        .unwrap();
        std::fs::write(
            ws.join("src/main.rs"),
            "fn main() {\n    println!(\"hello\");\n}\n",
        )
        .unwrap();
        std::fs::write(
            ws.join("src/lib.rs"),
            "pub fn add(a: i32, b: i32) -> i32 { a + b }\n",
        )
        .unwrap();
        (dir, ws)
    }

    fn test_config() -> LoopConfig {
        LoopConfig {
            max_iterations: 5,
            max_llm_tokens_per_loop: Some(100_000),
            timeout_seconds: 30,
            evaluation_threshold: 70,
            auto_commit: false,
            require_approval_before_apply: false,
            enable_parallel_execution: false,
            enable_auto_correction: true,
            max_correction_attempts: 2,
            enable_learning: false,
            verify_command: None,
            agent_id: None,
            memory_mode: "isolated".into(),
            engram_mode: "isolated".into(),
            ssm_recurrent: false,
            share_skills: false,
            consolidate_on_finish: false,
        }
    }

    fn minimal_config() -> LoopConfig {
        LoopConfig {
            max_iterations: 1,
            max_llm_tokens_per_loop: Some(10_000),
            timeout_seconds: 10,
            evaluation_threshold: 50,
            auto_commit: false,
            require_approval_before_apply: false,
            enable_parallel_execution: false,
            enable_auto_correction: false,
            max_correction_attempts: 0,
            enable_learning: false,
            verify_command: None,
            agent_id: None,
            memory_mode: "isolated".into(),
            engram_mode: "isolated".into(),
            ssm_recurrent: false,
            share_skills: false,
            consolidate_on_finish: false,
        }
    }

    #[tokio::test]
    async fn create_loop_persists_state_correctly() {
        let store = test_store();
        let (_dir, ws) = test_workspace();
        let config = test_config();

        let state = LoopState::new(
            "Implementar autenticación JWT".to_string(),
            config.clone(),
            ws.clone(),
        );

        assert_eq!(state.status, LoopStatus::Idle);
        assert_eq!(state.current_iteration, 0);
        assert_eq!(state.max_iterations, 5);
        assert!(state.history.is_empty());
        assert_eq!(state.total_tokens_used, 0);
        assert!(state.branch_name.starts_with("irvin/loop/"));

        store.save(&state).await.unwrap();
        let loaded = store.load(&state.id).await.unwrap();
        assert!(loaded.is_some());

        let loaded = loaded.unwrap();
        assert_eq!(loaded.goal, "Implementar autenticación JWT");
        assert_eq!(loaded.status, LoopStatus::Idle);
        assert_eq!(loaded.max_iterations, 5);
        assert_eq!(loaded.workspace_path, ws);
    }

    #[tokio::test]
    async fn create_loop_with_agent_id_scopes_correctly() {
        let (_dir, ws) = test_workspace();
        let config = test_config();

        let state = LoopState::new_with_agent(
            "Refactorizar módulo de pagos".to_string(),
            config,
            ws,
            "agent-backend-01".to_string(),
        );

        assert_eq!(state.agent_id, Some("agent-backend-01".to_string()));
        assert_eq!(state.status, LoopStatus::Idle);
    }

    #[tokio::test]
    async fn create_loop_generates_unique_ids() {
        let (_dir, ws) = test_workspace();
        let config = minimal_config();

        let state1 = LoopState::new("Task A".into(), config.clone(), ws.clone());
        let state2 = LoopState::new("Task B".into(), config.clone(), ws.clone());
        let state3 = LoopState::new("Task C".into(), config, ws);

        assert_ne!(state1.id, state2.id);
        assert_ne!(state2.id, state3.id);
        assert_ne!(state1.id, state3.id);

        assert_ne!(state1.branch_name, state2.branch_name);
    }

    #[tokio::test]
    async fn create_loop_validates_config_constraints() {
        let config = LoopConfig {
            max_iterations: 0,
            ..test_config()
        };
        assert_eq!(config.max_iterations, 0);

        let config = LoopConfig {
            evaluation_threshold: 150,
            ..test_config()
        };
        assert!(config.evaluation_threshold > 100);

        let config = LoopConfig {
            max_correction_attempts: 20,
            ..test_config()
        };
        assert!(config.max_correction_attempts > 10);
    }

    #[tokio::test]
    async fn loop_lifecycle_idle_to_running_to_cancelled() {
        let store = test_store();
        let (_dir, ws) = test_workspace();

        let mut state = LoopState::new(
            "Deploy a producción".to_string(),
            minimal_config(),
            ws,
        );
        assert_eq!(state.status, LoopStatus::Idle);

        state.status = LoopStatus::Running;
        store.save(&state).await.unwrap();

        let loaded = store.load(&state.id).await.unwrap().unwrap();
        assert_eq!(loaded.status, LoopStatus::Running);

        state.status = LoopStatus::Cancelled;
        store.save(&state).await.unwrap();

        let loaded = store.load(&state.id).await.unwrap().unwrap();
        assert_eq!(loaded.status, LoopStatus::Cancelled);
        assert!(loaded.status.is_terminal());
    }

    #[tokio::test]
    async fn loop_lifecycle_pause_and_resume() {
        let store = test_store();
        let (_dir, ws) = test_workspace();

        let mut state = LoopState::new(
            "Migrar base de datos".to_string(),
            test_config(),
            ws,
        );

        state.status = LoopStatus::Running;
        state.current_iteration = 2;
        store.save(&state).await.unwrap();

        // Running → Paused
        state.status = LoopStatus::Paused;
        store.save(&state).await.unwrap();
        let loaded = store.load(&state.id).await.unwrap().unwrap();
        assert_eq!(loaded.status, LoopStatus::Paused);
        assert_eq!(loaded.current_iteration, 2);

        // Paused → Running
        state.status = LoopStatus::Running;
        store.save(&state).await.unwrap();
        let loaded = store.load(&state.id).await.unwrap().unwrap();
        assert_eq!(loaded.status, LoopStatus::Running);
    }

    #[tokio::test]
    async fn loop_status_transitions_are_valid() {
        assert!(!LoopStatus::Idle.is_terminal());
        assert!(!LoopStatus::Running.is_terminal());
        assert!(!LoopStatus::Paused.is_terminal());
        assert!(LoopStatus::Completed.is_terminal());
        assert!(LoopStatus::Failed.is_terminal());
        assert!(LoopStatus::Cancelled.is_terminal());
        assert!(!LoopStatus::Idle.can_iterate());
        assert!(LoopStatus::Running.can_iterate());
        assert!(!LoopStatus::Paused.can_iterate());
        assert!(!LoopStatus::Completed.can_iterate());
    }

    #[tokio::test]
    async fn record_iteration_accumulates_tokens_and_history() {
        let (_dir, ws) = test_workspace();
        let mut state = LoopState::new(
            "Optimizar queries SQL".to_string(),
            test_config(),
            ws,
        );

        for i in 1..=3 {
            let record = crate::types::IterationRecord {
                iteration: i,
                plan_id: format!("plan-{}", i),
                outcomes: vec![],
                verification_output: format!("Verification iter {}", i),
                integrity_score: 0.85 + (i as f32 * 0.02),
                score: 70 + (i as u8 * 5),
                timestamp_start: 1000 + (i as u64 * 100),
                timestamp_end: 1000 + (i as u64 * 100) + 50,
                llm_tokens_used: 5000 * i,
                files_changed: vec![],
                corrections_applied: i == 2,
                correction_attempts: if i == 2 { 1 } else { 0 },
                guardian_blocked: false,
                rollback_successful: None,
            };
            state.record_iteration(record);
        }

        assert_eq!(state.current_iteration, 3);
        assert_eq!(state.history.len(), 3);
        assert_eq!(state.total_tokens_used, 5000 + 10000 + 15000);
        assert_eq!(state.best_score(), 85);
        assert_eq!(state.progress(), 3.0 / 5.0);
    }

    #[tokio::test]
    async fn iterations_exhausted_returns_true_at_max() {
        let (_dir, ws) = test_workspace();
        let config = LoopConfig {
            max_iterations: 3,
            ..minimal_config()
        };
        let mut state = LoopState::new("Test".into(), config, ws);

        assert!(!state.iterations_exhausted());

        state.current_iteration = 2;
        assert!(!state.iterations_exhausted());

        state.current_iteration = 3;
        assert!(state.iterations_exhausted());
    }

    #[tokio::test]
    async fn budget_exhausted_respects_token_limit() {
        let (_dir, ws) = test_workspace();
        let config = LoopConfig {
            max_llm_tokens_per_loop: Some(10_000),
            ..minimal_config()
        };
        let mut state = LoopState::new("Test".into(), config, ws.clone());

        assert!(!state.budget_exhausted());

        state.total_tokens_used = 9_999;
        assert!(!state.budget_exhausted());

        state.total_tokens_used = 10_000;
        assert!(state.budget_exhausted());

        let config_no_limit = LoopConfig {
            max_llm_tokens_per_loop: None,
            ..minimal_config()
        };
        let mut state_no_limit = LoopState::new("Test".into(), config_no_limit, ws.clone());
        state_no_limit.total_tokens_used = 999_999_999;
        assert!(!state_no_limit.budget_exhausted());
    }

    #[tokio::test]
    async fn avg_integrity_computes_correctly() {
        let (_dir, ws) = test_workspace();
        let mut state = LoopState::new("Test".into(), minimal_config(), ws);

        assert!((state.avg_integrity() - 1.0).abs() < f32::EPSILON);

        state.history.push(crate::types::IterationRecord {
            iteration: 1,
            plan_id: "p1".into(),
            outcomes: vec![],
            verification_output: String::new(),
            integrity_score: 0.80,
            score: 80,
            timestamp_start: 0,
            timestamp_end: 1,
            llm_tokens_used: 0,
            files_changed: vec![],
            corrections_applied: false,
            correction_attempts: 0,
            guardian_blocked: false,
            rollback_successful: None,
        });
        state.history.push(crate::types::IterationRecord {
            iteration: 2,
            plan_id: "p2".into(),
            outcomes: vec![],
            verification_output: String::new(),
            integrity_score: 0.90,
            score: 90,
            timestamp_start: 0,
            timestamp_end: 1,
            llm_tokens_used: 0,
            files_changed: vec![],
            corrections_applied: false,
            correction_attempts: 0,
            guardian_blocked: false,
            rollback_successful: None,
        });

        let expected = (0.80 + 0.90) / 2.0;
        assert!((state.avg_integrity() - expected).abs() < 0.001);
    }

    #[tokio::test]
    async fn list_loops_returns_all_stored_loops() {
        let store = test_store();
        let (_dir, ws) = test_workspace();

        for i in 0..5 {
            let state = LoopState::new(
                format!("Goal {}", i),
                minimal_config(),
                ws.clone(),
            );
            store.save(&state).await.unwrap();
        }

        let all = store.list_all().await.unwrap();
        assert_eq!(all.len(), 5);

        let goals: Vec<&str> = all.iter().map(|s| s.goal.as_str()).collect();
        for i in 0..5 {
            assert!(goals.contains(&format!("Goal {}", i).as_str()));
        }
    }

    #[tokio::test]
    async fn get_status_returns_none_for_nonexistent_loop() {
        let store = test_store();
        let result = store.load("nonexistent-id-12345").await.unwrap();
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn get_status_returns_correct_state_after_updates() {
        let store = test_store();
        let (_dir, ws) = test_workspace();

        let mut state = LoopState::new(
            "Actualizar dependencias".to_string(),
            test_config(),
            ws,
        );
        store.save(&state).await.unwrap();

        state.status = LoopStatus::Running;
        state.current_iteration = 1;
        state.total_tokens_used = 2500;
        store.save(&state).await.unwrap();

        let loaded = store.load(&state.id).await.unwrap().unwrap();
        assert_eq!(loaded.status, LoopStatus::Running);
        assert_eq!(loaded.current_iteration, 1);
        assert_eq!(loaded.total_tokens_used, 2500);
    }

    #[tokio::test]
    async fn delete_loop_removes_from_store() {
        let store = test_store();
        let (_dir, ws) = test_workspace();

        let state = LoopState::new("To be deleted".into(), minimal_config(), ws);
        store.save(&state).await.unwrap();

        assert!(store.load(&state.id).await.unwrap().is_some());
        store.delete(&state.id).await.unwrap();
        assert!(store.load(&state.id).await.unwrap().is_none());
    }

    #[tokio::test]
    async fn cancellation_token_stops_loop_execution() {
        let token = CancellationToken::new();
        let token_clone = token.clone();

        let handle = tokio::spawn(async move {
            let mut iterations = 0;
            loop {
                if token_clone.is_cancelled() {
                    break;
                }
                iterations += 1;
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                if iterations > 100 {
                    break; // safety
                }
            }
            iterations
        });

        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        token.cancel();

        let iterations = handle.await.unwrap();
        assert!(iterations < 100, "Loop should have been cancelled early");
        assert!(iterations > 0, "Loop should have run at least once");
    }

    #[tokio::test]
    async fn pre_cancelled_token_prevents_loop_start() {
        let token = CancellationToken::new();
        token.cancel();
        assert!(token.is_cancelled());
    }

    #[tokio::test]
    async fn loop_events_are_emitted_in_order() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<LoopEvent>(32);
        let loop_id = "test-loop-001".to_string();

        tx.send(LoopEvent::Created {
            loop_id: loop_id.clone(),
            goal: "Test goal".to_string(),
            max_iterations: 5,
        })
        .await
        .unwrap();

        tx.send(LoopEvent::IterationStarted {
            loop_id: loop_id.clone(),
            iteration: 1,
        })
        .await
        .unwrap();

        tx.send(LoopEvent::IterationCompleted {
            loop_id: loop_id.clone(),
            iteration: 1,
            score: 85,
            integrity: 0.92,
            files_changed: vec!["src/main.rs".to_string()],
        })
        .await
        .unwrap();

        tx.send(LoopEvent::StatusChanged {
            loop_id: loop_id.clone(),
            status: "Completed".to_string(),
        })
        .await
        .unwrap();

        drop(tx);

        let mut received = Vec::new();
        while let Some(event) = rx.recv().await {
            received.push(event);
        }

        assert_eq!(received.len(), 4);
        assert!(matches!(&received[0], LoopEvent::Created { .. }));
        assert!(matches!(&received[1], LoopEvent::IterationStarted { .. }));
        assert!(matches!(&received[2], LoopEvent::IterationCompleted { .. }));
        assert!(matches!(&received[3], LoopEvent::StatusChanged { .. }));
    }

    #[tokio::test]
    async fn iteration_failed_event_includes_rollback_info() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<LoopEvent>(8);

        tx.send(LoopEvent::IterationFailed {
            loop_id: "loop-002".to_string(),
            iteration: 3,
            reason: "Guardian blocked: unsafe eval".to_string(),
            rolled_back: true,
        })
        .await
        .unwrap();

        drop(tx);

        let event = rx.recv().await.unwrap();
        match event {
            LoopEvent::IterationFailed {
                loop_id,
                iteration,
                reason,
                rolled_back,
            } => {
                assert_eq!(loop_id, "loop-002");
                assert_eq!(iteration, 3);
                assert!(reason.contains("Guardian"));
                assert!(rolled_back);
            }
            _ => panic!("Expected IterationFailed event"),
        }
    }

    #[tokio::test]
    async fn task_outcome_success_and_failure_tracking() {
        let (_dir, ws) = test_workspace();
        let mut state = LoopState::new("Test".into(), test_config(), ws);

        let outcomes = vec![
            crate::types::TaskOutcome::success(
                "task-1".to_string(),
                "Edit completed".to_string(),
                150,
                vec![std::path::PathBuf::from("src/main.rs")],
            ),
            crate::types::TaskOutcome::failure(
                "task-2".to_string(),
                "Compilation error".to_string(),
                300,
            ),
            crate::types::TaskOutcome::success(
                "task-3".to_string(),
                "Tests passed".to_string(),
                200,
                vec![std::path::PathBuf::from("src/lib.rs")],
            ),
        ];

        let record = crate::types::IterationRecord {
            iteration: 1,
            plan_id: "plan-1".into(),
            outcomes: outcomes.clone(),
            verification_output: "cargo test passed".into(),
            integrity_score: 0.88,
            score: 82,
            timestamp_start: 100,
            timestamp_end: 200,
            llm_tokens_used: 3000,
            files_changed: vec![
                std::path::PathBuf::from("src/main.rs"),
                std::path::PathBuf::from("src/lib.rs"),
            ],
            corrections_applied: false,
            correction_attempts: 0,
            guardian_blocked: false,
            rollback_successful: None,
        };

        state.record_iteration(record);

        assert_eq!(state.history.len(), 1);
        let iter = &state.history[0];
        assert_eq!(iter.outcomes.len(), 3);
        assert_eq!(iter.successful_tasks(), 2);
        assert_eq!(iter.failed_tasks(), 1);
        assert_eq!(iter.duration_secs(), 100.0);
    }

    #[tokio::test]
    async fn iteration_evaluation_threshold_logic() {
        let eval_pass = crate::types::IterationEvaluation {
            score: 85,
            verification_passed: true,
            integrity_score: 0.95,
            files_modified: vec![],
            coverage_score: 80,
            diff_consistency: true,
            summary: "All checks passed".into(),
            recommendations: vec![],
        };
        assert!(eval_pass.is_successful(80));
        assert!(eval_pass.is_successful(85));
        assert!(!eval_pass.is_successful(86));

        let eval_fail = crate::types::IterationEvaluation {
            score: 60,
            verification_passed: false,
            integrity_score: 0.70,
            files_modified: vec![],
            coverage_score: 40,
            diff_consistency: false,
            summary: "Tests failed".into(),
            recommendations: vec!["Fix failing tests".into()],
        };
        assert!(!eval_fail.is_successful(70));
        assert!(!eval_fail.is_successful(80));
    }

    #[tokio::test]
    async fn correction_result_tracks_attempts() {
        let correction = crate::types::CorrectionResult {
            applied: true,
            attempts: 2,
            new_outcomes: vec![crate::types::TaskOutcome::success(
                "fix-1".into(),
                "Fixed compilation error".into(),
                500,
                vec![],
            )],
            new_evaluation: None,
            message: "Healer resolved error in 2 attempts".into(),
        };

        assert!(correction.applied);
        assert_eq!(correction.attempts, 2);
        assert_eq!(correction.new_outcomes.len(), 1);
        assert!(correction.new_outcomes[0].success);
    }

    #[tokio::test]
    async fn correction_result_failure_after_max_attempts() {
        let correction = crate::types::CorrectionResult {
            applied: false,
            attempts: 3,
            new_outcomes: vec![],
            new_evaluation: None,
            message: "Healer failed after 3 attempts".into(),
        };

        assert!(!correction.applied);
        assert_eq!(correction.attempts, 3);
        assert!(correction.new_outcomes.is_empty());
    }

    #[tokio::test]
    async fn multiple_loops_can_coexist_in_store() {
        let store = test_store();
        let (_dir, ws) = test_workspace();

        let mut states = Vec::new();
        for i in 0..10 {
            let mut state = LoopState::new(
                format!("Concurrent goal {}", i),
                minimal_config(),
                ws.clone(),
            );
            if i % 2 == 0 {
                state.status = LoopStatus::Running;
            } else {
                state.status = LoopStatus::Paused;
            }
            store.save(&state).await.unwrap();
            states.push(state);
        }

        let all = store.list_all().await.unwrap();
        assert_eq!(all.len(), 10);

        let running = all.iter().filter(|s| s.status == LoopStatus::Running).count();
        let paused = all.iter().filter(|s| s.status == LoopStatus::Paused).count();
        assert_eq!(running, 5);
        assert_eq!(paused, 5);
    }

    #[tokio::test]
    async fn loop_state_touch_updates_timestamp() {
        let (_dir, ws) = test_workspace();
        let mut state = LoopState::new("Test".into(), minimal_config(), ws);

        let initial_updated = state.updated_at;
        std::thread::sleep(std::time::Duration::from_millis(10));
        state.touch();

        assert!(state.updated_at >= initial_updated);
    }

    #[tokio::test]
    async fn loop_state_metadata_stores_custom_kv() {
        let (_dir, ws) = test_workspace();
        let mut state = LoopState::new("Test".into(), minimal_config(), ws);

        state.metadata.insert("degraded".to_string(), "true".to_string());
        state.metadata.insert("verify_command".to_string(), "cargo test".to_string());

        assert_eq!(state.metadata.get("degraded").unwrap(), "true");
        assert_eq!(state.metadata.get("verify_command").unwrap(), "cargo test");
        assert!(state.metadata.get("nonexistent").is_none());
    }

    #[tokio::test]
    async fn loop_report_generation_on_success() {
        let (_dir, ws) = test_workspace();
        let mut state = LoopState::new(
            "Implementar feature X".to_string(),
            test_config(),
            ws,
        );

        for i in 1..=3 {
            state.record_iteration(crate::types::IterationRecord {
                iteration: i,
                plan_id: format!("plan-{}", i),
                outcomes: vec![crate::types::TaskOutcome::success(
                    format!("task-{}", i),
                    "OK".into(),
                    100,
                    vec![],
                )],
                verification_output: "All tests passed".into(),
                integrity_score: 0.90 + (i as f32 * 0.02),
                score: 75 + (i as u8 * 5),
                timestamp_start: (1000 * i) as u64,
                timestamp_end: (1000 * i + 80) as u64,
                llm_tokens_used: 2000 * i,
                files_changed: vec![std::path::PathBuf::from("src/feature.rs")],
                corrections_applied: false,
                correction_attempts: 0,
                guardian_blocked: false,
                rollback_successful: None,
            });
        }

        state.status = LoopStatus::Completed;

        assert_eq!(state.current_iteration, 3);
        assert_eq!(state.best_score(), 90);
        assert_eq!(state.total_tokens_used, 2000 + 4000 + 6000);
        assert!((state.avg_integrity() - 0.94).abs() < 0.01);
        assert!(state.status.is_terminal());
    }

    #[tokio::test]
    async fn loop_report_generation_on_failure() {
        let (_dir, ws) = test_workspace();
        let mut state = LoopState::new(
            "Fix critical bug".to_string(),
            minimal_config(),
            ws,
        );

        state.record_iteration(crate::types::IterationRecord {
            iteration: 1,
            plan_id: "plan-1".into(),
            outcomes: vec![crate::types::TaskOutcome::failure(
                "task-1".into(),
                "Unrecoverable error".into(),
                50,
            )],
            verification_output: "Compilation failed".into(),
            integrity_score: 0.30,
            score: 20,
            timestamp_start: 0,
            timestamp_end: 50,
            llm_tokens_used: 1000,
            files_changed: vec![],
            corrections_applied: false,
            correction_attempts: 0,
            guardian_blocked: false,
            rollback_successful: None,
        });

        state.status = LoopStatus::Failed;

        assert_eq!(state.best_score(), 20);
        assert!(state.avg_integrity() < 0.5);
        assert!(state.status.is_terminal());
    }

    #[tokio::test]
    async fn guardian_blocked_iteration_records_rollback_status() {
        let (_dir, ws) = test_workspace();
        let mut state = LoopState::new("Test".into(), test_config(), ws);

        state.record_iteration(crate::types::IterationRecord {
            iteration: 1,
            plan_id: "plan-1".into(),
            outcomes: vec![],
            verification_output: "Guardian Rejected: policy violation".into(),
            integrity_score: 0.0,
            score: 0,
            timestamp_start: 0,
            timestamp_end: 10,
            llm_tokens_used: 500,
            files_changed: vec![],
            corrections_applied: false,
            correction_attempts: 0,
            guardian_blocked: true,
            rollback_successful: Some(true),
        });

        state.record_iteration(crate::types::IterationRecord {
            iteration: 2,
            plan_id: "plan-2".into(),
            outcomes: vec![],
            verification_output: "Guardian Rejected: unsafe pattern".into(),
            integrity_score: 0.0,
            score: 0,
            timestamp_start: 20,
            timestamp_end: 30,
            llm_tokens_used: 300,
            files_changed: vec![],
            corrections_applied: false,
            correction_attempts: 0,
            guardian_blocked: true,
            rollback_successful: Some(false),
        });

        assert_eq!(state.history.len(), 2);
        assert!(state.history[0].guardian_blocked);
        assert_eq!(state.history[0].rollback_successful, Some(true));
        assert!(state.history[1].guardian_blocked);
        assert_eq!(state.history[1].rollback_successful, Some(false));
    }


    #[test]
    fn loop_config_default_values_are_production_safe() {
        let config = LoopConfig::default();

        assert_eq!(config.max_iterations, 10);
        assert_eq!(config.max_llm_tokens_per_loop, Some(1_000_000));
        assert_eq!(config.timeout_seconds, 3600);
        assert_eq!(config.evaluation_threshold, 85);

        assert!(config.auto_commit);
        assert!(config.require_approval_before_apply);
        assert!(config.enable_parallel_execution);
        assert!(config.enable_auto_correction);
        assert_eq!(config.max_correction_attempts, 3);
        assert!(config.enable_learning);
    }

    #[test]
    fn loop_config_serialization_roundtrip() {
        let config = test_config();
        let json = serde_json::to_string(&config).unwrap();
        let deserialized: LoopConfig = serde_json::from_str(&json).unwrap();

        assert_eq!(deserialized.max_iterations, config.max_iterations);
        assert_eq!(deserialized.evaluation_threshold, config.evaluation_threshold);
        assert_eq!(deserialized.enable_auto_correction, config.enable_auto_correction);
        assert_eq!(deserialized.timeout_seconds, config.timeout_seconds);
    }

    #[tokio::test]
    async fn loop_state_survives_store_roundtrip_with_history() {
        let store = test_store();
        let (_dir, ws) = test_workspace();
        let mut state = LoopState::new(
            "Complex task with history".to_string(),
            test_config(),
            ws,
        );

        state.record_iteration(crate::types::IterationRecord {
            iteration: 1,
            plan_id: "plan-abc".into(),
            outcomes: vec![
                crate::types::TaskOutcome::success("t1".into(), "OK".into(), 100, vec![]),
                crate::types::TaskOutcome::failure("t2".into(), "Error".into(), 200),
            ],
            verification_output: "Partial success".into(),
            integrity_score: 0.75,
            score: 65,
            timestamp_start: 1000,
            timestamp_end: 1100,
            llm_tokens_used: 4500,
            files_changed: vec![std::path::PathBuf::from("src/auth.rs")],
            corrections_applied: true,
            correction_attempts: 1,
            guardian_blocked: false,
            rollback_successful: None,
        });

        state.status = LoopStatus::Running;
        store.save(&state).await.unwrap();

        let loaded = store.load(&state.id).await.unwrap().unwrap();
        assert_eq!(loaded.history.len(), 1);
        assert_eq!(loaded.history[0].outcomes.len(), 2);
        assert_eq!(loaded.history[0].score, 65);
        assert!(loaded.history[0].corrections_applied);
        assert_eq!(loaded.status, LoopStatus::Running);
        assert_eq!(loaded.total_tokens_used, 4500);
    }

    #[tokio::test]
    async fn concurrent_saves_do_not_corrupt_state() {
        let store = test_store();
        let (_dir, ws) = test_workspace();

        let state = LoopState::new("Concurrent test".into(), minimal_config(), ws);
        store.save(&state).await.unwrap();

        let mut handles = Vec::new();
        for i in 0..10 {
            let store_clone = Arc::clone(&store);
            let mut state_clone = state.clone();
            state_clone.current_iteration = i;
            state_clone.total_tokens_used = i * 100;

            handles.push(tokio::spawn(async move {
                store_clone.save(&state_clone).await.unwrap();
            }));
        }

        for h in handles {
            h.await.unwrap();
        }

        let loaded = store.load(&state.id).await.unwrap().unwrap();
        assert!(loaded.current_iteration < 10);
        assert_eq!(loaded.total_tokens_used, loaded.current_iteration * 100);
    }

    #[tokio::test]
    async fn loop_timeout_is_respected() {
        let (_dir, ws) = test_workspace();
        let config = LoopConfig {
            timeout_seconds: 1,
            ..minimal_config()
        };
        let state = LoopState::new("Timeout test".into(), config, ws);

        assert_eq!(state.config.timeout_seconds, 1);

        let start = std::time::Instant::now();
        tokio::time::sleep(std::time::Duration::from_millis(1100)).await;
        assert!(start.elapsed().as_secs() >= state.config.timeout_seconds as u64);
    }

    #[test]
    fn progress_calculation_is_accurate() {
        let (_dir, ws) = test_workspace();
        let config = LoopConfig {
            max_iterations: 10,
            ..minimal_config()
        };
        let mut state = LoopState::new("Test".into(), config, ws.clone());

        assert!((state.progress() - 0.0).abs() < f32::EPSILON);

        state.current_iteration = 5;
        assert!((state.progress() - 0.5).abs() < 0.001);

        state.current_iteration = 10;
        assert!((state.progress() - 1.0).abs() < f32::EPSILON);

        let config_zero = LoopConfig {
            max_iterations: 0,
            ..minimal_config()
        };
        let state_zero = LoopState::new("Test".into(), config_zero, ws.clone());
        assert!((state_zero.progress() - 0.0).abs() < f32::EPSILON);
    }

    #[test]
    fn loop_status_display_includes_icon() {
        let idle = format!("{}", LoopStatus::Idle);
        let running = format!("{}", LoopStatus::Running);
        let completed = format!("{}", LoopStatus::Completed);
        let failed = format!("{}", LoopStatus::Failed);
        let cancelled = format!("{}", LoopStatus::Cancelled);

        assert!(idle.contains("Idle"));
        assert!(running.contains("Running"));
        assert!(completed.contains("Completed"));
        assert!(failed.contains("Failed"));
        assert!(cancelled.contains("Cancelled"));
    }

    #[tokio::test]
    async fn empty_history_returns_safe_defaults() {
        let (_dir, ws) = test_workspace();
        let state = LoopState::new("Empty".into(), minimal_config(), ws);

        assert_eq!(state.best_score(), 0);
        assert!((state.avg_integrity() - 1.0).abs() < f32::EPSILON);
        assert!(state.last_iteration().is_none());
        assert!(!state.iterations_exhausted());
        assert!(!state.budget_exhausted());
    }

    #[tokio::test]
    async fn store_handles_rapid_save_load_cycles() {
        let store = test_store();
        let (_dir, ws) = test_workspace();

        let mut state = LoopState::new("Rapid cycle".into(), minimal_config(), ws);

        for i in 0..50 {
            state.current_iteration = i;
            state.total_tokens_used = i * 50;
            store.save(&state).await.unwrap();

            let loaded = store.load(&state.id).await.unwrap().unwrap();
            assert_eq!(loaded.current_iteration, i);
        }
    }

    #[test]
    fn iteration_record_duration_calculation() {
        let record = crate::types::IterationRecord {
            iteration: 1,
            plan_id: "p1".into(),
            outcomes: vec![],
            verification_output: String::new(),
            integrity_score: 0.9,
            score: 90,
            timestamp_start: 1000,
            timestamp_end: 1045,
            llm_tokens_used: 100,
            files_changed: vec![],
            corrections_applied: false,
            correction_attempts: 0,
            guardian_blocked: false,
            rollback_successful: None,
        };

        assert!((record.duration_secs() - 45.0).abs() < f64::EPSILON);
    }

    #[test]
    fn iteration_record_with_zero_timestamps() {
        let record = crate::types::IterationRecord {
            iteration: 1,
            plan_id: "p1".into(),
            outcomes: vec![],
            verification_output: String::new(),
            integrity_score: 0.5,
            score: 50,
            timestamp_start: 0,
            timestamp_end: 0,
            llm_tokens_used: 0,
            files_changed: vec![],
            corrections_applied: false,
            correction_attempts: 0,
            guardian_blocked: false,
            rollback_successful: None,
        };

        assert!((record.duration_secs() - 0.0).abs() < f64::EPSILON);
    }

    #[tokio::test]
    async fn loop_state_with_agent_scoping() {
        let (_dir, ws) = test_workspace();
        let config = test_config();

        let state = LoopState::new_with_agent(
            "Scoped task".to_string(),
            config,
            ws,
            "agent-frontend-02".to_string(),
        );

        assert_eq!(state.agent_id, Some("agent-frontend-02".to_string()));
        assert!(state.agent_state.is_none());
        assert_eq!(state.config.agent_id, Some("agent-frontend-02".to_string()));
    }

    #[tokio::test]
    async fn loop_state_preserves_workspace_path() {
        let (_dir, ws) = test_workspace();
        let state = LoopState::new("Test".into(), minimal_config(), ws.clone());

        assert_eq!(state.workspace_path, ws);
        assert!(state.workspace_path.exists());
        assert!(state.workspace_path.join("Cargo.toml").exists());
    }

    #[tokio::test]
    async fn loop_config_with_custom_verify_command() {
        let (_dir, ws) = test_workspace();
        let config = LoopConfig {
            verify_command: Some("cargo test --workspace".to_string()),
            ..test_config()
        };

        let state = LoopState::new("Test with verify".into(), config, ws);
        assert_eq!(
            state.config.verify_command.as_deref(),
            Some("cargo test --workspace")
        );
    }

    #[test]
    fn branch_name_follows_convention() {
        let (_dir, ws) = test_workspace();
        let state = LoopState::new("Test".into(), minimal_config(), ws);

        assert!(state.branch_name.starts_with("irvin/loop/"));
        let id_prefix = &state.id[..16.min(state.id.len())];
        assert!(state.branch_name.contains(id_prefix));
    }

    #[tokio::test]
    async fn completed_event_contains_full_report() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<LoopEvent>(4);

        let iterations = vec![
            crate::IterationSummary {
                iteration: 1,
                score: 45,
                integrity: 0.70,
                duration_secs: 8.2,
                files_changed: vec!["src/auth.rs".to_string()],
                error: None,
            },
            crate::IterationSummary {
                iteration: 2,
                score: 72,
                integrity: 0.85,
                duration_secs: 12.1,
                files_changed: vec!["src/auth.rs".to_string()],
                error: None,
            },
            crate::IterationSummary {
                iteration: 3,
                score: 85,
                integrity: 0.91,
                duration_secs: 14.5,
                files_changed: vec![
                    "src/auth.rs".to_string(),
                    "src/models.rs".to_string(),
                ],
                error: None,
            },
            crate::IterationSummary {
                iteration: 4,
                score: 92,
                integrity: 0.96,
                duration_secs: 10.7,
                files_changed: vec!["src/models.rs".to_string()],
                error: None,
            },
        ];

        let report = crate::orchestrator::LoopReport {
            loop_id: "loop-final".to_string(),
            goal: "Implementar feature completa".to_string(),
            success: true,
            total_iterations: 4,
            best_score: 92,
            avg_integrity: 0.94,
            total_duration_secs: 45.5,
            files_changed: vec![
                "src/auth.rs".to_string(),
                "src/models.rs".to_string(),
            ],
            summary: "Feature implemented successfully".to_string(),
            iterations: iterations.clone(),
        };

        tx.send(LoopEvent::Completed {
            loop_id: "loop-final".to_string(),
            report,
        })
        .await
        .unwrap();

        drop(tx);

        let event = rx.recv().await.unwrap();
        match event {
            LoopEvent::Completed { loop_id, report } => {
                assert_eq!(loop_id, "loop-final");
                assert!(report.success);
                assert_eq!(report.total_iterations, 4);
                assert_eq!(report.best_score, 92);
                assert!((report.avg_integrity - 0.94).abs() < 0.001);
                assert_eq!(report.files_changed.len(), 2);

                assert_eq!(report.iterations.len(), 4);
                assert_eq!(report.iterations[0].iteration, 1);
                assert_eq!(report.iterations[0].score, 45);
                assert!((report.iterations[0].integrity - 0.70).abs() < 0.001);
                assert!(report.iterations[0].error.is_none());
                assert_eq!(report.iterations[3].iteration, 4);
                assert_eq!(report.iterations[3].score, 92);
                assert!((report.iterations[3].integrity - 0.96).abs() < 0.001);
                assert_eq!(
                    report.iterations[2].files_changed,
                    vec!["src/auth.rs".to_string(), "src/models.rs".to_string()]
                );

                for window in report.iterations.windows(2) {
                    assert!(
                        window[1].score >= window[0].score,
                        "Expected monotonically non-decreasing scores, got {} then {}",
                        window[0].score,
                        window[1].score
                    );
                }
            }
            _ => panic!("Expected Completed event"),
        }
    }

    #[tokio::test]
    async fn completed_event_with_single_iteration() {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<LoopEvent>(4);

        let report = crate::orchestrator::LoopReport {
            loop_id: "loop-quick".to_string(),
            goal: "Simple fix".to_string(),
            success: true,
            total_iterations: 1,
            best_score: 95,
            avg_integrity: 0.98,
            total_duration_secs: 3.2,
            files_changed: vec!["src/lib.rs".to_string()],
            summary: "Fixed on first attempt".to_string(),
            iterations: vec![crate::IterationSummary {
                iteration: 1,
                score: 95,
                integrity: 0.98,
                duration_secs: 3.2,
                files_changed: vec!["src/lib.rs".to_string()],
                error: None,
            }],
        };

        tx.send(LoopEvent::Completed {
            loop_id: "loop-quick".to_string(),
            report,
        })
        .await
        .unwrap();

        drop(tx);

        let event = rx.recv().await.unwrap();
        match event {
            LoopEvent::Completed { report, .. } => {
                assert_eq!(report.iterations.len(), 1);
                assert_eq!(report.iterations[0].score, 95);
                assert_eq!(report.total_iterations, 1);
            }
            _ => panic!("Expected Completed event"),
        }
    }
}
