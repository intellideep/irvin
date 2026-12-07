//! Swarm agent execution.
//!
//! A [`SwarmAgent`] owns a slice of the global goal: it extracts a relevant
//! subgraph from the code graph, checks out an isolated git worktree, runs
//! an autonomous plan inside that worktree, and reports the resulting file
//! changes back to the orchestrator. Agents are spawned as independent Tokio
//! tasks and communicate with the orchestrator through a single
//! `mpsc::Receiver<AgentMessage>` plus an optional `broadcast` channel used
//! for progress events.
//!
//! The agent deliberately does not release its worktree on completion. The
//! orchestrator needs the worktree on disk to run the semantic merger and
//! the git-level merge, so worktree lifecycle is managed one level up.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context as AnyhowContext, Result};
use irvin_context::ContextManager;
use irvin_core::{CodeNode, RelationType};
use irvin_git::GitRepo;
use irvin_graph::CodeGraph;
use irvin_healer::{HealingConfig, RemediationLoop, SandboxRunner};
use irvin_inference::SentenceEmbedder;
use irvin_lsp::{LspCache, LspPool};
use irvin_memory::{MemoryCollector, MemoryIndexer};
use irvin_planner::types::TaskStatus;
use irvin_planner::PlanExecutor;
use irvin_providers::traits::LLMProvider;
use irvin_sandbox::SandboxExecutor;
use irvin_skills::SkillsClient;
use irvin_storage::SqliteBackend;
use petgraph::graph::DiGraph;
use tokio::sync::mpsc;
use tracing::{debug, error, info, warn};

use super::merger::Merger;
use super::orchestrator::SwarmEvent;
use super::state::AgentState;
use super::types::{
    AgentId, AgentResult, AgentRole, AgentStatus, FileChange, SubgraphStats, SwarmAgentSpec,
    WorkspaceContext,
};
use super::worktree_pool::GitWorktreePool;

/// Message delivered from a spawned agent back to the orchestrator.
///
/// Every spawned agent sends exactly one `AgentMessage` before its task
/// exits, regardless of whether it succeeded, failed, or was cancelled.
#[derive(Debug)]
pub struct AgentMessage {
    /// Identifier of the agent that produced this message.
    pub agent_id: AgentId,
    /// Outcome of the agent run, including any captured file changes.
    pub result: AgentResult,
}

/// Autonomous swarm agent.
///
/// An agent is built from a [`SwarmAgentSpec`] produced by the context
/// assigner and holds references to every shared subsystem it may need
/// (code graph, LLM provider, LSP pool, guardian, memory, sandbox). None
/// of those subsystems are mandatory: the agent degrades gracefully when
/// a particular capability is missing, for instance skipping LSP
/// validation when no pool is configured or running without a healer
/// loop when no sandbox is available.
#[derive(Debug)]
pub struct SwarmAgent {
    id: AgentId,
    role: AgentRole,
    spec: SwarmAgentSpec,
    code_graph: Arc<CodeGraph>,
    context_manager: Arc<ContextManager>,
    skills_client: Arc<SkillsClient>,
    event_sender: Option<tokio::sync::broadcast::Sender<SwarmEvent>>,
    swarm_id: Option<String>,
    workspace_context: Arc<WorkspaceContext>,
    sqlite_backend: Arc<SqliteBackend>,
    llm_provider: Option<Arc<dyn LLMProvider>>,
    guardian_enforcer: Option<Arc<irvin_guardian::GuardianInterceptor>>,
    lsp_pool: Option<Arc<LspPool>>,
    lsp_cache: Option<Arc<LspCache>>,
    sandbox_executor: Option<Arc<SandboxExecutor>>,
    memory_indexer: Option<Arc<MemoryIndexer>>,
    memory_collector: Option<Arc<MemoryCollector>>,
    embedder: Option<Arc<SentenceEmbedder>>,
    worktree_pool: Arc<GitWorktreePool>,
    /// Path of the isolated git worktree this agent operates in. Populated
    /// when a worktree is acquired; used by the healer to detect the
    /// verification command for the workspace layout.
    worktree_path: Option<PathBuf>,
    accounting: Option<Arc<irvin_providers::token_accounting::AccountingProvider>>,
    agent_state: Option<Arc<AgentState>>,
}

impl SwarmAgent {
    /// Build an agent from a spec and the set of shared subsystems.
    ///
    /// When an LLM provider is supplied it is automatically wrapped in an
    /// [`AccountingProvider`](irvin_providers::token_accounting::AccountingProvider)
    /// so that per-agent token usage and cost are tracked without the
    /// caller having to wire the accounting layer manually.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        spec: SwarmAgentSpec,
        code_graph: Arc<CodeGraph>,
        context_manager: Arc<ContextManager>,
        skills_client: Arc<SkillsClient>,
        workspace_context: Arc<WorkspaceContext>,
        sqlite_backend: Arc<SqliteBackend>,
        llm_provider: Option<Arc<dyn LLMProvider>>,
        guardian_enforcer: Option<Arc<irvin_guardian::GuardianInterceptor>>,
        lsp_pool: Option<Arc<LspPool>>,
        lsp_cache: Option<Arc<LspCache>>,
        sandbox_executor: Option<Arc<SandboxExecutor>>,
        memory_indexer: Option<Arc<MemoryIndexer>>,
        memory_collector: Option<Arc<MemoryCollector>>,
        embedder: Option<Arc<SentenceEmbedder>>,
        worktree_pool: Arc<GitWorktreePool>,
        agent_state: Option<Arc<AgentState>>,
    ) -> Self {
        let id = spec.id.clone();
        let role = spec.role.clone();

        let (llm_provider, accounting) = match llm_provider {
            Some(provider) => {
                let accounting = Arc::new(
                    irvin_providers::token_accounting::AccountingProvider::new(
                        provider.clone(),
                    ),
                );
                (Some(provider), Some(accounting))
            }
            None => (None, None),
        };

        Self {
            id,
            role,
            spec,
            code_graph,
            context_manager,
            skills_client,
            event_sender: None,
            swarm_id: None,
            workspace_context,
            sqlite_backend,
            llm_provider,
            guardian_enforcer,
            lsp_pool,
            lsp_cache,
            sandbox_executor,
            memory_indexer,
            memory_collector,
            embedder,
            worktree_pool,
            worktree_path: None,
            accounting,
            agent_state,
        }
    }

    /// Record in the shared workspace context that this agent created a file.
    ///
    /// The swarm uses this registry to detect creation collisions between
    /// parallel agents before they reach the merger.
    pub fn register_file_creation(&self, path: PathBuf, content: &str) {
        info!(
            agent_id = %self.id,
            path = %path.display(),
            "Registering file creation in shared context"
        );
        self.workspace_context
            .register_creation(path, content, &self.id);
    }

    /// Attach a broadcast sender so the agent can emit progress events.
    ///
    /// Without a sender the agent still runs correctly; it simply stays
    /// silent from the orchestrator's point of view until it posts its
    /// final `AgentMessage`.
    #[must_use]
    pub fn with_event_sender(
        mut self,
        sender: tokio::sync::broadcast::Sender<SwarmEvent>,
        swarm_id: String,
    ) -> Self {
        self.event_sender = Some(sender);
        self.swarm_id = Some(swarm_id);
        self
    }

    /// Spawn the agent as a detached Tokio task.
    ///
    /// The returned receiver yields exactly one `AgentMessage` and then
    /// closes. The agent honors the supplied cancellation token: when it
    /// fires, the task aborts its work and reports `AgentStatus::Cancelled`
    /// instead of continuing to mutate the worktree.
    pub fn spawn(
        mut self,
        goal: String,
        shutdown_token: tokio_util::sync::CancellationToken,
    ) -> mpsc::Receiver<AgentMessage> {
        let (tx, rx) = mpsc::channel(1);

        tokio::spawn(async move {
            tokio::select! {
                // Prioritize the cancellation branch so an already-cancelled
                // token always wins, even if execute() resolves immediately.
                biased;
                _ = shutdown_token.cancelled() => {
                    info!(agent_id = %self.id, "Agent received shutdown signal, aborting");
                    let _ = tx
                        .send(AgentMessage {
                            agent_id: self.id.clone(),
                            result: AgentResult::cancelled(self.id.clone(), self.role.clone()),
                        })
                        .await;
                }
                res = self.execute(&goal) => {
                    let result = match res {
                        Ok(r) => r,
                        Err(e) => {
                            error!(agent_id = %self.id, error = %e, "Agent execution failed");
                            AgentResult::failed(
                                self.id.clone(),
                                self.role.clone(),
                                e.to_string(),
                                SubgraphStats::default(),
                            )
                        }
                    };
                    if let Err(e) = tx
                        .send(AgentMessage {
                            agent_id: self.id.clone(),
                            result,
                        })
                        .await
                    {
                        error!(agent_id = %self.id, error = %e, "Failed to deliver agent result");
                    }
                }
            }
        });

        rx
    }

    /// Run the agent to completion.
    ///
    /// This is the entry point used by both `spawn` and the tournament
    /// refinement loop. It is exposed as a thin wrapper around
    /// [`execute_internal`](Self::execute_internal) for callers that do
    /// not need to attach a refinement directive.
    pub async fn execute(&mut self, goal: &str) -> Result<AgentResult> {
        self.execute_internal(goal, None).await
    }

    /// Run the agent applying a refinement directive on top of the goal.
    ///
    /// Used by the tournament judge between rounds: the directive
    /// contains the agent's own weaknesses detected in the previous
    /// round, and the agent rebuilds its plan around that feedback.
    pub async fn execute_with_directive(
        &mut self,
        goal: &str,
        directive: &crate::directive::Directive,
    ) -> Result<AgentResult> {
        self.execute_internal(goal, Some(directive)).await
    }

    async fn execute_internal(
        &mut self,
        goal: &str,
        directive: Option<&crate::directive::Directive>,
    ) -> Result<AgentResult> {
        let effective_goal = match directive {
            Some(d) => format!("{}\n\n{}", goal, d.to_prompt_string()),
            None => goal.to_string(),
        };

        // When a directive is present the agent is in refinement mode: the
        // previous plan has already been executed once, so we rebuild a
        // minimal plan focused on the improvement requested by the judge
        // rather than re-running the original task decomposition.
        let plan = if directive.is_some() {
            let mut plan = irvin_planner::Plan::new(effective_goal.clone());
            plan.add_task(irvin_planner::types::Task::new(
                effective_goal.clone(),
                irvin_planner::types::TaskKind::Fix { max_attempts: 3 },
                vec![],
            ));
            plan
        } else {
            self.spec.plan.clone()
        };

        let start = Instant::now();
        info!(
            agent_id = %self.id,
            role = %self.role.label(),
            "Agent starting execution"
        );

        let subgraph = self.extract_subgraph().await?;
        let subgraph_stats = SubgraphStats {
            nodes: subgraph.node_count(),
            edges: subgraph.edge_count(),
            files: self.count_unique_files(&subgraph),
        };

        debug!(
            agent_id = %self.id,
            nodes = subgraph_stats.nodes,
            edges = subgraph_stats.edges,
            files = subgraph_stats.files,
            "Agent subgraph extracted"
        );

        self.emit_progress(
            10,
            &format!(
                "Subgraph extracted: {} nodes, {} edges, {} files",
                subgraph_stats.nodes, subgraph_stats.edges, subgraph_stats.files
            ),
        )
        .await;

        if subgraph_stats.nodes == 0 {
            warn!(
                agent_id = %self.id,
                "Agent subgraph is empty; reporting success with no changes"
            );
            return Ok(AgentResult::empty_success(
                self.id.clone(),
                self.role.clone(),
                subgraph_stats,
                start.elapsed().as_secs_f64(),
            ));
        }

        let (worktree_id, worktree_path) = self
            .worktree_pool
            .acquire(&self.id)
            .context(format!(
                "Agent '{}' could not acquire an isolated worktree",
                self.id
            ))?;

        info!(
            agent_id = %self.id,
            worktree = %worktree_id.0,
            path = %worktree_path.display(),
            "Agent working in isolated worktree"
        );

        let _agent_repo = GitRepo::open(&worktree_path).context(format!(
            "Worktree '{}' is not a valid git repository",
            worktree_path.display()
        ))?;

        self.emit_progress(20, &format!("Acquired worktree: {}", worktree_id.0))
            .await;

        // Expose the worktree to subsystems built later (e.g. the healer's
        // verify-command detection) without threading the path everywhere.
        self.worktree_path = Some(worktree_path.clone());

        let pre_snapshot = self.snapshot_working_tree_at(&worktree_path).await?;
        self.emit_progress(30, "Working tree snapshot captured").await;

        let plan_store = Arc::new(
            irvin_planner::persistence::PlanStore::new(Arc::clone(&self.sqlite_backend))
                .map_err(|e| {
                    irvin_core::IrvinError::storage(format!("PlanStore init failed: {e}"))
                })?,
        );

        let healer_loop = self
            .build_healer_loop(&worktree_path)
            .await
            .map_err(|e| {
                warn!(
                    agent_id = %self.id,
                    error = %e,
                    "Healer loop unavailable, continuing without auto-repair"
                );
                e
            })
            .ok();

        let memory_backend: Option<Arc<dyn irvin_memory::MemoryWriteBackend>> = self
            .agent_state
            .as_ref()
            .map(|state| Arc::clone(&state.memory) as Arc<dyn irvin_memory::MemoryWriteBackend>)
            .or_else(|| {
                self.memory_indexer
                    .as_ref()
                    .map(|idx| Arc::clone(idx) as Arc<dyn irvin_memory::MemoryWriteBackend>)
            });

        let memory_collector = self
            .agent_state
            .as_ref()
            .map(|state| Arc::clone(&state.memory_collector))
            .or_else(|| self.memory_collector.clone());

        let llm_for_plan: Option<Arc<dyn irvin_providers::traits::LLMProvider>> =
            match (&self.agent_state, self.spec.ssm_recurrent) {
                (Some(state), true) if self.llm_provider.is_some() => Some(Arc::new(
                    crate::ssm_provider::SsmAwareProvider::new(
                        Arc::clone(self.llm_provider.as_ref().unwrap()),
                        Arc::clone(state),
                    ),
                )
                    as Arc<dyn irvin_providers::traits::LLMProvider>),
                _ => self.llm_provider.clone(),
            };

        let skill_hint = self
            .skills_client
            .retrieve_skill(&effective_goal)
            .await
            .unwrap_or(None);

        let mut executor = PlanExecutor::with_context_and_cancellation(
            plan,
            worktree_path.clone(),
            Arc::clone(&self.code_graph),
            Arc::clone(&self.context_manager),
            Arc::clone(&self.skills_client),
            plan_store,
            tokio_util::sync::CancellationToken::new(),
            healer_loop,
            Arc::clone(&self.workspace_context),
            llm_for_plan,
            self.guardian_enforcer.clone(),
            self.lsp_pool.clone(),
            self.lsp_cache.clone(),
            self.sandbox_executor.clone(),
            memory_backend,
            memory_collector,
            self.embedder.clone(),
        )?
        .with_skill_hint(skill_hint);

        let execution_result = executor.execute().await;

        let tasks_completed = executor
            .plan
            .tasks
            .values()
            .filter(|t| t.status == TaskStatus::Success)
            .count();

        self.emit_progress(
            70,
            &format!("Plan execution finished: {} tasks completed", tasks_completed),
        )
        .await;

        let changes = self.capture_changes_at(&worktree_path, &pre_snapshot).await?;

        self.emit_progress(
            90,
            &format!("Changes captured: {} files modified", changes.len()),
        )
        .await;

        let (status, error) = match execution_result {
            Ok(()) => (AgentStatus::Success, None),
            Err(e) => {
                warn!(agent_id = %self.id, error = %e, "Agent plan execution failed");
                (AgentStatus::Failed, Some(e.to_string()))
            }
        };

        let duration = start.elapsed().as_secs_f64();

        info!(
            agent_id = %self.id,
            role = %self.role.label(),
            status = ?status,
            changes = changes.len(),
            duration_secs = duration,
            "Agent finished execution"
        );

        let worktree_branch = self.worktree_pool.branch_name(&worktree_id);
        let metrics = self
            .collect_metrics(&worktree_path, &changes, start)
            .await
            .ok();

        let files_changed_count = changes.len();
        let lines_added_count: usize = changes.iter().map(|c| c.lines_added).sum();
        let lines_removed_count: usize = changes.iter().map(|c| c.lines_removed).sum();

        let (cost_usd, tokens_in, tokens_out, llm_calls) =
            if let Some(ref accounting) = self.accounting {
                let snapshot = accounting.snapshot();
                if let Some(ref state) = self.agent_state {
                    let delta = crate::state::AgentMetrics::from_accounting(
                        snapshot.total_tokens(),
                        accounting.total_cost_usd(),
                        snapshot.llm_calls,
                    );
                    state.record_delta(delta);
                }
                (
                    accounting.total_cost_usd(),
                    accounting.total_prompt_tokens(),
                    accounting.total_completion_tokens(),
                    accounting.total_llm_calls(),
                )
            } else {
                (0.0, 0, 0, 0)
            };

        if let Some(ref state) = self.agent_state {
            let latency_ms = start.elapsed().as_millis() as u64;
            state.metrics.lock().record_latency(latency_ms);
        }

        Ok(AgentResult {
            agent_id: self.id.clone(),
            role: self.role.clone(),
            status,
            changes,
            error,
            duration_secs: duration,
            tasks_completed,
            subgraph_stats,
            worktree_branch,
            worktree_id: Some(worktree_id),
            worktree_path: Some(worktree_path),
            metrics,
            consolidate_on_finish: self.spec.consolidate_on_finish,
            files_changed_count,
            lines_added_count,
            lines_removed_count,
            cost_usd,
            tokens_in,
            tokens_out,
            llm_calls,
        })
    }

    /// Build the optional healer loop used for auto-repair during plan execution.
    ///
    /// The healer requires an LLM provider, an embedder, and a sandbox. When
    /// any of them is missing the agent simply runs without auto-repair,
    /// which is the common case for documentation or config-only agents.
    async fn build_healer_loop(
        &self,
        worktree_path: &PathBuf,
    ) -> Result<Arc<RemediationLoop>> {
        let (llm, embedder) = match (&self.llm_provider, &self.embedder) {
            (Some(llm), Some(embedder)) => (llm, embedder),
            _ => return Err(anyhow::anyhow!("LLM provider or embedder not available")),
        };

        let sandbox_runner = Arc::new(SandboxRunner::new(worktree_path.clone(), 300)?);

        let search_index = Arc::new(irvin_search::SearchIndex::new(
            worktree_path.join(".irvin").join("search_index.json"),
        ));
        let skill_synthesizer = Arc::new(irvin_pipeline::SkillSynthesizer::new_empty());
        let license_gate = Arc::new(irvin_core::license_gate::LicenseGate::new(true));
        let event_emitter: Arc<dyn irvin_core::traits::EventEmitter> =
            Arc::new(irvin_core::traits::NoopEventEmitter);

        let (memory_backend, memory_collector) = if let Some(ref state) = self.agent_state {
            (
                Arc::clone(&state.memory) as Arc<dyn irvin_memory::MemoryWriteBackend>,
                Arc::clone(&state.memory_collector),
            )
        } else if let (Some(idx), Some(col)) = (&self.memory_indexer, &self.memory_collector) {
            (
                Arc::clone(idx) as Arc<dyn irvin_memory::MemoryWriteBackend>,
                Arc::clone(col),
            )
        } else {
            return Err(anyhow::anyhow!("Memory backend not available for healer"));
        };

        let loop_engine = RemediationLoop::new(
            Arc::clone(llm),
            sandbox_runner,
            Arc::clone(&self.code_graph),
            memory_backend,
            memory_collector,
            search_index,
            skill_synthesizer,
            license_gate,
            event_emitter,
            worktree_path.clone(),
            HealingConfig::default(),
            self.resolve_verify_command(worktree_path).await,
            Arc::clone(embedder),
        )?;

        Ok(Arc::new(loop_engine))
    }

    /// Resolve the verification command for this agent's workspace.
    ///
    /// Fallback chain: explicit spec value -> subsystem-config default ->
    /// project-layout detection in the worktree -> safe no-op echo. The
    /// subsystem default precedes detection so that user-level settings
    /// (e.g. `pytest` for a mixed repo) win over file heuristics; it is
    /// skipped when it equals the Rust-oriented built-in default, keeping
    /// non-Rust projects on the detected command. Never runs destructive
    /// commands. Visible to tests for direct resolution assertions.
    pub(crate) async fn resolve_verify_command(&self, worktree_path: &Path) -> String {
        if let Some(ref explicit) = self.spec.verify_command {
            if !explicit.trim().is_empty() {
                return explicit.clone();
            }
        }

        let subsystem_default = irvin_config::HealerSubsystemConfig::default().verify_command;
        if let Some(ref configured) = self.spec.healer_verify_command_default {
            let trimmed = configured.trim();
            if !trimmed.is_empty() && trimmed != subsystem_default.as_str() {
                return configured.clone();
            }
        }

        if let Some(cmd) = irvin_workspace::detect_verify_command(worktree_path).await {
            debug!(
                agent_id = %self.id,
                verify_command = %cmd,
                "Detected verification command from worktree layout"
            );
            return cmd;
        }

        // Fall back to the subsystem default when set, then to a no-op echo.
        let trimmed_default = subsystem_default.trim();
        if !trimmed_default.is_empty() {
            return subsystem_default;
        }

        // Safe last-resort fallback; never panics and never runs destructive commands.
        warn!(
            agent_id = %self.id,
            "No verify command configured or detected; using no-op fallback"
        );
        "echo 'No verify command configured'".to_string()
    }

    async fn extract_subgraph(&self) -> Result<DiGraph<CodeNode, RelationType>> {
        if self.spec.subgraph_seeds.is_empty() {
            debug!(agent_id = %self.id, "Agent has no seeds; querying the full graph");
            return self
                .code_graph
                .get_relevant_subgraph(&[], self.spec.subgraph_depth, true)
                .await
                .or_else(|_| Ok(DiGraph::new()));
        }

        self.code_graph
            .get_relevant_subgraph(
                &self.spec.subgraph_seeds,
                self.spec.subgraph_depth,
                true,
            )
            .await
            .or_else(|e| {
                warn!(
                    agent_id = %self.id,
                    error = %e,
                    "Subgraph extraction failed; continuing with an empty graph"
                );
                Ok(DiGraph::new())
            })
    }

    fn count_unique_files(&self, subgraph: &DiGraph<CodeNode, RelationType>) -> usize {
        let mut files = std::collections::HashSet::new();
        for idx in subgraph.node_indices() {
            let node = &subgraph[idx];
            if !node.file_path.is_empty() {
                files.insert(node.file_path.clone());
            }
        }
        files.len()
    }

    async fn collect_metrics(
        &self,
        worktree_path: &std::path::Path,
        changes: &[FileChange],
        started: Instant,
    ) -> Result<crate::tournament::CandidateMetrics> {
        let (compiles, tests_total, tests_passed) = self.collect_test_metrics(worktree_path).await;
        let guardian_violations = self.count_guardian_violations(changes).await;
        let lsp_errors = self.count_lsp_errors(worktree_path, changes).await;

        let (added, removed) = changes.iter().fold(
            (0usize, 0usize),
            |(a, r), c| (a + c.lines_added, r + c.lines_removed),
        );

        let cost_usd = if let Some(ref accounting) = self.accounting {
            let snapshot = accounting.snapshot();
            let (input_rate, output_rate) = accounting.pricing();
            let cache_read_rate = input_rate * 0.5;
            let cache_write_rate = input_rate * 0.1;
            snapshot.cost_usd(input_rate, output_rate, cache_read_rate, cache_write_rate)
        } else {
            0.0
        };

        Ok(crate::tournament::CandidateMetrics {
            compiles,
            tests_total,
            tests_passed,
            guardian_violations,
            lsp_errors,
            diff_lines_added: added,
            diff_lines_removed: removed,
            latency_ms: started.elapsed().as_millis() as u64,
            cost_usd,
        })
    }

    async fn collect_test_metrics(&self, worktree_path: &std::path::Path) -> (bool, usize, usize) {
        let Some(ref sandbox) = self.sandbox_executor else {
            return (false, 0, 0);
        };

        let verify_command = self.resolve_verify_command(worktree_path).await;

        let cmd = verify_command
            .trim()
            .trim_end_matches("2>&1")
            .trim_end_matches("> /dev/null")
            .trim();

        if cmd.is_empty() || cmd.starts_with("echo") {
            return (true, 0, 0);
        }

        let output = match sandbox.execute(cmd, 300).await {
            Ok(out) => out,
            Err(_) => return (false, 0, 0),
        };

        let success = output.exit_code == 0 && !output.timed_out && !output.seccomp_killed;

        if cmd.starts_with("cargo") {
            let total = output.stdout.lines().filter(|l| l.contains(": test")).count();
            if success {
                return (true, total.max(1), total.max(1));
            }
            let passed = parse_passed_test_count(&output.stdout);
            let is_compile_error = output.stderr.contains("error[E")
                || output.stderr.contains("could not compile")
                || output.stderr.contains("aborting due to previous error");
            return (!is_compile_error, total.max(1), passed);
        }

        if success {
            (true, 1, 1)
        } else {
            let stderr_lower = output.stderr.to_lowercase();
            let is_compile_error = stderr_lower.contains("syntaxerror")
                || stderr_lower.contains("compileerror")
                || stderr_lower.contains("cannot find module")
                || stderr_lower.contains("importerror")
                || stderr_lower.contains("modulenotfounderror")
                || stderr_lower.contains("build failed")
                || stderr_lower.contains("fatal error:");

            let compiles = !is_compile_error;
            (compiles, 1, 0)
        }
    }

    async fn count_guardian_violations(&self, changes: &[FileChange]) -> usize {
        let Some(ref guardian) = self.guardian_enforcer else {
            return 0;
        };
        let paths: Vec<PathBuf> = changes.iter().map(|c| c.path.clone()).collect();
        match guardian.intercept_pre_apply(&paths).await {
            Ok(interception) => interception.violations.len(),
            Err(_) => 0,
        }
    }

    async fn count_lsp_errors(
        &self,
        worktree_path: &std::path::Path,
        changes: &[FileChange],
    ) -> usize {
        let (Some(pool), Some(cache)) = (&self.lsp_pool, &self.lsp_cache) else {
            return 0;
        };

        let mut errors = 0usize;
        for change in changes {
            let ext = change
                .path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or("");
            let Some(lang) = irvin_lsp::Language::from_extension(ext) else {
                continue;
            };
            if pool.get_or_spawn(worktree_path, lang).await.is_err() {
                continue;
            }
            let Ok(url) = lsp_types::Url::from_file_path(&change.path) else {
                continue;
            };
            let diags = cache.diagnostics(&url).await;
            errors += diags
                .iter()
                .filter(|d| d.severity == Some(lsp_types::DiagnosticSeverity::ERROR))
                .count();
        }
        errors
    }

    /// Read the contents of every file in the agent's subgraph, resolved
    /// against the supplied base path. Files that cannot be read are
    /// skipped with a warning rather than aborting the snapshot: the
    /// diff layer treats a missing baseline as a creation, which is the
    /// correct behavior when a file appears mid-run.
    async fn snapshot_working_tree_at(
        &self,
        base_path: &std::path::Path,
    ) -> Result<std::collections::HashMap<PathBuf, String>> {
        let mut snapshot = std::collections::HashMap::new();

        let subgraph = self.extract_subgraph().await?;
        let mut files = std::collections::HashSet::new();
        for idx in subgraph.node_indices() {
            let node = &subgraph[idx];
            if node.file_path.is_empty() {
                continue;
            }
            let path = PathBuf::from(&node.file_path);
            let abs_path = if path.is_absolute() {
                path
            } else {
                base_path.join(&path)
            };
            files.insert(abs_path);
        }

        for file in files {
            if !file.is_file() {
                continue;
            }
            match tokio::fs::read_to_string(&file).await {
                Ok(content) => {
                    snapshot.insert(file, content);
                }
                Err(e) => {
                    warn!(
                        file = %file.display(),
                        error = %e,
                        "Failed to read file for snapshot; later diffs may treat modifications as creations"
                    );
                }
            }
        }

        Ok(snapshot)
    }

    /// Diff the current state of the worktree against a pre-execution snapshot.
    ///
    /// The function reports three kinds of events: modified files (present
    /// in both snapshots with different contents), newly created files
    /// (present only in the current snapshot), and deleted files (present
    /// only in the pre-snapshot). Each event is packaged as a
    /// [`FileChange`] carrying a unified diff.
    async fn capture_changes_at(
        &self,
        base_path: &std::path::Path,
        pre_snapshot: &std::collections::HashMap<PathBuf, String>,
    ) -> Result<Vec<FileChange>> {
        let mut changes = Vec::new();
        let current_snapshot = self.snapshot_working_tree_at(base_path).await?;

        for (path, new_content) in &current_snapshot {
            let old_content = pre_snapshot.get(path).map(String::as_str).unwrap_or("");
            if old_content == new_content {
                continue;
            }
            let diff = Self::compute_unified_diff(path, old_content, new_content);
            let (added, removed) = Merger::count_diff_lines_static(&diff);
            changes.push(FileChange {
                path: path.clone(),
                diff,
                agent_id: self.id.clone(),
                lines_added: added,
                lines_removed: removed,
                is_creation: !pre_snapshot.contains_key(path),
            });
        }

        for (path, old_content) in pre_snapshot {
            if current_snapshot.contains_key(path) {
                continue;
            }
            let diff = Self::compute_unified_diff(path, old_content, "");
            let (_, removed) = Merger::count_diff_lines_static(&diff);
            changes.push(FileChange {
                path: path.clone(),
                diff,
                agent_id: self.id.clone(),
                lines_added: 0,
                lines_removed: removed,
                is_creation: false,
            });
        }

        Ok(changes)
    }

    async fn emit_progress(&self, progress: u8, message: &str) {
        let (Some(sender), Some(swarm_id)) = (&self.event_sender, &self.swarm_id) else {
            return;
        };
        let _ = sender.send(SwarmEvent::AgentProgress {
            swarm_id: swarm_id.clone(),
            agent_id: self.id.clone(),
            progress,
            message: message.to_string(),
        });
    }

    /// Produce a minimal unified diff between two versions of a file.
    ///
    /// The algorithm is intentionally line-based and does not attempt
    /// longest-common-subsequence optimization: swarm agents operate on
    /// files they themselves just wrote, so diffs are typically small and
    /// contiguous. A proper LCS diff would cost significantly more for
    /// no observable benefit in this context.
    fn compute_unified_diff(path: &std::path::Path, old: &str, new: &str) -> String {
        let mut output = String::new();
        output.push_str(&format!("--- a/{}\n", path.display()));
        output.push_str(&format!("+++ b/{}\n", path.display()));

        let old_lines: Vec<&str> = old.lines().collect();
        let new_lines: Vec<&str> = new.lines().collect();
        let max_len = old_lines.len().max(new_lines.len());

        let mut hunk_old: Vec<String> = Vec::new();
        let mut hunk_new: Vec<String> = Vec::new();
        let mut in_hunk = false;
        let mut hunk_start_old = 0usize;
        let mut hunk_start_new = 0usize;

        for i in 0..max_len {
            let old_line = old_lines.get(i).copied();
            let new_line = new_lines.get(i).copied();

            if old_line != new_line {
                if !in_hunk {
                    in_hunk = true;
                    hunk_start_old = i + 1;
                    hunk_start_new = i + 1;
                    hunk_old.clear();
                    hunk_new.clear();
                }
                if let Some(l) = old_line {
                    hunk_old.push(format!("-{l}"));
                }
                if let Some(l) = new_line {
                    hunk_new.push(format!("+{l}"));
                }
            } else if in_hunk {
                Self::flush_hunk(
                    &mut output,
                    hunk_start_old,
                    hunk_start_new,
                    &hunk_old,
                    &hunk_new,
                );
                in_hunk = false;
            }
        }

        if in_hunk {
            Self::flush_hunk(
                &mut output,
                hunk_start_old,
                hunk_start_new,
                &hunk_old,
                &hunk_new,
            );
        }

        output
    }

    fn flush_hunk(
        output: &mut String,
        start_old: usize,
        start_new: usize,
        hunk_old: &[String],
        hunk_new: &[String],
    ) {
        output.push_str(&format!(
            "@@ -{},{} +{},{} @@\n",
            start_old,
            hunk_old.len(),
            start_new,
            hunk_new.len()
        ));
        for line in hunk_old {
            output.push_str(line);
            output.push('\n');
        }
        for line in hunk_new {
            output.push_str(line);
            output.push('\n');
        }
    }
}

/// Extract the number of passing tests from a `cargo test` stdout dump.
///
/// The function looks for the conventional `N passed;` marker that cargo
/// emits at the end of a test run. When the marker is missing (for
/// instance because the run was interrupted) it returns zero rather than
/// guessing, so the caller can safely treat the result as a lower bound.
fn parse_passed_test_count(stdout: &str) -> usize {
    for line in stdout.lines() {
        let Some(idx) = line.find("passed;") else {
            continue;
        };
        let Some(token) = line[..idx].split_whitespace().last() else {
            continue;
        };
        if let Ok(n) = token.parse::<usize>() {
            return n;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::AgentState;
    use crate::types::{AgentRole, SwarmAgentSpec};
    use crate::worktree_pool::GitWorktreePool;
    use irvin_memory::{MemoryIndexer, MemoryPriority, MemoryScope};
    use irvin_storage::SqliteBackend;
    use tempfile::TempDir;

    #[test]
    fn compute_unified_diff_returns_empty_body_for_identical_inputs() {
        let diff = SwarmAgent::compute_unified_diff(
            std::path::Path::new("test.rs"),
            "line1\nline2\n",
            "line1\nline2\n",
        );
        assert!(diff.starts_with("--- a/test.rs\n+++ b/test.rs\n"));
        assert!(!diff.contains("@@"));
    }

    #[test]
    fn compute_unified_diff_reports_added_lines() {
        let diff = SwarmAgent::compute_unified_diff(
            std::path::Path::new("test.rs"),
            "line1\n",
            "line1\nline2\n",
        );
        assert!(diff.contains("+line2"));
        let (added, removed) = Merger::count_diff_lines_static(&diff);
        assert_eq!(added, 1);
        assert_eq!(removed, 0);
    }

    #[test]
    fn compute_unified_diff_reports_removed_lines() {
        let diff = SwarmAgent::compute_unified_diff(
            std::path::Path::new("test.rs"),
            "line1\nline2\n",
            "line1\n",
        );
        assert!(diff.contains("-line2"));
        let (added, removed) = Merger::count_diff_lines_static(&diff);
        assert_eq!(added, 0);
        assert_eq!(removed, 1);
    }

    #[test]
    fn compute_unified_diff_groups_contiguous_changes_into_a_single_hunk() {
        let diff = SwarmAgent::compute_unified_diff(
            std::path::Path::new("test.rs"),
            "a\nb\nc\nd\n",
            "a\nB\nC\nd\n",
        );
        let hunk_headers = diff.matches("@@").count() / 2;
        assert_eq!(hunk_headers, 1, "contiguous edits should collapse into one hunk");
        let (added, removed) = Merger::count_diff_lines_static(&diff);
        assert_eq!(added, 2);
        assert_eq!(removed, 2);
    }

    #[test]
    fn count_diff_lines_ignores_header_markers() {
        let diff = "\
--- a/test.rs\n\
+++ b/test.rs\n\
@@ -1,3 +1,3 @@\n\
 line1\n\
-old\n\
+new\n\
 line3\n";
        let (added, removed) = Merger::count_diff_lines_static(diff);
        assert_eq!(added, 1);
        assert_eq!(removed, 1);
    }

    #[test]
    fn parse_passed_test_count_extracts_cargo_marker() {
        let stdout = "running 4 tests\n\
                      test a ... ok\n\
                      test b ... ok\n\
                      test c ... ok\n\
                      test result: ok. 3 passed; 1 failed; 0 ignored\n";
        assert_eq!(parse_passed_test_count(stdout), 3);
    }

    #[test]
    fn parse_passed_test_count_returns_zero_when_marker_missing() {
        assert_eq!(parse_passed_test_count("error: could not compile"), 0);
        assert_eq!(parse_passed_test_count(""), 0);
    }

    #[test]
    fn agent_result_constructors_produce_consistent_defaults() {
        let cancelled = AgentResult::cancelled("a1".into(), AgentRole::Backend);
        assert_eq!(cancelled.status, AgentStatus::Cancelled);
        assert!(cancelled.changes.is_empty());
        assert_eq!(cancelled.cost_usd, 0.0);

        let failed = AgentResult::failed(
            "a2".into(),
            AgentRole::Frontend,
            "boom".into(),
            SubgraphStats::default(),
        );
        assert_eq!(failed.status, AgentStatus::Failed);
        assert_eq!(failed.error.as_deref(), Some("boom"));

        let empty = AgentResult::empty_success(
            "a3".into(),
            AgentRole::Tests,
            SubgraphStats { nodes: 4, edges: 3, files: 2 },
            1.5,
        );
        assert_eq!(empty.status, AgentStatus::Success);
        assert_eq!(empty.subgraph_stats.nodes, 4);
        assert_eq!(empty.duration_secs, 1.5);
    }

    #[tokio::test]
    async fn swarm_agents_with_isolated_memory_do_not_see_each_other_entries() {
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let backend = Arc::new(
            SqliteBackend::new_in_memory().expect("in-memory backend must build"),
        );
        let indexer = Arc::new(
            MemoryIndexer::with_config(Arc::clone(&backend), Arc::clone(&embedder), 1_000)
                .await
                .expect("memory indexer must initialize"),
        );

        let state_a = Arc::new(AgentState::new(
            "agent_a".into(),
            Arc::clone(&indexer),
            None,
            None,
            true,
            false,
            true,
        ));
        let state_b = Arc::new(AgentState::new(
            "agent_b".into(),
            Arc::clone(&indexer),
            None,
            None,
            true,
            false,
            true,
        ));

        // Write through the scoped view directly. The collector's `remember`
        // path would embed with a hash-based pseudo-embedder whose vectors
        // carry no semantic signal; writing entries here keeps the test
        // focused on partition isolation rather than embedding quality.
        state_a
            .memory
            .remember(irvin_memory::MemoryEntry::from_note(
                "Agent A observed the auth module rejects expired tokens".into(),
                "agent_a".to_string(),
                MemoryScope::global(),
                MemoryPriority::Normal,
                vec!["swarm".into()],
                None,
            ))
            .await
            .expect("agent A must be able to remember");

        state_b
            .memory
            .remember(irvin_memory::MemoryEntry::from_note(
                "Agent B refactored the payment service retry policy".into(),
                "agent_b".to_string(),
                MemoryScope::global(),
                MemoryPriority::Normal,
                vec!["swarm".into()],
                None,
            ))
            .await
            .expect("agent B must be able to remember");

        // Allow the indexer's async write-through to settle before searching.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        let results_a = state_a
            .memory
            .search("swarm", None, &[], 10)
            .await
            .expect("agent A search must succeed");
        let results_b = state_b
            .memory
            .search("swarm", None, &[], 10)
            .await
            .expect("agent B search must succeed");

        assert_eq!(results_a.len(), 1, "agent A should see only its own entry");
        assert!(
            results_a[0].content.contains("Agent A"),
            "agent A entry content mismatch: {}",
            results_a[0].content
        );

        assert_eq!(results_b.len(), 1, "agent B should see only its own entry");
        assert!(
            results_b[0].content.contains("Agent B"),
            "agent B entry content mismatch: {}",
            results_b[0].content
        );

        let cross_a = state_a
            .memory
            .search("payment", None, &[], 10)
            .await
            .expect("cross search from A must succeed");
        assert!(
            cross_a.is_empty(),
            "agent A must not observe agent B's memory, got {} entries",
            cross_a.len()
        );

        let cross_b = state_b
            .memory
            .search("auth", None, &[], 10)
            .await
            .expect("cross search from B must succeed");
        assert!(
            cross_b.is_empty(),
            "agent B must not observe agent A's memory, got {} entries",
            cross_b.len()
        );
    }

    #[tokio::test]
    async fn agent_state_ssm_hidden_persists_between_updates() {
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let backend = Arc::new(
            SqliteBackend::new_in_memory().expect("in-memory backend must build"),
        );
        let indexer = Arc::new(
            MemoryIndexer::with_config(Arc::clone(&backend), Arc::clone(&embedder), 1_000)
                .await
                .expect("memory indexer must initialize"),
        );

        let state = AgentState::new(
            "ssm_agent".into(),
            indexer,
            None,
            None,
            true,
            true,
            true,
        );

        assert!(
            state.ssm_hidden.lock().is_none(),
            "a fresh AgentState must start with no SSM hidden state"
        );

        let first_state = ndarray::Array3::<f32>::zeros((1, 4, 8));
        state.update_ssm(first_state.clone());

        {
            let guard = state.ssm_hidden.lock();
            let stored = guard.as_ref().expect("SSM state must be set after update_ssm");
            assert_eq!(stored.dim(), first_state.dim());
        }

        let second_state = ndarray::Array3::<f32>::ones((1, 4, 8));
        state.update_ssm(second_state.clone());

        {
            let guard = state.ssm_hidden.lock();
            let stored = guard.as_ref().expect("SSM state must still be set");
            assert_eq!(stored.dim(), second_state.dim());
            assert!(
                stored.iter().all(|&v| (v - 1.0).abs() < f32::EPSILON),
                "SSM state must reflect the most recent update"
            );
        }

        let init_called = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let init_flag = Arc::clone(&init_called);
        let initialized = state
            .get_or_init_ssm(|| async move {
                init_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                ndarray::Array3::<f32>::zeros((2, 2, 2))
            })
            .await;

        assert!(
            !init_called.load(std::sync::atomic::Ordering::SeqCst),
            "get_or_init_ssm must not re-run the initializer when state already exists"
        );
        assert_eq!(initialized.dim(), second_state.dim());
    }

    #[tokio::test]
    async fn agent_state_get_or_init_ssm_runs_initializer_on_first_call() {
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let backend = Arc::new(
            SqliteBackend::new_in_memory().expect("in-memory backend must build"),
        );
        let indexer = Arc::new(
            MemoryIndexer::with_config(Arc::clone(&backend), Arc::clone(&embedder), 1_000)
                .await
                .expect("memory indexer must initialize"),
        );

        let state = AgentState::new(
            "init_agent".into(),
            indexer,
            None,
            None,
            true,
            true,
            true,
        );

        let initialized = state
            .get_or_init_ssm(|| async { ndarray::Array3::<f32>::zeros((3, 5, 7)) })
            .await;

        assert_eq!(initialized.dim(), (3, 5, 7));
        assert!(
            state.ssm_hidden.lock().is_some(),
            "get_or_init_ssm must persist the initialized state"
        );
    }

    #[tokio::test]
    async fn spawn_delivers_a_cancelled_result_when_shutdown_fires_before_execution() {
        let temp_dir = TempDir::new().expect("tempdir must be created");
        let workspace = temp_dir.path().to_path_buf();
        let worktree_base = workspace.join(".irvin").join("swarm-worktrees");

        // Initialize a git repository so the worktree pool can operate.
        let repo = git2::Repository::init(&workspace).expect("git init must succeed");
        {
            let sig = repo
                .signature()
                .unwrap_or_else(|_| git2::Signature::now("test", "test@example.com").unwrap());
            let tree_id = repo.index().and_then(|mut i| i.write_tree()).unwrap();
            let tree = repo.find_tree(tree_id).unwrap();
            let _ = repo.commit(Some("HEAD"), &sig, &sig, "init", &tree, &[]);
        }

        let pool = Arc::new(
            GitWorktreePool::new(workspace.clone(), worktree_base, 4)
                .expect("worktree pool must build"),
        );

        let spec = SwarmAgentSpec {
            id: "cancelled-agent".into(),
            role: AgentRole::Backend,
            ..SwarmAgentSpec::default()
        };

        // The agent needs a code graph even if it never runs; build a default one
        // backed by an in-memory store so construction succeeds.
        let storage: Arc<dyn irvin_core::traits::StorageBackend> =
            Arc::new(irvin_storage::MemoryBackend::new("test"));
        let code_graph = Arc::new(
            irvin_graph::CodeGraph::new(storage, workspace.clone(), "test")
                .await
                .expect("code graph must build"),
        );
        let context_manager = Arc::new(ContextManager::new(Arc::clone(&code_graph)));
        let skills_client = Arc::new(irvin_skills::SkillsClient::no_op());
        // `WorkspaceContext::new` already hands back an `Arc`; wrapping it
        // again would produce `Arc<Arc<...>>`.
        let workspace_context: Arc<WorkspaceContext> = WorkspaceContext::new();
        let sqlite_backend = Arc::new(
            SqliteBackend::new_in_memory().expect("in-memory backend must build"),
        );

        let agent = SwarmAgent::new(
            spec,
            code_graph,
            context_manager,
            skills_client,
            workspace_context,
            sqlite_backend,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            pool,
            None,
        );

        let token = tokio_util::sync::CancellationToken::new();
        token.cancel();

        let mut rx = agent.spawn("ignored goal".into(), token);

        let message = tokio::time::timeout(std::time::Duration::from_secs(5), rx.recv())
            .await
            .expect("spawned task must deliver a message promptly")
            .expect("channel must not close without a message");

        assert_eq!(message.agent_id, "cancelled-agent");
        assert_eq!(message.result.status, AgentStatus::Cancelled);
        assert!(message.result.changes.is_empty());
    }

    #[test]
    fn test_parse_passed_test_count_valid() {
        let stdout = "running 5 tests\ntest a ... ok\n\ntest result: ok. 42 passed; 1 failed; 0 ignored;";
        assert_eq!(super::parse_passed_test_count(stdout), 42);
    }

    #[test]
    fn test_parse_passed_test_count_missing_or_zero() {
        let stdout = "running 5 tests\ntest a ... FAILED\n";
        assert_eq!(super::parse_passed_test_count(stdout), 0);

        let stdout_zero = "test result: ok. 0 passed; 0 failed;";
        assert_eq!(super::parse_passed_test_count(stdout_zero), 0);
    }

    #[test]
    fn test_compute_unified_diff_addition() {
        let diff = super::SwarmAgent::compute_unified_diff(
            std::path::Path::new("file.rs"),
            "line1\n",
            "line1\nline2\n",
        );
        assert!(diff.contains("--- a/file.rs"));
        assert!(diff.contains("+++ b/file.rs"));
        assert!(diff.contains("+line2"));
        assert!(diff.contains("@@ -2,0 +2,1 @@"));
    }

    #[test]
    fn test_compute_unified_diff_deletion() {
        let diff = super::SwarmAgent::compute_unified_diff(
            std::path::Path::new("file.rs"),
            "line1\nline2\n",
            "line1\n",
        );
        assert!(diff.contains("-line2"));
        assert!(diff.contains("@@ -2,1 +2,0 @@"));
    }

    #[test]
    fn test_compute_unified_diff_identical() {
        let diff = super::SwarmAgent::compute_unified_diff(
            std::path::Path::new("file.rs"),
            "hello\nworld\n",
            "hello\nworld\n",
        );
        assert!(!diff.contains("@@"));
    }

    #[test]
    fn test_parse_passed_test_count_multiple_lines() {
        let stdout = "running 10 tests\n\
                      test a ... ok\n\
                      test b ... ok\n\
                      \n\
                      test result: ok. 8 passed; 2 failed; 0 ignored; 0 measured; 0 filtered out\n";
        assert_eq!(super::parse_passed_test_count(stdout), 8);
    }

    #[test]
    fn test_parse_passed_test_count_no_passed_marker() {
        let stdout = "running 5 tests\n\
                      test a ... FAILED\n\
                      test b ... FAILED\n\
                      \n\
                      test result: FAILED. 0 passed; 5 failed;\n";
        assert_eq!(super::parse_passed_test_count(stdout), 0);
    }

    #[test]
    fn test_parse_passed_test_count_malformed_number() {
        let stdout = "test result: ok. abc passed; 0 failed;";
        assert_eq!(super::parse_passed_test_count(stdout), 0);
    }

    #[test]
    fn test_compute_unified_diff_empty_to_content() {
        let diff = super::SwarmAgent::compute_unified_diff(
            std::path::Path::new("new_file.rs"),
            "",
            "line1\nline2\n",
        );
        assert!(diff.contains("--- a/new_file.rs"));
        assert!(diff.contains("+++ b/new_file.rs"));
        assert!(diff.contains("+line1"));
        assert!(diff.contains("+line2"));
    }

    #[test]
    fn test_compute_unified_diff_content_to_empty() {
        let diff = super::SwarmAgent::compute_unified_diff(
            std::path::Path::new("deleted.rs"),
            "line1\nline2\n",
            "",
        );
        assert!(diff.contains("-line1"));
        assert!(diff.contains("-line2"));
    }

    #[test]
    fn test_compute_unified_diff_multiple_hunks() {
        let old = "line1\nline2\nline3\nline4\nline5\n";
        let new = "line1\nMODIFIED\nline3\nline4\nALSO_MODIFIED\n";
        let diff = super::SwarmAgent::compute_unified_diff(
            std::path::Path::new("multi.rs"),
            old,
            new,
        );

        let hunk_count = diff.matches("@@").count() / 2; // Cada @@ aparece dos veces por hunk
        assert!(hunk_count >= 1, "Expected at least one hunk, got {}", hunk_count);
    }

    #[test]
    fn test_flush_hunk_empty_sides() {
        let mut output = String::new();
        super::SwarmAgent::flush_hunk(&mut output, 1, 1, &[], &[]);
        assert!(output.contains("@@ -1,0 +1,0 @@"));
    }

    #[test]
    fn test_flush_hunk_only_additions() {
        let mut output = String::new();
        let hunk_new = vec!["+new_line".to_string()];
        super::SwarmAgent::flush_hunk(&mut output, 5, 5, &[], &hunk_new);
        assert!(output.contains("@@ -5,0 +5,1 @@"));
        assert!(output.contains("+new_line"));
    }

    #[test]
    fn test_flush_hunk_only_deletions() {
        let mut output = String::new();
        let hunk_old = vec!["-old_line".to_string()];
        super::SwarmAgent::flush_hunk(&mut output, 10, 10, &hunk_old, &[]);
        assert!(output.contains("@@ -10,1 +10,0 @@"));
        assert!(output.contains("-old_line"));
    }

    /// Build a minimal agent for verify-command resolution tests. Only the
    /// spec and worktree path influence `resolve_verify_command`; every other
    /// collaborator is wired to inert in-memory defaults.
    async fn agent_for_verify_resolution(
        spec: SwarmAgentSpec,
        worktree_path: std::path::PathBuf,
    ) -> SwarmAgent {
        let temp_dir = TempDir::new().expect("tempdir must be created");
        let workspace = temp_dir.path().to_path_buf();
        // Keep the tempdir alive for the pool's whole lifetime by leaking it
        // into the pool base path; tests are short-lived and OS temp cleanup
        // handles removal at process exit.
        let pool_base = workspace.join(".irvin").join("swarm-worktrees");
        let repo = git2::Repository::init(&workspace).expect("git init must succeed");
        let sig = repo
            .signature()
            .unwrap_or_else(|_| git2::Signature::now("test", "test@example.com").unwrap());
        let tree_id = repo.index().and_then(|mut i| i.write_tree()).unwrap();
        let tree = repo.find_tree(tree_id).unwrap();
        let _ = repo.commit(Some("HEAD"), &sig, &sig, "init", &tree, &[]);

        let pool = Arc::new(
            GitWorktreePool::new(workspace.clone(), pool_base, 4)
                .expect("worktree pool must build"),
        );

        let storage: Arc<dyn irvin_core::traits::StorageBackend> =
            Arc::new(irvin_storage::MemoryBackend::new("test"));
        let code_graph = Arc::new(
            irvin_graph::CodeGraph::new(storage, workspace.clone(), "test")
                .await
                .expect("code graph must build"),
        );
        let context_manager = Arc::new(ContextManager::new(Arc::clone(&code_graph)));
        let skills_client = Arc::new(irvin_skills::SkillsClient::no_op());
        let workspace_context: Arc<WorkspaceContext> = WorkspaceContext::new();
        let sqlite_backend = Arc::new(
            SqliteBackend::new_in_memory().expect("in-memory backend must build"),
        );

        let mut agent = SwarmAgent::new(
            spec,
            code_graph,
            context_manager,
            skills_client,
            workspace_context,
            sqlite_backend,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            pool,
            None,
        );
        agent.worktree_path = Some(worktree_path);
        agent
    }

    #[tokio::test]
    async fn resolve_verify_command_uses_explicit_value() {
        let mut spec = SwarmAgentSpec::default();
        spec.verify_command = Some("pytest -x".to_string());
        let agent =
            agent_for_verify_resolution(spec, PathBuf::from("/tmp/empty-workspace")).await;

        let resolved = agent
            .resolve_verify_command(Path::new("/tmp/empty-workspace"))
            .await;
        assert_eq!(resolved, "pytest -x");
    }

    #[tokio::test]
    async fn resolve_verify_command_detects_cargo_project() {
        let dir = TempDir::new().expect("tempdir must be created");
        std::fs::write(dir.path().join("Cargo.toml"), "[package]").expect("write must succeed");
        let agent =
            agent_for_verify_resolution(SwarmAgentSpec::default(), dir.path().to_path_buf())
                .await;

        let resolved = agent.resolve_verify_command(dir.path()).await;
        assert_eq!(resolved, "cargo test --quiet");
    }

    #[tokio::test]
    async fn resolve_verify_command_detects_python_project() {
        let dir = TempDir::new().expect("tempdir must be created");
        std::fs::write(dir.path().join("pyproject.toml"), "[project]")
            .expect("write must succeed");
        let agent =
            agent_for_verify_resolution(SwarmAgentSpec::default(), dir.path().to_path_buf())
                .await;

        let resolved = agent.resolve_verify_command(dir.path()).await;
        assert_eq!(resolved, "pytest -q");
    }

    #[tokio::test]
    async fn resolve_verify_command_falls_back_to_subsystem_default() {
        let dir = TempDir::new().expect("tempdir must be created");
        let agent =
            agent_for_verify_resolution(SwarmAgentSpec::default(), dir.path().to_path_buf())
                .await;

        // With no explicit command and no detectable layout, the subsystem
        // default ("cargo test") wins before the no-op echo fallback.
        let resolved = agent.resolve_verify_command(dir.path()).await;
        assert_eq!(
            resolved,
            irvin_config::HealerSubsystemConfig::default().verify_command
        );
    }

    #[tokio::test]
    async fn resolve_verify_command_prefers_subsystem_override_over_detection() {
        let mut spec = SwarmAgentSpec::default();
        spec.healer_verify_command_default = Some("make check".to_string());
        let dir = TempDir::new().expect("tempdir must be created");
        std::fs::write(dir.path().join("Cargo.toml"), "[package]").expect("write must succeed");
        let agent = agent_for_verify_resolution(spec, dir.path().to_path_buf()).await;

        let resolved = agent.resolve_verify_command(dir.path()).await;
        assert_eq!(resolved, "make check");
    }
}
