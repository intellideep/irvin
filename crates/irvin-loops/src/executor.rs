//! Plan execution engine supporting both sequential and concurrent task
//! dispatch within a loop iteration.
//!
//! The executor receives a fully formed plan from the task generator and
//! runs every task to completion while holding an exclusive workspace lock
//! so that no other loop or external process can mutate the working tree
//! concurrently. When the plan contains more than two tasks and the loop
//! configuration allows parallel execution, the executor builds a directed
//! acyclic graph from the task dependency edges and dispatches independent
//! tasks into a bounded task pool. Tasks whose dependencies have not yet
//! completed remain queued until all predecessors report success. If the
//! parallel path encounters an unrecoverable error the executor falls back
//! to sequential execution so that the iteration can still make progress.
//!
//! Before any task runs, the executor ensures that the expected git branch
//! exists in the workspace, creating it from the current HEAD when
//! necessary. After execution finishes, every task result is mapped into a
//! TaskOutcome that the evaluator consumes to compute the iteration score.

use super::types::{LoopState, TaskOutcome};
use irvin_context::ContextManager;
use irvin_git::GitRepo;
use irvin_planner::types::{Plan, Task, TaskStatus};
use irvin_planner::PlanExecutor;
use irvin_skills::SkillsClient;
use irvin_storage::SqliteBackend;
use irvin_workspace::{WorkspaceContext, WorkspaceLock};
use irvin_core::{IrvinError, Result};
use irvin_graph::CodeGraph;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use tokio::task::JoinSet;
use tracing::{info, warn};

/// Executes plan tasks inside a loop iteration, either sequentially or in
/// parallel depending on the loop configuration and plan size. The executor
/// holds a workspace lock for the entire duration of execution and ensures
/// the working tree is on the correct git branch before dispatching any
/// task.
#[derive(Debug)]
pub struct LoopTaskExecutor {
    workspace_context: Arc<WorkspaceContext>,
    backend: Arc<SqliteBackend>,
}

impl LoopTaskExecutor {
    /// Creates a new executor bound to a shared workspace context and a
    /// SQLite backend used for persisting plan state during execution.
    pub fn new(workspace_context: Arc<WorkspaceContext>, backend: Arc<SqliteBackend>) -> Self {
        Self {
            workspace_context,
            backend,
        }
    }

    /// Runs every task in the plan and returns one outcome per task.
    ///
    /// The method acquires an exclusive workspace lock, verifies that the
    /// correct git branch is checked out, and then dispatches tasks either
    /// in parallel or sequentially. Parallel execution is chosen when the
    /// caller requests it and the plan contains more than two tasks. If
    /// the parallel path fails for any reason the executor transparently
    /// falls back to sequential execution so the iteration is never lost.
    #[allow(clippy::too_many_arguments)]
    pub async fn execute_with_context(
        &self,
        plan: &Plan,
        state: &LoopState,
        code_graph: &Arc<CodeGraph>,
        context_manager: &Arc<ContextManager>,
        skills_client: &Arc<SkillsClient>,
        parallel: bool,
        llm_provider: Option<&Arc<dyn irvin_providers::traits::LLMProvider>>,
        guardian_enforcer: Option<&Arc<irvin_guardian::interceptor::GuardianInterceptor>>,
        lsp_pool: Option<&Arc<irvin_lsp::LspPool>>,
        lsp_cache: Option<&Arc<irvin_lsp::LspCache>>,
        sandbox_executor: Option<&Arc<irvin_sandbox::SandboxExecutor>>,
        memory_indexer: Option<&Arc<dyn irvin_memory::MemoryWriteBackend>>,
        memory_collector: Option<&Arc<irvin_memory::MemoryCollector>>,
        embedder: Option<&Arc<irvin_inference::SentenceEmbedder>>,
    ) -> Result<Vec<TaskOutcome>> {
        let start = Instant::now();
        info!(loop_id = %state.id, tasks = plan.total_tasks, parallel, "Executing plan");

        let _lock = WorkspaceLock::acquire(&state.workspace_path)
            .map_err(|e| IrvinError::internal(format!("Workspace lock failed: {}", e)))?;
        Self::ensure_branch(&state.workspace_path, &state.branch_name).await?;

        let skill_hint = skills_client
            .retrieve_skill(&state.goal)
            .await
            .unwrap_or(None);

        let outcomes = if parallel && plan.total_tasks > 2 {
            match self
                .execute_parallel(
                    plan,
                    state,
                    code_graph,
                    context_manager,
                    skills_client,
                    skill_hint.clone(),
                )
                .await
            {
                Ok(o) => o,
                Err(e) => {
                    warn!("Parallel failed: {}, falling back to sequential", e);
                    self.execute_sequential(
                        plan,
                        state,
                        code_graph,
                        context_manager,
                        skills_client,
                        llm_provider,
                        guardian_enforcer,
                        lsp_pool,
                        lsp_cache,
                        sandbox_executor,
                        memory_indexer,
                        memory_collector,
                        embedder,
                        skill_hint,
                    )
                    .await?
                }
            }
        } else {
            self.execute_sequential(
                plan,
                state,
                code_graph,
                context_manager,
                skills_client,
                llm_provider,
                guardian_enforcer,
                lsp_pool,
                lsp_cache,
                sandbox_executor,
                memory_indexer,
                memory_collector,
                embedder,
                skill_hint,
            )
            .await?
        };

        info!(loop_id = %state.id, duration = start.elapsed().as_secs_f64(),
              success = outcomes.iter().filter(|o| o.success).count(),
              failed = outcomes.iter().filter(|o| !o.success).count(),
              "Plan execution finished");
        Ok(outcomes)
    }

    /// Runs every task in topological order, one at a time, using the full
    /// set of optional subsystems passed by the caller. This is the default
    /// execution path and is also used as a fallback when the parallel
    /// scheduler encounters an error.
    #[allow(clippy::too_many_arguments)]
    async fn execute_sequential(
        &self,
        plan: &Plan,
        state: &LoopState,
        code_graph: &Arc<CodeGraph>,
        context_manager: &Arc<ContextManager>,
        skills_client: &Arc<SkillsClient>,
        llm_provider: Option<&Arc<dyn irvin_providers::traits::LLMProvider>>,
        guardian_enforcer: Option<&Arc<irvin_guardian::interceptor::GuardianInterceptor>>,
        lsp_pool: Option<&Arc<irvin_lsp::LspPool>>,
        lsp_cache: Option<&Arc<irvin_lsp::LspCache>>,
        sandbox_executor: Option<&Arc<irvin_sandbox::SandboxExecutor>>,
        memory_indexer: Option<&Arc<dyn irvin_memory::MemoryWriteBackend>>,
        memory_collector: Option<&Arc<irvin_memory::MemoryCollector>>,
        embedder: Option<&Arc<irvin_inference::SentenceEmbedder>>,
        skill_hint: Option<String>,
    ) -> Result<Vec<TaskOutcome>> {
        let store = Arc::new(
            irvin_planner::persistence::PlanStore::new(Arc::clone(&self.backend))
                .map_err(|e| IrvinError::storage(format!("PlanStore init failed: {}", e)))?,
        );
        let workspace_context = WorkspaceContext::new();
        let mut executor = PlanExecutor::with_context_and_cancellation(
            plan.clone(),
            state.workspace_path.clone(),
            Arc::clone(code_graph),
            Arc::clone(context_manager),
            Arc::clone(skills_client),
            store,
            tokio_util::sync::CancellationToken::new(),
            None,
            workspace_context,
            llm_provider.cloned(),
            guardian_enforcer.cloned(),
            lsp_pool.cloned(),
            lsp_cache.cloned(),
            sandbox_executor.cloned(),
            memory_indexer.cloned(),
            memory_collector.cloned(),
            embedder.cloned(),
        )
        .map_err(|e| IrvinError::internal(format!("PlanExecutor init failed: {}", e)))?
        .with_skill_hint(skill_hint);
        let _ = executor.execute().await;
        Ok(Self::outcomes_from_plan(&executor.plan))
    }

    /// Dispatches independent tasks concurrently by walking the dependency
    /// DAG. Tasks are placed into a ready queue once all of their
    /// predecessors have completed. The number of tasks running at the same
    /// time is capped at the lesser of the available CPU parallelism and
    /// eight. Only the code graph, context manager, skills client and
    /// storage backend are forwarded to individual tasks; heavier subsystems
    /// such as the LLM provider and guardian are reserved for the sequential
    /// path.
    async fn execute_parallel(
        &self,
        plan: &Plan,
        state: &LoopState,
        code_graph: &Arc<CodeGraph>,
        context_manager: &Arc<ContextManager>,
        skills_client: &Arc<SkillsClient>,
        skill_hint: Option<String>,
    ) -> Result<Vec<TaskOutcome>> {
        let mut indegree: HashMap<String, usize> = HashMap::new();
        let mut dependents: HashMap<String, Vec<String>> = HashMap::new();
        for (id, task) in &plan.tasks {
            indegree.entry(id.clone()).or_insert(task.dependencies.len());
            for dep in &task.dependencies {
                dependents.entry(dep.clone()).or_default().push(id.clone());
            }
        }

        let max_concurrent = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(8);

        let mut ready: VecDeque<String> = indegree
            .iter()
            .filter_map(|(id, &deg)| if deg == 0 { Some(id.clone()) } else { None })
            .collect();

        let mut outcomes: Vec<TaskOutcome> = Vec::new();
        let mut completed: HashSet<String> = HashSet::new();
        let mut join_set = JoinSet::new();

        while !ready.is_empty() || !join_set.is_empty() {
            while let Some(task_id) = ready.pop_front() {
                if join_set.len() >= max_concurrent {
                    break;
                }
                let task = match plan.tasks.get(&task_id) {
                    Some(t) => t.clone(),
                    None => {
                        warn!(task_id = %task_id, "Task not found in plan, skipping");
                        continue;
                    }
                };
                let ws = state.workspace_path.clone();
                let cg = Arc::clone(code_graph);
                let cm = Arc::clone(context_manager);
                let sc = Arc::clone(skills_client);
                let backend = Arc::clone(&self.backend);
                let hint = skill_hint.clone();
                join_set.spawn(async move {
                    Self::run_single_task(task, ws, cg, cm, sc, backend, hint).await
                });
            }

            if let Some(res) = join_set.join_next().await {
                let (task_id, outcome) = res
                    .map_err(|e| IrvinError::internal(format!("Join error: {}", e)))??;
                completed.insert(task_id.clone());

                if let Some(deps) = dependents.get(&task_id) {
                    for dep in deps {
                        if let Some(deg) = indegree.get_mut(dep) {
                            *deg = deg.saturating_sub(1);
                            if *deg == 0 {
                                ready.push_back(dep.clone());
                            }
                        }
                    }
                }
                outcomes.push(outcome);
            }
        }

        Ok(outcomes)
    }

    /// Executes a single task in isolation by wrapping it in a one-task
    /// plan and running it through the standard plan executor. This is the
    /// unit of work used by the parallel scheduler.
    async fn run_single_task(
        task: Task,
        workspace: PathBuf,
        code_graph: Arc<CodeGraph>,
        context_manager: Arc<ContextManager>,
        skills_client: Arc<SkillsClient>,
        backend: Arc<SqliteBackend>,
        skill_hint: Option<String>,
    ) -> Result<(String, TaskOutcome)> {
        let start = Instant::now();
        let id = task.id.clone();
        let store = irvin_planner::persistence::PlanStore::new(Arc::clone(&backend))
            .map_err(|e| IrvinError::storage(format!("PlanStore init failed: {}", e)))?;
        let workspace_context = WorkspaceContext::new();
        let mut single_plan = Plan::new(format!("single:{}", id));
        single_plan.add_task(task);
        single_plan
            .compute_topological_order()
            .map_err(|e| IrvinError::validation(format!("Topo: {}", e)))?;

        let mut executor = PlanExecutor::with_context_and_cancellation(
            single_plan,
            workspace,
            code_graph,
            context_manager,
            skills_client,
            Arc::new(store),
            tokio_util::sync::CancellationToken::new(),
            None,
            workspace_context,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .map_err(|e| IrvinError::internal(format!("PlanExecutor init failed: {}", e)))?
        .with_skill_hint(skill_hint);
        let result = executor.execute().await;
        let duration = start.elapsed().as_millis() as u64;

        let outcome = match result {
            Ok(_) => {
                let t = executor.plan.tasks.get(&id).ok_or_else(|| {
                    IrvinError::internal(format!("Task {} not found after execution", id))
                })?;
                TaskOutcome::success(
                    id.clone(),
                    t.result.clone().unwrap_or_else(|| "OK".into()),
                    duration,
                    Vec::new(),
                )
            }
            Err(e) => TaskOutcome::failure(id.clone(), e.to_string(), duration),
        };
        Ok((id, outcome))
    }

    /// Maps every task in a finished plan into a TaskOutcome that the loop
    /// evaluator can consume. Tasks whose status is Success or Skipped are
    /// reported as successful; every other status is reported as a failure.
    fn outcomes_from_plan(plan: &Plan) -> Vec<TaskOutcome> {
        plan.tasks
            .values()
            .map(|t| {
                let success = matches!(t.status, TaskStatus::Success | TaskStatus::Skipped);
                let duration = t.duration_seconds().unwrap_or(0) * 1000;
                if success {
                    TaskOutcome::success(
                        t.id.clone(),
                        t.result.clone().unwrap_or_else(|| "OK".into()),
                        duration,
                        Vec::new(),
                    )
                } else {
                    TaskOutcome::failure(
                        t.id.clone(),
                        t.result.clone().unwrap_or_else(|| "Failed".into()),
                        duration,
                    )
                }
            })
            .collect()
    }

    /// Ensures that the workspace is checked out on the expected branch. If
    /// the branch already exists it is checked out; otherwise it is created
    /// from the current HEAD and then checked out. When the workspace is
    /// already on the target branch the method returns immediately.
    pub async fn ensure_branch(workspace_path: &PathBuf, branch_name: &str) -> Result<()> {
        let repo = GitRepo::open(workspace_path)
            .map_err(|e| IrvinError::internal(format!("Git open failed: {}", e)))?;
        let current = repo.current_branch().unwrap_or_default();
        if current == branch_name {
            return Ok(());
        }
        if repo.checkout_branch(branch_name).is_ok() {
            info!("Switched to branch: {}", branch_name);
            return Ok(());
        }
        repo.create_and_switch_branch(branch_name)
            .map_err(|e| IrvinError::internal(format!("Git branch failed: {}", e)))?;
        info!("Created branch: {}", branch_name);
        Ok(())
    }

    /// Convenience entry point used by the corrective engine to re-run a
    /// correction plan sequentially. It constructs a temporary executor
    /// around the provided backend and delegates to the sequential path.
    #[allow(clippy::too_many_arguments)]
    pub async fn execute_corrections(
        plan: &Plan,
        state: &LoopState,
        code_graph: &Arc<CodeGraph>,
        context_manager: &Arc<ContextManager>,
        skills_client: &Arc<SkillsClient>,
        backend: Arc<SqliteBackend>,
        llm_provider: Option<&Arc<dyn irvin_providers::traits::LLMProvider>>,
        guardian_enforcer: Option<&Arc<irvin_guardian::interceptor::GuardianInterceptor>>,
        lsp_pool: Option<&Arc<irvin_lsp::LspPool>>,
        lsp_cache: Option<&Arc<irvin_lsp::LspCache>>,
        sandbox_executor: Option<&Arc<irvin_sandbox::SandboxExecutor>>,
        memory_indexer: Option<&Arc<dyn irvin_memory::MemoryWriteBackend>>,
        memory_collector: Option<&Arc<irvin_memory::MemoryCollector>>,
        embedder: Option<&Arc<irvin_inference::SentenceEmbedder>>,
        skill_hint: Option<String>,
    ) -> Result<Vec<TaskOutcome>> {
        let executor = Self::new(WorkspaceContext::new(), backend);
        executor
            .execute_sequential(
                plan,
                state,
                code_graph,
                context_manager,
                skills_client,
                llm_provider,
                guardian_enforcer,
                lsp_pool,
                lsp_cache,
                sandbox_executor,
                memory_indexer,
                memory_collector,
                embedder,
                skill_hint,
            )
            .await
    }

    /// Validates that a symbol about to be injected by the loop engine is
    /// not already defined in a different file. When a collision is
    /// detected the method returns a validation error so the orchestrator
    /// can abort the iteration before semantic corruption occurs. If the
    /// symbol is already registered against the same target path the check
    /// passes silently. A passing check also registers the symbol in the
    /// shared workspace context so subsequent tasks see it.
    pub async fn validate_symbol_uniqueness(
        &self,
        symbol_name: &str,
        target_path: &Path,
    ) -> Result<()> {
        if let Some(existing_path) = self.workspace_context.check_symbol_collision(symbol_name) {
            if existing_path != target_path {
                warn!(
                    symbol = %symbol_name,
                    existing_path = ?existing_path,
                    target_path = ?target_path,
                    "Symbol collision detected during loop iteration"
                );
                return Err(IrvinError::validation(format!(
                    "Symbol '{}' already defined in '{}'. Loop execution aborted to prevent semantic corruption.",
                    symbol_name,
                    existing_path.display()
                )));
            }
        }

        self.workspace_context
            .register_symbol(symbol_name.to_string(), target_path.to_path_buf());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::LoopConfig;
    use irvin_planner::types::TaskKind;
    use std::collections::HashMap;

    fn make_task(id: &str, status: TaskStatus, result: Option<&str>) -> Task {
        let mut task = Task::new(
            format!("desc-{}", id),
            TaskKind::Verify {
                timeout_seconds: None,
            },
            vec![],
        );
        task.id = id.to_string();
        task.status = status;
        task.result = result.map(String::from);
        task
    }

    fn make_task_with_duration(
        id: &str,
        status: TaskStatus,
        result: Option<&str>,
        started: u64,
        completed: u64,
    ) -> Task {
        let mut task = make_task(id, status, result);
        task.started_at = Some(started);
        task.completed_at = Some(completed);
        task
    }

    mod outcomes_from_plan {
        use super::*;

        #[test]
        fn empty_plan_produces_no_outcomes() {
            let plan = Plan::new("empty".into());
            let outcomes = LoopTaskExecutor::outcomes_from_plan(&plan);
            assert!(outcomes.is_empty());
        }

        #[test]
        fn successful_task_produces_success_outcome() {
            let mut plan = Plan::new("test".into());
            plan.add_task(make_task("t1", TaskStatus::Success, Some("done")));
            let outcomes = LoopTaskExecutor::outcomes_from_plan(&plan);
            assert_eq!(outcomes.len(), 1);
            assert!(outcomes[0].success);
            assert_eq!(outcomes[0].task_id, "t1");
            assert_eq!(outcomes[0].output.as_deref(), Some("done"));
        }

        #[test]
        fn failed_task_produces_failure_outcome() {
            let mut plan = Plan::new("test".into());
            plan.add_task(make_task("t1", TaskStatus::Failed, Some("boom")));
            let outcomes = LoopTaskExecutor::outcomes_from_plan(&plan);
            assert_eq!(outcomes.len(), 1);
            assert!(!outcomes[0].success);
            assert_eq!(outcomes[0].error.as_deref(), Some("boom"));
        }

        #[test]
        fn skipped_task_is_reported_as_success() {
            let mut plan = Plan::new("test".into());
            plan.add_task(make_task("t1", TaskStatus::Skipped, None));
            let outcomes = LoopTaskExecutor::outcomes_from_plan(&plan);
            assert_eq!(outcomes.len(), 1);
            assert!(outcomes[0].success);
            assert_eq!(outcomes[0].output.as_deref(), Some("OK"));
        }

        #[test]
        fn task_without_result_gets_default_message() {
            let mut plan = Plan::new("test".into());
            plan.add_task(make_task("t1", TaskStatus::Success, None));
            let outcomes = LoopTaskExecutor::outcomes_from_plan(&plan);
            assert_eq!(outcomes[0].output.as_deref(), Some("OK"));
        }

        #[test]
        fn failed_task_without_result_gets_default_message() {
            let mut plan = Plan::new("test".into());
            plan.add_task(make_task("t1", TaskStatus::Failed, None));
            let outcomes = LoopTaskExecutor::outcomes_from_plan(&plan);
            assert_eq!(outcomes[0].error.as_deref(), Some("Failed"));
        }

        #[test]
        fn duration_is_converted_from_seconds_to_milliseconds() {
            let mut plan = Plan::new("test".into());
            plan.add_task(make_task_with_duration(
                "t1",
                TaskStatus::Success,
                Some("done"),
                100,
                105,
            ));
            let outcomes = LoopTaskExecutor::outcomes_from_plan(&plan);
            assert_eq!(outcomes[0].duration_ms, 5000);
        }

        #[test]
        fn zero_duration_when_timestamps_are_missing() {
            let mut plan = Plan::new("test".into());
            plan.add_task(make_task("t1", TaskStatus::Success, Some("done")));
            let outcomes = LoopTaskExecutor::outcomes_from_plan(&plan);
            assert_eq!(outcomes[0].duration_ms, 0);
        }

        #[test]
        fn mixed_plan_produces_correct_outcome_per_task() {
            let mut plan = Plan::new("mixed".into());
            plan.add_task(make_task("ok", TaskStatus::Success, Some("pass")));
            plan.add_task(make_task("bad", TaskStatus::Failed, Some("err")));
            plan.add_task(make_task("skip", TaskStatus::Skipped, None));
            let outcomes = LoopTaskExecutor::outcomes_from_plan(&plan);
            assert_eq!(outcomes.len(), 3);
            let success_count = outcomes.iter().filter(|o| o.success).count();
            let fail_count = outcomes.iter().filter(|o| !o.success).count();
            assert_eq!(success_count, 2);
            assert_eq!(fail_count, 1);
        }

        #[test]
        fn running_task_is_reported_as_failure() {
            let mut plan = Plan::new("test".into());
            plan.add_task(make_task("t1", TaskStatus::Running, None));
            let outcomes = LoopTaskExecutor::outcomes_from_plan(&plan);
            assert!(!outcomes[0].success);
        }

        #[test]
        fn retrying_task_is_reported_as_failure() {
            let mut plan = Plan::new("test".into());
            plan.add_task(make_task("t1", TaskStatus::Retrying, None));
            let outcomes = LoopTaskExecutor::outcomes_from_plan(&plan);
            assert!(!outcomes[0].success);
        }
    }

    mod validate_symbol_uniqueness {
        use super::*;

        #[tokio::test]
        async fn passes_when_symbol_is_not_registered() {
            let ctx = WorkspaceContext::new();
            let backend = Arc::new(
                SqliteBackend::new_in_memory()
                    .expect("in-memory sqlite backend"),
            );
            let executor = LoopTaskExecutor::new(ctx, backend);
            let target = PathBuf::from("src/lib.rs");
            let result = executor.validate_symbol_uniqueness("my_func", &target).await;
            assert!(result.is_ok());
        }

        #[tokio::test]
        async fn passes_when_symbol_registered_at_same_path() {
            let ctx = WorkspaceContext::new();
            let target = PathBuf::from("src/lib.rs");
            ctx.register_symbol("my_func".to_string(), target.clone());
            let backend = Arc::new(
                SqliteBackend::new_in_memory()
                    .expect("in-memory sqlite backend"),
            );
            let executor = LoopTaskExecutor::new(Arc::clone(&ctx), backend);
            let result = executor.validate_symbol_uniqueness("my_func", &target).await;
            assert!(result.is_ok());
        }

        #[tokio::test]
        async fn fails_when_symbol_registered_at_different_path() {
            let ctx = WorkspaceContext::new();
            ctx.register_symbol(
                "my_func".to_string(),
                PathBuf::from("src/original.rs"),
            );
            let backend = Arc::new(
                SqliteBackend::new_in_memory()
                    .expect("in-memory sqlite backend"),
            );
            let executor = LoopTaskExecutor::new(Arc::clone(&ctx), backend);
            let result = executor
                .validate_symbol_uniqueness("my_func", &PathBuf::from("src/other.rs"))
                .await;
            assert!(result.is_err());
            let err_msg = result.unwrap_err().to_string();
            assert!(err_msg.contains("my_func"));
            assert!(err_msg.contains("already defined"));
        }

        #[tokio::test]
        async fn registers_symbol_after_successful_validation() {
            let ctx = WorkspaceContext::new();
            let backend = Arc::new(
                SqliteBackend::new_in_memory()
                    .expect("in-memory sqlite backend"),
            );
            let target = PathBuf::from("src/lib.rs");
            let executor = LoopTaskExecutor::new(Arc::clone(&ctx), backend);

            executor
                .validate_symbol_uniqueness("new_sym", &target)
                .await
                .expect("first validation passes");

            let collision = ctx.check_symbol_collision("new_sym");
            assert!(collision.is_some());
            assert_eq!(collision.unwrap(), target);
        }

        #[tokio::test]
        async fn multiple_distinct_symbols_do_not_collide() {
            let ctx = WorkspaceContext::new();
            let backend = Arc::new(
                SqliteBackend::new_in_memory()
                    .expect("in-memory sqlite backend"),
            );
            let executor = LoopTaskExecutor::new(Arc::clone(&ctx), backend);

            executor
                .validate_symbol_uniqueness("func_a", &PathBuf::from("src/a.rs"))
                .await
                .expect("func_a passes");
            executor
                .validate_symbol_uniqueness("func_b", &PathBuf::from("src/b.rs"))
                .await
                .expect("func_b passes");
        }
    }

    mod ensure_branch {
        use super::*;
        use tempfile::TempDir;

        fn init_repo_with_commit(dir: &Path) -> GitRepo {
            let repo = GitRepo::init(dir).expect("git init");
            std::fs::write(dir.join("init.txt"), "init").expect("write file");
            repo.commit_all("initial commit").expect("commit");
            repo
        }

        #[tokio::test]
        async fn creates_branch_when_it_does_not_exist() {
            let tmp = TempDir::new().expect("tempdir");
            init_repo_with_commit(tmp.path());
            let path_buf = tmp.path().to_path_buf();

            LoopTaskExecutor::ensure_branch(&path_buf, "feature-x")
                .await
                .expect("ensure_branch");

            let repo = GitRepo::open(tmp.path()).expect("open repo");
            assert_eq!(repo.current_branch().unwrap(), "feature-x");
        }

        #[tokio::test]
        async fn switches_to_existing_branch() {
            let tmp = TempDir::new().expect("tempdir");
            let repo = init_repo_with_commit(tmp.path());
            repo.create_and_switch_branch("existing")
                .expect("create branch");
            let main_branch = repo.current_branch().unwrap();
            repo.checkout_branch(&main_branch).expect("checkout main");
            let path_buf = tmp.path().to_path_buf();

            LoopTaskExecutor::ensure_branch(&path_buf, "existing")
                .await
                .expect("ensure_branch");

            let repo = GitRepo::open(tmp.path()).expect("open repo");
            assert_eq!(repo.current_branch().unwrap(), "existing");
        }

        #[tokio::test]
        async fn no_op_when_already_on_target_branch() {
            let tmp = TempDir::new().expect("tempdir");
            let repo = init_repo_with_commit(tmp.path());
            let current = repo.current_branch().unwrap();
            let path_buf = tmp.path().to_path_buf();

            LoopTaskExecutor::ensure_branch(&path_buf, &current)
                .await
                .expect("ensure_branch");

            let repo = GitRepo::open(tmp.path()).expect("open repo");
            assert_eq!(repo.current_branch().unwrap(), current);
        }

        #[tokio::test]
        async fn fails_when_directory_is_not_a_repo() {
            let tmp = TempDir::new().expect("tempdir");
            let path_buf = tmp.path().to_path_buf();
            let result = LoopTaskExecutor::ensure_branch(&path_buf, "any").await;
            assert!(result.is_err());
        }
    }

    mod constructor {
        use super::*;

        #[test]
        fn new_creates_executor_with_provided_context() {
            let ctx = WorkspaceContext::new();
            let backend = Arc::new(
                SqliteBackend::new_in_memory()
                    .expect("in-memory sqlite backend"),
            );
            let executor = LoopTaskExecutor::new(Arc::clone(&ctx), backend);
            assert!(Arc::ptr_eq(&executor.workspace_context, &ctx));
        }
    }

    mod execute_with_context {
        use super::*;
        use irvin_planner::types::PlanStatus;
        use tempfile::TempDir;

        fn setup_workspace() -> (TempDir, LoopState) {
            let tmp = TempDir::new().expect("tempdir");
            let repo = GitRepo::init(tmp.path()).expect("git init");
            std::fs::write(tmp.path().join("init.txt"), "init").expect("write");
            repo.commit_all("initial").expect("commit");

            let config = LoopConfig::default();
            let state = LoopState::new(
                "test goal".into(),
                config,
                tmp.path().to_path_buf(),
            );
            (tmp, state)
        }

        #[tokio::test]
        async fn empty_plan_produces_empty_outcomes() {
            let (tmp, mut state) = setup_workspace();
            let repo = GitRepo::open(tmp.path()).expect("open repo");
            let branch = repo.current_branch().unwrap();
            state.branch_name = branch;

            let mut plan = Plan::new("empty plan".into());
            plan.status = PlanStatus::PendingApproval;

            let code_graph = Arc::new(CodeGraph::default());
            let context_manager = Arc::new(ContextManager::new(Arc::clone(&code_graph)));
            let skills_client = Arc::new(SkillsClient::no_op());
            let backend = Arc::new(
                SqliteBackend::new_in_memory()
                    .expect("in-memory sqlite backend"),
            );
            let workspace_context = WorkspaceContext::new();
            let executor = LoopTaskExecutor::new(workspace_context, backend);

            let outcomes = executor
                .execute_with_context(
                    &plan,
                    &state,
                    &code_graph,
                    &context_manager,
                    &skills_client,
                    false,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .await
                .expect("execute");

            assert!(outcomes.is_empty());
        }

        #[tokio::test]
        async fn fails_when_workspace_directory_does_not_exist() {
            let state = LoopState::new(
                "test".into(),
                LoopConfig::default(),
                PathBuf::from("/nonexistent/path/irvin_test"),
            );
            let plan = Plan::new("plan".into());
            let code_graph = Arc::new(CodeGraph::default());
            let context_manager = Arc::new(ContextManager::new(Arc::clone(&code_graph)));
            let skills_client = Arc::new(SkillsClient::no_op());
            let backend = Arc::new(
                SqliteBackend::new_in_memory()
                    .expect("in-memory sqlite backend"),
            );
            let workspace_context = WorkspaceContext::new();
            let executor = LoopTaskExecutor::new(workspace_context, backend);

            let result = executor
                .execute_with_context(
                    &plan,
                    &state,
                    &code_graph,
                    &context_manager,
                    &skills_client,
                    false,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                )
                .await;

            assert!(result.is_err());
        }
    }

    mod parallel_dag_logic {
        use super::*;

        #[test]
        fn dag_with_linear_dependencies_resolves_in_order() {
            let mut indegree: HashMap<String, usize> = HashMap::new();
            let mut dependents: HashMap<String, Vec<String>> = HashMap::new();

            let tasks: Vec<(&str, Vec<&str>)> = vec![
                ("a", vec![]),
                ("b", vec!["a"]),
                ("c", vec!["b"]),
            ];

            for (id, deps) in &tasks {
                indegree.insert(id.to_string(), deps.len());
                for dep in deps {
                    dependents
                        .entry(dep.to_string())
                        .or_default()
                        .push(id.to_string());
                }
            }

            let mut ready: VecDeque<String> = indegree
                .iter()
                .filter_map(|(id, &deg)| if deg == 0 { Some(id.clone()) } else { None })
                .collect();

            assert_eq!(ready.len(), 1);
            assert_eq!(ready.front().unwrap(), "a");

            let mut completed: Vec<String> = Vec::new();
            while let Some(task_id) = ready.pop_front() {
                completed.push(task_id.clone());
                if let Some(deps) = dependents.get(&task_id) {
                    for dep in deps {
                        if let Some(deg) = indegree.get_mut(dep) {
                            *deg = deg.saturating_sub(1);
                            if *deg == 0 {
                                ready.push_back(dep.clone());
                            }
                        }
                    }
                }
            }

            assert_eq!(completed, vec!["a", "b", "c"]);
        }

        #[test]
        fn dag_with_diamond_dependencies_resolves_all_tasks() {
            let tasks: Vec<(&str, Vec<&str>)> = vec![
                ("a", vec![]),
                ("b", vec!["a"]),
                ("c", vec!["a"]),
                ("d", vec!["b", "c"]),
            ];

            let mut indegree: HashMap<String, usize> = HashMap::new();
            let mut dependents: HashMap<String, Vec<String>> = HashMap::new();
            for (id, deps) in &tasks {
                indegree.insert(id.to_string(), deps.len());
                for dep in deps {
                    dependents
                        .entry(dep.to_string())
                        .or_default()
                        .push(id.to_string());
                }
            }

            let mut ready: VecDeque<String> = indegree
                .iter()
                .filter_map(|(id, &deg)| if deg == 0 { Some(id.clone()) } else { None })
                .collect();

            let mut completed: HashSet<String> = HashSet::new();
            let mut order: Vec<String> = Vec::new();

            while let Some(task_id) = ready.pop_front() {
                completed.insert(task_id.clone());
                order.push(task_id.clone());
                if let Some(deps) = dependents.get(&task_id) {
                    for dep in deps {
                        if let Some(deg) = indegree.get_mut(dep) {
                            *deg = deg.saturating_sub(1);
                            if *deg == 0 {
                                ready.push_back(dep.clone());
                            }
                        }
                    }
                }
            }

            assert_eq!(completed.len(), 4);
            assert_eq!(order[0], "a");
            assert_eq!(order.last().unwrap(), "d");
        }

        #[test]
        fn independent_tasks_are_all_ready_initially() {
            let tasks: Vec<(&str, Vec<&str>)> = vec![
                ("x", vec![]),
                ("y", vec![]),
                ("z", vec![]),
            ];

            let indegree: HashMap<String, usize> = tasks
                .iter()
                .map(|(id, deps)| (id.to_string(), deps.len()))
                .collect();

            let ready: Vec<&String> = indegree
                .iter()
                .filter_map(|(id, &deg)| if deg == 0 { Some(id) } else { None })
                .collect();

            assert_eq!(ready.len(), 3);
        }

        #[test]
        fn saturating_sub_prevents_underflow_on_duplicate_decrements() {
            let mut indegree: HashMap<String, usize> = HashMap::new();
            indegree.insert("task".to_string(), 1);

            let deg = indegree.get_mut("task").unwrap();
            *deg = deg.saturating_sub(1);
            assert_eq!(*deg, 0);

            let deg = indegree.get_mut("task").unwrap();
            *deg = deg.saturating_sub(1);
            assert_eq!(*deg, 0);
        }
    }
}
