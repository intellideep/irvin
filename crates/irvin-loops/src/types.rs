//! Core data types for the autonomous loop engine.
//!
//! This module defines every structure the loop engine needs to plan, execute,
//! evaluate, and correct iterative work cycles. A *loop* is a bounded sequence
//! of iterations where each iteration plans tasks, runs them, verifies the
//! result, and optionally self-corrects until a quality threshold is met or a
//! budget is exhausted.
use irvin_core::{IrvinError, Result};
use irvin_swarm::state::AgentState;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

/// Unique identifier for a loop instance, generated as `"loop_<uuid-v4>"`.
pub type LoopId = String;

/// Lifecycle state of a single autonomous loop.
///
/// The enum doubles as a tiny state machine: the engine drives transitions
/// (e.g. `Idle → Running → Completed`) and guards them with the helper
/// predicates [`is_terminal`](Self::is_terminal) and
/// [`can_iterate`](Self::can_iterate).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LoopStatus {
    /// The loop has been created but has not started executing yet.
    Idle,
    /// The loop is actively running iterations.
    Running,
    /// The loop was temporarily suspended by the user or the scheduler.
    Paused,
    /// All iterations finished and the goal was met (or the budget ran out
    /// gracefully).
    Completed,
    /// The loop terminated because an unrecoverable error occurred.
    Failed,
    /// The loop was explicitly cancelled before it could finish.
    Cancelled,
}

impl std::fmt::Display for LoopStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let icon = match self {
            Self::Idle => "⏸️",
            Self::Running => "🔄",
            Self::Paused => "⏸️",
            Self::Completed => "✅",
            Self::Failed => "❌",
            Self::Cancelled => "🚫",
        };
        write!(f, "{} {:?}", icon, self)
    }
}

impl LoopStatus {
    /// Returns `true` when the loop can no longer transition to any other
    /// state. Terminal states are `Completed`, `Failed`, and `Cancelled`.
    #[must_use]
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Cancelled)
    }

    /// Returns `true` only when the loop is in the `Running` state, meaning
    /// the engine is allowed to kick off the next iteration.
    #[must_use]
    pub fn can_iterate(&self) -> bool {
        matches!(self, Self::Running)
    }
}

impl Default for LoopStatus {
    fn default() -> Self {
        Self::Idle
    }
}

impl std::str::FromStr for LoopStatus {
    type Err = ();

    /// Parses a status from a string that *contains* the variant name.
    /// Leading/trailing whitespace is stripped. Returns `Err(())` when no
    /// variant name is found.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim();
        if s.contains("Idle") { return Ok(Self::Idle); }
        if s.contains("Running") { return Ok(Self::Running); }
        if s.contains("Paused") { return Ok(Self::Paused); }
        if s.contains("Completed") { return Ok(Self::Completed); }
        if s.contains("Failed") { return Ok(Self::Failed); }
        if s.contains("Cancelled") { return Ok(Self::Cancelled); }
        Err(())
    }
}

/// Result of executing a single task within an iteration.
///
/// Exactly one of [`output`](Self::output) or [`error`](Self::error) is
/// `Some`; the other is `None`. The [`success`](Self::success) flag mirrors
/// which side was populated.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskOutcome {
    /// Identifier of the task this outcome belongs to.
    pub task_id: String,
    /// Whether the task completed without error.
    pub success: bool,
    /// Standard output or summary produced by a successful task.
    pub output: Option<String>,
    /// Error message captured when the task failed.
    pub error: Option<String>,
    /// Wall-clock duration of the task in milliseconds.
    pub duration_ms: u64,
    /// Filesystem paths that the task created, modified, or deleted.
    pub files_changed: Vec<PathBuf>,
}

impl TaskOutcome {
    /// Builds a successful outcome carrying the task's output and the list of
    /// files it touched.
    #[must_use]
    pub fn success(task_id: String, output: String, duration_ms: u64, files: Vec<PathBuf>) -> Self {
        Self { task_id, success: true, output: Some(output), error: None, duration_ms, files_changed: files }
    }

    /// Builds a failed outcome carrying the error description. No files are
    /// recorded for a failure.
    #[must_use]
    pub fn failure(task_id: String, error: String, duration_ms: u64) -> Self {
        Self { task_id, success: false, output: None, error: Some(error), duration_ms, files_changed: Vec::new() }
    }
}

/// Immutable record of everything that happened during one loop iteration.
///
/// One record is appended to [`LoopState::history`] at the end of every
/// iteration, regardless of whether the iteration succeeded or failed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IterationRecord {
    /// Zero-based index of this iteration within the loop.
    pub iteration: usize,
    /// Identifier of the plan that drove this iteration's tasks.
    pub plan_id: String,
    /// Per-task results produced during execution.
    pub outcomes: Vec<TaskOutcome>,
    /// Raw output captured from the verification step.
    pub verification_output: String,
    /// Code-integrity score in the range `[0.0, 1.0]`.
    pub integrity_score: f32,
    /// Overall quality score in the range `[0, 100]`.
    pub score: u8,
    /// Unix timestamp (seconds) when the iteration started.
    pub timestamp_start: u64,
    /// Unix timestamp (seconds) when the iteration ended.
    pub timestamp_end: u64,
    /// Number of LLM tokens consumed during this iteration.
    pub llm_tokens_used: usize,
    /// Aggregate list of files changed across all tasks.
    pub files_changed: Vec<PathBuf>,
    /// Whether the auto-correction pass ran for this iteration.
    pub corrections_applied: bool,
    /// How many correction attempts were made.
    pub correction_attempts: usize,
    /// Whether this iteration was blocked by the Guardian.
    #[serde(default)]
    pub guardian_blocked: bool,
    /// Whether the rollback was successful (if `guardian_blocked` is `true`).
    #[serde(default)]
    pub rollback_successful: Option<bool>,
}

impl IterationRecord {
    /// Wall-clock duration of the iteration in seconds, computed from the
    /// start/end timestamps. Saturates to zero on underflow.
    #[must_use]
    pub fn duration_secs(&self) -> f64 {
        (self.timestamp_end.saturating_sub(self.timestamp_start)) as f64
    }

    /// Number of tasks that completed successfully in this iteration.
    #[must_use]
    pub fn successful_tasks(&self) -> usize {
        self.outcomes.iter().filter(|o| o.success).count()
    }

    /// Number of tasks that failed in this iteration.
    #[must_use]
    pub fn failed_tasks(&self) -> usize {
        self.outcomes.iter().filter(|o| !o.success).count()
    }
}

/// Scored verdict produced by the evaluation step after an iteration finishes.
///
/// The engine uses [`is_successful`](Self::is_successful) to decide whether
/// the loop should continue or stop.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IterationEvaluation {
    /// Overall quality score in the range `[0, 100]`.
    pub score: u8,
    /// Whether the verification command (or equivalent check) passed.
    pub verification_passed: bool,
    /// Code-integrity score in the range `[0.0, 1.0]`.
    pub integrity_score: f32,
    /// Files that were modified during the iteration under review.
    pub files_modified: Vec<PathBuf>,
    /// Test-coverage score in the range `[0, 100]`.
    pub coverage_score: u8,
    /// Whether the applied diff is consistent with the plan.
    pub diff_consistency: bool,
    /// Human-readable summary of what the evaluation found.
    pub summary: String,
    /// Actionable suggestions for the next iteration.
    pub recommendations: Vec<String>,
}

impl IterationEvaluation {
    /// Returns `true` when the evaluation score meets or exceeds the given
    /// `threshold`, meaning the iteration is considered good enough.
    #[must_use]
    pub fn is_successful(&self, threshold: u8) -> bool {
        self.score >= threshold
    }
}

/// Outcome of an auto-correction attempt on a failing iteration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorrectionResult {
    /// Whether any correction was actually applied to the codebase.
    pub applied: bool,
    /// Number of correction attempts that were made.
    pub attempts: usize,
    /// Re-executed task outcomes after the correction.
    pub new_outcomes: Vec<TaskOutcome>,
    /// Re-evaluation result, present only when the correction was applied.
    pub new_evaluation: Option<IterationEvaluation>,
    /// Human-readable description of what the correction did (or why it
    /// was skipped).
    pub message: String,
}

/// Central state object for a single autonomous loop.
///
/// Holds the loop's goal, current progress, full iteration history, resource
/// budgets, and optional per-agent scoping information. Serialized to disk
/// between engine restarts; the in-memory [`agent_state`](Self::agent_state)
/// handle is intentionally skipped during serialization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopState {
    /// Unique identifier for this loop (`"loop_<uuid>"`).
    pub id: LoopId,
    /// Natural-language description of what the loop is trying to achieve.
    pub goal: String,
    /// Current lifecycle state of the loop.
    pub status: LoopStatus,
    /// Index of the iteration currently being executed (or last completed).
    pub current_iteration: usize,
    /// Hard upper bound on the number of iterations, copied from the config.
    pub max_iterations: usize,
    /// Append-only log of every iteration that has completed so far.
    pub history: Vec<IterationRecord>,
    /// Unix timestamp (seconds) when the loop was created.
    pub created_at: u64,
    /// Unix timestamp (seconds) of the most recent mutation.
    pub updated_at: u64,
    /// Git branch created for this loop's changes.
    pub branch_name: String,
    /// Git branch that was checked out before the loop started.
    pub original_branch: String,
    /// Filesystem path of the workspace the loop operates on.
    pub workspace_path: PathBuf,
    /// Optional LLM token budget for the entire loop. `None` means unlimited.
    pub llm_budget_tokens: Option<usize>,
    /// Cumulative number of LLM tokens consumed across all iterations.
    pub total_tokens_used: usize,
    /// The configuration snapshot the loop was started with.
    pub config: LoopConfig,
    /// Free-form key/value metadata attached by the caller or plugins.
    pub metadata: HashMap<String, String>,
    /// Number of iterations that completed successfully.
    #[serde(default)]
    pub successful_iterations: usize,
    /// Number of iterations that failed validation.
    #[serde(default)]
    pub failed_iterations: usize,
    /// Optional agent ID for per-agent memory/SSM isolation.
    /// When set, the loop uses scoped `MemoryIndexerView` and
    /// `EngramStoreView`.
    #[serde(default)]
    pub agent_id: Option<String>,
    /// Cached [`AgentState`] for scoped memory/engram access. This is a
    /// runtime-only handle and is **not** serialized.
    #[serde(skip)]
    pub agent_state: Option<Arc<AgentState>>,
}

impl LoopState {
    /// Creates a brand-new loop in the [`Idle`](LoopStatus::Idle) state.
    ///
    /// A UUID-v4 identifier and a corresponding Git branch name are generated
    /// automatically. Timestamps are set to the current wall-clock time.
    #[must_use]
    pub fn new(goal: String, config: LoopConfig, workspace_path: PathBuf) -> Self {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let id = format!("loop_{}", uuid::Uuid::new_v4());
        let branch_name = format!("irvin/loop/{}", &id[..16.min(id.len())]);

        Self {
            id, goal, status: LoopStatus::Idle,
            current_iteration: 0, max_iterations: config.max_iterations,
            history: Vec::new(), created_at: now, updated_at: now,
            branch_name, original_branch: String::new(),
            workspace_path, llm_budget_tokens: config.max_llm_tokens_per_loop,
            total_tokens_used: 0, config, metadata: HashMap::new(),
            successful_iterations: 0,
            failed_iterations: 0,
            agent_id: None,
            agent_state: None,
        }
    }

    /// Creates a new loop state bound to a specific agent ID for per-agent
    /// memory and engram isolation.
    #[must_use]
    pub fn new_with_agent(goal: String, config: LoopConfig, workspace_path: PathBuf, agent_id: String) -> Self {
        let mut state = Self::new(goal, config, workspace_path);
        state.agent_id = Some(agent_id.clone());
        state.config.agent_id = Some(agent_id);
        state
    }

    /// Creates a new loop state with an existing [`AgentState`] handle for
    /// scoped memory access, in addition to the agent ID.
    #[must_use]
    pub fn new_with_agent_and_state(
        goal: String,
        config: LoopConfig,
        workspace_path: PathBuf,
        agent_id: String,
        agent_state: Arc<AgentState>,
    ) -> Self {
        let mut state = Self::new(goal, config, workspace_path);
        state.agent_id = Some(agent_id);
        state.agent_state = Some(agent_state);
        state
    }

    /// Bumps [`updated_at`](Self::updated_at) to the current wall-clock time.
    /// Call this after any mutation to keep the timestamp accurate.
    pub fn touch(&mut self) {
        self.updated_at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
    }

    /// Returns `true` when the loop has reached its maximum iteration count.
    #[must_use]
    pub fn iterations_exhausted(&self) -> bool {
        self.current_iteration >= self.max_iterations
    }

    /// Returns `true` when the cumulative token usage has reached or exceeded
    /// the configured LLM budget. Always returns `false` when no budget is
    /// set.
    #[must_use]
    pub fn budget_exhausted(&self) -> bool {
        self.llm_budget_tokens.map_or(false, |b| self.total_tokens_used >= b)
    }

    /// Appends an [`IterationRecord`] to the history, advances the iteration
    /// counter, accumulates token usage, and refreshes the timestamp.
    pub fn record_iteration(&mut self, record: IterationRecord) {
        self.total_tokens_used += record.llm_tokens_used;
        self.current_iteration = record.iteration;
        self.history.push(record);
        self.touch();
    }

    /// Returns a reference to the most recent iteration record, or `None` if
    /// no iterations have been recorded yet.
    #[must_use]
    pub fn last_iteration(&self) -> Option<&IterationRecord> {
        self.history.last()
    }

    /// Returns the highest score seen across all recorded iterations, or `0`
    /// when the history is empty.
    #[must_use]
    pub fn best_score(&self) -> u8 {
        self.history.iter().map(|r| r.score).max().unwrap_or(0)
    }

    /// Fraction of the iteration budget consumed, in the range `[0.0, 1.0]`.
    /// Returns `0.0` when `max_iterations` is zero to avoid division by zero.
    #[must_use]
    pub fn progress(&self) -> f32 {
        if self.max_iterations == 0 { return 0.0; }
        self.current_iteration as f32 / self.max_iterations as f32
    }

    /// Arithmetic mean of the integrity scores across all recorded iterations.
    /// Returns `1.0` (perfect) when the history is empty.
    #[must_use]
    pub fn avg_integrity(&self) -> f32 {
        if self.history.is_empty() { return 1.0; }
        let sum: f32 = self.history.iter().map(|r| r.integrity_score).sum();
        sum / self.history.len() as f32
    }
}

/// Per-loop configuration that controls iteration limits, quality thresholds,
/// correction behaviour, memory isolation, and optional verification commands.
///
/// Every field carries a serde default so that a partial JSON/YAML snippet is
/// enough to construct a valid config.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopConfig {
    /// Maximum number of iterations the loop is allowed to run.
    pub max_iterations: usize,
    /// Optional LLM token budget for the entire loop. `None` means unlimited.
    #[serde(default = "default_max_llm_tokens")]
    pub max_llm_tokens_per_loop: Option<usize>,
    /// Wall-clock timeout in seconds for a single iteration.
    #[serde(default = "default_timeout")]
    pub timeout_seconds: u64,
    /// Minimum evaluation score (0–100) required to consider an iteration
    /// successful.
    #[serde(default = "default_threshold")]
    pub evaluation_threshold: u8,
    /// Whether to auto-commit changes after each successful iteration.
    #[serde(default)]
    pub auto_commit: bool,
    /// Whether to pause and ask for human approval before applying changes.
    #[serde(default)]
    pub require_approval_before_apply: bool,
    /// Whether tasks within an iteration may run in parallel.
    #[serde(default = "default_true")]
    pub enable_parallel_execution: bool,
    /// Whether the engine should attempt auto-correction on failure.
    #[serde(default = "default_true")]
    pub enable_auto_correction: bool,
    /// Maximum number of correction attempts per iteration.
    #[serde(default = "default_max_corrections")]
    pub max_correction_attempts: usize,
    /// Whether the engine should persist learnings across loops.
    #[serde(default = "default_true")]
    pub enable_learning: bool,
    /// Optional shell command run after each iteration for verification.
    /// A non-zero exit code marks the verification as failed. When `None`,
    /// verification is considered passed.
    #[serde(default)]
    pub verify_command: Option<String>,
    /// Optional agent ID for per-agent memory/SSM isolation. When set, the
    /// loop uses scoped `MemoryIndexerView` and `EngramStoreView`.
    #[serde(default)]
    pub agent_id: Option<String>,
    /// Memory isolation strategy: `"isolated"`, `"shared"`, or `"default"`.
    #[serde(default = "default_memory_mode")]
    pub memory_mode: String,
    /// Engram isolation strategy: `"isolated"`, `"shared"`, or `"default"`.
    #[serde(default = "default_engram_mode")]
    pub engram_mode: String,
    /// Whether to persist SSM recurrent state across iterations.
    #[serde(default)]
    pub ssm_recurrent: bool,
    /// Whether learned skills are shared across agents.
    #[serde(default = "default_true")]
    pub share_skills: bool,
    /// Whether to trigger memory consolidation when the loop finishes.
    #[serde(default)]
    pub consolidate_on_finish: bool,
}

/// Default LLM token budget: 1 000 000 tokens.
fn default_max_llm_tokens() -> Option<usize> { Some(1_000_000) }
/// Default per-iteration timeout: 3 600 seconds (one hour).
fn default_timeout() -> u64 { 3600 }
/// Default evaluation threshold: 85 out of 100.
fn default_threshold() -> u8 { 85 }
/// Helper that returns `true`, used as a serde default.
fn default_true() -> bool { true }
/// Default maximum correction attempts: 3.
fn default_max_corrections() -> usize { 3 }
/// Default memory isolation mode: `"isolated"`.
fn default_memory_mode() -> String { "isolated".into() }
/// Default engram isolation mode: `"isolated"`.
fn default_engram_mode() -> String { "isolated".into() }

impl Default for LoopConfig {
    fn default() -> Self {
        Self {
            max_iterations: 10,
            max_llm_tokens_per_loop: Some(1_000_000),
            timeout_seconds: 3600,
            evaluation_threshold: 85,
            auto_commit: true,
            require_approval_before_apply: true,
            enable_parallel_execution: true,
            enable_auto_correction: true,
            max_correction_attempts: 3,
            enable_learning: true,
            verify_command: None,
            agent_id: None,
            memory_mode: "isolated".into(),
            engram_mode: "isolated".into(),
            ssm_recurrent: false,
            share_skills: true,
            consolidate_on_finish: false,
        }
    }
}

impl LoopConfig {
    /// Validates semantic constraints that serde defaults cannot enforce.
    pub fn validate(&self) -> Result<()> {
        if self.max_iterations == 0 {
            return Err(IrvinError::config("max_iterations must be > 0"));
        }
        if self.evaluation_threshold > 100 {
            return Err(IrvinError::config("evaluation_threshold must be <= 100"));
        }
        if self.max_correction_attempts > 10 {
            return Err(IrvinError::config("max_correction_attempts must be <= 10"));
        }
        Ok(())
    }
}

/// Top-level configuration that applies to every loop managed by the engine.
///
/// Wraps a [`LoopConfig`] used as the default for new loops and adds a
/// concurrency cap.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlobalLoopConfig {
    /// Default per-loop configuration applied when no override is given.
    pub defaults: LoopConfig,
    /// Maximum number of loops the engine will run concurrently.
    pub max_concurrent_loops: usize,
}

impl Default for GlobalLoopConfig {
    fn default() -> Self {
        Self { defaults: LoopConfig::default(), max_concurrent_loops: 2 }
    }
}

/// Lightweight per-iteration summary exposed to FFI consumers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IterationSummary {
    /// One-based index of the iteration inside the loop.
    pub iteration: usize,
    /// Composite evaluation score (0-100).
    pub score: u8,
    /// Semantic integrity reported by the compression pipeline (0.0-1.0).
    pub integrity: f32,
    /// Wall-clock duration of the iteration in seconds.
    pub duration_secs: f64,
    /// Workspace-relative paths of the files touched by the iteration.
    pub files_changed: Vec<String>,
    /// Error message when the iteration failed, `None` on success.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl From<&IterationRecord> for IterationSummary {
    fn from(record: &IterationRecord) -> Self {
        let files: Vec<String> = record
            .files_changed
            .iter()
            .map(|p| p.to_string_lossy().to_string())
            .collect();
        let error = if record.guardian_blocked {
            Some(record.verification_output.clone())
        } else {
            record
                .outcomes
                .iter()
                .find(|o| !o.success)
                .and_then(|o| o.error.clone())
        };
        let duration_secs = if record.timestamp_end > record.timestamp_start {
            (record.timestamp_end - record.timestamp_start) as f64
        } else {
            0.0
        };
        Self {
            iteration: record.iteration,
            score: record.score,
            integrity: record.integrity_score,
            duration_secs,
            files_changed: files,
            error,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_status_default_is_idle() {
        assert_eq!(LoopStatus::default(), LoopStatus::Idle);
    }

    #[test]
    fn test_status_is_terminal() {
        assert!(!LoopStatus::Idle.is_terminal());
        assert!(!LoopStatus::Running.is_terminal());
        assert!(!LoopStatus::Paused.is_terminal());
        assert!(LoopStatus::Completed.is_terminal());
        assert!(LoopStatus::Failed.is_terminal());
        assert!(LoopStatus::Cancelled.is_terminal());
    }

    #[test]
    fn test_status_can_iterate() {
        assert!(!LoopStatus::Idle.can_iterate());
        assert!(LoopStatus::Running.can_iterate());
        assert!(!LoopStatus::Paused.can_iterate());
        assert!(!LoopStatus::Completed.can_iterate());
        assert!(!LoopStatus::Failed.can_iterate());
        assert!(!LoopStatus::Cancelled.can_iterate());
    }

    #[test]
    fn test_status_display_contains_variant_name() {
        let s = format!("{}", LoopStatus::Running);
        assert!(s.contains("Running"));
        let s = format!("{}", LoopStatus::Completed);
        assert!(s.contains("Completed"));
    }

    #[test]
    fn test_status_from_str_round_trip() {
        for status in [
            LoopStatus::Idle,
            LoopStatus::Running,
            LoopStatus::Paused,
            LoopStatus::Completed,
            LoopStatus::Failed,
            LoopStatus::Cancelled,
        ] {
            let name = format!("{:?}", status);
            let parsed: LoopStatus = name.parse().expect("should parse");
            assert_eq!(parsed, status);
        }
    }

    #[test]
    fn test_status_from_str_with_whitespace_and_prefix() {
        let parsed: LoopStatus = "  ⏸️ Idle  ".parse().unwrap();
        assert_eq!(parsed, LoopStatus::Idle);

        let parsed: LoopStatus = "status: Running".parse().unwrap();
        assert_eq!(parsed, LoopStatus::Running);
    }

    #[test]
    fn test_status_from_str_invalid() {
        assert!("Unknown".parse::<LoopStatus>().is_err());
        assert!("".parse::<LoopStatus>().is_err());
    }

    #[test]
    fn test_status_serde_round_trip() {
        let status = LoopStatus::Paused;
        let json = serde_json::to_string(&status).unwrap();
        let back: LoopStatus = serde_json::from_str(&json).unwrap();
        assert_eq!(back, status);
    }

    #[test]
    fn test_task_outcome_success_constructor() {
        let o = TaskOutcome::success(
            "t1".into(),
            "done".into(),
            120,
            vec![PathBuf::from("src/main.rs")],
        );
        assert!(o.success);
        assert_eq!(o.output.as_deref(), Some("done"));
        assert!(o.error.is_none());
        assert_eq!(o.duration_ms, 120);
        assert_eq!(o.files_changed.len(), 1);
    }

    #[test]
    fn test_task_outcome_failure_constructor() {
        let o = TaskOutcome::failure("t2".into(), "boom".into(), 50);
        assert!(!o.success);
        assert!(o.output.is_none());
        assert_eq!(o.error.as_deref(), Some("boom"));
        assert!(o.files_changed.is_empty());
    }

    #[test]
    fn test_task_outcome_serde_round_trip() {
        let o = TaskOutcome::success("t3".into(), "ok".into(), 10, vec![]);
        let json = serde_json::to_string(&o).unwrap();
        let back: TaskOutcome = serde_json::from_str(&json).unwrap();
        assert_eq!(back.task_id, "t3");
        assert!(back.success);
    }

    fn sample_record(iteration: usize, score: u8, tokens: usize) -> IterationRecord {
        IterationRecord {
            iteration,
            plan_id: format!("plan_{iteration}"),
            outcomes: vec![
                TaskOutcome::success("a".into(), "ok".into(), 10, vec![]),
                TaskOutcome::failure("b".into(), "err".into(), 20),
            ],
            verification_output: "all good".into(),
            integrity_score: 0.95,
            score,
            timestamp_start: 1000 + iteration as u64 * 100,
            timestamp_end: 1000 + iteration as u64 * 100 + 42,
            llm_tokens_used: tokens,
            files_changed: vec![PathBuf::from("lib.rs")],
            corrections_applied: false,
            correction_attempts: 0,
            guardian_blocked: false,
            rollback_successful: None,
        }
    }

    #[test]
    fn test_iteration_record_duration_secs() {
        let r = sample_record(0, 90, 100);
        assert!((r.duration_secs() - 42.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_iteration_record_duration_saturates() {
        let mut r = sample_record(0, 90, 100);
        r.timestamp_end = r.timestamp_start - 10; // underflow
        assert_eq!(r.duration_secs(), 0.0);
    }

    #[test]
    fn test_iteration_record_task_counts() {
        let r = sample_record(0, 80, 50);
        assert_eq!(r.successful_tasks(), 1);
        assert_eq!(r.failed_tasks(), 1);
    }

    #[test]
    fn test_iteration_record_serde_round_trip() {
        let r = sample_record(3, 77, 500);
        let json = serde_json::to_string(&r).unwrap();
        let back: IterationRecord = serde_json::from_str(&json).unwrap();
        assert_eq!(back.iteration, 3);
        assert_eq!(back.score, 77);
        assert_eq!(back.llm_tokens_used, 500);
    }

    fn sample_evaluation(score: u8) -> IterationEvaluation {
        IterationEvaluation {
            score,
            verification_passed: score >= 50,
            integrity_score: 0.9,
            files_modified: vec![],
            coverage_score: 80,
            diff_consistency: true,
            summary: "looks fine".into(),
            recommendations: vec!["add tests".into()],
        }
    }

    #[test]
    fn test_evaluation_is_successful_threshold() {
        let eval = sample_evaluation(90);
        assert!(eval.is_successful(85));
        assert!(eval.is_successful(90));
        assert!(!eval.is_successful(91));
    }

    #[test]
    fn test_evaluation_boundary() {
        let eval = sample_evaluation(0);
        assert!(eval.is_successful(0));
        assert!(!eval.is_successful(1));
    }

    #[test]
    fn test_evaluation_serde_round_trip() {
        let eval = sample_evaluation(72);
        let json = serde_json::to_string(&eval).unwrap();
        let back: IterationEvaluation = serde_json::from_str(&json).unwrap();
        assert_eq!(back.score, 72);
        assert_eq!(back.recommendations.len(), 1);
    }

    #[test]
    fn test_correction_result_serde_round_trip() {
        let cr = CorrectionResult {
            applied: true,
            attempts: 2,
            new_outcomes: vec![TaskOutcome::success("x".into(), "ok".into(), 5, vec![])],
            new_evaluation: Some(sample_evaluation(88)),
            message: "fixed lint errors".into(),
        };
        let json = serde_json::to_string(&cr).unwrap();
        let back: CorrectionResult = serde_json::from_str(&json).unwrap();
        assert!(back.applied);
        assert_eq!(back.attempts, 2);
        assert_eq!(back.new_outcomes.len(), 1);
        assert!(back.new_evaluation.is_some());
    }

    #[test]
    fn test_loop_state_new() {
        let state = LoopState::new("Test".into(), LoopConfig::default(), PathBuf::from("/tmp"));
        assert_eq!(state.status, LoopStatus::Idle);
        assert!(state.id.starts_with("loop_"));
        assert!(state.branch_name.starts_with("irvin/loop/"));
        assert_eq!(state.current_iteration, 0);
        assert_eq!(state.total_tokens_used, 0);
        assert!(state.history.is_empty());
        assert!(state.agent_id.is_none());
        assert!(state.agent_state.is_none());
    }

    #[test]
    fn test_loop_state_new_with_agent() {
        let state = LoopState::new_with_agent(
            "Goal".into(),
            LoopConfig::default(),
            PathBuf::from("/tmp"),
            "agent-42".into(),
        );
        assert_eq!(state.agent_id.as_deref(), Some("agent-42"));
        assert!(state.agent_state.is_none());
    }

    #[test]
    fn test_loop_state_touch_updates_timestamp() {
        let mut state = LoopState::new("T".into(), LoopConfig::default(), PathBuf::from("/tmp"));
        let before = state.updated_at;
        state.touch();
        assert!(state.updated_at >= before);
    }

    #[test]
    fn test_loop_state_iterations_exhausted() {
        let config = LoopConfig { max_iterations: 2, ..Default::default() };
        let mut state = LoopState::new("T".into(), config, PathBuf::from("/tmp"));
        assert!(!state.iterations_exhausted());
        state.current_iteration = 2;
        assert!(state.iterations_exhausted());
    }

    #[test]
    fn test_loop_state_budget_exhausted() {
        let config = LoopConfig {
            max_llm_tokens_per_loop: Some(1000),
            ..Default::default()
        };
        let mut state = LoopState::new("T".into(), config, PathBuf::from("/tmp"));
        assert!(!state.budget_exhausted());
        state.total_tokens_used = 1000;
        assert!(state.budget_exhausted());

        // No budget → never exhausted.
        state.llm_budget_tokens = None;
        assert!(!state.budget_exhausted());
    }

    #[test]
    fn test_loop_state_record_iteration() {
        let mut state = LoopState::new("T".into(), LoopConfig::default(), PathBuf::from("/tmp"));
        let rec = sample_record(1, 92, 300);
        state.record_iteration(rec);

        assert_eq!(state.current_iteration, 1);
        assert_eq!(state.total_tokens_used, 300);
        assert_eq!(state.history.len(), 1);
        assert!(state.last_iteration().is_some());
    }

    #[test]
    fn test_loop_state_best_score() {
        let mut state = LoopState::new("T".into(), LoopConfig::default(), PathBuf::from("/tmp"));
        assert_eq!(state.best_score(), 0);

        state.record_iteration(sample_record(1, 60, 10));
        state.record_iteration(sample_record(2, 95, 10));
        state.record_iteration(sample_record(3, 70, 10));
        assert_eq!(state.best_score(), 95);
    }

    #[test]
    fn test_loop_state_progress() {
        let config = LoopConfig { max_iterations: 4, ..Default::default() };
        let mut state = LoopState::new("T".into(), config, PathBuf::from("/tmp"));
        assert!((state.progress() - 0.0).abs() < f32::EPSILON);

        state.current_iteration = 2;
        assert!((state.progress() - 0.5).abs() < f32::EPSILON);

        state.current_iteration = 4;
        assert!((state.progress() - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn test_loop_state_progress_zero_max() {
        let config = LoopConfig { max_iterations: 0, ..Default::default() };
        let state = LoopState::new("T".into(), config, PathBuf::from("/tmp"));
        assert_eq!(state.progress(), 0.0);
    }

    #[test]
    fn test_loop_state_avg_integrity() {
        let mut state = LoopState::new("T".into(), LoopConfig::default(), PathBuf::from("/tmp"));
        assert!((state.avg_integrity() - 1.0).abs() < f32::EPSILON);

        let mut r1 = sample_record(1, 80, 10);
        r1.integrity_score = 0.8;
        let mut r2 = sample_record(2, 90, 10);
        r2.integrity_score = 1.0;
        state.record_iteration(r1);
        state.record_iteration(r2);

        let avg = state.avg_integrity();
        assert!((avg - 0.9).abs() < 1e-5);
    }

    #[test]
    fn test_loop_state_serde_skips_agent_state() {
        let state = LoopState::new("T".into(), LoopConfig::default(), PathBuf::from("/tmp"));
        let json = serde_json::to_string(&state).unwrap();
        assert!(!json.contains("agent_state"));

        let back: LoopState = serde_json::from_str(&json).unwrap();
        assert!(back.agent_state.is_none());
    }

    #[test]
    fn test_loop_state_serde_round_trip() {
        let mut state = LoopState::new("Serialize me".into(), LoopConfig::default(), PathBuf::from("/ws"));
        state.metadata.insert("env".into(), "test".into());
        state.record_iteration(sample_record(1, 88, 200));

        let json = serde_json::to_string(&state).unwrap();
        let back: LoopState = serde_json::from_str(&json).unwrap();

        assert_eq!(back.goal, "Serialize me");
        assert_eq!(back.history.len(), 1);
        assert_eq!(back.metadata.get("env").unwrap(), "test");
        assert_eq!(back.total_tokens_used, 200);
    }

    #[test]
    fn test_loop_config_default_values() {
        let c = LoopConfig::default();
        assert_eq!(c.max_iterations, 10);
        assert_eq!(c.max_llm_tokens_per_loop, Some(1_000_000));
        assert_eq!(c.timeout_seconds, 3600);
        assert_eq!(c.evaluation_threshold, 85);
        assert!(c.auto_commit);
        assert!(c.require_approval_before_apply);
        assert!(c.enable_parallel_execution);
        assert!(c.enable_auto_correction);
        assert_eq!(c.max_correction_attempts, 3);
        assert!(c.enable_learning);
        assert!(c.verify_command.is_none());
        assert!(c.agent_id.is_none());
        assert_eq!(c.memory_mode, "isolated");
        assert_eq!(c.engram_mode, "isolated");
        assert!(!c.ssm_recurrent);
        assert!(c.share_skills);
        assert!(!c.consolidate_on_finish);
    }

    #[test]
    fn test_loop_config_validation_ok() {
        assert!(LoopConfig::default().validate().is_ok());
    }

    #[test]
    fn test_loop_config_validation_zero_iterations() {
        let bad = LoopConfig { max_iterations: 0, ..Default::default() };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn test_loop_config_validation_threshold_over_100() {
        let bad = LoopConfig { evaluation_threshold: 101, ..Default::default() };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn test_loop_config_validation_corrections_over_10() {
        let bad = LoopConfig { max_correction_attempts: 11, ..Default::default() };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn test_loop_config_validation_boundary_values_ok() {
        let ok = LoopConfig {
            evaluation_threshold: 100,
            max_correction_attempts: 10,
            ..Default::default()
        };
        assert!(ok.validate().is_ok());
    }

    #[test]
    fn test_loop_config_deserializes_with_defaults() {
        let json = r#"{"max_iterations": 5}"#;
        let config: LoopConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.max_iterations, 5);
        assert_eq!(config.evaluation_threshold, 85);
        assert_eq!(config.memory_mode, "isolated");
        assert_eq!(config.engram_mode, "isolated");
        assert!(config.enable_parallel_execution);
    }

    #[test]
    fn test_loop_config_deserializes_isolation_fields() {
        let json = r#"{
            "max_iterations": 50,
            "memory_mode": "shared",
            "engram_mode": "isolated",
            "ssm_recurrent": true,
            "share_skills": false,
            "consolidate_on_finish": true
        }"#;
        let config: LoopConfig = serde_json::from_str(json).unwrap();
        assert_eq!(config.memory_mode, "shared");
        assert_eq!(config.engram_mode, "isolated");
        assert!(config.ssm_recurrent);
        assert!(!config.share_skills);
        assert!(config.consolidate_on_finish);
    }

    #[test]
    fn test_loop_config_serde_round_trip() {
        let mut c = LoopConfig::default();
        c.verify_command = Some("cargo test".into());
        c.agent_id = Some("agent-7".into());
        let json = serde_json::to_string(&c).unwrap();
        let back: LoopConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back.verify_command.as_deref(), Some("cargo test"));
        assert_eq!(back.agent_id.as_deref(), Some("agent-7"));
    }

    #[test]
    fn test_global_loop_config_default() {
        let g = GlobalLoopConfig::default();
        assert_eq!(g.max_concurrent_loops, 2);
        assert_eq!(g.defaults.max_iterations, 10);
    }

    #[test]
    fn test_global_loop_config_serde_round_trip() {
        let g = GlobalLoopConfig::default();
        let json = serde_json::to_string(&g).unwrap();
        let back: GlobalLoopConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back.max_concurrent_loops, 2);
    }

    #[test]
    fn test_full_loop_lifecycle() {
        let config = LoopConfig { max_iterations: 3, ..Default::default() };
        let mut state = LoopState::new("Build feature X".into(), config, PathBuf::from("/repo"));

        assert_eq!(state.status, LoopStatus::Idle);
        assert!(!state.iterations_exhausted());
        assert!(!state.budget_exhausted());

        // Simulate three iterations.
        state.status = LoopStatus::Running;
        for i in 1..=3 {
            assert!(state.status.can_iterate());
            state.record_iteration(sample_record(i, 70 + i as u8 * 5, 100 * i));
        }

        assert!(state.iterations_exhausted());
        assert_eq!(state.best_score(), 85);
        assert_eq!(state.total_tokens_used, 600);
        assert_eq!(state.history.len(), 3);
        assert!((state.progress() - 1.0).abs() < f32::EPSILON);

        state.status = LoopStatus::Completed;
        assert!(state.status.is_terminal());
        assert!(!state.status.can_iterate());
    }

    #[test]
    fn test_guardian_blocked_fields_deserialize_with_defaults() {
        let json = r#"{
            "iteration": 1,
            "plan_id": "p",
            "outcomes": [],
            "verification_output": "",
            "integrity_score": 1.0,
            "score": 50,
            "timestamp_start": 0,
            "timestamp_end": 1,
            "llm_tokens_used": 0,
            "files_changed": [],
            "corrections_applied": false,
            "correction_attempts": 0
        }"#;
        let rec: IterationRecord = serde_json::from_str(json).unwrap();
        assert!(!rec.guardian_blocked);
        assert!(rec.rollback_successful.is_none());
    }
}
