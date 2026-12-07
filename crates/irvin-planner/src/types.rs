//! Core data structures for the autonomous planning engine.
//!
//! This module defines the domain model for plans, tasks, and their execution
//! lifecycle. A plan is a directed acyclic graph of tasks that the executor
//! walks through in topological order. Each task represents an atomic operation
//! such as editing a file, running a shell command, or delegating to a sub-plan.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use uuid::Uuid;

/// Progress events emitted during plan execution.
///
/// These events are sent through the progress channel so that external
/// observers can track the lifecycle of a plan without polling the store.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum PlanProgressEvent {
    /// A task started executing.
    TaskStarted {
        /// Identifier of the task that started.
        task_id: String,
        /// Human-readable task description.
        description: String,
        /// Task kind name.
        kind: String,
    },
    /// A task finished executing.
    TaskCompleted {
        /// Identifier of the task that completed.
        task_id: String,
        /// Whether the task succeeded.
        success: bool,
        /// Execution result message.
        result: String,
    },
    /// The plan finished all its tasks.
    PlanCompleted {
        /// Whether the plan succeeded overall.
        success: bool,
        /// Number of completed tasks.
        completed: usize,
        /// Total number of tasks in the plan.
        total: usize,
    },
}

/// Unique identifier for a plan.
pub type PlanId = String;

/// Lifecycle status of a plan.
///
/// A plan starts in the `Generating` state, moves to `PendingApproval` once
/// the planner has finished building the DAG, and then transitions to
/// `Executing` when the user or the orchestrator approves it. Terminal states
/// are `Completed`, `Failed`, and `Cancelled`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlanStatus {
    /// The plan is being generated.
    Generating,
    /// The plan awaits user approval before execution.
    PendingApproval,
    /// The plan is currently executing.
    Executing,
    /// The plan execution is paused.
    Paused,
    /// The plan completed successfully.
    Completed,
    /// The plan failed during execution.
    Failed,
    /// The plan was cancelled.
    Cancelled,
}

impl std::fmt::Display for PlanStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Generating => write!(f, "Generating"),
            Self::PendingApproval => write!(f, "Pending Approval"),
            Self::Executing => write!(f, "Executing"),
            Self::Paused => write!(f, "Paused"),
            Self::Completed => write!(f, "Completed"),
            Self::Failed => write!(f, "Failed"),
            Self::Cancelled => write!(f, "Cancelled"),
        }
    }
}

impl std::str::FromStr for PlanStatus {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_lowercase().as_str() {
            "generating" => Ok(Self::Generating),
            "pending approval" | "pending_approval" | "pendingapproval" => {
                Ok(Self::PendingApproval)
            }
            "executing" => Ok(Self::Executing),
            "paused" => Ok(Self::Paused),
            "completed" => Ok(Self::Completed),
            "failed" => Ok(Self::Failed),
            "cancelled" | "canceled" => Ok(Self::Cancelled),
            _ => Err(()),
        }
    }
}

impl Default for PlanStatus {
    fn default() -> Self {
        Self::Generating
    }
}

/// Execution status of an individual task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TaskStatus {
    /// The task has not started yet.
    Pending,
    /// The task is currently running.
    Running,
    /// The task completed successfully.
    Success,
    /// The task failed.
    Failed,
    /// The task was skipped.
    Skipped,
    /// The task is being retried.
    Retrying,
}

impl std::fmt::Display for TaskStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Pending => write!(f, "Pending"),
            Self::Running => write!(f, "Running"),
            Self::Success => write!(f, "Success"),
            Self::Failed => write!(f, "Failed"),
            Self::Skipped => write!(f, "Skipped"),
            Self::Retrying => write!(f, "Retrying"),
        }
    }
}

impl Default for TaskStatus {
    fn default() -> Self {
        Self::Pending
    }
}

/// Default timeout for shell commands in seconds.
fn default_shell_timeout() -> Option<u64> {
    Some(60)
}

/// Kinds of tasks the planner can execute.
///
/// Each variant maps to a concrete operation in the executor. The separation
/// between the description and the kind allows the planner to reason about
/// the intent while the executor focuses on the mechanics.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", content = "data")]
pub enum TaskKind {
    /// Create an isolated git branch.
    GitBranch {
        /// Name of the branch to create.
        name: String,
    },
    /// Move a file within the workspace.
    FileMove {
        /// Current file location.
        source: PathBuf,
        /// Destination path.
        target: PathBuf,
    },
    /// Delete a file or directory.
    FileDelete {
        /// Path to remove.
        path: PathBuf,
    },
    /// Edit a file from an instruction.
    EditFile {
        /// File to edit.
        file_path: PathBuf,
        /// Description of the change to apply.
        description: String,
    },
    /// Create a new file with content.
    CreateFile {
        /// Path of the file to create.
        file_path: PathBuf,
        /// Content to write.
        content: String,
        /// Marks the file as newly created.
        is_creation: bool,
    },
    /// Perform a refactoring operation.
    Refactor {
        /// Refactor arguments.
        args: String,
        /// Apply the refactor without confirmation.
        auto_apply: bool,
    },
    /// Update imports after a file move.
    UpdateImports {
        /// File that was moved.
        moved_file: PathBuf,
        /// File whose imports are rewritten.
        target_file: PathBuf,
    },
    /// Run verification such as tests or lints.
    Verify {
        /// Optional verification timeout in seconds.
        timeout_seconds: Option<u32>,
    },
    /// Auto-fix compilation or test errors.
    Fix {
        /// Maximum number of fix attempts.
        max_attempts: u32,
    },
    /// Commit the pending changes.
    GitCommit {
        /// Commit message.
        message: String,
    },
    /// Execute a shell command inside the workspace.
    ShellCommand {
        /// Shell command to execute.
        command: String,
        /// Working directory for the command.
        cwd: PathBuf,
        /// Optional timeout in seconds.
        #[serde(default = "default_shell_timeout")]
        timeout_seconds: Option<u64>,
    },
    /// Execute another stored plan as a sub-plan.
    SubPlan {
        /// Identifier of the plan to execute.
        plan_id: PlanId,
    },
}

impl TaskKind {
    /// Human-readable name for display purposes.
    pub fn name(&self) -> &'static str {
        match self {
            Self::GitBranch { .. } => "Git Branch",
            Self::FileMove { .. } => "File Move",
            Self::FileDelete { .. } => "File Delete",
            Self::EditFile { .. } => "Edit File",
            Self::CreateFile { .. } => "Create File",
            Self::Refactor { .. } => "Refactor",
            Self::UpdateImports { .. } => "Update Imports",
            Self::Verify { .. } => "Verify",
            Self::Fix { .. } => "Fix",
            Self::GitCommit { .. } => "Git Commit",
            Self::ShellCommand { .. } => "Shell Command",
            Self::SubPlan { .. } => "Sub-Plan",
        }
    }

    /// Whether this task is critical and requires post-execution verification.
    ///
    /// Critical tasks typically alter the workspace structure or move symbols
    /// around, so the executor runs an automatic verification pass after they
    /// complete to ensure the codebase is still in a healthy state.
    pub fn is_critical(&self) -> bool {
        matches!(
            self,
            Self::FileMove { .. }
                | Self::FileDelete { .. }
                | Self::CreateFile { .. }
                | Self::Refactor { .. }
                | Self::UpdateImports { .. }
        )
    }
}

/// A single task in the execution DAG.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task {
    /// Unique task identifier.
    pub id: String,
    /// Human-readable task description.
    pub description: String,
    /// Concrete operation this task performs.
    pub kind: TaskKind,
    /// Identifiers of tasks this task depends on.
    pub dependencies: Vec<String>,
    /// Current execution status.
    pub status: TaskStatus,
    /// Execution result message, if finished.
    pub result: Option<String>,
    /// Number of execution attempts performed.
    pub attempts: u32,
    /// Maximum number of attempts allowed.
    pub max_attempts: u32,
    /// Unix timestamp when execution started.
    pub started_at: Option<u64>,
    /// Unix timestamp when execution finished.
    pub completed_at: Option<u64>,
}

impl Task {
    /// Creates a new pending task with a generated identifier.
    pub fn new(description: String, kind: TaskKind, dependencies: Vec<String>) -> Self {
        Self {
            id: Uuid::new_v4().to_string(),
            description,
            kind,
            dependencies,
            status: TaskStatus::Pending,
            result: None,
            attempts: 0,
            max_attempts: 3,
            started_at: None,
            completed_at: None,
        }
    }

    /// Returns true when every dependency finished successfully.
    pub fn dependencies_satisfied(&self, tasks: &HashMap<String, Task>) -> bool {
        self.dependencies.iter().all(|dep_id| {
            tasks
                .get(dep_id)
                .map(|t| t.status == TaskStatus::Success)
                .unwrap_or(false)
        })
    }

    /// Execution duration in seconds, if both timestamps exist.
    pub fn duration_seconds(&self) -> Option<u64> {
        match (self.started_at, self.completed_at) {
            (Some(start), Some(end)) => Some(end.saturating_sub(start)),
            _ => None,
        }
    }
}

/// The complete execution plan.
///
/// A plan owns the task graph, the topological execution order, and the
/// counters that the executor updates as it walks through the DAG. It is
/// fully serializable so that it can be persisted to SQLite and resumed
/// across process restarts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Plan {
    /// Unique plan identifier.
    pub id: PlanId,
    /// High-level goal the plan fulfills.
    pub goal: String,
    /// Current lifecycle status.
    pub status: PlanStatus,
    /// All tasks indexed by identifier.
    pub tasks: HashMap<String, Task>,
    /// Topologically sorted task identifiers.
    pub execution_order: Vec<String>,
    /// Index of the next task in execution order.
    pub current_index: usize,
    /// Branch where the plan changes land.
    pub git_branch: Option<String>,
    /// Unix timestamp of creation.
    pub created_at: u64,
    /// Unix timestamp of the last update.
    pub updated_at: u64,
    /// Total number of tasks in the plan.
    pub total_tasks: usize,
    /// Number of completed tasks.
    pub completed_tasks: usize,
    /// Number of failed tasks.
    pub failed_tasks: usize,
    /// Estimated execution time in seconds.
    pub estimated_seconds: u64,
    /// Optional metadata for configuration overrides.
    pub metadata: HashMap<String, String>,
}

impl Plan {
    /// Creates an empty plan for the given goal.
    pub fn new(goal: String) -> Self {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        Self {
            id: Uuid::new_v4().to_string(),
            goal,
            status: PlanStatus::Generating,
            tasks: HashMap::new(),
            execution_order: Vec::new(),
            current_index: 0,
            git_branch: None,
            created_at: now,
            updated_at: now,
            total_tasks: 0,
            completed_tasks: 0,
            failed_tasks: 0,
            estimated_seconds: 0,
            metadata: HashMap::new(),
        }
    }
}

impl Default for Plan {
    /// Creates an empty plan with no goal.
    fn default() -> Self {
        Self::new(String::new())
    }
}

impl Plan {
    /// Registers a task and appends it to the execution order.
    pub fn add_task(&mut self, task: Task) {
        let id = task.id.clone();
        self.tasks.insert(id.clone(), task);
        self.execution_order.push(id);
        self.total_tasks += 1;
        self.update_timestamp();
    }

    /// Lists tasks that have not started yet.
    pub fn pending_tasks(&self) -> Vec<&Task> {
        self.tasks
            .values()
            .filter(|t| t.status == TaskStatus::Pending)
            .collect()
    }

    /// Lists tasks that finished successfully.
    pub fn completed_tasks_list(&self) -> Vec<&Task> {
        self.tasks
            .values()
            .filter(|t| t.status == TaskStatus::Success)
            .collect()
    }

    /// Returns true when the plan has at least one task and every task
    /// succeeded or was skipped.
    pub fn is_complete(&self) -> bool {
        !self.tasks.is_empty()
            && self
                .tasks
                .values()
                .all(|t| t.status == TaskStatus::Success || t.status == TaskStatus::Skipped)
    }

    /// Returns true when any task failed.
    pub fn has_failed(&self) -> bool {
        self.tasks.values().any(|t| t.status == TaskStatus::Failed)
    }

    /// Completion ratio between 0.0 and 1.0.
    pub fn progress(&self) -> f32 {
        if self.total_tasks == 0 {
            return 0.0;
        }
        self.completed_tasks as f32 / self.total_tasks as f32
    }

    /// Refreshes the update timestamp and task counters.
    pub fn update_timestamp(&mut self) {
        self.updated_at = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        self.completed_tasks = self
            .tasks
            .values()
            .filter(|t| t.status == TaskStatus::Success || t.status == TaskStatus::Skipped)
            .count();
        self.failed_tasks = self
            .tasks
            .values()
            .filter(|t| t.status == TaskStatus::Failed)
            .count();
    }

    /// Validates dependencies and detects cycles in the graph.
    pub fn validate(&self) -> Result<(), PlanValidationError> {
        for task in self.tasks.values() {
            for dep_id in &task.dependencies {
                if !self.tasks.contains_key(dep_id) {
                    return Err(PlanValidationError::MissingDependency {
                        task_id: task.id.clone(),
                        missing_dep: dep_id.clone(),
                    });
                }
            }
        }
        let mut visited = std::collections::HashSet::new();
        let mut rec_stack = std::collections::HashSet::new();
        for task_id in self.tasks.keys() {
            if self.has_cycle(task_id, &mut visited, &mut rec_stack) {
                return Err(PlanValidationError::CycleDetected);
            }
        }
        Ok(())
    }

    fn has_cycle(
        &self,
        task_id: &str,
        visited: &mut std::collections::HashSet<String>,
        rec_stack: &mut std::collections::HashSet<String>,
    ) -> bool {
        if rec_stack.contains(task_id) {
            return true;
        }
        if visited.contains(task_id) {
            return false;
        }
        visited.insert(task_id.to_string());
        rec_stack.insert(task_id.to_string());
        if let Some(task) = self.tasks.get(task_id) {
            for dep_id in &task.dependencies {
                if self.has_cycle(dep_id, visited, rec_stack) {
                    return true;
                }
            }
        }
        rec_stack.remove(task_id);
        false
    }

    /// Computes a dependency-respecting execution order using Kahn's algorithm.
    pub fn compute_topological_order(&mut self) -> Result<(), PlanValidationError> {
        let mut in_degree: HashMap<String, usize> = HashMap::new();
        let mut graph: HashMap<String, Vec<String>> = HashMap::new();
        for task_id in self.tasks.keys() {
            in_degree.insert(task_id.clone(), 0);
            graph.insert(task_id.clone(), Vec::new());
        }
        for task in self.tasks.values() {
            for dep_id in &task.dependencies {
                if let Some(dependents) = graph.get_mut(dep_id) {
                    dependents.push(task.id.clone());
                }
                *in_degree.get_mut(&task.id).unwrap() += 1;
            }
        }
        let mut queue: std::collections::VecDeque<String> = std::collections::VecDeque::new();
        for (task_id, &degree) in &in_degree {
            if degree == 0 {
                queue.push_back(task_id.clone());
            }
        }
        let mut order = Vec::new();
        while let Some(task_id) = queue.pop_front() {
            order.push(task_id.clone());
            if let Some(dependents) = graph.get(&task_id) {
                for dep in dependents {
                    if let Some(degree) = in_degree.get_mut(dep) {
                        *degree -= 1;
                        if *degree == 0 {
                            queue.push_back(dep.clone());
                        }
                    }
                }
            }
        }
        if order.len() != self.tasks.len() {
            return Err(PlanValidationError::CycleDetected);
        }
        self.execution_order = order;
        Ok(())
    }
}

/// Errors raised while validating a plan.
#[derive(Debug, Clone)]
pub enum PlanValidationError {
    /// A task references a dependency that does not exist.
    MissingDependency {
        /// Task holding the broken reference.
        task_id: String,
        /// Identifier of the missing dependency.
        missing_dep: String,
    },
    /// The dependency graph contains a cycle.
    CycleDetected,
}

impl std::fmt::Display for PlanValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingDependency { task_id, missing_dep } => {
                write!(
                    f,
                    "Task {} depends on non-existent task {}",
                    task_id, missing_dep
                )
            }
            Self::CycleDetected => write!(f, "Plan contains a cycle"),
        }
    }
}

impl std::error::Error for PlanValidationError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_status_display_and_parse_roundtrip() {
        let statuses = [
            PlanStatus::Generating,
            PlanStatus::PendingApproval,
            PlanStatus::Executing,
            PlanStatus::Paused,
            PlanStatus::Completed,
            PlanStatus::Failed,
            PlanStatus::Cancelled,
        ];
        for status in statuses {
            let displayed = status.to_string();
            assert!(
                displayed.is_ascii(),
                "Display should be plain ASCII text, got: {}",
                displayed
            );
            let parsed: PlanStatus = displayed.parse().expect("parse displayed status");
            assert_eq!(parsed, status);
        }
    }

    #[test]
    fn plan_status_parses_snake_case_and_aliases() {
        assert_eq!(
            "pending_approval".parse::<PlanStatus>().unwrap(),
            PlanStatus::PendingApproval
        );
        assert_eq!(
            "pendingapproval".parse::<PlanStatus>().unwrap(),
            PlanStatus::PendingApproval
        );
        assert_eq!(
            "canceled".parse::<PlanStatus>().unwrap(),
            PlanStatus::Cancelled
        );
        assert_eq!(
            "CANCELLED".parse::<PlanStatus>().unwrap(),
            PlanStatus::Cancelled
        );
        assert!("unknown".parse::<PlanStatus>().is_err());
    }

    #[test]
    fn task_status_display_has_no_emojis() {
        let statuses = [
            TaskStatus::Pending,
            TaskStatus::Running,
            TaskStatus::Success,
            TaskStatus::Failed,
            TaskStatus::Skipped,
            TaskStatus::Retrying,
        ];
        for status in statuses {
            let displayed = status.to_string();
            assert!(
                displayed.is_ascii(),
                "Display should be plain ASCII text, got: {}",
                displayed
            );
        }
    }

    #[test]
    fn task_kind_names_and_criticality() {
        assert_eq!(
            TaskKind::GitBranch { name: "x".into() }.name(),
            "Git Branch"
        );
        assert!(!TaskKind::GitBranch { name: "x".into() }.is_critical());

        let edit = TaskKind::EditFile {
            file_path: "x".into(),
            description: "y".into(),
        };
        assert_eq!(edit.name(), "Edit File");
        assert!(!edit.is_critical());

        let delete = TaskKind::FileDelete { path: "x".into() };
        assert!(delete.is_critical());

        let refactor = TaskKind::Refactor {
            args: "x".into(),
            auto_apply: true,
        };
        assert!(refactor.is_critical());
    }

    #[test]
    fn task_creation_and_duration() {
        let task = Task::new(
            "Do something".into(),
            TaskKind::Verify {
                timeout_seconds: Some(10),
            },
            vec![],
        );
        assert_eq!(task.status, TaskStatus::Pending);
        assert_eq!(task.attempts, 0);
        assert_eq!(task.max_attempts, 3);
        assert!(task.duration_seconds().is_none());

        let mut task = task;
        task.started_at = Some(100);
        task.completed_at = Some(150);
        assert_eq!(task.duration_seconds(), Some(50));
    }

    #[test]
    fn task_dependencies_satisfied() {
        let mut tasks = HashMap::new();
        let mut dep1 = Task::new("Dep 1".to_string(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        dep1.status = TaskStatus::Success;
        let dep1_id = dep1.id.clone();

        let mut dep2 = Task::new("Dep 2".to_string(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        dep2.status = TaskStatus::Failed;
        let dep2_id = dep2.id.clone();

        tasks.insert(dep1_id.clone(), dep1);
        tasks.insert(dep2_id.clone(), dep2);

        let t_ok = Task::new(
            "T".to_string(),
            TaskKind::Verify { timeout_seconds: None },
            vec![dep1_id.clone()],
        );
        assert!(t_ok.dependencies_satisfied(&tasks));

        let t_fail = Task::new(
            "T".to_string(),
            TaskKind::Verify { timeout_seconds: None },
            vec![dep2_id.clone()],
        );
        assert!(!t_fail.dependencies_satisfied(&tasks));

        let t_missing = Task::new(
            "T".to_string(),
            TaskKind::Verify { timeout_seconds: None },
            vec!["missing".into()],
        );
        assert!(!t_missing.dependencies_satisfied(&tasks));
    }

    #[test]
    fn plan_add_task_updates_counters_and_order() {
        let mut plan = Plan::new("Test goal".into());
        assert_eq!(plan.total_tasks, 0);
        assert!(plan.execution_order.is_empty());

        let t1 = Task::new("T1".to_string(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        let t1_id = t1.id.clone();
        plan.add_task(t1);

        assert_eq!(plan.total_tasks, 1);
        assert_eq!(plan.execution_order, vec![t1_id]);
    }

    #[test]
    fn plan_progress_and_completion_states() {
        let mut plan = Plan::new("Test".into());
        assert_eq!(plan.progress(), 0.0);
        assert!(!plan.is_complete());
        assert!(!plan.has_failed());

        let mut t1 = Task::new("T1".to_string(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        t1.status = TaskStatus::Success;
        plan.add_task(t1);
        plan.update_timestamp();

        assert_eq!(plan.progress(), 1.0);
        assert!(plan.is_complete());
        assert!(!plan.has_failed());
        assert_eq!(plan.completed_tasks, 1);

        let mut t2 = Task::new("T2".to_string(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        t2.status = TaskStatus::Failed;
        plan.add_task(t2);
        plan.update_timestamp();

        assert_eq!(plan.progress(), 0.5);
        assert!(!plan.is_complete());
        assert!(plan.has_failed());
        assert_eq!(plan.failed_tasks, 1);
    }

    #[test]
    fn plan_validate_rejects_missing_dependencies() {
        let mut plan = Plan::new("Test".into());
        let t1 = Task::new(
            "T1".to_string(),
            TaskKind::Verify { timeout_seconds: None },
            vec!["missing_id".into()],
        );
        plan.add_task(t1);

        let err = plan.validate().expect_err("should fail validation");
        assert!(matches!(err, PlanValidationError::MissingDependency { .. }));
    }

    #[test]
    fn plan_validate_detects_cycles() {
        let mut plan = Plan::new("Test".into());
        let t1 = Task::new("T1".to_string(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        let t1_id = t1.id.clone();

        let t2 = Task::new(
            "T2".to_string(),
            TaskKind::Verify { timeout_seconds: None },
            vec![t1_id.clone()],
        );
        let t2_id = t2.id.clone();

        plan.add_task(t1);
        plan.add_task(t2);

        // Inject cycle manually since add_task doesn't allow it
        plan.tasks.get_mut(&t1_id).unwrap().dependencies.push(t2_id);

        let err = plan.validate().expect_err("should detect cycle");
        assert!(matches!(err, PlanValidationError::CycleDetected));
    }

    #[test]
    fn plan_compute_topological_order_respects_dependencies() {
        let mut plan = Plan::new("Test".into());
        let t1 = Task::new("T1".to_string(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        let t1_id = t1.id.clone();

        let t2 = Task::new(
            "T2".to_string(),
            TaskKind::Verify { timeout_seconds: None },
            vec![t1_id.clone()],
        );
        let t2_id = t2.id.clone();

        let t3 = Task::new(
            "T3".to_string(),
            TaskKind::Verify { timeout_seconds: None },
            vec![t2_id.clone()],
        );
        let t3_id = t3.id.clone();

        // Add in reverse order to ensure topo sort fixes it
        plan.add_task(t3);
        plan.add_task(t2);
        plan.add_task(t1);

        plan.compute_topological_order()
            .expect("topo sort should succeed");

        let pos1 = plan.execution_order.iter().position(|x| x == &t1_id).unwrap();
        let pos2 = plan.execution_order.iter().position(|x| x == &t2_id).unwrap();
        let pos3 = plan.execution_order.iter().position(|x| x == &t3_id).unwrap();

        assert!(pos1 < pos2);
        assert!(pos2 < pos3);
    }

    #[test]
    fn plan_compute_topological_order_fails_on_cycle() {
        let mut plan = Plan::new("Test".into());
        let t1 = Task::new("T1".to_string(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        let t1_id = t1.id.clone();
        let t2 = Task::new(
            "T2".to_string(),
            TaskKind::Verify { timeout_seconds: None },
            vec![t1_id.clone()],
        );
        let t2_id = t2.id.clone();
        plan.add_task(t1);
        plan.add_task(t2);
        plan.tasks.get_mut(&t1_id).unwrap().dependencies.push(t2_id);

        let err = plan
            .compute_topological_order()
            .expect_err("topo sort should fail on cycle");
        assert!(matches!(err, PlanValidationError::CycleDetected));
    }

    #[test]
    fn plan_default_creates_empty_plan() {
        let plan = Plan::default();
        assert_eq!(plan.goal, "");
        assert_eq!(plan.status, PlanStatus::Generating);
        assert_eq!(plan.total_tasks, 0);
    }

    #[test]
    fn plan_pending_and_completed_tasks_filters_correctly() {
        let mut plan = Plan::new("Test".into());
        let mut t1 = Task::new("T1".to_string(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        t1.status = TaskStatus::Pending;
        let mut t2 = Task::new("T2".to_string(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        t2.status = TaskStatus::Success;
        let mut t3 = Task::new("T3".to_string(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        t3.status = TaskStatus::Skipped;

        plan.add_task(t1);
        plan.add_task(t2);
        plan.add_task(t3);
        plan.update_timestamp();

        assert_eq!(plan.pending_tasks().len(), 1);
        assert_eq!(plan.completed_tasks_list().len(), 1);
        assert_eq!(plan.completed_tasks, 2); // Success + Skipped
    }

    #[test]
    fn task_kind_name_covers_all_variants() {
        let variants = vec![
            (TaskKind::GitBranch { name: "x".into() }, "Git Branch"),
            (TaskKind::FileMove { source: "a".into(), target: "b".into() }, "File Move"),
            (TaskKind::FileDelete { path: "x".into() }, "File Delete"),
            (TaskKind::EditFile { file_path: "x".into(), description: "y".into() }, "Edit File"),
            (TaskKind::CreateFile { file_path: "x".into(), content: "y".into(), is_creation: true }, "Create File"),
            (TaskKind::Refactor { args: "x".into(), auto_apply: true }, "Refactor"),
            (TaskKind::UpdateImports { moved_file: "a".into(), target_file: "b".into() }, "Update Imports"),
            (TaskKind::Verify { timeout_seconds: Some(60) }, "Verify"),
            (TaskKind::Fix { max_attempts: 3 }, "Fix"),
            (TaskKind::GitCommit { message: "x".into() }, "Git Commit"),
            (TaskKind::ShellCommand { command: "x".into(), cwd: "/tmp".into(), timeout_seconds: Some(30) }, "Shell Command"),
            (TaskKind::SubPlan { plan_id: "x".into() }, "Sub-Plan"),
        ];

        for (kind, expected_name) in variants {
            assert_eq!(kind.name(), expected_name);
        }
    }

    #[test]
    fn task_kind_is_critical_explicit_non_critical() {
        let non_critical = vec![
            TaskKind::GitBranch { name: "x".into() },
            TaskKind::EditFile { file_path: "x".into(), description: "y".into() },
            TaskKind::Verify { timeout_seconds: None },
            TaskKind::Fix { max_attempts: 3 },
            TaskKind::GitCommit { message: "x".into() },
            TaskKind::ShellCommand { command: "x".into(), cwd: "/tmp".into(), timeout_seconds: None },
            TaskKind::SubPlan { plan_id: "x".into() },
        ];

        for kind in non_critical {
            assert!(!kind.is_critical(), "{:?} should not be critical", kind);
        }
    }

    #[test]
    fn task_kind_is_critical_explicit_critical() {
        let critical = vec![
            TaskKind::FileMove { source: "a".into(), target: "b".into() },
            TaskKind::FileDelete { path: "x".into() },
            TaskKind::CreateFile { file_path: "x".into(), content: "y".into(), is_creation: true },
            TaskKind::Refactor { args: "x".into(), auto_apply: true },
            TaskKind::UpdateImports { moved_file: "a".into(), target_file: "b".into() },
        ];

        for kind in critical {
            assert!(kind.is_critical(), "{:?} should be critical", kind);
        }
    }

    #[test]
    fn task_kind_serialization_roundtrip() {
        let kinds = vec![
            TaskKind::GitBranch { name: "feature/x".into() },
            TaskKind::FileMove { source: "a.rs".into(), target: "b.rs".into() },
            TaskKind::FileDelete { path: "old.rs".into() },
            TaskKind::EditFile { file_path: "src/lib.rs".into(), description: "add fn".into() },
            TaskKind::CreateFile { file_path: "new.rs".into(), content: "fn main(){}".into(), is_creation: true },
            TaskKind::Refactor { args: "rename foo".into(), auto_apply: true },
            TaskKind::UpdateImports { moved_file: "a.rs".into(), target_file: "b.rs".into() },
            TaskKind::Verify { timeout_seconds: Some(120) },
            TaskKind::Fix { max_attempts: 5 },
            TaskKind::GitCommit { message: "feat: x".into() },
            TaskKind::ShellCommand { command: "cargo test".into(), cwd: "/tmp".into(), timeout_seconds: Some(60) },
            TaskKind::SubPlan { plan_id: "plan-123".into() },
        ];

        for original in kinds {
            let json = serde_json::to_string(&original).expect("serialize");
            let deserialized: TaskKind = serde_json::from_str(&json).expect("deserialize");
            assert_eq!(
                serde_json::to_string(&deserialized).unwrap(),
                serde_json::to_string(&original).unwrap(),
                "Roundtrip failed for {:?}",
                original
            );
        }
    }

    #[test]
    fn task_kind_json_structure_uses_tag_and_content() {
        let kind = TaskKind::Verify { timeout_seconds: Some(60) };
        let json = serde_json::to_value(&kind).unwrap();

        assert_eq!(json["type"], "Verify");
        assert_eq!(json["data"]["timeout_seconds"], 60);
    }

    #[test]
    fn task_status_default_is_pending() {
        assert_eq!(TaskStatus::default(), TaskStatus::Pending);
    }

    #[test]
    fn task_status_display_covers_all_variants() {
        let statuses = vec![
            (TaskStatus::Pending, "Pending"),
            (TaskStatus::Running, "Running"),
            (TaskStatus::Success, "Success"),
            (TaskStatus::Failed, "Failed"),
            (TaskStatus::Skipped, "Skipped"),
            (TaskStatus::Retrying, "Retrying"),
        ];

        for (status, expected) in statuses {
            assert_eq!(status.to_string(), expected);
        }
    }

    #[test]
    fn plan_status_default_is_generating() {
        assert_eq!(PlanStatus::default(), PlanStatus::Generating);
    }

    #[test]
    fn plan_status_from_str_paused() {
        assert_eq!("paused".parse::<PlanStatus>().unwrap(), PlanStatus::Paused);
        assert_eq!("PAUSED".parse::<PlanStatus>().unwrap(), PlanStatus::Paused);
    }

    #[test]
    fn task_duration_seconds_handles_inverted_timestamps() {
        let mut task = Task::new("test".into(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        task.started_at = Some(200);
        task.completed_at = Some(100); // end < start
        assert_eq!(task.duration_seconds(), Some(0)); // saturating_sub
    }

    #[test]
    fn task_dependencies_satisfied_with_empty_dependencies() {
        let task = Task::new("test".into(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        let tasks = std::collections::HashMap::new();
        assert!(task.dependencies_satisfied(&tasks));
    }

    #[test]
    fn task_serialization_roundtrip() {
        let mut task = Task::new(
            "Complex task".into(),
            TaskKind::ShellCommand {
                command: "cargo test".into(),
                cwd: "/workspace".into(),
                timeout_seconds: Some(120),
            },
            vec!["dep-1".into(), "dep-2".into()],
        );
        task.status = TaskStatus::Success;
        task.result = Some("All tests passed".into());
        task.attempts = 2;
        task.started_at = Some(1000);
        task.completed_at = Some(2000);

        let json = serde_json::to_string(&task).expect("serialize");
        let deserialized: Task = serde_json::from_str(&json).expect("deserialize");

        assert_eq!(deserialized.id, task.id);
        assert_eq!(deserialized.description, task.description);
        assert_eq!(deserialized.status, task.status);
        assert_eq!(deserialized.result, task.result);
        assert_eq!(deserialized.attempts, task.attempts);
        assert_eq!(deserialized.dependencies, task.dependencies);
    }

    #[test]
    fn plan_is_complete_returns_false_for_empty_plan() {
        let plan = Plan::new("empty".into());
        assert!(!plan.is_complete());
    }

    #[test]
    fn plan_progress_returns_zero_for_empty_plan() {
        let plan = Plan::new("empty".into());
        assert_eq!(plan.progress(), 0.0);
    }

    #[test]
    fn plan_is_complete_with_all_skipped_tasks() {
        let mut plan = Plan::new("all skipped".into());
        let mut t1 = Task::new("task 1".into(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        let mut t2 = Task::new("task 2".into(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        t1.status = TaskStatus::Skipped;
        t2.status = TaskStatus::Skipped;
        plan.add_task(t1);
        plan.add_task(t2);
        assert!(plan.is_complete());
    }

    #[test]
    fn plan_validate_accepts_valid_graph() {
        let mut plan = Plan::new("valid".into());
        let t1 = Task::new("task 1".into(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        let t2 = Task::new("task 2".into(), TaskKind::Verify { timeout_seconds: None }, vec![t1.id.clone()]);
        plan.add_task(t1);
        plan.add_task(t2);
        assert!(plan.validate().is_ok());
    }

    #[test]
    fn plan_compute_topological_order_with_disconnected_components() {
        let mut plan = Plan::new("disconnected".into());
        let t1 = Task::new("task 1".into(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        let t2 = Task::new("task 2".into(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        let t3 = Task::new("task 3".into(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        plan.add_task(t1);
        plan.add_task(t2);
        plan.add_task(t3);
        assert!(plan.compute_topological_order().is_ok());
        assert_eq!(plan.execution_order.len(), 3);
    }

    #[test]
    fn plan_serialization_roundtrip() {
        let mut plan = Plan::new("Test plan".into());
        plan.status = PlanStatus::Executing;
        plan.git_branch = Some("feature/test".into());
        plan.metadata.insert("key1".into(), "value1".into());
        plan.metadata.insert("key2".into(), "value2".into());

        let t1 = Task::new("task 1".into(), TaskKind::GitBranch { name: "test".into() }, vec![]);
        let t2 = Task::new("task 2".into(), TaskKind::Verify { timeout_seconds: Some(60) }, vec![t1.id.clone()]);
        plan.add_task(t1);
        plan.add_task(t2);

        let json = serde_json::to_string(&plan).expect("serialize");
        let deserialized: Plan = serde_json::from_str(&json).expect("deserialize");

        assert_eq!(deserialized.id, plan.id);
        assert_eq!(deserialized.goal, plan.goal);
        assert_eq!(deserialized.status, plan.status);
        assert_eq!(deserialized.git_branch, plan.git_branch);
        assert_eq!(deserialized.tasks.len(), plan.tasks.len());
        assert_eq!(deserialized.execution_order, plan.execution_order);
        assert_eq!(deserialized.metadata, plan.metadata);
    }

    #[test]
    fn plan_progress_event_serialization_roundtrip() {
        let events = vec![
            PlanProgressEvent::TaskStarted {
                task_id: "task-1".into(),
                description: "Running tests".into(),
                kind: "Verify".into(),
            },
            PlanProgressEvent::TaskCompleted {
                task_id: "task-1".into(),
                success: true,
                result: "All tests passed".into(),
            },
            PlanProgressEvent::PlanCompleted {
                success: true,
                completed: 5,
                total: 5,
            },
        ];

        for event in events {
            let json = serde_json::to_string(&event).expect("serialize");
            let deserialized: PlanProgressEvent = serde_json::from_str(&json).expect("deserialize");
            assert_eq!(
                serde_json::to_string(&deserialized).unwrap(),
                serde_json::to_string(&event).unwrap()
            );
        }
    }

    #[test]
    fn plan_validation_error_display_missing_dependency() {
        let error = PlanValidationError::MissingDependency {
            task_id: "task-1".into(),
            missing_dep: "task-999".into(),
        };
        let message = error.to_string();
        assert!(message.contains("task-1"));
        assert!(message.contains("task-999"));
        assert!(message.contains("non-existent"));
    }

    #[test]
    fn plan_validation_error_display_cycle() {
        let error = PlanValidationError::CycleDetected;
        assert_eq!(error.to_string(), "Plan contains a cycle");
    }

    #[test]
    fn plan_validation_error_implements_error_trait() {
        let error = PlanValidationError::CycleDetected;
        let boxed: Box<dyn std::error::Error> = Box::new(error);
        assert!(!boxed.to_string().is_empty());
    }

    #[test]
    fn plan_update_timestamp_counts_mixed_statuses() {
        let mut plan = Plan::new("mixed".into());

        let mut t1 = Task::new("success".into(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        t1.status = TaskStatus::Success;

        let mut t2 = Task::new("failed".into(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        t2.status = TaskStatus::Failed;

        let mut t3 = Task::new("skipped".into(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        t3.status = TaskStatus::Skipped;

        let mut t4 = Task::new("pending".into(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        t4.status = TaskStatus::Pending;

        let mut t5 = Task::new("running".into(), TaskKind::Verify { timeout_seconds: None }, vec![]);
        t5.status = TaskStatus::Running;

        plan.add_task(t1);
        plan.add_task(t2);
        plan.add_task(t3);
        plan.add_task(t4);
        plan.add_task(t5);

        plan.update_timestamp();

        assert_eq!(plan.completed_tasks, 2); // Success + Skipped
        assert_eq!(plan.failed_tasks, 1);    // Failed
        assert_eq!(plan.total_tasks, 5);
    }

    #[test]
    fn task_new_with_dependencies() {
        let deps = vec!["dep-1".into(), "dep-2".into(), "dep-3".into()];
        let task = Task::new(
            "Complex task".into(),
            TaskKind::EditFile { file_path: "src/lib.rs".into(), description: "refactor".into() },
            deps.clone(),
        );

        assert_eq!(task.dependencies, deps);
        assert_eq!(task.status, TaskStatus::Pending);
        assert_eq!(task.attempts, 0);
        assert_eq!(task.max_attempts, 3);
    }

    #[test]
    fn plan_new_initializes_all_fields() {
        let plan = Plan::new("Test goal".into());

        assert!(!plan.id.is_empty());
        assert_eq!(plan.goal, "Test goal");
        assert_eq!(plan.status, PlanStatus::Generating);
        assert!(plan.tasks.is_empty());
        assert!(plan.execution_order.is_empty());
        assert_eq!(plan.current_index, 0);
        assert_eq!(plan.git_branch, None);
        assert_eq!(plan.total_tasks, 0);
        assert_eq!(plan.completed_tasks, 0);
        assert_eq!(plan.failed_tasks, 0);
        assert_eq!(plan.estimated_seconds, 0);
        assert!(plan.metadata.is_empty());
        assert!(plan.created_at > 0);
        assert!(plan.updated_at > 0);
    }
}
