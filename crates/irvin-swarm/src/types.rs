//! Shared vocabulary types for the swarm orchestration system.
//!
//! This module defines the data structures that flow between the orchestrator,
//! the agents, the merger and the tournament judge. Agent specifications,
//! execution results, file changes, merge conflicts and swarm configuration
//! all live here so that every subsystem can depend on a single source of
//! truth without pulling in implementation details from the others.

use irvin_core::MessageBlock;
use irvin_planner::types::Plan;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;

pub use irvin_workspace::{FileRegistryEntry, WorkspaceContext};

use crate::worktree_pool::WorktreeId;

/// Unique identifier for a swarm agent.
pub type AgentId = String;

/// Specialization role for an agent.
///
/// The role drives the heuristics that the context assigner uses to decide
/// which files and symbols belong to each agent's subgraph. A `Backend`
/// agent will naturally gravitate toward API routes, service layers and
/// database models, while a `Tests` agent focuses on test files and
/// assertion patterns. Custom roles are supported for domain-specific
/// specializations that do not fit the predefined categories.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub enum AgentRole {
    /// Generic role with no specialization heuristic.
    #[default]
    Generic,
    /// Backend agent: API routes, services, database models, controllers.
    Backend,
    /// Frontend agent: UI components, views, pages, client-side code.
    Frontend,
    /// Test agent: unit tests, integration tests, e2e specs.
    Tests,
    /// Documentation agent: README, API docs, changelogs.
    Docs,
    /// Configuration agent: build files, CI/CD pipelines, Dockerfiles.
    Config,
    /// Custom role defined by the caller for domain-specific specialization.
    Custom(String),
}

impl serde::Serialize for AgentRole {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Generic => serializer.serialize_str("generic"),
            Self::Backend => serializer.serialize_str("backend"),
            Self::Frontend => serializer.serialize_str("frontend"),
            Self::Tests => serializer.serialize_str("tests"),
            Self::Docs => serializer.serialize_str("docs"),
            Self::Config => serializer.serialize_str("config"),
            Self::Custom(name) => serializer.serialize_str(name),
        }
    }
}

impl<'de> serde::Deserialize<'de> for AgentRole {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct RoleVisitor;

        impl<'de> serde::de::Visitor<'de> for RoleVisitor {
            type Value = AgentRole;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("an agent role string or {\"custom\": ...} map")
            }

            fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<Self::Value, E> {
                Ok(match value {
                    "generic" => AgentRole::Generic,
                    "backend" => AgentRole::Backend,
                    "frontend" => AgentRole::Frontend,
                    "tests" => AgentRole::Tests,
                    "docs" => AgentRole::Docs,
                    "config" => AgentRole::Config,
                    other => AgentRole::Custom(other.to_owned()),
                })
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut variant: Option<String> = None;
                let mut payload: Option<String> = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "custom" => {
                            variant = Some("custom".to_owned());
                            payload = Some(map.next_value()?);
                        }
                        "Generic" | "Backend" | "Frontend" | "Tests" | "Docs" | "Config" => {
                            variant = Some(key);
                            map.next_value::<serde::de::IgnoredAny>()?;
                        }
                        _ => {
                            map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }
                match (variant.as_deref(), payload) {
                    (Some("custom"), Some(name)) => Ok(AgentRole::Custom(name)),
                    (Some("Generic"), _) => Ok(AgentRole::Generic),
                    (Some("Backend"), _) => Ok(AgentRole::Backend),
                    (Some("Frontend"), _) => Ok(AgentRole::Frontend),
                    (Some("Tests"), _) => Ok(AgentRole::Tests),
                    (Some("Docs"), _) => Ok(AgentRole::Docs),
                    (Some("Config"), _) => Ok(AgentRole::Config),
                    _ => Err(serde::de::Error::custom("invalid agent role map")),
                }
            }
        }

        deserializer.deserialize_any(RoleVisitor)
    }
}

impl AgentRole {
    /// Human-readable label used in logs, reports and serialized output.
    #[must_use]
    pub fn label(&self) -> &str {
        match self {
            Self::Generic => "Generic",
            Self::Backend => "Backend",
            Self::Frontend => "Frontend",
            Self::Tests => "Tests",
            Self::Docs => "Docs",
            Self::Config => "Config",
            Self::Custom(name) => name.as_str(),
        }
    }

    /// Emoji icon for terminal and markdown output.
    ///
    /// Intentionally kept separate from [`Display`](std::fmt::Display) so
    /// that log lines and serialized payloads stay emoji-free while UI
    /// layers can still render rich output when they need to.
    #[must_use]
    pub fn icon(&self) -> &'static str {
        match self {
            Self::Generic => "🧩",
            Self::Backend => "⚙️",
            Self::Frontend => "🎨",
            Self::Tests => "🧪",
            Self::Docs => "📚",
            Self::Config => "⚒️",
            Self::Custom(_) => "🔧",
        }
    }

    /// Heuristic path patterns that the context assigner uses to classify
    /// files into roles. A file whose path contains any of these substrings
    /// is assigned to this role; the first matching role wins when several
    /// roles could apply.
    #[must_use]
    pub fn path_patterns(&self) -> &'static [&'static str] {
        match self {
            Self::Generic | Self::Custom(_) => &[],
            Self::Backend => &[
                "/api/",
                "/src/api/",
                "/server/",
                "/services/",
                "/models/",
                "/controllers/",
                "/routes/",
                "/backend/",
            ],
            Self::Frontend => &[
                "/ui/",
                "/src/ui/",
                "/components/",
                "/views/",
                "/pages/",
                "/frontend/",
                "/client/",
                "/web/",
            ],
            Self::Tests => &[
                "/tests/",
                "/test/",
                "/spec/",
                "/__tests__/",
                "/e2e/",
                "_test.",
                ".test.",
                ".spec.",
            ],
            Self::Docs => &[
                "/docs/",
                "/documentation/",
                "README",
                "CHANGELOG",
                "CONTRIBUTING",
                ".md",
            ],
            Self::Config => &[
                "Cargo.toml",
                "package.json",
                "Makefile",
                "Dockerfile",
                ".github/",
                ".gitlab-ci",
                "docker-compose",
            ],
        }
    }
}

impl std::fmt::Display for AgentRole {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// Specification for a single agent in the swarm.
///
/// Built by the context assigner from the global goal and the project's
/// code graph, or supplied explicitly via the FFI when the caller wants
/// full control over agent configuration. The spec carries everything the
/// agent needs to run autonomously: its role, its subgraph seeds, its
/// plan, its provider configuration and its sharing policy for skills,
/// memory and engrams.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SwarmAgentSpec {
    /// Unique agent identifier, typically a UUID v4.
    #[serde(default)]
    pub id: AgentId,
    /// Specialization role that drives context selection heuristics.
    #[serde(default)]
    pub role: AgentRole,
    /// Provider ID for explicit agent routing through the provider registry.
    #[serde(default)]
    pub provider_id: Option<String>,
    /// Model ID override when the agent should use a specific model.
    #[serde(default)]
    pub model: Option<String>,
    /// Seed entity names used to extract the agent's subgraph from the code graph.
    #[serde(default)]
    pub subgraph_seeds: Vec<String>,
    /// Autonomous plan assigned to this agent by the planner.
    #[serde(default)]
    pub plan: Plan,
    /// Maximum depth for subgraph extraction around the seed entities.
    #[serde(default)]
    pub subgraph_depth: usize,
    /// Structural constraints gathered from the code graph, injected as
    /// constraint blocks into the agent's compression pipeline.
    #[serde(default)]
    pub structural_constraints: Vec<MessageBlock>,
    /// API key override for scoped provider instances. Skipped during
    /// serialization to avoid leaking secrets into logs or persistence.
    #[serde(default, skip_serializing, skip_deserializing)]
    pub api_key: Option<String>,
    /// Base URL override for custom or self-hosted LLM endpoints.
    #[serde(default)]
    pub base_url: Option<String>,
    /// Sampling temperature in the `[0.0, 2.0]` range.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Nucleus sampling threshold for cumulative probability cutoff.
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Maximum number of tokens to generate in the completion.
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Custom stop sequences that halt generation when encountered.
    #[serde(default)]
    pub stop: Vec<String>,
    /// Penalty applied to tokens based on their frequency in the text so far.
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    /// Penalty applied to tokens based on their presence in the text so far.
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    /// Random seed for deterministic sampling.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Token budget allocated for model reasoning/thinking blocks.
    #[serde(default)]
    pub thinking_budget_tokens: Option<usize>,
    /// Whether to enable server-side prompt caching.
    #[serde(default)]
    pub enable_prompt_caching: bool,
    /// Additional custom HTTP headers to send with provider requests.
    /// Skipped during serialization to avoid leaking secrets.
    #[serde(default, skip_serializing, skip_deserializing)]
    pub headers: Option<std::collections::HashMap<String, String>>,
    /// Custom HTTP method override for API requests.
    #[serde(default)]
    pub method: Option<String>,
    /// Custom template structure for the request body.
    #[serde(default)]
    pub body_template: Option<String>,
    /// Content-Type header override for requests.
    #[serde(default)]
    pub content_type: Option<String>,
    /// Request timeout duration in seconds.
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    /// Whether to stream the LLM response.
    #[serde(default)]
    pub stream: bool,
    /// Whether to enable recurrent SSM compression across the agent's
    /// LLM calls, preserving hidden state for long-running refinement
    /// rounds.
    #[serde(default)]
    pub ssm_recurrent: bool,
    /// Whether the agent's learned skills are visible to its peers.
    #[serde(default = "default_true")]
    pub share_skills: bool,
    /// Whether the agent reads and writes to the shared memory namespace.
    #[serde(default = "default_true")]
    pub share_memory: bool,
    /// Whether the agent reads and writes to the shared engram namespace.
    #[serde(default = "default_true")]
    pub share_engrams: bool,
    /// Shell command the healer/sandbox runs to verify a fix (e.g.
    /// `cargo test`, `pytest -q`). When absent the swarm falls back to
    /// workspace detection and then to the subsystem configuration.
    #[serde(default)]
    pub verify_command: Option<String>,
    /// Healer subsystem default for `verify_command`, propagated from the
    /// engine configuration. Used as a fallback before workspace detection
    /// when the user explicitly overrode it away from the built-in default.
    #[serde(default)]
    pub healer_verify_command_default: Option<String>,
    /// Maximum healer attempts per failure for this agent. Falls back to
    /// the healer subsystem configuration when unset.
    #[serde(default)]
    pub healer_max_attempts: Option<usize>,
    /// Per-attempt healer timeout in seconds for this agent. Falls back to
    /// the healer subsystem configuration when unset.
    #[serde(default)]
    pub healer_timeout_secs: Option<u64>,
    /// Whether to trigger engram consolidation after this agent's swarm
    /// run completes successfully.
    #[serde(default)]
    pub consolidate_on_finish: bool,
}

fn default_true() -> bool {
    true
}

/// Runtime status of an agent within a swarm execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AgentStatus {
    /// Agent has been spawned but has not started executing yet.
    Pending,
    /// Agent is currently executing its plan.
    Running,
    /// Agent completed its plan successfully.
    Success,
    /// Agent failed during execution.
    Failed,
    /// Agent was cancelled by the orchestrator before completion.
    Cancelled,
}

impl AgentStatus {
    /// Whether this status represents a terminal state.
    #[must_use]
    pub fn is_terminal(self) -> bool {
        matches!(self, Self::Success | Self::Failed | Self::Cancelled)
    }

    /// Whether this status represents a successful outcome.
    #[must_use]
    pub fn is_success(self) -> bool {
        matches!(self, Self::Success)
    }

    /// Emoji icon for terminal and markdown output.
    #[must_use]
    pub fn icon(self) -> &'static str {
        match self {
            Self::Pending => "⏳",
            Self::Running => "🔄",
            Self::Success => "✅",
            Self::Failed => "❌",
            Self::Cancelled => "🚫",
        }
    }
}

impl std::fmt::Display for AgentStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Pending => f.write_str("pending"),
            Self::Running => f.write_str("running"),
            Self::Success => f.write_str("success"),
            Self::Failed => f.write_str("failed"),
            Self::Cancelled => f.write_str("cancelled"),
        }
    }
}

/// Result produced by a single agent after execution.
///
/// Carries the agent's file changes, execution metrics, worktree
/// references for the merge phase, and cost accounting data. The
/// `changes` and `worktree_id` fields are skipped during serialization
/// because they contain large diffs and internal handles that have no
/// meaning outside the orchestrator process.
#[derive(Debug, Clone, Serialize)]
pub struct AgentResult {
    /// Agent identifier.
    pub agent_id: AgentId,
    /// Agent role.
    pub role: AgentRole,
    /// Final execution status.
    pub status: AgentStatus,
    /// File changes proposed by this agent, skipped during serialization.
    #[serde(skip)]
    pub changes: Vec<FileChange>,
    /// Error message when status is `Failed`, `None` otherwise.
    pub error: Option<String>,
    /// Wall-clock duration of the agent's execution in seconds.
    pub duration_secs: f64,
    /// Number of plan tasks that reached a successful state.
    pub tasks_completed: usize,
    /// Statistics about the subgraph the agent operated on.
    pub subgraph_stats: SubgraphStats,
    /// Git branch name from the worktree, used by the merger.
    pub worktree_branch: Option<String>,
    /// Worktree ID for lifecycle management, skipped during serialization.
    #[serde(skip)]
    pub worktree_id: Option<WorktreeId>,
    /// Worktree filesystem path for remapping file changes back to the
    /// main workspace, skipped during serialization.
    #[serde(skip)]
    pub worktree_path: Option<PathBuf>,
    /// Tournament metrics collected during execution.
    pub metrics: Option<crate::tournament::CandidateMetrics>,
    /// Per-agent override for post-swarm engram consolidation.
    pub consolidate_on_finish: bool,
    /// Number of files touched by this agent's changes.
    #[serde(rename = "files_changed_count")]
    pub files_changed_count: usize,
    /// Total lines added across all file changes.
    #[serde(rename = "lines_added_count")]
    pub lines_added_count: usize,
    /// Total lines removed across all file changes.
    #[serde(rename = "lines_removed_count")]
    pub lines_removed_count: usize,
    /// Cost in USD for this agent's LLM calls.
    #[serde(default)]
    pub cost_usd: f64,
    /// Input tokens consumed across all LLM calls.
    #[serde(default)]
    pub tokens_in: u64,
    /// Output tokens produced across all LLM calls.
    #[serde(default)]
    pub tokens_out: u64,
    /// Total number of LLM API calls made.
    #[serde(default)]
    pub llm_calls: u64,
}

impl AgentResult {
    /// Recompute the file and line count summaries from the `changes`
    /// vector without touching the cost and token fields.
    ///
    /// This is the method to call before serializing an `AgentResult` for
    /// the FFI layer, where the consumer needs accurate file/line counts
    /// but the cost data was already populated by the accounting provider
    /// during execution.
    #[must_use]
    pub fn with_change_summaries(mut self) -> Self {
        self.files_changed_count = self.changes.len();
        self.lines_added_count = self.changes.iter().map(|c| c.lines_added).sum();
        self.lines_removed_count = self.changes.iter().map(|c| c.lines_removed).sum();
        self
    }

    /// Build a result representing a graceful cancellation before any
    /// work was done.
    #[must_use]
    pub fn cancelled(agent_id: AgentId, role: AgentRole) -> Self {
        Self {
            agent_id,
            role,
            status: AgentStatus::Cancelled,
            changes: Vec::new(),
            error: Some("Shutdown requested".into()),
            duration_secs: 0.0,
            tasks_completed: 0,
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
        }
    }

    /// Build a result representing a failure that occurred before any
    /// file was touched.
    ///
    /// The caller may pass a non-default `subgraph_stats` when the
    /// failure happened after subgraph extraction, for example during
    /// sandbox initialization or worktree acquisition.
    #[must_use]
    pub fn failed(
        agent_id: AgentId,
        role: AgentRole,
        error: String,
        subgraph_stats: SubgraphStats,
    ) -> Self {
        Self {
            agent_id,
            role,
            status: AgentStatus::Failed,
            changes: Vec::new(),
            error: Some(error),
            duration_secs: 0.0,
            tasks_completed: 0,
            subgraph_stats,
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

    /// Build a successful result that produced no file changes.
    ///
    /// Used when the agent's subgraph is empty: the run is still
    /// considered a success because there was nothing to do, but the
    /// stats and elapsed time are reported so the orchestrator can
    /// account for the work.
    #[must_use]
    pub fn empty_success(
        agent_id: AgentId,
        role: AgentRole,
        subgraph_stats: SubgraphStats,
        duration_secs: f64,
    ) -> Self {
        Self {
            agent_id,
            role,
            status: AgentStatus::Success,
            changes: Vec::new(),
            error: None,
            duration_secs,
            tasks_completed: 0,
            subgraph_stats,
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
}

/// Statistics about an agent's subgraph extracted from the code graph.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct SubgraphStats {
    /// Number of nodes in the subgraph.
    pub nodes: usize,
    /// Number of edges in the subgraph.
    pub edges: usize,
    /// Number of distinct files referenced by the subgraph.
    pub files: usize,
}

/// A proposed change to a single file, produced by one agent.
#[derive(Debug, Clone)]
pub struct FileChange {
    /// Absolute path to the file within the worktree or workspace.
    pub path: PathBuf,
    /// Unified diff in standard `--- a/... +++ b/...` format.
    pub diff: String,
    /// Identifier of the agent that produced this change.
    pub agent_id: AgentId,
    /// Number of lines added by this change.
    pub lines_added: usize,
    /// Number of lines removed by this change.
    pub lines_removed: usize,
    /// Whether this change creates a file that did not exist before.
    pub is_creation: bool,
}

impl FileChange {
    /// Remap the file path from a worktree directory to the main
    /// workspace directory.
    ///
    /// Agents execute inside isolated git worktrees, so the paths in
    /// their `FileChange` entries point to worktree-specific
    /// directories. The merger needs paths relative to the main
    /// workspace to apply the changes correctly. This method strips the
    /// worktree prefix and replaces it with the workspace root.
    #[must_use]
    pub fn remap_to_workspace(
        &self,
        worktree_path: &std::path::Path,
        workspace_path: &std::path::Path,
    ) -> Self {
        let remapped_path = if self.path.starts_with(worktree_path) {
            if let Ok(relative) = self.path.strip_prefix(worktree_path) {
                workspace_path.join(relative)
            } else {
                self.path.clone()
            }
        } else {
            self.path.clone()
        };

        Self {
            path: remapped_path,
            diff: self.diff.clone(),
            agent_id: self.agent_id.clone(),
            lines_added: self.lines_added,
            lines_removed: self.lines_removed,
            is_creation: self.is_creation,
        }
    }
}

/// Conflict detected when merging changes from two or more agents.
#[derive(Debug, Clone)]
pub struct MergeConflict {
    /// Path to the conflicting file.
    pub file_path: PathBuf,
    /// First agent involved in the conflict.
    pub agent_a: AgentId,
    /// Second agent involved in the conflict.
    pub agent_b: AgentId,
    /// Line numbers where the conflict occurs.
    pub conflict_lines: Vec<usize>,
    /// Git-style conflict markers showing both versions.
    pub conflict_markers: String,
}

/// Result of the merge phase, combining all agent changes.
#[derive(Debug, Clone)]
pub struct MergeResult {
    /// Successfully merged file changes.
    pub merged_changes: Vec<FileChange>,
    /// Conflicts that could not be automatically resolved.
    pub conflicts: Vec<MergeConflict>,
    /// Whether all changes were merged without conflicts.
    pub clean: bool,
}

impl MergeResult {
    /// Build a clean merge result with no conflicts.
    #[must_use]
    pub fn clean(merged_changes: Vec<FileChange>) -> Self {
        Self {
            merged_changes,
            conflicts: Vec::new(),
            clean: true,
        }
    }

    /// Build a merge result that contains unresolvable conflicts.
    #[must_use]
    pub fn with_conflicts(
        merged_changes: Vec<FileChange>,
        conflicts: Vec<MergeConflict>,
    ) -> Self {
        Self {
            merged_changes,
            conflicts,
            clean: false,
        }
    }
}

/// Configuration options for a swarm execution.
///
/// Defaults are sourced from
/// [`SwarmSubsystemConfig`](irvin_config::SwarmSubsystemConfig) so that
/// operators can tune the swarm from a single configuration surface.
#[derive(Debug, Clone)]
pub struct SwarmConfig {
    /// Maximum number of concurrent agents. Zero means auto-detect
    /// based on available CPU cores, capped at 16.
    pub max_agents: usize,
    /// Global timeout in seconds. Zero means no timeout.
    pub timeout_secs: u64,
    /// Whether to automatically attempt fixing verification failures.
    pub auto_fix: bool,
    /// Maximum number of auto-fix attempts per agent.
    pub max_fix_attempts: u32,
    /// Subgraph extraction depth for each agent's context.
    pub subgraph_depth: usize,
    /// Whether to record the completed swarm as a reusable skill.
    pub record_as_skill: bool,
    /// Configuration for the tournament judge.
    pub judge_config: crate::tournament::JudgeConfig,
    /// Explicit provider ID for the judge, overriding auto-selection.
    pub judge_provider_id: Option<String>,
    /// Per-agent provider overrides keyed by agent ID.
    pub agent_providers: HashMap<AgentId, String>,
    /// Whether to trigger engram consolidation after swarm completion.
    pub consolidate_on_finish: bool,
}

impl Default for SwarmConfig {
    fn default() -> Self {
        let defaults = irvin_config::SwarmSubsystemConfig::default();
        Self {
            max_agents: defaults.default_max_agents,
            timeout_secs: defaults.default_timeout_secs,
            auto_fix: true,
            max_fix_attempts: defaults.default_max_fix_attempts,
            subgraph_depth: defaults.default_subgraph_depth,
            record_as_skill: true,
            judge_config: crate::tournament::JudgeConfig::default(),
            judge_provider_id: None,
            agent_providers: HashMap::new(),
            consolidate_on_finish: false,
        }
    }
}

impl SwarmConfig {
    /// Resolve the effective maximum agent count.
    ///
    /// When `max_agents` is zero the value is derived from the number
    /// of available CPU cores, capped at 16 to prevent resource
    /// exhaustion on large machines.
    #[must_use]
    pub fn effective_max_agents(&self) -> usize {
        if self.max_agents == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(16)
        } else {
            self.max_agents
        }
    }
}

/// Persisted record of a semantic conflict and its resolution.
///
/// Stored in SQLite by the conflict persistence layer so that the
/// semantic merger can look up historical resolutions for recurring
/// conflicts on the same symbol.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConflictRecord {
    /// Unique identifier for this conflict instance.
    pub id: String,
    /// Swarm session that produced this conflict.
    pub swarm_id: String,
    /// Agent that triggered the conflict.
    pub agent_id: String,
    /// Kind of semantic conflict detected.
    pub conflict_kind: ConflictKind,
    /// Symbol name involved in the conflict.
    pub symbol_name: String,
    /// File paths involved in the conflict.
    pub file_paths: Vec<String>,
    /// Resolution applied to the conflict.
    pub resolution: ConflictResolution,
    /// Unix timestamp when the conflict was detected.
    pub detected_at: i64,
    /// Unix timestamp when the conflict was resolved, if applicable.
    pub resolved_at: Option<i64>,
}

/// Classification of semantic conflicts detected by the merger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConflictKind {
    /// A symbol was removed by one agent but is still referenced by others.
    OrphanedSymbol,
    /// Two agents defined the same symbol independently.
    DuplicateDefinition,
    /// A symbol was renamed by one agent without updating all callers.
    RenamedSymbol,
}

impl std::fmt::Display for ConflictKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::OrphanedSymbol => f.write_str("orphaned_symbol"),
            Self::DuplicateDefinition => f.write_str("duplicate_definition"),
            Self::RenamedSymbol => f.write_str("renamed_symbol"),
        }
    }
}

impl std::str::FromStr for ConflictKind {
    type Err = ConflictKindParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim() {
            "orphaned_symbol" | "OrphanedSymbol" => Ok(Self::OrphanedSymbol),
            "duplicate_definition" | "DuplicateDefinition" => Ok(Self::DuplicateDefinition),
            "renamed_symbol" | "RenamedSymbol" => Ok(Self::RenamedSymbol),
            other => Err(ConflictKindParseError(other.to_string())),
        }
    }
}

/// Error returned when a string cannot be parsed into a [`ConflictKind`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConflictKindParseError(String);

impl std::fmt::Display for ConflictKindParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "unknown conflict kind: '{}'", self.0)
    }
}

impl std::error::Error for ConflictKindParseError {}

/// How a semantic conflict was resolved.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConflictResolution {
    /// Kept the definition from the first agent, discarded the second.
    KeptFirst {
        /// Identifier of the agent whose definition was kept.
        agent_id: String,
    },
    /// Kept the definition from the second agent, discarded the first.
    KeptLast {
        /// Identifier of the agent whose definition was kept.
        agent_id: String,
    },
    /// Both definitions were merged into a single coherent version.
    Merged,
    /// A missing import was injected to resolve an orphaned symbol.
    ImportInjected {
        /// Module path that was added as an import statement.
        import_path: String,
    },
    /// One of the conflicting symbols was renamed to avoid the clash.
    Renamed {
        /// Original name before the rename.
        old_name: String,
        /// New name after the rename.
        new_name: String,
    },
    /// The semantic merger resolved the conflict automatically.
    AutoResolved,
    /// The conflict remains unresolved and requires human intervention.
    Unresolved,
    /// Shorthand for automatic resolution without additional metadata.
    Auto,
    /// The conflict requires manual resolution by a human.
    Manual,
    /// The proposed resolution was rejected.
    Rejected,
}

impl std::fmt::Display for ConflictResolution {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::KeptFirst { agent_id } => write!(f, "kept_first({})", agent_id),
            Self::KeptLast { agent_id } => write!(f, "kept_last({})", agent_id),
            Self::Merged => f.write_str("merged"),
            Self::ImportInjected { import_path } => {
                write!(f, "import_injected({})", import_path)
            }
            Self::Renamed { old_name, new_name } => {
                write!(f, "renamed({} -> {})", old_name, new_name)
            }
            Self::AutoResolved => f.write_str("auto_resolved"),
            Self::Unresolved => f.write_str("unresolved"),
            Self::Auto => f.write_str("auto"),
            Self::Manual => f.write_str("manual"),
            Self::Rejected => f.write_str("rejected"),
        }
    }
}

impl std::str::FromStr for ConflictResolution {
    type Err = ConflictResolutionParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let s = s.trim();
        if let Some(inner) = s.strip_prefix("kept_first(").and_then(|r| r.strip_suffix(')')) {
            return Ok(Self::KeptFirst {
                agent_id: inner.to_string(),
            });
        }
        if let Some(inner) = s.strip_prefix("kept_last(").and_then(|r| r.strip_suffix(')')) {
            return Ok(Self::KeptLast {
                agent_id: inner.to_string(),
            });
        }
        if let Some(inner) = s
            .strip_prefix("import_injected(")
            .and_then(|r| r.strip_suffix(')'))
        {
            return Ok(Self::ImportInjected {
                import_path: inner.to_string(),
            });
        }
        if let Some(inner) = s.strip_prefix("renamed(").and_then(|r| r.strip_suffix(')')) {
            let parts: Vec<&str> = inner.splitn(2, " -> ").collect();
            return Ok(Self::Renamed {
                old_name: parts.first().copied().unwrap_or("").to_string(),
                new_name: parts.get(1).copied().unwrap_or("").to_string(),
            });
        }
        match s {
            "merged" => Ok(Self::Merged),
            "auto_resolved" => Ok(Self::AutoResolved),
            "unresolved" => Ok(Self::Unresolved),
            "auto" => Ok(Self::Auto),
            "manual" => Ok(Self::Manual),
            "rejected" => Ok(Self::Rejected),
            other => Err(ConflictResolutionParseError(other.to_string())),
        }
    }
}

/// Error returned when a string cannot be parsed into a [`ConflictResolution`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConflictResolutionParseError(String);

impl std::fmt::Display for ConflictResolutionParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "unknown conflict resolution: '{}'", self.0)
    }
}

impl std::error::Error for ConflictResolutionParseError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agent_role_labels_are_distinct() {
        let roles = [
            AgentRole::Backend,
            AgentRole::Frontend,
            AgentRole::Tests,
            AgentRole::Docs,
            AgentRole::Config,
            AgentRole::Custom("Security".into()),
        ];
        let labels: Vec<&str> = roles.iter().map(|r| r.label()).collect();
        let unique: std::collections::HashSet<&str> = labels.iter().copied().collect();
        assert_eq!(labels.len(), unique.len(), "all labels must be distinct");
    }

    #[test]
    fn agent_role_display_produces_clean_label_without_emoji() {
        assert_eq!(format!("{}", AgentRole::Backend), "Backend");
        assert_eq!(format!("{}", AgentRole::Tests), "Tests");
        assert_eq!(
            format!("{}", AgentRole::Custom("Security".into())),
            "Security"
        );
    }

    #[test]
    fn agent_role_custom_has_empty_path_patterns() {
        let role = AgentRole::Custom("Security".into());
        assert!(role.path_patterns().is_empty());
    }

    #[test]
    fn agent_role_path_patterns_match_expected_files() {
        assert!(AgentRole::Backend
            .path_patterns()
            .iter()
            .any(|p| "src/api/users.rs".contains(p)));
        assert!(AgentRole::Frontend
            .path_patterns()
            .iter()
            .any(|p| "src/components/Button.tsx".contains(p)));
        assert!(AgentRole::Tests
            .path_patterns()
            .iter()
            .any(|p| "tests/auth_test.rs".contains(p)));
        assert!(AgentRole::Docs
            .path_patterns()
            .iter()
            .any(|p| "docs/api.md".contains(p)));
        assert!(AgentRole::Config
            .path_patterns()
            .iter()
            .any(|p| "Cargo.toml".contains(p)));
    }

    #[test]
    fn agent_role_serde_round_trip() {
        let roles = vec![
            AgentRole::Backend,
            AgentRole::Frontend,
            AgentRole::Custom("ML".into()),
        ];
        for role in roles {
            let json = serde_json::to_string(&role).expect("serialize");
            let back: AgentRole = serde_json::from_str(&json).expect("deserialize");
            assert_eq!(back, role);
        }
    }

    #[test]
    fn agent_role_deserializes_python_plain_strings() {
        let cases = [
            (r#""generic""#, AgentRole::Generic),
            (r#""backend""#, AgentRole::Backend),
            (r#""frontend""#, AgentRole::Frontend),
            (r#""tests""#, AgentRole::Tests),
            (r#""docs""#, AgentRole::Docs),
            (r#""config""#, AgentRole::Config),
            (r#""assistant""#, AgentRole::Custom("assistant".into())),
        ];
        for (json, expected) in cases {
            let role: AgentRole = serde_json::from_str(json).expect("plain string role");
            assert_eq!(role, expected);
        }
    }

    #[test]
    fn agent_role_deserializes_legacy_internally_tagged_map() {
        let role: AgentRole =
            serde_json::from_str(r#"{"custom": "Security"}"#).expect("legacy custom map");
        assert_eq!(role, AgentRole::Custom("Security".into()));

        let unit: AgentRole = serde_json::from_str(r#"{"Backend": null}"#).expect("legacy unit map");
        assert_eq!(unit, AgentRole::Backend);
    }

    #[test]
    fn agent_role_serializes_custom_as_plain_string() {
        let json = serde_json::to_string(&AgentRole::Custom("assistant".into())).expect("serialize");
        assert_eq!(json, r#""assistant""#);
        let json2 = serde_json::to_string(&AgentRole::Backend).expect("serialize");
        assert_eq!(json2, r#""backend""#);
    }

    #[test]
    fn agent_status_display_is_clean_text() {
        assert_eq!(format!("{}", AgentStatus::Pending), "pending");
        assert_eq!(format!("{}", AgentStatus::Running), "running");
        assert_eq!(format!("{}", AgentStatus::Success), "success");
        assert_eq!(format!("{}", AgentStatus::Failed), "failed");
        assert_eq!(format!("{}", AgentStatus::Cancelled), "cancelled");
    }

    #[test]
    fn agent_status_is_terminal_for_final_states() {
        assert!(!AgentStatus::Pending.is_terminal());
        assert!(!AgentStatus::Running.is_terminal());
        assert!(AgentStatus::Success.is_terminal());
        assert!(AgentStatus::Failed.is_terminal());
        assert!(AgentStatus::Cancelled.is_terminal());
    }

    #[test]
    fn agent_status_is_success_only_for_success() {
        assert!(!AgentStatus::Pending.is_success());
        assert!(!AgentStatus::Running.is_success());
        assert!(AgentStatus::Success.is_success());
        assert!(!AgentStatus::Failed.is_success());
        assert!(!AgentStatus::Cancelled.is_success());
    }

    #[test]
    fn agent_result_cancelled_has_correct_defaults() {
        let result = AgentResult::cancelled("agent-1".into(), AgentRole::Backend);
        assert_eq!(result.status, AgentStatus::Cancelled);
        assert_eq!(result.error.as_deref(), Some("Shutdown requested"));
        assert!(result.changes.is_empty());
        assert_eq!(result.cost_usd, 0.0);
        assert_eq!(result.tokens_in, 0);
        assert_eq!(result.duration_secs, 0.0);
    }

    #[test]
    fn agent_result_failed_carries_error_and_stats() {
        let stats = SubgraphStats {
            nodes: 10,
            edges: 5,
            files: 3,
        };
        let result = AgentResult::failed(
            "agent-2".into(),
            AgentRole::Tests,
            "sandbox init failed".into(),
            stats,
        );
        assert_eq!(result.status, AgentStatus::Failed);
        assert_eq!(result.error.as_deref(), Some("sandbox init failed"));
        assert_eq!(result.subgraph_stats.nodes, 10);
        assert_eq!(result.subgraph_stats.edges, 5);
        assert_eq!(result.subgraph_stats.files, 3);
    }

    #[test]
    fn agent_result_empty_success_reports_duration() {
        let stats = SubgraphStats {
            nodes: 0,
            edges: 0,
            files: 0,
        };
        let result = AgentResult::empty_success(
            "agent-3".into(),
            AgentRole::Docs,
            stats,
            1.5,
        );
        assert_eq!(result.status, AgentStatus::Success);
        assert!(result.error.is_none());
        assert_eq!(result.duration_secs, 1.5);
        assert!(result.changes.is_empty());
    }

    #[test]
    fn with_change_summaries_computes_counts_without_resetting_cost() {
        let changes = vec![
            FileChange {
                path: PathBuf::from("src/a.rs"),
                diff: String::new(),
                agent_id: "agent-1".into(),
                lines_added: 10,
                lines_removed: 3,
                is_creation: false,
            },
            FileChange {
                path: PathBuf::from("src/b.rs"),
                diff: String::new(),
                agent_id: "agent-1".into(),
                lines_added: 5,
                lines_removed: 2,
                is_creation: true,
            },
        ];

        let mut result = AgentResult::empty_success(
            "agent-1".into(),
            AgentRole::Backend,
            SubgraphStats::default(),
            1.0,
        );
        result.changes = changes;
        result.cost_usd = 0.42;
        result.tokens_in = 1000;
        result.tokens_out = 500;
        result.llm_calls = 3;

        let summarized = result.with_change_summaries();

        assert_eq!(summarized.files_changed_count, 2);
        assert_eq!(summarized.lines_added_count, 15);
        assert_eq!(summarized.lines_removed_count, 5);
        assert_eq!(
            summarized.cost_usd, 0.42,
            "with_change_summaries must preserve cost data"
        );
        assert_eq!(
            summarized.tokens_in, 1000,
            "with_change_summaries must preserve token data"
        );
        assert_eq!(summarized.tokens_out, 500);
        assert_eq!(summarized.llm_calls, 3);
    }

    #[test]
    fn file_change_remap_strips_worktree_prefix() {
        let change = FileChange {
            path: PathBuf::from("/worktrees/wt-1/src/auth.rs"),
            diff: String::new(),
            agent_id: "agent-1".into(),
            lines_added: 5,
            lines_removed: 2,
            is_creation: false,
        };

        let remapped = change.remap_to_workspace(
            std::path::Path::new("/worktrees/wt-1"),
            std::path::Path::new("/workspace"),
        );

        assert_eq!(remapped.path, PathBuf::from("/workspace/src/auth.rs"));
        assert_eq!(remapped.lines_added, 5);
        assert_eq!(remapped.lines_removed, 2);
    }

    #[test]
    fn file_change_remap_preserves_path_outside_worktree() {
        let change = FileChange {
            path: PathBuf::from("/other/location/file.rs"),
            diff: String::new(),
            agent_id: "agent-1".into(),
            lines_added: 1,
            lines_removed: 0,
            is_creation: false,
        };

        let remapped = change.remap_to_workspace(
            std::path::Path::new("/worktrees/wt-1"),
            std::path::Path::new("/workspace"),
        );

        assert_eq!(
            remapped.path,
            PathBuf::from("/other/location/file.rs"),
            "paths outside the worktree must be left untouched"
        );
    }

    #[test]
    fn merge_result_clean_has_no_conflicts() {
        let result = MergeResult::clean(vec![]);
        assert!(result.clean);
        assert!(result.conflicts.is_empty());
        assert!(result.merged_changes.is_empty());
    }

    #[test]
    fn merge_result_with_conflicts_is_not_clean() {
        let conflict = MergeConflict {
            file_path: PathBuf::from("src/main.rs"),
            agent_a: "a1".into(),
            agent_b: "a2".into(),
            conflict_lines: vec![10, 11, 12],
            conflict_markers: "<<<<<<< a1\n...\n>>>>>>> a2".into(),
        };
        let result = MergeResult::with_conflicts(vec![], vec![conflict]);
        assert!(!result.clean);
        assert_eq!(result.conflicts.len(), 1);
        assert_eq!(result.conflicts[0].agent_a, "a1");
        assert_eq!(result.conflicts[0].agent_b, "a2");
    }

    #[test]
    fn swarm_config_effective_max_agents_auto_detects_when_zero() {
        let mut config = SwarmConfig::default();
        config.max_agents = 0;
        let effective = config.effective_max_agents();
        assert!(effective > 0, "auto-detect must return at least 1");
        assert!(effective <= 16, "auto-detect must cap at 16");
    }

    #[test]
    fn swarm_config_effective_max_agents_respects_explicit_value() {
        let mut config = SwarmConfig::default();
        config.max_agents = 4;
        assert_eq!(config.effective_max_agents(), 4);

        config.max_agents = 32;
        assert_eq!(
            config.effective_max_agents(),
            32,
            "explicit values above 16 must not be capped"
        );
    }

    #[test]
    fn swarm_config_default_has_sensible_values() {
        let config = SwarmConfig::default();
        assert!(config.auto_fix);
        assert!(config.record_as_skill);
        assert!(!config.consolidate_on_finish);
        assert!(config.judge_provider_id.is_none());
        assert!(config.agent_providers.is_empty());
    }

    #[test]
    fn conflict_kind_display_round_trip() {
        let kinds = [
            ConflictKind::OrphanedSymbol,
            ConflictKind::DuplicateDefinition,
            ConflictKind::RenamedSymbol,
        ];
        for kind in kinds {
            let displayed = kind.to_string();
            let parsed: ConflictKind = displayed.parse().expect("must parse back");
            assert_eq!(parsed, kind);
        }
    }

    #[test]
    fn conflict_kind_from_str_accepts_serde_names() {
        assert_eq!(
            "orphaned_symbol".parse::<ConflictKind>().unwrap(),
            ConflictKind::OrphanedSymbol
        );
        assert_eq!(
            "duplicate_definition".parse::<ConflictKind>().unwrap(),
            ConflictKind::DuplicateDefinition
        );
        assert_eq!(
            "renamed_symbol".parse::<ConflictKind>().unwrap(),
            ConflictKind::RenamedSymbol
        );
    }

    #[test]
    fn conflict_kind_from_str_rejects_unknown() {
        let result = "unknown_kind".parse::<ConflictKind>();
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(
            err.to_string().contains("unknown_kind"),
            "error must echo the offending input, got: {}",
            err
        );
    }

    #[test]
    fn conflict_resolution_display_round_trip_for_simple_variants() {
        let resolutions = [
            ConflictResolution::Merged,
            ConflictResolution::AutoResolved,
            ConflictResolution::Unresolved,
            ConflictResolution::Auto,
            ConflictResolution::Manual,
            ConflictResolution::Rejected,
        ];
        for resolution in resolutions {
            let displayed = resolution.to_string();
            let parsed: ConflictResolution = displayed.parse().expect("must parse back");
            assert_eq!(parsed, resolution);
        }
    }

    #[test]
    fn conflict_resolution_display_round_trip_for_parameterized_variants() {
        let kept_first = ConflictResolution::KeptFirst {
            agent_id: "agent-1".into(),
        };
        assert_eq!(kept_first.to_string(), "kept_first(agent-1)");
        let parsed: ConflictResolution = kept_first.to_string().parse().unwrap();
        assert_eq!(parsed, kept_first);

        let kept_last = ConflictResolution::KeptLast {
            agent_id: "agent-2".into(),
        };
        assert_eq!(kept_last.to_string(), "kept_last(agent-2)");
        let parsed: ConflictResolution = kept_last.to_string().parse().unwrap();
        assert_eq!(parsed, kept_last);

        let injected = ConflictResolution::ImportInjected {
            import_path: "crate::auth::JwtToken".into(),
        };
        assert_eq!(
            injected.to_string(),
            "import_injected(crate::auth::JwtToken)"
        );
        let parsed: ConflictResolution = injected.to_string().parse().unwrap();
        assert_eq!(parsed, injected);

        let renamed = ConflictResolution::Renamed {
            old_name: "old_func".into(),
            new_name: "new_func".into(),
        };
        assert_eq!(renamed.to_string(), "renamed(old_func -> new_func)");
        let parsed: ConflictResolution = renamed.to_string().parse().unwrap();
        assert_eq!(parsed, renamed);
    }

    #[test]
    fn conflict_resolution_from_str_does_not_confuse_auto_with_auto_resolved() {
        let auto: ConflictResolution = "auto".parse().unwrap();
        let auto_resolved: ConflictResolution = "auto_resolved".parse().unwrap();
        assert_ne!(
            auto, auto_resolved,
            "'auto' and 'auto_resolved' must parse to distinct variants"
        );
        assert_eq!(auto, ConflictResolution::Auto);
        assert_eq!(auto_resolved, ConflictResolution::AutoResolved);
    }

    #[test]
    fn conflict_resolution_from_str_rejects_unknown() {
        let result = "not_a_resolution".parse::<ConflictResolution>();
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.to_string().contains("not_a_resolution"));
    }

    #[test]
    fn conflict_resolution_from_str_does_not_match_substrings() {
        // "unmerged" contains "merged" but must not parse as Merged
        let result = "unmerged".parse::<ConflictResolution>();
        assert!(
            result.is_err(),
            "substring matches must not produce false positives"
        );

        // "manually" contains "manual" but must not parse as Manual
        let result = "manually".parse::<ConflictResolution>();
        assert!(
            result.is_err(),
            "substring matches must not produce false positives"
        );
    }

    #[test]
    fn subgraph_stats_default_is_zeroed() {
        let stats = SubgraphStats::default();
        assert_eq!(stats.nodes, 0);
        assert_eq!(stats.edges, 0);
        assert_eq!(stats.files, 0);
    }

    #[test]
    fn subgraph_stats_serde_round_trip() {
        let stats = SubgraphStats {
            nodes: 42,
            edges: 17,
            files: 5,
        };
        let json = serde_json::to_string(&stats).expect("serialize");
        let back: SubgraphStats = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.nodes, 42);
        assert_eq!(back.edges, 17);
        assert_eq!(back.files, 5);
    }

    #[test]
    fn swarm_agent_spec_default_shares_everything() {
        // The derived Default impl sets every bool to false; the sharing
        // flags only default to true through serde's default = "default_true"
        // during deserialization, so validate the serde contract here.
        let spec: SwarmAgentSpec = serde_json::from_str("{}").expect("empty object must deserialize");
        assert!(spec.share_skills);
        assert!(spec.share_memory);
        assert!(spec.share_engrams);
        assert!(!spec.ssm_recurrent);
        assert!(!spec.consolidate_on_finish);
    }

    #[test]
    fn swarm_agent_spec_api_key_is_not_serialized() {
        let mut spec = SwarmAgentSpec::default();
        spec.id = "agent-1".into();
        spec.api_key = Some("secret-key-12345".into());
        let json = serde_json::to_string(&spec).expect("serialize");
        assert!(
            !json.contains("secret-key"),
            "api_key must not appear in serialized output"
        );
    }
}
