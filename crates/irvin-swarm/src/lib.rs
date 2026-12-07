//! Multi-agent swarm orchestration for autonomous code generation.
//!
//! This crate provides the infrastructure for coordinating multiple LLM-powered
//! agents that work in parallel on isolated git worktrees to solve complex
//! software engineering tasks. The orchestrator partitions a global goal into
//! agent-specific subtasks, executes them concurrently, and merges the results
//! using both line-based and semantic conflict resolution.
//!
//! Architecture:
//!
//! The swarm operates in three phases:
//!
//! 1. Assignment: The [`ContextAssigner`] analyzes the goal and the project's
//!    code graph to determine which agents should work on which parts of the
//!    codebase. Each agent receives a [`SwarmAgentSpec`] containing its role,
//!    subgraph seeds, and an autonomous plan.
//!
//! 2. Execution: Agents run as headless Tokio tasks, each in its own git
//!    worktree managed by [`GitWorktreePool`]. They execute their plans using
//!    the planner, apply changes via the write pipeline, and report progress
//!    through [`SwarmEvent`] broadcasts. No terminal interaction is involved.
//!
//! 3. Merge & Refinement: The [`Orchestrator`] collects results from all
//!    agents and runs them through the [`Merger`] for line-based conflict
//!    resolution, then through the [`SemanticMerger`] for AST-aware structural
//!    conflict detection. In tournament mode, a cross-family LLM judge
//!    evaluates candidates and issues refinement [`Directive`]s to the top-k
//!    agents for iterative improvement.
//!
//! Blind Coordination:
//!
//! Agents never see each other's code, diffs, metrics, or identities. The only
//! information that flows to a refining agent is its own metrics, its own
//! critique (sanitized to remove peer references), and a population-level
//! aggregate profile. This invariant is enforced by the [`blind`] module and
//! the [`DirectiveGenerator`].
//!
//! Deterministic Referee:
//!
//! Before any merge is committed, the [`Referee`] applies hard constraints:
//! compilation status, test tampering detection, LLM verdict contradiction
//! checks, and dead-end loop detection. This ensures that pathological cases
//! are caught even when the LLM judge misses them.

pub mod agent;
pub mod blind;
pub mod context_assigner;
pub mod directive;
pub mod merger;
pub mod mode;
pub mod orchestrator;
pub mod persistence;
pub mod referee;
pub mod semantic_merger;
pub mod ssm_provider;
pub mod state;
pub mod tournament;
pub mod types;
pub mod worktree_pool;
pub mod sampling_override;

// Core agent types
pub use agent::SwarmAgent;
pub use state::{AgentMetrics, AgentState};

// Orchestration
pub use context_assigner::ContextAssigner;
pub use mode::SwarmMode;
pub use orchestrator::{Orchestrator, SwarmEvent, SwarmReport};

// Merging
pub use merger::Merger;
pub use semantic_merger::{
    SemanticConflict, SemanticMergeResult, SemanticMerger, SemanticUnit,
};

// Tournament and judging
pub use directive::{
    Directive, DirectiveConfig, DirectiveGenerator, FocusArea, JudgedCandidateRef,
    WeaknessDimension,
};
pub use referee::{compute_diff_hash, Referee, RefereeConfig, RefereeVerdict};
pub use tournament::{
    AggregateProfile, Candidate, CandidateMetrics, Judge, JudgeConfig, JudgeWeights,
    JudgedCandidate, LlmVerdict, RoundReport, TournamentReport,
};

// Blinding
pub use blind::{blind_diff, detect_leaks, BlindPresentation};

// Worktree isolation
pub use worktree_pool::{GitWorktreePool, WorktreeId};

// Persistence
pub use persistence::{ConflictRecord, ConflictStore, SwarmRecord, SwarmStore};

// Shared vocabulary types
pub use types::{
    AgentId, AgentResult, AgentRole, AgentStatus, ConflictKind, ConflictResolution,
    FileChange, MergeConflict, MergeResult, SwarmAgentSpec, SwarmConfig,
};

// Sampling Override Provider
pub use sampling_override::SamplingOverrideProvider;
