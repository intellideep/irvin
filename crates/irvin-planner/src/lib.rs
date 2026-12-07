//! Autonomous planning and execution engine for the Irvin SDK.
//!
//! This crate provides the infrastructure for decomposing high-level goals into
//! directed acyclic graphs of atomic tasks, executing those tasks against a
//! workspace with full enterprise pipeline integration (LSP validation, Guardian
//! security checks, sandbox isolation, and automatic healing), and persisting
//! plan state across process restarts.
//!
//! The main entry points are:
//! - `Planner`: Generates plans from natural language goals using code graph
//!   context and optional LLM integration.
//! - `PlanExecutor`: Walks through a validated plan DAG and materializes each
//!   task, with support for recursive subplans, cancellation tokens, and
//!   automatic replanning on failure.
//! - `PlanStore`: Persists plans to SQLite with per-plan cancellation token
//!   registries for abort propagation.

/// Plan execution engine with real task execution, auto-healing, replanning,
/// and recursive subplan support.
pub mod executor;

/// Keyword extraction utilities shared across the planner and swarm subsystems.
pub mod keywords;

/// Persistence layer for plan state using centralized SQLite backend.
pub mod persistence;

/// Plan generation using code graph context, skills, LLM, and heuristic fallback.
pub mod planner;

/// Core data structures for the autonomous planning engine.
pub mod types;

pub use executor::PlanExecutor;
pub use persistence::PlanStore;
pub use planner::Planner;
pub use types::{Plan, PlanProgressEvent, PlanStatus, Task, TaskKind, TaskStatus};
