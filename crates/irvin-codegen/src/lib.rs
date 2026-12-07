//! Code generation, diff application and file writing primitives for Irvin.
//!
//! This crate sits between the higher level orchestration layers of the
//! workspace and the concrete file mutations that they eventually perform. It
//! owns three concerns. First, it parses and applies diffs, both in unified
//! format and in search and replace format, and it validates those diffs
//! against a live language server before they are committed to disk. Second,
//! it renders structured execution reports that describe what a single
//! operation did to the workspace, in a form that can be printed to a
//! terminal, written as Markdown or exchanged as JSON. Third, it exposes the
//! write pipeline that the engine, the MCP server and the Python FFI layer
//! invoke whenever a model or an agent needs to persist a change, including
//! the approval gate, the Guardian rule evaluation and the LSP diagnostics
//! summary that accompany every write.
//!
//! The crate is deliberately free of orchestration state. It does not own the
//! engine, it does not schedule background work and it does not decide when a
//! change should happen. It receives fully formed inputs, produces reports and
//! errors, and returns. That keeps the crate cheap to test, easy to reason
//! about and reusable from any consumer that already holds the subsystems it
//! needs to borrow.

/// Diff parsing, application and validation against language server diagnostics.
///
/// This module exposes the data types that represent parsed diffs, the
/// routines that apply a diff to an in-memory buffer and the `DiffValidator`
/// that simulates a change through a language server before the caller
/// commits it to the workspace.
pub mod diff;

/// Execution report types and their terminal, Markdown and JSON renderings.
///
/// This module carries the descriptive side of a code generation operation.
/// It defines `OperationKind`, `FileChangeSummary` and `ExecutionReport`, and
/// provides the formatting helpers that downstream consumers use to display
/// or persist the outcome of an attempt.
pub mod execution_report;

/// Prompt construction and context enrichment for code generation requests.
///
/// This module builds the prompts that are handed to the language model for
/// edits, fixes and refactors, assembling the surrounding code, the relevant
/// snippets and the structural context that the model needs to produce a
/// faithful response.
pub mod prompt;

/// Tool definitions and executors exposed to agents and external callers.
///
/// This module wraps the low level operations that agents and the MCP surface
/// invoke, including the input validation, the result envelope and the
/// execution boundary that keeps tool calls isolated from the orchestration
/// state.
pub mod tools;

/// End to end write pipeline for persisting changes into the workspace.
///
/// This module coordinates the approval gate, the Guardian rule evaluation,
/// the LSP diagnostics summary and the final file mutation. It is the entry
/// point that the engine, the MCP server and the Python FFI layer call when a
/// model or an agent produces a change that must reach disk.
pub mod write_pipeline;

pub use diff::{
    DiffApplier, DiffError, DiffHunk, DiffLine, DiffParser, DiffValidator, FileDiff, ParsedDiff,
};
pub use execution_report::{ExecutionReport, FileChangeSummary, OperationKind};
pub use prompt::{
    CodeSnippet, EditPromptContext, FixPromptContext, PromptBuilder, RefactorPromptContext,
    RefactorType,
};
pub use tools::{CodeTools, ToolExecutor, ToolResult};
pub use write_pipeline::{
    ApprovalMode, GuardianSummary, LspSummary, WritePipeline, WriteValidationReport,
};
