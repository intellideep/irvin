//! Python FFI entry point for Irvin SDK.
//!
//! This module declares all tool modules, shared types, and the `#[pymodule]`
//! registration function that PyO3 uses to build the Python extension module.
//! Every `#[pyclass]` and `#[pymethods]` implementation lives in its own file;
//! this file only wires them together and exposes them to Python via the
//! `irvin_core` module name.
//!
//! The module is conditionally compiled behind the `python` feature flag,
//! allowing the Rust SDK to be used without PyO3 dependencies when only
//! native Rust bindings are needed.

// Core infrastructure modules (errors, types, streams)
#[cfg(feature = "python")]
pub mod errors;
#[cfg(feature = "python")]
pub mod exceptions;
#[cfg(feature = "python")]
pub mod types;
#[cfg(feature = "python")]
pub mod streams;
#[cfg(feature = "python")]
pub mod loops_events;
#[cfg(feature = "python")]
pub mod validation;
#[cfg(feature = "python")]
pub mod stubs;

#[cfg(feature = "python")]
pub use stubs::gather_stubs;

// Tool modules (one per subsystem)
#[cfg(feature = "python")]
pub mod changelog_tools;
#[cfg(feature = "python")]
pub mod engram_tools;
#[cfg(feature = "python")]
pub mod git_tools;
#[cfg(feature = "python")]
pub mod github_tools;
#[cfg(feature = "python")]
pub mod graph_tools;
#[cfg(feature = "python")]
pub mod historian_tools;
#[cfg(feature = "python")]
pub mod license_tools;
#[cfg(feature = "python")]
pub mod live_agent;
#[cfg(feature = "python")]
pub mod lsp_tools;
#[cfg(feature = "python")]
pub mod mcp_tools;
#[cfg(feature = "python")]
pub mod memory_tools;
#[cfg(feature = "python")]
pub mod risk_tools;
#[cfg(feature = "python")]
pub mod sandbox_tools;
#[cfg(feature = "python")]
pub mod search_tools;
#[cfg(feature = "python")]
pub mod security_tools;
#[cfg(feature = "python")]
pub mod skill_tools;
#[cfg(feature = "python")]
pub mod stats_tools;
#[cfg(feature = "python")]
pub mod swarm_tools;
#[cfg(feature = "python")]
pub mod telemetry_tools;

#[cfg(feature = "circuit-breaker")]
pub mod circuit_breaker_tools;

// Re-exports for internal use within the FFI layer
#[cfg(feature = "python")]
pub use errors::{into_py_result, map_anyhow_error};

#[cfg(feature = "python")]
pub use exceptions::{
    IrvinBaseError, IrvinConfigError, IrvinFeatureDisabledError,
    IrvinGuardianError, IrvinInferenceError, IrvinInternalError,
    IrvinLicenseError, IrvinLlmError, IrvinLspError, IrvinMemoryError,
    IrvinModelError, IrvinNetworkError, IrvinNotInitializedError,
    IrvinProviderError, IrvinRateLimitError, IrvinSandboxError,
    IrvinSkillError, IrvinStorageError, IrvinStreamError,
    IrvinSwarmError, IrvinTimeoutError, IrvinValidationError,
};

#[cfg(feature = "python")]
pub use loops_events::{LoopEventDto, LoopReportDto};

#[cfg(feature = "python")]
pub use streams::AsyncJsonStream;

#[cfg(feature = "python")]
pub use types::{
    CodeLocation, DiagnosticInfo, FileOpResult, HealingResult,
    HistorianEntryPy, IrvinEnginePy, ParameterInfoPy, SandboxOutput,
    SearchChunkPy, SearchResultPy, SignatureInfoPy, SkillMatch,
    ToolSchema, ValidationResult,
};

#[cfg(feature = "python")]
pub use validation::{validate_diff, validate_write};

// Tool re-exports for external consumers
#[cfg(feature = "python")]
pub use changelog_tools::ChangelogTools;
#[cfg(feature = "python")]
pub use engram_tools::EngramTools;
#[cfg(feature = "python")]
pub use git_tools::GitTools;
#[cfg(feature = "python")]
pub use github_tools::GitHubTools;
#[cfg(feature = "python")]
pub use graph_tools::GraphTools;
#[cfg(feature = "python")]
pub use historian_tools::HistorianTools;
#[cfg(feature = "python")]
pub use license_tools::LicenseTools;
#[cfg(feature = "python")]
pub use live_agent::LiveAgentPy;
#[cfg(feature = "python")]
pub use lsp_tools::LspTools;
#[cfg(feature = "python")]
pub use mcp_tools::McpServerPy;
#[cfg(feature = "python")]
pub use memory_tools::MemoryTools;
#[cfg(feature = "python")]
pub use risk_tools::RiskTools;
#[cfg(feature = "python")]
pub use sandbox_tools::SandboxTools;
#[cfg(feature = "python")]
pub use search_tools::SearchTools;
#[cfg(feature = "python")]
pub use security_tools::SecurityTools;
#[cfg(feature = "python")]
pub use skill_tools::SkillTools;
#[cfg(feature = "python")]
pub use stats_tools::StatsTools;
#[cfg(feature = "python")]
pub use swarm_tools::SwarmTools;
#[cfg(feature = "python")]
pub use telemetry_tools::TelemetryTools;

#[cfg(feature = "python")]
use pyo3::prelude::*;

/// Register the Irvin Python extension module.
///
/// This function is called by PyO3 when the Python interpreter loads the
/// compiled extension via `import irvin.irvin_core`. It registers all custom
/// exceptions, tool classes, and shared types so they are accessible from
/// Python code as `irvin.IrvinEnginePy`, `irvin.GraphTools`, etc.
///
/// The registration order is:
/// 1. Custom exceptions (inherited from `IrvinBaseError`)
/// 2. Core engine wrapper (`IrvinEnginePy`)
/// 3. Tool classes (one per subsystem)
/// 4. Shared types (results, streams, DTOs)
#[cfg(feature = "python")]
#[pymodule]
pub fn irvin_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // Register custom exceptions (IrvinBaseError and all subclasses)
    exceptions::register_exceptions(m)?;

    // Core engine wrapper
    m.add_class::<IrvinEnginePy>()?;

    // Tool classes (one per subsystem, alphabetical order)
    m.add_class::<ChangelogTools>()?;
    m.add_class::<EngramTools>()?;
    m.add_class::<GitTools>()?;
    m.add_class::<GitHubTools>()?;
    m.add_class::<GraphTools>()?;
    m.add_class::<HistorianTools>()?;
    m.add_class::<LicenseTools>()?;
    m.add_class::<LiveAgentPy>()?;
    m.add_class::<LspTools>()?;
    m.add_class::<McpServerPy>()?;
    m.add_class::<MemoryTools>()?;
    m.add_class::<RiskTools>()?;
    m.add_class::<SandboxTools>()?;
    m.add_class::<SearchTools>()?;
    m.add_class::<SecurityTools>()?;
    m.add_class::<SkillTools>()?;
    m.add_class::<StatsTools>()?;
    m.add_class::<SwarmTools>()?;
    m.add_class::<TelemetryTools>()?;

    // Conditional tool classes
    #[cfg(feature = "circuit-breaker")]
    m.add_class::<circuit_breaker_tools::CircuitBreakerTools>()?;

    // Shared types (results, streams, DTOs)
    m.add_class::<FileOpResult>()?;
    m.add_class::<CodeLocation>()?;
    m.add_class::<DiagnosticInfo>()?;
    m.add_class::<ParameterInfoPy>()?;
    m.add_class::<SignatureInfoPy>()?;
    m.add_class::<SandboxOutput>()?;
    m.add_class::<HealingResult>()?;
    m.add_class::<SkillMatch>()?;
    m.add_class::<ValidationResult>()?;
    m.add_class::<ToolSchema>()?;
    m.add_class::<AsyncJsonStream>()?;
    m.add_class::<SearchChunkPy>()?;
    m.add_class::<SearchResultPy>()?;
    m.add_class::<HistorianEntryPy>()?;

    Ok(())
}
