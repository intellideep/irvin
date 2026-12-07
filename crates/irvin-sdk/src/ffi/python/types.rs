//! Shared data types for the Python FFI boundary.
//!
//! Defines the structs and enums that cross the FFI boundary between Rust and
//! Python. Each type is annotated with `#[pyclass]` and exposes its fields via
//! `#[pyo3(get)]` for direct Python attribute access. Conversion methods
//! (`from_*`) translate domain types from `irvin-search`, `irvin-historian`, and
//! `irvin-engine` into their Python-facing counterparts.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3_async_runtimes::tokio::future_into_py;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::sync::Arc;

use irvin_engine::agent_runtime::AgentRuntimeInput;
use irvin_historian::HistorianEntry;
use irvin_search::{SearchChunk, SearchResult};

use super::exceptions::{IrvinBaseError, IrvinConfigError, IrvinInternalError};
use super::live_agent::LiveAgentPy;

/// Result of a file write or edit operation.
///
/// Returned by `LspTools.write_file` and `LspTools.apply_diff` to report the
/// outcome of a file mutation including validation status and line counts.
#[gen_stub_pyclass]
#[pyclass]
#[derive(Clone)]
pub struct FileOpResult {
    /// Whether the write/edit operation was accepted by the pipeline.
    #[pyo3(get)]
    pub success: bool,
    /// Relative path of the file targeted by the operation.
    #[pyo3(get)]
    pub file_path: String,
    /// Human-readable outcome summary produced by the pipeline.
    #[pyo3(get)]
    pub message: String,
    /// Number of lines added by the operation.
    #[pyo3(get)]
    pub lines_added: usize,
    /// Number of lines removed by the operation.
    #[pyo3(get)]
    pub lines_removed: usize,
    /// LSP or Guardian diagnostics that prevented the operation from being applied.
    #[pyo3(get)]
    pub validation_errors: Vec<String>,
}

impl std::fmt::Debug for FileOpResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FileOpResult")
            .field("success", &self.success)
            .field("file_path", &self.file_path)
            .field("lines_added", &self.lines_added)
            .field("lines_removed", &self.lines_removed)
            .field("validation_errors_count", &self.validation_errors.len())
            .finish()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl FileOpResult {
    fn __repr__(&self) -> String {
        if self.success {
            format!(
                "FileOpResult(ok={}, +{}/-{})",
                self.file_path, self.lines_added, self.lines_removed
            )
        } else {
            format!(
                "FileOpResult(failed={}, errors={})",
                self.file_path,
                self.validation_errors.len()
            )
        }
    }
}

/// Location of a symbol definition or reference in the codebase.
///
/// Returned by `GraphTools.find_definition` and `GraphTools.find_references`
/// to identify where a symbol is defined or used, including the resolution
/// source (LSP, code graph, or hybrid search).
#[gen_stub_pyclass]
#[pyclass]
#[derive(Clone)]
pub struct CodeLocation {
    /// Workspace-relative path of the file that contains the location.
    #[pyo3(get)]
    pub file_path: String,
    /// Zero-based line number of the location.
    #[pyo3(get)]
    pub line: u32,
    /// Zero-based column offset within the line.
    #[pyo3(get)]
    pub column: u32,
    /// Name of the symbol resolved at this location, when available.
    #[pyo3(get)]
    pub symbol: Option<String>,
    /// Identifier of the resolver that produced this location.
    #[pyo3(get)]
    pub source: String,
}

impl std::fmt::Debug for CodeLocation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CodeLocation")
            .field("file_path", &self.file_path)
            .field("line", &self.line)
            .field("source", &self.source)
            .finish()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl CodeLocation {
    fn __repr__(&self) -> String {
        format!(
            "{}:{}:{} ({})",
            self.file_path, self.line, self.column, self.source
        )
    }
}

/// LSP diagnostic message from a language server.
///
/// Returned by `LspTools.get_diagnostics` to report errors, warnings, and
/// hints detected by the language server for a specific file.
#[gen_stub_pyclass]
#[pyclass]
#[derive(Clone)]
pub struct DiagnosticInfo {
    /// Zero-based line number where the diagnostic was reported.
    #[pyo3(get)]
    pub line: u32,
    /// Zero-based column offset of the diagnostic range.
    #[pyo3(get)]
    pub column: u32,
    /// Severity label as exposed to Python consumers.
    #[pyo3(get)]
    pub severity: String,
    /// Diagnostic message emitted by the language server.
    #[pyo3(get)]
    pub message: String,
    /// Diagnostic source identifier, when provided by the LSP.
    #[pyo3(get)]
    pub source: Option<String>,
    /// Diagnostic code emitted by the language server, when available.
    #[pyo3(get)]
    pub code: Option<String>,
}

impl std::fmt::Debug for DiagnosticInfo {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let msg_preview: String = self.message.chars().take(50).collect();
        f.debug_struct("DiagnosticInfo")
            .field("severity", &self.severity)
            .field("line", &self.line)
            .field("message", &msg_preview)
            .finish()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl DiagnosticInfo {
    fn __repr__(&self) -> String {
        format!(
            "[{}] {}:{}: {}",
            self.severity,
            self.line + 1,
            self.column + 1,
            self.message
        )
    }
}

/// Parameter information for signature help.
///
/// Part of `SignatureInfoPy`, describing a single parameter of a function or
/// method including its label and optional documentation.
#[gen_stub_pyclass]
#[pyclass]
#[derive(Clone)]
pub struct ParameterInfoPy {
    /// Human-readable label of the parameter as reported by the language server.
    #[pyo3(get)]
    pub label: String,
    /// Optional documentation string associated with the parameter.
    #[pyo3(get)]
    pub documentation: Option<String>,
}

impl std::fmt::Debug for ParameterInfoPy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParameterInfoPy")
            .field("label", &self.label)
            .finish()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl ParameterInfoPy {
    fn __repr__(&self) -> String {
        format!("ParameterInfoPy({})", self.label)
    }
}

/// Signature information for a function or method.
///
/// Returned by `LspTools.get_signature_help` to provide parameter hints and
/// documentation for the symbol at the cursor position.
#[gen_stub_pyclass]
#[pyclass]
#[derive(Clone)]
pub struct SignatureInfoPy {
    /// Full label of the signature as reported by the language server.
    #[pyo3(get)]
    pub label: String,
    /// Optional documentation string associated with the signature.
    #[pyo3(get)]
    pub documentation: Option<String>,
    /// Ordered list of parameters that compose the signature.
    #[pyo3(get)]
    pub parameters: Vec<ParameterInfoPy>,
    /// Index of the currently active parameter, when provided by the LSP.
    #[pyo3(get)]
    pub active_parameter: Option<usize>,
}

impl std::fmt::Debug for SignatureInfoPy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SignatureInfoPy")
            .field("label", &self.label)
            .field("parameters_count", &self.parameters.len())
            .finish()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl SignatureInfoPy {
    fn __repr__(&self) -> String {
        format!(
            "SignatureInfoPy({}, {} params)",
            self.label,
            self.parameters.len()
        )
    }
}

/// Output of a sandboxed command execution.
///
/// Returned by `SandboxTools.execute` and `SandboxTools.run_shell` to report
/// the result of running a command in the isolated sandbox environment.
#[gen_stub_pyclass]
#[pyclass]
#[derive(Clone)]
pub struct SandboxOutput {
    /// Exit code returned by the sandboxed process.
    #[pyo3(get)]
    pub exit_code: i32,
    /// Captured standard output of the process.
    #[pyo3(get)]
    pub stdout: String,
    /// Captured standard error of the process.
    #[pyo3(get)]
    pub stderr: String,
    /// Wall-clock duration of the execution in milliseconds.
    #[pyo3(get)]
    pub duration_ms: u64,
    /// Whether the execution exceeded its configured timeout.
    #[pyo3(get)]
    pub timed_out: bool,
    /// Whether the process was terminated by the seccomp filter.
    #[pyo3(get)]
    pub seccomp_killed: bool,
}

impl std::fmt::Debug for SandboxOutput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SandboxOutput")
            .field("exit_code", &self.exit_code)
            .field("duration_ms", &self.duration_ms)
            .field("timed_out", &self.timed_out)
            .finish()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl SandboxOutput {
    #[getter]
    fn success(&self) -> bool {
        self.exit_code == 0 && !self.timed_out && !self.seccomp_killed
    }

    fn __repr__(&self) -> String {
        if self.success() {
            format!("SandboxOutput(ok, {}ms)", self.duration_ms)
        } else if self.seccomp_killed {
            format!("SandboxOutput(seccomp_killed, {}ms)", self.duration_ms)
        } else if self.timed_out {
            format!("SandboxOutput(timeout, {}ms)", self.duration_ms)
        } else {
            format!("SandboxOutput(exit={}, {}ms)", self.exit_code, self.duration_ms)
        }
    }
}

/// Result of a healer auto-fix attempt.
///
/// Returned by `LiveAgentPy.heal` to report whether the healer successfully
/// resolved a compilation or test error, including the number of attempts
/// and the final diff applied.
#[gen_stub_pyclass]
#[pyclass]
#[derive(Clone)]
pub struct HealingResult {
    /// Whether the healer loop resolved the reported issue.
    #[pyo3(get)]
    pub resolved: bool,
    /// Number of healing attempts performed before reaching a terminal state.
    #[pyo3(get)]
    pub attempts_made: usize,
    /// Unified diff of the final successful patch, when available.
    #[pyo3(get)]
    pub final_diff: Option<String>,
    /// Human-readable summary of the healing outcome.
    #[pyo3(get)]
    pub summary: String,
    /// Total wall-clock duration of the healing loop in milliseconds.
    #[pyo3(get)]
    pub total_duration_ms: u64,
}

impl std::fmt::Debug for HealingResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HealingResult")
            .field("resolved", &self.resolved)
            .field("attempts_made", &self.attempts_made)
            .field("total_duration_ms", &self.total_duration_ms)
            .finish()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl HealingResult {
    fn __repr__(&self) -> String {
        format!(
            "HealingResult(resolved={}, attempts={})",
            self.resolved, self.attempts_made
        )
    }
}

/// Match from a skill recall query.
///
/// Returned by `SkillTools.recall` to report a learned skill macro that is
/// semantically similar to the query, including its relevance score.
#[gen_stub_pyclass]
#[pyclass]
#[derive(Clone)]
pub struct SkillMatch {
    /// Stable identifier of the synthesized skill.
    #[pyo3(get)]
    pub skill_id: String,
    /// Reusable macro or pattern text associated with the skill.
    #[pyo3(get)]
    pub content: String,
    /// Cosine similarity score against the original query.
    #[pyo3(get)]
    pub relevance: f32,
    /// Origin of the skill record inside the synthesizer.
    #[pyo3(get)]
    pub source: String,
}

impl std::fmt::Debug for SkillMatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SkillMatch")
            .field("skill_id", &self.skill_id)
            .field("relevance", &self.relevance)
            .finish()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl SkillMatch {
    fn __repr__(&self) -> String {
        format!("SkillMatch({}, {:.2})", self.skill_id, self.relevance)
    }
}

/// Result of a validation pipeline run.
///
/// Returned by validation functions to report whether a diff or write is safe
/// to apply, including LSP diagnostics and Guardian violations.
#[gen_stub_pyclass]
#[pyclass]
#[derive(Clone)]
pub struct ValidationResult {
    /// Whether the proposed change passed both LSP and Guardian validation.
    #[pyo3(get)]
    pub is_safe: bool,
    /// New LSP errors introduced by the proposed change.
    #[pyo3(get)]
    pub new_errors: Vec<DiagnosticInfo>,
    /// New LSP warnings introduced by the proposed change.
    #[pyo3(get)]
    pub new_warnings: Vec<DiagnosticInfo>,
    /// Guardian policy violations detected on the proposed change.
    #[pyo3(get)]
    pub guardian_violations: Vec<String>,
    /// Optional fix suggestion produced by the validation pipeline.
    #[pyo3(get)]
    pub suggested_fix: Option<String>,
}

impl std::fmt::Debug for ValidationResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ValidationResult")
            .field("is_safe", &self.is_safe)
            .field("new_errors_count", &self.new_errors.len())
            .field("guardian_violations_count", &self.guardian_violations.len())
            .finish()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl ValidationResult {
    fn __repr__(&self) -> String {
        if self.is_safe {
            "ValidationResult(safe)".to_string()
        } else {
            format!(
                "ValidationResult(unsafe, {} errors, {} violations)",
                self.new_errors.len(),
                self.guardian_violations.len()
            )
        }
    }
}

/// Tool definition schema for LLM function calling.
///
/// Describes a tool that can be invoked by an LLM, including its name,
/// description, and JSON Schema for parameters.
#[gen_stub_pyclass]
#[pyclass]
#[derive(Clone)]
pub struct ToolSchema {
    /// Identifier of the tool as exposed through MCP.
    #[pyo3(get)]
    pub name: String,
    /// Human-readable description of what the tool does.
    #[pyo3(get)]
    pub description: String,
    /// JSON-encoded parameter schema accepted by the tool.
    #[pyo3(get)]
    pub parameters: String,
}

impl std::fmt::Debug for ToolSchema {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolSchema")
            .field("name", &self.name)
            .field("description_len", &self.description.len())
            .finish()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl ToolSchema {
    fn to_json(&self) -> String {
        format!(
            r#"{{"name":"{}","description":"{}","parameters":{}}}"#,
            self.name, self.description, self.parameters
        )
    }

    fn __repr__(&self) -> String {
        format!("ToolSchema({})", self.name)
    }
}

/// Python wrapper for `IrvinEngine`.
///
/// Provides access to all subsystem tools (graph, LSP, memory, search, etc.)
/// and manages the engine lifecycle including initialization, shutdown, and
/// async context manager support.
#[gen_stub_pyclass]
#[pyclass]
#[derive(Clone)]
pub struct IrvinEnginePy {
    engine: Arc<irvin_engine::IrvinEngine>,
}

impl std::fmt::Debug for IrvinEnginePy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IrvinEnginePy")
            .field("status", &self.engine.status().as_str())
            .finish()
    }
}

impl IrvinEnginePy {
    /// Wraps an already-initialized engine behind a Python-facing handle.
    pub fn from_engine(engine: Arc<irvin_engine::IrvinEngine>) -> Self {
        Self { engine }
    }

    /// Returns a shared reference to the underlying engine.
    pub fn engine(&self) -> Arc<irvin_engine::IrvinEngine> {
        Arc::clone(&self.engine)
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl IrvinEnginePy {
    /// Create and initialize an `IrvinEngine` from a JSON session config.
    ///
    /// Args:
    ///     session_json: JSON string containing the `EngineConfig` fields.
    ///
    /// Returns:
    ///     An initialized `IrvinEnginePy` instance.
    ///
    /// Raises:
    ///     IrvinConfigError: If the JSON is invalid or required fields are missing.
    ///     IrvinBaseError: If engine initialization fails.
    #[staticmethod]
    fn create<'py>(py: Python<'py>, session_json: String) -> PyResult<Bound<'py, PyAny>> {
        future_into_py(py, async move {
            let engine_config: irvin_engine::EngineConfig =
                serde_json::from_str(&session_json).map_err(|e| {
                    IrvinConfigError::new_err(format!("Invalid session config JSON: {e}"))
                })?;

            let runtime = irvin_config::RuntimeConfig::from_env();

            let engine = irvin_engine::IrvinEngine::new(engine_config, runtime)
                .map_err(crate::ffi::python::errors::map_engine_error)?;

            engine
                .initialize()
                .await
                .map_err(crate::ffi::python::errors::map_engine_error)?;

            Ok(IrvinEnginePy { engine })
        })
    }

    /// Gracefully shut down the engine and release all resources.
    ///
    /// Stops background tasks, closes LSP servers, and flushes telemetry.
    /// Safe to call multiple times.
    fn shutdown<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        future_into_py(py, async move {
            engine
                .shutdown()
                .await
                .map_err(crate::ffi::python::errors::map_engine_error)?;
            Ok(())
        })
    }

    #[getter]
    fn graph(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<super::graph_tools::GraphTools>> {
        Py::new(py, super::graph_tools::GraphTools::from_engine(Arc::clone(&slf.engine)))
    }

    #[getter]
    fn lsp(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<super::lsp_tools::LspTools>> {
        Py::new(py, super::lsp_tools::LspTools::from_engine(Arc::clone(&slf.engine)))
    }

    #[getter]
    fn sandbox(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<super::sandbox_tools::SandboxTools>> {
        Py::new(py, super::sandbox_tools::SandboxTools::from_engine(Arc::clone(&slf.engine)))
    }

    #[getter]
    fn skills(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<super::skill_tools::SkillTools>> {
        Py::new(py, super::skill_tools::SkillTools::from_engine(Arc::clone(&slf.engine)))
    }

    #[getter]
    fn memory(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<super::memory_tools::MemoryTools>> {
        Py::new(py, super::memory_tools::MemoryTools::from_engine(Arc::clone(&slf.engine)))
    }

    #[getter]
    fn swarm(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<super::swarm_tools::SwarmTools>> {
        Py::new(py, super::swarm_tools::SwarmTools::new(Arc::clone(&slf.engine)))
    }

    #[getter]
    fn search(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<super::search_tools::SearchTools>> {
        Py::new(py, super::search_tools::SearchTools::from_engine(Arc::clone(&slf.engine)))
    }

    #[getter]
    fn historian(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<super::historian_tools::HistorianTools>> {
        Py::new(py, super::historian_tools::HistorianTools::from_engine(Arc::clone(&slf.engine)))
    }

    #[getter]
    fn engram(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<super::engram_tools::EngramTools>> {
        Py::new(py, super::engram_tools::EngramTools::from_engine(Arc::clone(&slf.engine)))
    }

    #[getter]
    fn changelog(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<super::changelog_tools::ChangelogTools>> {
        Py::new(py, super::changelog_tools::ChangelogTools::from_engine(Arc::clone(&slf.engine)))
    }

    #[getter]
    fn telemetry(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<super::telemetry_tools::TelemetryTools>> {
        Py::new(py, super::telemetry_tools::TelemetryTools::from_engine(Arc::clone(&slf.engine)))
    }

    #[getter]
    fn risk(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<super::risk_tools::RiskTools>> {
        Py::new(py, super::risk_tools::RiskTools::from_engine(Arc::clone(&slf.engine)))
    }

    #[getter]
    fn git(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<super::git_tools::GitTools>> {
        Py::new(py, super::git_tools::GitTools::from_engine(Arc::clone(&slf.engine)))
    }

    #[getter]
    fn stats(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<super::stats_tools::StatsTools>> {
        Py::new(py, super::stats_tools::StatsTools::from_engine(Arc::clone(&slf.engine)))
    }

    #[getter]
    fn security(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<super::security_tools::SecurityTools>> {
        Py::new(py, super::security_tools::SecurityTools::from_engine(Arc::clone(&slf.engine)))
    }

    /// Access license tools.
    #[getter]
    fn license(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<super::license_tools::LicenseTools>> {
        Py::new(py, super::license_tools::LicenseTools::new(Arc::clone(&slf.engine)))
    }

    /// Access MCP server.
    #[getter]
    fn mcp(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<Py<super::mcp_tools::McpServerPy>> {
        let server = super::mcp_tools::McpServerPy::from_engine(Arc::clone(&slf.engine))?;
        Py::new(py, server)
    }

    /// Access GitHub tools for PR management and authentication.
    #[getter]
    fn github(&self, py: Python<'_>) -> PyResult<Py<super::github_tools::GitHubTools>> {
        Py::new(py, super::github_tools::GitHubTools::new())
    }

    /// Access circuit breaker tools for resilience monitoring.
    #[cfg(feature = "circuit-breaker")]
    #[getter]
    fn circuit_breakers(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
    ) -> PyResult<Py<super::circuit_breaker_tools::CircuitBreakerTools>> {
        Py::new(
            py,
            super::circuit_breaker_tools::CircuitBreakerTools::from_engine(Arc::clone(&slf.engine)),
        )
    }

    /// Effective sandbox subsystem config as JSON.
    #[getter]
    fn sandbox_subsystem_json(&self) -> PyResult<String> {
        let effective = self.engine.config().effective_subsystems();
        serde_json::to_string(&effective.sandbox).map_err(|e| {
            IrvinInternalError::new_err(format!(
                "Failed to serialize sandbox subsystem: {}",
                e
            ))
        })
    }

    /// Whether sandbox isolation is disabled.
    #[getter]
    fn sandbox_disabled(&self) -> bool {
        self.engine.config().effective_sandbox_disabled()
    }

    fn __repr__(&self) -> String {
        format!("IrvinEnginePy(status={})", self.engine.status().as_str())
    }

    /// Update the subsystems configuration.
    ///
    /// Args:
    ///     config_json: JSON string with the new `SubsystemsConfig`.
    ///
    /// Returns:
    ///     The effective configuration after the update.
    ///
    /// Raises:
    ///     IrvinConfigError: If the JSON is invalid.
    fn set_subsystems_config(&self, config_json: String) -> PyResult<String> {
        let config: irvin_config::SubsystemsConfig =
            serde_json::from_str(&config_json).map_err(|e| {
                IrvinConfigError::new_err(format!("Invalid subsystems config JSON: {}", e))
            })?;
        self.engine
            .set_subsystems_config(config)
            .map_err(crate::ffi::python::errors::map_engine_error)?;
        let effective = self.engine.subsystems_config();
        serde_json::to_string(effective.as_ref()).map_err(|e| {
            IrvinInternalError::new_err(format!(
                "Failed to serialize subsystems config: {}",
                e
            ))
        })
    }

    /// Get the current effective subsystems configuration.
    fn get_subsystems_config(&self) -> PyResult<String> {
        let effective = self.engine.subsystems_config();
        serde_json::to_string(effective.as_ref()).map_err(|e| {
            IrvinInternalError::new_err(format!(
                "Failed to serialize subsystems config: {}",
                e
            ))
        })
    }

    /// Materialize an agent from a JSON spec and return a `LiveAgentPy`.
    ///
    /// Args:
    ///     spec_json: JSON string containing the `AgentRuntimeInput` fields.
    ///
    /// Returns:
    ///     A `LiveAgentPy` instance ready for `run`, `heal`, and memory operations.
    ///
    /// Raises:
    ///     IrvinConfigError: If the JSON is invalid.
    ///     IrvinBaseError: If provider construction fails.
    fn materialize_agent<'py>(
        &self,
        py: Python<'py>,
        spec_json: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        future_into_py(py, async move {
            let input: AgentRuntimeInput = serde_json::from_str(&spec_json).map_err(|e| {
                IrvinConfigError::new_err(format!("Invalid agent spec JSON: {}", e))
            })?;
            let agent = input
                .resolve()
                .await
                .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;

            let base_provider = engine
                .build_scoped_provider(&agent)
                .await
                .map_err(|e| {
                    IrvinBaseError::new_err(format!(
                        "Failed to build provider for agent '{}': {}",
                        agent.id, e
                    ))
                })?;

            let effective: Arc<dyn irvin_providers::traits::LLMProvider> = if agent.ssm_recurrent {
                match engine.scoped_agent_state(
                    &agent.id,
                    agent.share_skills,
                    agent.share_memory,
                    agent.share_engrams,
                ) {
                    Ok(state) => {
                        if state.compression_pipeline.is_some() {
                            Arc::new(irvin_swarm::ssm_provider::SsmAwareProvider::new(
                                base_provider,
                                state,
                            )) as Arc<dyn irvin_providers::traits::LLMProvider>
                        } else {
                            base_provider
                        }
                    }
                    Err(e) => {
                        tracing::warn!(
                            agent = %agent.id,
                            error = %e,
                            "SSM agent state unavailable, falling back to non-recurrent provider"
                        );
                        base_provider
                    }
                }
            } else {
                base_provider
            };

            let accounting = Arc::new(irvin_providers::token_accounting::AccountingProvider::new(
                effective,
            ));

            Python::with_gil(|py_inner| {
                let live = LiveAgentPy::new(Arc::clone(&engine), agent, accounting);
                Bound::new(py_inner, live).map(|b| b.into_any().unbind())
            })
        })
    }

    /// Async context manager entry point.
    fn __aenter__<'py>(slf: PyRef<'py, Self>, _py: Python<'py>) -> PyResult<PyRef<'py, Self>> {
        Ok(slf)
    }

    /// Async context manager exit point that shuts down the engine.
    fn __aexit__<'py>(
        &self,
        py: Python<'py>,
        _exc_type: &Bound<'py, PyAny>,
        _exc_val: &Bound<'py, PyAny>,
        _exc_tb: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        future_into_py(py, async move {
            engine
                .shutdown()
                .await
                .map_err(crate::ffi::python::errors::map_engine_error)?;
            Ok(())
        })
    }

    /// Get session metrics as a dictionary.
    ///
    /// Returns:
    ///     A dictionary with keys "runs", "llm_calls", "input_tokens",
    ///     "output_tokens", "cost_usd", and "budget_usd".
    fn session_metrics(&self, py: Python<'_>) -> PyResult<PyObject> {
        let snapshot = self.engine.session_metrics().snapshot();
        let budget = self.engine.session_budget_usd();

        let dict = PyDict::new(py);
        dict.set_item("runs", snapshot.runs)?;
        dict.set_item("llm_calls", snapshot.llm_calls)?;
        dict.set_item("input_tokens", snapshot.input_tokens)?;
        dict.set_item("output_tokens", snapshot.output_tokens)?;
        dict.set_item("cost_usd", snapshot.cost_usd)?;
        dict.set_item("budget_usd", budget)?;
        Ok(dict.into_any().unbind())
    }

    /// Compress a list of messages using the context compression pipeline.
    ///
    /// Args:
    ///     messages: List of (role, content, block_type) tuples.
    ///     session_id: Optional session ID for A/B testing. Defaults to a new UUID.
    ///
    /// Returns:
    ///     A dictionary with compression metrics and the compressed messages.
    ///
    /// Raises:
    ///     IrvinBaseError: If the compression pipeline is not initialized.
    #[pyo3(signature = (messages, session_id=None))]
    fn compress<'py>(
        &self,
        py: Python<'py>,
        messages: Vec<(String, String, String)>,
        session_id: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let _sid = session_id.unwrap_or_else(|| uuid::Uuid::new_v4().to_string());

        future_into_py(py, async move {
            let pipeline = engine.compression_pipeline().ok_or_else(|| {
                IrvinBaseError::new_err("Compression pipeline not initialized.")
            })?;

            let mut blocks: Vec<irvin_core::MessageBlock> = Vec::with_capacity(messages.len());
            let mut original_tokens: usize = 0;

            for (role, content, bt) in messages {
                let block_type = match bt.to_lowercase().as_str() {
                    "system" => irvin_core::BlockType::System,
                    "assistant" => irvin_core::BlockType::Assistant,
                    "tool_call" => irvin_core::BlockType::ToolCall,
                    "tool_output" => irvin_core::BlockType::ToolOutput,
                    "error" => irvin_core::BlockType::Error,
                    "constraint" => irvin_core::BlockType::Constraint,
                    _ => irvin_core::BlockType::User,
                };
                let block = irvin_core::MessageBlock::new(role, content, block_type);
                original_tokens += block.token_count;
                blocks.push(block);
            }

            let result = pipeline
                .compress(&blocks, None)
                .await
                .map_err(|e| IrvinBaseError::new_err(format!("Compression failed: {}", e)))?;

            let compressed_tokens = result.context.total_tokens();

            Python::with_gil(|py| {
                let dict = PyDict::new(py);
                dict.set_item("compression_ratio", result.context.compression_ratio)?;
                dict.set_item("tokens_saved", result.context.tokens_saved)?;
                dict.set_item("integrity_score", result.context.integrity_score)?;
                dict.set_item("original_tokens", original_tokens)?;
                dict.set_item("compressed_tokens", compressed_tokens)?;
                dict.set_item(
                    "policy_variant",
                    result.policy_variant.as_deref().unwrap_or("default"),
                )?;
                dict.set_item("graph_nodes_injected", result.graph_nodes_injected)?;
                dict.set_item("speculative_used", result.speculative_used)?;

                let messages_list = PyList::empty(py);
                for m in &result.context.messages {
                    let tuple = (m.role.clone(), m.content.clone());
                    messages_list.append(tuple)?;
                }
                dict.set_item("messages", messages_list)?;

                Ok(dict.into_any().unbind())
            })
        })
    }

    /// Get the current operational health status of the engine.
    ///
    /// Returns:
    ///     A dictionary with keys "status", "is_operational", and "lsp_available".
    fn health_check<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        future_into_py(py, async move {
            let status = engine.status();
            Python::with_gil(|py| {
                let dict = PyDict::new(py);
                dict.set_item("status", status.as_str())?;
                dict.set_item("is_operational", status.is_operational())?;
                dict.set_item("lsp_available", engine.lsp_available())?;
                Ok(dict.into_any().unbind())
            })
        })
    }

    /// List all active Guardian rules.
    fn list_guardian_rules<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        future_into_py(py, async move {
            engine
                .list_guardian_rules()
                .await
                .map_err(crate::ffi::python::errors::map_engine_error)
        })
    }

    /// Add a new Guardian rule from JSON.
    fn add_guardian_rule<'py>(
        &self,
        py: Python<'py>,
        rule_json: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        future_into_py(py, async move {
            engine
                .add_guardian_rule(&rule_json)
                .await
                .map_err(crate::ffi::python::errors::map_engine_error)
        })
    }

    /// Reload Guardian rules from YAML file.
    fn reload_guardian_rules<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        future_into_py(py, async move {
            engine
                .reload_guardian_rules()
                .await
                .map_err(crate::ffi::python::errors::map_engine_error)
        })
    }

    /// Validate Diff
    fn validate_diff<'py>(
        &self,
        py: Python<'py>,
        diff_text: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        crate::ffi::python::validation::validate_diff_for_engine(
            py,
            &self.engine,
            diff_text,
        )
    }

    /// Validate writer
    fn validate_write<'py>(
        &self,
        py: Python<'py>,
        file_path: String,
        content: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        crate::ffi::python::validation::validate_write_for_engine(
            py,
            &self.engine,
            file_path,
            content,
        )
    }
}

/// Search chunk from hybrid search.
///
/// Represents a single code chunk (function, class, or file section) returned
/// by `SearchTools.hybrid_search`, including its content, location, and type.
#[gen_stub_pyclass]
#[pyclass]
#[derive(Clone, serde::Serialize)]
pub struct SearchChunkPy {
    /// Raw textual content of the indexed chunk.
    #[pyo3(get)]
    pub content: String,
    /// Workspace-relative path of the file that owns the chunk.
    #[pyo3(get)]
    pub file_path: String,
    /// One-based line where the chunk starts inside its source file.
    #[pyo3(get)]
    pub start_line: u32,
    /// One-based line where the chunk ends inside its source file.
    #[pyo3(get)]
    pub end_line: u32,
    /// Optional symbol name associated with the chunk.
    #[pyo3(get)]
    pub symbol: Option<String>,
    /// Entity type label emitted by the code graph indexer.
    #[pyo3(get)]
    pub chunk_type: String,
}

impl std::fmt::Debug for SearchChunkPy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SearchChunkPy")
            .field("file_path", &self.file_path)
            .field("start_line", &self.start_line)
            .finish()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl SearchChunkPy {
    fn __repr__(&self) -> String {
        format!("{}:{}-{}", self.file_path, self.start_line, self.end_line)
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(self).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("JSON serialization failed: {}", e))
        })
    }
}

impl SearchChunkPy {
    /// Builds a Python-facing chunk from an internal search chunk.
    pub fn from_search_chunk(chunk: &SearchChunk) -> Self {
        Self {
            content: chunk.content.clone(),
            file_path: chunk.file_path.clone(),
            start_line: chunk.line_start as u32,
            end_line: chunk.line_end as u32,
            symbol: Some(chunk.name.clone()),
            chunk_type: chunk.entity_type.to_string(),
        }
    }
}

/// Result from a hybrid search query.
///
/// Combines a `SearchChunkPy` with relevance scores from BM25, vector
/// similarity, and the fused ranking used by `SearchTools.hybrid_search`.
#[gen_stub_pyclass]
#[pyclass]
#[derive(Clone, serde::Serialize)]
pub struct SearchResultPy {
    /// Chunk payload returned by the hybrid search engine.
    #[pyo3(get)]
    pub chunk: SearchChunkPy,
    /// Final fused score combining BM25 and vector similarity.
    #[pyo3(get)]
    pub score: f32,
    /// Raw BM25 component of the fused score.
    #[pyo3(get)]
    pub bm25_score: f32,
    /// Raw vector similarity component of the fused score.
    #[pyo3(get)]
    pub vector_score: f32,
    /// Pre-rendered context string suitable for LLM prompts.
    #[pyo3(get)]
    pub formatted_context: String,
}

impl std::fmt::Debug for SearchResultPy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SearchResultPy")
            .field("score", &self.score)
            .field("file_path", &self.chunk.file_path)
            .finish()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl SearchResultPy {
    fn __repr__(&self) -> String {
        format!(
            "SearchResult(score={:.4}, file={})",
            self.score, self.chunk.file_path
        )
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(self).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("JSON serialization failed: {}", e))
        })
    }
}

impl SearchResultPy {
    /// Builds a Python-facing search result from an internal search result.
    pub fn from_search_result(result: &SearchResult) -> Self {
        Self {
            chunk: SearchChunkPy::from_search_chunk(&result.chunk),
            score: result.score,
            bm25_score: result.bm25_score,
            vector_score: result.vector_score,
            formatted_context: result.formatted_context.clone(),
        }
    }
}

/// Entry from historian timeline query.
///
/// Represents a single commit from the Git history indexed by
/// `HistorianTools.query_narrative`, including metadata, affected files and
/// symbols, and the extracted reasoning.
#[gen_stub_pyclass]
#[pyclass]
#[derive(Clone, serde::Serialize)]
pub struct HistorianEntryPy {
    /// Short commit hash associated with the historian entry.
    #[pyo3(get)]
    pub commit_hash: String,
    /// Unix timestamp of the commit in seconds.
    #[pyo3(get)]
    pub timestamp: i64,
    /// Author name recorded on the commit.
    #[pyo3(get)]
    pub author: String,
    /// First line of the commit message.
    #[pyo3(get)]
    pub message: String,
    /// Symbols referenced or modified by the commit.
    #[pyo3(get)]
    pub symbols_changed: Vec<String>,
    /// Files touched by the commit.
    #[pyo3(get)]
    pub files_changed: Vec<String>,
    /// Generated narrative explaining the historical change.
    #[pyo3(get)]
    pub narrative: String,
}

impl std::fmt::Debug for HistorianEntryPy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HistorianEntryPy")
            .field("commit_hash", &self.commit_hash)
            .field("author", &self.author)
            .finish()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl HistorianEntryPy {
    fn __repr__(&self) -> String {
        let hash_preview: String = self.commit_hash.chars().take(8).collect();
        format!("HistorianEntry(commit={}, author={})", hash_preview, self.author)
    }

    fn to_json(&self) -> PyResult<String> {
        serde_json::to_string(self).map_err(|e| {
            pyo3::exceptions::PyValueError::new_err(format!("JSON serialization failed: {}", e))
        })
    }
}

impl HistorianEntryPy {
    /// Builds a Python-facing historian entry from an internal entry.
    pub fn from_historian_entry(entry: &HistorianEntry) -> Self {
        Self {
            commit_hash: entry.commit_hash.clone(),
            timestamp: entry.timestamp as i64,
            author: entry.author.clone(),
            message: entry.commit_message.clone(),
            symbols_changed: entry.affected_symbols.clone(),
            files_changed: entry.affected_files.clone(),
            narrative: entry.reasoning.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_file_op_result_repr_success() {
        let result = FileOpResult {
            success: true,
            file_path: "src/main.rs".to_string(),
            message: "Applied".to_string(),
            lines_added: 10,
            lines_removed: 5,
            validation_errors: vec![],
        };
        let repr = result.__repr__();
        assert!(repr.contains("ok=src/main.rs"));
        assert!(repr.contains("+10/-5"));
    }

    #[test]
    fn test_file_op_result_repr_failure() {
        let result = FileOpResult {
            success: false,
            file_path: "src/lib.rs".to_string(),
            message: "Validation failed".to_string(),
            lines_added: 0,
            lines_removed: 0,
            validation_errors: vec!["LSP error".to_string(), "Guardian violation".to_string()],
        };
        let repr = result.__repr__();
        assert!(repr.contains("failed=src/lib.rs"));
        assert!(repr.contains("errors=2"));
    }

    #[test]
    fn test_code_location_repr() {
        let loc = CodeLocation {
            file_path: "src/auth.rs".to_string(),
            line: 42,
            column: 10,
            symbol: Some("authenticate".to_string()),
            source: "lsp".to_string(),
        };
        let repr = loc.__repr__();
        assert_eq!(repr, "src/auth.rs:42:10 (lsp)");
    }

    #[test]
    fn test_diagnostic_info_repr() {
        let diag = DiagnosticInfo {
            line: 10,
            column: 5,
            severity: "error".to_string(),
            message: "undefined variable".to_string(),
            source: Some("rustc".to_string()),
            code: Some("E0425".to_string()),
        };
        let repr = diag.__repr__();
        assert!(repr.contains("[error]"));
        assert!(repr.contains("11:6"));
        assert!(repr.contains("undefined variable"));
    }

    #[test]
    fn test_parameter_info_py_repr() {
        let param = ParameterInfoPy {
            label: "x: i32".to_string(),
            documentation: Some("The x coordinate".to_string()),
        };
        assert_eq!(param.__repr__(), "ParameterInfoPy(x: i32)");
    }

    #[test]
    fn test_signature_info_py_repr() {
        let sig = SignatureInfoPy {
            label: "fn add(x: i32, y: i32) -> i32".to_string(),
            documentation: None,
            parameters: vec![
                ParameterInfoPy {
                    label: "x: i32".to_string(),
                    documentation: None,
                },
                ParameterInfoPy {
                    label: "y: i32".to_string(),
                    documentation: None,
                },
            ],
            active_parameter: Some(0),
        };
        let repr = sig.__repr__();
        assert!(repr.contains("fn add"));
        assert!(repr.contains("2 params"));
    }

    #[test]
    fn test_sandbox_output_success() {
        let output = SandboxOutput {
            exit_code: 0,
            stdout: "test passed".to_string(),
            stderr: String::new(),
            duration_ms: 150,
            timed_out: false,
            seccomp_killed: false,
        };
        assert!(output.success());
        let repr = output.__repr__();
        assert!(repr.contains("ok"));
        assert!(repr.contains("150ms"));
    }

    #[test]
    fn test_sandbox_output_timeout() {
        let output = SandboxOutput {
            exit_code: -1,
            stdout: String::new(),
            stderr: "timeout".to_string(),
            duration_ms: 30000,
            timed_out: true,
            seccomp_killed: false,
        };
        assert!(!output.success());
        let repr = output.__repr__();
        assert!(repr.contains("timeout"));
    }

    #[test]
    fn test_sandbox_output_seccomp_killed() {
        let output = SandboxOutput {
            exit_code: 137,
            stdout: String::new(),
            stderr: "killed".to_string(),
            duration_ms: 50,
            timed_out: false,
            seccomp_killed: true,
        };
        assert!(!output.success());
        let repr = output.__repr__();
        assert!(repr.contains("seccomp_killed"));
    }

    #[test]
    fn test_healing_result_repr() {
        let result = HealingResult {
            resolved: true,
            attempts_made: 3,
            final_diff: Some("diff".to_string()),
            summary: "Fixed".to_string(),
            total_duration_ms: 5000,
        };
        let repr = result.__repr__();
        assert!(repr.contains("resolved=true"));
        assert!(repr.contains("attempts=3"));
    }

    #[test]
    fn test_skill_match_repr() {
        let m = SkillMatch {
            skill_id: "skill_abc123".to_string(),
            content: "LEARNED MACRO".to_string(),
            relevance: 0.92,
            source: "synthesized".to_string(),
        };
        let repr = m.__repr__();
        assert!(repr.contains("skill_abc123"));
        assert!(repr.contains("0.92"));
    }

    #[test]
    fn test_validation_result_repr_safe() {
        let result = ValidationResult {
            is_safe: true,
            new_errors: vec![],
            new_warnings: vec![],
            guardian_violations: vec![],
            suggested_fix: None,
        };
        assert_eq!(result.__repr__(), "ValidationResult(safe)");
    }

    #[test]
    fn test_validation_result_repr_unsafe() {
        let result = ValidationResult {
            is_safe: false,
            new_errors: vec![DiagnosticInfo {
                line: 1,
                column: 0,
                severity: "error".to_string(),
                message: "test".to_string(),
                source: None,
                code: None,
            }],
            new_warnings: vec![],
            guardian_violations: vec!["violation".to_string()],
            suggested_fix: Some("fix it".to_string()),
        };
        let repr = result.__repr__();
        assert!(repr.contains("unsafe"));
        assert!(repr.contains("1 errors"));
        assert!(repr.contains("1 violations"));
    }

    #[test]
    fn test_tool_schema_repr() {
        let schema = ToolSchema {
            name: "read_file".to_string(),
            description: "Read a file".to_string(),
            parameters: "{}".to_string(),
        };
        assert_eq!(schema.__repr__(), "ToolSchema(read_file)");
    }

    #[test]
    fn test_tool_schema_to_json() {
        let schema = ToolSchema {
            name: "test".to_string(),
            description: "desc".to_string(),
            parameters: r#"{"type":"object"}"#.to_string(),
        };
        let json = schema.to_json();
        assert!(json.contains(r#""name":"test""#));
        assert!(json.contains(r#""description":"desc""#));
    }

    #[test]
    fn test_search_chunk_py_conversion() {
        let chunk = SearchChunk {
            id: "chunk_1".to_string(),
            node_id: "node_1".to_string(),
            file_path: "src/main.rs".to_string(),
            content: "fn main() {}".to_string(),
            entity_type: irvin_core::EntityType::Function,
            name: "main".to_string(),
            signature: "fn main()".to_string(),
            relations: vec![],
            line_start: 1,
            line_end: 3,
        };
        let py_chunk = SearchChunkPy::from_search_chunk(&chunk);
        assert_eq!(py_chunk.file_path, "src/main.rs");
        assert_eq!(py_chunk.start_line, 1);
        assert_eq!(py_chunk.end_line, 3);
        assert_eq!(py_chunk.symbol, Some("main".to_string()));
        assert_eq!(py_chunk.chunk_type, "function");
    }

    #[test]
    fn test_search_result_py_conversion() {
        let chunk = SearchChunk {
            id: "c1".to_string(),
            node_id: "n1".to_string(),
            file_path: "src/lib.rs".to_string(),
            content: "pub fn add".to_string(),
            entity_type: irvin_core::EntityType::Function,
            name: "add".to_string(),
            signature: "pub fn add".to_string(),
            relations: vec![],
            line_start: 10,
            line_end: 15,
        };
        let result = SearchResult {
            chunk,
            score: 0.85,
            bm25_score: 0.7,
            vector_score: 0.9,
            subgraph: petgraph::graph::DiGraph::<irvin_core::CodeNode, irvin_core::RelationType>::new(),
            formatted_context: "context".to_string(),
        };
        let py_result = SearchResultPy::from_search_result(&result);
        assert_eq!(py_result.score, 0.85);
        assert_eq!(py_result.bm25_score, 0.7);
        assert_eq!(py_result.vector_score, 0.9);
        assert_eq!(py_result.chunk.file_path, "src/lib.rs");
    }

    #[test]
    fn test_historian_entry_py_conversion() {
        let entry = HistorianEntry {
            id: "hist_1".to_string(),
            commit_hash: "abc123456789".to_string(),
            commit_hash_full: "abc123456789def".to_string(),
            commit_message: "feat: add auth".to_string(),
            commit_body: String::new(),
            author: "test-user".to_string(),
            timestamp: 1700000000,
            date_iso: "2023-11-14".to_string(),
            affected_files: vec!["src/auth.rs".to_string()],
            affected_symbols: vec!["authenticate".to_string()],
            reasoning: "Security requirement".to_string(),
            decision_category: irvin_historian::DecisionCategory::Feature,
            indexed_at: 1700000100,
        };
        let py_entry = HistorianEntryPy::from_historian_entry(&entry);
        assert_eq!(py_entry.commit_hash, "abc123456789");
        assert_eq!(py_entry.timestamp, 1700000000);
        assert_eq!(py_entry.author, "test-user");
        assert_eq!(py_entry.message, "feat: add auth");
        assert_eq!(py_entry.symbols_changed, vec!["authenticate"]);
        assert_eq!(py_entry.files_changed, vec!["src/auth.rs"]);
        assert_eq!(py_entry.narrative, "Security requirement");
    }

    #[test]
    fn test_historian_entry_py_repr_short_hash() {
        let entry = HistorianEntryPy {
            commit_hash: "abc".to_string(),
            timestamp: 0,
            author: "user".to_string(),
            message: "msg".to_string(),
            symbols_changed: vec![],
            files_changed: vec![],
            narrative: String::new(),
        };
        let repr = entry.__repr__();
        assert!(repr.contains("commit=abc"));
        assert!(repr.contains("author=user"));
    }

    #[test]
    fn test_historian_entry_py_repr_long_hash() {
        let entry = HistorianEntryPy {
            commit_hash: "abc123456789def012345".to_string(),
            timestamp: 0,
            author: "user".to_string(),
            message: "msg".to_string(),
            symbols_changed: vec![],
            files_changed: vec![],
            narrative: String::new(),
        };
        let repr = entry.__repr__();
        assert!(repr.contains("commit=abc12345"));
        assert!(!repr.contains("6789def"));
    }
}
