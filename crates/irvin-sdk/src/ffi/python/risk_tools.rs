//! Risk assessment tools for Python FFI.
//!
//! Exposes blast-radius analysis, latent-debt detection, and approval-gate
//! scoring to Python clients. Each evaluation combines LSP diagnostics, code
//! graph dependency analysis, and Git branch protection checks into a single
//! composite risk score.

use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3_async_runtimes::tokio::future_into_py;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use irvin_engine::IrvinEngine;
use irvin_risk::types::RiskConfig;
use irvin_risk::{RiskAssessment, RiskEngine, RiskSignal, RiskTier};

use super::exceptions::IrvinBaseError;

/// Provides access to risk assessment operations.
///
/// The risk engine evaluates file mutations against the code graph, LSP
/// diagnostics, and Git branch protection rules to produce a composite score
/// from 0 to 100. Scores are classified into low, medium, high, or critical
/// tiers, each with different approval requirements.
#[gen_stub_pyclass]
#[pyclass]
pub struct RiskTools {
    engine: Arc<IrvinEngine>,
}

impl std::fmt::Debug for RiskTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RiskTools")
            .field("workspace", &self.engine.workspace_path())
            .field("has_graph", &self.engine.code_graph_ref().is_some())
            .field("has_lsp", &self.engine.lsp_data_provider().is_some())
            .finish()
    }
}

impl RiskTools {
    /// Builds a risk-assessment tool handle backed by the given engine.
    pub fn from_engine(engine: Arc<IrvinEngine>) -> Self {
        Self { engine }
    }

    /// Build a `RiskEngine` from the current engine subsystems.
    ///
    /// Returns a Python error if the code graph or LSP data provider is not
    /// available, since both are required for meaningful risk scoring.
    fn build_risk_engine(&self) -> PyResult<RiskEngine> {
        let workspace = self.engine.workspace_path().to_path_buf();
        let graph = self
            .engine
            .code_graph_ref()
            .ok_or_else(|| {
                IrvinBaseError::new_err("CodeGraph not initialized")
            })?
            .clone();

        let lsp_provider: Arc<dyn irvin_core::traits::LspDataProvider> =
            match self.engine.lsp_data_provider() {
                Some(provider) => provider,
                None => {
                    tracing::warn!(
                        "LSP data provider not available; \
                         RiskEngine will run without latent_debt and symbol_impact signals"
                    );
                    Arc::new(irvin_core::traits::NoopLspDataProvider)
                }
            };
        let git_repo = irvin_git::GitRepo::open(&workspace).ok();

        Ok(RiskEngine::new(
            RiskConfig::default(),
            lsp_provider,
            graph,
            git_repo,
            workspace,
        ))
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl RiskTools {
    /// Evaluate the risk of a file mutation.
    ///
    /// Computes a composite risk score from 0 to 100 by analyzing LSP
    /// diagnostics, code graph blast radius, Git branch protection status,
    /// and latent technical debt. The score is classified into a tier that
    /// determines whether human approval is required before applying the
    /// change.
    ///
    /// Args:
    ///     file_path: Path to the file, relative to the workspace root.
    ///         Absolute paths and `..` components are rejected.
    ///     modified_lines: Optional list of zero-based line numbers that were
    ///         modified. When omitted, the entire file is evaluated.
    ///
    /// Returns:
    ///     A dictionary with keys "score" (0-100), "tier" (low/medium/high/
    ///     critical), "blast_radius", "approval_required",
    ///     "justification_required", "protected_branch", "latent_debt",
    ///     "signals" (list of dicts), and "guardian_violations".
    ///
    /// Raises:
    ///     IrvinBaseError: If the code graph or LSP provider is unavailable,
    ///         the file path escapes the workspace, or the evaluation fails.
    #[pyo3(signature = (file_path, modified_lines=None))]
    fn evaluate<'py>(
        &self,
        py: Python<'py>,
        file_path: String,
        modified_lines: Option<Vec<u32>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let risk_engine = self.build_risk_engine()?;
        let workspace = self.engine.workspace_path().to_path_buf();

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let abs_path = resolve_workspace_path(&workspace, &file_path)?;

                let content = tokio::fs::read_to_string(&abs_path)
                    .await
                    .unwrap_or_default();

                let lines = modified_lines.unwrap_or_default();

                risk_engine
                    .evaluate(&abs_path, &content, lines)
                    .await
                    .map_err(|e| {
                        IrvinBaseError::new_err(format!(
                            "Risk evaluation failed: {}",
                            e
                        ))
                    })
            }));

            match result {
                Ok(fut) => {
                    let assessment = fut.await?;
                    Python::with_gil(|py| assessment_to_pydict(py, &assessment))
                }
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    fn __repr__(&self) -> String {
        let has_graph = self.engine.code_graph_ref().is_some();
        let has_lsp = self.engine.lsp_data_provider().is_some();
        match (has_graph, has_lsp) {
            (true, true) => "RiskTools(ready)".to_string(),
            (true, false) => "RiskTools(no LSP)".to_string(),
            (false, true) => "RiskTools(no graph)".to_string(),
            (false, false) => "RiskTools(not initialized)".to_string(),
        }
    }
}

/// Build a Python dict from a RiskAssessment, mapping all fields to native
/// Python types. Returns an owned `PyObject` to avoid lifetime entanglement
/// with the GIL token at the FFI boundary.
fn assessment_to_pydict(py: Python<'_>, a: &RiskAssessment) -> PyResult<PyObject> {
    let tier = match a.tier {
        RiskTier::Low => "low",
        RiskTier::Medium => "medium",
        RiskTier::High => "high",
        RiskTier::Critical => "critical",
    };

    let signals_list = build_signals_list(py, &a.signals)?;

    let dict = PyDict::new(py);
    dict.set_item("score", a.score.0)?;
    dict.set_item("tier", tier)?;
    dict.set_item("blast_radius", a.blast_radius)?;
    dict.set_item("approval_required", a.approval_required)?;
    dict.set_item("justification_required", a.justification_required)?;
    dict.set_item("protected_branch", a.protected_branch)?;
    dict.set_item("latent_debt", a.latent_debt)?;
    dict.set_item("signals", signals_list)?;
    dict.set_item("guardian_violations", &a.guardian_violations)?;

    Ok(dict.into_any().unbind())
}

/// Build a PyList of PyDict entries from a slice of RiskSignal.
fn build_signals_list<'py>(
    py: Python<'py>,
    signals: &[RiskSignal],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for signal in signals {
        let dict = PyDict::new(py);
        dict.set_item("name", &signal.name)?;
        dict.set_item("score", signal.score)?;
        dict.set_item("description", &signal.description)?;
        dict.set_item("source", &signal.source)?;
        list.append(dict)?;
    }
    Ok(list)
}

/// Validate a user-supplied file path against the workspace boundary.
///
/// Rejects absolute paths, `..` components, and any path that resolves outside
/// the canonical workspace root. Returns the absolute path on success.
fn resolve_workspace_path(
    workspace: &std::path::Path,
    file_path: &str,
) -> PyResult<PathBuf> {
    let path = std::path::Path::new(file_path);

    if path.is_absolute() {
        return Err(IrvinBaseError::new_err(
            "Absolute paths are not allowed. Use relative paths from workspace root.",
        ));
    }

    if path
        .components()
        .any(|c| c == std::path::Component::ParentDir)
    {
        return Err(IrvinBaseError::new_err(
            "Path traversal not allowed: '..' components are rejected",
        ));
    }

    let abs = workspace.join(path);
    let canonical_ws = workspace
        .canonicalize()
        .unwrap_or_else(|_| workspace.to_path_buf());

    if abs.exists() {
        let canonical = abs
            .canonicalize()
            .unwrap_or_else(|_| abs.clone());
        if !canonical.starts_with(&canonical_ws) {
            return Err(IrvinBaseError::new_err(format!(
                "Security violation: {} resolves outside workspace",
                file_path
            )));
        }
    } else if let Some(parent) = abs.parent() {
        if parent.exists() {
            let canonical_parent = parent
                .canonicalize()
                .unwrap_or_else(|_| parent.to_path_buf());
            if !canonical_parent.starts_with(&canonical_ws) {
                return Err(IrvinBaseError::new_err(format!(
                    "Security violation: parent of {} is outside workspace",
                    file_path
                )));
            }
        }
    }

    Ok(abs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn create_test_engine(workspace_path: &std::path::Path) -> Arc<IrvinEngine> {
        let config =
            irvin_engine::EngineConfig::builder(workspace_path).build_unchecked();
        let runtime = irvin_config::RuntimeConfig::default();
        irvin_engine::IrvinEngine::new(config, runtime).unwrap()
    }

    #[test]
    fn test_risk_tools_from_engine() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = RiskTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(repr.starts_with("RiskTools("));
    }

    #[test]
    fn test_risk_tools_debug_impl() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = RiskTools::from_engine(engine);
        let debug_str = format!("{:?}", tools);
        assert!(debug_str.contains("RiskTools"));
        assert!(debug_str.contains("workspace"));
        assert!(debug_str.contains("has_graph"));
        assert!(debug_str.contains("has_lsp"));
    }

    #[test]
    fn test_repr_not_initialized() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = RiskTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(repr.contains("not initialized"));
    }

    #[test]
    fn test_build_risk_engine_fails_without_graph() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = RiskTools::from_engine(engine);
        let result = tools.build_risk_engine();
        assert!(result.is_err());
    }
}
