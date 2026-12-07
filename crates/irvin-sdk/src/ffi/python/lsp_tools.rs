//! LSP tools for Python FFI.
//!
//! Exposes Language Server Protocol operations to Python clients including
//! diagnostics retrieval, code completion, signature help, and safe file
//! editing through the Guardian-validated write pipeline.

use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3_async_runtimes::tokio::future_into_py;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use irvin_engine::IrvinEngine;

use super::exceptions::IrvinLspError;
use super::types::{DiagnosticInfo, FileOpResult, ParameterInfoPy, SignatureInfoPy};
use crate::ffi::python::exceptions::IrvinBaseError;

/// Provides access to Language Server Protocol operations.
///
/// All LSP operations route through the engine's LSP pool and cache. File
/// mutations go through the write pipeline which enforces Guardian rules and
/// LSP validation before persisting changes to disk.
#[gen_stub_pyclass]
#[pyclass]
pub struct LspTools {
    engine: Arc<IrvinEngine>,
}

impl std::fmt::Debug for LspTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LspTools")
            .field("available", &self.is_available_inner())
            .finish()
    }
}

impl LspTools {
    /// Builds an LSP tool handle backed by the given engine.
    pub fn from_engine(engine: Arc<IrvinEngine>) -> Self {
        Self { engine }
    }

    fn is_available_inner(&self) -> bool {
        self.engine.lsp_pool().is_some()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl LspTools {
    /// Retrieve diagnostics for a file from the LSP server.
    ///
    /// Spawns the appropriate language server if not already running, then
    /// queries the LSP cache for current diagnostics. Returns an empty list
    /// when the file extension is not recognized or the language server
    /// cannot be started.
    ///
    /// Args:
    ///     file_path: Path to the file, relative to the workspace root.
    ///
    /// Returns:
    ///     A list of DiagnosticInfo objects, each containing line, column,
    ///     severity, message, source, and code fields.
    ///
    /// Raises:
    ///     IrvinLspError: If the LSP pool is not initialized.
    fn get_diagnostics<'py>(
        &self,
        py: Python<'py>,
        file_path: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let lsp_pool = engine
                    .lsp_pool()
                    .ok_or_else(|| IrvinLspError::new_err("LSP pool not initialized"))?;
                let lsp_cache = engine.lsp_cache();
                let workspace = engine.workspace_path();

                let abs_path = workspace.join(&file_path);
                let ext = abs_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("");

                let language = match irvin_lsp::Language::from_extension(ext) {
                    Some(l) => l,
                    None => return Ok(Vec::<DiagnosticInfo>::new()),
                };

                let _client = match lsp_pool.get_or_spawn(workspace, language).await {
                    Ok(c) => c,
                    Err(_) => return Ok(Vec::<DiagnosticInfo>::new()),
                };

                let url = match lsp_types::Url::from_file_path(&abs_path) {
                    Ok(u) => u,
                    Err(_) => return Ok(Vec::<DiagnosticInfo>::new()),
                };

                let diagnostics = lsp_cache.diagnostics(&url).await;

                let result: Vec<DiagnosticInfo> = diagnostics
                    .into_iter()
                    .map(|d| DiagnosticInfo {
                        line: d.range.start.line,
                        column: d.range.start.character,
                        severity: match d.severity {
                            Some(lsp_types::DiagnosticSeverity::ERROR) => {
                                "error".to_string()
                            }
                            Some(lsp_types::DiagnosticSeverity::WARNING) => {
                                "warning".to_string()
                            }
                            Some(lsp_types::DiagnosticSeverity::INFORMATION) => {
                                "information".to_string()
                            }
                            _ => "hint".to_string(),
                        },
                        message: d.message,
                        source: d.source,
                        code: d.code.map(|c| match c {
                            lsp_types::NumberOrString::Number(n) => {
                                format!("{}", n)
                            }
                            lsp_types::NumberOrString::String(s) => s,
                        }),
                    })
                    .collect();

                Ok::<_, PyErr>(result)
            }));

            match result {
                Ok(fut) => fut.await,
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Apply a unified diff with Guardian and LSP validation.
    ///
    /// When the write pipeline is available, delegates to it for full
    /// validation including Guardian rule enforcement and LSP error
    /// checking. Falls back to direct application only when the pipeline
    /// is not initialized.
    ///
    /// Args:
    ///     diff_text: A unified diff string in standard patch format.
    ///
    /// Returns:
    ///     A FileOpResult with success status, affected file path, line
    ///     counts, and any validation errors.
    ///
    /// Raises:
    ///     IrvinLspError: If diff parsing fails or the application is
    ///         rejected by Guardian or LSP validation.
    fn apply_diff<'py>(
        &self,
        py: Python<'py>,
        diff_text: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                if let Ok(pipeline) = engine.require_write_pipeline() {
                    let report = pipeline
                        .apply_diff(&diff_text)
                        .await
                        .map_err(|e| {
                            IrvinLspError::new_err(format!(
                                "Diff application failed: {}",
                                e
                            ))
                        })?;

                    if !report.success {
                        return Err(IrvinLspError::new_err(format!(
                            "Diff rejected: {}",
                            report.error.unwrap_or_else(|| "unknown".to_string())
                        )));
                    }

                    return Ok(FileOpResult {
                        success: true,
                        file_path: report.file_path,
                        message: "Diff applied and validated".to_string(),
                        lines_added: report.lines_added,
                        lines_removed: report.lines_removed,
                        validation_errors: vec![],
                    });
                }

                let workspace = engine.workspace_path().to_path_buf();

                let parsed =
                    irvin_core::diff::DiffParser::parse(&diff_text, &workspace)
                        .map_err(|e| {
                            IrvinLspError::new_err(format!(
                                "Failed to parse diff: {}",
                                e
                            ))
                        })?;

                for file_diff in &parsed.files {
                    validate_workspace_path(&workspace, &file_diff.path)?;
                }

                let applier = irvin_core::diff::DiffApplier::new(workspace);
                applier.apply(&parsed, false).await.map_err(|e| {
                    IrvinLspError::new_err(format!(
                        "Failed to apply diff: {}",
                        e
                    ))
                })?;

                let total_added: usize = parsed
                    .files
                    .iter()
                    .flat_map(|f| f.hunks.iter())
                    .flat_map(|h| h.lines.iter())
                    .filter(|l| {
                        matches!(l, irvin_core::diff::DiffLine::Added(_))
                    })
                    .count();
                let total_removed: usize = parsed
                    .files
                    .iter()
                    .flat_map(|f| f.hunks.iter())
                    .flat_map(|h| h.lines.iter())
                    .filter(|l| {
                        matches!(l, irvin_core::diff::DiffLine::Deleted(_))
                    })
                    .count();

                let affected_file = parsed
                    .files
                    .first()
                    .map(|f| f.path.display().to_string())
                    .unwrap_or_default();

                Ok(FileOpResult {
                    success: true,
                    file_path: affected_file,
                    message: "Diff applied (no pipeline validation)".to_string(),
                    lines_added: total_added,
                    lines_removed: total_removed,
                    validation_errors: vec![],
                })
            }));

            match result {
                Ok(fut) => fut.await,
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Write a file with full content replacement and validation.
    ///
    /// Routes through the write pipeline which enforces Guardian rules,
    /// LSP validation, and code graph re-indexing. If validation fails,
    /// the write is rejected and the file is not modified.
    ///
    /// Args:
    ///     file_path: Path to the file, relative to the workspace root.
    ///     content: The complete file content to write.
    ///
    /// Returns:
    ///     A dictionary with keys "written", "path", "bytes",
    ///     "guardian_allowed", "lsp_is_safe", "healing_status",
    ///     "lines_added", and "lines_removed".
    ///
    /// Raises:
    ///     IrvinLspError: If the write pipeline is not available or the
    ///         write is rejected by validation.
    fn write_file<'py>(
        &self,
        py: Python<'py>,
        file_path: String,
        content: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let pipeline = engine.require_write_pipeline().map_err(|e| {
                    IrvinLspError::new_err(format!(
                        "WritePipeline not available: {}. \
                         Ensure Guardian, LSP and CodeGraph are enabled.",
                        e
                    ))
                })?;

                pipeline
                    .write_file(&file_path, &content)
                    .await
                    .map_err(|e| {
                        IrvinLspError::new_err(format!("Write failed: {}", e))
                    })
            }));

            match result {
                Ok(fut) => {
                    let report = fut.await?;

                    if !report.success {
                        return Err(IrvinLspError::new_err(format!(
                            "Write rejected: {}",
                            report
                                .error
                                .unwrap_or_else(|| "unknown".to_string())
                        )));
                    }

                    Python::with_gil(|py| {
                        let dict = PyDict::new(py);
                        dict.set_item("written", true)?;
                        dict.set_item("path", &report.file_path)?;
                        dict.set_item("bytes", report.bytes_written)?;
                        dict.set_item(
                            "guardian_allowed",
                            report.guardian.allowed,
                        )?;
                        dict.set_item("lsp_is_safe", report.lsp.is_safe)?;
                        dict.set_item(
                            "healing_status",
                            format!("{:?}", report.healing_status),
                        )?;
                        dict.set_item("lines_added", report.lines_added)?;
                        dict.set_item("lines_removed", report.lines_removed)?;
                        dict.set_item("is_new_file", report.is_new_file)?;
                        Ok(dict.into_any().unbind())
                    })
                }
                Err(panic_info) => Err(IrvinLspError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Get code completions at a specific position.
    ///
    /// Queries the LSP server for completion items at the given line and
    /// column. Returns an empty list when the file extension is not
    /// recognized, the language server cannot be started, or no
    /// completions are available.
    ///
    /// Args:
    ///     file_path: Path to the file, relative to the workspace root.
    ///     line: Zero-based line number.
    ///     column: Zero-based column number.
    ///
    /// Returns:
    ///     A list of dictionaries, each containing "label", "kind",
    ///     "detail", and "documentation" keys.
    ///
    /// Raises:
    ///     IrvinLspError: If the LSP pool is not initialized.
    fn get_completions<'py>(
        &self,
        py: Python<'py>,
        file_path: String,
        line: u32,
        column: u32,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let workspace = engine.workspace_path().to_path_buf();
                let abs_path = workspace.join(&file_path);

                let ext = abs_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("");

                let language = match irvin_lsp::Language::from_extension(ext) {
                    Some(l) => l,
                    None => return Ok(Vec::<lsp_types::CompletionItem>::new()),
                };

                let lsp_pool = engine.lsp_pool().ok_or_else(|| {
                    IrvinLspError::new_err("LSP pool not initialized")
                })?;

                let client = match lsp_pool.get_or_spawn(&workspace, language).await
                {
                    Ok(c) => c,
                    Err(_) => return Ok(Vec::<lsp_types::CompletionItem>::new()),
                };

                let url = match lsp_types::Url::from_file_path(&abs_path) {
                    Ok(u) => u,
                    Err(_) => {
                        return Ok(Vec::<lsp_types::CompletionItem>::new())
                    }
                };

                let completions = client
                    .completion(&url, line, column)
                    .await
                    .unwrap_or_default()
                    .unwrap_or_default();

                Ok::<_, PyErr>(completions)
            }));

            match result {
                Ok(fut) => {
                    let completions = fut.await?;
                    Python::with_gil(|py| {
                        let list = PyList::empty(py);
                        for item in completions {
                            let dict = PyDict::new(py);
                            dict.set_item("label", &item.label)?;
                            dict.set_item(
                                "kind",
                                format!(
                                    "{:?}",
                                    item.kind.unwrap_or(
                                        lsp_types::CompletionItemKind::TEXT
                                    )
                                ),
                            )?;
                            dict.set_item(
                                "detail",
                                item.detail.unwrap_or_default(),
                            )?;
                            dict.set_item(
                                "documentation",
                                item.documentation
                                    .map(|d| format!("{:?}", d)),
                            )?;
                            list.append(dict)?;
                        }
                        Ok(list.into_any().unbind())
                    })
                }
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Get signature help at a specific position.
    ///
    /// Queries the LSP server for function or method signature information
    /// at the given line and column. Returns None when no signature is
    /// available, the file extension is not recognized, or the language
    /// server cannot be started.
    ///
    /// Args:
    ///     file_path: Path to the file, relative to the workspace root.
    ///     line: Zero-based line number.
    ///     column: Zero-based column number.
    ///
    /// Returns:
    ///     A SignatureInfoPy with label, documentation, parameters, and
    ///     active_parameter fields, or None if no signature is available.
    ///
    /// Raises:
    ///     IrvinLspError: If the LSP pool is not initialized or the
    ///         signature help request fails.
    fn get_signature_help<'py>(
        &self,
        py: Python<'py>,
        file_path: String,
        line: u32,
        column: u32,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let lsp_pool = engine
                    .lsp_pool()
                    .ok_or_else(|| IrvinLspError::new_err("LSP pool not initialized"))?;
                let workspace = engine.workspace_path();

                let abs_path = workspace.join(&file_path);
                let ext = abs_path
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("");

                let language = match irvin_lsp::Language::from_extension(ext) {
                    Some(l) => l,
                    None => return Ok(None),
                };

                let client = match lsp_pool.get_or_spawn(workspace, language).await {
                    Ok(c) => c,
                    Err(_) => return Ok(None),
                };

                let url = match lsp_types::Url::from_file_path(&abs_path) {
                    Ok(u) => u,
                    Err(_) => return Ok(None),
                };

                let sig_help = client.signature_help(&url, line, column).await;

                match sig_help {
                    Ok(Some(help)) => {
                        if help.signatures.is_empty() {
                            return Ok(None);
                        }

                        let sig = &help.signatures[0];
                        let params: Vec<ParameterInfoPy> = match &sig.parameters {
                            Some(params_list) => params_list
                                .iter()
                                .map(|p| {
                                    let label = match &p.label {
                                        lsp_types::ParameterLabel::Simple(s) => {
                                            s.clone()
                                        }
                                        lsp_types::ParameterLabel::LabelOffsets(
                                            offsets,
                                        ) => {
                                            format!(
                                                "[{}..{}]",
                                                offsets[0], offsets[1]
                                            )
                                        }
                                    };
                                    let doc =
                                        p.documentation.as_ref().and_then(|d| {
                                            match d {
                                                lsp_types::Documentation::String(
                                                    s,
                                                ) => Some(s.clone()),
                                                lsp_types::Documentation::MarkupContent(
                                                    mc,
                                                ) => Some(mc.value.clone()),
                                            }
                                        });
                                    ParameterInfoPy {
                                        label,
                                        documentation: doc,
                                    }
                                })
                                .collect(),
                            None => Vec::new(),
                        };

                        let doc = sig.documentation.as_ref().and_then(|d| match d {
                            lsp_types::Documentation::String(s) => Some(s.clone()),
                            lsp_types::Documentation::MarkupContent(mc) => {
                                Some(mc.value.clone())
                            }
                        });

                        Ok(Some(SignatureInfoPy {
                            label: sig.label.clone(),
                            documentation: doc,
                            parameters: params,
                            active_parameter: help
                                .active_parameter
                                .map(|i| i as usize),
                        }))
                    }
                    Ok(None) => Ok(None),
                    Err(e) => Err(IrvinLspError::new_err(format!(
                        "Signature help request failed: {}",
                        e
                    ))),
                }
            }));

            match result {
                Ok(fut) => fut.await,
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Check whether the LSP subsystem is available.
    ///
    /// Returns:
    ///     True if the LSP pool has been initialized by the engine.
    fn is_available(&self) -> PyResult<bool> {
        Ok(self.is_available_inner())
    }

    fn __repr__(&self) -> String {
        let status = if self.is_available_inner() {
            match self.engine.lsp_pool() {
                Some(pool) => format!("{} servers active", pool.active_count()),
                None => "available".to_string(),
            }
        } else {
            "not initialized".to_string()
        };
        format!("LspTools({})", status)
    }
}

/// Validate a file path against the workspace boundary.
///
/// Rejects paths that resolve outside the workspace root to prevent
/// path traversal attacks from Python clients.
fn validate_workspace_path(
    workspace: &std::path::Path,
    file_path: &std::path::Path,
) -> PyResult<()> {
    if file_path
        .components()
        .any(|c| c == std::path::Component::ParentDir)
    {
        return Err(IrvinLspError::new_err(
            "Path traversal not allowed: '..' components are rejected",
        ));
    }

    let abs = if file_path.is_absolute() {
        file_path.to_path_buf()
    } else {
        workspace.join(file_path)
    };

    let canonical_ws = workspace
        .canonicalize()
        .unwrap_or_else(|_| workspace.to_path_buf());

    if abs.exists() {
        let canonical = abs
            .canonicalize()
            .unwrap_or_else(|_| abs.clone());
        if !canonical.starts_with(&canonical_ws) {
            return Err(IrvinLspError::new_err(format!(
                "Security violation: {} resolves outside workspace",
                file_path.display()
            )));
        }
    }

    Ok(())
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
    fn test_lsp_tools_from_engine() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = LspTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(repr.starts_with("LspTools("));
    }

    #[test]
    fn test_lsp_tools_debug_impl() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = LspTools::from_engine(engine);
        let debug_str = format!("{:?}", tools);
        assert!(debug_str.contains("LspTools"));
        assert!(debug_str.contains("available"));
    }

    #[test]
    fn test_is_available_returns_false_before_init() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = LspTools::from_engine(engine);
        assert!(!tools.is_available_inner());
    }

    #[test]
    fn test_repr_not_initialized() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = LspTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(repr.contains("not initialized"));
    }
}
