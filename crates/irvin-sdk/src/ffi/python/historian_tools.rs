//! Historian tools for Python FFI.
//!
//! Exposes Git timeline indexing and semantic narrative queries to Python
//! clients, enabling natural language search over commit history and
//! structured retrieval of per-file and per-symbol evolution.

use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3_async_runtimes::tokio::future_into_py;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use irvin_historian::HistorianEntry;

use crate::ffi::python::exceptions::IrvinBaseError;

/// Provides access to Git timeline indexing and semantic history queries.
///
/// The historian indexes every commit in the workspace, extracting affected
/// files, symbols, reasoning, and decision category. Queries use semantic
/// similarity via a sentence embedder to surface relevant historical context.
#[gen_stub_pyclass]
#[pyclass]
pub struct HistorianTools {
    engine: Arc<irvin_engine::IrvinEngine>,
}

impl std::fmt::Debug for HistorianTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HistorianTools")
            .field("available", &self.is_available_inner())
            .field("indexed_commits", &self.engine.historian().map(|h| h.count()))
            .finish()
    }
}

impl HistorianTools {
    /// Builds a historian tool handle backed by the given engine.
    pub fn from_engine(engine: Arc<irvin_engine::IrvinEngine>) -> Self {
        Self { engine }
    }

    /// Check whether the historian subsystem is initialized.
    fn is_available_inner(&self) -> bool {
        self.engine.historian().is_some()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl HistorianTools {
    /// Query the historian timeline with natural language and get a narrative.
    ///
    /// Performs a semantic search over indexed commits using the provided
    /// query, then generates a human-readable narrative describing the
    /// historical evolution of the matching subject. Each returned entry
    /// includes the commit metadata, affected files and symbols, decision
    /// category, and extracted reasoning.
    ///
    /// Args:
    ///     query: Natural language question about the codebase history.
    ///     top_k: Maximum number of entries to return. Defaults to 10.
    ///
    /// Returns:
    ///     A dictionary with keys "query", "narrative", "entries", and
    ///     "count". The "entries" value is a list of dictionaries, each
    ///     containing commit metadata.
    ///
    /// Raises:
    ///     IrvinBaseError: If the historian is not initialized or the
    ///     underlying search fails.
    #[pyo3(signature = (query, top_k=None))]
    fn query_narrative<'py>(
        &self,
        py: Python<'py>,
        query: String,
        top_k: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let k = top_k.unwrap_or(10);
        let query_for_python = query.clone();

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let historian = engine.historian().ok_or_else(|| {
                    IrvinBaseError::new_err("Historian not initialized")
                })?;

                let entries = historian
                    .search(&query, k)
                    .await
                    .map_err(|e| {
                        IrvinBaseError::new_err(format!(
                            "Historian query failed: {}",
                            e
                        ))
                    })?;

                let query_result =
                    irvin_historian::HistorianQueryResult::build_narrative(&query, entries);

                Ok::<_, PyErr>((query_result.narrative, query_result.entries))
            }));

            match result {
                Ok(fut) => {
                    let (narrative, entries) = fut.await?;
                    Python::with_gil(|py| {
                        let py_entries = build_entries_list(py, &entries)?;
                        let dict = PyDict::new(py);
                        dict.set_item("query", &query_for_python)?;
                        dict.set_item("narrative", &narrative)?;
                        dict.set_item("entries", py_entries)?;
                        dict.set_item("count", entries.len())?;
                        Ok(dict.into_any().unbind())
                    })
                }
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Get the commit history for a specific file.
    ///
    /// Returns commits that touched the given file path, ordered from
    /// newest to oldest. The file path is matched as a substring against
    /// the recorded affected files of each commit.
    ///
    /// Args:
    ///     file_path: Path to the file, relative to the workspace root.
    ///     top_k: Maximum number of commits to return. Defaults to 20.
    ///
    /// Returns:
    ///     A list of dictionaries, each containing commit metadata for a
    ///     commit that affected the file.
    ///
    /// Raises:
    ///     IrvinBaseError: If the historian is not initialized or the
    ///     search fails.
    #[pyo3(signature = (file_path, top_k=None))]
    fn get_file_history<'py>(
        &self,
        py: Python<'py>,
        file_path: String,
        top_k: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let k = top_k.unwrap_or(20);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let historian = engine.historian().ok_or_else(|| {
                    IrvinBaseError::new_err("Historian not initialized")
                })?;

                historian.search_file(&file_path, k).await.map_err(|e| {
                    IrvinBaseError::new_err(format!(
                        "File history query failed: {}",
                        e
                    ))
                })
            }));

            match result {
                Ok(fut) => {
                    let entries = fut.await?;
                    Python::with_gil(|py| {
                        let list = build_entries_list(py, &entries)?;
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

    /// Get the commit history for a specific symbol.
    ///
    /// Returns commits that mention or affected the given symbol name,
    /// ordered from newest to oldest. Matching is case-insensitive against
    /// the extracted affected symbols and commit message of each entry.
    ///
    /// Args:
    ///     symbol_name: Name of the function, class, or other symbol.
    ///     top_k: Maximum number of commits to return. Defaults to 20.
    ///
    /// Returns:
    ///     A list of dictionaries, each containing commit metadata for a
    ///     commit that affected the symbol.
    ///
    /// Raises:
    ///     IrvinBaseError: If the historian is not initialized or the
    ///     search fails.
    #[pyo3(signature = (symbol_name, top_k=None))]
    fn get_symbol_history<'py>(
        &self,
        py: Python<'py>,
        symbol_name: String,
        top_k: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let k = top_k.unwrap_or(20);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let historian = engine.historian().ok_or_else(|| {
                    IrvinBaseError::new_err("Historian not initialized")
                })?;

                historian
                    .search_symbol(&symbol_name, k)
                    .await
                    .map_err(|e| {
                        IrvinBaseError::new_err(format!(
                            "Symbol history query failed: {}",
                            e
                        ))
                    })
            }));

            match result {
                Ok(fut) => {
                    let entries = fut.await?;
                    Python::with_gil(|py| {
                        let list = build_entries_list(py, &entries)?;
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

    /// Get the total number of indexed commits.
    ///
    /// This is a synchronous operation that reads the in-memory entry
    /// count without hitting the storage layer.
    ///
    /// Returns:
    ///     The number of commits currently indexed by the historian.
    ///
    /// Raises:
    ///     IrvinBaseError: If the historian subsystem is not initialized.
    fn indexed_commits_count(&self) -> PyResult<usize> {
        let historian = self.engine.historian().ok_or_else(|| {
            IrvinBaseError::new_err("Historian not initialized")
        })?;
        Ok(historian.count())
    }

    /// Check whether the historian subsystem is initialized.
    ///
    /// Returns:
    ///     True if historian queries are available.
    fn is_available(&self) -> PyResult<bool> {
        Ok(self.is_available_inner())
    }

    fn __repr__(&self) -> String {
        match self.engine.historian() {
            Some(h) => format!(
                "HistorianTools(commits={})",
                h.count()
            ),
            None => "HistorianTools(not initialized)".to_string(),
        }
    }
}

/// Build a PyList of PyDict entries from a slice of HistorianEntry.
///
/// Centralizes the field mapping so every historian method returns the
/// same schema to Python clients.
fn build_entries_list<'py>(
    py: Python<'py>,
    entries: &[HistorianEntry],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for entry in entries {
        let dict = PyDict::new(py);
        dict.set_item("id", &entry.id)?;
        dict.set_item("commit_hash", &entry.commit_hash)?;
        dict.set_item("commit_hash_full", &entry.commit_hash_full)?;
        dict.set_item("commit_message", &entry.commit_message)?;
        dict.set_item("commit_body", &entry.commit_body)?;
        dict.set_item("author", &entry.author)?;
        dict.set_item("timestamp", entry.timestamp)?;
        dict.set_item("date_iso", &entry.date_iso)?;
        dict.set_item("affected_files", &entry.affected_files)?;
        dict.set_item("affected_symbols", &entry.affected_symbols)?;
        dict.set_item("reasoning", &entry.reasoning)?;
        dict.set_item(
            "decision_category",
            entry.decision_category.to_string(),
        )?;
        dict.set_item("indexed_at", entry.indexed_at)?;
        list.append(dict)?;
    }
    Ok(list)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn create_test_engine(workspace_path: &std::path::Path) -> Arc<irvin_engine::IrvinEngine> {
        let config =
            irvin_engine::EngineConfig::builder(workspace_path).build_unchecked();
        let runtime = irvin_config::RuntimeConfig::default();
        irvin_engine::IrvinEngine::new(config, runtime).unwrap()
    }

    #[test]
    fn test_historian_tools_from_engine() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = HistorianTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(repr.starts_with("HistorianTools("));
    }

    #[test]
    fn test_historian_tools_debug_impl() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = HistorianTools::from_engine(engine);
        let debug_str = format!("{:?}", tools);
        assert!(debug_str.contains("HistorianTools"));
        assert!(debug_str.contains("available"));
    }

    #[test]
    fn test_is_available_returns_false_before_init() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = HistorianTools::from_engine(engine);
        assert!(!tools.is_available_inner());
    }

    #[test]
    fn test_indexed_commits_count_fails_without_historian() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = HistorianTools::from_engine(engine);
        let result = tools.indexed_commits_count();
        assert!(result.is_err());
    }

    #[test]
    fn test_repr_not_initialized() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = HistorianTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(repr.contains("not initialized"));
    }
}
