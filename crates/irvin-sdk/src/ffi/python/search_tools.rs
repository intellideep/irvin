//! Hybrid search tools for Python FFI.
//!
//! Exposes semantic and lexical code search to Python clients, combining BM25
//! text matching with vector similarity and code graph expansion. The search
//! index is built from the code graph and persisted to disk for fast startup.

use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyList;
use pyo3_async_runtimes::tokio::future_into_py;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use irvin_search::{save_index, EntityTypeFilter, SearchStats};

use crate::ffi::python::exceptions::IrvinBaseError;
use crate::ffi::python::types::SearchResultPy;

/// Provides access to hybrid code search operations.
///
/// The search index combines BM25 lexical matching with semantic vector
/// similarity and code graph expansion. Queries return ranked code chunks
/// with file paths, line numbers, and formatted context suitable for LLM
/// prompt augmentation.
#[gen_stub_pyclass]
#[pyclass]
pub struct SearchTools {
    engine: Arc<irvin_engine::IrvinEngine>,
}

impl std::fmt::Debug for SearchTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SearchTools")
            .field("available", &self.is_available_inner())
            .field(
                "chunk_count",
                &self
                    .engine
                    .search_index()
                    .map(|idx| idx.chunk_count()),
            )
            .finish()
    }
}

impl SearchTools {
    /// Builds a search tool handle backed by the given engine.
    pub fn from_engine(engine: Arc<irvin_engine::IrvinEngine>) -> Self {
        Self { engine }
    }

    /// Check whether the search index subsystem is initialized.
    fn is_available_inner(&self) -> bool {
        self.engine.search_index().is_some()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl SearchTools {
    /// Perform a hybrid search combining BM25, semantic embeddings, and graph expansion.
    ///
    /// The search pipeline first computes BM25 lexical scores and vector
    /// cosine similarity in parallel, then fuses them using the alpha
    /// parameter. Results are expanded through the code graph to include
    /// structurally related symbols within the specified depth.
    ///
    /// Args:
    ///     query: The search query string.
    ///     top_k: Maximum number of results to return. Defaults to 10.
    ///     alpha: Weight for vector score vs BM25. 0.0 means pure BM25,
    ///         1.0 means pure vector similarity. Defaults to 0.5.
    ///     depth: Graph expansion depth from each matched node. Defaults to 2.
    ///     type_filter: Optional filter by entity type. One of "function",
    ///         "class", "file", "import", or "all". Defaults to "all".
    ///
    /// Returns:
    ///     A list of SearchResultPy objects ranked by fused score, each
    ///     containing the matched chunk, BM25 score, vector score, and
    ///     formatted context from the code graph.
    ///
    /// Raises:
    ///     IrvinBaseError: If the search index, code graph, or embedder
    ///         is not initialized.
    #[pyo3(signature = (query, top_k=None, alpha=None, depth=None, type_filter=None))]
    fn hybrid_search<'py>(
        &self,
        py: Python<'py>,
        query: String,
        top_k: Option<usize>,
        alpha: Option<f32>,
        depth: Option<usize>,
        type_filter: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let k = top_k.unwrap_or(10);
        let a = alpha.unwrap_or(0.5);
        let d = depth.unwrap_or(2);
        let filter = type_filter
            .as_deref()
            .and_then(EntityTypeFilter::from_str_opt)
            .unwrap_or(EntityTypeFilter::All);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let search_index = engine.search_index().ok_or_else(|| {
                    IrvinBaseError::new_err("Search index not initialized")
                })?;

                if search_index.is_empty() {
                    tracing::warn!(
                        "Search index is empty. Results will be empty until files are indexed."
                    );
                    return Ok::<Vec<irvin_search::SearchResult>, PyErr>(Vec::new());
                }

                let graph = engine
                    .code_graph_ref()
                    .ok_or_else(|| {
                        IrvinBaseError::new_err("CodeGraph not initialized")
                    })?;

                let inference = engine.inference().ok_or_else(|| {
                    IrvinBaseError::new_err("Inference engine not initialized")
                })?;

                let embedder = inference
                    .embedder()
                    .map_err(|e| {
                        IrvinBaseError::new_err(format!(
                            "Failed to get embedder: {}",
                            e
                        ))
                    })?
                    .clone();

                let search_clone = Arc::clone(&search_index);
                let graph_clone = Arc::clone(graph);
                let embedder_clone = Arc::clone(&embedder);

                let results = tokio::task::spawn_blocking(move || {
                    tokio::runtime::Handle::current().block_on(async {
                        irvin_search::hybrid_search(
                            &query,
                            k,
                            a,
                            d,
                            filter,
                            &search_clone,
                            &graph_clone,
                            &embedder_clone,
                        )
                        .await
                    })
                })
                .await
                .map_err(|e| {
                    IrvinBaseError::new_err(format!("Task panicked: {}", e))
                })?
                .map_err(|e| {
                    IrvinBaseError::new_err(format!("Search failed: {}", e))
                })?;

                Ok(results)
            }));

            match result {
                Ok(fut) => {
                    let results = fut.await?;
                    Python::with_gil(|py| {
                        let list = PyList::empty(py);
                        for r in &results {
                            let py_result =
                                SearchResultPy::from_search_result(r);
                            let py_obj =
                                Py::new(py, py_result)?.into_bound(py);
                            list.append(py_obj)?;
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

    /// Get the total number of indexed chunks.
    ///
    /// This is a synchronous operation that reads the in-memory chunk
    /// count without hitting the storage layer.
    ///
    /// Returns:
    ///     The number of code chunks currently indexed for search.
    ///
    /// Raises:
    ///     IrvinBaseError: If the search index is not initialized.
    fn indexed_chunks_count(&self) -> PyResult<usize> {
        let search_index = self.engine.search_index().ok_or_else(|| {
            IrvinBaseError::new_err("Search index not initialized")
        })?;
        Ok(search_index.chunk_count())
    }

    /// Get the total number of indexed symbols.
    ///
    /// Counts code entities (functions, classes, imports) excluding file
    /// nodes. This is a synchronous operation over the in-memory metadata.
    ///
    /// Returns:
    ///     The number of non-file code symbols currently indexed.
    ///
    /// Raises:
    ///     IrvinBaseError: If the search index is not initialized.
    fn indexed_symbols_count(&self) -> PyResult<usize> {
        let search_index = self.engine.search_index().ok_or_else(|| {
            IrvinBaseError::new_err("Search index not initialized")
        })?;

        let metadata = search_index.metadata();
        let count = metadata
            .iter()
            .filter(|entry| {
                !matches!(entry.value().entity_type, irvin_core::EntityType::File)
            })
            .count();

        Ok(count)
    }

    /// Index a single file and persist changes to disk.
    ///
    /// Reads the file content, extracts code chunks via the code graph,
    /// computes embeddings, and updates the search index. The index is
    /// then persisted to disk for durability.
    ///
    /// Args:
    ///     file_path: Path to the file, relative to the workspace root.
    ///         The file must exist and be within the workspace boundary.
    ///
    /// Returns:
    ///     The number of chunks indexed from the file.
    ///
    /// Raises:
    ///     IrvinBaseError: If the search index, code graph, or embedder
    ///         is not initialized, the file does not exist, or the path
    ///         escapes the workspace boundary.
    fn index_file<'py>(
        &self,
        py: Python<'py>,
        file_path: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let workspace = engine.workspace_path().to_path_buf();
                let abs_path = validate_workspace_path(&workspace, &file_path)?;

                if !abs_path.exists() {
                    return Err(IrvinBaseError::new_err(format!(
                        "File not found: {}",
                        file_path
                    )));
                }

                let search_index = engine.search_index().ok_or_else(|| {
                    IrvinBaseError::new_err("Search index not initialized")
                })?;

                let graph = engine
                    .code_graph_ref()
                    .ok_or_else(|| {
                        IrvinBaseError::new_err("CodeGraph not initialized")
                    })?
                    .clone();

                let embedder = engine
                    .inference()
                    .ok_or_else(|| {
                        IrvinBaseError::new_err(
                            "Inference engine not initialized",
                        )
                    })?
                    .embedder()
                    .map_err(|e| {
                        IrvinBaseError::new_err(format!(
                            "Failed to get embedder: {}",
                            e
                        ))
                    })?
                    .clone();

                let count = search_index
                    .update_file(&file_path, &graph, &embedder)
                    .await
                    .map_err(|e| {
                        IrvinBaseError::new_err(format!(
                            "Index update failed: {}",
                            e
                        ))
                    })?;

                save_index(&search_index).await.map_err(|e| {
                    IrvinBaseError::new_err(format!(
                        "Failed to persist index: {}",
                        e
                    ))
                })?;

                Ok(count)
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

    /// Rebuild the entire search index from the code graph.
    ///
    /// This is an expensive operation that re-indexes every file in the
    /// workspace. Use `index_file` for incremental updates.
    ///
    /// Returns:
    ///     A dictionary with "chunks_indexed", "files_indexed", and
    ///     "build_time_ms" keys.
    ///
    /// Raises:
    ///     IrvinBaseError: If the search index, code graph, or embedder
    ///         is not initialized.
    fn rebuild_index<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let search_index = engine.search_index().ok_or_else(|| {
                    IrvinBaseError::new_err("Search index not initialized")
                })?;

                let graph = engine
                    .code_graph_ref()
                    .ok_or_else(|| {
                        IrvinBaseError::new_err("CodeGraph not initialized")
                    })?;

                let inference = engine.inference().ok_or_else(|| {
                    IrvinBaseError::new_err("Inference engine not initialized")
                })?;

                let embedder = inference
                    .embedder()
                    .map_err(|e| {
                        IrvinBaseError::new_err(format!(
                            "Failed to get embedder: {}",
                            e
                        ))
                    })?
                    .clone();

                let stats = search_index
                    .build_full_index(graph, &embedder, None)
                    .await
                    .map_err(|e| {
                        IrvinBaseError::new_err(format!(
                            "Index rebuild failed: {}",
                            e
                        ))
                    })?;

                save_index(&search_index).await.map_err(|e| {
                    IrvinBaseError::new_err(format!(
                        "Failed to persist index: {}",
                        e
                    ))
                })?;

                Ok::<SearchStats, PyErr>(stats)
            }));

            match result {
                Ok(fut) => {
                    let stats = fut.await?;
                    Python::with_gil(|py| {
                        let dict = pyo3::types::PyDict::new(py);
                        dict.set_item("chunks_indexed", stats.chunk_count)?;
                        dict.set_item("files_indexed", stats.file_count)?;
                        dict.set_item("build_time_ms", stats.build_time_ms)?;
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

    /// Check whether the search index subsystem is initialized.
    ///
    /// Returns:
    ///     True if search operations are available.
    fn is_available(&self) -> PyResult<bool> {
        Ok(self.is_available_inner())
    }

    fn __repr__(&self) -> String {
        match self.engine.search_index() {
            Some(idx) => {
                let chunks = idx.chunk_count();
                let empty_marker = if chunks == 0 { " (empty)" } else { "" };
                format!("SearchTools(chunks={}{})", chunks, empty_marker)
            }
            None => "SearchTools(not initialized)".to_string(),
        }
    }
}

/// Validate a user-supplied file path against the workspace boundary.
///
/// Rejects absolute paths, `..` components, and any path that resolves outside
/// the canonical workspace root. Returns the absolute path on success.
fn validate_workspace_path(
    workspace: &std::path::Path,
    file_path: &str,
) -> PyResult<std::path::PathBuf> {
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

    fn create_test_engine(workspace_path: &std::path::Path) -> Arc<irvin_engine::IrvinEngine> {
        let config = irvin_engine::EngineConfig::builder(workspace_path)
            .build_unchecked();
        let runtime = irvin_config::RuntimeConfig::default();
        irvin_engine::IrvinEngine::new(config, runtime).unwrap()
    }

    #[test]
    fn test_search_tools_from_engine() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SearchTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(repr.starts_with("SearchTools("));
    }

    #[test]
    fn test_search_tools_debug_impl() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SearchTools::from_engine(engine);
        let debug_str = format!("{:?}", tools);
        assert!(debug_str.contains("SearchTools"));
        assert!(debug_str.contains("available"));
    }

    #[test]
    fn test_is_available_returns_false_before_init() -> PyResult<()> {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SearchTools::from_engine(engine);
        assert!(!tools.is_available()?);
        Ok(())
    }

    #[test]
    fn test_repr_not_initialized() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SearchTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(repr.contains("not initialized"));
    }

    #[test]
    fn test_indexed_chunks_count_fails_without_index() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SearchTools::from_engine(engine);
        let result = tools.indexed_chunks_count();
        assert!(result.is_err());
    }

    #[test]
    fn test_indexed_symbols_count_fails_without_index() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SearchTools::from_engine(engine);
        let result = tools.indexed_symbols_count();
        assert!(result.is_err());
    }
}
