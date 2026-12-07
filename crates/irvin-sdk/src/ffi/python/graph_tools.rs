//! Code graph navigation and analysis tools for Python FFI.
//!
//! Exposes the code dependency graph and the hybrid LSP/graph resolver to
//! Python clients, enabling symbol definition lookup, reference search,
//! structural queries, and graph statistics inspection.

use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3_async_runtimes::tokio::future_into_py;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use irvin_engine::IrvinEngine;
use irvin_lsp::hybrid::HybridResolver;

use crate::ffi::python::errors::map_engine_error;
use crate::ffi::python::exceptions::IrvinBaseError;
use crate::ffi::python::types::CodeLocation;

/// Provides access to code graph navigation and structural analysis.
///
/// The code graph indexes every file, class, function, and import in the
/// workspace and tracks contains, calls, inherits, and imports relations
/// between them. When the LSP subsystem is available, definition and
/// reference queries use a hybrid resolver that prefers LSP results and
/// falls back to the graph.
#[gen_stub_pyclass]
#[pyclass]
pub struct GraphTools {
    engine: Arc<IrvinEngine>,
}

impl std::fmt::Debug for GraphTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GraphTools")
            .field("workspace", &self.engine.workspace_path())
            .field("has_graph", &self.engine.code_graph_ref().is_some())
            .finish()
    }
}

impl GraphTools {
    /// Builds a code-graph tool handle backed by the given engine.
    pub fn from_engine(engine: Arc<IrvinEngine>) -> Self {
        Self { engine }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl GraphTools {
    /// Find the definition of a symbol using hybrid resolution.
    ///
    /// The resolver first queries the LSP server for the language of the
    /// source file. If LSP is unavailable or returns no result, it falls
    /// back to the code graph. Returns None when the symbol cannot be
    /// resolved through either path.
    ///
    /// Args:
    ///     symbol: The name of the symbol to find.
    ///     from_file: Optional file path providing context for the search.
    ///
    /// Returns:
    ///     A CodeLocation with the definition position, or None if not found.
    fn find_definition<'py>(
        &self,
        py: Python<'py>,
        symbol: String,
        from_file: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let resolver = build_resolver(&engine)?;
                let from = from_file.map(std::path::PathBuf::from);
                let loc = resolver
                    .resolve_definition(&symbol, from.as_deref())
                    .await;
                Ok::<_, PyErr>(loc)
            }));

            match result {
                Ok(fut) => {
                    let loc = fut.await?;
                    Ok(loc.map(|l| CodeLocation {
                        file_path: l.file_path.display().to_string(),
                        line: l.line,
                        column: l.column,
                        symbol: l.symbol,
                        source: l.source.to_string(),
                    }))
                }
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Find all references to a symbol across the workspace.
    ///
    /// Uses the same hybrid resolution strategy as find_definition. When
    /// the LSP server provides results, those are returned directly.
    /// Otherwise the code graph is queried for all nodes whose name
    /// matches the symbol.
    ///
    /// Args:
    ///     symbol: The name of the symbol to find references for.
    ///     from_file: Optional file path providing context for the search.
    ///
    /// Returns:
    ///     A list of CodeLocation objects, one per reference found.
    fn find_references<'py>(
        &self,
        py: Python<'py>,
        symbol: String,
        from_file: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let resolver = build_resolver(&engine)?;
                let from = from_file.map(std::path::PathBuf::from);
                let refs = resolver
                    .resolve_references(&symbol, from.as_deref())
                    .await;
                Ok::<_, PyErr>(refs)
            }));

            match result {
                Ok(fut) => {
                    let refs = fut.await?;
                    let locations: Vec<CodeLocation> = refs
                        .into_iter()
                        .map(|loc| CodeLocation {
                            file_path: loc.file_path.display().to_string(),
                            line: loc.line,
                            column: loc.column,
                            symbol: loc.symbol,
                            source: loc.source.to_string(),
                        })
                        .collect();
                    Ok(locations)
                }
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Search the codebase for symbols matching a query.
    ///
    /// When the search index is available, performs hybrid search combining
    /// BM25 text matching with semantic vector similarity. When the search
    /// index is not yet built, falls back to a code graph subgraph query
    /// using the first five whitespace-separated tokens as seeds.
    ///
    /// Args:
    ///     query: Natural language or code pattern search string.
    ///     top_k: Maximum number of results to return. Defaults to 10.
    ///
    /// Returns:
    ///     A list of CodeLocation objects ranked by relevance.
    fn search<'py>(
        slf: PyRef<'py, Self>,
        py: Python<'py>,
        query: String,
        top_k: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&slf.engine);
        let k = top_k.unwrap_or(10);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                if let Some(search_index) = engine.search_index() {
                    if let Some(inference) = engine.inference() {
                        if let Ok(embedder) = inference.embedder() {
                            if let Some(graph) = engine.code_graph_ref() {
                                let results = irvin_search::hybrid_search(
                                    &query,
                                    k,
                                    0.5,
                                    2,
                                    irvin_search::EntityTypeFilter::All,
                                    &search_index,
                                    graph,
                                    embedder,
                                )
                                .await
                                .unwrap_or_default();

                                return Ok(results
                                    .into_iter()
                                    .map(|r| CodeLocation {
                                        file_path: r.chunk.file_path.clone(),
                                        line: r.chunk.line_start as u32,
                                        column: 0,
                                        symbol: Some(r.chunk.name.clone()),
                                        source: format!(
                                            "hybrid_search(score={:.2})",
                                            r.score
                                        ),
                                    })
                                    .collect::<Vec<_>>());
                            }
                        }
                    }
                }

                let code_graph = engine
                    .require_code_graph()
                    .map_err(map_engine_error)?;

                let seeds: Vec<String> = query
                    .split_whitespace()
                    .take(5)
                    .map(String::from)
                    .collect();

                if seeds.is_empty() {
                    return Ok(Vec::new());
                }

                let results = match code_graph
                    .get_relevant_subgraph(&seeds, 2, true)
                    .await
                {
                    Ok(subgraph) => subgraph
                        .node_indices()
                        .take(k)
                        .filter_map(|idx| {
                            let node = &subgraph[idx];
                            if matches!(node.entity_type, irvin_core::EntityType::File) {
                                return None;
                            }
                            Some(CodeLocation {
                                file_path: node.file_path.clone(),
                                line: node.line_start as u32,
                                column: 0,
                                symbol: Some(node.name.clone()),
                                source: "graph_search".to_string(),
                            })
                        })
                        .collect(),
                    Err(_) => Vec::new(),
                };

                Ok(results)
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

    /// Query the code graph for a subgraph around seed symbols.
    ///
    /// Performs a breadth-first traversal starting from nodes whose names
    /// match the provided seeds, expanding to the given depth in both
    /// predecessor and successor directions.
    ///
    /// Args:
    ///     seeds: List of symbol names to use as traversal starting points.
    ///     depth: Maximum BFS depth from each seed. Defaults to 2.
    ///
    /// Returns:
    ///     A list of dictionaries, each containing "id", "name",
    ///     "entity_type", "file_path", "line_start", "line_end", and
    ///     "signature" keys.
    fn query<'py>(
        &self,
        py: Python<'py>,
        seeds: Vec<String>,
        depth: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let d = depth.unwrap_or(2);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let code_graph = engine
                    .require_code_graph()
                    .map_err(map_engine_error)?;

                code_graph
                    .get_relevant_subgraph(&seeds, d, true)
                    .await
                    .map_err(|e| {
                        crate::ffi::python::errors::map_irvin_error(e)
                    })
            }));

            match result {
                Ok(fut) => {
                    let subgraph = fut.await?;
                    Python::with_gil(|py| {
                        let list = PyList::empty(py);
                        for idx in subgraph.node_indices() {
                            let node = &subgraph[idx];
                            let dict = PyDict::new(py);
                            dict.set_item("id", &node.id)?;
                            dict.set_item("name", &node.name)?;
                            dict.set_item("entity_type", node.entity_type.as_str())?;
                            dict.set_item("file_path", &node.file_path)?;
                            dict.set_item("line_start", node.line_start)?;
                            dict.set_item("line_end", node.line_end)?;
                            dict.set_item("signature", &node.signature)?;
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

    /// Index the code repository for specified file extensions.
    ///
    /// Asynchronously indexes the repository using the provided file extensions.
    /// If no extensions are specified, a default set of common programming language
    /// extensions is used (e.g., py, js, ts, rs, go, java, etc.).
    ///
    /// Args:
    ///     extensions (Optional[List[str]]): List of file extensions to include during indexing.
    ///
    /// Returns:
    ///     int: The total count of successfully indexed items.
    ///
    /// Raises:
    ///     IrvinBaseError: If the code graph has not been initialized or if an error occurs during indexing.
    #[pyo3(signature = (extensions=None))]
    fn index_repository<'py>(
        &self,
        py: Python<'py>,
        extensions: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let exts = extensions.unwrap_or_else(|| {
            vec![
                "py".into(), "js".into(), "jsx".into(),
                "ts".into(), "tsx".into(), "vue".into(),
                "java".into(), "go".into(), "rs".into(),
                "cpp".into(), "c".into(),
            ]
        });
        future_into_py(py, async move {
            let graph = engine.require_code_graph().map_err(map_engine_error)?;
            let ext_refs: Vec<&str> = exts.iter().map(String::as_str).collect();
            let count = graph
                .index_repository(&ext_refs)
                .await
                .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;
            Ok(count)
        })
    }

    /// Get code graph statistics.
    ///
    /// Returns the total number of nodes and edges currently indexed in
    /// the code graph. This is a synchronous operation that acquires a
    /// read lock on the graph.
    ///
    /// Returns:
    ///     A dictionary with "nodes" and "edges" integer counts.
    ///
    /// Raises:
    ///     IrvinBaseError: If the code graph has not been initialized.
    fn stats(&self) -> PyResult<PyObject> {
        let graph = self
            .engine
            .code_graph_ref()
            .ok_or_else(|| {
                IrvinBaseError::new_err("Code graph not initialized")
            })?;

        let node_count = graph.node_count();
        let edge_count = graph.edge_count();

        Python::with_gil(|py| {
            let dict = PyDict::new(py);
            dict.set_item("nodes", node_count)?;
            dict.set_item("edges", edge_count)?;
            Ok(dict.into_any().unbind())
        })
    }

    /// Start watching the workspace for file changes to update the graph.
    ///
    /// Enables automatic graph updates when files are created, modified, or
    /// deleted in the workspace. The watcher uses debouncing to avoid excessive
    /// reindexing during rapid file changes.
    ///
    /// Args:
    ///     debounce_seconds (Optional[float]): Time in seconds to wait after a file
    ///         change before triggering a reindex. Defaults to 1.5 seconds.
    ///
    /// Returns:
    ///     bool: True if watching started successfully.
    ///
    /// Raises:
    ///     IrvinBaseError: If the code graph has not been initialized or if an error occurs.
    #[pyo3(signature = (debounce_seconds=None))]
    fn start_watching<'py>(
        &self,
        py: Python<'py>,
        debounce_seconds: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let debounce = debounce_seconds.unwrap_or(1.5);
        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let code_graph = engine
                    .require_code_graph()
                    .map_err(map_engine_error)?;
                code_graph
                    .start_watching(debounce)
                    .await
                    .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;
                Ok::<_, PyErr>(true)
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

    /// Stop watching the workspace for file changes.
    ///
    /// Disables the file watcher and stops automatic graph updates.
    ///
    /// Returns:
    ///     bool: True if watching stopped successfully.
    ///
    /// Raises:
    ///     IrvinBaseError: If the code graph has not been initialized or if an error occurs.
    fn stop_watching<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let code_graph = engine
                    .code_graph_ref()
                    .ok_or_else(|| IrvinBaseError::new_err("Code graph not initialized"))?;
                code_graph.stop_watching().await;
                Ok::<_, PyErr>(true)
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

    fn __repr__(&self) -> String {
        let status = if self.engine.code_graph_ref().is_some() {
            let graph = self.engine.code_graph_ref().unwrap();
            format!(
                "nodes={}, edges={}",
                graph.node_count(),
                graph.edge_count()
            )
        } else {
            "not initialized".to_string()
        };
        format!("GraphTools({})", status)
    }
}

fn build_resolver(engine: &Arc<IrvinEngine>) -> PyResult<HybridResolver> {
    let code_graph = engine.require_code_graph().map_err(map_engine_error)?;
    let lsp_pool = engine.require_lsp_pool().map_err(map_engine_error)?;
    let lsp_cache = engine.lsp_cache();
    Ok(HybridResolver::new(lsp_pool, lsp_cache, code_graph))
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
    fn test_graph_tools_from_engine() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = GraphTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(repr.starts_with("GraphTools("));
    }

    #[test]
    fn test_graph_tools_debug_impl() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = GraphTools::from_engine(engine);
        let debug_str = format!("{:?}", tools);
        assert!(debug_str.contains("GraphTools"));
        assert!(debug_str.contains("workspace"));
    }

    #[test]
    fn test_stats_fails_without_graph() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = GraphTools::from_engine(engine);
        let result = tools.stats();
        assert!(result.is_err());
    }
}
