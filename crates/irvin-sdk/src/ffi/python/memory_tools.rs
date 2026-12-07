//! Memory indexer tools for Python FFI.
//!
//! Exposes long-term memory operations to Python clients, enabling semantic
//! indexing of notes, preferences, and corrections, plus similarity-based
//! retrieval for prompt augmentation.

use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::path::PathBuf;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3_async_runtimes::tokio::future_into_py;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use irvin_engine::IrvinEngine;
use irvin_memory::{MemoryPriority, MemoryScope, DEFAULT_AGENT_ID};

use crate::ffi::python::errors::{map_anyhow_error, map_irvin_error};
use crate::ffi::python::exceptions::IrvinBaseError;
use irvin_core::IrvinError;

/// Provides access to long-term memory indexing and retrieval.
///
/// The memory subsystem stores semantic embeddings of user preferences,
/// rejected changes, healer fixes, and explicit notes. Entries are ranked
/// by priority (critical, high, normal, low) and retrieved via cosine
/// similarity against a query embedding.
#[gen_stub_pyclass]
#[pyclass]
pub struct MemoryTools {
    engine: Arc<IrvinEngine>,
}

impl std::fmt::Debug for MemoryTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryTools")
            .field("available", &self.is_available_inner())
            .field(
                "active_count",
                &self
                    .engine
                    .memory_ref()
                    .map(|m| m.active_count()),
            )
            .finish()
    }
}

impl MemoryTools {
    /// Builds a memory tool handle backed by the given engine.
    pub fn from_engine(engine: Arc<IrvinEngine>) -> Self {
        Self { engine }
    }

    /// Check whether the memory indexer subsystem is initialized.
    fn is_available_inner(&self) -> bool {
        self.engine.memory_ref().is_some()
    }
}

/// Parse a priority string into the memory subsystem enum.
fn parse_memory_priority(priority: &str) -> MemoryPriority {
    match priority.to_lowercase().as_str() {
        "critical" => MemoryPriority::Critical,
        "high" => MemoryPriority::High,
        "low" => MemoryPriority::Low,
        _ => MemoryPriority::Normal,
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl MemoryTools {
    /// Index a piece of content into long-term memory.
    ///
    /// The embedding is computed automatically by the engine's sentence
    /// embedder and persisted to the SQLite backend. The entry becomes
    /// available for semantic search immediately.
    ///
    /// Args:
    ///     content: The text to remember.
    ///     priority: One of "low", "normal", "high", or "critical".
    ///         Defaults to "normal". Critical entries bypass the similarity
    ///         threshold during retrieval.
    ///     tags: Optional list of string tags for categorization.
    ///     explanation: Optional human-readable explanation of why this
    ///         memory was created.
    ///
    /// Returns:
    ///     True on success.
    ///
    /// Raises:
    ///     IrvinBaseError: If the memory indexer is not initialized or
    ///         the embedding computation fails.
    #[pyo3(signature = (content, priority="normal", tags=None, explanation=None))]
    fn index<'py>(
        &self,
        py: Python<'py>,
        content: String,
        priority: &str,
        tags: Option<Vec<String>>,
        explanation: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let mem_priority = parse_memory_priority(priority);
        let tag_list = tags.unwrap_or_default();

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let indexer = engine.memory_ref().ok_or_else(|| {
                    map_irvin_error(IrvinError::config(
                        "Memory indexer not available",
                    ))
                })?;

                let mut scope = MemoryScope::global();
                for tag in &tag_list {
                    if let Some(file) = tag.strip_prefix("file:") {
                        scope.file_paths.push(PathBuf::from(file));
                    }
                    if let Some(symbol) = tag.strip_prefix("symbol:") {
                        scope.symbols.insert(symbol.to_string());
                    }
                }

                let entry = irvin_memory::MemoryEntry::from_note(
                    content,
                    DEFAULT_AGENT_ID,
                    scope,
                    mem_priority,
                    tag_list,
                    explanation,
                );

                indexer
                    .index(entry)
                    .await
                    .map_err(|e| map_anyhow_error(e.into()))?;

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

    /// Search long-term memory by semantic similarity.
    ///
    /// Computes an embedding for the query and returns the top-k most
    /// similar entries, filtered by optional file path scope. Entries are
    /// ranked by a combined score of cosine similarity, priority weight,
    /// and recency.
    ///
    /// Args:
    ///     query: Natural-language search string.
    ///     top_k: Maximum number of results to return. Defaults to 10.
    ///     file_path: Optional file path to scope the search. When
    ///         provided, only entries associated with this file are
    ///         returned.
    ///
    /// Returns:
    ///     A list of dictionaries, each containing "id", "content",
    ///     "priority", "tags", "created_at", "last_accessed",
    ///     "access_count", "agent_id", and "explanation".
    ///
    /// Raises:
    ///     IrvinBaseError: If the memory indexer is not initialized.
    #[pyo3(signature = (query, top_k=None, file_path=None))]
    fn search<'py>(
        &self,
        py: Python<'py>,
        query: String,
        top_k: Option<usize>,
        file_path: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let k = top_k.unwrap_or(10);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let indexer = engine.memory_ref().ok_or_else(|| {
                    map_irvin_error(IrvinError::config(
                        "Memory indexer not available",
                    ))
                })?;

                indexer
                    .search(&query, file_path.as_deref(), &[], k)
                    .await
                    .map_err(|e| map_anyhow_error(e.into()))
            }));

            match result {
                Ok(fut) => {
                    let entries = fut.await?;
                    Python::with_gil(|py| {
                        let list = PyList::empty(py);
                        for entry in entries {
                            let dict = PyDict::new(py);
                            dict.set_item("id", &entry.id)?;
                            dict.set_item("content", &entry.content)?;
                            dict.set_item(
                                "priority",
                                entry.priority.to_string(),
                            )?;
                            dict.set_item("tags", &entry.tags)?;
                            dict.set_item("created_at", entry.created_at)?;
                            dict.set_item(
                                "last_accessed",
                                entry.last_accessed,
                            )?;
                            dict.set_item(
                                "access_count",
                                entry.access_count,
                            )?;
                            dict.set_item("agent_id", &entry.agent_id)?;
                            dict.set_item(
                                "explanation",
                                entry.explanation.as_deref(),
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

    /// Get memory indexer statistics.
    ///
    /// This is a synchronous operation that reads the in-memory stats
    /// without hitting the storage layer.
    ///
    /// Returns:
    ///     A dictionary with keys "memory_count", "memory_inactive", and
    ///     "total_accesses".
    ///
    /// Raises:
    ///     IrvinBaseError: If the memory indexer is not initialized.
    fn stats(&self) -> PyResult<PyObject> {
        let indexer = self.engine.memory_ref().ok_or_else(|| {
            IrvinBaseError::new_err("Memory indexer not available")
        })?;

        let index_stats = indexer.stats();

        Python::with_gil(|py| {
            let dict = PyDict::new(py);
            dict.set_item("memory_count", index_stats.active_count)?;
            dict.set_item("memory_inactive", index_stats.inactive_count)?;
            dict.set_item("total_accesses", index_stats.total_accesses)?;
            Ok(dict.into_any().unbind())
        })
    }

    /// Remove all entries from the memory index.
    ///
    /// This is a destructive operation that clears both the in-memory
    /// cache and the persisted SQLite store. Use with caution.
    ///
    /// Returns:
    ///     True on success.
    ///
    /// Raises:
    ///     IrvinBaseError: If the memory indexer is not initialized or
    ///         the clear operation fails.
    fn clear_all<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let indexer = engine.memory_ref().ok_or_else(|| {
                    map_irvin_error(IrvinError::config(
                        "Memory indexer not available",
                    ))
                })?;

                indexer
                    .clear()
                    .await
                    .map_err(|e| map_anyhow_error(e.into()))?;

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

    /// Check whether the memory indexer subsystem is initialized.
    ///
    /// Returns:
    ///     True if memory operations are available.
    fn is_available(&self) -> PyResult<bool> {
        Ok(self.is_available_inner())
    }

    fn __repr__(&self) -> String {
        match self.engine.memory_ref() {
            Some(indexer) => format!(
                "MemoryTools(entries={})",
                indexer.active_count()
            ),
            None => "MemoryTools(not initialized)".to_string(),
        }
    }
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
    fn test_memory_tools_from_engine() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = MemoryTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(repr.starts_with("MemoryTools("));
    }

    #[test]
    fn test_memory_tools_debug_impl() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = MemoryTools::from_engine(engine);
        let debug_str = format!("{:?}", tools);
        assert!(debug_str.contains("MemoryTools"));
        assert!(debug_str.contains("available"));
    }

    #[test]
    fn test_is_available_returns_false_before_init() -> PyResult<()> {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = MemoryTools::from_engine(engine);
        assert!(!tools.is_available()?);
        Ok(())
    }

    #[test]
    fn test_repr_not_initialized() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = MemoryTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(repr.contains("not initialized"));
    }

    #[test]
    fn test_parse_memory_priority_all_variants() {
        assert_eq!(
            parse_memory_priority("critical"),
            MemoryPriority::Critical
        );
        assert_eq!(
            parse_memory_priority("CRITICAL"),
            MemoryPriority::Critical
        );
        assert_eq!(parse_memory_priority("high"), MemoryPriority::High);
        assert_eq!(parse_memory_priority("low"), MemoryPriority::Low);
        assert_eq!(
            parse_memory_priority("normal"),
            MemoryPriority::Normal
        );
        assert_eq!(
            parse_memory_priority("unknown"),
            MemoryPriority::Normal
        );
        assert_eq!(parse_memory_priority(""), MemoryPriority::Normal);
    }
}
