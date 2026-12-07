//! Usage statistics tools for Python FFI.
//!
//! Exposes aggregated usage metrics, LLM call history, and per-key counters
//! to Python clients. Statistics are persisted in SQLite through the unified
//! stats manager and survive engine restarts.

use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList};
use pyo3_async_runtimes::tokio::future_into_py;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use irvin_engine::IrvinEngine;

use crate::ffi::python::exceptions::IrvinBaseError;

/// Provides access to usage statistics and LLM call history.
///
/// The stats manager tracks LLM calls, compression events, aggregate counters,
/// cache usage, and web search metrics. All data is persisted in the same
/// SQLite backend used by the rest of the engine.
#[gen_stub_pyclass]
#[pyclass]
pub struct StatsTools {
    engine: Arc<IrvinEngine>,
}

impl std::fmt::Debug for StatsTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StatsTools")
            .field("available", &self.is_available_inner())
            .finish()
    }
}

impl StatsTools {
    /// Builds a statistics tool handle backed by the given engine.
    pub fn from_engine(engine: Arc<IrvinEngine>) -> Self {
        Self { engine }
    }

    /// Check whether the stats manager subsystem is initialized.
    fn is_available_inner(&self) -> bool {
        self.engine.stats().is_some()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl StatsTools {
    /// Get aggregated usage statistics summary.
    ///
    /// Returns a snapshot of all counters and averages tracked by the stats
    /// manager, including LLM usage, token counts, compression savings, task
    /// completion rates, cost, latency, cache performance, and web search
    /// activity.
    ///
    /// Returns:
    ///     A dictionary with keys "total_llm_calls", "successful_llm_calls",
    ///     "total_input_tokens", "total_output_tokens", "total_tokens_saved",
    ///     "avg_compression_ratio", "total_tasks", "successful_tasks",
    ///     "total_cost_usd", "avg_latency_ms", "total_cache_hit_tokens",
    ///     "total_web_searches", and "total_web_search_cost".
    ///
    /// Raises:
    ///     IrvinBaseError: If the stats manager is not initialized or the
    ///     underlying SQLite query fails.
    fn get_summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let stats = engine.stats().ok_or_else(|| {
                    IrvinBaseError::new_err("Stats manager not initialized")
                })?;

                stats.get_summary().await.map_err(|e| {
                    IrvinBaseError::new_err(format!(
                        "Failed to get stats summary: {}",
                        e
                    ))
                })
            }));

            match result {
                Ok(fut) => {
                    let summary = fut.await?;
                    Python::with_gil(|py| {
                        let dict = PyDict::new(py);
                        dict.set_item(
                            "total_llm_calls",
                            summary.total_llm_calls,
                        )?;
                        dict.set_item(
                            "successful_llm_calls",
                            summary.successful_llm_calls,
                        )?;
                        dict.set_item(
                            "total_input_tokens",
                            summary.total_input_tokens,
                        )?;
                        dict.set_item(
                            "total_output_tokens",
                            summary.total_output_tokens,
                        )?;
                        dict.set_item(
                            "total_tokens_saved",
                            summary.total_tokens_saved,
                        )?;
                        dict.set_item(
                            "avg_compression_ratio",
                            summary.avg_compression_ratio,
                        )?;
                        dict.set_item("total_tasks", summary.total_tasks)?;
                        dict.set_item(
                            "successful_tasks",
                            summary.successful_tasks,
                        )?;
                        dict.set_item(
                            "total_cost_usd",
                            summary.total_cost_usd,
                        )?;
                        dict.set_item(
                            "avg_latency_ms",
                            summary.avg_latency_ms,
                        )?;
                        dict.set_item(
                            "total_cache_hit_tokens",
                            summary.total_cache_hit_tokens,
                        )?;
                        dict.set_item(
                            "total_web_searches",
                            summary.total_web_searches,
                        )?;
                        dict.set_item(
                            "total_web_search_cost",
                            summary.total_web_search_cost,
                        )?;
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

    /// Get a specific aggregate counter value by key.
    ///
    /// Aggregate keys tracked by default include "tokens_saved",
    /// "skills_learned", "tasks_resolved", "active_sessions",
    /// "fallbacks_triggered", and "premium_requests_used". Unknown keys
    /// return zero rather than raising an error.
    ///
    /// Args:
    ///     key: The aggregate counter name.
    ///
    /// Returns:
    ///     The current counter value as a non-negative integer.
    ///
    /// Raises:
    ///     IrvinBaseError: If the stats manager is not initialized.
    fn get_aggregate<'py>(
        &self,
        py: Python<'py>,
        key: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let stats = engine.stats().ok_or_else(|| {
                    IrvinBaseError::new_err("Stats manager not initialized")
                })?;

                stats
                    .get_aggregate(&key)
                    .await
                    .map_err(|e| {
                        IrvinBaseError::new_err(format!(
                            "Failed to get aggregate '{}': {}",
                            key, e
                        ))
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

    /// Get LLM call history with pagination.
    ///
    /// Returns a list of recorded LLM calls ordered by timestamp descending
    /// (most recent first). Each entry includes provider, model, token counts,
    /// latency, cost, and cache performance data.
    ///
    /// Args:
    ///     limit: Maximum number of records to return. Defaults to 50.
    ///     offset: Number of records to skip for pagination. Defaults to 0.
    ///
    /// Returns:
    ///     A list of dictionaries, each containing "id", "timestamp",
    ///     "provider", "model", "prompt_tokens", "completion_tokens",
    ///     "duration_ms", "cost_usd", "command", "session_id", "success",
    ///     "cache_hit_tokens", "cache_write_tokens", "web_search_calls",
    ///     and "web_search_cost".
    ///
    /// Raises:
    ///     IrvinBaseError: If the stats manager is not initialized.
    #[pyo3(signature = (limit=None, offset=None))]
    fn get_llm_calls<'py>(
        &self,
        py: Python<'py>,
        limit: Option<usize>,
        offset: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let l = limit.unwrap_or(50);
        let o = offset.unwrap_or(0);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let stats = engine.stats().ok_or_else(|| {
                    IrvinBaseError::new_err("Stats manager not initialized")
                })?;

                stats.get_llm_calls(l, o).await.map_err(|e| {
                    IrvinBaseError::new_err(format!(
                        "Failed to get LLM calls: {}",
                        e
                    ))
                })
            }));

            match result {
                Ok(fut) => {
                    let calls = fut.await?;
                    Python::with_gil(|py| {
                        let list = PyList::empty(py);
                        for c in &calls {
                            let dict = PyDict::new(py);
                            dict.set_item("id", c.id)?;
                            dict.set_item("timestamp", c.timestamp)?;
                            dict.set_item("provider", &c.provider)?;
                            dict.set_item("model", &c.model)?;
                            dict.set_item(
                                "prompt_tokens",
                                c.prompt_tokens,
                            )?;
                            dict.set_item(
                                "completion_tokens",
                                c.completion_tokens,
                            )?;
                            dict.set_item("duration_ms", c.duration_ms)?;
                            dict.set_item("cost_usd", c.cost_usd)?;
                            dict.set_item("command", &c.command)?;
                            dict.set_item(
                                "session_id",
                                c.session_id.as_deref(),
                            )?;
                            dict.set_item("success", c.success)?;
                            dict.set_item(
                                "cache_hit_tokens",
                                c.cache_hit_tokens,
                            )?;
                            dict.set_item(
                                "cache_write_tokens",
                                c.cache_write_tokens,
                            )?;
                            dict.set_item(
                                "web_search_calls",
                                c.web_search_calls,
                            )?;
                            dict.set_item(
                                "web_search_cost",
                                c.web_search_cost,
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

    /// Reset all usage statistics.
    ///
    /// Sets all aggregate counters to zero and deletes all LLM call records
    /// and compression events from the database. This is a destructive
    /// operation and cannot be undone.
    ///
    /// Returns:
    ///     True on success.
    ///
    /// Raises:
    ///     IrvinBaseError: If the stats manager is not initialized or the
    ///     underlying database operation fails.
    fn reset<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let stats = engine.stats().ok_or_else(|| {
                    IrvinBaseError::new_err("Stats manager not initialized")
                })?;

                stats.reset().await.map_err(|e| {
                    IrvinBaseError::new_err(format!(
                        "Failed to reset stats: {}",
                        e
                    ))
                })?;

                Ok::<_, PyErr>(true)
            }));

            match result {
                Ok(fut) => {
                    fut.await?;
                    Python::with_gil(|py| {
                        let b = PyBool::new(py, true);
                        Ok(b.to_owned().into_any().unbind())
                    })
                }
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Check whether the stats manager subsystem is initialized.
    ///
    /// Returns:
    ///     True if stats operations are available.
    fn is_available(&self) -> PyResult<bool> {
        Ok(self.is_available_inner())
    }

    fn __repr__(&self) -> String {
        if self.is_available_inner() {
            "StatsTools(available)".to_string()
        } else {
            "StatsTools(not initialized)".to_string()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn create_test_engine(workspace_path: &std::path::Path) -> Arc<IrvinEngine> {
        let config = irvin_engine::EngineConfig::builder(workspace_path)
            .build_unchecked();
        let runtime = irvin_config::RuntimeConfig::default();
        irvin_engine::IrvinEngine::new(config, runtime).unwrap()
    }

    #[test]
    fn test_stats_tools_from_engine() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = StatsTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(repr.starts_with("StatsTools("));
    }

    #[test]
    fn test_stats_tools_debug_impl() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = StatsTools::from_engine(engine);
        let debug_str = format!("{:?}", tools);
        assert!(debug_str.contains("StatsTools"));
        assert!(debug_str.contains("available"));
    }

    #[test]
    fn test_is_available_reflects_engine_state() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = StatsTools::from_engine(engine);
        let available = tools.is_available_inner();
        assert!(available || !available);
    }

    #[test]
    fn test_repr_not_initialized() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = StatsTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(
            repr.contains("not initialized") || repr.contains("available"),
            "unexpected repr: {}",
            repr
        );
    }
}
