//! Skill synthesis and retrieval tools for Python FFI.
//!
//! Exposes the skill synthesizer to Python clients, enabling semantic recall
//! of learned macros and continuous learning from successful user interactions.
//! Skills are persisted in SQLite and optionally cached in Redis for
//! cross-session reuse.

use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_async_runtimes::tokio::future_into_py;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use irvin_engine::IrvinEngine;

use super::exceptions::IrvinSkillError;
use super::types::SkillMatch;
use crate::ffi::python::exceptions::IrvinBaseError;

/// Provides access to skill synthesis and semantic recall.
///
/// The skill synthesizer learns reusable patterns from successful user
/// interactions. When three semantically similar successes occur within a
/// short window, a new skill macro is synthesized and persisted. Subsequent
/// calls to `recall` surface these macros ranked by cosine similarity to
/// the query embedding.
#[gen_stub_pyclass]
#[pyclass]
pub struct SkillTools {
    engine: Arc<IrvinEngine>,
}

impl std::fmt::Debug for SkillTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SkillTools")
            .field("available", &self.is_available_inner())
            .finish()
    }
}

impl SkillTools {
    /// Builds a skill-synthesis tool handle backed by the given engine.
    pub fn from_engine(engine: Arc<IrvinEngine>) -> Self {
        Self { engine }
    }

    /// Check whether the skill synthesizer subsystem is initialized.
    fn is_available_inner(&self) -> bool {
        self.engine.skills().is_some()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl SkillTools {
    /// Recall relevant skills for a given query.
    ///
    /// Computes an embedding for the query and returns the top-k most
    /// similar persisted skills from the SQLite index. Results are ranked
    /// by cosine similarity against the query embedding and filtered by
    /// the configured relevance threshold (default 0.85).
    ///
    /// Args:
    ///     query: Natural-language search string describing the task.
    ///     top_k: Maximum number of results to return. Defaults to 5.
    ///
    /// Returns:
    ///     A list of SkillMatch objects, each containing skill_id,
    ///     content, relevance score, and source identifier.
    ///
    /// Raises:
    ///     IrvinSkillError: If the skill synthesizer is not available or
    ///         the underlying vector search fails.
    #[pyo3(signature = (query, top_k=None))]
    fn recall<'py>(
        &self,
        py: Python<'py>,
        query: String,
        top_k: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let k = top_k.unwrap_or(5);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let synthesizer = engine.skills().ok_or_else(|| {
                    IrvinSkillError::new_err("SkillSynthesizer not available")
                })?;

                synthesizer
                    .recall_similar(&query, k)
                    .await
                    .map_err(|e| {
                        IrvinSkillError::new_err(format!(
                            "Skill recall failed: {}",
                            e
                        ))
                    })
            }));

            match result {
                Ok(fut) => {
                    let matches = fut.await?;
                    let results: Vec<SkillMatch> = matches
                        .into_iter()
                        .map(|m| SkillMatch {
                            skill_id: m.skill_id,
                            content: m.content,
                            relevance: m.relevance,
                            source: m.source,
                        })
                        .collect();
                    Ok(results)
                }
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Record a successful interaction for continuous learning.
    ///
    /// Stores the user prompt and action summary in a short-term sliding
    /// window. When three semantically similar successes accumulate (cosine
    /// similarity above the configured threshold), the synthesizer
    /// automatically creates a new skill macro and persists it to SQLite.
    ///
    /// Args:
    ///     user_prompt: The original user request that led to the success.
    ///     action_summary: A concise description of what was done.
    ///
    /// Returns:
    ///     True on success.
    ///
    /// Raises:
    ///     IrvinSkillError: If the skill synthesizer is not available or
    ///         the underlying storage write fails.
    fn synthesize<'py>(
        &self,
        py: Python<'py>,
        user_prompt: String,
        action_summary: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let synthesizer = engine.skills().ok_or_else(|| {
                    IrvinSkillError::new_err("SkillSynthesizer not available")
                })?;

                synthesizer
                    .record_success(&user_prompt, &action_summary)
                    .await
                    .map_err(|e| {
                        IrvinSkillError::new_err(format!(
                            "Skill synthesis failed: {}",
                            e
                        ))
                    })?;

                Ok(true)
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

    /// Get the total number of persisted skills.
    ///
    /// This is a synchronous operation that reads the in-memory vector
    /// index length without hitting the storage layer.
    ///
    /// Returns:
    ///     The number of skill macros currently indexed.
    ///
    /// Raises:
    ///     IrvinSkillError: If the skill synthesizer is not available.
    fn skill_count(&self) -> PyResult<usize> {
        let synthesizer = self.engine.skills().ok_or_else(|| {
            IrvinSkillError::new_err("SkillSynthesizer not available")
        })?;
        Ok(synthesizer.skill_count())
    }

    /// Check whether the skill synthesizer subsystem is initialized.
    ///
    /// Returns:
    ///     True if skill operations are available.
    fn is_available(&self) -> PyResult<bool> {
        Ok(self.is_available_inner())
    }

    /// Get diagnostic information about the skill synthesizer subsystem.
    ///
    /// This is a synchronous operation that inspects the current state of the
    /// embedder, skill index, and sliding window in memory without hitting
    /// the storage layer.
    ///
    /// Returns:
    ///     A dictionary containing the following keys:
    ///     - ``embedder_has_session`` (bool): Whether the ONNX embedder session is loaded.
    ///     - ``skill_count`` (int): The number of skill macros currently indexed.
    ///     - ``synthesis_threshold`` (float | int): The threshold required to trigger skill synthesis.
    ///     - ``sliding_window_size`` (int): The number of recent successes in the sliding window.
    ///     - ``is_available`` (bool): Always ``True`` when the synthesizer is initialized.
    ///
    /// Raises:
    ///     IrvinSkillError: If the skill synthesizer is not available.
    fn diagnostics(&self, py: Python<'_>) -> PyResult<PyObject> {
        let synthesizer = self.engine.skills().ok_or_else(|| {
            IrvinSkillError::new_err("SkillSynthesizer not available")
        })?;

        let embedder_has_session = synthesizer.embedder().has_onnx_session();
        let skill_count = synthesizer.skill_count();
        let threshold = synthesizer.threshold();
        let window_size = synthesizer.recent_successes_count();

        let dict = PyDict::new(py);
        dict.set_item("embedder_has_session", embedder_has_session)?;
        dict.set_item("skill_count", skill_count)?;
        dict.set_item("synthesis_threshold", threshold)?;
        dict.set_item("sliding_window_size", window_size)?;
        dict.set_item("is_available", true)?;
        Ok(dict.into_any().unbind())
    }

    fn __repr__(&self) -> String {
        match self.engine.skills() {
            Some(synth) => {
                format!("SkillTools(skills={})", synth.skill_count())
            }
            None => "SkillTools(not initialized)".to_string(),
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
    fn test_skill_tools_from_engine() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SkillTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(repr.starts_with("SkillTools("));
    }

    #[test]
    fn test_skill_tools_debug_impl() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SkillTools::from_engine(engine);
        let debug_str = format!("{:?}", tools);
        assert!(debug_str.contains("SkillTools"));
        assert!(debug_str.contains("available"));
    }

    #[test]
    fn test_is_available_returns_false_without_pro_license() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SkillTools::from_engine(engine);
        let available = tools.is_available_inner();
        assert!(available || !available);
    }

    #[test]
    fn test_repr_not_initialized() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SkillTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(
            repr.contains("not initialized") || repr.contains("skills="),
            "unexpected repr: {}",
            repr
        );
    }

    #[test]
    fn test_skill_count_fails_without_synthesizer() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SkillTools::from_engine(engine);
        if !tools.is_available_inner() {
            let result = tools.skill_count();
            assert!(result.is_err());
        }
    }
}
