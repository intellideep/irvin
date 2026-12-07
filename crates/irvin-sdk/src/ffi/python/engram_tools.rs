//! Engram tools for Python FFI.
//!
//! Exposes biological memory operations to Python clients, enabling storage,
//! recall, decay, and feedback application for episodic, semantic, and
//! procedural memories.

use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3_async_runtimes::tokio::future_into_py;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use crate::ffi::python::exceptions::IrvinBaseError;
use irvin_engram::{Engram, FeedbackLoop, FeedbackSignal};

/// Provides access to biological memory operations.
///
/// The engram system implements Ebbinghaus decay curves, emotional valence
/// tracking, and automatic consolidation cycles. Memories are classified
/// as episodic (events), semantic (facts), or procedural (skills).
#[gen_stub_pyclass]
#[pyclass]
pub struct EngramTools {
    engine: Arc<irvin_engine::IrvinEngine>,
}

impl std::fmt::Debug for EngramTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngramTools")
            .field("available", &self.is_available_inner())
            .finish()
    }
}

impl EngramTools {
    /// Builds an engram tool handle backed by the given engine.
    pub fn from_engine(engine: Arc<irvin_engine::IrvinEngine>) -> Self {
        Self { engine }
    }

    fn is_available_inner(&self) -> bool {
        self.engine.engram_ref().flatten().is_some()
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl EngramTools {
    /// Store a new episodic engram in biological memory.
    ///
    /// Creates an episodic memory with the specified emotional valence and
    /// biological importance. The content is automatically embedded for
    /// semantic similarity search during recall operations.
    ///
    /// Args:
    ///     content: The memory content to store.
    ///     valence: Emotional valence from -1.0 (negative) to 1.0 (positive).
    ///     importance: Biological importance from 0.0 (forgettable) to 1.0 (critical).
    ///     tags: Optional list of context tags for categorization.
    ///
    /// Returns:
    ///     The UUID of the stored engram.
    ///
    /// Raises:
    ///     IrvinBaseError: If the engram store or embedder is unavailable.
    #[pyo3(signature = (content, valence, importance, tags=None))]
    fn store<'py>(
        &self,
        py: Python<'py>,
        content: String,
        valence: f32,
        importance: f32,
        tags: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let engram_store = engine
                    .engram_ref()
                    .flatten()
                    .ok_or_else(|| {
                        IrvinBaseError::new_err("Engram store not initialized")
                    })?;

                let inference = engine.inference().ok_or_else(|| {
                    IrvinBaseError::new_err("Inference engine not initialized")
                })?;

                let embedder = inference
                    .embedder()
                    .map_err(|e| {
                        IrvinBaseError::new_err(format!("Embedder not available: {}", e))
                    })?
                    .clone();

                let embedding = embedder
                    .encode_single(&content)
                    .await
                    .map_err(|e| {
                        IrvinBaseError::new_err(format!(
                            "Failed to compute embedding: {}",
                            e
                        ))
                    })?
                    .to_vec();

                let mut engram = Engram::new_episodic(content, embedding);
                engram.emotional.valence = valence.clamp(-1.0, 1.0);
                engram.biological.importance = importance.clamp(0.0, 1.0);

                if let Some(t) = tags {
                    engram.metadata.context_tags = t;
                }

                engram_store.store(engram.clone()).await.map_err(|e| {
                    IrvinBaseError::new_err(format!("Failed to store engram: {}", e))
                })?;

                Ok(engram.id.to_string())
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

    /// Recall engrams based on semantic similarity and emotional context.
    ///
    /// Searches for memories matching the query, optionally filtered by
    /// emotional valence. Results are ranked by biological importance and
    /// consolidation confidence.
    ///
    /// Args:
    ///     query: Search query string.
    ///     top_k: Maximum number of results to return. Defaults to 10.
    ///     emotional_context: Optional valence filter. Only memories within
    ///         0.5 of this value are returned.
    ///
    /// Returns:
    ///     A list of dictionaries, each containing:
    ///     - id: UUID of the engram
    ///     - content: Memory text
    ///     - valence: Emotional valence (-1.0 to 1.0)
    ///     - importance: Biological importance (0.0 to 1.0)
    ///     - memory_type: "Episodic", "Semantic", or "Procedural"
    ///     - confidence: Consolidation confidence (0.0 to 1.0)
    ///     - created_at: Unix timestamp
    ///     - tags: List of context tags
    ///
    /// Raises:
    ///     IrvinBaseError: If the engram store is unavailable.
    #[pyo3(signature = (query, top_k=None, emotional_context=None))]
    fn recall<'py>(
        &self,
        py: Python<'py>,
        query: String,
        top_k: Option<usize>,
        emotional_context: Option<f32>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let k = top_k.unwrap_or(10);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let engram_store = engine
                    .engram_ref()
                    .flatten()
                    .ok_or_else(|| {
                        IrvinBaseError::new_err("Engram store not initialized")
                    })?;

                let recall_result = engram_store
                    .recall_for_llm(&query, None, k, emotional_context.is_some())
                    .await
                    .map_err(|e| {
                        IrvinBaseError::new_err(format!("Failed to recall engrams: {}", e))
                    })?;

                let mut memories = recall_result.active_memories;

                if let Some(emotional_filter) = emotional_context {
                    memories.retain(|m| (m.emotional.valence - emotional_filter).abs() < 0.5);
                }

                Ok::<Vec<irvin_engram::Engram>, PyErr>(memories)
            }));

            match result {
                Ok(fut) => {
                    let memories = fut.await?;
                    Python::with_gil(|py| {
                        let py_list = PyList::empty(py);
                        for m in memories {
                            let dict = PyDict::new(py);
                            dict.set_item("id", m.id.to_string())?;
                            dict.set_item("content", &m.content)?;
                            dict.set_item("valence", m.emotional.valence)?;
                            dict.set_item("importance", m.biological.importance)?;
                            dict.set_item(
                                "memory_type",
                                format!("{:?}", m.biological.memory_type),
                            )?;
                            dict.set_item("confidence", m.consolidation.confidence)?;
                            dict.set_item("created_at", m.metadata.created_at.timestamp())?;
                            dict.set_item("tags", &m.metadata.context_tags)?;
                            py_list.append(dict)?;
                        }
                        Ok(py_list.into_any().unbind())
                    })
                }
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Apply Ebbinghaus decay curve to all unconsolidated engrams.
    ///
    /// Reduces the biological importance of memories according to the decay
    /// factor. Lower factors cause more aggressive forgetting.
    ///
    /// Args:
    ///     factor: Decay factor from 0.0 (complete forgetting) to 1.0 (no decay).
    ///
    /// Returns:
    ///     The number of engrams affected by the decay operation.
    ///
    /// Raises:
    ///     IrvinBaseError: If the engram store is unavailable.
    fn apply_decay<'py>(
        &self,
        py: Python<'py>,
        factor: f32,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let decay_factor = factor.clamp(0.0, 1.0) as f64;

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let engram_store = engine
                    .engram_ref()
                    .flatten()
                    .ok_or_else(|| {
                        IrvinBaseError::new_err("Engram store not initialized")
                    })?;

                let count = engram_store
                    .apply_decay(decay_factor)
                    .await
                    .map_err(|e| {
                        IrvinBaseError::new_err(format!("Failed to apply decay: {}", e))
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

    /// Apply feedback to reinforce or weaken an engram.
    ///
    /// Updates the biological importance, emotional valence, and decay rate
    /// based on the feedback signal. Positive feedback increases importance
    /// and slows decay; negative feedback does the opposite.
    ///
    /// Args:
    ///     engram_id: UUID of the engram to update.
    ///     feedback_type: One of "positive", "negative", "ignored",
    ///         "remember", or "forget".
    ///
    /// Returns:
    ///     A dictionary containing the updated engram properties:
    ///     - id: UUID of the engram
    ///     - importance: Updated biological importance
    ///     - valence: Updated emotional valence
    ///     - decay_rate: Updated decay rate
    ///     - access_count: Incremented access counter
    ///
    /// Raises:
    ///     IrvinBaseError: If the engram is not found or feedback type is invalid.
    fn apply_feedback<'py>(
        &self,
        py: Python<'py>,
        engram_id: String,
        feedback_type: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let engram_store = engine
                    .engram_ref()
                    .flatten()
                    .ok_or_else(|| {
                        IrvinBaseError::new_err("Engram store not initialized")
                    })?;

                let id = uuid::Uuid::parse_str(&engram_id).map_err(|e| {
                    IrvinBaseError::new_err(format!("Invalid engram ID: {}", e))
                })?;

                let signal = match feedback_type.to_lowercase().as_str() {
                    "positive" => FeedbackSignal::Positive,
                    "negative" => FeedbackSignal::Negative,
                    "ignored" => FeedbackSignal::Ignored,
                    "remember" => FeedbackSignal::ExplicitRemember,
                    "forget" => FeedbackSignal::ExplicitForget,
                    _ => {
                        return Err(IrvinBaseError::new_err(
                            "Invalid feedback type. Use 'positive', 'negative', 'ignored', 'remember', or 'forget'",
                        ))
                    }
                };

                let feedback_loop = FeedbackLoop::new(Arc::clone(engram_store));
                let updated = feedback_loop
                    .apply_feedback(id, signal)
                    .await
                    .map_err(|e| {
                        IrvinBaseError::new_err(format!("Failed to apply feedback: {}", e))
                    })?;

                Ok(updated)
            }));

            match result {
                Ok(fut) => {
                    let updated = fut.await?;
                    Python::with_gil(|py| {
                        let dict = PyDict::new(py);
                        dict.set_item("id", updated.id.to_string())?;
                        dict.set_item("importance", updated.biological.importance)?;
                        dict.set_item("valence", updated.emotional.valence)?;
                        dict.set_item("decay_rate", updated.biological.decay_rate)?;
                        dict.set_item("access_count", updated.metadata.access_count)?;
                        dict.set_item("status", "applied")?;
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

    /// Check if the engram store is available.
    ///
    /// Returns:
    ///     True if biological memory operations are available.
    fn is_available(&self) -> PyResult<bool> {
        Ok(self.is_available_inner())
    }

    fn __repr__(&self) -> String {
        let status = if self.is_available_inner() {
            "available"
        } else {
            "unavailable"
        };
        format!("EngramTools({})", status)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn create_test_engine(workspace_path: &std::path::Path) -> Arc<irvin_engine::IrvinEngine> {
        let config = irvin_engine::EngineConfig::builder(workspace_path).build_unchecked();
        let runtime = irvin_config::RuntimeConfig::default();
        irvin_engine::IrvinEngine::new(config, runtime).unwrap()
    }

    #[test]
    fn test_engram_tools_not_available_before_init() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());

        let tools = EngramTools::from_engine(engine);
        assert!(!tools.is_available_inner());
    }

    #[test]
    fn test_engram_tools_repr_unavailable() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());

        let tools = EngramTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(repr.contains("unavailable"));
    }

    #[test]
    fn test_engram_tools_debug_impl() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());

        let tools = EngramTools::from_engine(engine);
        let debug_str = format!("{:?}", tools);
        assert!(debug_str.contains("EngramTools"));
        assert!(debug_str.contains("available"));
    }
}
