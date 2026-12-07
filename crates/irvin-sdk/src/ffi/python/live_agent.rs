//! Live agent Python bindings.
//!
//! Wraps an `AgentRuntime` plus its `AccountingProvider` into a Python class
//! that exposes single-turn generation, auto-healing, memory and engram
//! operations, engram consolidation, and autonomous loop orchestration. Every
//! async method catches panics at the FFI boundary and returns native Python
//! objects rather than serialized JSON strings.

use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::time::Duration;

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList};
use pyo3_async_runtimes::tokio::future_into_py;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use tokio::sync::{mpsc, Mutex};
use tokio_util::sync::CancellationToken;

use irvin_engine::agent_runtime::AgentRuntime;
use irvin_engine::{BudgetCheck, IrvinEngine};
use irvin_loops::orchestrator::LoopEvent;
use irvin_providers::token_accounting::AccountingProvider;

use super::exceptions::IrvinBaseError;
use super::loops_events::LoopEventDto;
use super::streams::AsyncJsonStream;

const DEFAULT_RUN_TIMEOUT_SECS: f64 = 600.0;
const DEFAULT_HEAL_TIMEOUT_SECS: f64 = 300.0;
const LOOP_EVENT_CHANNEL_CAPACITY: usize = 256;

/// A live agent bound to a running Irvin engine.
///
/// Each instance owns its own `AccountingProvider` so token and cost metrics
/// are tracked independently across the agent lifetime. Operations that touch
/// the LLM are cancellable via the `cancel` method and respect an optional
/// per-call budget cap.
#[gen_stub_pyclass]
#[pyclass]
pub struct LiveAgentPy {
    engine: Arc<IrvinEngine>,
    agent: AgentRuntime,
    accounting: Arc<AccountingProvider>,
    cancellation_token: Arc<Mutex<Option<CancellationToken>>>,
    budget_usd: Option<f64>,
}

impl std::fmt::Debug for LiveAgentPy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiveAgentPy")
            .field("agent_id", &self.agent.id)
            .field("provider_id", &self.agent.provider_id)
            .field("model", &self.agent.model)
            .field("budget_usd", &self.budget_usd)
            .field(
                "accumulated_cost_usd",
                &self.accounting.total_cost_usd(),
            )
            .finish()
    }
}

impl LiveAgentPy {
    /// Creates a live-agent handle bound to the given engine, runtime spec and accounting provider.
    pub fn new(
        engine: Arc<IrvinEngine>,
        agent: AgentRuntime,
        accounting: Arc<AccountingProvider>,
    ) -> Self {
        let budget_usd = agent.budget_usd;
        Self {
            engine,
            agent,
            accounting,
            cancellation_token: Arc::new(Mutex::new(None)),
            budget_usd,
        }
    }

    /// Convert an optional timeout in seconds into a `Duration`.
    ///
    /// Returns `None` when the caller passes zero or a negative value, which
    /// signals "no timeout" to the engine.
    fn resolve_timeout(&self, requested: Option<f64>, default: f64) -> Option<Duration> {
        let secs = requested.unwrap_or(default);
        if secs <= 0.0 {
            None
        } else {
            Some(Duration::from_secs_f64(secs))
        }
    }

    /// Build a `BudgetCheck` when the agent was configured with a budget.
    fn build_budget_check(&self) -> Option<BudgetCheck> {
        self.budget_usd.map(|b| BudgetCheck {
            budget_usd: b,
            accumulated_cost_usd: self.accounting.total_cost_usd(),
            agent_name: self.agent.id.clone(),
        })
    }

    /// Install a fresh cancellation token in the shared slot and return a
    /// clone for the running task.
    async fn install_token(
        slot: &Arc<Mutex<Option<CancellationToken>>>,
    ) -> CancellationToken {
        let token = CancellationToken::new();
        *slot.lock().await = Some(token.clone());
        token
    }

    /// Release the shared slot once the task finishes. The token already
    /// handed to the task stays alive in that task.
    async fn clear_token(slot: &Arc<Mutex<Option<CancellationToken>>>) {
        *slot.lock().await = None;
    }
}

impl Drop for LiveAgentPy {
    fn drop(&mut self) {
        // Best-effort cancellation. If the mutex is poisoned or held by a
        // running task we cannot do anything useful from Drop, so we log and
        // move on rather than panicking.
        match self.cancellation_token.try_lock() {
            Ok(mut guard) => {
                if let Some(token) = guard.take() {
                    token.cancel();
                }
            }
            Err(_) => {
                tracing::warn!(
                    agent_id = %self.agent.id,
                    "Failed to acquire cancellation_token lock during Drop; \
                     running task will continue until its own timeout"
                );
            }
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl LiveAgentPy {
    /// The unique identifier of this agent within the swarm or loop.
    #[getter]
    fn agent_id(&self) -> String {
        self.agent.id.clone()
    }

    /// The provider id this agent is bound to (e.g. "openai", "anthropic").
    #[getter]
    fn provider_id(&self) -> String {
        self.agent.provider_id.clone()
    }

    /// The model id this agent uses, if one was explicitly configured.
    #[getter]
    fn model(&self) -> Option<String> {
        self.agent.model.clone()
    }

    /// The per-agent budget cap in USD, if configured.
    #[getter]
    fn budget_usd(&self) -> Option<f64> {
        self.budget_usd
    }

    /// The total USD cost accumulated by this agent across all calls.
    #[getter]
    fn accumulated_cost_usd(&self) -> f64 {
        self.accounting.total_cost_usd()
    }

    /// Run a single-turn generation with the agent.
    ///
    /// Sends the goal as a user message to the configured provider and returns
    /// the full response plus token accounting. The call is cancellable via
    /// `cancel` and respects the agent budget when one was configured.
    ///
    /// Args:
    ///     goal: The user prompt to send to the model.
    ///     timeout_secs: Optional hard timeout in seconds. Defaults to 600.
    ///         Pass zero or a negative value to disable the timeout.
    ///
    /// Returns:
    ///     A dictionary with keys "text", "model", "cost_usd", "tokens_in",
    ///     "tokens_out", "cache_read_tokens", "cache_write_tokens", and
    ///     "llm_calls".
    ///
    /// Raises:
    ///     IrvinBaseError: If the provider call fails, the budget is
    ///         exceeded, or the call times out.
    #[pyo3(signature = (goal, timeout_secs=None))]
    fn run<'py>(
        &self,
        py: Python<'py>,
        goal: String,
        timeout_secs: Option<f64>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let agent = self.agent.clone();
        let accounting = Arc::clone(&self.accounting);
        let cancellation = Arc::clone(&self.cancellation_token);
        let budget_check = self.build_budget_check();
        let timeout = self.resolve_timeout(timeout_secs, DEFAULT_RUN_TIMEOUT_SECS);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let token = Self::install_token(&cancellation).await;

                let outcome = engine
                    .run_agent_task_accounted(
                        &agent,
                        accounting,
                        &goal,
                        Some(token),
                        timeout,
                        budget_check,
                    )
                    .await;

                Self::clear_token(&cancellation).await;

                outcome.map_err(|e| IrvinBaseError::new_err(e.to_string()))
            }));

            match result {
                Ok(fut) => {
                    let outcome = fut.await?;
                    Python::with_gil(|py| {
                        let dict = PyDict::new(py);
                        dict.set_item("text", &outcome.text)?;
                        dict.set_item("model", &outcome.model)?;
                        dict.set_item("cost_usd", outcome.cost_usd)?;
                        dict.set_item("tokens_in", outcome.usage.input_tokens)?;
                        dict.set_item("tokens_out", outcome.usage.output_tokens)?;
                        dict.set_item(
                            "cache_read_tokens",
                            outcome.usage.cache_read_tokens,
                        )?;
                        dict.set_item(
                            "cache_write_tokens",
                            outcome.usage.cache_write_tokens,
                        )?;
                        dict.set_item("llm_calls", outcome.usage.llm_calls)?;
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

    /// Cancel any in-flight run or heal operation on this agent.
    ///
    /// Returns:
    ///     True if a task was actively cancelled, false if no task was
    ///     running at the time of the call.
    fn cancel<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let cancellation = Arc::clone(&self.cancellation_token);
        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let guard = cancellation.lock().await;
                Ok::<_, PyErr>(guard.as_ref().map(|t| t.clone()))
            }));

            match result {
                Ok(fut) => {
                    let token_opt = fut.await?;
                    if let Some(token) = token_opt {
                        token.cancel();
                        Ok(true)
                    } else {
                        Ok(false)
                    }
                }
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Run the auto-healer against an error produced by this agent.
    ///
    /// The healer uses the agent's configured provider to generate patches,
    /// validates them in a sandbox, and retries up to `max_attempts` times.
    /// Each attempt is rolled back if verification fails.
    ///
    /// Args:
    ///     error_message: The compiler, test, or runtime error to fix.
    ///     verify_command: Optional shell command to validate each patch.
    ///         When omitted, the healer falls back to the workspace default.
    ///     max_attempts: Maximum number of fix attempts. Defaults to the
    ///         healer subsystem configuration.
    ///     timeout_secs: Optional hard timeout in seconds. Defaults to 300.
    ///     session_id: Optional session id to resume a previous healer run.
    ///
    /// Returns:
    ///     A dictionary with keys "resolved", "attempts_made",
    ///     "total_duration_ms", "final_diff", "summary", "llm_cost_usd",
    ///     "tokens_in", "tokens_out", "cache_read_tokens",
    ///     "cache_write_tokens", and "llm_calls".
    ///
    /// Raises:
    ///     IrvinBaseError: If the healer cannot be initialized or the call
    ///         is cancelled.
    #[pyo3(signature = (error_message, verify_command=None, max_attempts=None, timeout_secs=None, session_id=None))]
    fn heal<'py>(
        &self,
        py: Python<'py>,
        error_message: String,
        verify_command: Option<String>,
        max_attempts: Option<usize>,
        timeout_secs: Option<f64>,
        session_id: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let agent = self.agent.clone();
        let accounting = Arc::clone(&self.accounting);
        let cancellation = Arc::clone(&self.cancellation_token);
        let timeout = self.resolve_timeout(timeout_secs, DEFAULT_HEAL_TIMEOUT_SECS);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let token = Self::install_token(&cancellation).await;

                let outcome = engine
                    .heal_with_spec(
                        &agent,
                        accounting,
                        &error_message,
                        verify_command,
                        max_attempts,
                        session_id,
                        Some(token),
                        timeout,
                    )
                    .await;

                Self::clear_token(&cancellation).await;

                outcome.map_err(|e| IrvinBaseError::new_err(e.to_string()))
            }));

            match result {
                Ok(fut) => {
                    let outcome = fut.await?;
                    Python::with_gil(|py| {
                        let dict = PyDict::new(py);
                        dict.set_item("resolved", outcome.resolved)?;
                        dict.set_item("attempts_made", outcome.attempts_made)?;
                        dict.set_item(
                            "total_duration_ms",
                            outcome.total_duration_ms,
                        )?;
                        dict.set_item("final_diff", outcome.final_diff.as_deref())?;
                        dict.set_item("summary", &outcome.summary)?;
                        dict.set_item("llm_cost_usd", outcome.llm_cost_usd)?;
                        dict.set_item(
                            "tokens_in",
                            outcome.llm_usage.input_tokens,
                        )?;
                        dict.set_item(
                            "tokens_out",
                            outcome.llm_usage.output_tokens,
                        )?;
                        dict.set_item(
                            "cache_read_tokens",
                            outcome.llm_usage.cache_read_tokens,
                        )?;
                        dict.set_item(
                            "cache_write_tokens",
                            outcome.llm_usage.cache_write_tokens,
                        )?;
                        dict.set_item("llm_calls", outcome.llm_usage.llm_calls)?;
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

    /// Apply a targeted find-and-replace edit to a file inside the workspace.
    ///
    /// The file path is validated against the workspace boundary to prevent
    /// path traversal. The edit is performed atomically via a temporary file
    /// rename. At most one occurrence of `old_text` is replaced.
    ///
    /// Args:
    ///     file_path: Path to the file, relative to the workspace root.
    ///         Absolute paths and `..` components are rejected.
    ///     old_text: Exact text to find in the file.
    ///     new_text: Replacement text.
    ///
    /// Returns:
    ///     A dictionary with keys "file_path", "success", "occurrences",
    ///     "bytes_before", and "bytes_after".
    ///
    /// Raises:
    ///     IrvinBaseError: If the file cannot be read or written, the path
    ///         escapes the workspace, or `old_text` is not found.
    #[pyo3(signature = (file_path, old_text, new_text))]
    fn edit<'py>(
        &self,
        py: Python<'py>,
        file_path: String,
        old_text: String,
        new_text: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let workspace = self.engine.workspace_path().to_path_buf();

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let abs_path = validate_workspace_path(&workspace, &file_path)?;

                if old_text.is_empty() {
                    return Err(IrvinBaseError::new_err(
                        "old_text must not be empty",
                    ));
                }

                let content = tokio::fs::read_to_string(&abs_path)
                    .await
                    .map_err(|e| {
                        IrvinBaseError::new_err(format!(
                            "Failed to read file {}: {}",
                            file_path, e
                        ))
                    })?;

                let bytes_before = content.len();
                let occurrences = content.matches(&old_text).count();
                if occurrences == 0 {
                    return Err(IrvinBaseError::new_err(format!(
                        "old_text not found in {} ({} bytes, {} lines). \
                         Verify the search string matches exactly, including whitespace.",
                        file_path,
                        bytes_before,
                        content.lines().count()
                    )));
                }

                let updated = content.replacen(&old_text, &new_text, 1);
                let bytes_after = updated.len();

                let temp_path = abs_path.with_extension("tmp_irvin_edit");
                tokio::fs::write(&temp_path, &updated)
                    .await
                    .map_err(|e| {
                        IrvinBaseError::new_err(format!(
                            "Failed to write temp file: {}",
                            e
                        ))
                    })?;

                if let Err(e) = tokio::fs::rename(&temp_path, &abs_path).await {
                    let _ = tokio::fs::remove_file(&temp_path).await;
                    return Err(IrvinBaseError::new_err(format!(
                        "Failed to apply edit: {}",
                        e
                    )));
                }

                Ok::<_, PyErr>((file_path, bytes_before, bytes_after, occurrences))
            }));

            match result {
                Ok(fut) => {
                    let (path, before, after, occurrences) = fut.await?;
                    Python::with_gil(|py| {
                        let dict = PyDict::new(py);
                        dict.set_item("file_path", &path)?;
                        dict.set_item("success", true)?;
                        dict.set_item("occurrences", occurrences)?;
                        dict.set_item("bytes_before", before)?;
                        dict.set_item("bytes_after", after)?;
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

    /// Run one engram consolidation cycle scoped to this agent.
    ///
    /// Clusters similar episodic memories into semantic summaries, applies
    /// Ebbinghaus decay, prunes forgotten memories, and reinforces emotional
    /// ones. This is the same cycle that runs automatically in the background
    /// but can be triggered on demand after a long session.
    ///
    /// Returns:
    ///     A dictionary with keys "episodic_processed", "semantic_created",
    ///     "decayed", "pruned", "emotional_reinforced", "duration_ms", and
    ///     "completed_at".
    ///
    /// Raises:
    ///     IrvinBaseError: If the engram store is not initialized.
    fn consolidate<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let agent = self.agent.clone();

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                engine
                    .consolidate_for_agent(&agent)
                    .await
                    .map_err(|e| IrvinBaseError::new_err(e.to_string()))
            }));

            match result {
                Ok(fut) => {
                    let report = fut.await?;
                    Python::with_gil(|py| {
                        let dict = PyDict::new(py);
                        dict.set_item("episodic_processed", report.episodic_processed)?;
                        dict.set_item("semantic_created", report.semantic_created)?;
                        dict.set_item("decayed", report.decayed)?;
                        dict.set_item("pruned", report.pruned)?;
                        dict.set_item(
                            "emotional_reinforced",
                            report.emotional_reinforced,
                        )?;
                        dict.set_item("duration_ms", report.duration_ms)?;
                        dict.set_item(
                            "completed_at",
                            report.completed_at.to_rfc3339(),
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

    /// Launch an autonomous loop driven by this agent and return an event stream.
    ///
    /// The loop runs in the background and emits structured events
    /// (iteration started, completed, failed, status changes, final report)
    /// through the returned `AsyncJsonStream`. The caller can iterate the
    /// stream with `async for event in agent.as_loop(...):`.
    ///
    /// Args:
    ///     goal: The natural-language objective for the loop.
    ///     config_json: JSON-encoded `LoopConfig` controlling iteration
    ///         limits, evaluation threshold, correction attempts, etc.
    ///
    /// Returns:
    ///     An `AsyncJsonStream` yielding dictionaries, one per loop event.
    ///
    /// Raises:
    ///     IrvinBaseError: If the loop orchestrator is not initialized.
    fn as_loop<'py>(
        &self,
        py: Python<'py>,
        goal: String,
        config_json: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let agent = self.agent.clone();
        let cancellation = Arc::clone(&self.cancellation_token);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let token = Self::install_token(&cancellation).await;

                let (tx, rx) = mpsc::channel::<LoopEvent>(LOOP_EVENT_CHANNEL_CAPACITY);

                let engine_for_loop = Arc::clone(&engine);
                let agent_for_loop = agent.clone();
                let cancellation_for_task = Arc::clone(&cancellation);
                let goal_for_task = goal.clone();
                let config_for_task = config_json.clone();

                tokio::spawn(async move {
                    let result = engine_for_loop
                        .run_loop_with_spec(
                            &agent_for_loop,
                            &goal_for_task,
                            &config_for_task,
                            Some(tx),
                            Some(token),
                        )
                        .await;
                    if let Err(e) = result {
                        tracing::error!(
                            agent = %agent_for_loop.id,
                            error = %e,
                            "Loop execution failed"
                        );
                    }
                    Self::clear_token(&cancellation_for_task).await;
                });

                Ok::<_, PyErr>(AsyncJsonStream::from_mpsc(rx, |ev: LoopEvent| {
                    serde_json::to_value(LoopEventDto::from(ev))
                        .map_err(|e| e.to_string())
                }))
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

    /// Index a piece of content into the agent's long-term memory.
    ///
    /// The embedding is computed automatically by the engine's sentence
    /// embedder. When `share_memory` is true on the underlying agent spec,
    /// the entry is visible to other agents in the same swarm.
    ///
    /// Args:
    ///     content: The text to remember.
    ///     priority: One of "low", "normal", "high", or "critical".
    ///         Defaults to "normal".
    ///     tags: Optional list of string tags for categorization.
    ///
    /// Returns:
    ///     True on success.
    ///
    /// Raises:
    ///     IrvinBaseError: If the memory indexer is not initialized.
    #[pyo3(signature = (content, priority="normal", tags=None))]
    fn memory_index<'py>(
        &self,
        py: Python<'py>,
        content: String,
        priority: &str,
        tags: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let agent = self.agent.clone();
        let mem_priority = parse_memory_priority(priority);
        let tag_list = tags.unwrap_or_default();

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                engine
                    .agent_memory_index(&agent, &content, mem_priority, tag_list)
                    .await
                    .map_err(|e| IrvinBaseError::new_err(e.to_string()))
            }));

            match result {
                Ok(fut) => fut.await.map(|_| Python::with_gil(|py| PyBool::new(py, true).to_owned().into_any().unbind())),
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Search the agent's long-term memory by semantic similarity.
    ///
    /// Args:
    ///     query: Natural-language search string.
    ///     top_k: Maximum number of results to return. Defaults to 10.
    ///     file_path: Optional file path to scope the search.
    ///
    /// Returns:
    ///     A list of dictionaries, each containing "id", "content",
    ///     "priority", "tags", "created_at", and "agent_id".
    ///
    /// Raises:
    ///     IrvinBaseError: If the memory indexer is not initialized.
    #[pyo3(signature = (query, top_k=None, file_path=None))]
    fn memory_search<'py>(
        &self,
        py: Python<'py>,
        query: String,
        top_k: Option<usize>,
        file_path: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let agent = self.agent.clone();
        let k = top_k.unwrap_or(10);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                engine
                    .agent_memory_search(&agent, &query, file_path.as_deref(), k)
                    .await
                    .map_err(|e| IrvinBaseError::new_err(e.to_string()))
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
                            dict.set_item("priority", entry.priority.to_string())?;
                            dict.set_item("tags", &entry.tags)?;
                            dict.set_item("created_at", entry.created_at)?;
                            dict.set_item("agent_id", &entry.agent_id)?;
                            dict.set_item("access_count", entry.access_count)?;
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

    /// Store a new episodic engram in the agent's biological memory.
    ///
    /// Args:
    ///     content: The memory text.
    ///     valence: Emotional valence from -1.0 to 1.0.
    ///     importance: Biological importance from 0.0 to 1.0.
    ///     tags: Optional context tags.
    ///
    /// Returns:
    ///     True on success.
    ///
    /// Raises:
    ///     IrvinBaseError: If the engram store or embedder is unavailable.
    #[pyo3(signature = (content, valence, importance, tags=None))]
    fn engram_store<'py>(
        &self,
        py: Python<'py>,
        content: String,
        valence: f32,
        importance: f32,
        tags: Option<Vec<String>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let agent = self.agent.clone();
        let tag_list = tags.unwrap_or_default();

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                engine
                    .agent_engram_store(
                        &agent,
                        &content,
                        valence,
                        importance,
                        tag_list,
                    )
                    .await
                    .map_err(|e| IrvinBaseError::new_err(e.to_string()))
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

    /// Recall engrams from the agent's biological memory by semantic similarity.
    ///
    /// Args:
    ///     query: Natural-language search string.
    ///     top_k: Maximum number of engrams to return. Defaults to 10.
    ///
    /// Returns:
    ///     A dictionary with keys "count" and "memories". Each memory is a
    ///     dictionary with "id", "content", "valence", "importance",
    ///     "memory_type", "confidence", "created_at", and "tags".
    ///
    /// Raises:
    ///     IrvinBaseError: If the engram store is unavailable.
    #[pyo3(signature = (query, top_k=None))]
    fn engram_recall<'py>(
        &self,
        py: Python<'py>,
        query: String,
        top_k: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let engine = Arc::clone(&self.engine);
        let agent = self.agent.clone();
        let k = top_k.unwrap_or(10);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                engine
                    .agent_engram_recall(&agent, &query, k)
                    .await
                    .map_err(|e| IrvinBaseError::new_err(e.to_string()))
            }));

            match result {
                Ok(fut) => {
                    let engrams = fut.await?;
                    Python::with_gil(|py| {
                        let memories = PyList::empty(py);
                        for m in engrams {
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
                            dict.set_item(
                                "created_at",
                                m.metadata.created_at.timestamp(),
                            )?;
                            dict.set_item("tags", &m.metadata.context_tags)?;
                            memories.append(dict)?;
                        }
                        let outer = PyDict::new(py);
                        outer.set_item("count", memories.len())?;
                        outer.set_item("memories", memories)?;
                        Ok(outer.into_any().unbind())
                    })
                }
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    fn __repr__(&self) -> String {
        let cost = self.accounting.total_cost_usd();
        match self.budget_usd {
            Some(b) => format!(
                "LiveAgent(id='{}', provider='{}', cost=${:.4}/${:.4})",
                self.agent.id, self.agent.provider_id, cost, b
            ),
            None => format!(
                "LiveAgent(id='{}', provider='{}', cost=${:.4})",
                self.agent.id, self.agent.provider_id, cost
            ),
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

/// Parse a priority string into the memory subsystem enum.
fn parse_memory_priority(priority: &str) -> irvin_memory::MemoryPriority {
    match priority.to_lowercase().as_str() {
        "critical" => irvin_memory::MemoryPriority::Critical,
        "high" => irvin_memory::MemoryPriority::High,
        "low" => irvin_memory::MemoryPriority::Low,
        _ => irvin_memory::MemoryPriority::Normal,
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

    fn create_test_agent() -> AgentRuntime {
        AgentRuntime {
            id: "test-agent-001".to_string(),
            role: irvin_swarm::types::AgentRole::Backend,
            provider_id: "openai".to_string(),
            model: Some("gpt-4o-mini".to_string()),
            api_key: None,
            base_url: None,
            temperature: Some(0.2),
            top_p: None,
            max_tokens: Some(4096),
            stop: Vec::new(),
            frequency_penalty: None,
            presence_penalty: None,
            seed: None,
            thinking_budget_tokens: None,
            enable_prompt_caching: false,
            seeds: Vec::new(),
            share_skills: true,
            share_memory: true,
            share_engrams: true,
            consolidate_on_finish: false,
            ssm_recurrent: false,
            budget_usd: Some(1.0),
            headers: None,
            method: None,
            body_template: None,
            content_type: None,
            timeout_secs: None,
            stream: false,
            custom_content_path: None,
            custom_stream_content_path: None,
            custom_raw_text_sse: false,
            verify_command: None,
            healer_max_attempts: None,
            healer_timeout_secs: None,
        }
    }

    #[test]
    fn test_live_agent_getters() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let agent = create_test_agent();
        let accounting = Arc::new(AccountingProvider::new(
            Arc::new(irvin_providers::GenericProvider::new_empty()),
        ));

        let live = LiveAgentPy::new(engine, agent, accounting);

        assert_eq!(live.agent_id(), "test-agent-001");
        assert_eq!(live.provider_id(), "openai");
        assert_eq!(live.model(), Some("gpt-4o-mini".to_string()));
        assert_eq!(live.budget_usd(), Some(1.0));
        assert_eq!(live.accumulated_cost_usd(), 0.0);
    }

    #[test]
    fn test_live_agent_debug_impl() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let agent = create_test_agent();
        let accounting = Arc::new(AccountingProvider::new(
            Arc::new(irvin_providers::GenericProvider::new_empty()),
        ));

        let live = LiveAgentPy::new(engine, agent, accounting);
        let debug_str = format!("{:?}", live);

        assert!(debug_str.contains("LiveAgentPy"));
        assert!(debug_str.contains("test-agent-001"));
        assert!(debug_str.contains("openai"));
        assert!(debug_str.contains("gpt-4o-mini"));
    }

    #[test]
    fn test_repr_with_budget() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let agent = create_test_agent();
        let accounting = Arc::new(AccountingProvider::new(
            Arc::new(irvin_providers::GenericProvider::new_empty()),
        ));

        let live = LiveAgentPy::new(engine, agent, accounting);
        let repr = live.__repr__();

        assert!(repr.starts_with("LiveAgent("));
        assert!(repr.contains("test-agent-001"));
        assert!(repr.contains("openai"));
        assert!(repr.contains("$0.0000/$1.0000"));
    }

    #[test]
    fn test_repr_without_budget() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let mut agent = create_test_agent();
        agent.budget_usd = None;
        let accounting = Arc::new(AccountingProvider::new(
            Arc::new(irvin_providers::GenericProvider::new_empty()),
        ));

        let live = LiveAgentPy::new(engine, agent, accounting);
        let repr = live.__repr__();

        assert!(repr.contains("$0.0000"));
        assert!(!repr.contains("/$"));
    }

    #[test]
    fn test_resolve_timeout_positive() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let agent = create_test_agent();
        let accounting = Arc::new(AccountingProvider::new(
            Arc::new(irvin_providers::GenericProvider::new_empty()),
        ));

        let live = LiveAgentPy::new(engine, agent, accounting);

        let d = live.resolve_timeout(Some(30.0), 600.0);
        assert_eq!(d, Some(Duration::from_secs(30)));
    }

    #[test]
    fn test_resolve_timeout_uses_default() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let agent = create_test_agent();
        let accounting = Arc::new(AccountingProvider::new(
            Arc::new(irvin_providers::GenericProvider::new_empty()),
        ));

        let live = LiveAgentPy::new(engine, agent, accounting);

        let d = live.resolve_timeout(None, 120.0);
        assert_eq!(d, Some(Duration::from_secs(120)));
    }

    #[test]
    fn test_resolve_timeout_zero_returns_none() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let agent = create_test_agent();
        let accounting = Arc::new(AccountingProvider::new(
            Arc::new(irvin_providers::GenericProvider::new_empty()),
        ));

        let live = LiveAgentPy::new(engine, agent, accounting);

        assert_eq!(live.resolve_timeout(Some(0.0), 600.0), None);
        assert_eq!(live.resolve_timeout(Some(-5.0), 600.0), None);
    }

    #[test]
    fn test_build_budget_check_with_budget() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let agent = create_test_agent();
        let accounting = Arc::new(AccountingProvider::new(
            Arc::new(irvin_providers::GenericProvider::new_empty()),
        ));

        let live = LiveAgentPy::new(engine, agent, accounting);
        let check = live.build_budget_check();

        assert!(check.is_some());
        let check = check.unwrap();
        assert_eq!(check.budget_usd, 1.0);
        assert_eq!(check.accumulated_cost_usd, 0.0);
        assert_eq!(check.agent_name, "test-agent-001");
    }

    #[test]
    fn test_build_budget_check_without_budget() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let mut agent = create_test_agent();
        agent.budget_usd = None;
        let accounting = Arc::new(AccountingProvider::new(
            Arc::new(irvin_providers::GenericProvider::new_empty()),
        ));

        let live = LiveAgentPy::new(engine, agent, accounting);
        assert!(live.build_budget_check().is_none());
    }

    #[test]
    fn test_parse_memory_priority_all_variants() {
        assert_eq!(
            parse_memory_priority("critical"),
            irvin_memory::MemoryPriority::Critical
        );
        assert_eq!(
            parse_memory_priority("CRITICAL"),
            irvin_memory::MemoryPriority::Critical
        );
        assert_eq!(
            parse_memory_priority("high"),
            irvin_memory::MemoryPriority::High
        );
        assert_eq!(
            parse_memory_priority("low"),
            irvin_memory::MemoryPriority::Low
        );
        assert_eq!(
            parse_memory_priority("normal"),
            irvin_memory::MemoryPriority::Normal
        );
        assert_eq!(
            parse_memory_priority("unknown"),
            irvin_memory::MemoryPriority::Normal
        );
        assert_eq!(
            parse_memory_priority(""),
            irvin_memory::MemoryPriority::Normal
        );
    }

    #[test]
    fn test_validate_workspace_path_relative() {
        let temp_dir = TempDir::new().unwrap();
        let workspace = temp_dir.path();
        std::fs::write(workspace.join("test.txt"), "content").unwrap();

        let result = validate_workspace_path(workspace, "test.txt");
        assert!(result.is_ok());
        let abs = result.unwrap();
        assert!(abs.starts_with(workspace));
    }

    #[test]
    fn test_validate_workspace_path_rejects_absolute() {
        let temp_dir = TempDir::new().unwrap();
        let result = validate_workspace_path(temp_dir.path(), "/etc/passwd");
        assert!(result.is_err());
    }

    #[test]
    fn test_validate_workspace_path_rejects_traversal() {
        let temp_dir = TempDir::new().unwrap();
        let result = validate_workspace_path(temp_dir.path(), "../../../etc/passwd");
        assert!(result.is_err());
    }

    #[test]
    fn test_validate_workspace_path_rejects_hidden_traversal() {
        let temp_dir = TempDir::new().unwrap();
        let result =
            validate_workspace_path(temp_dir.path(), "subdir/../../outside.txt");
        assert!(result.is_err());
    }

    #[test]
    fn test_validate_workspace_path_nonexistent_with_valid_parent() {
        let temp_dir = TempDir::new().unwrap();
        let result = validate_workspace_path(temp_dir.path(), "new_file.txt");
        assert!(result.is_ok());
    }
}
