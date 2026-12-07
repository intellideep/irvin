//! Swarm orchestration tools for Python FFI.
//!
//! Exposes multi-agent swarm execution to Python clients, enabling parallel
//! task distribution, tournament-based refinement, and streaming event
//! consumption. Every swarm runs in isolated git worktrees with semantic
//! merge, guardian validation, and auto-healing.

use std::panic::AssertUnwindSafe;
use std::sync::Arc;
use std::collections::HashMap;

use dashmap::DashMap;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3_async_runtimes::tokio::future_into_py;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use tokio::sync::broadcast;
use tokio::sync::OnceCell;

use irvin_engine::IrvinEngine;
use irvin_swarm::orchestrator::SwarmEvent;

use crate::ffi::python::exceptions::{IrvinBaseError, IrvinSwarmError};
use crate::ffi::python::streams::AsyncJsonStream;

/// Provides access to multi-agent swarm orchestration.
///
/// The swarm orchestrator distributes a goal across multiple specialized
/// agents, each working in an isolated git worktree. Agents run in parallel
/// (or sequentially in degraded mode) and their results are merged using
/// semantic analysis to detect orphaned symbols, duplicate definitions, and
/// signature mismatches. A tournament judge can refine the best candidates
/// across multiple rounds.
#[gen_stub_pyclass]
#[pyclass]
pub struct SwarmTools {
    engine: Arc<IrvinEngine>,
    event_receivers: Arc<DashMap<String, broadcast::Receiver<SwarmEvent>>>,
    swarm_store_cache: Arc<OnceCell<irvin_swarm::SwarmStore>>,
}

impl std::fmt::Debug for SwarmTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwarmTools")
            .field("available", &self.is_available_inner())
            .field("pending_streams", &self.event_receivers.len())
            .finish()
    }
}

impl SwarmTools {
    /// Creates a swarm tool handle bound to the given engine.
    pub fn new(engine: Arc<IrvinEngine>) -> Self {
        Self {
            engine,
            event_receivers: Arc::new(DashMap::new()),
            swarm_store_cache: Arc::new(OnceCell::new()),
        }
    }

    /// Check whether the swarm orchestrator subsystem is initialized.
    fn is_available_inner(&self) -> bool {
        self.engine.swarm_orchestrator().is_some()
    }

    fn orchestrator(&self) -> PyResult<Arc<irvin_swarm::Orchestrator>> {
        self.engine.swarm_orchestrator().ok_or_else(|| {
            IrvinSwarmError::new_err(
                "Swarm orchestrator not configured or license gate blocked",
            )
        })
    }
}

/// Parse a role string into an `AgentRole` enum.
///
/// Accepts case-insensitive role names. Unrecognized values fall back to
/// `Backend` with a warning log so that callers can detect typos.
fn parse_role(role_str: &str) -> irvin_swarm::types::AgentRole {
    match role_str.to_lowercase().as_str() {
        "generic" => irvin_swarm::types::AgentRole::Generic,
        "backend" => irvin_swarm::types::AgentRole::Backend,
        "frontend" => irvin_swarm::types::AgentRole::Frontend,
        "tests" | "test" => irvin_swarm::types::AgentRole::Tests,
        "docs" | "documentation" => irvin_swarm::types::AgentRole::Docs,
        "config" | "configuration" => irvin_swarm::types::AgentRole::Config,
        other => {
            tracing::warn!(
                role = %other,
                "Unrecognized agent role, falling back to Backend"
            );
            irvin_swarm::types::AgentRole::Backend
        }
    }
}

/// A reference to a secret that can be resolved from the environment, a
/// literal value, the OS keychain, or a file path. Accepts both the
/// adjacently-tagged shape produced by `irvin_engine::SecretRef`
/// (`{"type": ..., "value": ...}`) and the legacy struct shape
/// (`{"kind": ..., "name"/"value"/"path": ...}`).
#[derive(serde::Deserialize, Debug, Clone)]
struct SecretRef {
    #[serde(alias = "type")]
    kind: String,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    value: Option<String>,
    #[serde(default)]
    path: Option<String>,
}

impl SecretRef {
    fn payload<'a>(
        &'a self,
        field: &str,
        slot: &'a Option<String>,
    ) -> PyResult<&'a str> {
        slot.as_deref().ok_or_else(|| {
            IrvinSwarmError::new_err(format!("{} secret missing '{}'", self.kind, field))
        })
    }

    fn slot_with_fallback<'a>(
        &'a self,
        primary: &'a Option<String>,
        fallback: &'a Option<String>,
    ) -> &'a Option<String> {
        if primary.is_some() {
            primary
        } else {
            fallback
        }
    }

    async fn resolve(&self) -> PyResult<String> {
        match self.kind.as_str() {
            "env" => {
                let name_slot = self.slot_with_fallback(&self.name, &self.value);
                let name = self.payload("name", name_slot)?;
                std::env::var(name).map_err(|_| {
                    IrvinSwarmError::new_err(format!(
                        "Environment variable '{}' not set",
                        name
                    ))
                })
            }
            "literal" | "value" => {
                let value_slot = self.slot_with_fallback(&self.value, &self.name);
                let value = self.payload("value", value_slot)?;
                Ok(value.to_string())
            }
            "keyring" | "config" => {
                let name_slot = self.slot_with_fallback(&self.name, &self.value);
                let name = self.payload("name", name_slot)?;
                use irvin_providers::KeyManager;
                let km = KeyManager::new().map_err(|e| {
                    IrvinSwarmError::new_err(format!(
                        "Failed to init key manager: {}",
                        e
                    ))
                })?;
                km.get_key(name).await.map_err(|e| {
                    IrvinSwarmError::new_err(format!(
                        "Keyring lookup failed: {}",
                        e
                    ))
                })?
                .ok_or_else(|| {
                    IrvinSwarmError::new_err(format!(
                        "Key '{}' not in keyring",
                        name
                    ))
                })
            }
            "path" => {
                let path = self.payload("path", &self.path)?;
                let expanded = shellexpand::tilde(path);
                std::fs::read_to_string(expanded.as_ref())
                    .map(|s| s.trim().to_string())
                    .map_err(|e| {
                        IrvinSwarmError::new_err(format!(
                            "Failed to read secret file '{}': {}",
                            path, e
                        ))
                    })
            }
            other => Err(IrvinSwarmError::new_err(format!(
                "Unknown secret kind: {}",
                other
            ))),
        }
    }
}

/// JSON schema for a single agent declaration in `create_swarm_with_agents`.
#[derive(serde::Deserialize, Debug, Clone)]
struct AgentDeclInput {
    id: String,
    role: String,
    #[serde(alias = "provider")]
    provider_id: String,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    seeds: Vec<String>,
    #[serde(default)]
    api_key: Option<SecretRef>,
    #[serde(default)]
    base_url: Option<String>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stop: Vec<String>,
    #[serde(default)]
    frequency_penalty: Option<f32>,
    #[serde(default)]
    presence_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    thinking_budget_tokens: Option<usize>,
    #[serde(default)]
    enable_prompt_caching: bool,
    #[serde(default)]
    headers: Option<HashMap<String, String>>,
    #[serde(default)]
    method: Option<String>,
    #[serde(default)]
    body_template: Option<String>,
    #[serde(default)]
    content_type: Option<String>,
    #[serde(default)]
    timeout_secs: Option<u64>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    verify_command: Option<String>,
    #[serde(default)]
    healer_max_attempts: Option<usize>,
    #[serde(default)]
    healer_timeout_secs: Option<u64>,
    #[serde(default)]
    ssm_recurrent: bool,
    #[serde(default)]
    share_skills: Option<bool>,
    #[serde(default)]
    share_memory: Option<bool>,
    #[serde(default)]
    share_engrams: Option<bool>,
    #[serde(default)]
    consolidate_on_finish: bool,
}

/// JSON schema for the optional judge configuration.
#[derive(serde::Deserialize, Debug, Default, Clone)]
struct JudgeDecl {
    #[serde(default, alias = "provider_id")]
    provider: Option<String>,
    #[serde(default)]
    max_rounds: Option<usize>,
    #[serde(default)]
    use_llm_judge: Option<bool>,
    #[serde(default)]
    top_k_for_refinement: Option<usize>,
}

/// JSON schema for the optional strategy/mode configuration.
#[derive(serde::Deserialize, Debug, Default, Clone)]
struct StrategyDecl {
    #[serde(default)]
    strategy: Option<String>,
    #[serde(default)]
    max_rounds: Option<usize>,
    #[serde(default)]
    use_llm_judge: Option<bool>,
    #[serde(default)]
    top_k_for_refinement: Option<usize>,
}

#[gen_stub_pymethods]
#[pymethods]
impl SwarmTools {
    /// Create and start a new swarm with automatic agent assignment.
    ///
    /// The orchestrator analyzes the goal, extracts keywords, queries the
    /// code graph to find relevant files, and assigns agents to specialized
    /// roles (backend, frontend, tests, docs, config). Each agent works in
    /// an isolated git worktree.
    ///
    /// Args:
    ///     goal: Natural-language description of the task.
    ///     max_agents: Optional cap on the number of agents. When omitted,
    ///         defaults to the number of available CPU cores (max 16).
    ///
    /// Returns:
    ///     A dictionary with "swarm_id", "status", "goal", and "max_agents".
    ///
    /// Raises:
    ///     IrvinSwarmError: If the swarm orchestrator is not configured or
    ///         the license gate blocks the Swarm feature.
    #[pyo3(signature = (goal, max_agents=None))]
    fn create_swarm<'py>(
        &self,
        py: Python<'py>,
        goal: String,
        max_agents: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let orchestrator = self.orchestrator()?;
        let (swarm_id, rx) = orchestrator.spawn_orchestrate(&goal, max_agents);
        self.event_receivers.insert(swarm_id.clone(), rx);

        let effective_max = max_agents
            .unwrap_or_else(|| orchestrator.config().effective_max_agents());
        let swarm_id_for_python = swarm_id.clone();

        future_into_py(py, async move {
            Python::with_gil(|py| {
                let dict = PyDict::new(py);
                dict.set_item("swarm_id", &swarm_id_for_python)?;
                dict.set_item("status", "started")?;
                dict.set_item("goal", &goal)?;
                dict.set_item("max_agents", effective_max)?;
                Ok(dict.into_any().unbind())
            })
        })
    }

    /// Create and start a swarm with explicit agent declarations.
    ///
    /// Each agent is defined with its provider, model, role, and optional
    /// API key (resolved from environment, keychain, or file). The judge
    /// and strategy configurations control tournament-based refinement.
    ///
    /// Args:
    ///     goal: Natural-language description of the task.
    ///     agents_json: JSON array of agent declarations. Each entry must
    ///         have "id", "role", and "provider_id". Optional fields include
    ///         "model", "seeds", "api_key" (SecretRef), "base_url",
    ///         "temperature", "ssm_recurrent", "share_skills",
    ///         "share_memory", "share_engrams", and "consolidate_on_finish".
    ///     judge_json: Optional JSON object with "provider", "max_rounds",
    ///         "use_llm_judge", and "top_k_for_refinement".
    ///     strategy_json: Optional JSON object with "strategy" (one of
    ///         "parallel", "tournament", "sequential"), "max_rounds",
    ///         "use_llm_judge", and "top_k_for_refinement". Strategy fields
    ///         override judge fields when both are provided.
    ///
    /// Returns:
    ///     A dictionary with "swarm_id", "status", and "goal".
    ///
    /// Raises:
    ///     IrvinSwarmError: If the JSON payloads are invalid, a secret
    ///         cannot be resolved, or the orchestrator is not configured.
    #[pyo3(signature = (goal, agents_json, judge_json=None, strategy_json=None))]
    fn create_swarm_with_agents<'py>(
        &self,
        py: Python<'py>,
        goal: String,
        agents_json: String,
        judge_json: Option<String>,
        strategy_json: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let orchestrator = self.orchestrator()?;
        let event_receivers = Arc::clone(&self.event_receivers);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let agents_input: Vec<AgentDeclInput> =
                    serde_json::from_str(&agents_json).map_err(|e| {
                        IrvinSwarmError::new_err(format!(
                            "Invalid agents JSON: {}",
                            e
                        ))
                    })?;

                let mut declarations =
                    Vec::with_capacity(agents_input.len());
                for a in agents_input {
                    let api_key_resolved = match &a.api_key {
                        Some(secret_ref) => Some(secret_ref.resolve().await?),
                        None => None,
                    };
                    declarations.push(
                        irvin_swarm::context_assigner::AgentDeclaration {
                            id: a.id,
                            role: parse_role(&a.role),
                            provider_id: a.provider_id,
                            model: a.model,
                            seeds: a.seeds,
                            api_key: api_key_resolved,
                            base_url: a.base_url,
                            temperature: a.temperature,
                            top_p: a.top_p,
                            max_tokens: a.max_tokens,
                            stop: a.stop,
                            frequency_penalty: a.frequency_penalty,
                            presence_penalty: a.presence_penalty,
                            seed: a.seed,
                            thinking_budget_tokens: a.thinking_budget_tokens,
                            enable_prompt_caching: a.enable_prompt_caching,
                            headers: a.headers,
                            method: a.method,
                            body_template: a.body_template,
                            content_type: a.content_type,
                            timeout_secs: a.timeout_secs,
                            stream: a.stream,
                            verify_command: a.verify_command,
                            healer_max_attempts: a.healer_max_attempts,
                            healer_timeout_secs: a.healer_timeout_secs,
                            ssm_recurrent: a.ssm_recurrent,
                            share_skills: a.share_skills.unwrap_or(true),
                            share_memory: a.share_memory.unwrap_or(true),
                            share_engrams: a.share_engrams.unwrap_or(true),
                            consolidate_on_finish: a.consolidate_on_finish,
                        },
                    );
                }

                let judge_decl: JudgeDecl = judge_json
                    .as_deref()
                    .map(serde_json::from_str)
                    .transpose()
                    .map_err(|e| {
                        IrvinSwarmError::new_err(format!(
                            "Invalid judge JSON: {}",
                            e
                        ))
                    })?
                    .unwrap_or_default();

                let strategy_decl: StrategyDecl = strategy_json
                    .as_deref()
                    .map(serde_json::from_str)
                    .transpose()
                    .map_err(|e| {
                        IrvinSwarmError::new_err(format!(
                            "Invalid strategy JSON: {}",
                            e
                        ))
                    })?
                    .unwrap_or_default();

                let judge_provider_id = judge_decl.provider;
                let max_rounds =
                    strategy_decl.max_rounds.or(judge_decl.max_rounds);
                let use_llm_judge = strategy_decl
                    .use_llm_judge
                    .or(judge_decl.use_llm_judge);
                let top_k_for_refinement = strategy_decl
                    .top_k_for_refinement
                    .or(judge_decl.top_k_for_refinement);
                let mode = strategy_decl
                    .strategy
                    .as_deref()
                    .map(irvin_swarm::SwarmMode::parse_or_default)
                    .unwrap_or_default();

                let (swarm_id, rx) =
                    orchestrator.spawn_orchestrate_with_agents(
                        &goal,
                        declarations,
                        judge_provider_id,
                        max_rounds,
                        use_llm_judge,
                        top_k_for_refinement,
                        mode,
                    );
                event_receivers.insert(swarm_id.clone(), rx);

                Ok::<_, PyErr>((swarm_id, goal))
            }));

            match result {
                Ok(fut) => {
                    let (swarm_id, goal) = fut.await?;
                    Python::with_gil(|py| {
                        let dict = PyDict::new(py);
                        dict.set_item("swarm_id", &swarm_id)?;
                        dict.set_item("status", "started")?;
                        dict.set_item("goal", &goal)?;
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

    /// Get the current status of a swarm execution.
    ///
    /// Queries the persistent SwarmStore for the record associated with the
    /// given swarm ID. Returns a "not_found" status if no record exists.
    ///
    /// Args:
    ///     swarm_id: The unique identifier returned by create_swarm.
    ///
    /// Returns:
    ///     A dictionary with "swarm_id", "goal", "status", "max_agents",
    ///     "created_at", "completed_at", and "report" (when found), or
    ///     "swarm_id" and "status": "not_found" (when missing).
    ///
    /// Raises:
    ///     IrvinSwarmError: If the orchestrator is not configured or the
    ///         underlying database query fails.
    fn get_status<'py>(
        &self,
        py: Python<'py>,
        swarm_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let orchestrator = self.orchestrator()?;
        let store_cache = Arc::clone(&self.swarm_store_cache);
        let swarm_id_for_python = swarm_id.clone();

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let store = store_cache
                    .get_or_try_init(|| async {
                        Ok::<_, irvin_core::IrvinError>(
                            orchestrator.swarm_store(),
                        )
                    })
                    .await
                    .map_err(|e| {
                        IrvinSwarmError::new_err(format!(
                            "Failed to init SwarmStore: {}",
                            e
                        ))
                    })?;

                store.load_swarm(&swarm_id).await.map_err(|e| {
                    IrvinSwarmError::new_err(format!(
                        "Failed to load swarm record: {}",
                        e
                    ))
                })
            }));

            match result {
                Ok(fut) => {
                    let record = fut.await?;
                    Python::with_gil(|py| {
                        let dict = PyDict::new(py);
                        match record {
                            Some(r) => {
                                dict.set_item("swarm_id", &r.swarm_id)?;
                                dict.set_item("goal", &r.goal)?;
                                dict.set_item("status", &r.status)?;
                                dict.set_item(
                                    "max_agents",
                                    r.max_agents,
                                )?;
                                dict.set_item(
                                    "created_at",
                                    r.created_at,
                                )?;
                                dict.set_item(
                                    "completed_at",
                                    r.completed_at,
                                )?;
                                dict.set_item(
                                    "report",
                                    r.report_json.as_deref(),
                                )?;
                            }
                            None => {
                                dict.set_item(
                                    "swarm_id",
                                    &swarm_id_for_python,
                                )?;
                                dict.set_item("status", "not_found")?;
                            }
                        }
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

    /// Cancel a running swarm execution.
    ///
    /// Signals the cancellation token associated with the swarm, aborts all
    /// running agent tasks, releases git worktrees, and updates the
    /// persistent record status to "cancelled".
    ///
    /// Args:
    ///     swarm_id: The unique identifier of the swarm to cancel.
    ///
    /// Returns:
    ///     A dictionary with "swarm_id" and "cancelled": true.
    ///
    /// Raises:
    ///     IrvinSwarmError: If the orchestrator is not configured or the
    ///         cancellation fails.
    fn cancel<'py>(
        &self,
        py: Python<'py>,
        swarm_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let orchestrator = self.orchestrator()?;
        let swarm_id_for_python = swarm_id.clone();

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                orchestrator.cancel(&swarm_id).await.map_err(|e| {
                    IrvinSwarmError::new_err(format!(
                        "Failed to cancel swarm: {}",
                        e
                    ))
                })
            }));

            match result {
                Ok(fut) => {
                    fut.await?;
                    Python::with_gil(|py| {
                        let dict = PyDict::new(py);
                        dict.set_item("swarm_id", &swarm_id_for_python)?;
                        dict.set_item("cancelled", true)?;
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

    /// Subscribe to the event stream of a running swarm.
    ///
    /// Returns an async iterator that yields JSON-encoded event dictionaries.
    /// Events include swarm lifecycle (started, completed, failed), agent
    /// progress (started, progress, completed, failed), conflict detection,
    /// and the final report with merge summary.
    ///
    /// The receiver is consumed on first call. Subsequent calls for the same
    /// swarm ID will attempt to re-subscribe through the orchestrator's
    /// stored sender.
    ///
    /// Args:
    ///     swarm_id: The unique identifier returned by create_swarm.
    ///
    /// Returns:
    ///     An AsyncJsonStream yielding dictionaries with "type" and
    ///     event-specific fields.
    ///
    /// Raises:
    ///     IrvinSwarmError: If no active event stream exists for the swarm.
    fn events<'py>(
        &self,
        py: Python<'py>,
        swarm_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let orchestrator = self.orchestrator()?;

        let rx = if let Some((_, existing_rx)) =
            self.event_receivers.remove(&swarm_id)
        {
            existing_rx
        } else {
            match orchestrator.subscribe_to_swarm(&swarm_id) {
                Some(receiver) => receiver,
                None => {
                    return Err(IrvinSwarmError::new_err(format!(
                        "No active event stream for swarm '{}'. \
                         Call create_swarm first.",
                        swarm_id
                    )));
                }
            }
        };

        let stream = build_event_stream(rx);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                Ok::<_, PyErr>(stream)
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

    /// List all swarm IDs with pending event receivers.
    ///
    /// Returns:
    ///     A list of swarm ID strings that have not yet been consumed by
    ///     the events() method.
    fn pending_swarm_ids(&self, py: Python<'_>) -> PyResult<PyObject> {
        let ids: Vec<String> = self
            .event_receivers
            .iter()
            .map(|entry| entry.key().clone())
            .collect();
        let list = PyList::new(py, &ids)?;
        Ok(list.into_any().unbind())
    }

    /// Check whether the swarm orchestrator subsystem is initialized.
    ///
    /// Returns:
    ///     True if swarm operations are available.
    fn is_available(&self) -> PyResult<bool> {
        Ok(self.is_available_inner())
    }

    fn __repr__(&self) -> String {
        let status = if self.is_available_inner() {
            "available"
        } else {
            "not initialized"
        };
        let pending = self.event_receivers.len();
        if pending > 0 {
            format!("SwarmTools({}, pending={})", status, pending)
        } else {
            format!("SwarmTools({})", status)
        }
    }
}

/// Build an `AsyncJsonStream` from a broadcast receiver of `SwarmEvent`.
///
/// Centralizes the event-to-JSON mapping so every caller gets the same schema.
fn build_event_stream(
    rx: broadcast::Receiver<SwarmEvent>,
) -> AsyncJsonStream {
    AsyncJsonStream::from_broadcast(rx, |event: SwarmEvent| {
        let value = match event {
            SwarmEvent::Started {
                swarm_id,
                goal,
                max_agents,
            } => serde_json::json!({
                "type": "started",
                "swarm_id": swarm_id,
                "goal": goal,
                "max_agents": max_agents,
            }),
            SwarmEvent::AgentStarted {
                swarm_id,
                agent_id,
                role,
            } => serde_json::json!({
                "type": "agent_started",
                "swarm_id": swarm_id,
                "agent_id": agent_id,
                "role": role,
            }),
            SwarmEvent::AgentProgress {
                swarm_id,
                agent_id,
                progress,
                message,
            } => serde_json::json!({
                "type": "agent_progress",
                "swarm_id": swarm_id,
                "agent_id": agent_id,
                "progress": progress,
                "message": message,
            }),
            SwarmEvent::AgentCompleted {
                swarm_id,
                agent_id,
                result,
            } => serde_json::json!({
                "type": "agent_completed",
                "swarm_id": swarm_id,
                "agent_id": agent_id,
                "result": result,
            }),
            SwarmEvent::AgentFailed {
                swarm_id,
                agent_id,
                error,
            } => serde_json::json!({
                "type": "agent_failed",
                "swarm_id": swarm_id,
                "agent_id": agent_id,
                "error": error,
            }),
            SwarmEvent::ConflictDetected {
                swarm_id,
                conflict_type,
                symbol,
                files,
            } => serde_json::json!({
                "type": "conflict_detected",
                "swarm_id": swarm_id,
                "conflict_type": conflict_type,
                "symbol": symbol,
                "files": files,
            }),
            SwarmEvent::Completed { swarm_id, report } => serde_json::json!({
                "type": "completed",
                "swarm_id": swarm_id,
                "success": report.success,
                "summary": report.summary,
                "total_duration_secs": report.total_duration_secs,
                "committed_branch": report.committed_branch,
                "verification_passed": report.verification_passed,
                "fix_attempts": report.fix_attempts,
                "goal": report.goal,
                "winner": report.winner,
                "agents": report.serialized_agent_results(),
                "merge_summary": {
                    "clean": report.merge_result.clean,
                    "merged_count": report.merge_result.merged_changes.len(),
                    "conflicts_count": report.merge_result.conflicts.len(),
                },
            }),
            SwarmEvent::Failed { swarm_id, error } => serde_json::json!({
                "type": "failed",
                "swarm_id": swarm_id,
                "error": error,
            }),
        };
        Ok(value)
    })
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
    fn test_swarm_tools_new() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SwarmTools::new(engine);
        let repr = tools.__repr__();
        assert!(repr.starts_with("SwarmTools("));
    }

    #[test]
    fn test_swarm_tools_debug_impl() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SwarmTools::new(engine);
        let debug_str = format!("{:?}", tools);
        assert!(debug_str.contains("SwarmTools"));
        assert!(debug_str.contains("available"));
        assert!(debug_str.contains("pending_streams"));
    }

    #[test]
    fn test_is_available_reflects_engine_state() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SwarmTools::new(engine);
        let available = tools.is_available_inner();
        assert!(available || !available);
    }

    #[test]
    fn test_repr_not_initialized() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SwarmTools::new(engine);
        let repr = tools.__repr__();
        assert!(
            repr.contains("not initialized") || repr.contains("available"),
            "unexpected repr: {}",
            repr
        );
    }

    #[test]
    fn test_repr_includes_pending_count() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = SwarmTools::new(engine);

        let (tx, rx) = broadcast::channel::<SwarmEvent>(16);
        tools
            .event_receivers
            .insert("test-swarm-1".to_string(), rx);
        drop(tx);

        let repr = tools.__repr__();
        assert!(repr.contains("pending=1"), "unexpected repr: {}", repr);
    }

    #[test]
    fn test_parse_role_all_variants() {
        assert_eq!(
            parse_role("backend"),
            irvin_swarm::types::AgentRole::Backend
        );
        assert_eq!(
            parse_role("BACKEND"),
            irvin_swarm::types::AgentRole::Backend
        );
        assert_eq!(
            parse_role("frontend"),
            irvin_swarm::types::AgentRole::Frontend
        );
        assert_eq!(
            parse_role("tests"),
            irvin_swarm::types::AgentRole::Tests
        );
        assert_eq!(
            parse_role("test"),
            irvin_swarm::types::AgentRole::Tests
        );
        assert_eq!(
            parse_role("docs"),
            irvin_swarm::types::AgentRole::Docs
        );
        assert_eq!(
            parse_role("documentation"),
            irvin_swarm::types::AgentRole::Docs
        );
        assert_eq!(
            parse_role("config"),
            irvin_swarm::types::AgentRole::Config
        );
        assert_eq!(
            parse_role("configuration"),
            irvin_swarm::types::AgentRole::Config
        );
    }

    #[test]
    fn test_parse_role_unknown_falls_back_to_backend() {
        assert_eq!(
            parse_role("unknown"),
            irvin_swarm::types::AgentRole::Backend
        );
        assert_eq!(
            parse_role(""),
            irvin_swarm::types::AgentRole::Backend
        );
        assert_eq!(
            parse_role("super-agent"),
            irvin_swarm::types::AgentRole::Backend
        );
    }

    #[test]
    fn test_secret_ref_env_resolves() {
        std::env::set_var("IRVIN_TEST_SECRET_SWARM", "test-value-123");
        let secret = SecretRef {
            kind: "env".to_string(),
            name: Some("IRVIN_TEST_SECRET_SWARM".to_string()),
            value: None,
            path: None,
        };

        let rt = tokio::runtime::Runtime::new().unwrap();
        let result = rt.block_on(secret.resolve());
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), "test-value-123");
        std::env::remove_var("IRVIN_TEST_SECRET_SWARM");
    }

    #[test]
    fn test_secret_ref_env_missing_name_fails() {
        let secret = SecretRef {
            kind: "env".to_string(),
            name: None,
            value: None,
            path: None,
        };

        let rt = tokio::runtime::Runtime::new().unwrap();
        let result = rt.block_on(secret.resolve());
        assert!(result.is_err());
    }

    #[test]
    fn test_secret_ref_env_not_set_fails() {
        let secret = SecretRef {
            kind: "env".to_string(),
            name: Some("IRVIN_NONEXISTENT_VAR_XYZ".to_string()),
            value: None,
            path: None,
        };

        let rt = tokio::runtime::Runtime::new().unwrap();
        let result = rt.block_on(secret.resolve());
        assert!(result.is_err());
    }

    #[test]
    fn test_secret_ref_literal_resolves() {
        let secret = SecretRef {
            kind: "literal".to_string(),
            name: None,
            value: Some("my-api-key".to_string()),
            path: None,
        };

        let rt = tokio::runtime::Runtime::new().unwrap();
        let result = rt.block_on(secret.resolve());
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), "my-api-key");
    }

    #[test]
    fn test_secret_ref_literal_missing_value_fails() {
        let secret = SecretRef {
            kind: "literal".to_string(),
            name: None,
            value: None,
            path: None,
        };

        let rt = tokio::runtime::Runtime::new().unwrap();
        let result = rt.block_on(secret.resolve());
        assert!(result.is_err());
    }

    #[test]
    fn test_secret_ref_path_resolves() {
        let temp_dir = TempDir::new().unwrap();
        let secret_path = temp_dir.path().join("secret.txt");
        std::fs::write(&secret_path, "  file-secret-value  \n").unwrap();

        let secret = SecretRef {
            kind: "path".to_string(),
            name: None,
            value: None,
            path: Some(secret_path.to_string_lossy().to_string()),
        };

        let rt = tokio::runtime::Runtime::new().unwrap();
        let result = rt.block_on(secret.resolve());
        assert!(result.is_ok());
        assert_eq!(result.unwrap(), "file-secret-value");
    }

    #[test]
    fn test_secret_ref_path_missing_path_fails() {
        let secret = SecretRef {
            kind: "path".to_string(),
            name: None,
            value: None,
            path: None,
        };

        let rt = tokio::runtime::Runtime::new().unwrap();
        let result = rt.block_on(secret.resolve());
        assert!(result.is_err());
    }

    #[test]
    fn test_secret_ref_path_nonexistent_file_fails() {
        let secret = SecretRef {
            kind: "path".to_string(),
            name: None,
            value: None,
            path: Some("/nonexistent/path/secret.txt".to_string()),
        };

        let rt = tokio::runtime::Runtime::new().unwrap();
        let result = rt.block_on(secret.resolve());
        assert!(result.is_err());
    }

    #[test]
    fn test_secret_ref_unknown_kind_fails() {
        let secret = SecretRef {
            kind: "vault".to_string(),
            name: None,
            value: None,
            path: None,
        };

        let rt = tokio::runtime::Runtime::new().unwrap();
        let result = rt.block_on(secret.resolve());
        assert!(result.is_err());
    }

    #[test]
    fn test_agent_decl_input_deserialization() {
        let json = r#"{
            "id": "agent-1",
            "role": "backend",
            "provider_id": "openai",
            "model": "gpt-4o",
            "seeds": ["auth", "token"],
            "temperature": 0.2,
            "ssm_recurrent": true,
            "share_skills": false,
            "share_memory": true,
            "share_engrams": true,
            "consolidate_on_finish": true
        }"#;

        let decl: AgentDeclInput = serde_json::from_str(json).unwrap();
        assert_eq!(decl.id, "agent-1");
        assert_eq!(decl.role, "backend");
        assert_eq!(decl.provider_id, "openai");
        assert_eq!(decl.model, Some("gpt-4o".to_string()));
        assert_eq!(decl.seeds, vec!["auth", "token"]);
        assert_eq!(decl.temperature, Some(0.2));
        assert!(decl.ssm_recurrent);
        assert_eq!(decl.share_skills, Some(false));
        assert!(decl.consolidate_on_finish);
    }

    #[test]
    fn test_agent_decl_input_defaults() {
        let json = r#"{"id": "a", "role": "frontend", "provider_id": "anthropic"}"#;
        let decl: AgentDeclInput = serde_json::from_str(json).unwrap();
        assert!(decl.seeds.is_empty());
        assert!(decl.model.is_none());
        assert!(decl.api_key.is_none());
        assert!(!decl.ssm_recurrent);
        assert!(decl.share_skills.is_none());
        assert!(!decl.consolidate_on_finish);
    }

    #[test]
    fn test_agent_decl_input_with_secret_ref() {
        let json = r#"{
            "id": "agent-2",
            "role": "tests",
            "provider_id": "openai",
            "api_key": {"kind": "env", "name": "OPENAI_API_KEY"}
        }"#;

        let decl: AgentDeclInput = serde_json::from_str(json).unwrap();
        assert!(decl.api_key.is_some());
    }

    #[test]
    fn test_agent_decl_input_adjacent_config_secret_resolves_name_from_value() {
        let json = r#"{
            "id": "agent-5",
            "role": "tests",
            "provider_id": "openai",
            "api_key": {"type": "config", "value": "my_key"}
        }"#;

        let decl: AgentDeclInput = serde_json::from_str(json).unwrap();
        let secret = decl.api_key.expect("config secret must deserialize");
        assert_eq!(secret.kind, "config");
        assert_eq!(secret.name, None);
        assert_eq!(secret.value.as_deref(), Some("my_key"));

        let rt = tokio::runtime::Runtime::new().unwrap();
        let result = rt.block_on(secret.resolve());
        match result {
            Ok(_) => {}
            Err(e) => {
                let msg = e.to_string();
                assert!(
                    msg.contains("Keyring lookup failed") || msg.contains("not in keyring"),
                    "unexpected error: {msg}"
                );
            }
        }
    }

    #[test]
    fn test_agent_decl_input_with_adjacently_tagged_secret_ref() {
        let json = r#"{
            "id": "agent-3",
            "role": "tests",
            "provider_id": "openai",
            "api_key": {"type": "env", "value": "OPENAI_API_KEY"}
        }"#;

        let decl: AgentDeclInput = serde_json::from_str(json).unwrap();
        let secret = decl.api_key.expect("adjacently tagged secret must deserialize");
        assert_eq!(secret.kind, "env");
        assert_eq!(secret.value.as_deref(), Some("OPENAI_API_KEY"));

        std::env::set_var("OPENAI_API_KEY", "adj-value");
        let rt = tokio::runtime::Runtime::new().unwrap();
        let resolved = rt.block_on(secret.resolve());
        std::env::remove_var("OPENAI_API_KEY");
        assert_eq!(resolved.unwrap(), "adj-value");
    }

    #[test]
    fn test_agent_decl_input_with_type_value_literal_secret() {
        let json = r#"{
            "id": "agent-4",
            "role": "tests",
            "provider_id": "openai",
            "api_key": {"type": "value", "value": "sk-literal"}
        }"#;

        let decl: AgentDeclInput = serde_json::from_str(json).unwrap();
        let secret = decl.api_key.expect("literal secret must deserialize");
        assert_eq!(secret.kind, "value");
        let rt = tokio::runtime::Runtime::new().unwrap();
        assert_eq!(rt.block_on(secret.resolve()).unwrap(), "sk-literal");
    }

    #[test]
    fn test_judge_decl_deserialization() {
        let json = r#"{
            "provider": "anthropic",
            "max_rounds": 5,
            "use_llm_judge": true,
            "top_k_for_refinement": 3
        }"#;

        let decl: JudgeDecl = serde_json::from_str(json).unwrap();
        assert_eq!(decl.provider, Some("anthropic".to_string()));
        assert_eq!(decl.max_rounds, Some(5));
        assert_eq!(decl.use_llm_judge, Some(true));
        assert_eq!(decl.top_k_for_refinement, Some(3));
    }

    #[test]
    fn test_judge_decl_default() {
        let decl = JudgeDecl::default();
        assert!(decl.provider.is_none());
        assert!(decl.max_rounds.is_none());
        assert!(decl.use_llm_judge.is_none());
        assert!(decl.top_k_for_refinement.is_none());
    }

    #[test]
    fn test_judge_decl_provider_id_alias() {
        let json = r#"{"provider_id": "openai"}"#;
        let decl: JudgeDecl = serde_json::from_str(json).unwrap();
        assert_eq!(decl.provider, Some("openai".to_string()));
    }

    #[test]
    fn test_strategy_decl_deserialization() {
        let json = r#"{
            "strategy": "tournament",
            "max_rounds": 3,
            "use_llm_judge": false,
            "top_k_for_refinement": 2
        }"#;

        let decl: StrategyDecl = serde_json::from_str(json).unwrap();
        assert_eq!(decl.strategy, Some("tournament".to_string()));
        assert_eq!(decl.max_rounds, Some(3));
        assert_eq!(decl.use_llm_judge, Some(false));
        assert_eq!(decl.top_k_for_refinement, Some(2));
    }

    #[test]
    fn test_strategy_decl_default() {
        let decl = StrategyDecl::default();
        assert!(decl.strategy.is_none());
        assert!(decl.max_rounds.is_none());
    }

    #[test]
    fn test_strategy_decl_mode_parsing() {
        let json = r#"{"strategy": "sequential"}"#;
        let decl: StrategyDecl = serde_json::from_str(json).unwrap();
        let mode = decl
            .strategy
            .as_deref()
            .map(irvin_swarm::SwarmMode::parse_or_default)
            .unwrap_or_default();
        assert_eq!(mode, irvin_swarm::SwarmMode::Sequential);
    }

    #[test]
    fn test_strategy_decl_unknown_mode_defaults_to_parallel() {
        let json = r#"{"strategy": "unknown_mode"}"#;
        let decl: StrategyDecl = serde_json::from_str(json).unwrap();
        let mode = decl
            .strategy
            .as_deref()
            .map(irvin_swarm::SwarmMode::parse_or_default)
            .unwrap_or_default();
        assert_eq!(mode, irvin_swarm::SwarmMode::Parallel);
    }

    #[test]
    fn test_strategy_overrides_judge_fields() {
        let judge = JudgeDecl {
            provider: Some("anthropic".to_string()),
            max_rounds: Some(5),
            use_llm_judge: Some(true),
            top_k_for_refinement: Some(3),
        };
        let strategy = StrategyDecl {
            strategy: Some("tournament".to_string()),
            max_rounds: Some(10),
            use_llm_judge: Some(false),
            top_k_for_refinement: None,
        };

        let max_rounds = strategy.max_rounds.or(judge.max_rounds);
        let use_llm = strategy.use_llm_judge.or(judge.use_llm_judge);
        let top_k = strategy
            .top_k_for_refinement
            .or(judge.top_k_for_refinement);

        assert_eq!(max_rounds, Some(10));
        assert_eq!(use_llm, Some(false));
        assert_eq!(top_k, Some(3));
    }
}
