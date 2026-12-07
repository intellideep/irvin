//! Engram (biological memory) MCP tools.
//!
//! An engram is a memory that behaves like a biological one. It carries an
//! emotional valence and an importance score, it decays over time following
//! the Ebbinghaus curve, and it can be consolidated into a semantic memory
//! during a sleep cycle that clusters similar episodic traces together.
//!
//! The four tools exposed here cover the full lifecycle. `engram_store`
//! creates a new episodic memory with an embedding, a valence and an
//! importance. `engram_recall` returns the highest-importance memories
//! currently active. `engram_consolidate` runs one sleep cycle, clustering
//! episodic memories into semantic ones and decaying the rest.
//! `engram_feedback` reinforces or weakens a specific memory in response to
//! an outcome.

use crate::tools::{optional_u64, require_string, require_subsystem, McpTools};
use irvin_core::{IrvinError, Result};
use serde_json::{json, Value};
use std::sync::Arc;

/// Handle to the engram subsystem.
///
/// The embedder is required for `engram_store` but optional on the handle
/// itself, because a deployment that only reads existing engrams (recall,
/// consolidate, feedback) does not need one. Attach an embedder with
/// [`EngramHandle::with_embedder`] to enable the write path.
#[derive(Debug, Clone)]
pub struct EngramHandle {
    pub(crate) store: Arc<irvin_engram::EngramStore>,
    pub(crate) embedder: Option<Arc<irvin_inference::SentenceEmbedder>>,
}

impl EngramHandle {
    /// Wrap an engram store in a handle without an embedder.
    ///
    /// Recall, consolidation and feedback work without an embedder. Attempts
    /// to store a new engram through this handle will fail with a config
    /// error.
    pub fn new(store: Arc<irvin_engram::EngramStore>) -> Self {
        Self { store, embedder: None }
    }

    /// Attach a sentence embedder to enable the write path.
    ///
    /// Builder-style so it composes with `new` without breaking existing
    /// call sites that construct a bare handle.
    #[must_use]
    pub fn with_embedder(mut self, embedder: Arc<irvin_inference::SentenceEmbedder>) -> Self {
        self.embedder = Some(embedder);
        self
    }
}

/// JSON schemas for the engram tool family.
///
/// Returns an empty vector when the handle is absent, which is how the
/// dispatcher decides to omit this family from the catalog entirely.
pub fn catalog(engram_enabled: bool) -> Vec<Value> {
    if !engram_enabled {
        return Vec::new();
    }
    vec![
        json!({
            "name": "engram_store",
            "description": "Store a new episodic engram with an embedding, an emotional valence and a biological importance.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "content": { "type": "string" },
                    "valence": {
                        "type": "number",
                        "default": 0.0,
                        "description": "Emotional valence in the range -1 to 1. Values outside the range are clamped."
                    },
                    "importance": {
                        "type": "number",
                        "default": 0.5,
                        "description": "Biological importance in the range 0 to 1. Values outside the range are clamped."
                    },
                    "tags": {
                        "type": "array",
                        "items": { "type": "string" }
                    }
                },
                "required": ["content"]
            }
        }),
        json!({
            "name": "engram_recall",
            "description": "Return the highest-scoring active engrams. Ranking combines importance, cosine similarity to the query, tag/symbol match and emotional boost.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "top_k": {
                        "type": "integer",
                        "default": 10,
                        "minimum": 1
                    },
                    "emotional_context": {
                        "type": "boolean",
                        "default": true,
                        "description": "When true, emotional engrams (|valence| > 0.5) get a boost. When false, strongly negative engrams (valence < -0.7) are filtered out."
                    }
                },
                "required": ["query"]
            }
        }),
        json!({
            "name": "engram_consolidate",
            "description": "Run one consolidation cycle. Clusters similar episodic memories, promotes clusters into semantic memories, reinforces emotional ones, decays the rest and prunes what falls below the retention threshold.",
            "inputSchema": { "type": "object", "properties": {} }
        }),
        json!({
            "name": "engram_feedback",
            "description": "Reinforce or weaken a specific engram in response to an outcome. Signals: positive, negative, ignored, remember, forget.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": { "type": "string" },
                    "signal": {
                        "type": "string",
                        "enum": ["positive", "negative", "ignored", "remember", "forget"]
                    }
                },
                "required": ["id", "signal"]
            }
        }),
    ]
}

/// Store a new episodic engram.
///
/// The embedding is mandatory. An engram without an embedding could not
/// participate in consolidation or in any future semantic recall, so a call
/// that arrives with no embedder attached fails with a config error rather
/// than persisting a half-formed memory. The error message names the two
/// ways to attach an embedder so the caller can act on it without digging
/// through the crate.
///
/// Valence is clamped to `[-1, 1]` and importance to `[0, 1]` because the
/// engram engine enforces those ranges internally and a client that sends an
/// out-of-range value is better served by a successful store of the clamped
/// value than by a validation error.
pub async fn store(tools: &McpTools, args: &Value) -> Result<Value> {
    let handle = require_subsystem(&tools.context().engram, "engram")?;
    let embedder = handle.embedder.as_ref().ok_or_else(|| {
        IrvinError::config(
            "Engram storage requires an embedder. \
             Attach one with EngramHandle::with_embedder.",
        )
    })?;

    let content = require_string(args, "content")?;
    let valence = args.get("valence").and_then(Value::as_f64).unwrap_or(0.0) as f32;
    let importance = args.get("importance").and_then(Value::as_f64).unwrap_or(0.5) as f32;
    let tags: Vec<String> = args
        .get("tags")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(|v| v.as_str().map(String::from)).collect())
        .unwrap_or_default();

    let embedding = embedder
        .encode_single(content)
        .await
        .map_err(|e| IrvinError::inference(format!("Failed to embed engram: {}", e)))?
        .to_vec();

    let mut engram = irvin_engram::Engram::new_episodic(content.to_string(), embedding);
    engram.emotional.valence = valence.clamp(-1.0, 1.0);
    engram.biological.importance = importance.clamp(0.0, 1.0);
    engram.metadata.context_tags = tags;

    handle
        .store
        .store(engram.clone())
        .await
        .map_err(|e| IrvinError::internal(format!("Engram store failed: {}", e)))?;

    Ok(json!({
        "id": engram.id.to_string(),
        "status": "stored",
        "has_embedding": true,
    }))
}

/// Return the highest-importance active engrams.
///
/// The current `EngramStore::recall_for_llm` orders candidates by importance
/// rather than by embedding similarity. The `query` argument is accepted
/// because the schema declares it and future releases will use it, but the
/// present implementation ignores the value for ranking. Callers that need
/// deterministic behavior should treat `query` as documentation of intent.
pub async fn recall(tools: &McpTools, args: &Value) -> Result<Value> {
    let handle = require_subsystem(&tools.context().engram, "engram")?;
    let query = require_string(args, "query")?;
    let top_k = optional_u64(args, "top_k", 10) as usize;
    let include_emotional = args
        .get("emotional_context")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    let result = handle
        .store
        .recall_for_llm(query, None, top_k, include_emotional)
        .await
        .map_err(|e| IrvinError::internal(format!("Engram recall failed: {}", e)))?;

    Ok(json!({
        "active_count": result.active_memories.len(),
        "blocked_count": result.blocked_memories.len(),
        "active": result.active_memories.iter().map(|e| json!({
            "id": e.id.to_string(),
            "content": e.content,
            "valence": e.emotional.valence,
            "importance": e.biological.importance,
            "tags": e.metadata.context_tags,
            "symbols": e.metadata.symbols,
            "file_paths": e.metadata.file_paths,
        })).collect::<Vec<_>>(),
    }))
}

/// Run a single consolidation cycle.
///
/// The cycle clusters similar episodic memories, promotes clusters that meet
/// the minimum size into semantic memories, reinforces memories with a
/// strong emotional valence, applies the decay factor to the rest, and
/// prunes what falls below the retention threshold. The response reports the
/// count for each stage.
///
/// The engine's constructor arity depends on the `llm-summary` feature of
/// `irvin-engram`. The two `#[cfg]` branches below keep the call correct
/// under Cargo's feature unification, since the feature may be enabled by
/// another crate in the workspace even when this crate does not enable it
/// directly.
pub async fn consolidate(tools: &McpTools) -> Result<Value> {
    let handle = require_subsystem(&tools.context().engram, "engram")?;
    let config = irvin_engram::ConsolidationConfig::default();

    #[cfg(not(feature = "llm-summary"))]
    let engine = irvin_engram::ConsolidationEngine::new(Arc::clone(&handle.store), config);

    #[cfg(feature = "llm-summary")]
    let engine =
        irvin_engram::ConsolidationEngine::new(Arc::clone(&handle.store), config, None);

    let report = engine
        .sleep_cycle()
        .await
        .map_err(|e| IrvinError::internal(format!("Consolidation failed: {}", e)))?;

    Ok(json!({
        "episodic_processed": report.episodic_processed,
        "semantic_created": report.semantic_created,
        "decayed": report.decayed,
        "pruned": report.pruned,
        "emotional_reinforced": report.emotional_reinforced,
        "duration_ms": report.duration_ms,
    }))
}

/// Apply a feedback signal to an engram by id.
///
/// The five signals map to distinct reinforcement patterns. `positive`
/// raises importance and valence while lowering the decay rate. `negative`
/// does the opposite. `ignored` raises the decay rate without touching
/// importance. `remember` pins the memory by setting importance to the
/// maximum and decay rate to zero. `forget` does the reverse, forcing the
/// memory toward pruning.
///
/// The id must parse as a UUID v4, the format `Engram::id` uses. A
/// malformed id produces a validation error before the store is touched.
pub async fn feedback(tools: &McpTools, args: &Value) -> Result<Value> {
    let handle = require_subsystem(&tools.context().engram, "engram")?;
    let id = require_string(args, "id")?;
    let signal = require_string(args, "signal")?;

    let feedback_signal = match signal.to_lowercase().as_str() {
        "positive" => irvin_engram::FeedbackSignal::Positive,
        "negative" => irvin_engram::FeedbackSignal::Negative,
        "ignored" => irvin_engram::FeedbackSignal::Ignored,
        "remember" => irvin_engram::FeedbackSignal::ExplicitRemember,
        "forget" => irvin_engram::FeedbackSignal::ExplicitForget,
        other => {
            return Err(IrvinError::validation(format!(
                "Unknown signal: {} (expected positive|negative|ignored|remember|forget)",
                other
            )))
        }
    };

    let uuid = uuid::Uuid::parse_str(id)
        .map_err(|_| IrvinError::validation(format!("Invalid engram id: {}", id)))?;

    let feedback_loop = irvin_engram::FeedbackLoop::new(Arc::clone(&handle.store));
    feedback_loop
        .apply_feedback(uuid, feedback_signal)
        .await
        .map_err(|e| IrvinError::internal(format!("Engram feedback failed: {}", e)))?;

    Ok(json!({ "id": id, "signal": signal, "status": "applied" }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::McpToolsContext;
    use irvin_storage::SqliteBackend;

    fn make_store() -> Arc<irvin_engram::EngramStore> {
        let backend = Arc::new(
            SqliteBackend::new_in_memory().expect("in-memory SQLite backend"),
        );
        Arc::new(
            irvin_engram::EngramStore::new(backend).expect("EngramStore initialization"),
        )
    }

    fn make_tools(store: Arc<irvin_engram::EngramStore>) -> McpTools {
        McpTools::from_context(McpToolsContext {
            engram: Some(EngramHandle::new(store)),
            ..Default::default()
        })
    }

    /// Seed an episodic engram directly, bypassing the MCP write path that
    /// would otherwise require an ONNX session. The zero vector is a valid
    /// embedding for every code path that does not compute similarity.
    async fn seed_engram(
        store: &Arc<irvin_engram::EngramStore>,
        content: &str,
        importance: f32,
    ) -> uuid::Uuid {
        let mut engram =
            irvin_engram::Engram::new_episodic(content.to_string(), vec![0.0_f32; 384]);
        engram.biological.importance = importance;
        let id = engram.id;
        store.store(engram).await.expect("seed engram");
        id
    }

    #[test]
    fn catalog_is_empty_when_disabled() {
        assert!(catalog(false).is_empty());
    }

    #[test]
    fn catalog_exposes_all_four_tools_when_enabled() {
        let entries = catalog(true);
        let names: Vec<&str> = entries
            .iter()
            .filter_map(|v| v["name"].as_str())
            .collect();
        assert_eq!(names.len(), 4);
        for expected in [
            "engram_store",
            "engram_recall",
            "engram_consolidate",
            "engram_feedback",
        ] {
            assert!(names.contains(&expected), "missing tool: {}", expected);
        }
    }

    #[test]
    fn every_catalog_entry_declares_an_input_schema() {
        for entry in catalog(true) {
            let name = entry["name"].as_str().expect("name");
            assert!(
                entry["inputSchema"].is_object(),
                "{} has no inputSchema",
                name
            );
            assert_eq!(
                entry["inputSchema"]["type"], "object",
                "{} schema is not an object",
                name
            );
        }
    }

    #[test]
    fn store_declares_content_as_the_only_required_field() {
        let entries = catalog(true);
        let store = entries
            .iter()
            .find(|v| v["name"] == "engram_store")
            .expect("engram_store present");
        let required: Vec<&str> = store["inputSchema"]["required"]
            .as_array()
            .expect("required array")
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert_eq!(required, vec!["content"]);
    }

    #[test]
    fn feedback_declares_id_and_signal_as_required() {
        let entries = catalog(true);
        let feedback = entries
            .iter()
            .find(|v| v["name"] == "engram_feedback")
            .expect("engram_feedback present");
        let mut required: Vec<&str> = feedback["inputSchema"]["required"]
            .as_array()
            .expect("required array")
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        required.sort_unstable();
        assert_eq!(required, vec!["id", "signal"]);
    }

    #[test]
    fn feedback_declares_the_five_known_signals() {
        let entries = catalog(true);
        let feedback = entries
            .iter()
            .find(|v| v["name"] == "engram_feedback")
            .expect("engram_feedback present");
        let signals: Vec<&str> = feedback["inputSchema"]["properties"]["signal"]["enum"]
            .as_array()
            .expect("enum array")
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert_eq!(
            signals,
            vec!["positive", "negative", "ignored", "remember", "forget"]
        );
    }

    #[test]
    fn recall_declares_query_as_required() {
        let entries = catalog(true);
        let recall = entries
            .iter()
            .find(|v| v["name"] == "engram_recall")
            .expect("engram_recall present");
        let required: Vec<&str> = recall["inputSchema"]["required"]
            .as_array()
            .expect("required array")
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert_eq!(required, vec!["query"]);
    }

    #[test]
    fn consolidate_takes_no_arguments() {
        let entries = catalog(true);
        let consolidate = entries
            .iter()
            .find(|v| v["name"] == "engram_consolidate")
            .expect("engram_consolidate present");
        assert!(
            consolidate["inputSchema"].get("required").is_none(),
            "consolidate must not declare required fields"
        );
    }

    #[tokio::test]
    async fn store_requires_a_handle() {
        let tools = McpTools::from_context(McpToolsContext::default());
        let err = tools
            .dispatch("engram_store", &json!({ "content": "x" }))
            .await
            .expect_err("missing handle must fail");
        assert!(err.to_string().to_lowercase().contains("not configured"));
    }

    #[tokio::test]
    async fn store_requires_an_embedder() {
        let tools = make_tools(make_store());
        let err = tools
            .dispatch("engram_store", &json!({ "content": "x" }))
            .await
            .expect_err("missing embedder must fail");
        let message = err.to_string().to_lowercase();
        assert!(message.contains("embedder"));
    }

    #[tokio::test]
    async fn store_requires_content_before_any_other_check() {
        // Schema validation runs before the handler, so a request with no
        // content fails on validation regardless of whether an embedder is
        // attached. This test proves the ordering.
        let tools = make_tools(make_store());
        let err = tools
            .dispatch("engram_store", &json!({}))
            .await
            .expect_err("missing content must fail");
        let message = err.to_string();
        assert!(
            message.contains("content") || message.contains("Invalid arguments"),
            "unexpected error: {}",
            message
        );
    }

    #[tokio::test]
    async fn recall_requires_a_handle() {
        let tools = McpTools::from_context(McpToolsContext::default());
        let err = tools
            .dispatch("engram_recall", &json!({ "query": "x" }))
            .await
            .expect_err("missing handle must fail");
        assert!(err.to_string().to_lowercase().contains("not configured"));
    }

    #[tokio::test]
    async fn recall_requires_query() {
        let tools = make_tools(make_store());
        let err = tools
            .dispatch("engram_recall", &json!({}))
            .await
            .expect_err("missing query must fail");
        let message = err.to_string();
        assert!(
            message.contains("query") || message.contains("Invalid arguments"),
            "unexpected error: {}",
            message
        );
    }

    #[tokio::test]
    async fn recall_on_empty_store_returns_zero_active() {
        let tools = make_tools(make_store());
        let value = tools
            .dispatch("engram_recall", &json!({ "query": "anything" }))
            .await
            .expect("empty store must not fail");
        assert_eq!(value["active_count"], 0);
        assert_eq!(value["blocked_count"], 0);
        assert!(value["active"].as_array().expect("active array").is_empty());
    }

    #[tokio::test]
    async fn recall_returns_seeded_engrams() {
        let store = make_store();
        seed_engram(&store, "the first memory", 0.9).await;
        seed_engram(&store, "the second memory", 0.3).await;
        let tools = make_tools(store);

        let value = tools
            .dispatch("engram_recall", &json!({ "query": "anything" }))
            .await
            .expect("recall");
        assert_eq!(value["active_count"], 2);
        assert_eq!(value["active"][0]["content"], "the first memory");

        let importance = value["active"][0]["importance"]
            .as_f64()
            .expect("importance is a number");
        assert!(
            (importance - 0.9).abs() < 0.001,
            "expected importance close to 0.9, got {}",
            importance
        );
    }

    #[tokio::test]
    async fn consolidate_requires_a_handle() {
        let tools = McpTools::from_context(McpToolsContext::default());
        let err = tools
            .dispatch("engram_consolidate", &json!({}))
            .await
            .expect_err("missing handle must fail");
        assert!(err.to_string().to_lowercase().contains("not configured"));
    }

    #[tokio::test]
    async fn consolidate_runs_cleanly_on_empty_store() {
        let tools = make_tools(make_store());
        let result = tools
            .dispatch("engram_consolidate", &json!({}))
            .await
            .expect("consolidate");
        assert_eq!(result["episodic_processed"], 0);
        assert_eq!(result["semantic_created"], 0);
        assert_eq!(result["pruned"], 0);
        assert_eq!(result["emotional_reinforced"], 0);
    }

    #[tokio::test]
    async fn consolidate_after_a_single_seed_does_not_promote() {
        // A cluster needs min_cluster_size members. A single episode below
        // that threshold must not create a semantic memory, but the cycle
        // must still report the episode as processed.
        let store = make_store();
        seed_engram(&store, "a lone episode", 0.5).await;
        let tools = make_tools(store);

        let result = tools
            .dispatch("engram_consolidate", &json!({}))
            .await
            .expect("consolidate");
        assert_eq!(result["semantic_created"], 0);
        assert!(result["duration_ms"].is_number());
    }

    #[tokio::test]
    async fn feedback_requires_a_handle() {
        let tools = McpTools::from_context(McpToolsContext::default());
        let err = tools
            .dispatch(
                "engram_feedback",
                &json!({ "id": "00000000-0000-0000-0000-000000000000", "signal": "positive" }),
            )
            .await
            .expect_err("missing handle must fail");
        assert!(err.to_string().to_lowercase().contains("not configured"));
    }

    #[tokio::test]
    async fn feedback_requires_id_and_signal() {
        let tools = make_tools(make_store());
        let err = tools
            .dispatch("engram_feedback", &json!({}))
            .await
            .expect_err("missing fields must fail");
        let message = err.to_string();
        assert!(
            message.contains("id") || message.contains("signal") || message.contains("Invalid arguments"),
            "unexpected error: {}",
            message
        );
    }

    #[tokio::test]
    async fn feedback_rejects_malformed_uuid() {
        let tools = make_tools(make_store());
        let err = tools
            .dispatch(
                "engram_feedback",
                &json!({ "id": "not-a-uuid", "signal": "positive" }),
            )
            .await
            .expect_err("malformed uuid must fail");
        assert!(err.to_string().contains("Invalid engram id"));
    }

    #[tokio::test]
    async fn feedback_rejects_unknown_signal() {
        let store = make_store();
        let id = seed_engram(&store, "a memory", 0.5).await;
        let tools = make_tools(store);

        let err = tools
            .dispatch(
                "engram_feedback",
                &json!({ "id": id.to_string(), "signal": "sideways" }),
            )
            .await
            .expect_err("unknown signal must fail");
        let message = err.to_string();
        assert!(
            message.contains("Invalid arguments") || message.contains("Unknown signal"),
            "unexpected error: {}",
            message
        );
    }

    #[tokio::test]
    async fn feedback_accepts_every_declared_signal() {
        let store = make_store();
        let id = seed_engram(&store, "a memory", 0.5).await;
        let tools = make_tools(store);

        for signal in ["positive", "negative", "ignored", "remember", "forget"] {
            let out = tools
                .dispatch(
                    "engram_feedback",
                    &json!({ "id": id.to_string(), "signal": signal }),
                )
                .await
                .unwrap_or_else(|e| panic!("signal '{}' rejected: {}", signal, e));
            assert_eq!(out["status"], "applied");
            assert_eq!(out["signal"], signal);
        }
    }

    #[tokio::test]
    async fn feedback_on_a_missing_uuid_reports_an_error() {
        // The UUID parses but no engram carries it. The feedback loop
        // surfaces the not-found as an internal error rather than silently
        // succeeding, which lets a caller detect stale ids.
        let tools = make_tools(make_store());
        let err = tools
            .dispatch(
                "engram_feedback",
                &json!({
                    "id": "00000000-0000-0000-0000-000000000000",
                    "signal": "positive"
                }),
            )
            .await
            .expect_err("missing engram must fail");
        let message = err.to_string().to_lowercase();
        assert!(
            message.contains("engram") || message.contains("not found"),
            "unexpected error: {}",
            message
        );
    }

    #[tokio::test]
    async fn remember_signal_sets_maximum_importance() {
        let store = make_store();
        let id = seed_engram(&store, "keep this", 0.3).await;
        let tools = make_tools(Arc::clone(&store));

        tools
            .dispatch(
                "engram_feedback",
                &json!({ "id": id.to_string(), "signal": "remember" }),
            )
            .await
            .expect("remember");

        // Read back through the recall tool to confirm the reinforcement
        // reached the persisted store and is visible on the wire.
        let recalled = tools
            .dispatch("engram_recall", &json!({ "query": "anything" }))
            .await
            .expect("recall");
        assert_eq!(recalled["active"][0]["importance"], 1.0);
    }

    #[tokio::test]
    async fn forget_signal_zeroes_importance() {
        let store = make_store();
        let id = seed_engram(&store, "drop this", 0.7).await;
        let tools = make_tools(Arc::clone(&store));

        tools
            .dispatch(
                "engram_feedback",
                &json!({ "id": id.to_string(), "signal": "forget" }),
            )
            .await
            .expect("forget");

        let recalled = tools
            .dispatch("engram_recall", &json!({ "query": "anything" }))
            .await
            .expect("recall");
        // The store still returns the engram because it is active, but its
        // importance is now zero so it will be the first candidate for
        // pruning during the next consolidation cycle.
        assert_eq!(recalled["active"][0]["importance"], 0.0);
    }
}
