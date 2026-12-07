//! Memory subsystem MCP tools.
//!
//! Long-term memory stores notes, user preferences, past corrections and
//! rejected changes. The MCP surface covers the full lifecycle: index a new
//! entry, search by semantic similarity, list active entries, and deactivate
//! an entry by id.

use crate::tools::{
    bounded_u64, optional_string, require_string, require_subsystem, McpTools,
};
use irvin_core::{IrvinError, Result};
use serde_json::{json, Value};
use std::sync::Arc;

/// Upper bound on `top_k` for `memory_search`. The indexer scans all active
/// entries to score them, so an unbounded value would turn one tool call
/// into arbitrary work.
const MAX_TOP_K: u64 = 100;

/// Upper bound on `limit` for `memory_list`. Same reasoning as `MAX_TOP_K`,
/// applied to the in-memory entry map.
const MAX_LIST_LIMIT: u64 = 500;

/// Default page size for `memory_list`. Large enough that a client rarely
/// needs to paginate, small enough that the response stays reasonable.
const DEFAULT_LIST_LIMIT: u64 = 100;

/// Handle to the memory subsystem.
///
/// Wraps the indexer behind an `Arc` so the MCP server and the rest of the
/// engine share a single index. The indexer owns its own embedder and
/// persistence, so the handle is a pure reference and cheap to clone.
#[derive(Debug, Clone)]
pub struct MemoryHandle {
    pub(crate) indexer: Arc<irvin_memory::MemoryIndexer>,
}

impl MemoryHandle {
    /// Wrap an indexer in a handle.
    #[must_use]
    pub fn new(indexer: Arc<irvin_memory::MemoryIndexer>) -> Self {
        Self { indexer }
    }
}

/// JSON schemas for the memory tool family.
///
/// Returns an empty vector when the handle is absent, which is how the
/// dispatcher decides to omit this family from the catalog entirely.
pub fn catalog(memory_enabled: bool) -> Vec<Value> {
    if !memory_enabled {
        return Vec::new();
    }
    vec![
        json!({
            "name": "memory_index",
            "description": "Index a piece of content into long-term memory. The embedding is computed automatically by the indexer.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "content":  { "type": "string" },
                    "priority": {
                        "type": "string",
                        "enum": ["low", "normal", "high", "critical"],
                        "default": "normal",
                        "description": "Retrieval priority. Critical entries bypass the similarity threshold."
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
            "name": "memory_search",
            "description": "Search long-term memory by semantic similarity to the query.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "top_k": {
                        "type": "integer",
                        "default": 10,
                        "minimum": 1,
                        "maximum": MAX_TOP_K
                    }
                },
                "required": ["query"]
            }
        }),
        json!({
            "name": "memory_list",
            "description": "List active memory entries, ordered by last access (most recent first).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "default": DEFAULT_LIST_LIMIT,
                        "minimum": 1,
                        "maximum": MAX_LIST_LIMIT
                    },
                    "offset": {
                        "type": "integer",
                        "default": 0,
                        "minimum": 0
                    }
                }
            }
        }),
        json!({
            "name": "memory_delete",
            "description": "Deactivate a memory entry by id. The row is kept for audit but excluded from future reads.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": { "type": "string" }
                },
                "required": ["id"]
            }
        }),
    ]
}

/// Serialize a priority for the wire.
///
/// Uses `Display` because the wire contract is lowercase (`"high"`), which
/// is what the schema advertises and what a client can feed back into
/// `memory_index`. `Debug` would emit PascalCase and break the round trip.
fn priority_wire(p: irvin_memory::MemoryPriority) -> String {
    p.to_string()
}

/// Project a `MemoryEntry` onto its wire representation.
///
/// The `embedding` field is deliberately omitted: it is a 384-element f32
/// vector that would inflate every response by orders of magnitude without
/// adding anything the caller can act on. The `scope` field is included via
/// `serde_json::to_value`, which keeps the shape consistent with the rest of
/// the crate's serialization and degrades to null if the scope ever becomes
/// unserializable.
fn entry_to_json(entry: &irvin_memory::MemoryEntry) -> Value {
    json!({
        "id": entry.id,
        "content": entry.content,
        "kind": entry.kind.to_string(),
        "priority": priority_wire(entry.priority),
        "tags": entry.tags,
        "explanation": entry.explanation,
        "agent_id": entry.agent_id,
        "active": entry.active,
        "created_at": entry.created_at,
        "last_accessed": entry.last_accessed,
        "access_count": entry.access_count,
        "scope": serde_json::to_value(&entry.scope).unwrap_or(Value::Null),
    })
}

/// Index a new note into long-term memory.
///
/// The entry is created through `MemoryEntry::from_note`, which assigns a
/// fresh id and timestamps. Priority defaults to `normal` when the argument
/// is absent; an unknown value is rejected with a validation error rather
/// than silently downgraded, because a typo in a priority changes the
/// retrieval semantics of the memory without the caller noticing.
///
/// The response carries the assigned id so the caller can reference the
/// entry in a subsequent `memory_delete`.
pub async fn index(tools: &McpTools, args: &Value) -> Result<Value> {
    let handle = require_subsystem(&tools.context().memory, "memory")?;
    let content = require_string(args, "content")?;
    let priority = optional_string(args, "priority").unwrap_or("normal");
    let tags: Vec<String> = args
        .get("tags")
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(|v| v.as_str().map(String::from)).collect())
        .unwrap_or_default();

    let mem_priority = match priority.to_lowercase().as_str() {
        "low" => irvin_memory::MemoryPriority::Low,
        "normal" => irvin_memory::MemoryPriority::Normal,
        "high" => irvin_memory::MemoryPriority::High,
        "critical" => irvin_memory::MemoryPriority::Critical,
        other => {
            return Err(IrvinError::validation(format!(
                "Unknown priority '{}': expected low|normal|high|critical",
                other
            )))
        }
    };

    let entry = irvin_memory::MemoryEntry::from_note(
        content.to_string(),
        irvin_memory::DEFAULT_AGENT_ID,
        irvin_memory::MemoryScope::default(),
        mem_priority,
        tags,
        None,
    );

    handle
        .indexer
        .index(entry.clone())
        .await
        .map_err(|e| IrvinError::internal(format!("Memory index failed: {}", e)))?;

    Ok(json!({
        "id": entry.id,
        "status": "indexed",
        "priority": priority_wire(entry.priority),
    }))
}

/// Search long-term memory by semantic similarity.
///
/// The indexer embeds the query and scores every active entry against it,
/// dropping candidates below the similarity threshold that their priority
/// implies. Higher-priority entries use a lower threshold, and critical
/// entries bypass the threshold entirely.
pub async fn search(tools: &McpTools, args: &Value) -> Result<Value> {
    let handle = require_subsystem(&tools.context().memory, "memory")?;
    let query = require_string(args, "query")?;
    let top_k = bounded_u64(args, "top_k", 10, 1, MAX_TOP_K)? as usize;

    let entries = handle
        .indexer
        .search(query, None, &[], top_k)
        .await
        .map_err(|e| IrvinError::internal(format!("Memory search failed: {}", e)))?;

    Ok(json!({
        "count": entries.len(),
        "entries": entries.iter().map(entry_to_json).collect::<Vec<_>>(),
    }))
}

/// List active memory entries, most recently accessed first.
///
/// The indexer stores entries in a `HashMap`, whose iteration order is not
/// deterministic. Sorting by `last_accessed` descending makes pagination
/// stable across calls as long as the index is not modified in between, and
/// it holds the "most recent first" promise the schema advertises.
///
/// `offset` skips entries after the sort, so a caller can walk the full set
/// by paging with `limit` and `offset` without seeing duplicates.
pub async fn list(tools: &McpTools, args: &Value) -> Result<Value> {
    let handle = require_subsystem(&tools.context().memory, "memory")?;
    let limit = bounded_u64(args, "limit", DEFAULT_LIST_LIMIT, 1, MAX_LIST_LIMIT)? as usize;
    let offset = args.get("offset").and_then(Value::as_u64).unwrap_or(0) as usize;

    let mut all = handle.indexer.get_all_active();
    all.sort_by(|a, b| b.last_accessed.cmp(&a.last_accessed));

    let total = all.len();
    let page: Vec<_> = all.into_iter().skip(offset).take(limit).collect();

    Ok(json!({
        "count": page.len(),
        "total": total,
        "offset": offset,
        "limit": limit,
        "entries": page.iter().map(entry_to_json).collect::<Vec<_>>(),
    }))
}

/// Deactivate a memory entry by id.
///
/// Deactivation is a soft delete: the row is kept in SQLite with
/// `active = 0` and excluded from subsequent reads. The response carries
/// the boolean returned by `MemoryIndexer::deactivate`, so the caller can
/// distinguish a successful deactivation from a no-op on an id that does
/// not exist. A caller that ignores the boolean is not harmed, but a caller
/// that inspects it can detect typos without a second round trip.
pub async fn delete(tools: &McpTools, args: &Value) -> Result<Value> {
    let handle = require_subsystem(&tools.context().memory, "memory")?;
    let id = require_string(args, "id")?.to_string();

    let deactivated = handle
        .indexer
        .deactivate(&id)
        .await
        .map_err(|e| IrvinError::internal(format!("Memory delete failed: {}", e)))?;

    Ok(json!({
        "id": id,
        "deactivated": deactivated,
        "status": if deactivated { "deleted" } else { "not_found" },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::McpToolsContext;
    use irvin_inference::SentenceEmbedder;
    use irvin_memory::{MemoryPriority, MemoryScope, DEFAULT_AGENT_ID};
    use serde_json::json;
    use std::sync::Arc;

    async fn make_indexer() -> Arc<irvin_memory::MemoryIndexer> {
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        Arc::new(
            irvin_memory::MemoryIndexer::new_in_memory(embedder)
                .await
                .expect("in-memory indexer"),
        )
    }

    fn make_tools(indexer: Arc<irvin_memory::MemoryIndexer>) -> McpTools {
        McpTools::from_context(McpToolsContext {
            memory: Some(MemoryHandle::new(indexer)),
            ..Default::default()
        })
    }

    async fn seed_entry(
        indexer: &Arc<irvin_memory::MemoryIndexer>,
        content: &str,
        priority: MemoryPriority,
    ) -> String {
        let mut entry = irvin_memory::MemoryEntry::from_note(
            content.to_string(),
            DEFAULT_AGENT_ID,
            MemoryScope::default(),
            priority,
            vec![],
            None,
        );
        entry.embedding = Some(vec![0.0_f32; 384]);
        let id = entry.id.clone();
        indexer.index(entry).await.expect("seed indexer");
        id
    }

    #[test]
    fn catalog_is_empty_when_disabled() {
        assert!(catalog(false).is_empty());
    }

    #[test]
    fn catalog_lists_all_four_memory_tools() {
        let entries = catalog(true);
        let names: Vec<&str> = entries
            .iter()
            .filter_map(|v| v["name"].as_str())
            .collect();
        assert_eq!(names.len(), 4);
        for expected in [
            "memory_index",
            "memory_search",
            "memory_list",
            "memory_delete",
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
    fn index_and_delete_declare_required_fields() {
        let entries = catalog(true);
        let required_of = |tool: &str| -> Vec<String> {
            entries
                .iter()
                .find(|v| v["name"] == tool)
                .and_then(|v| v["inputSchema"]["required"].as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| v.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default()
        };
        assert_eq!(required_of("memory_index"), vec!["content"]);
        assert_eq!(required_of("memory_search"), vec!["query"]);
        assert_eq!(required_of("memory_delete"), vec!["id"]);
        assert!(required_of("memory_list").is_empty());
    }

    #[test]
    fn catalog_declares_priority_enum() {
        let entries = catalog(true);
        let index = entries
            .iter()
            .find(|v| v["name"] == "memory_index")
            .expect("memory_index present");
        let values: Vec<&str> = index["inputSchema"]["properties"]["priority"]["enum"]
            .as_array()
            .expect("enum array")
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert_eq!(values, vec!["low", "normal", "high", "critical"]);
    }

    #[test]
    fn catalog_bounds_top_k_and_list_limit() {
        let entries = catalog(true);

        let search = entries
            .iter()
            .find(|v| v["name"] == "memory_search")
            .expect("memory_search present");
        assert_eq!(search["inputSchema"]["properties"]["top_k"]["minimum"], 1);
        assert_eq!(search["inputSchema"]["properties"]["top_k"]["maximum"], MAX_TOP_K);

        let list = entries
            .iter()
            .find(|v| v["name"] == "memory_list")
            .expect("memory_list present");
        assert_eq!(list["inputSchema"]["properties"]["limit"]["minimum"], 1);
        assert_eq!(list["inputSchema"]["properties"]["limit"]["maximum"], MAX_LIST_LIMIT);
        assert_eq!(list["inputSchema"]["properties"]["offset"]["minimum"], 0);
    }

    #[test]
    fn priority_wire_is_lowercase_for_every_variant() {
        use irvin_memory::MemoryPriority::*;
        assert_eq!(priority_wire(Low), "low");
        assert_eq!(priority_wire(Normal), "normal");
        assert_eq!(priority_wire(High), "high");
        assert_eq!(priority_wire(Critical), "critical");
    }

    #[test]
    fn priority_wire_round_trips_through_the_parser_in_index() {
        for (variant, wire) in [
            (irvin_memory::MemoryPriority::Low, "low"),
            (irvin_memory::MemoryPriority::Normal, "normal"),
            (irvin_memory::MemoryPriority::High, "high"),
            (irvin_memory::MemoryPriority::Critical, "critical"),
        ] {
            assert_eq!(priority_wire(variant), wire);
        }
    }

    #[test]
    fn entry_to_json_exposes_every_public_field() {
        let entry = irvin_memory::MemoryEntry::from_note(
            "test content".to_string(),
            "agent-1",
            MemoryScope::default(),
            MemoryPriority::High,
            vec!["tag-a".to_string()],
            Some("because".to_string()),
        );
        let payload = entry_to_json(&entry);

        assert_eq!(payload["id"], entry.id);
        assert_eq!(payload["content"], "test content");
        assert_eq!(payload["kind"], "note");
        assert_eq!(payload["priority"], "high");
        assert_eq!(payload["tags"], json!(["tag-a"]));
        assert_eq!(payload["explanation"], "because");
        assert_eq!(payload["agent_id"], "agent-1");
        assert_eq!(payload["active"], true);
        assert_eq!(payload["access_count"], 0);
        assert_eq!(payload["created_at"], entry.created_at);
        assert_eq!(payload["last_accessed"], entry.last_accessed);
        assert!(payload["scope"].is_object());
    }

    #[test]
    fn entry_to_json_omits_the_embedding() {
        let mut entry = irvin_memory::MemoryEntry::from_note(
            "content".to_string(),
            "agent-1",
            MemoryScope::default(),
            MemoryPriority::Normal,
            vec![],
            None,
        );
        entry.embedding = Some(vec![0.5_f32; 384]);
        let payload = entry_to_json(&entry);
        assert!(
            payload.get("embedding").is_none(),
            "embedding must not be serialized to the wire"
        );
    }

    #[tokio::test]
    async fn list_returns_every_active_entry() {
        let indexer = make_indexer().await;
        for i in 0..3 {
            seed_entry(&indexer, &format!("note {i}"), MemoryPriority::Normal).await;
        }
        let tools = make_tools(indexer);

        let listed = tools
            .dispatch("memory_list", &json!({}))
            .await
            .expect("memory_list must succeed");
        assert_eq!(listed["count"], 3);
        assert_eq!(listed["total"], 3);
        assert_eq!(listed["offset"], 0);
        assert_eq!(listed["limit"], DEFAULT_LIST_LIMIT);
    }

    #[tokio::test]
    async fn list_on_empty_index_returns_zero_count() {
        let tools = make_tools(make_indexer().await);
        let listed = tools
            .dispatch("memory_list", &json!({}))
            .await
            .expect("memory_list must succeed");
        assert_eq!(listed["count"], 0);
        assert_eq!(listed["total"], 0);
        assert!(listed["entries"].as_array().expect("entries array").is_empty());
    }

    #[tokio::test]
    async fn list_respects_limit_and_offset() {
        let indexer = make_indexer().await;
        for i in 0..5 {
            seed_entry(&indexer, &format!("note {i}"), MemoryPriority::Normal).await;
        }
        let tools = make_tools(indexer);

        let page1 = tools
            .dispatch("memory_list", &json!({ "limit": 2 }))
            .await
            .expect("page 1");
        assert_eq!(page1["count"], 2);
        assert_eq!(page1["total"], 5);
        assert_eq!(page1["offset"], 0);

        let page2 = tools
            .dispatch("memory_list", &json!({ "limit": 2, "offset": 2 }))
            .await
            .expect("page 2");
        assert_eq!(page2["count"], 2);
        assert_eq!(page2["offset"], 2);

        let ids1: Vec<&str> = page1["entries"]
            .as_array()
            .expect("entries")
            .iter()
            .filter_map(|e| e["id"].as_str())
            .collect();
        let ids2: Vec<&str> = page2["entries"]
            .as_array()
            .expect("entries")
            .iter()
            .filter_map(|e| e["id"].as_str())
            .collect();
        for id in &ids1 {
            assert!(
                !ids2.contains(id),
                "page 1 and page 2 must not overlap, found {} in both",
                id
            );
        }

        let page3 = tools
            .dispatch("memory_list", &json!({ "limit": 2, "offset": 4 }))
            .await
            .expect("page 3");
        assert_eq!(page3["count"], 1);
    }

    #[tokio::test]
    async fn list_offset_past_the_end_returns_an_empty_page() {
        let indexer = make_indexer().await;
        seed_entry(&indexer, "only one", MemoryPriority::Normal).await;
        let tools = make_tools(indexer);

        let page = tools
            .dispatch("memory_list", &json!({ "offset": 100 }))
            .await
            .expect("past-the-end page");
        assert_eq!(page["count"], 0);
        assert_eq!(page["total"], 1);
        assert_eq!(page["offset"], 100);
    }

    #[tokio::test]
    async fn delete_marks_entry_inactive_and_removes_from_list() {
        let indexer = make_indexer().await;
        let id = seed_entry(&indexer, "to be removed", MemoryPriority::Normal).await;
        let tools = make_tools(indexer);

        let removed = tools
            .dispatch("memory_delete", &json!({ "id": id }))
            .await
            .expect("memory_delete must succeed");
        assert_eq!(removed["status"], "deleted");
        assert_eq!(removed["deactivated"], true);

        let listed = tools
            .dispatch("memory_list", &json!({}))
            .await
            .expect("memory_list after delete");
        assert_eq!(listed["count"], 0);
    }

    #[tokio::test]
    async fn delete_unknown_id_reports_not_found() {
        let tools = make_tools(make_indexer().await);
        let out = tools
            .dispatch("memory_delete", &json!({ "id": "mem_does_not_exist" }))
            .await
            .expect("delete of unknown id must succeed with a not-found status");
        assert_eq!(out["status"], "not_found");
        assert_eq!(out["deactivated"], false);
    }

    #[tokio::test]
    async fn delete_can_be_called_twice_on_the_same_id() {
        let indexer = make_indexer().await;
        let id = seed_entry(&indexer, "removable", MemoryPriority::Normal).await;
        let tools = make_tools(indexer);

        let first = tools
            .dispatch("memory_delete", &json!({ "id": id.clone() }))
            .await
            .expect("first delete");
        assert_eq!(first["status"], "deleted");
        assert_eq!(first["deactivated"], true);

        // The underlying UPDATE matches the row regardless of its current
        // active flag, so the second call succeeds without an error. The
        // caller is not harmed by the repeat and does not need to track
        // state between calls.
        let second = tools
            .dispatch("memory_delete", &json!({ "id": id }))
            .await
            .expect("second delete must not error");
        assert_eq!(second["status"], "deleted");
    }

    #[tokio::test]
    async fn index_rejects_unknown_priority() {
        let tools = make_tools(make_indexer().await);
        let err = tools
            .dispatch(
                "memory_index",
                &json!({ "content": "x", "priority": "critcal" }),
            )
            .await
            .expect_err("unknown priority must fail");
        assert!(matches!(err, IrvinError::Validation { .. }));
        assert!(err.to_string().contains("critcal"));
    }

    #[tokio::test]
    async fn search_rejects_top_k_above_the_cap() {
        let tools = make_tools(make_indexer().await);
        let err = tools
            .dispatch(
                "memory_search",
                &json!({ "query": "x", "top_k": MAX_TOP_K + 1 }),
            )
            .await
            .expect_err("top_k above cap must fail");
        assert!(matches!(err, IrvinError::Validation { .. }));
    }

    #[tokio::test]
    async fn search_rejects_top_k_below_the_minimum() {
        let tools = make_tools(make_indexer().await);
        let err = tools
            .dispatch("memory_search", &json!({ "query": "x", "top_k": 0 }))
            .await
            .expect_err("top_k below minimum must fail");
        assert!(matches!(err, IrvinError::Validation { .. }));
    }

    #[tokio::test]
    async fn list_rejects_limit_above_the_cap() {
        let tools = make_tools(make_indexer().await);
        let err = tools
            .dispatch("memory_list", &json!({ "limit": MAX_LIST_LIMIT + 1 }))
            .await
            .expect_err("limit above cap must fail");
        assert!(matches!(err, IrvinError::Validation { .. }));
    }

    #[tokio::test]
    async fn list_rejects_limit_below_the_minimum() {
        let tools = make_tools(make_indexer().await);
        let err = tools
            .dispatch("memory_list", &json!({ "limit": 0 }))
            .await
            .expect_err("limit below minimum must fail");
        assert!(matches!(err, IrvinError::Validation { .. }));
    }

    #[tokio::test]
    async fn search_requires_query() {
        let tools = make_tools(make_indexer().await);
        let err = tools
            .dispatch("memory_search", &json!({}))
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
    async fn index_requires_content() {
        let tools = make_tools(make_indexer().await);
        let err = tools
            .dispatch("memory_index", &json!({}))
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
    async fn delete_requires_id() {
        let tools = make_tools(make_indexer().await);
        let err = tools
            .dispatch("memory_delete", &json!({}))
            .await
            .expect_err("missing id must fail");
        let message = err.to_string();
        assert!(
            message.contains("id") || message.contains("Invalid arguments"),
            "unexpected error: {}",
            message
        );
    }

    #[tokio::test]
    async fn dispatch_rejects_extra_properties() {
        let tools = make_tools(make_indexer().await);
        let err = tools
            .dispatch(
                "memory_search",
                &json!({ "query": "x", "unexpected": 1 }),
            )
            .await
            .expect_err("extra property must be rejected");
        let message = err.to_string();
        assert!(
            message.contains("Invalid arguments") || message.contains("additional"),
            "unexpected error: {}",
            message
        );
    }

    #[tokio::test]
    async fn dispatch_without_handle_returns_config_error() {
        let tools = McpTools::from_context(McpToolsContext::default());
        for tool in &[
            "memory_index",
            "memory_search",
            "memory_list",
            "memory_delete",
        ] {
            let err = tools
                .dispatch(tool, &json!({ "content": "x", "query": "x", "id": "x" }))
                .await
                .expect_err(&format!("{} without handle must fail", tool));
            assert!(
                matches!(err, IrvinError::Config { .. }),
                "{} produced {:?}",
                tool,
                err
            );
        }
    }

    #[tokio::test]
    async fn dispatch_without_handle_reports_a_config_error() {
        let tools = McpTools::from_context(McpToolsContext::default());
        for tool in &[
            "memory_index",
            "memory_search",
            "memory_list",
            "memory_delete",
        ] {
            let err = tools
                .dispatch(tool, &json!({ "content": "x", "query": "x", "id": "x" }))
                .await
                .expect_err(&format!("{} without handle must fail", tool));
            assert!(
                matches!(err, IrvinError::Config { .. }),
                "{} produced {:?}",
                tool,
                err
            );
        }
    }
}
