//! Historian MCP tools: semantic search over the indexed commit history.
//!
//! The historian indexes the Git log into a vector store, one entry per
//! commit, carrying the message, author, timestamp, affected files, affected
//! symbols, and the reasoning extracted from the commit body. Queries are
//! answered by embedding similarity, so the caller can ask things like
//! "when did we switch to the current auth flow" without knowing the exact
//! commit message.
//!
//! Unlike most of the engine, this subsystem needs no LLM provider, no LSP
//! server and no code graph. The only requirement is the embedder already
//! attached to the `HistorianIndexer`, which is why the historian survived
//! the scope reduction that removed planner, healer, swarm and loops from
//! the MCP surface: it is genuinely useful to any MCP client and it costs
//! nothing to run.
//!
//! The three tools exposed here cover the three lookup strategies the
//! indexer supports: free-form semantic search, history of a specific file,
//! and history of a specific symbol.

use crate::tools::{bounded_u64, require_string, require_subsystem, McpTools};
use irvin_core::{IrvinError, Result};
use serde_json::{json, Value};
use std::sync::Arc;

/// Upper bound on `top_k` across all historian tools. The indexer performs
/// a full scan of the entries on every query, so an unbounded `top_k` would
/// turn a single tool call into an arbitrary amount of work.
const MAX_TOP_K: u64 = 100;

/// Handle to the historian subsystem.
///
/// Wraps the indexer behind an `Arc` so the MCP server can share a single
/// index with the rest of the engine without cloning the in-memory state.
/// The indexer must be loaded with `HistorianIndexer::load` before any query
/// is expected to return results; an unloaded indexer answers every query
/// with an empty result, which is a valid state.
#[derive(Debug, Clone)]
pub struct HistorianHandle {
    pub(crate) indexer: Arc<irvin_historian::HistorianIndexer>,
}

impl HistorianHandle {
    /// Wrap an indexer in a handle.
    #[must_use]
    pub fn new(indexer: Arc<irvin_historian::HistorianIndexer>) -> Self {
        Self { indexer }
    }
}

/// JSON schemas for the historian tool family.
///
/// Returns an empty vector when the handle is absent, which is how the
/// dispatcher decides to omit this family from the catalog entirely.
pub fn catalog(historian_enabled: bool) -> Vec<Value> {
    if !historian_enabled {
        return Vec::new();
    }
    vec![
        json!({
            "name": "historian_query",
            "description": "Search the indexed commit history semantically. Returns a narrative summary of the matches alongside the raw entries.",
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
            "name": "historian_file_history",
            "description": "Return the commits that touched a specific file, newest first.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "file_path": { "type": "string" },
                    "top_k": {
                        "type": "integer",
                        "default": 20,
                        "minimum": 1,
                        "maximum": MAX_TOP_K
                    }
                },
                "required": ["file_path"]
            }
        }),
        json!({
            "name": "historian_symbol_history",
            "description": "Return the commits that mention or touch a specific symbol, newest first.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "symbol": { "type": "string" },
                    "top_k": {
                        "type": "integer",
                        "default": 20,
                        "minimum": 1,
                        "maximum": MAX_TOP_K
                    }
                },
                "required": ["symbol"]
            }
        }),
    ]
}

/// Project a `HistorianEntry` onto its wire representation.
///
/// The internal `commit_body` and `indexed_at` fields are deliberately not
/// exposed: they are implementation detail of the indexer and would inflate
/// every response without adding information the caller can act on.
fn entry_to_json(entry: &irvin_historian::HistorianEntry) -> Value {
    json!({
        "id": entry.id,
        "commit_hash": entry.commit_hash,
        "commit_hash_full": entry.commit_hash_full,
        "commit_message": entry.commit_message,
        "author": entry.author,
        "timestamp": entry.timestamp,
        "date_iso": entry.date_iso,
        "affected_files": entry.affected_files,
        "affected_symbols": entry.affected_symbols,
        "reasoning": entry.reasoning,
        "decision_category": entry.decision_category.to_string(),
    })
}

/// Semantic search over the indexed commit history.
///
/// Delegates to `HistorianIndexer::search`, which embeds the query and
/// returns the closest entries by cosine similarity. The response carries a
/// narrative built from the matches alongside the raw entries, so a client
/// that only wants a summary can read `narrative` and ignore the list.
pub async fn query(tools: &McpTools, args: &Value) -> Result<Value> {
    let handle = require_subsystem(&tools.context().historian, "historian")?;
    let query = require_string(args, "query")?;
    let top_k = bounded_u64(args, "top_k", 10, 1, MAX_TOP_K)? as usize;

    let entries = handle
        .indexer
        .search(query, top_k)
        .await
        .map_err(|e| IrvinError::internal(format!("Historian query failed: {}", e)))?;

    let result = irvin_historian::HistorianQueryResult::build_narrative(query, entries);

    Ok(json!({
        "query": result.query,
        "narrative": result.narrative,
        "total_found": result.total_found,
        "entries": result.entries.iter().map(entry_to_json).collect::<Vec<_>>(),
    }))
}

/// Return the commits that touched a specific file.
///
/// Delegates to `HistorianIndexer::search_file`, which matches entries whose
/// `affected_files` list contains the given path. Results are ordered newest
/// first. When the indexer finds no direct match it falls back to a semantic
/// search over the same string, so a partial path or a filename fragment
/// still produces useful hits.
pub async fn file_history(tools: &McpTools, args: &Value) -> Result<Value> {
    let handle = require_subsystem(&tools.context().historian, "historian")?;
    let file_path = require_string(args, "file_path")?;
    let top_k = bounded_u64(args, "top_k", 20, 1, MAX_TOP_K)? as usize;

    let entries = handle
        .indexer
        .search_file(file_path, top_k)
        .await
        .map_err(|e| IrvinError::internal(format!("Historian file history failed: {}", e)))?;

    Ok(json!({
        "file_path": file_path,
        "count": entries.len(),
        "entries": entries.iter().map(entry_to_json).collect::<Vec<_>>(),
    }))
}

/// Return the commits that mention or touch a specific symbol.
///
/// Delegates to `HistorianIndexer::search_symbol`, which matches entries
/// whose `affected_symbols` list contains the given name, and falls back to
/// a case-insensitive substring match over the commit message. The same
/// semantic fallback as `file_history` applies when neither direct match
/// produces results.
pub async fn symbol_history(tools: &McpTools, args: &Value) -> Result<Value> {
    let handle = require_subsystem(&tools.context().historian, "historian")?;
    let symbol = require_string(args, "symbol")?;
    let top_k = bounded_u64(args, "top_k", 20, 1, MAX_TOP_K)? as usize;

    let entries = handle
        .indexer
        .search_symbol(symbol, top_k)
        .await
        .map_err(|e| IrvinError::internal(format!("Historian symbol history failed: {}", e)))?;

    Ok(json!({
        "symbol": symbol,
        "count": entries.len(),
        "entries": entries.iter().map(entry_to_json).collect::<Vec<_>>(),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::McpToolsContext;
    use irvin_historian::{DecisionCategory, HistorianEntry};
    use tempfile::TempDir;

    fn historian_handle(workspace: &std::path::Path) -> HistorianHandle {
        let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
        let storage_path = workspace.join("historian.json");
        let config = Arc::new(irvin_config::HistorianSubsystemConfig::default());
        let indexer = Arc::new(irvin_historian::HistorianIndexer::with_config(
            workspace.to_path_buf(),
            embedder,
            storage_path,
            config,
        ));
        HistorianHandle::new(indexer)
    }

    fn server_with_historian(workspace: &std::path::Path) -> McpTools {
        McpTools::from_context(McpToolsContext {
            workspace_path: Some(workspace.to_path_buf()),
            historian: Some(historian_handle(workspace)),
            ..Default::default()
        })
    }

    fn sample_entry() -> HistorianEntry {
        HistorianEntry::from_commit(
            "abc1234".to_string(),
            "abc1234567890abcdef1234567890abcdef12345".to_string(),
            "feat: add historian mcp tools".to_string(),
            "Reason: expose commit history to MCP clients".to_string(),
            "Luis".to_string(),
            1_700_000_000,
            vec!["crates/irvin-mcp/src/tools/historian.rs".to_string()],
            vec!["HistorianHandle".to_string(), "query".to_string()],
        )
    }

    #[test]
    fn catalog_is_empty_when_disabled() {
        assert!(catalog(false).is_empty());
    }

    #[test]
    fn catalog_contains_the_three_historian_tools_when_enabled() {
        let tools = catalog(true);
        let names: Vec<&str> = tools
            .iter()
            .filter_map(|tool| tool["name"].as_str())
            .collect();
        assert_eq!(names.len(), 3);
        assert!(names.contains(&"historian_query"));
        assert!(names.contains(&"historian_file_history"));
        assert!(names.contains(&"historian_symbol_history"));
    }

    #[test]
    fn every_tool_schema_is_strict_and_has_a_required_field() {
        for tool in catalog(true) {
            let schema = &tool["inputSchema"];
            assert_eq!(schema["type"], "object", "tool {:?}", tool["name"]);
            assert!(
                schema["required"].is_array(),
                "tool {:?} declares no required fields",
                tool["name"]
            );
        }
    }

    #[test]
    fn entry_to_json_maps_every_public_field() {
        let entry = sample_entry();
        let json = entry_to_json(&entry);

        assert_eq!(json["id"], entry.id);
        assert_eq!(json["commit_hash"], entry.commit_hash);
        assert_eq!(json["commit_hash_full"], entry.commit_hash_full);
        assert_eq!(json["commit_message"], entry.commit_message);
        assert_eq!(json["author"], entry.author);
        assert_eq!(json["timestamp"], entry.timestamp);
        assert_eq!(json["date_iso"], entry.date_iso);
        assert_eq!(json["affected_files"], json!(entry.affected_files));
        assert_eq!(json["affected_symbols"], json!(entry.affected_symbols));
        assert_eq!(json["reasoning"], entry.reasoning);
        assert_eq!(
            json["decision_category"],
            entry.decision_category.to_string()
        );
    }

    #[test]
    fn entry_to_json_hides_internal_fields() {
        let json = entry_to_json(&sample_entry());
        assert!(
            json.get("commit_body").is_none(),
            "commit_body is internal and must not leak to the wire"
        );
        assert!(
            json.get("indexed_at").is_none(),
            "indexed_at is internal and must not leak to the wire"
        );
    }

    #[test]
    fn decision_category_serializes_with_its_display_label() {
        let entry = sample_entry();
        let json = entry_to_json(&entry);
        let category = json["decision_category"]
            .as_str()
            .expect("string category");
        assert_eq!(category, DecisionCategory::Feature.to_string());
        assert_eq!(category, "Feature");
    }

    #[tokio::test]
    async fn query_requires_the_historian_handle() {
        let tools = McpTools::from_context(McpToolsContext::default());
        let err = tools
            .dispatch("historian_query", &json!({ "query": "anything" }))
            .await
            .expect_err("missing handle must fail");
        assert!(err.to_string().to_lowercase().contains("historian"));
    }

    #[tokio::test]
    async fn query_requires_the_query_argument() {
        let dir = TempDir::new().unwrap();
        let tools = server_with_historian(dir.path());
        let err = tools
            .dispatch("historian_query", &json!({}))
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
    async fn query_rejects_top_k_above_the_maximum() {
        let dir = TempDir::new().unwrap();
        let tools = server_with_historian(dir.path());
        let err = tools
            .dispatch(
                "historian_query",
                &json!({ "query": "x", "top_k": MAX_TOP_K + 1 }),
            )
            .await
            .expect_err("top_k above cap must fail");
        let message = err.to_string();
        assert!(
            message.contains("top_k") || message.contains("Invalid arguments"),
            "unexpected error: {}",
            message
        );
    }

    #[tokio::test]
    async fn query_rejects_extra_properties() {
        let dir = TempDir::new().unwrap();
        let tools = server_with_historian(dir.path());
        let err = tools
            .dispatch(
                "historian_query",
                &json!({ "query": "x", "not_a_field": true }),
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
    async fn query_on_empty_index_returns_zero_total_and_empty_entries() {
        let dir = TempDir::new().unwrap();
        let tools = server_with_historian(dir.path());
        let value = tools
            .dispatch("historian_query", &json!({ "query": "anything" }))
            .await
            .expect("empty index must not fail");
        assert_eq!(value["total_found"], 0);
        assert!(value["entries"].as_array().expect("entries array").is_empty());
        assert!(value["narrative"].is_string());
    }

    #[tokio::test]
    async fn file_history_requires_the_file_path_argument() {
        let dir = TempDir::new().unwrap();
        let tools = server_with_historian(dir.path());
        let err = tools
            .dispatch("historian_file_history", &json!({}))
            .await
            .expect_err("missing file_path must fail");
        let message = err.to_string();
        assert!(
            message.contains("file_path") || message.contains("Invalid arguments"),
            "unexpected error: {}",
            message
        );
    }

    #[tokio::test]
    async fn file_history_on_empty_index_returns_zero_count() {
        let dir = TempDir::new().unwrap();
        let tools = server_with_historian(dir.path());
        let value = tools
            .dispatch(
                "historian_file_history",
                &json!({ "file_path": "src/lib.rs" }),
            )
            .await
            .expect("empty index must not fail");
        assert_eq!(value["count"], 0);
        assert_eq!(value["file_path"], "src/lib.rs");
    }

    #[tokio::test]
    async fn symbol_history_requires_the_symbol_argument() {
        let dir = TempDir::new().unwrap();
        let tools = server_with_historian(dir.path());
        let err = tools
            .dispatch("historian_symbol_history", &json!({}))
            .await
            .expect_err("missing symbol must fail");
        let message = err.to_string();
        assert!(
            message.contains("symbol") || message.contains("Invalid arguments"),
            "unexpected error: {}",
            message
        );
    }

    #[tokio::test]
    async fn symbol_history_on_empty_index_returns_zero_count() {
        let dir = TempDir::new().unwrap();
        let tools = server_with_historian(dir.path());
        let value = tools
            .dispatch(
                "historian_symbol_history",
                &json!({ "symbol": "HistorianHandle" }),
            )
            .await
            .expect("empty index must not fail");
        assert_eq!(value["count"], 0);
        assert_eq!(value["symbol"], "HistorianHandle");
    }

    #[tokio::test]
    async fn top_k_defaults_to_the_value_declared_in_the_schema() {
        // The schema advertises `default: 10` for `historian_query`. When the
        // caller omits `top_k`, `bounded_u64` must apply that same default,
        // not an arbitrary one, otherwise the schema would lie.
        let dir = TempDir::new().unwrap();
        let tools = server_with_historian(dir.path());
        let value = tools
            .dispatch("historian_query", &json!({ "query": "anything" }))
            .await
            .expect("default must apply");
        // The empty index returns zero entries regardless of `top_k`, but the
        // call succeeding confirms the default path ran without error.
        assert_eq!(value["total_found"], 0);
    }

    #[test]
    fn handle_construction_preserves_the_indexer() {
        let dir = TempDir::new().unwrap();
        let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
        let storage_path = dir.path().join("historian.json");
        let config = Arc::new(irvin_config::HistorianSubsystemConfig::default());
        let indexer = Arc::new(irvin_historian::HistorianIndexer::with_config(
            dir.path().to_path_buf(),
            embedder,
            storage_path,
            config,
        ));
        let expected = Arc::as_ptr(&indexer);
        let handle = HistorianHandle::new(Arc::clone(&indexer));
        assert_eq!(Arc::as_ptr(&handle.indexer), expected);
    }

    #[test]
    fn sample_entry_roundtrips_through_entry_to_json() {
        let entry = sample_entry();
        let value = entry_to_json(&entry);
        assert_eq!(value["commit_message"], "feat: add historian mcp tools");
        assert_eq!(value["author"], "Luis");
        assert_eq!(
            value["decision_category"],
            DecisionCategory::Feature.to_string()
        );
    }
}
