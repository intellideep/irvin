//! Dispatcher-level tests.
//!
//! These exercise the integration between catalog construction, schema
//! compilation and the dispatch match. Behavior that belongs to a single
//! family lives in that family's module; this file only covers what crosses
//! family boundaries or what concerns the dispatcher as a whole.
//!
//! The tests that need the Guardian parser skip themselves when the
//! environment cannot initialize it, so the suite stays green on minimal CI
//! images without losing coverage on the environments that do have it.

use super::*;
use serde_json::json;
use std::sync::Arc;
use tempfile::TempDir;

fn tool_names(tools: &McpTools) -> Vec<String> {
    tools
        .catalog()
        .as_array()
        .expect("catalog is an array")
        .iter()
        .filter_map(|tool| tool.get("name").and_then(|n| n.as_str()).map(String::from))
        .collect()
}

fn memory_handle() -> MemoryHandle {
    let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
    let indexer = Arc::new(irvin_memory::MemoryIndexer::new_empty(embedder));
    MemoryHandle::new(indexer)
}

fn engram_handle() -> EngramHandle {
    let backend = Arc::new(
        irvin_storage::SqliteBackend::new_in_memory().expect("in-memory sqlite backend"),
    );
    let store = Arc::new(irvin_engram::EngramStore::new(backend).expect("engram store"));
    let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
    EngramHandle::new(store).with_embedder(embedder)
}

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

async fn guardian_handle(workspace: &std::path::Path) -> Option<GuardianHandle> {
    use irvin_graph::parser::UniversalCodeParser;
    use irvin_guardian::{GuardianInterceptor, RuleEnforcer};

    let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
    let indexer = Arc::new(irvin_memory::MemoryIndexer::new_empty(embedder));
    let parser = Arc::new(UniversalCodeParser::new().ok()?);
    let enforcer = Arc::new(RuleEnforcer::new(indexer, parser, workspace.to_path_buf()));
    enforcer.load_rules().await.ok()?;
    let interceptor = Arc::new(GuardianInterceptor::new(enforcer));
    Some(GuardianHandle::new(interceptor))
}

#[test]
fn empty_context_exposes_no_tools() {
    let tools = McpTools::from_context(McpToolsContext::default());
    assert!(tool_names(&tools).is_empty());
}

#[test]
fn memory_handle_exposes_four_tools() {
    let tools = McpTools::from_context(McpToolsContext {
        memory: Some(memory_handle()),
        ..Default::default()
    });
    let names = tool_names(&tools);
    assert_eq!(names.len(), 4);
    for expected in [
        "memory_index",
        "memory_search",
        "memory_list",
        "memory_delete",
    ] {
        assert!(names.contains(&expected.to_string()), "missing {}", expected);
    }
}

#[test]
fn engram_handle_exposes_four_tools() {
    let tools = McpTools::from_context(McpToolsContext {
        engram: Some(engram_handle()),
        ..Default::default()
    });
    let names = tool_names(&tools);
    assert_eq!(names.len(), 4);
    for expected in [
        "engram_store",
        "engram_recall",
        "engram_consolidate",
        "engram_feedback",
    ] {
        assert!(names.contains(&expected.to_string()), "missing {}", expected);
    }
}

#[tokio::test]
async fn guardian_handle_exposes_four_tools() {
    let dir = TempDir::new().expect("tempdir");
    let Some(handle) = guardian_handle(dir.path()).await else {
        eprintln!("skipping guardian_handle_exposes_four_tools: parser unavailable");
        return;
    };
    let tools = McpTools::from_context(McpToolsContext {
        guardian: Some(handle),
        ..Default::default()
    });
    let names = tool_names(&tools);
    assert_eq!(names.len(), 4);
    for expected in [
        "guardian_validate",
        "guardian_list_rules",
        "guardian_add_rule",
        "guardian_remove_rule",
    ] {
        assert!(names.contains(&expected.to_string()), "missing {}", expected);
    }
}

#[test]
fn historian_handle_exposes_three_tools() {
    let dir = TempDir::new().expect("tempdir");
    let tools = McpTools::from_context(McpToolsContext {
        historian: Some(historian_handle(dir.path())),
        ..Default::default()
    });
    let names = tool_names(&tools);
    assert_eq!(names.len(), 3);
    for expected in [
        "historian_query",
        "historian_file_history",
        "historian_symbol_history",
    ] {
        assert!(names.contains(&expected.to_string()), "missing {}", expected);
    }
}

#[tokio::test]
async fn every_family_together_produces_fifteen_tools() {
    let dir = TempDir::new().expect("tempdir");
    let Some(guardian) = guardian_handle(dir.path()).await else {
        eprintln!("skipping every_family_together_produces_fifteen_tools: parser unavailable");
        return;
    };

    let tools = McpTools::from_context(McpToolsContext {
        workspace_path: Some(dir.path().to_path_buf()),
        memory: Some(memory_handle()),
        engram: Some(engram_handle()),
        guardian: Some(guardian),
        historian: Some(historian_handle(dir.path())),
    });

    let names = tool_names(&tools);
    assert_eq!(
        names.len(),
        15,
        "expected 15 tools across the four families, got {:?}",
        names
    );

    for expected in [
        "memory_index",
        "memory_search",
        "memory_list",
        "memory_delete",
        "engram_store",
        "engram_recall",
        "engram_consolidate",
        "engram_feedback",
        "guardian_validate",
        "guardian_list_rules",
        "guardian_add_rule",
        "guardian_remove_rule",
        "historian_query",
        "historian_file_history",
        "historian_symbol_history",
    ] {
        assert!(names.contains(&expected.to_string()), "missing {}", expected);
    }
}

#[tokio::test]
async fn unknown_tool_returns_error() {
    let tools = McpTools::from_context(McpToolsContext::default());
    let err = tools
        .dispatch("not_a_tool", &json!({}))
        .await
        .expect_err("unknown tool must fail");
    assert!(
        err.to_string().contains("Unknown tool"),
        "unexpected error: {}",
        err
    );
}

#[tokio::test]
async fn dispatch_rejects_extra_properties() {
    let tools = McpTools::from_context(McpToolsContext {
        memory: Some(memory_handle()),
        ..Default::default()
    });
    let err = tools
        .dispatch("memory_search", &json!({ "query": "x", "not_a_field": true }))
        .await
        .expect_err("extra field must be rejected");
    let message = err.to_string();
    assert!(
        message.contains("Invalid arguments") || message.contains("additional"),
        "unexpected error: {}",
        message
    );
}

#[tokio::test]
async fn dispatch_skips_schema_validation_for_non_object_arguments() {
    // The dispatcher only validates arguments that are JSON objects. A
    // non-object payload falls through to the handler, which then fails on
    // its own terms. The test pins the error as a family error rather than
    // a schema error so a future change to `validate_arguments` cannot
    // silently alter the observable contract.
    let tools = McpTools::from_context(McpToolsContext {
        memory: Some(memory_handle()),
        ..Default::default()
    });
    let err = tools
        .dispatch("memory_search", &json!([1, 2, 3]))
        .await
        .expect_err("non-object arguments must reach the handler and fail there");
    let message = err.to_string();
    assert!(
        message.contains("query") || message.contains("Missing"),
        "unexpected error: {}",
        message
    );
}

#[tokio::test]
async fn handle_required_tools_return_config_error() {
    let tools = McpTools::from_context(McpToolsContext::default());
    let cases = [
        ("memory_list", json!({})),
        ("engram_recall", json!({ "query": "x" })),
        ("guardian_list_rules", json!({})),
        ("historian_file_history", json!({ "file_path": "x" })),
    ];
    for (tool, args) in cases {
        let err = tools
            .dispatch(tool, &args)
            .await
            .expect_err("subsystem missing must fail");
        let message = err.to_string().to_lowercase();
        assert!(
            message.contains("not configured"),
            "tool '{}' produced unexpected error: {}",
            tool,
            message
        );
    }
}
