//! Contract tests for the MCP crate surface.
//!
//! These tests exist to catch accidental changes to what the crate promises
//! to MCP clients. Where the module tests verify internals, these verify the
//! cross-cutting contracts that hold at the boundary between the transport,
//! the server, the dispatcher and the family modules.
//!
//! A new contributor can read this file first. It is the shortest path to
//! understanding which tools the crate exposes, what shape the responses take
//! on the wire, and which behaviours are deliberately out of scope.
//!
//! Three invariants deserve a note because they are the reason this file
//! exists.
//!
//! The catalog contains exactly the four families described in the crate
//! documentation and no others. Families that need an external LLM provider,
//! an LSP server or a code graph are deliberately excluded. If someone
//! re-adds one of those families, the tests below fail and force the change
//! to be acknowledged.
//!
//! Storing an engram requires an embedder. The original implementation
//! allowed an engram to be persisted without an embedding, which silently
//! broke semantic recall because the store had no way to participate in
//! later consolidation. The contract is that the call fails with a clear
//! config error instead, and the test pins that contract.
//!
//! A tool call that fails inside a handler produces a normal JSON-RPC
//! success response with `isError: true`, not a JSON-RPC error object. The
//! MCP specification draws this distinction and a strict transport relies on
//! it, so the tests pin both shapes.

use irvin_mcp::{
    EngramHandle, GuardianHandle, HistorianHandle, McpServer, McpTools, McpToolsContext,
    MemoryHandle,
};
use irvin_core::IrvinError;
use serde_json::{json, Value};
use std::sync::Arc;
use tempfile::TempDir;

fn memory_handle() -> MemoryHandle {
    let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
    let indexer = Arc::new(irvin_memory::MemoryIndexer::new_empty(embedder));
    MemoryHandle::new(indexer)
}

fn engram_handle_with_embedder() -> EngramHandle {
    let backend = Arc::new(
        irvin_storage::SqliteBackend::new_in_memory().expect("in-memory sqlite backend"),
    );
    let store = Arc::new(irvin_engram::EngramStore::new(backend).expect("engram store"));
    let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
    EngramHandle::new(store).with_embedder(embedder)
}

fn engram_handle_without_embedder() -> EngramHandle {
    let backend = Arc::new(
        irvin_storage::SqliteBackend::new_in_memory().expect("in-memory sqlite backend"),
    );
    let store = Arc::new(irvin_engram::EngramStore::new(backend).expect("engram store"));
    EngramHandle::new(store)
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

fn catalog_names(server: &McpServer) -> Vec<String> {
    server
        .tools()
        .catalog()
        .as_array()
        .expect("catalog is an array")
        .iter()
        .filter_map(|tool| tool["name"].as_str().map(String::from))
        .collect()
}

async fn full_server(workspace: &std::path::Path) -> Option<McpServer> {
    let guardian = guardian_handle(workspace).await?;
    let tools = McpTools::from_context(McpToolsContext {
        workspace_path: Some(workspace.to_path_buf()),
        memory: Some(memory_handle()),
        engram: Some(engram_handle_with_embedder()),
        guardian: Some(guardian),
        historian: Some(historian_handle(workspace)),
    });
    Some(McpServer::new(tools))
}

#[tokio::test]
async fn the_full_catalog_contains_exactly_the_fifteen_expected_tools() {
    let dir = TempDir::new().expect("tempdir");
    let Some(server) = full_server(dir.path()).await else {
        eprintln!("skipping: guardian parser unavailable in this environment");
        return;
    };

    let names = catalog_names(&server);
    let expected = [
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
    ];

    assert_eq!(
        names.len(),
        expected.len(),
        "the catalog must contain exactly the four families, got {:?}",
        names
    );
    for name in &expected {
        assert!(
            names.contains(&name.to_string()),
            "missing '{}' from catalog {:?}",
            name,
            names
        );
    }
}

#[tokio::test]
async fn the_catalog_does_not_expose_tools_from_out_of_scope_families() {
    // The families listed below were removed on purpose. They either
    // duplicate what an MCP client already provides (filesystem, git, shell,
    // search, lsp) or require an external LLM provider that the user would
    // have to configure separately (planner, healer, swarm, loops).
    // Re-adding any of them is a scope change, and this test forces the
    // change to be deliberate.
    let dir = TempDir::new().expect("tempdir");
    let Some(server) = full_server(dir.path()).await else {
        return;
    };

    let names = catalog_names(&server);
    let forbidden = [
        "read_file",
        "write_file",
        "list_directory",
        "execute_command",
        "search_code",
        "find_definition",
        "find_references",
        "get_diagnostics",
        "get_document_symbols",
        "git_status",
        "git_commit",
        "git_branch",
        "git_diff",
        "git_push",
        "github_create_pr",
        "github_list_prs",
        "plan_generate",
        "plan_execute",
        "plan_abort",
        "heal_error",
        "heal_file",
        "swarm_orchestrate",
        "swarm_cancel",
        "loop_start",
        "loop_pause",
        "loop_resume",
        "loop_cancel",
        "risk_evaluate",
        "license_status",
        "license_activate",
        "shell_execute",
    ];

    for name in &forbidden {
        assert!(
            !names.contains(&name.to_string()),
            "'{}' is out of scope and must not appear in the catalog",
            name
        );
    }
}

#[test]
fn a_success_response_carries_the_2_0_marker_and_no_error_field() {
    use irvin_mcp::jsonrpc::{Id, Response};

    let response = Response::ok(Id::Number(7), json!({ "value": 42 }));
    let wire: Value = serde_json::to_value(&response).expect("serialize");

    assert_eq!(wire["jsonrpc"], "2.0");
    assert_eq!(wire["id"], 7);
    assert_eq!(wire["result"]["value"], 42);
    assert!(
        wire.get("error").is_none(),
        "a successful response must not carry an error field"
    );
}

#[test]
fn a_failed_response_carries_the_2_0_marker_and_no_result_field() {
    use irvin_mcp::jsonrpc::{Id, Response, METHOD_NOT_FOUND};

    let response = Response::err(Id::Number(1), METHOD_NOT_FOUND, "unknown method");
    let wire: Value = serde_json::to_value(&response).expect("serialize");

    assert_eq!(wire["jsonrpc"], "2.0");
    assert_eq!(wire["id"], 1);
    assert_eq!(wire["error"]["code"], METHOD_NOT_FOUND);
    assert_eq!(wire["error"]["message"], "unknown method");
    assert!(
        wire.get("result").is_none(),
        "a failed response must not carry a result field"
    );
}

#[test]
fn the_error_codes_match_the_jsonrpc_2_0_specification() {
    use irvin_mcp::jsonrpc::{
        INTERNAL_ERROR, INVALID_PARAMS, INVALID_REQUEST, METHOD_NOT_FOUND, PARSE_ERROR,
    };

    assert_eq!(PARSE_ERROR, -32700);
    assert_eq!(INVALID_REQUEST, -32600);
    assert_eq!(METHOD_NOT_FOUND, -32601);
    assert_eq!(INVALID_PARAMS, -32602);
    assert_eq!(INTERNAL_ERROR, -32603);
}

#[tokio::test]
async fn initialize_declares_the_protocol_revision_and_the_server_identity() {
    let server = McpServer::new(McpTools::from_context(McpToolsContext::default()));
    let response = server.initialize().await.expect("initialize");

    assert_eq!(response["protocolVersion"], "2024-11-05");
    assert_eq!(response["serverInfo"]["name"], "irvin");
    assert!(
        response["serverInfo"]["version"].is_string(),
        "the server must carry a version string"
    );
    assert!(response["capabilities"]["tools"].is_object());
    assert!(response["capabilities"]["logging"].is_object());
}

#[tokio::test]
async fn an_enveloped_success_wraps_the_result_in_a_single_text_block() {
    let server = McpServer::new(McpTools::from_context(McpToolsContext {
        memory: Some(memory_handle()),
        ..Default::default()
    }));

    let response = server
        .call_tool_enveloped(Some(json!({
            "name": "memory_list",
            "arguments": {}
        })))
        .await
        .expect("enveloped call");

    assert_eq!(response["isError"], false);
    let blocks = response["content"].as_array().expect("content array");
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0]["type"], "text");

    let text = blocks[0]["text"].as_str().expect("text is a string");
    let parsed: Value = serde_json::from_str(text).expect("text carries JSON");
    assert_eq!(parsed["count"], 0);
}

#[tokio::test]
async fn an_enveloped_failure_reports_is_error_true_and_carries_a_text_block() {
    // The MCP specification requires a failure inside a tool call to produce
    // a normal JSON-RPC success with `isError: true`, not a JSON-RPC error
    // object. A strict transport relies on that distinction, so the shape is
    // pinned here as a contract.
    let server = McpServer::new(McpTools::from_context(McpToolsContext::default()));

    let response = server
        .call_tool_enveloped(Some(json!({
            "name": "not_a_tool",
            "arguments": {}
        })))
        .await
        .expect("enveloped call must not surface an Err");

    assert_eq!(response["isError"], true);
    let blocks = response["content"].as_array().expect("content array");
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0]["type"], "text");
    let text = blocks[0]["text"].as_str().unwrap_or_default();
    assert!(text.contains("Unknown tool"));
}

#[tokio::test]
async fn an_enveloped_call_never_surfaces_err_for_malformed_input() {
    // Whatever the input, the enveloped variant produces a well-formed
    // result the transport can put on the wire. This lets a strict MCP
    // transport treat every tool call as a JSON-RPC success.
    let server = McpServer::new(McpTools::from_context(McpToolsContext::default()));

    let cases: &[Option<Value>] = &[
        None,
        Some(json!({})),
        Some(json!({ "name": 42 })),
        Some(json!({ "name": "memory_list", "arguments": [] })),
        Some(json!({ "name": "not_a_tool", "arguments": {} })),
    ];

    for case in cases {
        let response = server
            .call_tool_enveloped(case.clone())
            .await
            .unwrap_or_else(|e| panic!("enveloped call returned Err for {:?}: {}", case, e));
        assert!(
            response["isError"].is_boolean(),
            "response for {:?} must carry an isError boolean",
            case
        );
    }
}

// ---------------------------------------------------------------------------
// Scope invariants
// ---------------------------------------------------------------------------

#[tokio::test]
async fn storing_an_engram_without_an_embedder_fails_with_a_config_error() {
    // The original implementation persisted engrams without an embedding,
    // which silently broke every subsequent semantic query because the store
    // had no vector to compare against. The contract is now that the call
    // fails and the message names the missing piece so the caller can act.
    let tools = McpTools::from_context(McpToolsContext {
        engram: Some(engram_handle_without_embedder()),
        ..Default::default()
    });

    let err = tools
        .dispatch("engram_store", &json!({ "content": "hello" }))
        .await
        .expect_err("engram_store without an embedder must fail");

    assert!(
        err.to_string().to_lowercase().contains("embedder"),
        "expected the error to name the missing embedder, got: {}",
        err
    );
}

#[tokio::test]
async fn calling_a_tool_from_an_absent_family_reports_a_config_error() {
    // The dispatcher must never panic when a family is missing. It reports
    // a config error, which the enveloped call surfaces to the client as an
    // `isError` response. An integration developer can then see which handle
    // was not attached without reading logs.
    let server = McpServer::new(McpTools::from_context(McpToolsContext::default()));

    let cases: &[(&str, Value)] = &[
        ("memory_list", json!({})),
        ("engram_recall", json!({ "query": "x" })),
        ("guardian_list_rules", json!({})),
        ("historian_file_history", json!({ "file_path": "src/lib.rs" })),
    ];

    for (tool, arguments) in cases {
        let response = server
            .call_tool_enveloped(Some(json!({
                "name": tool,
                "arguments": arguments,
            })))
            .await
            .expect("enveloped call must not surface an Err");

        assert_eq!(
            response["isError"], true,
            "tool '{}' with a missing handle must report isError",
            tool
        );
        let text = response["content"][0]["text"]
            .as_str()
            .unwrap_or_default()
            .to_lowercase();
        assert!(
            text.contains("not configured"),
            "tool '{}' produced an unexpected error message: {}",
            tool,
            text
        );
    }
}

#[tokio::test]
async fn guardian_validate_rejects_path_traversal() {
    let dir = TempDir::new().expect("tempdir");
    let Some(guardian) = guardian_handle(dir.path()).await else {
        eprintln!("skipping guardian_validate_rejects_path_traversal: parser unavailable");
        return;
    };

    let tools = McpTools::from_context(McpToolsContext {
        workspace_path: Some(dir.path().to_path_buf()),
        guardian: Some(guardian),
        ..Default::default()
    });

    let err = tools
        .dispatch(
            "guardian_validate",
            &json!({ "file_path": "../../etc/passwd" }),
        )
        .await
        .expect_err("path traversal must fail");

    let message = err.to_string().to_lowercase();
    assert!(
        message.contains("traversal") || message.contains("escapes"),
        "expected a path traversal rejection, got: {}",
        message
    );
}

#[tokio::test]
async fn guardian_validate_rejects_an_absolute_path_outside_the_workspace() {
    let dir = TempDir::new().expect("tempdir");
    let Some(guardian) = guardian_handle(dir.path()).await else {
        return;
    };

    let tools = McpTools::from_context(McpToolsContext {
        workspace_path: Some(dir.path().to_path_buf()),
        guardian: Some(guardian),
        ..Default::default()
    });

    let err = tools
        .dispatch("guardian_validate", &json!({ "file_path": "/etc/passwd" }))
        .await
        .expect_err("absolute path outside the workspace must fail");

    assert!(
        matches!(err, IrvinError::Validation { .. }),
        "expected a validation error, got {:?}",
        err
    );
}
