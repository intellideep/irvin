//! MCP Server implementation.
//!
//! `McpServer` is the JSON-RPC front-end that clients interact with. It
//! implements the four methods required by the MCP specification
//! (`initialize`, `ping`, `tools/list`, `tools/call`) and delegates every
//! tool call to the dispatcher in `McpTools`.
//!
//! # Response shape
//!
//! `call_tool` returns the raw output of the dispatched tool — the same JSON
//! the tool constructs, without any additional envelope. This keeps the type
//! information intact, so `memory_list` returns `{count, total, offset,
//! limit, entries}` and `engram_recall` returns `{active_count, blocked_count,
//! active}` without the caller having to peel back a wrapper.
//!
//! Clients that require strict MCP conformance should call
//! [`McpServer::call_tool_enveloped`], which wraps the raw output in a single
//! `text` content block. The raw method remains the default because the FFI
//! layer and its Python consumers already rely on the unwrapped shape.

use crate::tools::McpTools;
use irvin_core::{IrvinError, Result};
use serde_json::{json, Value};

/// MCP server front-end that dispatches tool calls to `McpTools`.
#[derive(Debug)]
pub struct McpServer {
    tools: McpTools,
}

impl McpServer {
    /// Build a server wrapping the given `McpTools` dispatcher.
    pub fn new(tools: McpTools) -> Self {
        Self { tools }
    }

    /// Borrow the underlying dispatcher.
    ///
    /// Useful for embeddings that want to inspect the catalog or invoke a
    /// tool directly without going through the JSON-RPC layer.
    pub fn tools(&self) -> &McpTools {
        &self.tools
    }

    /// Return the initialize response mandated by the MCP specification.
    ///
    /// Advertises tool support and logging. Resource and prompt families are
    /// not implemented, so the corresponding capability keys are omitted.
    pub async fn initialize(&self) -> Result<Value> {
        Ok(json!({
            "protocolVersion": "2024-11-05",
            "serverInfo": {
                "name": "irvin",
                "version": env!("CARGO_PKG_VERSION")
            },
            "capabilities": {
                "tools": {},
                "logging": {}
            }
        }))
    }

    /// Liveness check mandated by the MCP specification.
    ///
    /// Returns an empty object; the transport wraps it in a JSON-RPC
    /// response with the same `id` as the request.
    pub async fn ping(&self) -> Result<Value> {
        Ok(json!({}))
    }

    /// Return the JSON catalog of every tool exposed by the server.
    ///
    /// The catalog is built lazily on first call and cached for the lifetime
    /// of the server. It reflects exactly the subsystems configured on the
    /// `McpTools` bundle: a client sees tools for what is actually wired.
    pub async fn list_tools(&self) -> Result<Value> {
        Ok(json!({ "tools": self.tools.catalog() }))
    }

    /// Dispatch a tool call to the right family module.
    ///
    /// Accepts the MCP `tools/call` params (`{name, arguments}`) and returns
    /// the raw tool output. See the module docstring for the rationale.
    pub async fn call_tool(&self, params: Option<Value>) -> Result<Value> {
        let (name, arguments) = Self::parse_call_params(params)?;
        self.tools.dispatch(&name, &arguments).await
    }

    /// Dispatch a tool call and wrap the result in an MCP-conformant envelope.
    ///
    /// On success the output is serialized as JSON and returned inside a
    /// single `text` content block. On failure the error message is returned
    /// in the same shape with `isError: true`. This is the method a strict
    /// MCP transport should call.
    pub async fn call_tool_enveloped(&self, params: Option<Value>) -> Result<Value> {
        match self.call_tool(params).await {
            Ok(output) => {
                let text = serde_json::to_string(&output).unwrap_or_else(|_| "{}".to_string());
                Ok(json!({
                    "content": [{ "type": "text", "text": text }],
                    "isError": false,
                }))
            }
            Err(e) => {
                // The MCP spec says an error inside a tool call still produces
                // a normal JSON-RPC response with `isError: true`. We preserve
                // that contract instead of bubbling the error to the transport.
                Ok(json!({
                    "content": [{ "type": "text", "text": e.to_string() }],
                    "isError": true,
                }))
            }
        }
    }

    /// Parse the `{name, arguments}` payload of a `tools/call` request.
    ///
    /// Rejects anything that is not a JSON object with a string `name`. When
    /// `arguments` is present it must be an object; a scalar or array is a
    /// client bug and warrants a clear error rather than a confusing failure
    /// deep inside a tool handler.
    fn parse_call_params(params: Option<Value>) -> Result<(String, Value)> {
        let p = params.ok_or_else(|| {
            IrvinError::validation("Missing params for tool call")
        })?;
        let obj = p.as_object().ok_or_else(|| {
            IrvinError::validation("Tool call params must be a JSON object")
        })?;
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| IrvinError::validation("Missing tool name"))?
            .to_string();
        let arguments = match obj.get("arguments") {
            None => json!({}),
            Some(v) if v.is_object() => v.clone(),
            Some(_) => {
                return Err(IrvinError::validation(
                    "'arguments' must be a JSON object when present",
                ))
            }
        };
        Ok((name, arguments))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::{McpToolsContext, MemoryHandle};
    use serde_json::json;
    use std::sync::Arc;

    fn empty_server() -> McpServer {
        McpServer::new(McpTools::from_context(McpToolsContext::default()))
    }

    fn memory_handle() -> MemoryHandle {
        let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
        let indexer = Arc::new(irvin_memory::MemoryIndexer::new_empty(embedder));
        MemoryHandle::new(indexer)
    }

    fn server_with_memory() -> McpServer {
        McpServer::new(McpTools::from_context(McpToolsContext {
            memory: Some(memory_handle()),
            ..Default::default()
        }))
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

    #[tokio::test]
    async fn initialize_advertises_protocol_and_server_info() {
        let response = empty_server().initialize().await.expect("initialize");
        assert_eq!(response["protocolVersion"], "2024-11-05");
        assert_eq!(response["serverInfo"]["name"], "irvin");
        assert!(response["serverInfo"]["version"].is_string());
        assert!(response["capabilities"]["tools"].is_object());
        assert!(response["capabilities"]["logging"].is_object());
    }

    #[tokio::test]
    async fn ping_returns_an_empty_object() {
        let response = empty_server().ping().await.expect("ping");
        assert_eq!(response, json!({}));
    }

    #[tokio::test]
    async fn empty_context_produces_an_empty_catalog() {
        let server = empty_server();
        let response = server.list_tools().await.expect("list_tools");
        assert_eq!(
            response["tools"].as_array().expect("tools array").len(),
            0
        );
    }

    #[tokio::test]
    async fn memory_handle_contributes_only_memory_tools() {
        let server = server_with_memory();
        let names = catalog_names(&server);

        assert_eq!(names.len(), 4);
        assert!(names.iter().all(|name| name.starts_with("memory_")));
        for expected in [
            "memory_index",
            "memory_search",
            "memory_list",
            "memory_delete",
        ] {
            assert!(names.contains(&expected.to_string()), "missing {}", expected);
        }
    }

    #[tokio::test]
    async fn list_tools_wraps_the_catalog_in_a_tools_key() {
        let response = empty_server().list_tools().await.expect("list_tools");
        assert!(response.is_object());
        assert!(response["tools"].is_array());
    }

    #[tokio::test]
    async fn list_tools_response_is_stable_across_calls() {
        let server = server_with_memory();
        let first = server.list_tools().await.expect("first");
        let second = server.list_tools().await.expect("second");
        assert_eq!(first, second);
    }

    #[tokio::test]
    async fn catalog_and_tools_accessor_agree() {
        let server = server_with_memory();
        let via_list = server
            .list_tools()
            .await
            .expect("list_tools")["tools"]
            .clone();
        let via_accessor = server.tools().catalog().clone();
        assert_eq!(via_list, via_accessor);
    }

    #[tokio::test]
    async fn call_tool_rejects_missing_params() {
        let err = empty_server()
            .call_tool(None)
            .await
            .expect_err("missing params must fail");
        assert!(matches!(err, IrvinError::Validation { .. }));
        assert!(err.to_string().contains("params"));
    }

    #[tokio::test]
    async fn call_tool_rejects_non_object_params() {
        let err = empty_server()
            .call_tool(Some(json!("not an object")))
            .await
            .expect_err("scalar params must fail");
        assert!(matches!(err, IrvinError::Validation { .. }));
        assert!(err.to_string().contains("object"));
    }

    #[tokio::test]
    async fn call_tool_rejects_params_without_a_name() {
        let err = empty_server()
            .call_tool(Some(json!({ "arguments": {} })))
            .await
            .expect_err("missing name must fail");
        assert!(matches!(err, IrvinError::Validation { .. }));
        assert!(err.to_string().contains("name"));
    }

    #[tokio::test]
    async fn call_tool_rejects_non_string_name() {
        let err = empty_server()
            .call_tool(Some(json!({ "name": 42 })))
            .await
            .expect_err("numeric name must fail");
        assert!(matches!(err, IrvinError::Validation { .. }));
        assert!(err.to_string().contains("name"));
    }

    #[tokio::test]
    async fn call_tool_rejects_non_object_arguments() {
        let err = empty_server()
            .call_tool(Some(json!({
                "name": "memory_list",
                "arguments": ["not", "an", "object"]
            })))
            .await
            .expect_err("array arguments must fail");
        assert!(matches!(err, IrvinError::Validation { .. }));
        assert!(err.to_string().contains("arguments"));
    }

    #[tokio::test]
    async fn call_tool_rejects_unknown_tool() {
        let err = empty_server()
            .call_tool(Some(json!({ "name": "does_not_exist" })))
            .await
            .expect_err("unknown tool must fail");
        assert!(matches!(err, IrvinError::Internal { .. }));
        assert!(err.to_string().contains("Unknown tool"));
    }

    #[tokio::test]
    async fn call_tool_dispatches_to_the_memory_family() {
        let response = server_with_memory()
            .call_tool(Some(json!({
                "name": "memory_list",
                "arguments": {}
            })))
            .await
            .expect("memory_list must succeed");
        assert_eq!(response["count"], 0);
        assert_eq!(response["total"], 0);
    }

    #[tokio::test]
    async fn call_tool_treats_absent_arguments_as_empty_object() {
        // `memory_search` requires `query`. With `arguments` absent, the
        // dispatcher substitutes `{}` and schema validation reports the
        // missing field instead of the call silently succeeding.
        let err = server_with_memory()
            .call_tool(Some(json!({ "name": "memory_search" })))
            .await
            .expect_err("missing query must fail");
        assert!(err.to_string().contains("query"));
    }

    #[tokio::test]
    async fn call_tool_enveloped_wraps_success_in_a_content_block() {
        let response = server_with_memory()
            .call_tool_enveloped(Some(json!({
                "name": "memory_list",
                "arguments": {}
            })))
            .await
            .expect("call_tool_enveloped");

        assert_eq!(response["isError"], false);
        let blocks = response["content"].as_array().expect("content array");
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0]["type"], "text");

        let text = blocks[0]["text"].as_str().expect("text is a string");
        let parsed: Value = serde_json::from_str(text).expect("text carries JSON");
        assert_eq!(parsed["count"], 0);
    }

    #[tokio::test]
    async fn call_tool_enveloped_reports_errors_with_is_error_true() {
        let response = empty_server()
            .call_tool_enveloped(Some(json!({ "name": "does_not_exist" })))
            .await
            .expect("call_tool_enveloped");

        assert_eq!(response["isError"], true);
        let text = response["content"][0]["text"]
            .as_str()
            .expect("text is a string");
        assert!(text.contains("Unknown tool"));
    }

    #[tokio::test]
    async fn call_tool_enveloped_never_surfaces_err() {
        let server = empty_server();
        let cases = [
            None,
            Some(json!({})),
            Some(json!({ "name": 42 })),
            Some(json!({ "name": "memory_list", "arguments": [] })),
            Some(json!({ "name": "not_a_tool" })),
        ];
        for case in cases {
            let response = server
                .call_tool_enveloped(case.clone())
                .await
                .unwrap_or_else(|e| panic!("enveloped call returned Err for {:?}: {}", case, e));
            assert_eq!(
                response["isError"], true,
                "malformed request {:?} must be reported as isError",
                case
            );
        }
    }

    #[test]
    fn tools_accessor_exposes_the_underlying_bundle() {
        let server = server_with_memory();
        let names = catalog_names(&server);
        assert!(names.contains(&"memory_index".to_string()));
        assert!(names.contains(&"memory_list".to_string()));
    }
}
