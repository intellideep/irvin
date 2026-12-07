//! Newline-delimited JSON-RPC 2.0 over stdin/stdout.
//!
//! This is the transport mandated by the MCP `2024-11-05` specification for
//! local servers: each message is a single line of JSON terminated by `\n`,
//! read from stdin and written to stdout. Because stdout is reserved for the
//! protocol, embeddings must direct `tracing` output to stderr while this
//! transport runs. See [`StdioTransport::run`] for the exact contract.
//!
//! # Framing rules
//!
//! A line that parses as a [`Request`] receives exactly one [`Response`],
//! echoing the request identifier. A line that parses as a [`Notification`],
//! which is the same shape minus the identifier, is handled silently because
//! JSON-RPC forbids responding to notifications. A line that parses as
//! neither produces a parse-error response with a null identifier, and the
//! server keeps serving subsequent messages so a malformed line from a buggy
//! client cannot take the process down.
//!
//! Requests whose `jsonrpc` field is not the literal `"2.0"` are rejected
//! with an invalid-request error rather than executed. Notifications with
//! the wrong protocol version are dropped with a debug log, since JSON-RPC
//! gives no way to signal an error back to the sender.

use crate::jsonrpc::{
    ErrorObject, Id, Notification, Request, Response, INTERNAL_ERROR, INVALID_REQUEST,
    METHOD_NOT_FOUND, PARSE_ERROR,
};
use crate::server::McpServer;
use anyhow::{Context as _, Result};
use serde_json::Value;
use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
use tracing::{debug, info};

/// MCP stdio transport. Reads JSON-RPC lines from stdin, writes replies to
/// stdout, and returns when stdin reaches end-of-file.
#[derive(Debug)]
pub struct StdioTransport<'a> {
    server: &'a McpServer,
}

impl<'a> StdioTransport<'a> {
    /// Bind a transport to a borrowed server.
    ///
    /// The server is borrowed rather than owned because `McpServer` holds the
    /// tool registry and the catalog cache; transports are short-lived views
    /// over a long-lived server.
    #[must_use]
    pub fn new(server: &'a McpServer) -> Self {
        Self { server }
    }

    /// Serve until stdin reaches end-of-file.
    ///
    /// Only I/O failures on stdin or stdout surface as `Err`. Protocol-level
    /// failures such as bad JSON, wrong protocol version, or an unknown
    /// method are answered in-band with a JSON-RPC error object, so a buggy
    /// client cannot take the server down by sending garbage.
    ///
    /// Stdout carries exclusively protocol traffic. Configure the global
    /// tracing subscriber with an stderr writer before calling this method
    /// in production; anything else written to stdout will be interpreted by
    /// the client as a JSON-RPC message and break the session.
    pub async fn run(&self) -> Result<()> {
        let stdin = tokio::io::stdin();
        let mut stdout = tokio::io::stdout();
        let mut lines = BufReader::new(stdin).lines();

        info!("MCP stdio transport started");
        while let Some(line) = lines.next_line().await.context("failed to read stdin line")? {
            if line.trim().is_empty() {
                continue;
            }
            debug!(line_len = line.len(), "Received MCP message");

            let response = Self::dispatch_line(self.server, &line).await;

            if let Some(resp) = response {
                let mut payload =
                    serde_json::to_string(&resp).context("failed to serialize JSON-RPC response")?;
                payload.push('\n');
                stdout
                    .write_all(payload.as_bytes())
                    .await
                    .context("failed to write to stdout")?;
                stdout.flush().await.context("failed to flush stdout")?;
            }
        }
        info!("MCP stdio transport ended (stdin closed)");
        Ok(())
    }

    /// Parse one wire line and produce the reply, if any.
    ///
    /// Split out from [`Self::run`] so unit tests can drive the full request
    /// lifecycle without touching process stdin or stdout. The three-way
    /// fallthrough is deliberate: a request is the strictest shape because it
    /// requires an id, a notification is the same shape without one, and
    /// anything that parses as neither is reported as either an invalid
    /// request or a parse error depending on whether the line is valid JSON
    /// at all.
    async fn dispatch_line(server: &McpServer, line: &str) -> Option<Response> {
        match serde_json::from_str::<Request>(line) {
            Ok(req) => {
                if req.jsonrpc != "2.0" {
                    return Some(Response::err(
                        req.id,
                        INVALID_REQUEST,
                        "jsonrpc must be \"2.0\"",
                    ));
                }
                Some(Self::handle_request(server, req).await)
            }
            Err(request_err) => match serde_json::from_str::<Notification>(line) {
                Ok(notif) => {
                    if notif.jsonrpc != "2.0" {
                        debug!(
                            jsonrpc = %notif.jsonrpc,
                            "Ignoring notification with wrong protocol version"
                        );
                    } else {
                        Self::handle_notification(&notif);
                    }
                    None
                }
                Err(notification_err) => {
                    let parsed: std::result::Result<Value, _> = serde_json::from_str(line);
                    let (code, message) = match parsed {
                        Ok(_) => (
                            INVALID_REQUEST,
                            format!("Not a valid JSON-RPC request: {request_err}"),
                        ),
                        Err(e) => (PARSE_ERROR, format!("Parse error: {e}")),
                    };
                    debug!(%notification_err, "Line did not parse as notification");
                    Some(Response {
                        jsonrpc: "2.0".into(),
                        id: Id::Null,
                        result: None,
                        error: Some(ErrorObject {
                            code,
                            message,
                            data: None,
                        }),
                    })
                }
            },
        }
    }

    /// Route a validated request to the matching `McpServer` method.
    ///
    /// Unknown methods short-circuit to a method-not-found error before the
    /// server is touched, so the error code reflects the client's mistake
    /// rather than a server-side failure.
    async fn handle_request(server: &McpServer, req: Request) -> Response {
        let outcome = match req.method.as_str() {
            "initialize" => server.initialize().await,
            "ping" => server.ping().await,
            "tools/list" => server.list_tools().await,
            "tools/call" => server.call_tool_enveloped(req.params).await,
            other => {
                return Response::err(
                    req.id,
                    METHOD_NOT_FOUND,
                    format!("Method not found: {other}"),
                );
            }
        };
        match outcome {
            Ok(value) => Response::ok(req.id, value),
            Err(e) => Response::err(req.id, INTERNAL_ERROR, e.to_string()),
        }
    }

    /// Acknowledge the notifications the MCP lifecycle defines and log
    /// everything else at debug level. Nothing here produces a response
    /// because JSON-RPC forbids answering notifications.
    fn handle_notification(notif: &Notification) {
        match notif.method.as_str() {
            "notifications/initialized" => debug!("Client initialized"),
            "notifications/cancelled" => debug!("Client cancelled a request"),
            "notifications/roots/list_changed" => debug!("Client roots changed"),
            other => debug!(method = other, "Unhandled notification"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::{McpTools, McpToolsContext, MemoryHandle};
    use serde_json::json;
    use std::sync::Arc;

    fn empty_server() -> McpServer {
        McpServer::new(McpTools::from_context(McpToolsContext::default()))
    }

    fn memory_server() -> McpServer {
        let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
        let indexer = Arc::new(irvin_memory::MemoryIndexer::new_empty(embedder));
        McpServer::new(McpTools::from_context(McpToolsContext {
            memory: Some(MemoryHandle::new(indexer)),
            ..Default::default()
        }))
    }

    fn error_code(response: &Response) -> i32 {
        response
            .error
            .as_ref()
            .expect("error object present")
            .code
    }

    #[tokio::test]
    async fn initialize_returns_a_jsonrpc_envelope() {
        let server = empty_server();
        let line = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#;
        let response = StdioTransport::dispatch_line(&server, line)
            .await
            .expect("initialize produces a response");

        assert_eq!(response.jsonrpc, "2.0");
        assert_eq!(response.id, Id::Number(1));
        assert!(response.error.is_none());

        let result = response.result.expect("result present");
        assert_eq!(result["protocolVersion"], json!("2024-11-05"));
        assert_eq!(result["serverInfo"]["name"], json!("irvin"));
    }

    #[tokio::test]
    async fn ping_returns_an_empty_result() {
        let server = empty_server();
        let line = r#"{"jsonrpc":"2.0","id":7,"method":"ping"}"#;
        let response = StdioTransport::dispatch_line(&server, line)
            .await
            .expect("ping produces a response");

        assert_eq!(response.id, Id::Number(7));
        assert_eq!(response.result, Some(json!({})));
        assert!(response.error.is_none());
    }

    #[tokio::test]
    async fn tools_list_returns_the_catalog() {
        let server = memory_server();
        let line = r#"{"jsonrpc":"2.0","id":"list-1","method":"tools/list"}"#;
        let response = StdioTransport::dispatch_line(&server, line)
            .await
            .expect("tools/list produces a response");

        assert_eq!(response.id, Id::String("list-1".into()));
        let result = response.result.expect("result present");
        let names: Vec<&str> = result["tools"]
            .as_array()
            .expect("tools array")
            .iter()
            .filter_map(|tool| tool["name"].as_str())
            .collect();
        assert_eq!(names.len(), 4);
        assert!(names.contains(&"memory_list"));
    }

    #[tokio::test]
    async fn unknown_method_returns_method_not_found() {
        let server = empty_server();
        let line = r#"{"jsonrpc":"2.0","id":42,"method":"bogus/method"}"#;
        let response = StdioTransport::dispatch_line(&server, line)
            .await
            .expect("unknown method produces a response");

        assert_eq!(response.id, Id::Number(42));
        assert!(response.result.is_none());
        assert_eq!(error_code(&response), METHOD_NOT_FOUND);
        assert!(response
            .error
            .as_ref()
            .expect("error object")
            .message
            .contains("bogus/method"));
    }

    #[tokio::test]
    async fn malformed_json_returns_parse_error() {
        let server = empty_server();
        let response = StdioTransport::dispatch_line(&server, "not json at all")
            .await
            .expect("parse error produces a response");

        assert_eq!(response.id, Id::Null);
        assert!(response.result.is_none());
        assert_eq!(error_code(&response), PARSE_ERROR);
    }

    #[tokio::test]
    async fn well_formed_json_that_is_not_a_request_returns_invalid_request() {
        let server = empty_server();
        let response = StdioTransport::dispatch_line(&server, "[1, 2, 3]")
            .await
            .expect("invalid request produces a response");

        assert_eq!(response.id, Id::Null);
        assert_eq!(error_code(&response), INVALID_REQUEST);
    }

    #[tokio::test]
    async fn request_missing_the_method_field_returns_invalid_request() {
        let server = empty_server();
        let response = StdioTransport::dispatch_line(&server, r#"{"jsonrpc":"2.0","id":1}"#)
            .await
            .expect("invalid request produces a response");

        assert_eq!(response.id, Id::Null);
        assert_eq!(error_code(&response), INVALID_REQUEST);
    }

    #[tokio::test]
    async fn wrong_protocol_version_is_rejected() {
        let server = empty_server();
        let line = r#"{"jsonrpc":"1.0","id":7,"method":"ping"}"#;
        let response = StdioTransport::dispatch_line(&server, line)
            .await
            .expect("wrong protocol version produces a response");

        assert_eq!(response.id, Id::Number(7));
        assert_eq!(error_code(&response), INVALID_REQUEST);
        assert!(response
            .error
            .as_ref()
            .expect("error object")
            .message
            .contains("2.0"));
    }

    #[tokio::test]
    async fn notification_produces_no_response() {
        let server = empty_server();
        let line = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
        assert!(
            StdioTransport::dispatch_line(&server, line).await.is_none(),
            "notifications must not produce a response"
        );
    }

    #[tokio::test]
    async fn notification_with_wrong_protocol_version_is_silently_dropped() {
        let server = empty_server();
        let line = r#"{"jsonrpc":"1.0","method":"notifications/initialized"}"#;
        assert!(StdioTransport::dispatch_line(&server, line).await.is_none());
    }

    #[tokio::test]
    async fn tools_call_returns_an_mcp_content_envelope() {
        let server = memory_server();
        let line = json!({
            "jsonrpc": "2.0",
            "id": "call-1",
            "method": "tools/call",
            "params": { "name": "memory_list", "arguments": {} },
        })
        .to_string();

        let response = StdioTransport::dispatch_line(&server, &line)
            .await
            .expect("tools/call produces a response");

        assert_eq!(response.id, Id::String("call-1".into()));
        let result = response.result.expect("result present");
        assert_eq!(result["isError"], json!(false));
        assert_eq!(result["content"][0]["type"], json!("text"));

        let text = result["content"][0]["text"]
            .as_str()
            .expect("text is a string");
        let parsed: Value = serde_json::from_str(text).expect("text carries JSON");
        assert_eq!(parsed["count"], 0);
    }

    #[tokio::test]
    async fn tools_call_with_unknown_tool_is_reported_as_is_error() {
        let server = empty_server();
        let line = json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": { "name": "not_a_tool", "arguments": {} },
        })
        .to_string();

        let response = StdioTransport::dispatch_line(&server, &line)
            .await
            .expect("tools/call produces a response");

        assert_eq!(response.id, Id::Number(5));
        let result = response.result.expect("result present");
        assert_eq!(result["isError"], json!(true));
        let text = result["content"][0]["text"]
            .as_str()
            .expect("text is a string");
        assert!(text.contains("Unknown tool"));
    }

    #[tokio::test]
    async fn tools_call_without_params_returns_an_error_result() {
        // `call_tool_enveloped` converts a missing params payload into an
        // `isError: true` response rather than a JSON-RPC error, so the
        // transport still receives a well-formed result.
        let server = empty_server();
        let line = r#"{"jsonrpc":"2.0","id":3,"method":"tools/call"}"#;
        let response = StdioTransport::dispatch_line(&server, line)
            .await
            .expect("tools/call produces a response");

        let result = response.result.expect("result present");
        assert_eq!(result["isError"], json!(true));
    }

    #[tokio::test]
    async fn request_id_is_echoed_verbatim() {
        let server = empty_server();
        let numeric = r#"{"jsonrpc":"2.0","id":-1,"method":"ping"}"#;
        let response = StdioTransport::dispatch_line(&server, numeric)
            .await
            .expect("response");
        assert_eq!(response.id, Id::Number(-1));

        let textual = r#"{"jsonrpc":"2.0","id":"котик","method":"ping"}"#;
        let response = StdioTransport::dispatch_line(&server, textual)
            .await
            .expect("response");
        assert_eq!(response.id, Id::String("котик".into()));
    }

    #[tokio::test]
    async fn empty_line_is_not_answered() {
        // The run loop skips blank lines before dispatch, but dispatch_line
        // itself is defensive and reports a parse error rather than panicking
        // if a caller invokes it directly with an empty string.
        let server = empty_server();
        let response = StdioTransport::dispatch_line(&server, "")
            .await
            .expect("response");
        assert_eq!(error_code(&response), PARSE_ERROR);
    }

    #[tokio::test]
    async fn whitespace_only_line_is_not_answered() {
        let server = empty_server();
        let response = StdioTransport::dispatch_line(&server, "   ")
            .await
            .expect("response");
        assert_eq!(error_code(&response), PARSE_ERROR);
    }
}
