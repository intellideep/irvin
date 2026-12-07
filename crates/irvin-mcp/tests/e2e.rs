//! End-to-end tests for the MCP stdio transport.
//!
//! The transport reads from process stdin and writes to process stdout. To
//! exercise it without a real terminal, the suite spawns the same test
//! binary as a child process with an environment flag that turns one test
//! function into a live server. The child is configured with a single
//! memory handle: enough to exercise every framing rule the transport
//! implements without depending on models, LSP servers or a code graph.
//!
//! The child's stderr is inherited from the parent so that a crash inside
//! the transport surfaces in the test output instead of being swallowed by
//! a null sink.

use irvin_mcp::{McpServer, McpTools, McpToolsContext, MemoryHandle};
use serde_json::{json, Value};
use std::process::Stdio;
use std::sync::Arc;
use std::time::Duration;
use tempfile::TempDir;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader, Lines};
use tokio::process::{Child, ChildStdin, ChildStdout, Command};

const CHILD_ENV: &str = "IRVIN_MCP_STDIO_CHILD";
const RESPONSE_TIMEOUT: Duration = Duration::from_secs(20);

async fn build_tools(workspace: &std::path::Path) -> McpTools {
    let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
    let indexer = Arc::new(irvin_memory::MemoryIndexer::new_empty(embedder));

    let mut entry = irvin_memory::MemoryEntry::from_note(
        "child seeded entry".to_string(),
        irvin_memory::DEFAULT_AGENT_ID,
        irvin_memory::MemoryScope::default(),
        irvin_memory::MemoryPriority::High,
        vec![],
        None,
    );
    entry.embedding = Some(vec![0.0_f32; 384]);
    indexer.index(entry).await.expect("seed child indexer");

    McpTools::from_context(McpToolsContext {
        workspace_path: Some(workspace.to_path_buf()),
        memory: Some(MemoryHandle::new(indexer)),
        ..Default::default()
    })
}

#[test]
fn stdio_child_server() {
    if std::env::var(CHILD_ENV).as_deref() != Ok("1") {
        return;
    }

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");

    runtime.block_on(async {
        let dir = TempDir::new().expect("tempdir");
        let tools = build_tools(dir.path()).await;
        let server = McpServer::new(tools);
        let transport = irvin_mcp::StdioTransport::new(&server);
        let _ = transport.run().await;
    });

    std::process::exit(0);
}

struct ServerProcess {
    child: Child,
    stdin: ChildStdin,
    stdout: Lines<BufReader<ChildStdout>>,
    next_id: i64,
}

impl ServerProcess {
    async fn spawn() -> Self {
        let exe = std::env::current_exe().expect("current executable");
        let mut child = Command::new(exe)
            .env(CHILD_ENV, "1")
            .arg("--exact")
            .arg("stdio_child_server")
            .arg("--nocapture")
            .arg("--format")
            .arg("terse")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn child server");

        let stdin = child.stdin.take().expect("child stdin");
        let stdout = child.stdout.take().expect("child stdout");

        Self {
            child,
            stdin,
            stdout: BufReader::new(stdout).lines(),
            next_id: 1,
        }
    }

    async fn send(&mut self, value: &Value) {
        let mut line = serde_json::to_string(value).expect("serialize message");
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .await
            .expect("write to child stdin");
        self.stdin.flush().await.expect("flush child stdin");
    }

    async fn read_raw_line(&mut self) -> String {
        let deadline = tokio::time::Instant::now() + RESPONSE_TIMEOUT;
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        tokio::time::timeout(remaining, self.stdout.next_line())
            .await
            .expect("timed out waiting for a response")
            .expect("io error reading child stdout")
            .expect("child closed stdout without answering")
    }

    async fn read_json(&mut self) -> Value {
        loop {
            let line = self.read_raw_line().await;
            if let Some(idx) = line.find('{') {
                if let Ok(value) = serde_json::from_str::<Value>(&line[idx..]) {
                    return value;
                }
            }
        }
    }

    async fn read_until_id(&mut self, expected_id: i64) -> Value {
        loop {
            let value = self.read_json().await;
            if value["id"] == json!(expected_id) {
                return value;
            }
        }
    }

    async fn request(&mut self, method: &str, params: Option<Value>) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        let mut request = json!({ "jsonrpc": "2.0", "id": id, "method": method });
        if let Some(p) = params {
            request["params"] = p;
        }
        self.send(&request).await;
        let response = self.read_until_id(id).await;
        response
    }

    async fn notify(&mut self, method: &str) {
        self.send(&json!({ "jsonrpc": "2.0", "method": method }))
            .await;
    }

    async fn handshake(&mut self) {
        let _ = self.request("initialize", Some(json!({}))).await;
        self.notify("notifications/initialized").await;
    }

    fn call_tool_params(name: &str, arguments: Value) -> Option<Value> {
        Some(json!({ "name": name, "arguments": arguments }))
    }
}

impl Drop for ServerProcess {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

fn payload(response: &Value) -> Value {
    let text = response["result"]["content"][0]["text"]
        .as_str()
        .expect("tools/call response carries a text block");
    serde_json::from_str(text).expect("text block carries JSON")
}

#[tokio::test]
async fn initialize_advertises_the_protocol_and_server_info() {
    let mut server = ServerProcess::spawn().await;
    let init = server.request("initialize", Some(json!({}))).await;

    assert_eq!(init["jsonrpc"], "2.0");
    assert_eq!(init["result"]["protocolVersion"], "2024-11-05");
    assert_eq!(init["result"]["serverInfo"]["name"], "irvin");
    assert!(init["result"]["capabilities"]["tools"].is_object());
}

#[tokio::test]
async fn ping_returns_an_empty_result() {
    let mut server = ServerProcess::spawn().await;
    server.handshake().await;

    let response = server.request("ping", None).await;
    assert_eq!(response["result"], json!({}));
    assert!(response.get("error").is_none());
}

#[tokio::test]
async fn tools_list_reflects_the_child_catalog() {
    let mut server = ServerProcess::spawn().await;
    server.handshake().await;

    let response = server.request("tools/list", None).await;
    let names: Vec<&str> = response["result"]["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .filter_map(|tool| tool["name"].as_str())
        .collect();

    assert_eq!(names.len(), 4, "child catalog: {:?}", names);
    for expected in [
        "memory_index",
        "memory_search",
        "memory_list",
        "memory_delete",
    ] {
        assert!(names.contains(&expected), "missing tool {}", expected);
    }
}

#[tokio::test]
async fn notification_produces_no_response() {
    let mut server = ServerProcess::spawn().await;
    server.handshake().await;

    // A notification followed by a request. If the notification produced a
    // response, the reader would see it before the ping reply and the id
    // match inside `request` would either fail or hang past the timeout.
    server.notify("notifications/cancelled").await;
    let response = server.request("ping", None).await;
    assert_eq!(response["result"], json!({}));
}

#[tokio::test]
async fn memory_lifecycle_over_the_pipe() {
    let mut server = ServerProcess::spawn().await;
    server.handshake().await;

    let listed = server
        .request(
            "tools/call",
            ServerProcess::call_tool_params("memory_list", json!({})),
        )
        .await;
    assert_eq!(listed["result"]["isError"], false);
    let listed_payload = payload(&listed);
    assert_eq!(listed_payload["count"], 1);
    let id = listed_payload["entries"][0]["id"]
        .as_str()
        .expect("seeded id")
        .to_string();

    let deleted = server
        .request(
            "tools/call",
            ServerProcess::call_tool_params("memory_delete", json!({ "id": id })),
        )
        .await;
    let deleted_payload = payload(&deleted);
    assert_eq!(deleted_payload["status"], "deleted");

    let after = server
        .request(
            "tools/call",
            ServerProcess::call_tool_params("memory_list", json!({})),
        )
        .await;
    assert_eq!(payload(&after)["count"], 0);
}

#[tokio::test]
async fn unknown_tool_is_reported_as_is_error() {
    let mut server = ServerProcess::spawn().await;
    server.handshake().await;

    let response = server
        .request(
            "tools/call",
            ServerProcess::call_tool_params("not_a_tool", json!({})),
        )
        .await;

    assert_eq!(response["result"]["isError"], true, "{}", response);
    let text = response["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or_default();
    assert!(text.contains("Unknown tool"));
}

#[tokio::test]
async fn tool_call_rejects_extra_properties() {
    let mut server = ServerProcess::spawn().await;
    server.handshake().await;

    let response = server
        .request(
            "tools/call",
            ServerProcess::call_tool_params(
                "memory_search",
                json!({ "query": "x", "unexpected": 1 }),
            ),
        )
        .await;

    assert_eq!(response["result"]["isError"], true, "{}", response);
    let text = response["result"]["content"][0]["text"]
        .as_str()
        .unwrap_or_default();
    assert!(
        text.contains("Invalid arguments") || text.contains("additional"),
        "expected the schema validator to reject the extra field, got: {}",
        text
    );
}

#[tokio::test]
async fn unknown_method_returns_method_not_found() {
    let mut server = ServerProcess::spawn().await;
    server.handshake().await;

    let response = server.request("does/not/exist", None).await;
    assert_eq!(response["error"]["code"], -32601, "{}", response);
}

#[tokio::test]
async fn non_object_json_returns_invalid_request() {
    let mut server = ServerProcess::spawn().await;
    server.handshake().await;

    server.send(&json!("this is a string, not a request")).await;
    let response = server.read_json().await;
    assert_eq!(response["error"]["code"], -32600, "{}", response);
}

#[tokio::test]
async fn garbage_input_returns_parse_error() {
    let mut server = ServerProcess::spawn().await;
    server.handshake().await;

    server
        .stdin
        .write_all(b"not json at all\n")
        .await
        .expect("write to child stdin");
    server.stdin.flush().await.expect("flush child stdin");

    let response = server.read_json().await;
    assert_eq!(response["error"]["code"], -32700, "{}", response);
}

#[tokio::test]
async fn server_survives_a_burst_of_bad_messages() {
    let mut server = ServerProcess::spawn().await;
    server.handshake().await;

    // Each bad line produces a parse-error response, so a correct server
    // queues fifty error envelopes before answering the ping. The reader
    // skips them by id and confirms the ping still arrives with the right
    // envelope.
    for _ in 0..50 {
        server
            .stdin
            .write_all(b"@@@\n")
            .await
            .expect("write bad line");
    }
    let ping_id = 99_i64;
    server
        .stdin
        .write_all(
            format!(
                "{{\"jsonrpc\":\"2.0\",\"id\":{},\"method\":\"ping\"}}\n",
                ping_id
            )
            .as_bytes(),
        )
        .await
        .expect("write ping");
    server.stdin.flush().await.expect("flush child stdin");

    let response = server.read_until_id(ping_id).await;
    assert_eq!(response["result"], json!({}), "{}", response);
}

#[tokio::test]
async fn pipelined_requests_keep_their_ids() {
    let mut server = ServerProcess::spawn().await;
    server.handshake().await;

    // Write several requests without reading any reply, then read them back.
    // The transport must answer each request with the identifier it was
    // given, regardless of the order the replies are produced.
    let base_id = 100_i64;
    let count = 10_i64;
    for offset in 0..count {
        let id = base_id + offset;
        let request = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": { "name": "memory_list", "arguments": {} },
        });
        server.send(&request).await;
    }

    let mut seen = Vec::new();
    for _ in 0..count {
        let response = server.read_json().await;
        let id = response["id"].as_i64().expect("numeric id");
        assert!(
            (base_id..base_id + count).contains(&id),
            "unexpected id in pipelined response: {}",
            id
        );
        assert!(
            !seen.contains(&id),
            "duplicate response for id {}",
            id
        );
        seen.push(id);
        assert_eq!(response["result"]["isError"], false, "{}", response);
    }
    seen.sort_unstable();
    assert_eq!(seen.len() as i64, count);
}

#[tokio::test]
async fn concurrent_in_process_calls_are_isolated() {
    let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
    let indexer = Arc::new(irvin_memory::MemoryIndexer::new_empty(embedder));
    let tools = McpTools::from_context(McpToolsContext {
        memory: Some(MemoryHandle::new(indexer)),
        ..Default::default()
    });
    let server = Arc::new(McpServer::new(tools));

    let mut handles = Vec::with_capacity(20);
    for _ in 0..20 {
        let server = Arc::clone(&server);
        handles.push(tokio::spawn(async move {
            server
                .call_tool(Some(json!({
                    "name": "memory_list",
                    "arguments": {}
                })))
                .await
                .expect("call_tool")
        }));
    }

    for handle in handles {
        let response = handle.await.expect("join");
        assert_eq!(response["count"], 0);
        assert_eq!(response["total"], 0);
    }
}
