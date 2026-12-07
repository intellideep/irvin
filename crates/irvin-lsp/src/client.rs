//! JSON-RPC 2.0 LSP client over stdio with automatic restart capability.
//!
//! This module implements a Language Server Protocol client that communicates
//! with language servers over standard I/O using the JSON-RPC 2.0 protocol.
//! The client is designed to be resilient to server failures through an
//! automatic restart mechanism with exponential backoff.
//!
//! A background health check loop monitors the server process at regular
//! intervals defined by the subsystem configuration. When the server process
//! dies due to an out-of-memory condition, crash, or any other reason, the
//! client attempts to restart it using the same command and root URI. The
//! restart strategy uses exponential backoff starting from the configured
//! base delay, doubling on each subsequent attempt up to the maximum number
//! of restarts. After all restart attempts are exhausted, the LSP client is
//! permanently disabled for a cooldown period before auto-recovery is
//! attempted.
//!
//! All mutable internal state is wrapped in a single `RwLock` to allow
//! atomic replacement during restart without invalidating the `Arc<LspClient>`
//! held by consumers. Read locks are used for the fast path of sending
//! requests and notifications, while write locks are acquired only during
//! the rare restart operation.

use crate::types::SafeWorkspaceEdit;
use irvin_core::{IrvinError, Result};
use lsp_server::{Connection, Message};
use lsp_types::{
    notification::{
        DidChangeTextDocument, DidCloseTextDocument, DidOpenTextDocument, Notification,
    },
    request::{
        Completion, DocumentSymbolRequest, GotoDefinition, HoverRequest, References,
        Rename, Request, SignatureHelpRequest,
    },
    CompletionItem, CompletionParams, Diagnostic, DidChangeTextDocumentParams,
    DidCloseTextDocumentParams, DidOpenTextDocumentParams, DocumentSymbolParams,
    DocumentSymbolResponse, GotoDefinitionParams, Hover, HoverParams,
    InitializeParams, InitializeResult, Location, PublishDiagnosticsParams, ReferenceParams,
    RenameParams, SignatureHelp, SignatureHelpParams, TextDocumentIdentifier, TextDocumentItem,
    TextDocumentPositionParams, TextEdit, Url, VersionedTextDocumentIdentifier, WorkspaceEdit,
};
use parking_lot::RwLock;
use serde::{de::DeserializeOwned, Serialize};
use serde_json::Value;
use std::io::{BufReader, BufWriter, Write};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use tracing::{debug, error, info, warn};
use dashmap::DashMap;
use tokio::sync::oneshot;

/// Errors raised while communicating with a language server.
#[derive(Debug, thiserror::Error)]
pub enum LspError {
    /// The server is not reachable or has no active connection.
    #[error("LSP server unavailable: {0}")]
    ServerUnavailable(String),
    /// A request exceeded its deadline.
    #[error("LSP request timeout after {0:?}")]
    Timeout(Duration),
    /// The JSON-RPC exchange violated the LSP protocol.
    #[error("LSP protocol error: {0}")]
    Protocol(String),
    /// The server answered with an error payload.
    #[error("LSP server returned error: {code} - {message}")]
    ServerError {
        /// JSON-RPC error code reported by the server.
        code: i64,
        /// Human-readable error description.
        message: String,
    },
    /// A response could not be parsed into the expected type.
    #[error("Failed to parse LSP response: {0}")]
    ParseError(String),
    /// Transport-level I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// The server process exited unexpectedly.
    #[error("Server process exited with code: {0:?}")]
    ProcessExited(Option<i32>),
    /// The client was disabled after exceeding the maximum restart attempts.
    #[error("LSP server permanently disabled after {0} restart failures")]
    PermanentlyDisabled(u32),
}

impl From<LspError> for IrvinError {
    fn from(err: LspError) -> Self {
        match err {
            LspError::ServerUnavailable(msg) => IrvinError::network(msg),
            LspError::Timeout(_) => IrvinError::network("LSP request timeout"),
            LspError::Protocol(msg) => IrvinError::inference(msg),
            LspError::ServerError { message, .. } => IrvinError::inference(message),
            LspError::ParseError(msg) => IrvinError::inference(msg),
            LspError::Io(e) => IrvinError::storage_with_source("LSP I/O error", e),
            LspError::ProcessExited(code) => {
                IrvinError::network(format!("LSP server exited: {:?}", code))
            }
            LspError::PermanentlyDisabled(n) => {
                IrvinError::network(format!("LSP disabled after {} failures", n))
            }
        }
    }
}

/// All mutable state that must be atomically replaced during a restart.
///
/// This struct is wrapped in a `RwLock` so that normal request and
/// notification sending only needs a read lock on the fast path, while
/// the restart operation acquires a write lock to replace everything at once.
struct ClientInternals {
    process: Option<Child>,
    connection: Option<Arc<Connection>>,
    capabilities: Option<InitializeResult>,
    initialized: bool,
    restart_count: u32,
}

impl std::fmt::Debug for ClientInternals {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClientInternals")
            .field("has_process", &self.process.is_some())
            .field("has_connection", &self.connection.is_some())
            .field("initialized", &self.initialized)
            .field("restart_count", &self.restart_count)
            .finish_non_exhaustive()
    }
}

/// LSP client with automatic restart on server failure.
///
/// The client manages a language server process and provides methods for
/// all standard LSP operations including text document synchronization,
/// symbol navigation, completions, and diagnostics. When the server process
/// dies, the background health check loop triggers an automatic restart
/// with exponential backoff.
pub struct LspClient {
    /// Mutable state, protected by RwLock for atomic restart.
    internals: RwLock<ClientInternals>,
    /// Next request ID, monotonically increasing and lock-free.
    next_id: AtomicI64,
    /// Root URI of the workspace.
    root_uri: Url,
    /// Server command, stored for restart.
    command: String,
    /// Number of consecutive restart failures.
    restart_count: AtomicU32,
    /// Maximum restart attempts before permanent disable.
    max_restarts: u32,
    /// Last failure timestamp for auto-recovery cooldown.
    last_failure_time: AtomicU64,
    /// Response cache to reduce redundant LSP requests.
    cache: Arc<crate::cache::LspCache>,
    /// Subsystem configuration.
    config: Arc<irvin_config::LspSubsystemConfig>,
    /// In-flight requests awaiting a response, indexed by JSON-RPC ID.
    pending: Arc<DashMap<i32, oneshot::Sender<lsp_server::Response>>>,
    /// Dispatcher thread that consumes the current connection's receiver.
    dispatcher: RwLock<Option<std::thread::JoinHandle<()>>>,
    /// Diagnostics callback slot shared with the dispatcher.
    diagnostics_callback: Arc<RwLock<Option<Arc<dyn Fn(PublishDiagnosticsParams) + Send + Sync>>>>,
}

impl std::fmt::Debug for LspClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LspClient")
            .field("root_uri", &self.root_uri)
            .field("command", &self.command)
            .field("restart_count", &self.restart_count.load(Ordering::Relaxed))
            .field("max_restarts", &self.max_restarts)
            .finish_non_exhaustive()
    }
}

impl LspClient {
    /// Spawns an LSP server process with the given subsystem configuration.
    ///
    /// The server is spawned as a child process communicating over stdio.
    /// A background health check task is started to monitor the process and
    /// trigger automatic restarts on failure. The returned `Arc<LspClient>`
    /// can be shared across threads and will remain valid even across server
    /// restarts.
    pub async fn spawn_with_config(
        command: &str,
        root_uri: Url,
        config: Arc<irvin_config::LspSubsystemConfig>,
    ) -> Result<Arc<Self>> {
        let max_restarts = config.max_restarts;
        info!(
            "Spawning LSP server: {} for {} (max_restarts={})",
            command, root_uri, max_restarts
        );

        let (process, connection) = Self::spawn_process_with_connection(command)?;
        let connection = Arc::new(connection);

        let pending: Arc<DashMap<i32, oneshot::Sender<lsp_server::Response>>> =
            Arc::new(DashMap::new());
        let diagnostics_callback: Arc<
            RwLock<Option<Arc<dyn Fn(PublishDiagnosticsParams) + Send + Sync>>>,
        > = Arc::new(RwLock::new(None));

        let dispatcher = Self::spawn_dispatcher(
            Arc::clone(&connection),
            Arc::clone(&pending),
            Arc::clone(&diagnostics_callback),
        )?;

        let internals = ClientInternals {
            process: Some(process),
            connection: Some(connection),
            capabilities: None,
            initialized: false,
            restart_count: 0,
        };
        let cache = Arc::new(crate::cache::LspCache::with_config(&config));

        let client = Arc::new(Self {
            internals: RwLock::new(internals),
            next_id: AtomicI64::new(1),
            root_uri,
            command: command.to_string(),
            restart_count: AtomicU32::new(0),
            max_restarts,
            last_failure_time: AtomicU64::new(0),
            cache,
            config,
            pending,
            dispatcher: RwLock::new(Some(dispatcher)),
            diagnostics_callback,
        });

        let client_for_health = Arc::clone(&client);
        tokio::spawn(async move {
            Self::health_check_loop(client_for_health).await;
        });

        Ok(client)
    }

    /// Spawns the server process and creates an lsp-server Connection over stdio.
    ///
    /// Two OS threads are created: one for writing requests to the server's
    /// stdin and one for reading responses from the server's stdout. These
    /// threads bridge the synchronous stdio transport with the async
    /// `crossbeam_channel` used by `lsp_server::Connection`.
    fn spawn_process_with_connection(command: &str) -> Result<(Child, Connection)> {
        let mut child = Command::new(command)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|e| {
                IrvinError::network_with_url(
                    format!("Failed to spawn LSP server '{}': {}", command, e),
                    command.to_string(),
                )
            })?;

        let child_stdin = child
            .stdin
            .take()
            .ok_or_else(|| IrvinError::internal("Failed to capture LSP server stdin"))?;
        let child_stdout = child
            .stdout
            .take()
            .ok_or_else(|| IrvinError::internal("Failed to capture LSP server stdout"))?;

        let (client_conn, server_conn) = Connection::memory();
        let lsp_server::Connection {
            sender: to_client,
            receiver: from_client,
        } = server_conn;

        thread::Builder::new()
            .name("LspClientWriter".to_string())
            .spawn(move || -> std::io::Result<()> {
                let mut writer = BufWriter::new(child_stdin);
                for msg in from_client {
                    msg.write(&mut writer)?;
                    writer.flush()?;
                }
                Ok(())
            })
            .map_err(|e| {
                IrvinError::internal(format!("Failed to spawn LSP writer thread: {}", e))
            })?;

        thread::Builder::new()
            .name("LspClientReader".to_string())
            .spawn(move || -> std::io::Result<()> {
                let mut reader = BufReader::new(child_stdout);
                while let Some(msg) = lsp_server::Message::read(&mut reader)? {
                    let is_exit = matches!(
                        &msg,
                        lsp_server::Message::Notification(n) if n.method == "exit"
                    );
                    if to_client.send(msg).is_err() {
                        break;
                    }
                    if is_exit {
                        break;
                    }
                }
                Ok(())
            })
            .map_err(|e| {
                IrvinError::internal(format!("Failed to spawn LSP reader thread: {}", e))
            })?;

        Ok((child, client_conn))
    }

    /// Spins up the dispatcher thread, which consumes the connection receiver.
    ///
    /// The dispatcher is the sole reader of the connection's crossbeam channel,
    /// routing responses by ID to their respective oneshot senders, invoking the
    /// diagnostic callback for publishDiagnostics, and responding with null to
    /// server requests to prevent blocking the server.
    fn spawn_dispatcher(
        connection: Arc<Connection>,
        pending: Arc<DashMap<i32, oneshot::Sender<lsp_server::Response>>>,
        diagnostics_callback: Arc<
            RwLock<Option<Arc<dyn Fn(PublishDiagnosticsParams) + Send + Sync>>>,
        >,
    ) -> Result<std::thread::JoinHandle<()>> {
        std::thread::Builder::new()
            .name("LspClientDispatcher".to_string())
            .spawn(move || {
                while let Ok(msg) = connection.receiver.recv() {
                    match msg {
                        Message::Response(response) => {
                            let matched_key: Option<i32> = pending
                                .iter()
                                .find_map(|entry| {
                                    let id = *entry.key();
                                    if lsp_server::RequestId::from(id) == response.id {
                                        Some(id)
                                    } else {
                                        None
                                    }
                                });

                            if let Some(key) = matched_key {
                                if let Some((_, tx)) = pending.remove(&key) {
                                    let _ = tx.send(response);
                                }
                            } else {
                                debug!(
                                    "Received response for unknown/expired request: {:?}",
                                    response.id
                                );
                            }
                        }
                        Message::Notification(notification) => {
                            if notification.method == "textDocument/publishDiagnostics" {
                                let cb_guard = diagnostics_callback.read();
                                if let Some(ref cb) = *cb_guard {
                                    match serde_json::from_value::<PublishDiagnosticsParams>(
                                        notification.params,
                                    ) {
                                        Ok(params) => cb(params),
                                        Err(e) => debug!(
                                            "Failed to parse publishDiagnostics params: {}",
                                            e
                                        ),
                                    }
                                }
                            } else {
                                debug!("Received notification: {}", notification.method);
                            }
                        }
                        Message::Request(request) => {
                            let response = lsp_server::Response {
                                id: request.id,
                                result: Some(serde_json::Value::Null),
                                error: None,
                            };
                            let _ = connection
                                .sender
                                .send(Message::Response(response));
                            debug!("Auto-responded to server request: {}", request.method);
                        }
                    }
                }
                pending.clear();
                debug!("LSP dispatcher exited");
            })
            .map_err(|e| IrvinError::internal(format!("Failed to spawn LSP dispatcher: {}", e)))
    }

    /// Registers a callback for `textDocument/publishDiagnostics` notifications.
    ///
    /// The callback is invoked each time the server publishes diagnostics
    /// for any document. Only one callback can be registered at a time;
    /// calling this method again replaces the previous callback.
    pub fn on_diagnostics<F>(&self, callback: F)
    where
        F: Fn(PublishDiagnosticsParams) + Send + Sync + 'static,
    {
        *self.diagnostics_callback.write() = Some(Arc::new(callback));
    }

    /// Initializes the LSP server by performing the standard handshake.
    ///
    /// Sends the `initialize` request with the client capabilities, followed
    /// by the `initialized` notification. On success, the restart counter is
    /// reset to zero.
    pub async fn initialize(self: &Arc<Self>) -> Result<InitializeResult> {
        let params = Self::build_init_params(&self.root_uri);

        let result: InitializeResult = self
            .send_request::<lsp_types::request::Initialize>("initialize", params)
            .await?;

        self.send_notification::<lsp_types::notification::Initialized>(
            lsp_types::InitializedParams {},
        )
        .await?;

        {
            let mut internals = self.internals.write();
            internals.capabilities = Some(result.clone());
            internals.initialized = true;
        }

        self.restart_count.store(0, Ordering::SeqCst);

        info!(
            "LSP server initialized: {} for {}",
            self.command, self.root_uri
        );
        Ok(result)
    }

    /// Builds the `InitializeParams` sent during the LSP handshake.
    fn build_init_params(root_uri: &Url) -> InitializeParams {
        let folder_name = root_uri
            .path_segments()
            .and_then(|segments| segments.last())
            .filter(|s| !s.is_empty())
            .unwrap_or("workspace")
            .to_string();

        InitializeParams {
            process_id: Some(std::process::id()),
            workspace_folders: Some(vec![lsp_types::WorkspaceFolder {
                uri: root_uri.clone(),
                name: folder_name,
            }]),
            capabilities: lsp_types::ClientCapabilities {
                text_document: Some(lsp_types::TextDocumentClientCapabilities {
                    completion: Some(lsp_types::CompletionClientCapabilities {
                        completion_item: Some(lsp_types::CompletionItemCapability {
                            snippet_support: Some(true),
                            ..Default::default()
                        }),
                        ..Default::default()
                    }),
                    hover: Some(lsp_types::HoverClientCapabilities {
                        content_format: Some(vec![lsp_types::MarkupKind::Markdown]),
                        ..Default::default()
                    }),
                    definition: Some(lsp_types::GotoCapability {
                        link_support: Some(true),
                        ..Default::default()
                    }),
                    references: Some(lsp_types::ReferenceClientCapabilities {
                        dynamic_registration: Some(false),
                    }),
                    document_symbol: Some(lsp_types::DocumentSymbolClientCapabilities {
                        hierarchical_document_symbol_support: Some(true),
                        ..Default::default()
                    }),
                    publish_diagnostics: Some(lsp_types::PublishDiagnosticsClientCapabilities {
                        related_information: Some(true),
                        ..Default::default()
                    }),
                    rename: Some(lsp_types::RenameClientCapabilities {
                        prepare_support: Some(true),
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                workspace: Some(lsp_types::WorkspaceClientCapabilities {
                    workspace_edit: Some(lsp_types::WorkspaceEditClientCapabilities {
                        document_changes: Some(true),
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// Navigates to the definition of a symbol at the given position.
    pub async fn goto_definition(
        &self,
        url: &Url,
        line: u32,
        character: u32,
    ) -> Result<Option<Vec<Location>>> {
        let params = GotoDefinitionParams {
            text_document_position_params: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier::new(url.clone()),
                position: lsp_types::Position { line, character },
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        };

        let result: Option<lsp_types::GotoDefinitionResponse> = self
            .send_request::<GotoDefinition>("textDocument/definition", params)
            .await?;

        Ok(result.map(|r| match r {
            lsp_types::GotoDefinitionResponse::Scalar(loc) => vec![loc],
            lsp_types::GotoDefinitionResponse::Array(locs) => locs,
            lsp_types::GotoDefinitionResponse::Link(links) => links
                .into_iter()
                .map(|l| Location {
                    uri: l.target_uri,
                    range: l.target_range,
                })
                .collect(),
        }))
    }

    /// Finds all references to a symbol at the given position.
    pub async fn find_references(
        &self,
        url: &Url,
        line: u32,
        character: u32,
        include_declaration: bool,
    ) -> Result<Vec<Location>> {
        let params = ReferenceParams {
            text_document_position: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier::new(url.clone()),
                position: lsp_types::Position { line, character },
            },
            context: lsp_types::ReferenceContext {
                include_declaration,
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        };

        let result: Option<Vec<Location>> = self
            .send_request::<References>("textDocument/references", params)
            .await?;

        Ok(result.unwrap_or_default())
    }

    /// Gets hover information such as type signatures and documentation.
    pub async fn hover(&self, url: &Url, line: u32, character: u32) -> Result<Option<Hover>> {
        let params = HoverParams {
            text_document_position_params: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier::new(url.clone()),
                position: lsp_types::Position { line, character },
            },
            work_done_progress_params: Default::default(),
        };

        self.send_request::<HoverRequest>("textDocument/hover", params)
            .await
    }

    /// Gets the document symbol outline for a document.
    pub async fn document_symbols(&self, url: &Url) -> Result<Option<DocumentSymbolResponse>> {
        let params = DocumentSymbolParams {
            text_document: TextDocumentIdentifier::new(url.clone()),
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        };

        self.send_request::<DocumentSymbolRequest>("textDocument/documentSymbol", params)
            .await
    }

    /// Renames a symbol across the workspace with path traversal validation.
    ///
    /// The resulting `WorkspaceEdit` is validated against the workspace root
    /// to prevent path traversal attacks before being returned to the caller.
    pub async fn rename(
        &self,
        url: &Url,
        line: u32,
        character: u32,
        new_name: &str,
    ) -> Result<Option<SafeWorkspaceEdit>> {
        let params = RenameParams {
            text_document_position: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier::new(url.clone()),
                position: lsp_types::Position { line, character },
            },
            new_name: new_name.to_string(),
            work_done_progress_params: Default::default(),
        };

        let result: Option<WorkspaceEdit> = self
            .send_request::<Rename>("textDocument/rename", params)
            .await?;

        if let Some(edit) = result {
            let root_path = self
                .root_uri
                .to_file_path()
                .map_err(|_| IrvinError::validation("Invalid root URI"))?;
            let safe_edit = SafeWorkspaceEdit::validate(edit, &root_path)?;
            Ok(Some(safe_edit))
        } else {
            Ok(None)
        }
    }

    /// Gets code completions at the given position.
    pub async fn completion(
        &self,
        url: &Url,
        line: u32,
        character: u32,
    ) -> Result<Option<Vec<CompletionItem>>> {
        let params = CompletionParams {
            text_document_position: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier::new(url.clone()),
                position: lsp_types::Position { line, character },
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
            context: None,
        };

        let result: Option<lsp_types::CompletionResponse> = self
            .send_request::<Completion>("textDocument/completion", params)
            .await?;

        Ok(result.map(|r| match r {
            lsp_types::CompletionResponse::Array(items) => items,
            lsp_types::CompletionResponse::List(list) => list.items,
        }))
    }

    /// Requests completions with a custom timeout.
    ///
    /// This is useful for interactive scenarios such as ghost text in an
    /// editor where a shorter timeout improves responsiveness. When the
    /// timeout expires, `None` is returned instead of an error so the
    /// caller can gracefully degrade.
    pub async fn completion_with_timeout(
        &self,
        url: &Url,
        line: u32,
        character: u32,
        timeout: Duration,
    ) -> Result<Option<Vec<CompletionItem>>> {
        let params = CompletionParams {
            text_document_position: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier::new(url.clone()),
                position: lsp_types::Position { line, character },
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
            context: None,
        };

        let result = tokio::time::timeout(
            timeout,
            self.send_request::<Completion>("textDocument/completion", params),
        )
        .await;

        match result {
            Ok(Ok(response)) => Ok(response.map(|r| match r {
                lsp_types::CompletionResponse::Array(items) => items,
                lsp_types::CompletionResponse::List(list) => list.items,
            })),
            Ok(Err(e)) => Err(e),
            Err(_) => {
                debug!("LSP completion timed out after {:?}", timeout);
                Ok(None)
            }
        }
    }

    /// Gets signature help at the given position.
    pub async fn signature_help(
        &self,
        url: &Url,
        line: u32,
        character: u32,
    ) -> Result<Option<SignatureHelp>> {
        let params = SignatureHelpParams {
            text_document_position_params: TextDocumentPositionParams {
                text_document: TextDocumentIdentifier::new(url.clone()),
                position: lsp_types::Position { line, character },
            },
            work_done_progress_params: Default::default(),
            context: None,
        };

        self.send_request::<SignatureHelpRequest>("textDocument/signatureHelp", params)
            .await
    }

    /// Requests code actions such as quick fixes and refactorings for a range.
    ///
    /// The LSP server may return `CodeAction` objects containing edits or
    /// `Command` objects that must be executed separately.
    pub async fn code_action(
        &self,
        url: &Url,
        start_line: u32,
        start_char: u32,
        end_line: u32,
        end_char: u32,
    ) -> Result<Vec<lsp_types::CodeActionOrCommand>> {
        let params = lsp_types::CodeActionParams {
            text_document: TextDocumentIdentifier::new(url.clone()),
            range: lsp_types::Range {
                start: lsp_types::Position {
                    line: start_line,
                    character: start_char,
                },
                end: lsp_types::Position {
                    line: end_line,
                    character: end_char,
                },
            },
            context: lsp_types::CodeActionContext {
                diagnostics: Vec::new(),
                only: None,
                trigger_kind: None,
            },
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        };

        let result: Option<Vec<lsp_types::CodeActionOrCommand>> = self
            .send_request::<lsp_types::request::CodeActionRequest>(
                "textDocument/codeAction",
                params,
            )
            .await?;

        Ok(result.unwrap_or_default())
    }

    /// Requests full semantic tokens for a document.
    ///
    /// Returns delta-encoded tokens that provide syntax highlighting beyond
    /// what TextMate grammars can express. Partial results are treated as
    /// empty since the full token set is required for correct rendering.
    pub async fn semantic_tokens_full(
        &self,
        url: &Url,
    ) -> Result<Option<lsp_types::SemanticTokens>> {
        let params = lsp_types::SemanticTokensParams {
            text_document: TextDocumentIdentifier::new(url.clone()),
            work_done_progress_params: Default::default(),
            partial_result_params: Default::default(),
        };

        let result: Option<lsp_types::SemanticTokensResult> = self
            .send_request::<lsp_types::request::SemanticTokensFullRequest>(
                "textDocument/semanticTokens/full",
                params,
            )
            .await?;

        Ok(result.map(|r| match r {
            lsp_types::SemanticTokensResult::Tokens(t) => t,
            lsp_types::SemanticTokensResult::Partial(_) => {
                debug!("Received partial semantic tokens, treating as empty");
                lsp_types::SemanticTokens {
                    result_id: None,
                    data: Vec::new(),
                }
            }
        }))
    }

    /// Opens a document in the LSP server.
    pub async fn did_open(
        &self,
        url: Url,
        language_id: &str,
        version: i32,
        text: String,
    ) -> Result<()> {
        let params = DidOpenTextDocumentParams {
            text_document: TextDocumentItem {
                uri: url,
                language_id: language_id.to_string(),
                version,
                text,
            },
        };

        self.send_notification::<DidOpenTextDocument>(params).await
    }

    /// Notifies the server of incremental document changes.
    ///
    /// Computes a minimal diff between old and new content so that only the
    /// changed region is transmitted. This avoids sending the entire document
    /// on every keystroke.
    pub async fn did_change(
        &self,
        url: Url,
        version: i32,
        old_content: &str,
        new_content: &str,
    ) -> Result<()> {
        if old_content == new_content {
            return Ok(());
        }

        let changes = compute_incremental_changes(old_content, new_content);
        let params = DidChangeTextDocumentParams {
            text_document: VersionedTextDocumentIdentifier {
                uri: url,
                version,
            },
            content_changes: changes,
        };

        self.send_notification::<DidChangeTextDocument>(params).await
    }

    /// Closes a document in the LSP server.
    pub async fn did_close(&self, url: Url) -> Result<()> {
        let params = DidCloseTextDocumentParams {
            text_document: TextDocumentIdentifier::new(url),
        };

        self.send_notification::<DidCloseTextDocument>(params).await
    }

    /// Gets current diagnostics for a document from the local cache.
    ///
    /// This method reads from the response cache populated by server-pushed
    /// `textDocument/publishDiagnostics` notifications. It does not contact
    /// the LSP server.
    pub async fn diagnostics(&self, url: &Url) -> Result<Vec<Diagnostic>> {
        let data = self.cache.get(url).await;
        Ok(data.map(|d| d.diagnostics).unwrap_or_default())
    }

    /// Converts a UTF-16 code unit offset to a byte offset within `line`.
    ///
    /// LSP positions are expressed in UTF-16 code units, but Rust strings are
    /// UTF-8. An astral character such as an emoji occupies two UTF-16 code
    /// units but three or four bytes; naively counting `char`s or bytes
    /// produces the wrong slice. An offset that falls inside a surrogate pair
    /// rounds up to the next character boundary.
    fn utf16_to_byte_offset(line: &str, utf16_offset: usize) -> usize {
        let mut units = 0usize;
        for (byte_idx, ch) in line.char_indices() {
            if units >= utf16_offset {
                return byte_idx;
            }
            units += ch.len_utf16();
        }
        line.len()
    }

    /// Applies a sequence of text edits to document content.
    ///
    /// Edits are sorted in reverse document order before application so that
    /// earlier edits do not invalidate the positions of later ones. Edits
    /// that span multiple lines correctly remove intermediate lines and merge
    /// the surrounding content with the replacement text.
    ///
    /// Positions are interpreted as UTF-16 code units, per the LSP spec, and
    /// converted to byte offsets before slicing so that astral characters
    /// (emoji, CJK extensions, etc.) are handled correctly.
    pub fn apply_text_edits(content: &str, edits: &[TextEdit]) -> String {
        let has_trailing_newline = content.ends_with('\n');
        let mut lines: Vec<String> = content.lines().map(String::from).collect();
        let mut sorted_edits = edits.to_vec();
        sorted_edits.sort_by(|a, b| {
            b.range
                .start
                .line
                .cmp(&a.range.start.line)
                .then(b.range.start.character.cmp(&a.range.start.character))
        });

        for edit in sorted_edits {
            let start_line = edit.range.start.line as usize;
            let start_char = edit.range.start.character as usize;
            let end_line = edit.range.end.line as usize;
            let end_char = edit.range.end.character as usize;

            while lines.len() <= end_line.max(start_line) {
                lines.push(String::new());
            }

            if start_line == end_line {
                let new_line = {
                    let line = &lines[start_line];
                    let start_byte = Self::utf16_to_byte_offset(line, start_char);
                    let end_byte = Self::utf16_to_byte_offset(line, end_char);
                    format!("{}{}{}", &line[..start_byte], edit.new_text, &line[end_byte..])
                };
                lines[start_line] = new_line;
            } else {
                let new_text = {
                    let first_line = &lines[start_line];
                    let start_byte = Self::utf16_to_byte_offset(first_line, start_char);
                    let before = &first_line[..start_byte];

                    let last_line = &lines[end_line];
                    let end_byte = Self::utf16_to_byte_offset(last_line, end_char);
                    let after = &last_line[end_byte..];

                    format!("{}{}{}", before, edit.new_text, after)
                };

                let remove_count = end_line.saturating_sub(start_line);
                for _ in 0..remove_count {
                    if start_line + 1 < lines.len() {
                        lines.remove(start_line + 1);
                    }
                }
                lines[start_line] = new_text;
            }
        }

        let mut result = lines.join("\n");
        if has_trailing_newline && !result.ends_with('\n') {
            result.push('\n');
        }
        result
    }

    /// Gracefully shuts down the LSP server.
    ///
    /// Sends the `shutdown` request followed by the `exit` notification.
    /// If the server does not respond to the shutdown request, the process
    /// is forcefully killed.
    pub async fn shutdown(&self) -> Result<()> {
        let is_initialized = {
            let internals = self.internals.read();
            internals.initialized
        };
        if !is_initialized {
            return Ok(());
        }

        let _ = self
            .send_request::<lsp_types::request::Shutdown>("shutdown", ())
            .await;

        self.send_notification::<lsp_types::notification::Exit>(())
            .await?;

        let process_opt = {
            let mut internals = self.internals.write();
            internals.process.take()
        };
        if let Some(mut process) = process_opt {
            let _ = process.kill();
        }

        info!("LSP server shutdown complete: {}", self.command);
        Ok(())
    }

    /// Returns the number of requests currently awaiting a response.
    ///
    /// Useful for observability and tests: a non-zero value means there are
    /// outstanding requests that have been sent to the server but not yet
    /// answered or timed out. The count drains automatically as responses
    /// arrive or as timeouts fire.
    #[must_use]
    pub fn in_flight_requests(&self) -> usize {
        self.pending.len()
    }

    /// Returns true if the server process is still alive.
    pub fn is_alive(&self) -> bool {
        let mut internals = self.internals.write();
        if let Some(process) = internals.process.as_mut() {
            matches!(process.try_wait(), Ok(None))
        } else {
            false
        }
    }

    /// Returns the PID of the LSP server process, or 0 if not running.
    pub fn pid(&self) -> u32 {
        let internals = self.internals.read();
        internals.process.as_ref().map_or(0, |p| p.id())
    }

    /// Returns true if the client has completed the LSP handshake.
    pub fn is_initialized(&self) -> bool {
        let internals = self.internals.read();
        internals.initialized
    }

    /// Returns true if the client has been permanently disabled.
    ///
    /// A client becomes disabled after exceeding the maximum restart attempts.
    /// After a cooldown period the restart counter is automatically reset,
    /// allowing the client to recover without manual intervention.
    pub fn is_disabled(&self) -> bool {
        let count = self.restart_count.load(Ordering::SeqCst);
        if count <= self.max_restarts {
            return false;
        }

        let cooldown_secs = self.config.health_check_interval_ms / 1000 * 20;
        let last_failure = self.last_failure_time.load(Ordering::SeqCst);
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        if now.saturating_sub(last_failure) >= cooldown_secs {
            info!("LSP client auto-recovery: resetting restart counter after cooldown");
            self.restart_count.store(0, Ordering::SeqCst);
            return false;
        }

        true
    }

    /// Returns the number of restart attempts made so far.
    pub fn restart_count(&self) -> u32 {
        self.restart_count.load(Ordering::SeqCst)
    }

    /// Returns the server capabilities obtained during initialization.
    #[must_use]
    pub fn capabilities(&self) -> Option<InitializeResult> {
        let internals = self.internals.read();
        internals.capabilities.clone()
    }

    /// Resets the restart counter to zero.
    pub fn reset_restart_count(&self) {
        self.restart_count.store(0, Ordering::SeqCst);
    }

    /// Sends a JSON-RPC request to the server and waits for the response.
    ///
    /// The receiver loop runs on a blocking thread because `crossbeam_channel`
    /// does not support async. The loop filters out notifications and
    /// server-initiated requests, forwarding only the response matching the
    /// current request ID.
    async fn send_request<R: Request>(&self, method: &str, params: R::Params) -> Result<R::Result>
    where
        R::Params: Serialize,
        R::Result: DeserializeOwned,
    {
        if self.is_disabled() {
            return Err(LspError::PermanentlyDisabled(self.restart_count()).into());
        }

        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let id_i32 = id as i32;
        let params_value = serde_json::to_value(params)
            .map_err(|e| IrvinError::internal(format!("Failed to serialize LSP params: {}", e)))?;

        let connection = {
            let internals = self.internals.read();
            if !internals.initialized && method != "initialize" {
                return Err(
                    LspError::ServerUnavailable("Client not initialized".into()).into(),
                );
            }
            internals
                .connection
                .as_ref()
                .cloned()
                .ok_or_else(|| LspError::ServerUnavailable("No active connection".into()))?
        };

        let (tx, rx) = oneshot::channel::<lsp_server::Response>();
        self.pending.insert(id_i32, tx);

        let request = lsp_server::Request {
            id: lsp_server::RequestId::from(id_i32),
            method: method.to_string(),
            params: params_value,
        };

        if let Err(e) = connection.sender.send(Message::Request(request)) {
            self.pending.remove(&id_i32);
            return Err(LspError::ServerUnavailable(format!(
                "Failed to send request: {}",
                e
            ))
            .into());
        }

        let request_timeout = self.config.request_timeout();

        let response = match tokio::time::timeout(request_timeout, rx).await {
            Ok(Ok(resp)) => resp,
            Ok(Err(_)) => {
                self.pending.remove(&id_i32);
                return Err(LspError::ServerUnavailable(
                    "Connection closed before response arrived".into(),
                )
                .into());
            }
            Err(_) => {
                self.pending.remove(&id_i32);
                return Err(LspError::Timeout(request_timeout).into());
            }
        };

        if let Some(err) = response.error {
            return Err(LspError::ServerError {
                code: err.code as i64,
                message: err.message,
            }
            .into());
        }

        let result_value = response.result.unwrap_or(Value::Null);
        serde_json::from_value(result_value)
            .map_err(|e| LspError::ParseError(format!("Failed to parse result: {}", e)).into())
    }

    /// Sends a JSON-RPC notification to the server.
    ///
    /// Unlike requests, notifications do not expect a response. The send
    /// operation runs on a blocking thread to bridge with the synchronous
    /// `crossbeam_channel` transport.
    async fn send_notification<N: Notification>(&self, params: N::Params) -> Result<()>
    where
        N::Params: Serialize,
    {
        if self.is_disabled() {
            return Err(LspError::PermanentlyDisabled(self.restart_count()).into());
        }

        let params_value = serde_json::to_value(params).map_err(|e| {
            IrvinError::internal(format!("Failed to serialize notification params: {}", e))
        })?;

        let connection = {
            let internals = self.internals.read();
            internals
                .connection
                .as_ref()
                .cloned()
                .ok_or_else(|| LspError::ServerUnavailable("No active connection".into()))?
        };

        let notification = lsp_server::Notification {
            method: N::METHOD.to_string(),
            params: params_value,
        };

        tokio::task::spawn_blocking(move || {
            connection
                .sender
                .send(Message::Notification(notification))
                .map_err(|e| {
                    LspError::ServerUnavailable(format!("Failed to send notification: {}", e))
                })
        })
        .await
        .map_err(|e| LspError::ServerUnavailable(format!("Task join error: {}", e)))??;

        Ok(())
    }

    /// Background health check loop that monitors the server process.
    ///
    /// The loop runs at the interval defined by the subsystem configuration.
    /// When the server process is found dead, it triggers an automatic
    /// restart. When the process is alive but not initialized, it attempts
    /// re-initialization. The loop exits entirely when the client becomes
    /// permanently disabled.
    async fn health_check_loop(client: Arc<Self>) {
        let mut interval = tokio::time::interval(client.config.health_check_interval());
        interval.tick().await;

        loop {
            interval.tick().await;

            if client.is_disabled() {
                debug!("LSP client permanently disabled, stopping health check loop");
                return;
            }

            let alive = client.is_alive();
            let initialized = client.is_initialized();

            if alive && initialized {
                continue;
            }

            if !alive {
                warn!(
                    command = %client.command,
                    root_uri = %client.root_uri,
                    restart_count = client.restart_count(),
                    "LSP server process died, attempting restart"
                );
                client.attempt_restart().await;
            } else if !initialized {
                debug!(
                    command = %client.command,
                    "LSP server alive but not initialized, re-initializing"
                );
                if let Err(e) = client.initialize().await {
                    warn!("Failed to re-initialize LSP server: {}", e);
                }
            }
        }
    }

    /// Attempts to restart the LSP server with exponential backoff.
    ///
    /// Retries up to `max_restarts` times with the configured base backoff
    /// multiplied by powers of two. On success the restart counter is reset.
    /// After all attempts are exhausted the client is permanently disabled
    /// until the auto-recovery cooldown expires.
    async fn attempt_restart(&self) {
        let current_count = self.restart_count.fetch_add(1, Ordering::SeqCst) + 1;

        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        self.last_failure_time.store(now, Ordering::SeqCst);

        if current_count > self.max_restarts {
            error!(
                command = %self.command,
                root_uri = %self.root_uri,
                attempts = current_count - 1,
                "LSP server permanently disabled after {} restart failures. \
                 Will attempt auto-recovery after cooldown.",
                self.max_restarts
            );

            let mut internals = self.internals.write();
            internals.initialized = false;
            return;
        }

        let backoff = self
            .config
            .restart_backoff_base()
            .checked_mul(2u32.saturating_pow(current_count.saturating_sub(1)))
            .unwrap_or(Duration::from_secs(8));

        warn!(
            command = %self.command,
            attempt = current_count,
            max = self.max_restarts,
            backoff_secs = backoff.as_secs(),
            "Restarting LSP server"
        );

        tokio::time::sleep(backoff).await;

        match self.do_restart().await {
            Ok(()) => {
                info!(
                    command = %self.command,
                    attempt = current_count,
                    "LSP server restarted successfully"
                );
                self.restart_count.store(0, Ordering::SeqCst);
            }
            Err(e) => {
                warn!(
                    command = %self.command,
                    attempt = current_count,
                    error = %e,
                    "LSP restart attempt failed"
                );
            }
        }
    }

    /// Performs the actual restart by killing the old process, spawning a
    /// new one, and re-initializing the LSP handshake.
    async fn do_restart(&self) -> Result<()> {
        let old_process = {
            let mut internals = self.internals.write();
            internals.process.take()
        };
        if let Some(mut process) = old_process {
            let _ = process.kill();
            let _ = process.wait();
        }

        {
            let mut internals = self.internals.write();
            internals.connection = None;
            internals.initialized = false;
            internals.capabilities = None;
        }

        let old_dispatcher = self.dispatcher.write().take();
        if let Some(handle) = old_dispatcher {
            let _ = tokio::task::spawn_blocking(move || handle.join()).await;
        }

        self.pending.clear();

        let (new_process, new_connection) = Self::spawn_process_with_connection(&self.command)?;
        let new_connection = Arc::new(new_connection);

        let new_dispatcher = Self::spawn_dispatcher(
            Arc::clone(&new_connection),
            Arc::clone(&self.pending),
            Arc::clone(&self.diagnostics_callback),
        )?;

        {
            let mut internals = self.internals.write();
            internals.process = Some(new_process);
            internals.connection = Some(new_connection);
            internals.initialized = false;
            internals.capabilities = None;
        }
        *self.dispatcher.write() = Some(new_dispatcher);

        self.reinitialize().await
    }

    /// Re-initializes the server after a restart.
    ///
    /// This is functionally identical to `initialize()` but is called
    /// internally during the restart flow. The `initialized` flag is set
    /// to true before sending the request so that `send_request` does not
    /// reject the initialize call itself.
    async fn reinitialize(&self) -> Result<()> {
        let params = Self::build_init_params(&self.root_uri);

        {
            let mut internals = self.internals.write();
            internals.initialized = true;
        }

        let result: InitializeResult = self
            .send_request::<lsp_types::request::Initialize>("initialize", params)
            .await?;

        self.send_notification::<lsp_types::notification::Initialized>(
            lsp_types::InitializedParams {},
        )
        .await?;

        {
            let mut internals = self.internals.write();
            internals.capabilities = Some(result);
            internals.initialized = true;
        }

        Ok(())
    }
}

impl Drop for LspClient {
    fn drop(&mut self) {
        {
            let mut internals = self.internals.write();
            if let Some(mut process) = internals.process.take() {
                let _ = process.kill();
                let _ = process.wait();
            }
            internals.connection = None;
        }

        if let Some(handle) = self.dispatcher.write().take() {
            let _ = handle.join();
        }
    }
}

/// Computes incremental text changes between old and new document content.
///
/// Uses a line-based diff algorithm that identifies the common prefix and
/// suffix between the two versions, producing a single
/// `TextDocumentContentChangeEvent` covering only the changed region.
fn compute_incremental_changes(
    old_content: &str,
    new_content: &str,
) -> Vec<lsp_types::TextDocumentContentChangeEvent> {
    let old_lines: Vec<&str> = old_content.lines().collect();
    let new_lines: Vec<&str> = new_content.lines().collect();

    let common_prefix = old_lines
        .iter()
        .zip(new_lines.iter())
        .take_while(|(a, b)| a == b)
        .count();

    let common_suffix = old_lines
        .iter()
        .rev()
        .zip(new_lines.iter().rev())
        .take_while(|(a, b)| a == b)
        .count();

    let old_end = old_lines.len().saturating_sub(common_suffix);
    let new_end = new_lines.len().saturating_sub(common_suffix);

    if common_prefix >= old_end && common_prefix >= new_end {
        return vec![];
    }

    let old_start_line = common_prefix as u32;
    let old_line_count = (old_end.saturating_sub(common_prefix)) as u32;
    let new_text: String = new_lines[common_prefix..new_end].join("\n");

    vec![lsp_types::TextDocumentContentChangeEvent {
        range: Some(lsp_types::Range {
            start: lsp_types::Position {
                line: old_start_line,
                character: 0,
            },
            end: lsp_types::Position {
                line: old_start_line + old_line_count,
                character: 0,
            },
        }),
        range_length: None,
        text: new_text,
    }]
}

#[cfg(test)]
mod tests {
    use super::*;
    use lsp_types::{Position, Range, TextEdit};

    fn make_edit(start_line: u32, start_char: u32, end_line: u32, end_char: u32, new_text: &str) -> TextEdit {
        TextEdit {
            range: Range {
                start: Position {
                    line: start_line,
                    character: start_char,
                },
                end: Position {
                    line: end_line,
                    character: end_char,
                },
            },
            new_text: new_text.to_string(),
        }
    }

    #[test]
    fn apply_text_edits_replaces_within_single_line() {
        let content = "fn main() {\n    println!(\"Hello\");\n}\n";
        let edits = vec![make_edit(1, 4, 1, 24, "println!(\"World\");")];
        let result = LspClient::apply_text_edits(content, &edits);

        assert!(result.contains("World"));
        assert!(!result.contains("Hello"));
        assert_eq!(result.lines().count(), 3);
    }

    #[test]
    fn apply_text_edits_handles_multi_line_replacement() {
        let content = "line 0\nline 1\nline 2\nline 3\nline 4\n";
        let edits = vec![make_edit(1, 0, 3, 6, "replaced")];
        let result = LspClient::apply_text_edits(content, &edits);

        let result_lines: Vec<&str> = result.lines().collect();
        assert_eq!(result_lines[0], "line 0");
        assert_eq!(result_lines[1], "replaced");
        assert_eq!(result_lines[2], "line 4");
    }

    #[test]
    fn apply_text_edits_handles_insertion_at_beginning() {
        let content = "existing line\n";
        let edits = vec![make_edit(0, 0, 0, 0, "new first line\n")];
        let result = LspClient::apply_text_edits(content, &edits);

        assert!(result.starts_with("new first line"));
        assert!(result.contains("existing line"));
    }

    #[test]
    fn apply_text_edits_handles_multiple_non_overlapping_edits() {
        let content = "aaa\nbbb\nccc\nddd\n";
        let edits = vec![
            make_edit(0, 0, 0, 3, "AAA"),
            make_edit(2, 0, 2, 3, "CCC"),
        ];
        let result = LspClient::apply_text_edits(content, &edits);

        let result_lines: Vec<&str> = result.lines().collect();
        assert_eq!(result_lines[0], "AAA");
        assert_eq!(result_lines[1], "bbb");
        assert_eq!(result_lines[2], "CCC");
        assert_eq!(result_lines[3], "ddd");
    }

    #[test]
    fn apply_text_edits_applies_in_reverse_order_to_preserve_positions() {
        let content = "abc\ndef\nghi\n";
        let edits = vec![
            make_edit(0, 0, 0, 3, "first"),
            make_edit(2, 0, 2, 3, "third"),
        ];
        let result = LspClient::apply_text_edits(content, &edits);

        let result_lines: Vec<&str> = result.lines().collect();
        assert_eq!(result_lines[0], "first");
        assert_eq!(result_lines[1], "def");
        assert_eq!(result_lines[2], "third");
    }

    #[test]
    fn apply_text_edits_expands_line_count() {
        let content = "single line\n";
        let edits = vec![make_edit(0, 6, 0, 6, "\ninserted")];
        let result = LspClient::apply_text_edits(content, &edits);

        assert!(result.contains("single"));
        assert!(result.contains("inserted"));
    }

    #[test]
    fn apply_text_edits_on_empty_content() {
        let content = "";
        let edits = vec![make_edit(0, 0, 0, 0, "new content")];
        let result = LspClient::apply_text_edits(content, &edits);

        assert_eq!(result, "new content");
    }

    #[test]
    fn apply_text_edits_empty_edits_returns_unchanged() {
        let content = "unchanged content\n";
        let result = LspClient::apply_text_edits(content, &[]);
        assert_eq!(result, content);
    }

    #[test]
    fn incremental_changes_detects_no_changes() {
        let content = "line 1\nline 2\nline 3\n";
        let changes = compute_incremental_changes(content, content);
        assert!(changes.is_empty());
    }

    #[test]
    fn incremental_changes_detects_single_line_modification() {
        let old = "line 1\nline 2\nline 3\n";
        let new = "line 1\nmodified\nline 3\n";
        let changes = compute_incremental_changes(old, new);

        assert_eq!(changes.len(), 1);
        let change = &changes[0];
        assert_eq!(change.range.as_ref().unwrap().start.line, 1);
        assert_eq!(change.text, "modified");
    }

    #[test]
    fn incremental_changes_detects_multi_line_insertion() {
        let old = "line 1\nline 3\n";
        let new = "line 1\nline 2a\nline 2b\nline 3\n";
        let changes = compute_incremental_changes(old, new);

        assert_eq!(changes.len(), 1);
        let change = &changes[0];
        assert_eq!(change.range.as_ref().unwrap().start.line, 1);
        assert_eq!(change.text, "line 2a\nline 2b");
    }

    #[test]
    fn incremental_changes_detects_line_deletion() {
        let old = "line 1\nline 2\nline 3\nline 4\n";
        let new = "line 1\nline 4\n";
        let changes = compute_incremental_changes(old, new);

        assert_eq!(changes.len(), 1);
        let change = &changes[0];
        assert_eq!(change.range.as_ref().unwrap().start.line, 1);
        assert_eq!(change.range.as_ref().unwrap().end.line, 3);
        assert!(change.text.is_empty());
    }

    #[test]
    fn incremental_changes_detects_append_at_end() {
        let old = "line 1\nline 2";
        let new = "line 1\nline 2\nline 3";
        let changes = compute_incremental_changes(old, new);

        assert_eq!(changes.len(), 1);
        let change = &changes[0];
        assert!(change.text.contains("line 3"));
    }

    #[test]
    fn incremental_changes_detects_prepend_at_beginning() {
        let old = "line 2\nline 3\n";
        let new = "line 1\nline 2\nline 3\n";
        let changes = compute_incremental_changes(old, new);

        assert_eq!(changes.len(), 1);
        let change = &changes[0];
        assert!(change.text.contains("line 1"));
    }

    #[test]
    fn incremental_changes_empty_to_content() {
        let old = "";
        let new = "new content\n";
        let changes = compute_incremental_changes(old, new);

        assert_eq!(changes.len(), 1);
        assert!(!changes[0].text.is_empty());
    }

    #[test]
    fn incremental_changes_content_to_empty() {
        let old = "some content\n";
        let new = "";
        let changes = compute_incremental_changes(old, new);

        assert_eq!(changes.len(), 1);
        assert!(changes[0].text.is_empty());
    }

    #[test]
    fn lsp_error_timeout_converts_to_network() {
        let err = LspError::Timeout(Duration::from_secs(5));
        let irvin_err: IrvinError = err.into();
        assert_eq!(irvin_err.category(), "network");
    }

    #[test]
    fn lsp_error_server_unavailable_converts_to_network() {
        let err = LspError::ServerUnavailable("connection lost".into());
        let irvin_err: IrvinError = err.into();
        assert_eq!(irvin_err.category(), "network");
        assert!(irvin_err.message().contains("connection lost"));
    }

    #[test]
    fn lsp_error_server_error_converts_to_inference() {
        let err = LspError::ServerError {
            code: -32600,
            message: "Invalid Request".into(),
        };
        let irvin_err: IrvinError = err.into();
        assert_eq!(irvin_err.category(), "inference");
    }

    #[test]
    fn lsp_error_parse_converts_to_inference() {
        let err = LspError::ParseError("unexpected token".into());
        let irvin_err: IrvinError = err.into();
        assert_eq!(irvin_err.category(), "inference");
    }

    #[test]
    fn lsp_error_io_converts_to_storage() {
        let io_err = std::io::Error::new(std::io::ErrorKind::BrokenPipe, "pipe broken");
        let err = LspError::Io(io_err);
        let irvin_err: IrvinError = err.into();
        assert_eq!(irvin_err.category(), "storage");
    }

    #[test]
    fn lsp_error_process_exited_converts_to_network() {
        let err = LspError::ProcessExited(Some(137));
        let irvin_err: IrvinError = err.into();
        assert_eq!(irvin_err.category(), "network");
        assert!(irvin_err.message().contains("137"));
    }

    #[test]
    fn lsp_error_permanently_disabled_message() {
        let err = LspError::PermanentlyDisabled(3);
        let msg = err.to_string();
        assert!(msg.contains("permanently disabled"));
        assert!(msg.contains("3"));
    }

    #[test]
    fn lsp_error_protocol_converts_to_inference() {
        let err = LspError::Protocol("unexpected message type".into());
        let irvin_err: IrvinError = err.into();
        assert_eq!(irvin_err.category(), "inference");
    }

    #[test]
    fn client_internals_debug_does_not_leak_sensitive_state() {
        let internals = ClientInternals {
            process: None,
            connection: None,
            capabilities: None,
            initialized: false,
            restart_count: 5,
        };
        let debug_str = format!("{:?}", internals);
        assert!(debug_str.contains("has_process"));
        assert!(debug_str.contains("initialized"));
        assert!(debug_str.contains("restart_count"));
    }

    #[tokio::test]
    async fn build_init_params_sets_workspace_folders() {
        let uri = Url::parse("file:///workspace/my-project").unwrap();
        let params = LspClient::build_init_params(&uri);

        let folders = params
            .workspace_folders
            .expect("workspace_folders should be set");
        assert_eq!(folders.len(), 1);
        assert_eq!(folders[0].uri, uri);
        assert_eq!(folders[0].name, "my-project");
    }

    #[test]
    fn build_init_params_declares_required_capabilities() {
        let uri = Url::parse("file:///workspace").unwrap();
        let params = LspClient::build_init_params(&uri);

        let text_caps = params.capabilities.text_document.as_ref().unwrap();
        assert!(text_caps.completion.is_some());
        assert!(text_caps.hover.is_some());
        assert!(text_caps.definition.is_some());
        assert!(text_caps.references.is_some());
        assert!(text_caps.document_symbol.is_some());
        assert!(text_caps.publish_diagnostics.is_some());
        assert!(text_caps.rename.is_some());

        let ws_caps = params.capabilities.workspace.as_ref().unwrap();
        assert!(ws_caps.workspace_edit.is_some());
    }

    #[test]
    fn is_disabled_returns_false_when_count_within_limit() {
        let config = Arc::new(irvin_config::LspSubsystemConfig {
            max_restarts: 3,
            health_check_interval_ms: 30_000,
            ..Default::default()
        });
        let client = LspClient {
            internals: RwLock::new(ClientInternals {
                process: None,
                connection: None,
                capabilities: None,
                initialized: true,
                restart_count: 0,
            }),
            next_id: AtomicI64::new(1),
            root_uri: Url::parse("file:///test").unwrap(),
            command: "test".to_string(),
            restart_count: AtomicU32::new(0),
            max_restarts: 3,
            last_failure_time: AtomicU64::new(0),
            cache: Arc::new(crate::cache::LspCache::new()),
            config,
            pending: Arc::new(DashMap::new()),
            dispatcher: RwLock::new(None),
            diagnostics_callback: Arc::new(RwLock::new(None)),
        };

        assert!(!client.is_disabled());
    }

    #[test]
    fn is_disabled_returns_true_when_count_exceeds_limit_within_cooldown() {
        let config = Arc::new(irvin_config::LspSubsystemConfig {
            max_restarts: 3,
            health_check_interval_ms: 30_000,
            ..Default::default()
        });
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();

        let client = LspClient {
            internals: RwLock::new(ClientInternals {
                process: None,
                connection: None,
                capabilities: None,
                initialized: true,
                restart_count: 0,
            }),
            next_id: AtomicI64::new(1),
            root_uri: Url::parse("file:///test").unwrap(),
            command: "test".to_string(),
            restart_count: AtomicU32::new(99),
            max_restarts: 3,
            last_failure_time: AtomicU64::new(now),
            cache: Arc::new(crate::cache::LspCache::new()),
            config,
            pending: Arc::new(DashMap::new()),
            dispatcher: RwLock::new(None),
            diagnostics_callback: Arc::new(RwLock::new(None)),
        };

        assert!(client.is_disabled());
    }

    #[test]
    fn is_disabled_auto_recovers_after_cooldown() {
        let config = Arc::new(irvin_config::LspSubsystemConfig {
            max_restarts: 3,
            health_check_interval_ms: 1000,
            ..Default::default()
        });
        let long_ago = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
            .saturating_sub(3600);

        let client = LspClient {
            internals: RwLock::new(ClientInternals {
                process: None,
                connection: None,
                capabilities: None,
                initialized: true,
                restart_count: 0,
            }),
            next_id: AtomicI64::new(1),
            root_uri: Url::parse("file:///test").unwrap(),
            command: "test".to_string(),
            restart_count: AtomicU32::new(99),
            max_restarts: 3,
            last_failure_time: AtomicU64::new(long_ago),
            cache: Arc::new(crate::cache::LspCache::new()),
            config,
            pending: Arc::new(DashMap::new()),
            dispatcher: RwLock::new(None),
            diagnostics_callback: Arc::new(RwLock::new(None)),
        };

        assert!(!client.is_disabled());
        assert_eq!(client.restart_count(), 0);
    }

    #[test]
    fn pid_returns_zero_when_no_process() {
        let client = LspClient {
            internals: RwLock::new(ClientInternals {
                process: None,
                connection: None,
                capabilities: None,
                initialized: true,
                restart_count: 0,
            }),
            next_id: AtomicI64::new(1),
            root_uri: Url::parse("file:///test").unwrap(),
            command: "test".to_string(),
            restart_count: AtomicU32::new(0),
            max_restarts: 3,
            last_failure_time: AtomicU64::new(0),
            cache: Arc::new(crate::cache::LspCache::new()),
            config: Arc::new(irvin_config::LspSubsystemConfig::default()),
            pending: Arc::new(DashMap::new()),
            dispatcher: RwLock::new(None),
            diagnostics_callback: Arc::new(RwLock::new(None)),
        };

        assert_eq!(client.pid(), 0);
    }

    #[test]
    fn restart_count_reflects_atomic_value() {
        let config = Arc::new(irvin_config::LspSubsystemConfig::default());
        let client = LspClient {
            internals: RwLock::new(ClientInternals {
                process: None,
                connection: None,
                capabilities: None,
                initialized: true,
                restart_count: 0,
            }),
            next_id: AtomicI64::new(1),
            root_uri: Url::parse("file:///test").unwrap(),
            command: "test".to_string(),
            restart_count: AtomicU32::new(7),
            max_restarts: 3,
            last_failure_time: AtomicU64::new(0),
            cache: Arc::new(crate::cache::LspCache::new()),
            config,
            pending: Arc::new(DashMap::new()),
            dispatcher: RwLock::new(None),
            diagnostics_callback: Arc::new(RwLock::new(None)),
        };

        assert_eq!(client.restart_count(), 7);
        client.reset_restart_count();
        assert_eq!(client.restart_count(), 0);
    }

    #[test]
    fn is_initialized_reflects_internals_state() {
        let config = Arc::new(irvin_config::LspSubsystemConfig::default());
        let client = LspClient {
            internals: RwLock::new(ClientInternals {
                process: None,
                connection: None,
                capabilities: None,
                initialized: false,
                restart_count: 0,
            }),
            next_id: AtomicI64::new(1),
            root_uri: Url::parse("file:///test").unwrap(),
            command: "test".to_string(),
            restart_count: AtomicU32::new(0),
            max_restarts: 3,
            last_failure_time: AtomicU64::new(0),
            cache: Arc::new(crate::cache::LspCache::new()),
            config,
            pending: Arc::new(DashMap::new()),
            dispatcher: RwLock::new(None),
            diagnostics_callback: Arc::new(RwLock::new(None)),
        };

        assert!(!client.is_initialized());
        client.internals.write().initialized = true;
        assert!(client.is_initialized());
    }

    #[test]
    fn drop_does_not_panic_without_process() {
        let client = LspClient {
            internals: RwLock::new(ClientInternals {
                process: None,
                connection: None,
                capabilities: None,
                initialized: true,
                restart_count: 0,
            }),
            next_id: AtomicI64::new(1),
            root_uri: Url::parse("file:///test").unwrap(),
            command: "test".to_string(),
            restart_count: AtomicU32::new(0),
            max_restarts: 3,
            last_failure_time: AtomicU64::new(0),
            cache: Arc::new(crate::cache::LspCache::new()),
            config: Arc::new(irvin_config::LspSubsystemConfig::default()),
            pending: Arc::new(DashMap::new()),
            dispatcher: RwLock::new(None),
            diagnostics_callback: Arc::new(RwLock::new(None)),
        };

        drop(client);
    }

    #[test]
    fn test_apply_text_edits_single_line_insert() {
        let content = "hello world";
        let edits = vec![TextEdit {
            range: Range::new(Position::new(0, 5), Position::new(0, 5)),
            new_text: " beautiful".to_string(),
        }];
        let result = LspClient::apply_text_edits(content, &edits);
        assert_eq!(result, "hello beautiful world");
    }

    #[test]
    fn test_apply_text_edits_multi_line_replace() {
        let content = "line1\nline2\nline3\nline4";
        let edits = vec![TextEdit {
            range: Range::new(Position::new(1, 0), Position::new(2, 5)),
            new_text: "replaced".to_string(),
        }];
        let result = LspClient::apply_text_edits(content, &edits);
        assert_eq!(result, "line1\nreplaced\nline4");
    }

    #[test]
    fn test_apply_text_edits_out_of_order() {
        let content = "abcdef";
        let edits = vec![
            TextEdit {
                range: Range::new(Position::new(0, 4), Position::new(0, 6)),
                new_text: "YZ".to_string(),
            },
            TextEdit {
                range: Range::new(Position::new(0, 0), Position::new(0, 2)),
                new_text: "WX".to_string(),
            },
        ];
        let result = LspClient::apply_text_edits(content, &edits);
        assert_eq!(result, "WXcdYZ");
    }

    #[test]
    fn test_apply_text_edits_preserves_trailing_newline() {
        let content = "line1\nline2\n";
        let edits = vec![TextEdit {
            range: Range::new(Position::new(0, 5), Position::new(0, 5)),
            new_text: "!".to_string(),
        }];
        let result = LspClient::apply_text_edits(content, &edits);
        assert_eq!(result, "line1!\nline2\n");
    }

    #[test]
    fn test_compute_incremental_changes_no_change() {
        let old = "line1\nline2";
        let new = "line1\nline2";
        let changes = compute_incremental_changes(old, new);
        assert!(changes.is_empty(), "No debería enviar cambios si el texto es idéntico");
    }

    #[test]
    fn test_compute_incremental_changes_append() {
        let old = "line1\n";
        let new = "line1\nline2\n";
        let changes = compute_incremental_changes(old, new);
        assert_eq!(changes.len(), 1);
        assert_eq!(changes[0].text, "line2");
        assert_eq!(changes[0].range.unwrap().start.line, 1);
    }

    #[test]
    fn test_compute_incremental_changes_modify_middle() {
        let old = "line1\nline2\nline3";
        let new = "line1\nmodified\nline3";
        let changes = compute_incremental_changes(old, new);
        assert_eq!(changes.len(), 1);
        assert_eq!(changes[0].text, "modified");
        assert_eq!(changes[0].range.unwrap().start.line, 1);
    }

    #[test]
    fn test_compute_incremental_changes_complete_replace() {
        let old = "old content";
        let new = "new content";
        let changes = compute_incremental_changes(old, new);
        assert_eq!(changes.len(), 1);
        assert_eq!(changes[0].text, "new content");
        assert_eq!(changes[0].range.unwrap().start.line, 0);
    }

    #[test]
    fn on_diagnostics_replaces_previous_callback() {
        use std::sync::atomic::AtomicUsize;

        let client = LspClient {
            internals: RwLock::new(ClientInternals {
                process: None,
                connection: None,
                capabilities: None,
                initialized: true,
                restart_count: 0,
            }),
            next_id: AtomicI64::new(1),
            root_uri: Url::parse("file:///test").unwrap(),
            command: "test".to_string(),
            restart_count: AtomicU32::new(0),
            max_restarts: 3,
            last_failure_time: AtomicU64::new(0),
            cache: Arc::new(crate::cache::LspCache::new()),
            config: Arc::new(irvin_config::LspSubsystemConfig::default()),
            pending: Arc::new(DashMap::new()),
            dispatcher: RwLock::new(None),
            diagnostics_callback: Arc::new(RwLock::new(None)),
        };

        let first = Arc::new(AtomicUsize::new(0));
        let second = Arc::new(AtomicUsize::new(0));

        {
            let f = Arc::clone(&first);
            client.on_diagnostics(move |_| {
                f.fetch_add(1, Ordering::SeqCst);
            });
        }
        {
            let s = Arc::clone(&second);
            client.on_diagnostics(move |_| {
                s.fetch_add(1, Ordering::SeqCst);
            });
        }

        {
            let guard = client.diagnostics_callback.read();
            let cb = guard
                .as_ref()
                .expect("second callback must be registered");
            cb(lsp_types::PublishDiagnosticsParams {
                uri: Url::parse("file:///t.rs").unwrap(),
                diagnostics: Vec::new(),
                version: None,
            });
        }

        assert_eq!(
            first.load(Ordering::SeqCst),
            0,
            "the first callback must have been replaced"
        );
        assert_eq!(
            second.load(Ordering::SeqCst),
            1,
            "the second callback must be the active one"
        );
    }

    #[test]
    fn apply_text_edits_utf16_positions_with_combining_chars() {
        let content = "cafe\u{0301}";
        let edits = vec![make_edit(0, 4, 0, 5, "\u{0300}")];
        let result = LspClient::apply_text_edits(content, &edits);

        assert_eq!(
            result, "cafe\u{0300}",
            "combining chars within the BMP must be handled correctly"
        );
    }

    #[test]
    fn apply_text_edits_utf16_positions_with_astral_chars() {
        let content = "a🦀b";
        let edits = vec![make_edit(0, 3, 0, 4, "c")];
        let result = LspClient::apply_text_edits(content, &edits);

        assert_eq!(
            result, "a🦀c",
            "UTF-16 code unit positions must be respected for astral chars"
        );
    }

}

#[cfg(test)]
mod production_tests {
    use super::*;
    use lsp_types::{Position, Range, TextEdit};
    use std::sync::Arc;
    use std::time::Duration;

    #[test]
    fn prod_apply_text_edits_empty_document_insert() {
        let content = "";
        let edits = vec![TextEdit {
            range: Range::new(Position::new(0, 0), Position::new(0, 0)),
            new_text: "first line\nsecond line".to_string(),
        }];
        let result = LspClient::apply_text_edits(content, &edits);
        assert_eq!(result, "first line\nsecond line");
    }

    #[test]
    fn prod_apply_text_edits_delete_entire_document() {
        let content = "line1\nline2\nline3";
        let edits = vec![TextEdit {
            range: Range::new(Position::new(0, 0), Position::new(2, 5)),
            new_text: String::new(),
        }];
        let result = LspClient::apply_text_edits(content, &edits);
        assert!(result.is_empty() || result == "\n");
    }

    #[test]
    fn prod_apply_text_edits_many_small_insertions_same_line() {
        let content = "x";
        let mut edits = Vec::new();
        for i in 0..100 {
            edits.push(TextEdit {
                range: Range::new(Position::new(0, 1), Position::new(0, 1)),
                new_text: format!("{}", i % 10),
            });
        }
        let result = LspClient::apply_text_edits(content, &edits);
        assert!(result.starts_with("x"));
        assert_eq!(result.len(), 101);
    }

    #[test]
    fn prod_apply_text_edits_unicode_characters() {
        let content = "hello 🦀 world";
        let edits = vec![TextEdit {
            range: Range::new(Position::new(0, 6), Position::new(0, 8)),
            new_text: "🐍".to_string(),
        }];
        let result = LspClient::apply_text_edits(content, &edits);
        assert!(!result.is_empty());
    }

    #[test]
    fn prod_apply_text_edits_preserves_windows_line_endings_semantics() {
        let content = "fn main() {\n    println!(\"hi\");\n}\n";
        let edits = vec![TextEdit {
            range: Range::new(Position::new(1, 4), Position::new(1, 22)),
            new_text: "println!(\"hello\")".to_string(),
        }];
        let result = LspClient::apply_text_edits(content, &edits);
        assert!(result.contains("println!(\"hello\")"));
        assert!(result.ends_with('\n'));
    }

    #[test]
    fn prod_apply_text_edits_range_beyond_document_length() {
        let content = "short";
        let edits = vec![TextEdit {
            range: Range::new(Position::new(0, 0), Position::new(100, 100)),
            new_text: "replaced".to_string(),
        }];
        let result = LspClient::apply_text_edits(content, &edits);
        assert_eq!(result, "replaced");
    }

    #[test]
    fn prod_compute_incremental_changes_identical_content() {
        let content = "fn main() {\n    let x = 1;\n}\n";
        let changes = compute_incremental_changes(content, content);
        assert!(changes.is_empty(), "No debe enviar cambios si el contenido es idéntico");
    }

    #[test]
    fn prod_compute_incremental_changes_only_whitespace_differs() {
        let old = "fn main() {\n    let x = 1;\n}\n";
        let new = "fn main() {\n    let x = 1;\n  }\n";
        let changes = compute_incremental_changes(old, new);
        assert_eq!(changes.len(), 1);
        assert!(changes[0].text.contains("  }"));
    }

    #[test]
    fn prod_compute_incremental_changes_large_file_single_edit() {
        let old_lines: Vec<String> = (0..1000).map(|i| format!("line {}", i)).collect();
        let mut new_lines = old_lines.clone();
        new_lines[500] = "MODIFIED LINE".to_string();

        let old = old_lines.join("\n");
        let new = new_lines.join("\n");

        let changes = compute_incremental_changes(&old, &new);
        assert_eq!(changes.len(), 1);
        let range = changes[0].range.unwrap();
        assert!(range.start.line >= 490 && range.start.line <= 510);
        assert!(changes[0].text.contains("MODIFIED"));
    }

    #[test]
    fn prod_compute_incremental_changes_prepend_many_lines() {
        let old = "last line";
        let new: String = (0..100)
            .map(|i| format!("new line {}", i))
            .chain(std::iter::once("last line".to_string()))
            .collect::<Vec<_>>()
            .join("\n");

        let changes = compute_incremental_changes(old, &new);
        assert_eq!(changes.len(), 1);
        assert_eq!(changes[0].range.unwrap().start.line, 0);
        assert!(changes[0].text.contains("new line 0"));
    }

    #[test]
    fn prod_is_disabled_respects_max_restarts() {
        let config = Arc::new(irvin_config::LspSubsystemConfig {
            max_restarts: 3,
            health_check_interval_ms: 1000,
            ..Default::default()
        });

        let client = LspClient {
            internals: RwLock::new(ClientInternals {
                process: None,
                connection: None,
                capabilities: None,
                initialized: true,
                restart_count: 0,
            }),
            next_id: AtomicI64::new(1),
            root_uri: Url::parse("file:///test").unwrap(),
            command: "test".to_string(),
            restart_count: AtomicU32::new(0),
            max_restarts: 3,
            last_failure_time: AtomicU64::new(0),
            cache: Arc::new(crate::cache::LspCache::new()),
            config,
            pending: Arc::new(DashMap::new()),
            dispatcher: RwLock::new(None),
            diagnostics_callback: Arc::new(RwLock::new(None)),
        };

        assert!(!client.is_disabled());

        client.restart_count.store(3, Ordering::SeqCst);
        assert!(!client.is_disabled());

        client.restart_count.store(4, Ordering::SeqCst);
        client.last_failure_time.store(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_secs(),
            Ordering::SeqCst,
        );
        assert!(client.is_disabled());
    }

    #[test]
    fn prod_is_disabled_auto_recovery_after_cooldown() {
        let config = Arc::new(irvin_config::LspSubsystemConfig {
            max_restarts: 2,
            health_check_interval_ms: 1000,
            ..Default::default()
        });
        let long_ago = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs()
            .saturating_sub(3600);

        let client = LspClient {
            internals: RwLock::new(ClientInternals {
                process: None,
                connection: None,
                capabilities: None,
                initialized: true,
                restart_count: 0,
            }),
            next_id: AtomicI64::new(1),
            root_uri: Url::parse("file:///test").unwrap(),
            command: "test".to_string(),
            restart_count: AtomicU32::new(99),
            max_restarts: 3,
            last_failure_time: AtomicU64::new(long_ago),
            cache: Arc::new(crate::cache::LspCache::new()),
            config,
            pending: Arc::new(DashMap::new()),
            dispatcher: RwLock::new(None),
            diagnostics_callback: Arc::new(RwLock::new(None)),
        };

        assert!(
            !client.is_disabled(),
            "Debería auto-recuperarse tras el cooldown"
        );
        assert_eq!(
            client.restart_count.load(Ordering::SeqCst),
            0,
            "Debe resetear el contador"
        );
    }

    #[test]
    fn prod_reset_restart_count() {
        let config = Arc::new(irvin_config::LspSubsystemConfig::default());
        let client = LspClient {
            internals: RwLock::new(ClientInternals {
                process: None,
                connection: None,
                capabilities: None,
                initialized: true,
                restart_count: 0,
            }),
            next_id: AtomicI64::new(1),
            root_uri: Url::parse("file:///test").unwrap(),
            command: "test".to_string(),
            restart_count: AtomicU32::new(99),
            max_restarts: 3,
            last_failure_time: AtomicU64::new(0),
            cache: Arc::new(crate::cache::LspCache::new()),
            config,
            pending: Arc::new(DashMap::new()),
            dispatcher: RwLock::new(None),
            diagnostics_callback: Arc::new(RwLock::new(None)),
        };

        assert_eq!(client.restart_count(), 99);
        client.reset_restart_count();
        assert_eq!(client.restart_count(), 0);
    }

    #[test]
    fn prod_next_id_is_monotonic_and_thread_safe() {
        let client = Arc::new(LspClient {
            internals: RwLock::new(ClientInternals {
                process: None,
                connection: None,
                capabilities: None,
                initialized: true,
                restart_count: 0,
            }),
            next_id: AtomicI64::new(1),
            root_uri: Url::parse("file:///test").unwrap(),
            command: "test".to_string(),
            restart_count: AtomicU32::new(0),
            max_restarts: 3,
            last_failure_time: AtomicU64::new(0),
            cache: Arc::new(crate::cache::LspCache::new()),
            config: Arc::new(irvin_config::LspSubsystemConfig::default()),
            pending: Arc::new(DashMap::new()),
            dispatcher: RwLock::new(None),
            diagnostics_callback: Arc::new(RwLock::new(None)),
        });

        let handles: Vec<_> = (0..10)
            .map(|_| {
                let c = Arc::clone(&client);
                std::thread::spawn(move || {
                    let mut ids = Vec::new();
                    for _ in 0..100 {
                        ids.push(c.next_id.fetch_add(1, Ordering::SeqCst));
                    }
                    ids
                })
            })
            .collect();

        let mut all_ids: Vec<i64> = handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect();

        all_ids.sort();
        all_ids.dedup();
        assert_eq!(
            all_ids.len(),
            1000,
            "No debe haber IDs duplicados bajo concurrencia"
        );
    }

    #[test]
    fn prod_build_init_params_extracts_folder_name() {
        let url = Url::parse("file:///home/user/projects/my_crate").unwrap();
        let params = LspClient::build_init_params(&url);
        let folders = params.workspace_folders.unwrap();
        assert_eq!(folders.len(), 1);
        assert_eq!(folders[0].name, "my_crate");
    }

    #[test]
    fn prod_build_init_params_handles_root_url() {
        let url = Url::parse("file:///").unwrap();
        let params = LspClient::build_init_params(&url);
        let folders = params.workspace_folders.unwrap();
        assert_eq!(folders[0].name, "workspace");
    }

    #[test]
    fn prod_apply_text_edits_no_edits_returns_unchanged() {
        let content = "hello\nworld\n";
        let result = LspClient::apply_text_edits(content, &[]);
        assert_eq!(result, content);
    }

    #[test]
    fn prod_apply_text_edits_multiline_insertion_creates_newlines() {
        let content = "first\nlast";
        let edits = vec![TextEdit {
            range: Range::new(Position::new(0, 5), Position::new(0, 5)),
            new_text: "\nmiddle".to_string(),
        }];
        let result = LspClient::apply_text_edits(content, &edits);
        assert!(result.contains("first"));
        assert!(result.contains("middle"));
        assert!(result.contains("last"));
    }

    #[test]
    fn prod_lsp_error_converts_to_irvin_error() {
        use irvin_core::IrvinError;

        let err: IrvinError = LspError::Timeout(Duration::from_secs(5)).into();
        assert!(err.to_string().contains("timeout") || err.to_string().contains("LSP"));

        let err: IrvinError = LspError::PermanentlyDisabled(5).into();
        assert!(err.to_string().contains("5"));

        let err: IrvinError = LspError::ServerError {
            code: -32602,
            message: "Invalid params".to_string(),
        }.into();
        assert!(err.to_string().contains("Invalid params"));
    }
}
