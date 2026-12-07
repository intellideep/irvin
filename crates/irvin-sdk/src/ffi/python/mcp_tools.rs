//! Model Context Protocol server tools for Python FFI.
//!
//! Exposes the Irvin MCP server to Python clients, enabling external AI
//! assistants and agents to interact with the workspace through a
//! standardized JSON-RPC 2.0 interface. The server exposes memory, engram,
//! guardian, and historian operations based on which subsystems are
//! available in the underlying engine.

use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3_async_runtimes::tokio::future_into_py;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use irvin_engine::IrvinEngine;

use crate::ffi::python::exceptions::IrvinBaseError;

/// Python wrapper around the Irvin MCP server.
///
/// The MCP server exposes a curated subset of the engine's subsystems to
/// external clients over JSON-RPC 2.0. Available tools are determined at
/// construction time from the engine's active subsystems: memory indexing
/// and search, engram storage and recall, guardian validation and rule
/// management, and historian queries.
#[gen_stub_pyclass]
#[pyclass]
pub struct McpServerPy {
    server: Arc<irvin_mcp::McpServer>,
    subsystems: McpSubsystems,
}

/// Tracks which engine subsystems were wired into the MCP server at
/// construction time so that `__repr__` and introspection methods can
/// report availability without touching the server state.
#[derive(Debug, Clone, Copy)]
struct McpSubsystems {
    memory: bool,
    engram: bool,
    guardian: bool,
    historian: bool,
    workspace: bool,
}

impl McpSubsystems {
    fn active_count(&self) -> usize {
        [
            self.memory,
            self.engram,
            self.guardian,
            self.historian,
        ]
        .iter()
        .filter(|&&v| v)
        .count()
    }
}

impl std::fmt::Debug for McpServerPy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpServerPy")
            .field("tool_count", &self.tool_count())
            .field("subsystems", &self.subsystems)
            .finish()
    }
}

impl McpServerPy {
    /// Build an MCP server wired to every available subsystem on the engine.
    ///
    /// Subsystems that are not initialized on the engine are silently
    /// omitted from the resulting server catalog.
    pub fn from_engine(engine: Arc<IrvinEngine>) -> PyResult<Self> {
        let (ctx, subsystems) = Self::build_context(&engine);
        let tools = irvin_mcp::McpTools::from_context(ctx);
        Ok(Self {
            server: Arc::new(irvin_mcp::McpServer::new(tools)),
            subsystems,
        })
    }

    /// Build the MCP tools context by probing every optional subsystem
    /// on the engine.
    fn build_context(engine: &Arc<IrvinEngine>) -> (irvin_mcp::McpToolsContext, McpSubsystems) {
        let workspace_path = engine.workspace_path().to_path_buf();
        let workspace_available = workspace_path.exists();

        let mut ctx = irvin_mcp::McpToolsContext {
            workspace_path: Some(workspace_path),
            ..Default::default()
        };

        let memory_available = engine.memory_ref().is_some();
        if let Some(indexer) = engine.memory_ref() {
            ctx.memory = Some(irvin_mcp::MemoryHandle::new(Arc::clone(indexer)));
        }

        let embedder = engine
            .inference()
            .and_then(|inference| inference.embedder().ok().cloned());

        let engram_available = engine
            .engram_ref()
            .flatten()
            .is_some();
        if let Some(Some(store)) = engine.engram_ref() {
            let mut handle = irvin_mcp::EngramHandle::new(Arc::clone(store));
            if let Some(emb) = embedder {
                handle = handle.with_embedder(emb);
            }
            ctx.engram = Some(handle);
        }

        let guardian_available = engine.guardian().is_ok();
        if let Ok(guardian) = engine.guardian() {
            ctx.guardian = Some(irvin_mcp::GuardianHandle::new(guardian));
        }

        let historian_available = engine.historian().is_some();
        if let Some(historian) = engine.historian() {
            ctx.historian = Some(irvin_mcp::HistorianHandle::new(historian));
        }

        let subsystems = McpSubsystems {
            memory: memory_available,
            engram: engram_available,
            guardian: guardian_available,
            historian: historian_available,
            workspace: workspace_available,
        };

        (ctx, subsystems)
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl McpServerPy {
    /// Perform the MCP `initialize` handshake.
    ///
    /// Returns a JSON string containing the server capabilities, protocol
    /// version, and server info as defined by the MCP specification. Clients
    /// must call this before any other method.
    ///
    /// Returns:
    ///     A JSON string with keys "protocolVersion", "serverInfo", and
    ///     "capabilities".
    ///
    /// Raises:
    ///     IrvinBaseError: If the initialization handshake fails.
    fn initialize<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let server = Arc::clone(&self.server);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let value = server
                    .initialize()
                    .await
                    .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;
                serde_json::to_string(&value)
                    .map_err(|e| IrvinBaseError::new_err(e.to_string()))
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

    /// List every tool exposed by this MCP server.
    ///
    /// The returned catalog reflects only the subsystems that were active
    /// when the server was constructed. Tools belonging to disabled
    /// subsystems are omitted.
    ///
    /// Returns:
    ///     A JSON string containing a "tools" array. Each entry has "name",
    ///     "description", and "inputSchema" fields following JSON Schema
    ///     Draft 7.
    ///
    /// Raises:
    ///     IrvinBaseError: If catalog generation fails.
    fn list_tools<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let server = Arc::clone(&self.server);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let value = server
                    .list_tools()
                    .await
                    .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;
                serde_json::to_string(&value)
                    .map_err(|e| IrvinBaseError::new_err(e.to_string()))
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

    /// Invoke a single MCP tool by name with JSON-encoded arguments.
    ///
    /// The params string must be a JSON object containing "name" (the tool
    /// identifier) and "arguments" (the tool-specific payload). The return
    /// value is the raw tool output serialized as JSON, suitable for
    /// forwarding to an MCP client.
    ///
    /// Args:
    ///     params_json: Optional JSON string with the tool invocation
    ///         payload. When omitted or empty, the call is dispatched with
    ///         no parameters.
    ///
    /// Returns:
    ///     A JSON string containing the tool result.
    ///
    /// Raises:
    ///     IrvinBaseError: If the JSON payload is invalid, the tool name
    ///         is unknown, or the underlying subsystem call fails.
    fn call_tool<'py>(
        &self,
        py: Python<'py>,
        params_json: Option<String>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let server = Arc::clone(&self.server);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let params = match params_json {
                    Some(ref s) if !s.is_empty() => {
                        Some(serde_json::from_str(s).map_err(|e| {
                            IrvinBaseError::new_err(format!(
                                "Invalid JSON params: {}",
                                e
                            ))
                        })?)
                    }
                    _ => None,
                };

                let value = server
                    .call_tool(params)
                    .await
                    .map_err(|e| IrvinBaseError::new_err(e.to_string()))?;
                serde_json::to_string(&value)
                    .map_err(|e| IrvinBaseError::new_err(e.to_string()))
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

    /// Return the number of tools currently exposed by this server.
    ///
    /// This is a synchronous operation that inspects the cached catalog
    /// without triggering any I/O.
    ///
    /// Returns:
    ///     The total number of registered MCP tools.
    fn tool_count(&self) -> usize {
        self.server
            .tools()
            .catalog()
            .as_array()
            .map(|a| a.len())
            .unwrap_or(0)
    }

    /// Check whether the memory subsystem is wired into this server.
    fn has_memory(&self) -> bool {
        self.subsystems.memory
    }

    /// Check whether the engram subsystem is wired into this server.
    fn has_engram(&self) -> bool {
        self.subsystems.engram
    }

    /// Check whether the guardian subsystem is wired into this server.
    fn has_guardian(&self) -> bool {
        self.subsystems.guardian
    }

    /// Check whether the historian subsystem is wired into this server.
    fn has_historian(&self) -> bool {
        self.subsystems.historian
    }

    /// Check whether a workspace path was configured for this server.
    fn has_workspace(&self) -> bool {
        self.subsystems.workspace
    }

    fn __repr__(&self) -> String {
        let tool_count = self.tool_count();
        let active = self.subsystems.active_count();
        format!(
            "McpServerPy(tools={}, subsystems={}/4)",
            tool_count, active
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn create_test_engine(workspace_path: &std::path::Path) -> Arc<IrvinEngine> {
        let config =
            irvin_engine::EngineConfig::builder(workspace_path).build_unchecked();
        let runtime = irvin_config::RuntimeConfig::default();
        irvin_engine::IrvinEngine::new(config, runtime).unwrap()
    }

    #[test]
    fn test_mcp_server_from_engine_succeeds() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let result = McpServerPy::from_engine(engine);
        assert!(result.is_ok());
    }

    #[test]
    fn test_mcp_server_debug_impl() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let server = McpServerPy::from_engine(engine).unwrap();
        let debug_str = format!("{:?}", server);
        assert!(debug_str.contains("McpServerPy"));
        assert!(debug_str.contains("tool_count"));
        assert!(debug_str.contains("subsystems"));
    }

    #[test]
    fn test_tool_count_is_consistent_with_catalog() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let server = McpServerPy::from_engine(engine).unwrap();

        let tool_count = server.tool_count();
        let catalog_len = server
            .server
            .tools()
            .catalog()
            .as_array()
            .map(|a| a.len())
            .unwrap_or(0);

        assert_eq!(tool_count, catalog_len);
    }

    #[test]
    fn test_subsystem_flags_match_engine_state() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let server = McpServerPy::from_engine(engine.clone()).unwrap();

        assert_eq!(
            server.has_memory(),
            engine.memory_ref().is_some()
        );
        assert_eq!(
            server.has_guardian(),
            engine.guardian().is_ok()
        );
        assert_eq!(
            server.has_historian(),
            engine.historian().is_some()
        );
        assert!(server.has_workspace());
    }

    #[test]
    fn test_engram_flag_reflects_store_availability() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let server = McpServerPy::from_engine(engine.clone()).unwrap();

        let engram_expected = engine
            .engram_ref()
            .flatten()
            .is_some();
        assert_eq!(server.has_engram(), engram_expected);
    }

    #[test]
    fn test_active_subsystem_count_bounds() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let server = McpServerPy::from_engine(engine).unwrap();

        let active = server.subsystems.active_count();
        assert!(active <= 4);
    }

    #[test]
    fn test_repr_contains_tool_and_subsystem_counts() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let server = McpServerPy::from_engine(engine).unwrap();
        let repr = server.__repr__();

        assert!(repr.starts_with("McpServerPy("));
        assert!(repr.contains("tools="));
        assert!(repr.contains("subsystems="));
        assert!(repr.ends_with(')'));
    }

    #[test]
    fn test_repr_format_is_parseable() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let server = McpServerPy::from_engine(engine).unwrap();
        let repr = server.__repr__();

        let inner = repr
            .strip_prefix("McpServerPy(")
            .and_then(|s| s.strip_suffix(')'))
            .expect("repr must follow McpServerPy(k=v, k=v) format");

        let mut parts = inner.split(", ");
        let tools_part = parts.next().expect("missing tools part");
        let subsystems_part = parts.next().expect("missing subsystems part");

        assert!(tools_part.starts_with("tools="));
        assert!(subsystems_part.starts_with("subsystems="));
        assert!(subsystems_part.contains("/4"));
    }
    #[test]
    fn test_build_context_tracks_every_subsystem() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let (ctx, subsystems) = McpServerPy::build_context(&engine);

        assert!(ctx.workspace_path.is_some());
        assert_eq!(subsystems.workspace, true);
        assert_eq!(
            subsystems.memory,
            ctx.memory.is_some()
        );
        assert_eq!(
            subsystems.engram,
            ctx.engram.is_some()
        );
        assert_eq!(
            subsystems.guardian,
            ctx.guardian.is_some()
        );
        assert_eq!(
            subsystems.historian,
            ctx.historian.is_some()
        );
    }

    #[test]
    fn test_subsystems_active_count_zero_when_all_missing() {
        let subs = McpSubsystems {
            memory: false,
            engram: false,
            guardian: false,
            historian: false,
            workspace: false,
        };
        assert_eq!(subs.active_count(), 0);
    }

    #[test]
    fn test_subsystems_active_count_full() {
        let subs = McpSubsystems {
            memory: true,
            engram: true,
            guardian: true,
            historian: true,
            workspace: true,
        };
        assert_eq!(subs.active_count(), 4);
    }

    #[test]
    fn test_subsystems_active_count_partial() {
        let subs = McpSubsystems {
            memory: true,
            engram: false,
            guardian: true,
            historian: false,
            workspace: true,
        };
        assert_eq!(subs.active_count(), 2);
    }

    #[test]
    fn test_workspace_flag_ignores_missing_path() {
        let temp_dir = TempDir::new().unwrap();
        let workspace = temp_dir.path();
        std::fs::create_dir_all(workspace).unwrap();

        let engine = create_test_engine(workspace);
        let (_ctx, subsystems) = McpServerPy::build_context(&engine);

        assert!(subsystems.workspace);
    }
}
