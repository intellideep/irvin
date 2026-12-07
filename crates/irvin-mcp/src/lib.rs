//! Model Context Protocol server for the Irvin engine.
//!
//! This crate exposes four Irvin subsystems to any MCP-compatible client by
//! translating JSON-RPC method calls into typed dispatches against the
//! underlying components. The four subsystems are memory, engram, guardian
//! and historian.
//!
//! The server is transport-agnostic. It consumes already-parsed JSON values
//! and produces JSON responses, leaving framing and I/O concerns to the
//! embedding application. A stdio transport is provided because that is what
//! the MCP specification mandates for local servers, but nothing in the
//! server itself depends on it.
//!
//! # Architecture
//!
//! The public surface has three layers.
//!
//! [`McpServer`] is the JSON-RPC front-end. It implements the four methods
//! required by the MCP specification: `initialize`, `ping`, `tools/list` and
//! `tools/call`.
//!
//! [`McpTools`] is the dispatcher. It routes a tool name plus its arguments
//! to the right family module, after validating the arguments against the
//! tool's input schema.
//!
//! The family modules under [`tools`] each own one subsystem. A family
//! declares its own catalog entries, parses its own arguments and defines
//! its own error surface. Adding a new family means adding a module, a
//! handle and one arm in the dispatcher's match.

pub mod jsonrpc;
pub mod server;
pub mod tools;
pub mod transport;

pub use server::McpServer;
pub use tools::{
    EngramHandle,
    GuardianHandle,
    HistorianHandle,
    McpTools,
    McpToolsContext,
    MemoryHandle,
};
pub use transport::stdio::StdioTransport;

/// Crate version, read from `Cargo.toml` at compile time.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Crate name, read from `Cargo.toml` at compile time.
pub const NAME: &str = env!("CARGO_PKG_NAME");
