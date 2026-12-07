//! Transport implementations for the MCP server.
//!
//! The [`crate::server::McpServer`] is transport-agnostic: it consumes parsed
//! JSON values and produces JSON results. This module owns the wire layer —
//! framing, serialization, and lifecycle of the underlying stream.
//!
//! Currently provided:
//! - [`stdio`] — newline-delimited JSON-RPC 2.0 over stdin/stdout, the
//!   default transport mandated by the MCP `2024-11-05` specification.

pub mod stdio;
