//! Code context management for prompts and navigation.
//!
//! This crate provides the `ContextManager` type, which tracks the
//! current location inside a codebase and the history of locations
//! visited during a session, and the `gather_structural_context`
//! function, which fetches the code graph neighborhood around a set of
//! seed symbols and formats it into message blocks suitable for
//! injection into an LLM prompt.
//!
//! The public API is re-exported at the crate root so consumers can
//! write `use irvin_context::ContextManager` without reaching into the
//! `context` module. The `context` module remains public because the
//! engine and the FFI layer sometimes reference its types through the
//! fully qualified path, and removing the module from the public surface
//! would break those callers without any benefit.

pub mod context;

pub use context::*;
