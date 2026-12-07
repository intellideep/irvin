//! Asynchronous skill learning client for the Irvin SDK.
//!
//! This crate provides `SkillsClient`, a thin facade over `SkillSynthesizer`
//! that decouples skill recording from the caller's hot path through a
//! bounded async event queue. Commands, edits, fixes and refactors are
//! submitted as `SkillEvent` variants and processed in the background so
//! that the orchestrator never blocks on skill persistence.
//!
//! The queue is bounded: when it fills up, new events are silently dropped
//! with a warning log rather than blocking the caller. This is intentional
//! because skill learning is a best-effort enrichment, not a correctness
//! requirement. A dropped event means one less pattern learned, not a
//! failed operation.
//!
//! Retrieval happens on the hot path: `retrieve_skill` queries the
//! synthesizer's vector index synchronously and returns the best matching
//! skill above the configured similarity threshold. This is used by the
//! healer and the loop correction engine to inject learned fix patterns
//! into their prompts.
//!
//! The client is cheap to clone (all fields are `Arc`-wrapped) and safe to
//! share across tasks. When the skill synthesizer is not available (e.g.,
//! free tier license or missing embedder), callers can construct a no-op
//! client via `SkillsClient::no_op()` that silently discards all events
//! and always returns `None` from `retrieve_skill`.

pub mod skills_client;

pub use skills_client::{SkillEvent, SkillsClient};
