//! Centralized statistics collection and persistence for the Irvin engine.
//!
//! This crate provides an asynchronous batching pipeline that receives telemetry
//! events from every subsystem (LLM providers, compression pipeline, healer,
//! swarm orchestrator, autonomous loops) and writes them to a shared SQLite
//! backend without blocking the Tokio runtime.
//!
//! Architecture:
//!
//! The [`UnifiedStatsManager`] owns a bounded `mpsc` channel with a capacity of
//! one thousand events and a single background writer task. The writer drains
//! the channel either when a batch of fifty events accumulates or when a
//! two hundred millisecond flush interval elapses, whichever comes first.
//! Each batch is then committed inside a single SQLite transaction via
//! [`irvin_storage::SqliteBackend::transaction`], which keeps write amplification
//! low even under sustained load.
//!
//! The manager also implements the [`irvin_core::traits::StatsRecorder`] trait,
//! so any component that holds an `Arc<dyn StatsRecorder>` can report
//! high-level counters (tokens saved, skills learned, tasks resolved) without
//! depending on this crate directly.

pub mod unified_stats;

pub use unified_stats::{LLMCallRecord, StatsSummary, UnifiedStatsManager};
