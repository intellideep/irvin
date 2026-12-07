//! Biological memory system for LLMs inspired by human neuroscience.
//!
//! This crate implements a complete engram-based memory architecture that
//! models how biological memories form, decay, and consolidate over time.
//! Each memory trace carries emotional valence, arousal levels, and
//! importance scores that influence how quickly it fades or strengthens.
//!
//! The system supports three memory types: episodic memories for specific
//! events, semantic memories for abstract knowledge extracted through
//! consolidation cycles, and procedural memories for learned skills.
//! An Ebbinghaus-style decay curve ensures that unaccessed memories
//! gradually lose their retention score until they fall below a pruning
//! threshold.
//!
//! The consolidation engine periodically scans recent episodic memories,
//! clusters them by semantic similarity, and generates unified semantic
//! summaries. When the llm-summary feature is enabled, a language model
//! produces high-quality abstract pattern descriptions. The feedback loop
//! allows user interactions to reinforce or weaken specific memories based
//! on positive, negative, or ignored signals.
pub mod types;
pub mod store;
pub mod feedback;
pub mod consolidation;
pub mod recall;
pub mod decay;
pub mod error;

pub use types::{Engram, MemoryType, FeedbackSignal, ConsolidationState, EngramMetadata};
pub use store::{EngramStore, EngramStoreView};
pub use feedback::{FeedbackLoop, FeedbackConfig};
pub use consolidation::{ConsolidationEngine, ConsolidationConfig, ConsolidationReport};
pub use recall::{RecallAPI, RecallResult};
pub use decay::{EbbinghausDecay, DecayConfig};
pub use error::EngramError;
pub use store::EngramStoreStats;

/// Current version of the irvin-engram crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_version() {
        assert!(!VERSION.is_empty());
    }
}
