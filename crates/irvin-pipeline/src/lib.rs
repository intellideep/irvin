//! Core compression pipeline for the Irvin SDK.
//!
//! Orchestrates ledger extraction, SSM encoding, policy prediction, type-guided
//! LSP overrides, integrity verification, speculative pruning, and skill
//! synthesis into a single compression pass.

pub mod calibrator;
pub mod compressor;
pub mod ledger;
pub mod mask;
pub mod policy_router;
pub mod verifier;

#[cfg(feature = "skills")]
pub mod skill_synthesizer;
#[cfg(feature = "speculative")]
pub mod speculative;

pub use calibrator::PolicyCalibrator;
pub use compressor::{
    CompressionPipeline, CompressionPipelineBuilder, CompressionResult,
    TypeGuidedCompressor, TypeGuidedStats,
};
pub use ledger::StateLedgerExtractor;
pub use mask::SymbolLineageTracker;
pub use policy_router::{PolicyRouter, WeightedRouter};
pub use verifier::IntegrityVerifierWrapper;

#[cfg(feature = "skills")]
pub use skill_synthesizer::{LinearIndex, SkillSynthesizer, VectorIndex};
#[cfg(feature = "speculative")]
pub use speculative::{SpeculativeConfig, SpeculativePruner};

/// Crate version, read from the package manifest at compile time.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
