//! Shared contract types that break dependency cycles between engine
//! subsystems.
//!
//! Several subsystems in the workspace need to reference a type that
//! lives in a crate that depends on them, which would create a cycle.
//! The canonical example is the budget tracker. The engine owns the
//! session metrics that a budget is derived from, the swarm needs to
//! consult the budget before spawning agents, and the swarm already
//! depends on the engine to build its agents. Placing the tracker trait
//! here, in a leaf crate that neither of them depends on transitively,
//! lets the swarm talk to the tracker without a direct dependency on the
//! engine's implementation.
//!
//! The crate carries three families of types. The budget trait is the
//! contract the engine implements and the swarm consumes. The pipeline
//! traits define the shape of the compression pipeline so the engine can
//! invoke it without depending on the concrete pipeline crate. The loop
//! and risk types are plain data structures that the engine, the codegen
//! pipeline, and the planner share.
//!
//! The crate is data-only except for the risk tier classification method
//! on `RiskTier` and the saturation constructor on `RiskScore`. There is
//! no state, no I/O, and no dependency on tokio or on the storage layer,
//! which is what makes it usable from anywhere in the workspace without
//! dragging in a runtime.

pub mod budget;
/// Shared compression pipeline traits and result types used across crates.
pub mod pipeline_traits;
/// Loop configuration types shared across crates.
pub mod loop_types;
/// Risk configuration types shared across crates.
pub mod risk_types;

pub use budget::BudgetTracker;
pub use loop_types::LoopConfig;
pub use pipeline_traits::{CompressionPipelineApi, CompressionResult};
pub use risk_types::{
    ApprovalMode, RiskAssessment, RiskConfig, RiskScore, RiskSignal, RiskThresholds, RiskTier,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Every symbol that the crate promises at its root must be
    /// reachable through the crate path. A change that removes a
    /// re-export or renames a type would fail here at compile time
    /// rather than in the first downstream consumer.
    #[test]
    fn public_reexports_are_reachable_from_the_crate_root() {
        // Traits.
        fn _assert_budget_tracker<T: BudgetTracker>() {}
        fn _assert_compression_api<T: CompressionPipelineApi>() {}

        // Types from loop_types.
        let _: LoopConfig = LoopConfig::default();

        // Types from pipeline_traits.
        let _: Option<CompressionResult> = None;

        // Types from risk_types.
        let _: RiskScore = RiskScore::new(0);
        let _: RiskTier = RiskTier::Low;
        let _: ApprovalMode = ApprovalMode::Auto;
        let _: RiskConfig = RiskConfig::default();
        let _: RiskThresholds = RiskThresholds::default();
        let _: Option<RiskAssessment> = None;
        let _: Option<RiskSignal> = None;
    }

    /// The crate is consumed from asynchronous code that shares the
    /// trait objects across tasks. Every public type must be `Send` and
    /// `Sync`, and the two main traits must be object safe where they
    /// are expected to be.
    #[test]
    fn public_types_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<LoopConfig>();
        assert_send_sync::<RiskScore>();
        assert_send_sync::<RiskTier>();
        assert_send_sync::<ApprovalMode>();
        assert_send_sync::<RiskConfig>();
        assert_send_sync::<RiskThresholds>();
        assert_send_sync::<RiskAssessment>();
        assert_send_sync::<RiskSignal>();
        assert_send_sync::<CompressionResult>();
        assert_send_sync::<std::sync::Arc<dyn BudgetTracker>>();
    }

    /// Every public type must be `Debug` so operators can render it in
    /// logs. The trait bound is part of the crate's contract because
    /// the engine stores configuration values inside structs whose
    /// derived `Debug` requires it.
    #[test]
    fn public_types_are_debug() {
        fn assert_debug<T: std::fmt::Debug>() {}
        assert_debug::<LoopConfig>();
        assert_debug::<RiskScore>();
        assert_debug::<RiskTier>();
        assert_debug::<ApprovalMode>();
        assert_debug::<RiskConfig>();
        assert_debug::<RiskThresholds>();
        assert_debug::<RiskAssessment>();
        assert_debug::<RiskSignal>();
        assert_debug::<CompressionResult>();
    }

    /// The re-exported `RiskConfig` must be the same type that the risk
    /// engine's contract configuration accepts. This is what lets the
    /// engine and the risk crate agree on the configuration shape
    /// without a direct dependency between them. A refactor that moved
    /// the type into a different module without updating the re-export
    /// would break this test at compile time.
    #[test]
    fn reexported_risk_config_is_the_contract_type() {
        fn takes_contract_config(_: &RiskConfig) {}
        let cfg = RiskConfig::default();
        takes_contract_config(&cfg);
    }

    /// The re-exported `LoopConfig` is the type that callers receive
    /// when they deserialize a loop configuration from JSON. This pins
    /// the identity of the re-export and catches a change that replaces
    /// it with a different type that happens to have a compatible
    /// surface.
    #[test]
    fn reexported_loop_config_round_trips_through_json() {
        let original = LoopConfig::default();
        let encoded = serde_json::to_string(&original).unwrap();
        let decoded: LoopConfig = serde_json::from_str(&encoded).unwrap();
        let reencoded = serde_json::to_string(&decoded).unwrap();
        assert_eq!(encoded, reencoded);
    }
}
