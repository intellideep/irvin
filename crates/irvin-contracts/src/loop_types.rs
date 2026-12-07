//! Configuration type for autonomous loop execution.
//!
//! This module defines the `LoopConfig` struct that the contract layer
//! shares between the loop subsystem and the subsystems that schedule
//! loops without depending on the loops crate directly. The type lives
//! in `irvin-contracts` rather than in `irvin-loops` because the swarm
//! crate needs to reference the shape of a loop configuration while the
//! loops crate depends on the swarm crate for parallel agent
//! execution, and a direct dependency in the opposite direction would
//! create a cycle.
//!
//! The struct carries the subset of the loop configuration that every
//! consumer of the contract needs. The operational configuration that
//! the loops crate reads at runtime is `irvin_loops::types::LoopConfig`
//! and contains additional fields for the verification command, the
//! agent identifier, the memory and engram isolation modes, the SSM
//! recurrence flag, and the post-run consolidation trigger. Adding a
//! field to this struct does not add it to the operational
//! configuration and vice versa. When the two must stay in sync, the
//! conversion is done explicitly at the boundary.
//!
//! Unlike the subsystem configuration, this struct does not carry a
//! struct-level `serde(default)` attribute. Deserializing a
//! `LoopConfig` from JSON requires every field to be present, which
//! makes a persisted payload an explicit and complete statement of the
//! configuration rather than a set of overrides against a moving
//! default.

use serde::{Deserialize, Serialize};

/// Configuration governing autonomous loop behavior and resource
/// limits.
///
/// Every field has a default so callers can start from
/// `LoopConfig::default()` and override only what they need. The
/// defaults are tuned for a long-running interactive session: one
/// hundred iterations, a two-hour wall clock timeout, a
/// high evaluation threshold, and automatic correction enabled.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoopConfig {
    /// Maximum number of iterations a single loop may execute before
    /// termination. The loop stops when the counter reaches this value
    /// regardless of the evaluation score.
    pub max_iterations: usize,
    /// Optional cap on the total number of LLM tokens consumed across
    /// the entire loop. When the cap is reached the loop stops even if
    /// iterations remain. A value of `None` disables the cap and leaves
    /// the only limits as the iteration count and the wall clock
    /// timeout.
    pub max_llm_tokens_per_loop: Option<usize>,
    /// Wall-clock timeout in seconds for a single iteration. When an
    /// iteration exceeds this budget it is aborted and the loop
    /// proceeds to the next one.
    pub timeout_seconds: u64,
    /// Minimum evaluation score required to consider an iteration
    /// successful. The score is expressed on a closed interval from
    /// zero to one hundred, matching the range that the evaluator
    /// produces. A threshold above one hundred would make every
    /// iteration fail and is not validated by this struct.
    pub evaluation_threshold: u8,
    /// Whether to automatically commit the workspace changes produced
    /// by a successful iteration. When disabled, the caller is
    /// responsible for committing.
    pub auto_commit: bool,
    /// Whether the loop pauses and requests human approval before
    /// applying generated changes. When enabled, the approval gate
    /// runs before the changes touch the workspace.
    pub require_approval_before_apply: bool,
    /// Whether independent tasks within an iteration may execute
    /// concurrently. When disabled, tasks run in the order returned by
    /// the planner.
    pub enable_parallel_execution: bool,
    /// Whether the loop attempts an automatic correction pass when an
    /// iteration fails evaluation. The correction pass consults the
    /// healer and the code graph.
    pub enable_auto_correction: bool,
    /// Maximum number of correction attempts for a single iteration
    /// before the loop is marked as failed. Only meaningful when
    /// `enable_auto_correction` is true.
    pub max_correction_attempts: usize,
    /// Whether iteration outcomes are persisted into long-term memory
    /// for future recall. When enabled, successful patterns and failed
    /// strategies feed back into the memory index.
    pub enable_learning: bool,
}

impl Default for LoopConfig {
    /// Returns the configuration the engine ships with. The values are
    /// documented in the field-level comments and are pinned by the
    /// test suite in this file.
    fn default() -> Self {
        Self {
            max_iterations: 100,
            max_llm_tokens_per_loop: Some(10_000_000),
            timeout_seconds: 7200,
            evaluation_threshold: 85,
            auto_commit: false,
            require_approval_before_apply: false,
            enable_parallel_execution: true,
            enable_auto_correction: true,
            max_correction_attempts: 3,
            enable_learning: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The documented defaults are part of the public contract because
    /// callers rely on them without restating them. Changing a default
    /// is a behavior change for every deployment that does not override
    /// it explicitly, so the values are pinned here.
    #[test]
    fn defaults_match_the_documented_values() {
        let config = LoopConfig::default();
        assert_eq!(config.max_iterations, 100);
        assert_eq!(config.max_llm_tokens_per_loop, Some(10_000_000));
        assert_eq!(config.timeout_seconds, 7200);
        assert_eq!(config.evaluation_threshold, 85);
        assert!(!config.auto_commit);
        assert!(!config.require_approval_before_apply);
        assert!(config.enable_parallel_execution);
        assert!(config.enable_auto_correction);
        assert_eq!(config.max_correction_attempts, 3);
        assert!(config.enable_learning);
    }

    /// The struct must survive a JSON round-trip without any field
    /// changing value. The comparison is done on the serialized form
    /// rather than on individual fields so a future field that has a
    /// custom serializer will be caught even if the test author forgot
    /// to add an assertion for it.
    #[test]
    fn json_round_trip_is_lossless() {
        let original = LoopConfig::default();
        let encoded = serde_json::to_string(&original).expect("serialize");
        let decoded: LoopConfig = serde_json::from_str(&encoded).expect("deserialize");
        let reencoded = serde_json::to_string(&decoded).expect("re-serialize");
        assert_eq!(encoded, reencoded);
    }

    /// Serialization must be deterministic. Two calls with the same
    /// input produce the same bytes, which is a precondition for any
    /// downstream consumer that hashes the serialized form.
    #[test]
    fn serialization_is_deterministic() {
        let a = serde_json::to_string(&LoopConfig::default()).unwrap();
        let b = serde_json::to_string(&LoopConfig::default()).unwrap();
        assert_eq!(a, b);
    }

    /// This struct does not carry a struct-level `serde(default)`
    /// attribute, so deserializing a payload that omits a field must
    /// fail rather than fill the missing field from the default. The
    /// test pins that behavior because adding `serde(default)` would
    /// silently loosen the contract for every persisted payload.
    #[test]
    fn partial_json_is_rejected() {
        let partial = r#"{"max_iterations": 50}"#;
        let result: Result<LoopConfig, _> = serde_json::from_str(partial);
        assert!(
            result.is_err(),
            "a payload that omits fields must be rejected because the struct \
             does not declare serde(default)"
        );
    }

    /// A payload that contains every field must deserialize even when
    /// the values differ from the defaults. This is the case that the
    /// workspace file loader actually exercises.
    #[test]
    fn a_full_payload_with_overrides_deserializes_cleanly() {
        let json = r#"{
            "max_iterations": 5,
            "max_llm_tokens_per_loop": null,
            "timeout_seconds": 60,
            "evaluation_threshold": 10,
            "auto_commit": true,
            "require_approval_before_apply": true,
            "enable_parallel_execution": false,
            "enable_auto_correction": false,
            "max_correction_attempts": 0,
            "enable_learning": false
        }"#;

        let config: LoopConfig = serde_json::from_str(json).expect("full payload must deserialize");
        assert_eq!(config.max_iterations, 5);
        assert_eq!(config.max_llm_tokens_per_loop, None);
        assert_eq!(config.timeout_seconds, 60);
        assert_eq!(config.evaluation_threshold, 10);
        assert!(config.auto_commit);
        assert!(config.require_approval_before_apply);
        assert!(!config.enable_parallel_execution);
        assert!(!config.enable_auto_correction);
        assert_eq!(config.max_correction_attempts, 0);
        assert!(!config.enable_learning);
    }

    /// The optional token cap must accept both `Some` and `None`
    /// through the wire format. The `null` representation is what a
    /// caller writes in JSON to disable the cap, and a missing field is
    /// not an alternative because the struct requires every field to be
    /// present.
    #[test]
    fn optional_token_cap_round_trips_through_both_states() {
        let mut config = LoopConfig::default();
        config.max_llm_tokens_per_loop = None;
        let encoded = serde_json::to_string(&config).unwrap();
        let decoded: LoopConfig = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.max_llm_tokens_per_loop, None);

        config.max_llm_tokens_per_loop = Some(1);
        let encoded = serde_json::to_string(&config).unwrap();
        let decoded: LoopConfig = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.max_llm_tokens_per_loop, Some(1));
    }

    /// The evaluation threshold is a `u8` so its legal range is from
    /// zero to two hundred fifty five. Values above one hundred are
    /// accepted by the deserializer even though the evaluator never
    /// produces them, because this struct does not perform validation.
    /// The test pins that behavior so a future change that adds
    /// validation is a conscious decision rather than an accident.
    #[test]
    fn evaluation_threshold_accepts_the_full_u8_range() {
        for threshold in [0_u8, 1, 85, 100, 200, 255] {
            let mut config = LoopConfig::default();
            config.evaluation_threshold = threshold;
            let encoded = serde_json::to_string(&config).unwrap();
            let decoded: LoopConfig = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded.evaluation_threshold, threshold);
        }
    }

    /// A negative value in a `usize` or `u64` field is rejected by the
    /// deserializer because those types are unsigned. The test pins the
    /// behavior so a future change to a signed type does not silently
    /// widen the accepted range.
    #[test]
    fn negative_values_in_unsigned_fields_are_rejected() {
        for field in [
            r#""max_iterations": -1"#,
            r#""timeout_seconds": -1"#,
            r#""max_correction_attempts": -1"#,
        ] {
            let json = format!(
                r#"{{
                    "max_iterations": 1,
                    "max_llm_tokens_per_loop": null,
                    "timeout_seconds": 1,
                    "evaluation_threshold": 1,
                    "auto_commit": false,
                    "require_approval_before_apply": false,
                    "enable_parallel_execution": false,
                    "enable_auto_correction": false,
                    "max_correction_attempts": 1,
                    "enable_learning": false,
                    {}
                }}"#,
                field
            );
            let result: Result<LoopConfig, _> = serde_json::from_str(&json);
            assert!(result.is_err(), "field {field} should have been rejected");
        }
    }

    /// Unknown fields are ignored by default, which lets a newer binary
    /// write a configuration that an older binary can still read. The
    /// test pins that behavior because adding `deny_unknown_fields`
    /// would be a silent compatibility break for persisted payloads.
    #[test]
    fn unknown_fields_are_ignored_for_forward_compatibility() {
        let json = r#"{
            "max_iterations": 5,
            "max_llm_tokens_per_loop": null,
            "timeout_seconds": 60,
            "evaluation_threshold": 10,
            "auto_commit": true,
            "require_approval_before_apply": true,
            "enable_parallel_execution": false,
            "enable_auto_correction": false,
            "max_correction_attempts": 0,
            "enable_learning": false,
            "future_field_added_later": 42
        }"#;

        let config: LoopConfig =
            serde_json::from_str(json).expect("unknown fields must be ignored");
        assert_eq!(config.max_iterations, 5);
    }

    /// `Clone` must produce an independent copy. Mutating the clone must
    /// not affect the original, which is what callers rely on when they
    /// hand a configuration to a nested loop without transferring
    /// ownership of the parent's copy.
    #[test]
    fn clone_produces_an_independent_copy() {
        let original = LoopConfig::default();
        let mut cloned = original.clone();
        cloned.max_iterations = 1;
        cloned.enable_learning = false;
        assert_eq!(original.max_iterations, 100);
        assert!(original.enable_learning);
        assert_eq!(cloned.max_iterations, 1);
        assert!(!cloned.enable_learning);
    }

    /// `Debug` must render the struct in a form that includes the type
    /// name and at least one field, which is what operators see in log
    /// lines that use `{:?}` on the configuration.
    #[test]
    fn debug_renders_the_type_name_and_a_field() {
        let rendered = format!("{:?}", LoopConfig::default());
        assert!(rendered.contains("LoopConfig"));
        assert!(rendered.contains("max_iterations"));
    }

    /// `LoopConfig` must be `Send` and `Sync` because the loop
    /// orchestrator shares it across tasks through an `Arc`. A future
    /// change that introduces a non-thread-safe field would break the
    /// orchestrator at compile time.
    #[test]
    fn type_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<LoopConfig>();
    }
}
