//! Risk types shared between the engine and the risk subsystem.
//!
//! The types in this module describe the result of a risk assessment
//! over a proposed mutation and the configuration that governs when
//! human approval is required. They live in `irvin-contracts` because
//! the engine, the codegen pipeline, and the planner all consult the
//! assessment, and pulling in the full `irvin-risk` crate from each of
//! them would pull in the guardian, the LSP pool, and the code graph
//! transitively.
//!
//! The module is data-only. The scoring engine that produces a
//! `RiskAssessment` lives in `irvin-risk` and consumes the types defined
//! here. The tier classification method on `RiskTier` is the only piece
//! of logic in the module and it does not consult the configurable
//! thresholds in `RiskThresholds`, a detail that is called out on the
//! method itself because it is easy to assume the opposite.

use serde::{Deserialize, Serialize};

/// Approval workflow mode determining when human sign-off is required.
///
/// The mode is evaluated per assessment by `RiskTier::requires_approval`
/// and answers the question of whether a mutation with a given tier must
/// be presented to the user before it is applied. The engine reads the
/// mode from `RiskConfig` and the pipeline consults it during the
/// pre-apply step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ApprovalMode {
    /// Only mutations classified as critical require approval. Lower
    /// tiers are applied without prompting, which is the fastest mode
    /// for interactive work in a trusted workspace.
    Auto,
    /// Every tier except low requires approval. This is the default mode
    /// and the one the engine ships with, because it keeps trivial edits
    /// out of the approval flow while still gating the changes that
    /// touch several files or a public interface.
    Smart,
    /// Every mutation requires approval regardless of tier. Useful in
    /// regulated environments where the operator must see and confirm
    /// every change before it reaches the workspace.
    Strict,
}

/// Risk tier classification derived from a numeric score.
///
/// The four tiers partition the score range into the bands that the
/// engine uses to decide whether to approve automatically, to request
/// human approval, or to refuse the mutation outright in the strictest
/// configurations. The boundaries are fixed at thirty, seventy, and
/// ninety in the current implementation, as described on
/// `RiskTier::from_score`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RiskTier {
    /// Score from zero through thirty. The mutation affects a small
    /// area and has no dependencies that would observe the change.
    Low,
    /// Score from thirty one through seventy. The mutation affects a
    /// component that other code reads, so the change is visible but
    /// not systemic.
    Medium,
    /// Score from seventy one through ninety. The mutation touches a
    /// symbol with several downstream dependents, which means a
    /// regression is likely to surface outside the file that was
    /// modified.
    High,
    /// Score above ninety. The mutation affects a path that other
    /// subsystems rely on for correctness, so any error propagates
    /// widely.
    Critical,
}

impl RiskTier {
    /// Derives a risk tier from a numeric score.
    ///
    /// The boundaries are hardcoded at thirty, seventy, and ninety and
    /// the method does not consult `RiskThresholds`. An operator who
    /// changes the values in `RiskThresholds` will change the way the
    /// engine labels an assessment for logging and for the reason line
    /// that accompanies an approval prompt, but will not change the
    /// tier that this method returns. The two configuration surfaces
    /// are independent and the split is intentional because the
    /// thresholds are read at presentation time while this method is
    /// used for the pre-apply decision.
    ///
    /// A score above ninety, including values outside the documented
    /// zero-to-one-hundred range such as `u32::MAX`, is classified as
    /// critical. The method performs no input validation; callers that
    /// need the score to be saturated to the documented range should
    /// construct it through `RiskScore::new` and read the tier from
    /// there.
    #[must_use]
    pub fn from_score(score: u32) -> Self {
        match score {
            0..=30 => Self::Low,
            31..=70 => Self::Medium,
            71..=90 => Self::High,
            _ => Self::Critical,
        }
    }

    /// Determines whether this tier mandates human approval under the
    /// given mode.
    ///
    /// The three modes are strictly ordered in their restrictiveness.
    /// `Auto` prompts only for critical mutations, `Smart` prompts for
    /// everything above low, and `Strict` prompts for every mutation
    /// including low. A caller that wants the maximum number of
    /// prompts should use `Strict`; a caller that wants the minimum
    /// should use `Auto`.
    #[must_use]
    pub fn requires_approval(&self, mode: ApprovalMode) -> bool {
        match mode {
            ApprovalMode::Auto => matches!(self, Self::Critical),
            ApprovalMode::Smart => !matches!(self, Self::Low),
            ApprovalMode::Strict => true,
        }
    }
}

/// A single risk signal detected during analysis.
///
/// Signals are the primitive units that the risk engine produces before
/// it aggregates them into a `RiskAssessment`. Each signal carries its
/// own score contribution, a description that is shown to the operator
/// during an approval prompt, and the name of the subsystem that
/// emitted it so a reviewer can trace a score back to its origin.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskSignal {
    /// Machine-readable identifier for the signal. Used as a metric
    /// label and as a lookup key in the engine's signal registry.
    pub name: String,
    /// Score contribution of this signal. The engine sums the
    /// contributions and saturates the result through `RiskScore::new`.
    pub score: u32,
    /// Human-readable description of what was detected. Rendered in
    /// the approval prompt and in the impact analysis report.
    pub description: String,
    /// Name of the subsystem that produced the signal. Typical values
    /// are `lsp`, `code_graph`, `git_ops`, and `guardian`.
    pub source: String,
}

/// Aggregate risk assessment result for a proposed mutation.
///
/// The assessment is the value that the pre-apply step consults to
/// decide whether to proceed, whether to prompt for approval, and
/// whether to require a written justification. Every field is public
/// because the pipeline reads them individually rather than through
/// accessor methods.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskAssessment {
    /// Composite risk score, saturated to the zero-to-one-hundred range
    /// by `RiskScore::new`.
    pub score: RiskScore,
    /// Tier classification derived from the score.
    pub tier: RiskTier,
    /// Individual signals that contributed to the score.
    pub signals: Vec<RiskSignal>,
    /// Number of dependent nodes in the code graph reachable from the
    /// modified lines. A value of zero means the change is isolated.
    pub blast_radius: usize,
    /// Descriptions of the guardian rules that the mutation violates.
    /// An empty vector means the guardian found no violations.
    pub guardian_violations: Vec<String>,
    /// Whether the mutation targets a branch named in the protected
    /// branch list of the risk configuration.
    pub protected_branch: bool,
    /// Whether the target file already carried LSP errors before the
    /// mutation. A true value means the file started in an unhealthy
    /// state and any new diagnostic has a pre-existing counterpart that
    /// makes attribution harder.
    pub latent_debt: bool,
    /// Whether the approval workflow must be invoked before the mutation
    /// is applied. Derived from the tier and the approval mode.
    pub approval_required: bool,
    /// Whether the operator must supply a written justification before
    /// the mutation is applied. Derived from the score and the
    /// `require_justification_above` field of the risk configuration.
    pub justification_required: bool,
}

/// Newtype wrapper around a risk score that enforces the
/// zero-to-one-hundred invariant at construction time.
///
/// The inner field is public so that callers can pattern match against
/// the value and construct instances directly in tests and in generated
/// fixtures. Production callers should use `RiskScore::new`, which
/// saturates the value to the documented range, rather than the tuple
/// constructor, which accepts any `u32`. The two paths are equivalent
/// for values inside the range and diverge only for out-of-range
/// inputs.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RiskScore(pub u32);

impl RiskScore {
    /// Creates a score clamped to the valid range.
    ///
    /// Values above one hundred are saturated to one hundred. The
    /// method never returns an error and never panics, which lets the
    /// risk engine feed the raw sum of signal contributions into it
    /// without pre-validating.
    #[must_use]
    pub fn new(value: u32) -> Self {
        Self(value.min(100))
    }

    /// Returns the underlying numeric value.
    #[must_use]
    pub fn value(&self) -> u32 {
        self.0
    }
}

/// Configurable thresholds for tier boundaries.
///
/// The thresholds are read at presentation time by the diagnostics that
/// label an assessment and by the justification gate. They are not read
/// by `RiskTier::from_score`, which uses fixed boundaries as documented
/// on that method. An operator who needs the tier classification to
/// follow a custom partition must change the constants in
/// `RiskTier::from_score` rather than the values here.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskThresholds {
    /// Upper bound, inclusive, of the low tier as presented to the
    /// operator. Defaults to thirty.
    pub low_max: u32,
    /// Upper bound, inclusive, of the medium tier as presented to the
    /// operator. Defaults to seventy.
    pub medium_max: u32,
    /// Upper bound, inclusive, of the high tier as presented to the
    /// operator. Defaults to ninety.
    pub high_max: u32,
}

impl Default for RiskThresholds {
    /// Returns the thresholds the engine ships with. The values match
    /// the fixed boundaries used by `RiskTier::from_score` so the two
    /// classification paths agree out of the box and only diverge when
    /// an operator changes one of them without changing the other.
    fn default() -> Self {
        Self {
            low_max: 30,
            medium_max: 70,
            high_max: 90,
        }
    }
}

/// Runtime configuration for the risk assessment engine.
///
/// The engine reads this struct once at startup and consults it on
/// every assessment. Fields that are read per assessment are the
/// approval mode, the protected branch list, and the justification
/// threshold. The thresholds are read only by the diagnostics that
/// render an assessment for the operator.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskConfig {
    /// Approval workflow mode that determines when a prompt is shown.
    pub approval_mode: ApprovalMode,
    /// Tier boundary thresholds used by the diagnostic renderer.
    pub thresholds: RiskThresholds,
    /// Branch names that elevate any mutation to a state that requires
    /// approval regardless of the tier. An empty vector disables the
    /// protected branch check entirely.
    pub protected_branches: Vec<String>,
    /// Score above which a written justification is mandatory. A value
    /// of one hundred and one disables the justification gate for every
    /// possible score.
    pub require_justification_above: u32,
    /// Whether to emit a log entry for every assessment, including the
    /// ones that produced a low tier. Used for auditing in
    /// environments where the operator wants a complete record.
    pub log_all_assessments: bool,
}

impl Default for RiskConfig {
    /// Returns the configuration the engine ships with. The defaults
    /// select the smart approval mode, use the standard thresholds,
    /// protect the two conventional main branches, require a
    /// justification above seventy, and log every assessment.
    fn default() -> Self {
        Self {
            approval_mode: ApprovalMode::Smart,
            thresholds: RiskThresholds::default(),
            protected_branches: vec!["main".into(), "master".into()],
            require_justification_above: 70,
            log_all_assessments: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The four bands of the classification are pinned at their
    /// boundaries and just outside them. Every value that a caller can
    /// produce through `RiskScore::new` is covered, and the first value
    /// above one hundred is checked separately because the score range
    /// is documented as closed and a caller who bypasses `RiskScore`
    /// may still hand the method a raw number.
    #[test]
    fn from_score_classifies_every_band_boundary_correctly() {
        // Lower bound of Low.
        assert_eq!(RiskTier::from_score(0), RiskTier::Low);
        // Just inside Low.
        assert_eq!(RiskTier::from_score(29), RiskTier::Low);
        // Upper bound of Low.
        assert_eq!(RiskTier::from_score(30), RiskTier::Low);
        // Lower bound of Medium.
        assert_eq!(RiskTier::from_score(31), RiskTier::Medium);
        // Just inside Medium.
        assert_eq!(RiskTier::from_score(50), RiskTier::Medium);
        // Upper bound of Medium.
        assert_eq!(RiskTier::from_score(70), RiskTier::Medium);
        // Lower bound of High.
        assert_eq!(RiskTier::from_score(71), RiskTier::High);
        // Just inside High.
        assert_eq!(RiskTier::from_score(80), RiskTier::High);
        // Upper bound of High.
        assert_eq!(RiskTier::from_score(90), RiskTier::High);
        // Lower bound of Critical.
        assert_eq!(RiskTier::from_score(91), RiskTier::Critical);
        // Upper bound of the documented range.
        assert_eq!(RiskTier::from_score(100), RiskTier::Critical);
    }

    /// The method does not validate its input against the documented
    /// zero-to-one-hundred range. Any value above ninety, including
    /// absurd values, is classified as critical. This behavior is part
    /// of the current contract and the test pins it because a future
    /// change that introduces validation would be a breaking change for
    /// callers that pass raw sums before saturating them.
    #[test]
    fn from_score_treats_values_above_one_hundred_as_critical() {
        assert_eq!(RiskTier::from_score(101), RiskTier::Critical);
        assert_eq!(RiskTier::from_score(500), RiskTier::Critical);
        assert_eq!(RiskTier::from_score(u32::MAX), RiskTier::Critical);
    }

    /// The classification is monotonic in the sense that a larger score
    /// never produces a less severe tier. This property is what callers
    /// rely on when they compare two assessments by their tier without
    /// looking at the numeric score.
    #[test]
    fn from_score_is_monotonic_across_the_whole_range() {
        let severity = |tier: RiskTier| match tier {
            RiskTier::Low => 0,
            RiskTier::Medium => 1,
            RiskTier::High => 2,
            RiskTier::Critical => 3,
        };
        let mut previous = severity(RiskTier::from_score(0));
        for score in 1..=100 {
            let current = severity(RiskTier::from_score(score));
            assert!(
                current >= previous,
                "severity dropped from {previous} to {current} at score {score}"
            );
            previous = current;
        }
    }

    /// Every combination of tier and mode is checked explicitly. The
    /// table has twelve entries and each row documents the intended
    /// behavior of one cell.
    #[test]
    fn requires_approval_table_is_correct_for_every_combination() {
        // Auto mode prompts only for critical.
        assert!(!RiskTier::Low.requires_approval(ApprovalMode::Auto));
        assert!(!RiskTier::Medium.requires_approval(ApprovalMode::Auto));
        assert!(!RiskTier::High.requires_approval(ApprovalMode::Auto));
        assert!(RiskTier::Critical.requires_approval(ApprovalMode::Auto));

        // Smart mode prompts for everything above low.
        assert!(!RiskTier::Low.requires_approval(ApprovalMode::Smart));
        assert!(RiskTier::Medium.requires_approval(ApprovalMode::Smart));
        assert!(RiskTier::High.requires_approval(ApprovalMode::Smart));
        assert!(RiskTier::Critical.requires_approval(ApprovalMode::Smart));

        // Strict mode prompts for every tier.
        assert!(RiskTier::Low.requires_approval(ApprovalMode::Strict));
        assert!(RiskTier::Medium.requires_approval(ApprovalMode::Strict));
        assert!(RiskTier::High.requires_approval(ApprovalMode::Strict));
        assert!(RiskTier::Critical.requires_approval(ApprovalMode::Strict));
    }

    /// The three modes are strictly ordered in their restrictiveness:
    /// any tier that requires approval in a less restrictive mode must
    /// also require it in a more restrictive one. This property is what
    /// guarantees that tightening the mode never lets a mutation pass
    /// without a prompt when a looser mode would have prompted.
    #[test]
    fn modes_are_ordered_by_restrictiveness() {
        let modes = [
            ApprovalMode::Auto,
            ApprovalMode::Smart,
            ApprovalMode::Strict,
        ];
        let tiers = [
            RiskTier::Low,
            RiskTier::Medium,
            RiskTier::High,
            RiskTier::Critical,
        ];

        for tier in tiers {
            let mut previous = false;
            for mode in modes {
                let current = tier.requires_approval(mode);
                assert!(
                    current || !previous,
                    "tier {tier:?} prompted in an earlier mode but not in {mode:?}"
                );
                previous = current;
            }
        }
    }

    /// Values inside the documented range pass through unchanged and
    /// values above the range are saturated to one hundred. The
    /// newtype never panics and never returns an error.
    #[test]
    fn risk_score_new_saturates_values_above_one_hundred() {
        assert_eq!(RiskScore::new(0).value(), 0);
        assert_eq!(RiskScore::new(1).value(), 1);
        assert_eq!(RiskScore::new(99).value(), 99);
        assert_eq!(RiskScore::new(100).value(), 100);
        assert_eq!(RiskScore::new(101).value(), 100);
        assert_eq!(RiskScore::new(1_000).value(), 100);
        assert_eq!(RiskScore::new(u32::MAX).value(), 100);
    }

    /// The inner field is public so a caller can construct an instance
    /// directly. The test pins the divergence between the tuple
    /// constructor and `new` so a change that makes the field private
    /// is caught, and so a change that adds validation to the tuple
    /// constructor is caught as well.
    #[test]
    fn public_field_allows_constructing_an_out_of_range_score_directly() {
        let direct = RiskScore(500);
        assert_eq!(direct.value(), 500);
        assert_eq!(direct.0, 500);

        let saturated = RiskScore::new(500);
        assert_eq!(saturated.value(), 100);
    }

    /// Round trip through serde preserves the numeric value exactly,
    /// including values above the documented range that were constructed
    /// through the public field.
    #[test]
    fn risk_score_round_trips_through_serde() {
        for value in [0_u32, 1, 50, 99, 100, 101, 500] {
            let original = RiskScore(value);
            let encoded = serde_json::to_string(&original).unwrap();
            let decoded: RiskScore = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded.0, value);
        }
    }

    /// Every documented default is pinned so a change to any of them is
    /// a conscious decision rather than an accident.
    #[test]
    fn risk_thresholds_default_matches_the_documented_values() {
        let thresholds = RiskThresholds::default();
        assert_eq!(thresholds.low_max, 30);
        assert_eq!(thresholds.medium_max, 70);
        assert_eq!(thresholds.high_max, 90);
    }

    /// The default thresholds match the hardcoded boundaries used by
    /// `RiskTier::from_score`, which is the property that lets the two
    /// classification paths agree out of the box.
    #[test]
    fn default_thresholds_agree_with_the_hardcoded_tier_boundaries() {
        let thresholds = RiskThresholds::default();
        assert_eq!(
            RiskTier::from_score(thresholds.low_max),
            RiskTier::Low
        );
        assert_eq!(
            RiskTier::from_score(thresholds.low_max + 1),
            RiskTier::Medium
        );
        assert_eq!(
            RiskTier::from_score(thresholds.medium_max),
            RiskTier::Medium
        );
        assert_eq!(
            RiskTier::from_score(thresholds.medium_max + 1),
            RiskTier::High
        );
        assert_eq!(
            RiskTier::from_score(thresholds.high_max),
            RiskTier::High
        );
        assert_eq!(
            RiskTier::from_score(thresholds.high_max + 1),
            RiskTier::Critical
        );
    }

    /// The default configuration selects the smart approval mode,
    /// protects the two conventional main branches, requires a
    /// justification above seventy, and logs every assessment.
    #[test]
    fn risk_config_default_matches_the_documented_values() {
        let config = RiskConfig::default();
        assert_eq!(config.approval_mode, ApprovalMode::Smart);
        assert_eq!(config.thresholds.low_max, 30);
        assert_eq!(config.thresholds.medium_max, 70);
        assert_eq!(config.thresholds.high_max, 90);
        assert_eq!(
            config.protected_branches,
            vec!["main".to_string(), "master".to_string()]
        );
        assert_eq!(config.require_justification_above, 70);
        assert!(config.log_all_assessments);
    }

    /// `ApprovalMode` has no `rename_all` attribute, so the variants are
    /// serialized with their Rust names in PascalCase. This is a wire
    /// format contract: a `.irvin.json` that contains the string `Auto`
    /// is accepted and one that contains `auto` is rejected. The test
    /// pins that behavior because adding `rename_all = "snake_case"`
    /// would silently break every persisted configuration.
    #[test]
    fn approval_mode_serializes_with_pascal_case_names() {
        for (variant, expected) in [
            (ApprovalMode::Auto, "\"Auto\""),
            (ApprovalMode::Smart, "\"Smart\""),
            (ApprovalMode::Strict, "\"Strict\""),
        ] {
            assert_eq!(serde_json::to_string(&variant).unwrap(), expected);
        }

        let decoded: ApprovalMode = serde_json::from_str("\"Smart\"").unwrap();
        assert_eq!(decoded, ApprovalMode::Smart);

        // The snake case form must be rejected, because no rename
        // attribute is in place.
        let result: Result<ApprovalMode, _> = serde_json::from_str("\"smart\"");
        assert!(result.is_err());
    }

    /// `RiskTier` follows the same rule as `ApprovalMode`.
    #[test]
    fn risk_tier_serializes_with_pascal_case_names() {
        for (variant, expected) in [
            (RiskTier::Low, "\"Low\""),
            (RiskTier::Medium, "\"Medium\""),
            (RiskTier::High, "\"High\""),
            (RiskTier::Critical, "\"Critical\""),
        ] {
            assert_eq!(serde_json::to_string(&variant).unwrap(), expected);
        }

        let decoded: RiskTier = serde_json::from_str("\"Critical\"").unwrap();
        assert_eq!(decoded, RiskTier::Critical);
    }

    /// The full `RiskAssessment` survives a round trip through JSON with
    /// every field preserved.
    #[test]
    fn risk_assessment_round_trips_through_serde() {
        let original = RiskAssessment {
            score: RiskScore::new(72),
            tier: RiskTier::High,
            signals: vec![
                RiskSignal {
                    name: "symbol_impact_high".to_string(),
                    score: 20,
                    description: "Modifying high-impact symbol".to_string(),
                    source: "lsp".to_string(),
                },
                RiskSignal {
                    name: "blast_radius_medium".to_string(),
                    score: 15,
                    description: "6 dependent nodes".to_string(),
                    source: "code_graph".to_string(),
                },
            ],
            blast_radius: 6,
            guardian_violations: vec!["no-unwrap".to_string()],
            protected_branch: false,
            latent_debt: true,
            approval_required: true,
            justification_required: true,
        };

        let encoded = serde_json::to_string(&original).unwrap();
        let decoded: RiskAssessment = serde_json::from_str(&encoded).unwrap();

        assert_eq!(decoded.score.value(), 72);
        assert_eq!(decoded.tier, RiskTier::High);
        assert_eq!(decoded.signals.len(), 2);
        assert_eq!(decoded.signals[0].name, "symbol_impact_high");
        assert_eq!(decoded.blast_radius, 6);
        assert_eq!(decoded.guardian_violations, vec!["no-unwrap".to_string()]);
        assert!(!decoded.protected_branch);
        assert!(decoded.latent_debt);
        assert!(decoded.approval_required);
        assert!(decoded.justification_required);
    }

    /// The full `RiskConfig` survives a round trip through JSON with
    /// every field preserved.
    #[test]
    fn risk_config_round_trips_through_serde() {
        let original = RiskConfig::default();
        let encoded = serde_json::to_string(&original).unwrap();
        let decoded: RiskConfig = serde_json::from_str(&encoded).unwrap();

        assert_eq!(decoded.approval_mode, original.approval_mode);
        assert_eq!(decoded.thresholds.low_max, original.thresholds.low_max);
        assert_eq!(decoded.thresholds.medium_max, original.thresholds.medium_max);
        assert_eq!(decoded.thresholds.high_max, original.thresholds.high_max);
        assert_eq!(decoded.protected_branches, original.protected_branches);
        assert_eq!(
            decoded.require_justification_above,
            original.require_justification_above
        );
        assert_eq!(decoded.log_all_assessments, original.log_all_assessments);
    }

    /// `RiskSignal` survives a round trip through JSON with every field
    /// preserved.
    #[test]
    fn risk_signal_round_trips_through_serde() {
        let original = RiskSignal {
            name: "latent_debt".to_string(),
            score: 20,
            description: "File has pre-existing LSP errors".to_string(),
            source: "lsp".to_string(),
        };
        let encoded = serde_json::to_string(&original).unwrap();
        let decoded: RiskSignal = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.name, original.name);
        assert_eq!(decoded.score, original.score);
        assert_eq!(decoded.description, original.description);
        assert_eq!(decoded.source, original.source);
    }

    /// The two enums are `Copy` and `Eq`, which the rest of the workspace
    /// relies on when it passes them by value and when it compares them.
    /// `Hash` is deliberately not asserted because neither enum derives
    /// it. Adding the bound here would force the derive on the enums
    /// without a justification from a consumer.
    #[test]
    fn enums_are_copy_and_eq() {
        fn assert_copy_and_eq<T: Copy + Eq>() {}
        assert_copy_and_eq::<ApprovalMode>();
        assert_copy_and_eq::<RiskTier>();
    }

    /// `RiskScore` is `Copy`, which lets callers pass it by value
    /// without cloning.
    #[test]
    fn risk_score_is_copy() {
        fn assert_copy<T: Copy>() {}
        assert_copy::<RiskScore>();
    }

    /// `RiskConfig` is `Send` and `Sync` so it can be shared across
    /// tasks through an `Arc` the way the engine stores it.
    #[test]
    fn risk_config_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<RiskConfig>();
    }
}
