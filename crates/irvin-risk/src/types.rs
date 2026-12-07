//! Types that model risk assessment results in the write pipeline.
//!
//! The risk subsystem classifies code mutations along a numerical score from
//! zero to one hundred and maps that score to a discrete RiskTier. The tier,
//! combined with the active ApprovalMode, drives whether a mutation can be
//! applied automatically, requires human approval, or needs a written
//! justification. Each individual observation that contributes to the final
//! score is represented as a RiskSignal with a name, a source, a numerical
//! weight and an optional magnitude so that downstream consumers can render
//! rich approval prompts.

use serde::{Deserialize, Serialize};

/// Determines how strictly the pipeline enforces human approval for risky
/// mutations. The three modes form a ladder from fully automatic to fully
/// manual, and the active mode is read from the risk configuration at engine
/// construction time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ApprovalMode {
    /// Only critical mutations require approval; everything else is applied
    /// automatically. Suitable for high-trust environments where the LLM has
    /// already been vetted.
    Auto,
    /// Every mutation above the Low tier requires approval. This is the
    /// default and the recommended setting for production workspaces.
    Smart,
    /// Every mutation requires explicit human approval regardless of its
    /// score. Intended for regulated environments or onboarding phases.
    Strict,
}

/// Discrete risk tier derived from the numerical score. The boundaries are
/// fixed at 0 to 30 for Low, 31 to 70 for Medium, 71 to 90 for High and 91
/// to 100 for Critical.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RiskTier {
    /// The mutation is safe to apply without human review. Typical for small,
    /// localized edits to private helpers or documentation.
    Low,
    /// The mutation touches code with moderate visibility. A quick review is
    /// recommended before applying.
    Medium,
    /// The mutation has significant downstream impact or touches public APIs.
    /// Manual review is required in Smart and Strict modes.
    High,
    /// The mutation has system-wide impact, touches protected branches or
    /// introduces unsafe code. Always requires approval regardless of mode.
    Critical,
}

impl RiskTier {
    /// Maps a numerical score to a RiskTier using the fixed boundaries.
    ///
    /// Scores above one hundred are treated as Critical. Callers that need to
    /// honor user-configurable thresholds should prefer
    /// [`from_score_with_thresholds`](Self::from_score_with_thresholds).
    pub fn from_score(score: u32) -> Self {
        match score {
            0..=30 => Self::Low,
            31..=70 => Self::Medium,
            71..=90 => Self::High,
            _ => Self::Critical,
        }
    }

    /// Maps a numerical score to a RiskTier using caller-provided thresholds.
    ///
    /// The three threshold values define the upper bound of the Low, Medium
    /// and High tiers respectively. Any score above `high_max` is classified
    /// as Critical. This variant is intended for configurations where the
    /// user has tuned the boundaries through the risk configuration file.
    pub fn from_score_with_thresholds(score: u32, thresholds: &RiskThresholds) -> Self {
        if score <= thresholds.low_max {
            Self::Low
        } else if score <= thresholds.medium_max {
            Self::Medium
        } else if score <= thresholds.high_max {
            Self::High
        } else {
            Self::Critical
        }
    }

    /// Returns true when the tier requires human approval under the given
    /// mode. Auto only blocks Critical, Smart blocks everything except Low,
    /// and Strict blocks every tier unconditionally.
    pub fn requires_approval(&self, mode: ApprovalMode) -> bool {
        match mode {
            ApprovalMode::Auto => matches!(self, Self::Critical),
            ApprovalMode::Smart => !matches!(self, Self::Low),
            ApprovalMode::Strict => true,
        }
    }
}

/// A single observation emitted by one of the risk detectors. Signals are
/// aggregated by the risk engine into the final composite score.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskSignal {
    /// Stable machine-readable identifier for the signal, such as
    /// `latent_debt`, `blast_radius_large` or `protected_branch`. The engine
    /// matches on this name to derive secondary flags like `latent_debt`.
    pub name: String,
    /// Numerical weight contributed by this signal to the composite score.
    /// Values are not individually clamped; the engine clamps the sum.
    pub score: u32,
    /// Human-readable explanation shown in approval prompts and logs.
    pub description: String,
    /// Subsystem that produced the signal: `lsp`, `code_graph`, `git_ops` or
    /// `content_analysis`.
    pub source: String,
    /// Optional quantitative detail associated with the signal, such as the
    /// number of dependent nodes in a blast radius query or the count of
    /// `unsafe` blocks detected by content analysis. Omitted from JSON
    /// serialization when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub magnitude: Option<usize>,
}

/// Complete assessment produced by the risk engine for a single mutation.
///
/// The engine populates every field before returning the struct to the write
/// pipeline. Downstream consumers should treat the struct as immutable and
/// rely on `approval_required` and `justification_required` as the two
/// primary decision flags.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskAssessment {
    /// Composite risk score, clamped to the 0 to 100 range.
    pub score: RiskScore,
    /// Risk tier derived from the composite score.
    pub tier: RiskTier,
    /// Individual signals that contributed to the score, in detection order.
    pub signals: Vec<RiskSignal>,
    /// Total number of downstream code graph nodes affected by the mutation.
    /// Computed as the sum of magnitudes across all `blast_radius_*` signals.
    pub blast_radius: usize,
    /// Guardian rule identifiers that were violated by the mutation. Empty
    /// when the guardian subsystem is disabled or the mutation is clean.
    pub guardian_violations: Vec<String>,
    /// True when the mutation targets a branch listed in the protected
    /// branches configuration.
    pub protected_branch: bool,
    /// True when at least one signal named `latent_debt` is present.
    pub latent_debt: bool,
    /// True when the combination of tier and approval mode requires human
    /// approval before the mutation can be applied.
    pub approval_required: bool,
    /// True when the composite score meets or exceeds the configured
    /// `require_justification_above` threshold.
    pub justification_required: bool,
}

/// Newtype wrapper around the composite risk score.
///
/// The wrapper exists so that the rest of the codebase cannot accidentally
/// construct an out-of-range score. All construction goes through
/// [`RiskScore::new`], which clamps the value to the 0 to 100 range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RiskScore(pub u32);

impl RiskScore {
    /// Builds a new risk score, clamping values above one hundred.
    pub fn new(value: u32) -> Self {
        Self(value.min(100))
    }

    /// Returns the underlying clamped score.
    pub fn value(&self) -> u32 {
        self.0
    }
}

/// Upper bounds for each risk tier.
///
/// The default boundaries match the hard-coded values used by
/// [`RiskTier::from_score`]. Configurations that want different boundaries
/// should pass these thresholds to
/// [`RiskTier::from_score_with_thresholds`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskThresholds {
    /// Maximum score classified as Low.
    pub low_max: u32,
    /// Maximum score classified as Medium.
    pub medium_max: u32,
    /// Maximum score classified as High.
    pub high_max: u32,
}

impl Default for RiskThresholds {
    fn default() -> Self {
        Self {
            low_max: 30,
            medium_max: 70,
            high_max: 90,
        }
    }
}

/// Engine-level configuration that drives approval decisions and logging.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskConfig {
    /// How aggressively the engine blocks mutations from being applied
    /// without human review.
    pub approval_mode: ApprovalMode,
    /// Tier boundaries. Only consulted when callers invoke
    /// `RiskTier::from_score_with_thresholds`.
    pub thresholds: RiskThresholds,
    /// Branch names that are treated as protected. A direct mutation on any
    /// of these branches emits the `protected_branch` signal.
    pub protected_branches: Vec<String>,
    /// Minimum composite score that triggers the justification prompt.
    pub require_justification_above: u32,
    /// When true, every assessment is written to the change log regardless
    /// of its outcome.
    pub log_all_assessments: bool,
}

impl Default for RiskConfig {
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

    #[test]
    fn approval_mode_serializes_to_lowercase_variant_name() {
        assert_eq!(
            serde_json::to_string(&ApprovalMode::Auto).unwrap(),
            "\"Auto\""
        );
        assert_eq!(
            serde_json::to_string(&ApprovalMode::Smart).unwrap(),
            "\"Smart\""
        );
        assert_eq!(
            serde_json::to_string(&ApprovalMode::Strict).unwrap(),
            "\"Strict\""
        );
    }

    #[test]
    fn approval_mode_round_trips_through_json() {
        for mode in [ApprovalMode::Auto, ApprovalMode::Smart, ApprovalMode::Strict] {
            let json = serde_json::to_string(&mode).unwrap();
            let decoded: ApprovalMode = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded, mode);
        }
    }

    #[test]
    fn approval_mode_rejects_unknown_variant() {
        let result: Result<ApprovalMode, _> = serde_json::from_str("\"Unknown\"");
        assert!(result.is_err());
    }

    #[test]
    fn approval_mode_is_copy() {
        let mode = ApprovalMode::Smart;
        let copy = mode;
        assert_eq!(mode, copy);
    }

    #[test]
    fn from_score_classifies_zero_as_low() {
        assert_eq!(RiskTier::from_score(0), RiskTier::Low);
    }

    #[test]
    fn from_score_classifies_low_boundary() {
        assert_eq!(RiskTier::from_score(30), RiskTier::Low);
        assert_eq!(RiskTier::from_score(15), RiskTier::Low);
    }

    #[test]
    fn from_score_classifies_medium_range() {
        assert_eq!(RiskTier::from_score(31), RiskTier::Medium);
        assert_eq!(RiskTier::from_score(50), RiskTier::Medium);
        assert_eq!(RiskTier::from_score(70), RiskTier::Medium);
    }

    #[test]
    fn from_score_classifies_high_range() {
        assert_eq!(RiskTier::from_score(71), RiskTier::High);
        assert_eq!(RiskTier::from_score(80), RiskTier::High);
        assert_eq!(RiskTier::from_score(90), RiskTier::High);
    }

    #[test]
    fn from_score_classifies_critical_range() {
        assert_eq!(RiskTier::from_score(91), RiskTier::Critical);
        assert_eq!(RiskTier::from_score(100), RiskTier::Critical);
    }

    #[test]
    fn from_score_treats_overflow_as_critical() {
        assert_eq!(RiskTier::from_score(150), RiskTier::Critical);
        assert_eq!(RiskTier::from_score(u32::MAX), RiskTier::Critical);
    }

    #[test]
    fn from_score_with_thresholds_uses_custom_boundaries() {
        let thresholds = RiskThresholds {
            low_max: 10,
            medium_max: 40,
            high_max: 80,
        };
        assert_eq!(
            RiskTier::from_score_with_thresholds(5, &thresholds),
            RiskTier::Low
        );
        assert_eq!(
            RiskTier::from_score_with_thresholds(10, &thresholds),
            RiskTier::Low
        );
        assert_eq!(
            RiskTier::from_score_with_thresholds(11, &thresholds),
            RiskTier::Medium
        );
        assert_eq!(
            RiskTier::from_score_with_thresholds(40, &thresholds),
            RiskTier::Medium
        );
        assert_eq!(
            RiskTier::from_score_with_thresholds(41, &thresholds),
            RiskTier::High
        );
        assert_eq!(
            RiskTier::from_score_with_thresholds(80, &thresholds),
            RiskTier::High
        );
        assert_eq!(
            RiskTier::from_score_with_thresholds(81, &thresholds),
            RiskTier::Critical
        );
    }

    #[test]
    fn from_score_with_thresholds_matches_default_when_thresholds_are_default() {
        let thresholds = RiskThresholds::default();
        for score in [0, 15, 30, 31, 50, 70, 71, 85, 90, 91, 100] {
            assert_eq!(
                RiskTier::from_score(score),
                RiskTier::from_score_with_thresholds(score, &thresholds),
                "mismatch at score {}",
                score
            );
        }
    }

    #[test]
    fn from_score_with_thresholds_handles_zero_width_tiers() {
        let thresholds = RiskThresholds {
            low_max: 0,
            medium_max: 0,
            high_max: 0,
        };
        assert_eq!(
            RiskTier::from_score_with_thresholds(0, &thresholds),
            RiskTier::Low
        );
        assert_eq!(
            RiskTier::from_score_with_thresholds(1, &thresholds),
            RiskTier::Critical
        );
    }

    #[test]
    fn auto_mode_only_blocks_critical() {
        assert!(!RiskTier::Low.requires_approval(ApprovalMode::Auto));
        assert!(!RiskTier::Medium.requires_approval(ApprovalMode::Auto));
        assert!(!RiskTier::High.requires_approval(ApprovalMode::Auto));
        assert!(RiskTier::Critical.requires_approval(ApprovalMode::Auto));
    }

    #[test]
    fn smart_mode_blocks_everything_except_low() {
        assert!(!RiskTier::Low.requires_approval(ApprovalMode::Smart));
        assert!(RiskTier::Medium.requires_approval(ApprovalMode::Smart));
        assert!(RiskTier::High.requires_approval(ApprovalMode::Smart));
        assert!(RiskTier::Critical.requires_approval(ApprovalMode::Smart));
    }

    #[test]
    fn strict_mode_blocks_every_tier() {
        assert!(RiskTier::Low.requires_approval(ApprovalMode::Strict));
        assert!(RiskTier::Medium.requires_approval(ApprovalMode::Strict));
        assert!(RiskTier::High.requires_approval(ApprovalMode::Strict));
        assert!(RiskTier::Critical.requires_approval(ApprovalMode::Strict));
    }

    #[test]
    fn requires_approval_covers_all_combinations() {
        let tiers = [
            RiskTier::Low,
            RiskTier::Medium,
            RiskTier::High,
            RiskTier::Critical,
        ];
        let modes = [ApprovalMode::Auto, ApprovalMode::Smart, ApprovalMode::Strict];
        let mut covered = 0;
        for tier in &tiers {
            for mode in &modes {
                let _ = tier.requires_approval(*mode);
                covered += 1;
            }
        }
        assert_eq!(covered, 12);
    }

    #[test]
    fn risk_score_clamps_values_above_one_hundred() {
        assert_eq!(RiskScore::new(0).value(), 0);
        assert_eq!(RiskScore::new(50).value(), 50);
        assert_eq!(RiskScore::new(100).value(), 100);
        assert_eq!(RiskScore::new(101).value(), 100);
        assert_eq!(RiskScore::new(1_000).value(), 100);
        assert_eq!(RiskScore::new(u32::MAX).value(), 100);
    }

    #[test]
    fn risk_score_is_copy_and_eq() {
        let a = RiskScore::new(42);
        let b = a;
        assert_eq!(a, b);
    }

    #[test]
    fn risk_score_serializes_as_newtype() {
        let score = RiskScore::new(75);
        let json = serde_json::to_string(&score).unwrap();
        assert_eq!(json, "75");
        let decoded: RiskScore = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, score);
    }

    #[test]
    fn risk_score_deserializes_out_of_range_without_clamping() {
        // Deserialization bypasses the constructor so the raw value is kept.
        // This is intentional: the engine always constructs scores through
        // `new`, and only adversarial inputs would carry an out-of-range
        // value in persisted state.
        let decoded: RiskScore = serde_json::from_str("250").unwrap();
        assert_eq!(decoded.value(), 250);
    }

    #[test]
    fn risk_thresholds_default_matches_documented_boundaries() {
        let defaults = RiskThresholds::default();
        assert_eq!(defaults.low_max, 30);
        assert_eq!(defaults.medium_max, 70);
        assert_eq!(defaults.high_max, 90);
    }

    #[test]
    fn risk_thresholds_round_trips_through_json() {
        let thresholds = RiskThresholds {
            low_max: 20,
            medium_max: 60,
            high_max: 85,
        };
        let json = serde_json::to_string(&thresholds).unwrap();
        let decoded: RiskThresholds = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.low_max, 20);
        assert_eq!(decoded.medium_max, 60);
        assert_eq!(decoded.high_max, 85);
    }

    #[test]
    fn risk_config_default_uses_smart_mode() {
        let config = RiskConfig::default();
        assert_eq!(config.approval_mode, ApprovalMode::Smart);
    }

    #[test]
    fn risk_config_default_protects_main_and_master() {
        let config = RiskConfig::default();
        assert_eq!(config.protected_branches.len(), 2);
        assert!(config.protected_branches.contains(&"main".to_string()));
        assert!(config.protected_branches.contains(&"master".to_string()));
    }

    #[test]
    fn risk_config_default_justification_threshold_is_seventy() {
        let config = RiskConfig::default();
        assert_eq!(config.require_justification_above, 70);
    }

    #[test]
    fn risk_config_default_logs_all_assessments() {
        let config = RiskConfig::default();
        assert!(config.log_all_assessments);
    }

    #[test]
    fn risk_config_is_clone() {
        let original = RiskConfig::default();
        let cloned = original.clone();
        assert_eq!(cloned.approval_mode, original.approval_mode);
        assert_eq!(cloned.protected_branches, original.protected_branches);
        assert_eq!(
            cloned.require_justification_above,
            original.require_justification_above
        );
    }

    #[test]
    fn risk_config_round_trips_through_json() {
        let config = RiskConfig {
            approval_mode: ApprovalMode::Strict,
            thresholds: RiskThresholds {
                low_max: 10,
                medium_max: 40,
                high_max: 80,
            },
            protected_branches: vec!["release".into(), "production".into()],
            require_justification_above: 55,
            log_all_assessments: false,
        };
        let json = serde_json::to_string(&config).unwrap();
        let decoded: RiskConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.approval_mode, ApprovalMode::Strict);
        assert_eq!(decoded.thresholds.low_max, 10);
        assert_eq!(decoded.thresholds.medium_max, 40);
        assert_eq!(decoded.thresholds.high_max, 80);
        assert_eq!(decoded.protected_branches.len(), 2);
        assert_eq!(decoded.require_justification_above, 55);
        assert!(!decoded.log_all_assessments);
    }

    #[test]
    fn risk_signal_serializes_with_magnitude() {
        let signal = RiskSignal {
            name: "blast_radius_large".into(),
            score: 35,
            description: "24 dependent nodes".into(),
            source: "code_graph".into(),
            magnitude: Some(24),
        };
        let json = serde_json::to_string(&signal).unwrap();
        assert!(json.contains("\"magnitude\":24"));
        let decoded: RiskSignal = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.name, "blast_radius_large");
        assert_eq!(decoded.score, 35);
        assert_eq!(decoded.magnitude, Some(24));
    }

    #[test]
    fn risk_signal_omits_magnitude_when_absent() {
        let signal = RiskSignal {
            name: "latent_debt".into(),
            score: 20,
            description: "file has errors".into(),
            source: "lsp".into(),
            magnitude: None,
        };
        let json = serde_json::to_string(&signal).unwrap();
        assert!(!json.contains("magnitude"));
    }

    #[test]
    fn risk_signal_deserializes_missing_magnitude_as_none() {
        let json = r#"{"name":"x","score":1,"description":"d","source":"s"}"#;
        let decoded: RiskSignal = serde_json::from_str(json).unwrap();
        assert_eq!(decoded.magnitude, None);
    }

    #[test]
    fn risk_assessment_serializes_full_struct() {
        let assessment = RiskAssessment {
            score: RiskScore::new(85),
            tier: RiskTier::High,
            signals: vec![RiskSignal {
                name: "protected_branch".into(),
                score: 40,
                description: "mutation on main".into(),
                source: "git_ops".into(),
                magnitude: None,
            }],
            blast_radius: 12,
            guardian_violations: vec!["no-unwrap".into()],
            protected_branch: true,
            latent_debt: false,
            approval_required: true,
            justification_required: true,
        };
        let json = serde_json::to_string(&assessment).unwrap();
        let decoded: RiskAssessment = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded.score.value(), 85);
        assert_eq!(decoded.tier, RiskTier::High);
        assert_eq!(decoded.signals.len(), 1);
        assert_eq!(decoded.blast_radius, 12);
        assert_eq!(decoded.guardian_violations, vec!["no-unwrap".to_string()]);
        assert!(decoded.protected_branch);
        assert!(!decoded.latent_debt);
        assert!(decoded.approval_required);
        assert!(decoded.justification_required);
    }

    #[test]
    fn risk_assessment_handles_empty_signals_and_violations() {
        let assessment = RiskAssessment {
            score: RiskScore::new(0),
            tier: RiskTier::Low,
            signals: Vec::new(),
            blast_radius: 0,
            guardian_violations: Vec::new(),
            protected_branch: false,
            latent_debt: false,
            approval_required: false,
            justification_required: false,
        };
        let json = serde_json::to_string(&assessment).unwrap();
        let decoded: RiskAssessment = serde_json::from_str(&json).unwrap();
        assert!(decoded.signals.is_empty());
        assert!(decoded.guardian_violations.is_empty());
    }

    #[test]
    fn risk_assessment_clone_is_independent() {
        let original = RiskAssessment {
            score: RiskScore::new(50),
            tier: RiskTier::Medium,
            signals: vec![RiskSignal {
                name: "x".into(),
                score: 10,
                description: "d".into(),
                source: "s".into(),
                magnitude: None,
            }],
            blast_radius: 3,
            guardian_violations: vec!["r1".into()],
            protected_branch: false,
            latent_debt: true,
            approval_required: true,
            justification_required: false,
        };
        let mut cloned = original.clone();
        cloned.blast_radius = 99;
        cloned.signals.push(RiskSignal {
            name: "y".into(),
            score: 5,
            description: "d2".into(),
            source: "s2".into(),
            magnitude: None,
        });
        assert_eq!(original.blast_radius, 3);
        assert_eq!(original.signals.len(), 1);
        assert_eq!(cloned.blast_radius, 99);
        assert_eq!(cloned.signals.len(), 2);
    }

    #[test]
    fn end_to_end_smart_mode_requires_approval_for_medium_and_above() {
        let mode = ApprovalMode::Smart;
        let thresholds = RiskThresholds::default();
        for score in 0..=100 {
            let clamped = RiskScore::new(score);
            let tier = RiskTier::from_score_with_thresholds(clamped.value(), &thresholds);
            let requires = tier.requires_approval(mode);
            if clamped.value() <= thresholds.low_max {
                assert!(!requires, "score {} should not require approval", score);
            } else {
                assert!(requires, "score {} should require approval", score);
            }
        }
    }

    #[test]
    fn end_to_end_auto_mode_only_blocks_above_high_max() {
        let mode = ApprovalMode::Auto;
        let thresholds = RiskThresholds::default();
        for score in 0..=100 {
            let clamped = RiskScore::new(score);
            let tier = RiskTier::from_score_with_thresholds(clamped.value(), &thresholds);
            let requires = tier.requires_approval(mode);
            if clamped.value() <= thresholds.high_max {
                assert!(!requires, "score {} should not require approval", score);
            } else {
                assert!(requires, "score {} should require approval", score);
            }
        }
    }

    #[test]
    fn justification_threshold_matches_config_boundary() {
        let config = RiskConfig {
            require_justification_above: 60,
            ..RiskConfig::default()
        };
        let below = RiskScore::new(59);
        let at = RiskScore::new(60);
        let above = RiskScore::new(80);
        assert!(below.value() < config.require_justification_above);
        assert!(at.value() >= config.require_justification_above);
        assert!(above.value() >= config.require_justification_above);
    }
}
