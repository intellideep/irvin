//! Feature gating for the freemium and Pro tiers.
//!
//! The gate decides which capabilities the current session can use and
//! enforces the per-session quotas for skill synthesis and healer attempts.
//! All counters are atomic so the gate can be shared across tasks without
//! locking, and the record methods reserve capacity before returning success
//! so concurrent callers can never exceed the configured limit.
use crate::error::{IrvinError, Result};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Capabilities that can be gated by the licensing subsystem.
///
/// Every variant maps to a specific engine capability. The Pro-only variants
/// are reserved for users with an active Pro license, while the remaining
/// variants are also available in the freemium tier but are protected by the
/// per-session counters maintained inside [`LicenseGate`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Feature {
    /// Multi-agent orchestration that runs several agents in parallel
    /// against the same workspace.
    Swarm,
    /// Self-directed loops that iterate on a goal until a threshold is
    /// met.
    AutonomousLoops,
    /// Automatic extraction of reusable patterns from successful runs.
    SkillSynthesis,
    /// Automatic diagnosis and repair of compilation and test errors.
    Healer,
    /// Concurrent language server sessions across several languages.
    ParallelLsp,
    /// Speculative pruning of context before compression.
    SpeculativeCompression,
    /// Dependency graph analysis over the workspace.
    GraphAnalysis,
    /// OpenTelemetry export of engine metrics and traces.
    TelemetryOTLP,
}

impl Feature {
    /// Returns true when this feature is reserved for Pro users.
    ///
    /// Swarm and AutonomousLoops are available during trial and freemium,
    /// while parallel LSP, speculative compression and OTLP telemetry are
    /// strictly Pro-only capabilities.
    #[must_use]
    pub fn is_pro_only(&self) -> bool {
        matches!(
            self,
            Self::ParallelLsp | Self::SpeculativeCompression | Self::TelemetryOTLP
        )
    }

    /// Returns the human readable name of the feature.
    #[must_use]
    pub fn name(&self) -> &'static str {
        match self {
            Self::Swarm => "Swarm",
            Self::AutonomousLoops => "AutonomousLoops",
            Self::SkillSynthesis => "SkillSynthesis",
            Self::Healer => "Healer",
            Self::ParallelLsp => "ParallelLsp",
            Self::SpeculativeCompression => "SpeculativeCompression",
            Self::GraphAnalysis => "GraphAnalysis",
            Self::TelemetryOTLP => "TelemetryOTLP",
        }
    }

    /// Returns the minimum license tier required to unlock the feature.
    #[must_use]
    pub fn required_tier(&self) -> &'static str {
        if self.is_pro_only() {
            "Pro"
        } else {
            "Freemium"
        }
    }
}

impl std::fmt::Display for Feature {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Runtime licensing gate that enforces feature availability and per-session
/// quotas for freemium users.
///
/// The gate is created once per engine instance. It stores a boolean that
/// indicates whether a Pro license is active and a pair of atomic counters
/// used to enforce the freemium quota for skill synthesis and healer
/// attempts. Counters live behind an `Arc` so the gate can be cloned cheaply
/// and moved across threads.
///
/// The public methods never block and are safe to call concurrently. The
/// quota check helpers are advisory and do not reserve capacity, so a caller
/// that needs a strict guarantee must invoke `record_skill_usage` or
/// `record_healer_attempt`, which perform the atomic reservation and roll
/// back the increment when the quota has already been exhausted.
#[derive(Debug)]
pub struct LicenseGate {
    is_pro: bool,
    max_skills: u64,
    max_healer_attempts: u64,
    max_graph_nodes: usize,
    skill_counter: Arc<AtomicU64>,
    healer_attempts: Arc<AtomicU64>,
}

impl LicenseGate {
    /// Creates a gate with the default freemium quotas.
    ///
    /// The default limits are ten skill synthesises, three healer attempts
    /// and a hundred graph nodes for non-Pro users. Pro users are not subject
    /// to any of these limits.
    #[must_use]
    pub fn new(is_pro: bool) -> Self {
        Self {
            is_pro,
            max_skills: if is_pro { u64::MAX } else { 50 },
            max_healer_attempts: if is_pro { u64::MAX } else { 10 },
            max_graph_nodes: 10_000,
            skill_counter: Arc::new(AtomicU64::new(0)),
            healer_attempts: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Replaces the default freemium quotas with custom values.
    ///
    /// This is primarily useful for tests and for embedding scenarios where
    /// the host application wants to expose a different quota to its users.
    #[must_use]
    pub fn with_limits(
        mut self,
        max_skills: u64,
        max_healer_attempts: u64,
        max_graph_nodes: usize,
    ) -> Self {
        self.max_skills = max_skills;
        self.max_healer_attempts = max_healer_attempts;
        self.max_graph_nodes = max_graph_nodes;
        self
    }

    /// Returns true when the gate was created with an active Pro license.
    #[must_use]
    pub fn is_pro(&self) -> bool {
        self.is_pro
    }

    /// Checks whether the current tier allows the given feature.
    ///
    /// Returns an error when the feature is Pro-only and the gate is running
    /// without a Pro license. Freemium features always pass this check; their
    /// quotas are validated separately through
    /// [`Self::check_feature_with_params`] and enforced by
    /// [`Self::record_skill_usage`] and [`Self::record_healer_attempt`].
    pub fn check_feature(&self, feature: Feature) -> Result<()> {
        if feature.is_pro_only() && !self.is_pro {
            return Err(IrvinError::validation(format!(
                "Feature '{}' requires {} tier",
                feature.name(),
                feature.required_tier()
            )));
        }
        Ok(())
    }

    /// Checks a feature together with the parameters needed to evaluate its
    /// freemium quota.
    ///
    /// For Pro users the extra parameters are ignored and the call always
    /// succeeds once the tier check passes. For freemium users the gate
    /// inspects the current counters and the optional node count. This method
    /// does not consume quota, it only reports whether a subsequent
    /// `record_*` call would succeed assuming no other thread consumes the
    /// same quota concurrently.
    pub fn check_feature_with_params(
        &self,
        feature: Feature,
        node_count: Option<usize>,
    ) -> Result<()> {
        self.check_feature(feature)?;
        if self.is_pro {
            return Ok(());
        }
        match feature {
            Feature::SkillSynthesis => {
                let current = self.skill_counter.load(Ordering::SeqCst);
                if current >= self.max_skills {
                    return Err(IrvinError::validation(format!(
                        "Skill synthesis quota exceeded: {}/{}",
                        current, self.max_skills
                    )));
                }
            }
            Feature::Healer => {
                let current = self.healer_attempts.load(Ordering::SeqCst);
                if current >= self.max_healer_attempts {
                    return Err(IrvinError::validation(format!(
                        "Healer attempts quota exceeded: {}/{}",
                        current, self.max_healer_attempts
                    )));
                }
            }
            Feature::GraphAnalysis => {
                if let Some(nodes) = node_count {
                    if nodes > self.max_graph_nodes {
                        return Err(IrvinError::validation(format!(
                            "Graph analysis node limit exceeded: {}/{}",
                            nodes, self.max_graph_nodes
                        )));
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Records one skill synthesis for the current session.
    ///
    /// The counter is incremented optimistically and rolled back when the
    /// freemium quota has already been exhausted, so concurrent callers can
    /// never leave the counter above the configured limit. Pro users bypass
    /// the check but the counter still advances so that telemetry and
    /// reporting keep working.
    pub fn record_skill_usage(&self) -> Result<()> {
        let current = self.skill_counter.fetch_add(1, Ordering::SeqCst);
        if !self.is_pro && current >= self.max_skills {
            self.skill_counter.fetch_sub(1, Ordering::SeqCst);
            return Err(IrvinError::validation(format!(
                "Skill synthesis quota exceeded: {}/{}",
                current, self.max_skills
            )));
        }
        Ok(())
    }

    /// Records one healer attempt for the current session.
    ///
    /// Behaves like [`Self::record_skill_usage`] but tracks the healer quota
    /// instead. Pro users are not limited, while freemium users can consume
    /// at most `max_healer_attempts` attempts before the call starts
    /// returning an error.
    pub fn record_healer_attempt(&self) -> Result<()> {
        let current = self.healer_attempts.fetch_add(1, Ordering::SeqCst);
        if !self.is_pro && current >= self.max_healer_attempts {
            self.healer_attempts.fetch_sub(1, Ordering::SeqCst);
            return Err(IrvinError::validation(format!(
                "Healer attempts quota exceeded: {}/{}",
                current, self.max_healer_attempts
            )));
        }
        Ok(())
    }

    /// Resets the healer attempts counter back to zero.
    ///
    /// This is useful when a loop finishes and the next loop should start
    /// with a fresh healer budget.
    pub fn reset_healer_attempts(&self) {
        self.healer_attempts.store(0, Ordering::SeqCst);
    }

    /// Resets the skill synthesis counter back to zero.
    pub fn reset_skill_counter(&self) {
        self.skill_counter.store(0, Ordering::SeqCst);
    }

    /// Returns the number of skill synthesises recorded so far.
    #[must_use]
    pub fn skill_count(&self) -> u64 {
        self.skill_counter.load(Ordering::SeqCst)
    }

    /// Returns the number of healer attempts recorded so far.
    #[must_use]
    pub fn healer_attempt_count(&self) -> u64 {
        self.healer_attempts.load(Ordering::SeqCst)
    }
}

impl Default for LicenseGate {
    fn default() -> Self {
        Self::new(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use std::thread;

    fn all_features() -> [Feature; 8] {
        [
            Feature::Swarm,
            Feature::AutonomousLoops,
            Feature::SkillSynthesis,
            Feature::Healer,
            Feature::ParallelLsp,
            Feature::SpeculativeCompression,
            Feature::GraphAnalysis,
            Feature::TelemetryOTLP,
        ]
    }

    fn pro_only_features() -> [Feature; 3] {
        [
            Feature::ParallelLsp,
            Feature::SpeculativeCompression,
            Feature::TelemetryOTLP,
        ]
    }

    fn freemium_features() -> [Feature; 5] {
        [
            Feature::Swarm,
            Feature::AutonomousLoops,
            Feature::SkillSynthesis,
            Feature::Healer,
            Feature::GraphAnalysis,
        ]
    }

    #[test]
    fn pro_only_classification_matches_documentation() {
        for feature in pro_only_features() {
            assert!(feature.is_pro_only(), "{feature:?} must be Pro-only");
            assert_eq!(feature.required_tier(), "Pro");
        }
        for feature in freemium_features() {
            assert!(!feature.is_pro_only(), "{feature:?} must be Freemium");
            assert_eq!(feature.required_tier(), "Freemium");
        }
    }

    #[test]
    fn feature_names_are_unique() {
        let mut names: Vec<&str> = all_features().iter().map(Feature::name).collect();
        names.sort_unstable();
        let initial = names.len();
        names.dedup();
        assert_eq!(names.len(), initial, "feature names must be unique");
    }

    #[test]
    fn feature_display_matches_name() {
        for feature in all_features() {
            assert_eq!(format!("{feature}"), feature.name());
        }
    }

    #[test]
    fn default_gate_is_freemium_with_zero_usage() {
        let gate = LicenseGate::default();
        assert!(!gate.is_pro());
        assert_eq!(gate.skill_count(), 0);
        assert_eq!(gate.healer_attempt_count(), 0);
    }

    #[test]
    fn explicit_pro_gate_reports_pro() {
        let gate = LicenseGate::new(true);
        assert!(gate.is_pro());
    }

    #[test]
    fn custom_limits_replace_the_defaults() {
        let gate = LicenseGate::new(false).with_limits(1, 2, 5);
        assert!(gate
            .check_feature_with_params(Feature::GraphAnalysis, Some(5))
            .is_ok());
        assert!(gate
            .check_feature_with_params(Feature::GraphAnalysis, Some(6))
            .is_err());
    }

    #[test]
    fn pro_gate_accepts_every_feature() {
        let gate = LicenseGate::new(true);
        for feature in all_features() {
            assert!(gate.check_feature(feature).is_ok(), "{feature:?}");
        }
    }

    #[test]
    fn freemium_gate_rejects_pro_only_features() {
        let gate = LicenseGate::new(false);
        for feature in pro_only_features() {
            let err = gate.check_feature(feature).unwrap_err();
            let rendered = err.to_string();
            assert!(rendered.contains(feature.name()));
            assert!(rendered.contains("Pro"));
        }
    }

    #[test]
    fn freemium_gate_accepts_non_pro_features() {
        let gate = LicenseGate::new(false);
        for feature in freemium_features() {
            assert!(gate.check_feature(feature).is_ok(), "{feature:?}");
        }
    }

    #[test]
    fn freemium_gate_allows_skill_usage_up_to_the_quota() {
        let gate = LicenseGate::new(false).with_limits(10, 3, 100);
        for _ in 0..10 {
            gate.record_skill_usage().expect("quota not exhausted");
        }
        assert_eq!(gate.skill_count(), 10);
        let err = gate.record_skill_usage().unwrap_err();
        assert!(err.to_string().contains("10/10"));
        assert_eq!(
            gate.skill_count(),
            10,
            "a rejected record must not advance the counter"
        );
    }

    #[test]
    fn freemium_gate_allows_healer_attempts_up_to_the_quota() {
        let gate = LicenseGate::new(false).with_limits(10, 3, 100);
        for _ in 0..3 {
            gate.record_healer_attempt().expect("quota not exhausted");
        }
        assert_eq!(gate.healer_attempt_count(), 3);
        let err = gate.record_healer_attempt().unwrap_err();
        assert!(err.to_string().contains("3/3"));
        assert_eq!(gate.healer_attempt_count(), 3);
    }

    #[test]
    fn pro_gate_does_not_enforce_skill_or_healer_quotas() {
        let gate = LicenseGate::new(true);
        for _ in 0..100 {
            gate.record_skill_usage().unwrap();
            gate.record_healer_attempt().unwrap();
        }
        assert_eq!(gate.skill_count(), 100);
        assert_eq!(gate.healer_attempt_count(), 100);
    }

    #[test]
    fn reset_helpers_restore_the_counters() {
        let gate = LicenseGate::new(false);
        for _ in 0..3 {
            gate.record_skill_usage().unwrap();
            gate.record_healer_attempt().unwrap();
        }
        gate.reset_skill_counter();
        gate.reset_healer_attempts();
        assert_eq!(gate.skill_count(), 0);
        assert_eq!(gate.healer_attempt_count(), 0);
        gate.record_skill_usage().unwrap();
        gate.record_healer_attempt().unwrap();
        assert_eq!(gate.skill_count(), 1);
        assert_eq!(gate.healer_attempt_count(), 1);
    }

    #[test]
    fn check_feature_with_params_reports_skill_quota_without_consuming() {
        let gate = LicenseGate::new(false).with_limits(10, 3, 100);
        for _ in 0..10 {
            gate.record_skill_usage().unwrap();
        }
        let err = gate
            .check_feature_with_params(Feature::SkillSynthesis, None)
            .unwrap_err();
        assert!(err.to_string().contains("Skill synthesis quota exceeded"));
        assert_eq!(gate.skill_count(), 10);
    }

    #[test]
    fn check_feature_with_params_reports_healer_quota_without_consuming() {
        let gate = LicenseGate::new(false).with_limits(10, 3, 100);
        for _ in 0..3 {
            gate.record_healer_attempt().unwrap();
        }
        let err = gate
            .check_feature_with_params(Feature::Healer, None)
            .unwrap_err();
        assert!(err.to_string().contains("Healer attempts quota exceeded"));
        assert_eq!(gate.healer_attempt_count(), 3);
    }

    #[test]
    fn check_feature_with_params_accepts_graph_analysis_below_limit() {
        let gate = LicenseGate::new(false);
        assert!(gate
            .check_feature_with_params(Feature::GraphAnalysis, Some(50))
            .is_ok());
    }

    #[test]
    fn check_feature_with_params_rejects_graph_analysis_above_limit() {
        let gate = LicenseGate::new(false).with_limits(10, 3, 100);
        let err = gate
            .check_feature_with_params(Feature::GraphAnalysis, Some(101))
            .unwrap_err();
        assert!(err
            .to_string()
            .contains("Graph analysis node limit exceeded"));
    }

    #[test]
    fn check_feature_with_params_allows_graph_analysis_without_node_count() {
        let gate = LicenseGate::new(false);
        assert!(gate
            .check_feature_with_params(Feature::GraphAnalysis, None)
            .is_ok());
    }

    #[test]
    fn check_feature_with_params_bypasses_quotas_for_pro_users() {
        let gate = LicenseGate::new(true);
        gate.record_skill_usage().unwrap();
        assert!(gate
            .check_feature_with_params(Feature::SkillSynthesis, None)
            .is_ok());
        assert!(gate
            .check_feature_with_params(Feature::Healer, None)
            .is_ok());
        assert!(gate
            .check_feature_with_params(Feature::GraphAnalysis, Some(usize::MAX))
            .is_ok());
    }

    #[test]
    fn zero_quota_rejects_every_record_call() {
        let gate = LicenseGate::new(false).with_limits(0, 0, 0);
        assert!(gate.record_skill_usage().is_err());
        assert!(gate.record_healer_attempt().is_err());
        assert_eq!(gate.skill_count(), 0);
        assert_eq!(gate.healer_attempt_count(), 0);
    }

    #[test]
    fn skill_and_healer_counters_are_independent() {
        let gate = LicenseGate::new(false);
        gate.record_skill_usage().unwrap();
        gate.record_skill_usage().unwrap();
        gate.record_healer_attempt().unwrap();
        assert_eq!(gate.skill_count(), 2);
        assert_eq!(gate.healer_attempt_count(), 1);
    }

    #[test]
    fn concurrent_skill_usage_never_exceeds_the_quota() {
        let gate = Arc::new(LicenseGate::new(false).with_limits(10, 3, 100));
        let workers = 16;
        let attempts_per_worker = 10;
        let accepted = Arc::new(AtomicU64::new(0));
        let rejected = Arc::new(AtomicU64::new(0));

        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let gate = Arc::clone(&gate);
            let accepted = Arc::clone(&accepted);
            let rejected = Arc::clone(&rejected);
            handles.push(thread::spawn(move || {
                for _ in 0..attempts_per_worker {
                    match gate.record_skill_usage() {
                        Ok(()) => {
                            accepted.fetch_add(1, Ordering::SeqCst);
                        }
                        Err(_) => {
                            rejected.fetch_add(1, Ordering::SeqCst);
                        }
                    }
                }
            }));
        }
        for handle in handles {
            handle.join().expect("worker thread panicked");
        }

        let accepted = accepted.load(Ordering::SeqCst);
        let rejected = rejected.load(Ordering::SeqCst);
        assert_eq!(accepted, 10, "exactly the configured quota must succeed");
        assert_eq!(accepted + rejected, (workers * attempts_per_worker) as u64);
        assert_eq!(gate.skill_count(), 10);
    }

    #[test]
    fn concurrent_healer_attempts_never_exceed_the_quota() {
        let gate = Arc::new(LicenseGate::new(false).with_limits(10, 3, 100));
        let workers = 16;
        let attempts_per_worker = 10;

        let mut handles = Vec::with_capacity(workers);
        for _ in 0..workers {
            let gate = Arc::clone(&gate);
            handles.push(thread::spawn(move || {
                for _ in 0..attempts_per_worker {
                    let _ = gate.record_healer_attempt();
                }
            }));
        }
        for handle in handles {
            handle.join().expect("worker thread panicked");
        }

        assert_eq!(gate.healer_attempt_count(), 3);
    }
}
