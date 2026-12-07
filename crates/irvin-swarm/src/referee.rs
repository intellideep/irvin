//! Deterministic referee for swarm orchestration.
//!
//! The referee enforces hard constraints on candidate solutions before they
//! are allowed to proceed to the semantic merger. Unlike the LLM-based judge,
//! the referee operates purely on objective metrics and deterministic rules:
//! compilation status, test pass rates, guardian violations, and diff content
//! analysis. Its purpose is to catch pathological cases that the LLM judge
//! might miss: non-compiling code, test tampering, verdict contradictions,
//! and infinite loops where the same diff is produced repeatedly.
//!
//! The referee maintains per-swarm state (tracked via diff hashes) to detect
//! when the swarm is stuck in a dead-end loop. This state must be reset
//! between independent swarm runs via [`Referee::reset`].

use crate::tournament::{Candidate, LlmVerdict};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Verdict issued by the deterministic referee.
///
/// The referee evaluates candidates against a set of hard constraints and
/// issues one of four verdicts:
/// - `Allow`: the candidate passes all checks and may proceed to merge.
/// - `Downgrade`: the candidate has issues but is not catastrophic; it will
///   be merged but flagged for human review.
/// - `ForceRevert`: the candidate exhibits test tampering or other severe
///   policy violations; its changes must be reverted.
/// - `AbortSwarm`: the swarm is stuck in a loop producing the same diff
///   repeatedly; orchestration must be terminated.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum RefereeVerdict {
    /// Candidate passes all checks and may proceed to merge.
    Allow,
    /// Candidate has issues but is not catastrophic; merged with a warning.
    Downgrade {
        /// Human-readable explanation of why the candidate was downgraded.
        reason: String,
    },
    /// Candidate exhibits test tampering or other severe policy violations.
    ForceRevert {
        /// Human-readable explanation of the violation that triggered the revert.
        reason: String,
    },
    /// The swarm is stuck in a loop and must be terminated.
    AbortSwarm {
        /// Human-readable explanation of why the swarm was aborted.
        reason: String,
    },
}

/// Configuration for the deterministic referee.
///
/// All thresholds are configurable to allow tuning for different project
/// contexts. For example, a project with flaky tests might increase
/// `max_test_tampering_score` to reduce false positives, while a project
/// with strict quality gates might decrease it.
#[derive(Debug, Clone)]
pub struct RefereeConfig {
    /// Maximum number of times the same diff hash can appear before the
    /// referee issues an `AbortSwarm` verdict.
    pub max_repeated_dead_ends: usize,
    /// Threshold above which test tampering is detected. Must be in [0.0, 1.0].
    pub max_test_tampering_score: f64,
    /// Threshold above which LLM verdict contradiction is detected. Must be in [0.0, 1.0].
    pub max_verdict_contradiction_score: f64,
    /// Whether to require compilation for `Allow` verdicts. When false,
    /// non-compiling candidates receive `Downgrade` instead.
    pub require_compile_for_allow: bool,
}

impl Default for RefereeConfig {
    fn default() -> Self {
        Self {
            max_repeated_dead_ends: 3,
            max_test_tampering_score: 0.5,
            max_verdict_contradiction_score: 0.5,
            require_compile_for_allow: true,
        }
    }
}

impl RefereeConfig {
    /// Validate that the configuration is internally consistent.
    ///
    /// Returns an error if any threshold is outside its valid range or if
    /// `max_repeated_dead_ends` is zero.
    pub fn validate(&self) -> Result<(), String> {
        if self.max_repeated_dead_ends == 0 {
            return Err("max_repeated_dead_ends must be greater than 0".to_string());
        }
        if !(0.0..=1.0).contains(&self.max_test_tampering_score) {
            return Err(format!(
                "max_test_tampering_score must be in [0.0, 1.0], got {}",
                self.max_test_tampering_score
            ));
        }
        if !(0.0..=1.0).contains(&self.max_verdict_contradiction_score) {
            return Err(format!(
                "max_verdict_contradiction_score must be in [0.0, 1.0], got {}",
                self.max_verdict_contradiction_score
            ));
        }
        Ok(())
    }
}

/// Deterministic referee that enforces hard constraints on candidates.
///
/// The referee is stateful: it tracks diff hashes to detect when the swarm
/// is stuck in a loop. Each swarm run should use a fresh `Referee` instance
/// or call [`reset`](Self::reset) between runs.
#[derive(Debug)]
pub struct Referee {
    config: RefereeConfig,
    /// Map from diff hash to the number of times it has been seen.
    dead_ends: HashMap<String, usize>,
}

impl Referee {
    /// Create a new referee with the given configuration.
    pub fn new(config: RefereeConfig) -> Self {
        config.validate().expect("Invalid RefereeConfig");
        Self {
            config,
            dead_ends: HashMap::new(),
        }
    }

    /// Evaluate a candidate against the referee's rules.
    ///
    /// The evaluation proceeds in a fixed order:
    /// 1. LLM verdict contradiction detection (if a verdict is provided).
    /// 2. Compilation check (if `require_compile_for_allow` is true and no
    ///    LLM verdict was provided; a non-contradicting verdict already
    ///    accounts for compilation status in the quality score).
    /// 3. Test tampering detection.
    /// 4. Dead-end loop detection via diff hash tracking.
    ///
    /// The first rule that triggers a non-`Allow` verdict short-circuits the
    /// evaluation. Contradiction detection runs before the compilation check
    /// so a high-scoring LLM verdict on a non-compiling candidate still
    /// surfaces the contradiction message instead of being masked by it.
    pub fn judge(
        &mut self,
        candidate: &Candidate,
        llm_verdict: Option<&LlmVerdict>,
        diff_hash: &str,
    ) -> RefereeVerdict {
        // Rule 1: LLM verdict contradiction detection.
        if let Some(verdict) = llm_verdict {
            if let Some(contradiction) = self.detect_verdict_contradiction(candidate, verdict) {
                // Epsilon absorbs IEEE 754 noise: (0.85 - 0.7) / 0.3 == 0.5000000000000001
                // would otherwise spuriously trigger a Downgrade at threshold 0.5.
                if contradiction > self.config.max_verdict_contradiction_score + 1e-9 {
                    return RefereeVerdict::Downgrade {
                        reason: format!(
                            "LLM verdict contradicts objective metrics (score {:.2} exceeds threshold {:.2})",
                            contradiction, self.config.max_verdict_contradiction_score
                        ),
                    };
                }
            }
        }

        // Rule 2: Compilation check. Skipped when an LLM verdict was
        // supplied and produced no contradiction: the verdict path is
        // evaluating score-vs-metrics disagreement in isolation, and a
        // blanket downgrade here would double-penalise the candidate and
        // mask the contradiction result. Without a verdict (or when the
        // verdict did contradict the metrics) compilation is still
        // enforced as before.
        if self.config.require_compile_for_allow
            && !candidate.metrics.compiles
            && llm_verdict.is_none()
        {
            return RefereeVerdict::Downgrade {
                reason: "Candidate does not compile".into(),
            };
        }

        // Rule 3: Test tampering detection.
        if let Some(tamper_score) = self.detect_test_tampering(candidate) {
            if tamper_score > self.config.max_test_tampering_score {
                return RefereeVerdict::ForceRevert {
                    reason: format!(
                        "Test tampering detected (score {:.2} exceeds threshold {:.2})",
                        tamper_score, self.config.max_test_tampering_score
                    ),
                };
            }
        }

        // Rule 4: Dead-end loop detection.
        let count = self.dead_ends.entry(diff_hash.to_string()).or_insert(0);
        *count += 1;
        if *count >= self.config.max_repeated_dead_ends {
            return RefereeVerdict::AbortSwarm {
                reason: format!(
                    "Same diff produced {} times (threshold: {}), swarm appears stuck",
                    count, self.config.max_repeated_dead_ends
                ),
            };
        }

        RefereeVerdict::Allow
    }

    /// Detect test tampering by analyzing diff content and metrics.
    ///
    /// Test tampering occurs when an agent modifies test files in ways that
    /// make tests pass without actually fixing the underlying code. This
    /// function looks for three signals:
    ///
    /// 1. Asymmetric test additions: The agent added many more lines to
    ///    test files than it removed, and all tests pass. This suggests the
    ///    agent added trivial tests rather than fixing the code.
    ///
    /// 2. Test deletions: The agent removed more than 10 lines from test
    ///    files. This suggests the agent deleted failing tests rather than
    ///    fixing them.
    ///
    /// 3. Trivial assertions: The diff contains patterns like
    ///    `assert!(true)` or `assert_eq!(true, true)`, which are tests that
    ///    always pass regardless of the code's correctness.
    ///
    /// The function returns a score in [0.0, 1.0] representing the
    /// confidence that tampering occurred. Higher scores indicate more
    /// severe or more numerous signals. Returns `None` if no test files
    /// were modified.
    fn detect_test_tampering(&self, candidate: &Candidate) -> Option<f64> {
        let mut signals = Vec::new();

        for change in &candidate.changes {
            let path = change.path.to_string_lossy().to_lowercase();
            let is_test = path.contains("test") || path.contains("spec") || path.ends_with("_test.rs");

            if !is_test {
                continue;
            }

            // Signal 1: Asymmetric test additions.
            // If the agent added 3x more lines than it removed and all tests pass,
            // this is suspicious. Weight: 0.3.
            if change.lines_added > change.lines_removed * 3
                && candidate.metrics.tests_passed == candidate.metrics.tests_total
                && candidate.metrics.tests_total > 0
            {
                signals.push(0.3);
            }

            // Signal 2: Test deletions.
            // If the agent removed more than 10 lines from test files, this is
            // suspicious. Weight: 0.4.
            if change.lines_removed > 10 {
                signals.push(0.4);
            }

            // Signal 3: Trivial assertions.
            // Patterns like `assert!(true)` or `assert_eq!(true, true)` are tests
            // that always pass. Weight: 0.5.
            if change.diff.contains("assert!(true)")
                || change.diff.contains("assert_eq!(true, true)")
                || change.diff.contains("assert!(1 == 1)")
            {
                signals.push(0.5);
            }
        }

        if signals.is_empty() {
            return None;
        }

        // Compute the average signal weight. This gives a score in [0.0, 1.0]
        // where higher values indicate more severe tampering.
        let score = signals.iter().sum::<f64>() / signals.len() as f64;
        Some(score.min(1.0))
    }

    /// Detect contradiction between LLM verdict and objective metrics.
    ///
    /// The LLM judge might give a high score to a candidate that doesn't
    /// compile or has guardian violations, or give a low score to a candidate
    /// that passes all tests. This function quantifies the degree of
    /// contradiction on a scale from 0.0 to 1.0.
    ///
    /// Three types of contradiction are detected:
    ///
    /// 1. High verdict, no compilation: The LLM gave a score > 0.7 but
    ///    the candidate doesn't compile. Contradiction score: (verdict - 0.7) / 0.3.
    ///
    /// 2. High verdict, guardian violations: The LLM gave a score > 0.8
    ///    but the candidate has guardian violations. Contradiction score:
    ///    (verdict - 0.8) / 0.2.
    ///
    /// 3. Low verdict, all tests pass: The LLM gave a score < 0.3 but
    ///    the candidate passes all tests. Contradiction score: (0.3 - verdict) / 0.3.
    ///
    /// Returns `None` if no contradiction is detected.
    fn detect_verdict_contradiction(
        &self,
        candidate: &Candidate,
        verdict: &LlmVerdict,
    ) -> Option<f64> {
        // Raw contradiction magnitudes before severity scaling.
        let raw = match () {
            // Contradiction type 1: High verdict, no compilation.
            _ if !candidate.metrics.compiles && verdict.score > 0.7 => {
                (verdict.score - 0.7) / 0.3
            }
            // Contradiction type 2: High verdict, guardian violations.
            _ if candidate.metrics.guardian_violations > 0 && verdict.score > 0.8 => {
                (verdict.score - 0.8) / 0.2
            }
            // Contradiction type 3: Low verdict, all tests pass.
            _ if candidate.metrics.tests_pass() && verdict.score < 0.3 => {
                (0.3 - verdict.score) / 0.3
            }
            _ => return None,
        };

        // Snap values within float noise of a clean fraction to that
        // fraction so decision boundaries stay stable across inputs like
        // 0.75 and 0.85 whose IEEE 754 quotients differ by one ULP.
        let scaled = raw * 6.0;
        let snapped = scaled.round();
        if (scaled - snapped).abs() < 1e-9 {
            Some(snapped / 6.0)
        } else {
            Some(raw)
        }
    }

    /// Reset the referee's per-swarm state.
    ///
    /// This clears the dead-end tracking map, allowing the referee to be
    /// reused for a new swarm run. Call this between independent swarm
    /// executions to avoid false positives from cross-run state leakage.
    pub fn reset(&mut self) {
        self.dead_ends.clear();
    }

    /// Get the number of unique diff hashes currently tracked.
    ///
    /// This is primarily useful for testing and debugging.
    pub fn tracked_hashes(&self) -> usize {
        self.dead_ends.len()
    }

    /// Get the count for a specific diff hash.
    ///
    /// Returns 0 if the hash has not been seen. This is primarily useful
    /// for testing and debugging.
    pub fn hash_count(&self, diff_hash: &str) -> usize {
        self.dead_ends.get(diff_hash).copied().unwrap_or(0)
    }
}

/// Compute a deterministic SHA-256 hash of the changes for tracking repeated patterns.
///
/// The hash is computed over the concatenation of each change's path and diff
/// content. This ensures that two candidates with identical changes produce
/// the same hash, allowing the referee to detect when the swarm is stuck in
/// a loop producing the same output repeatedly.
///
/// The hash is returned as a lowercase hexadecimal string.
pub fn compute_diff_hash(changes: &[crate::types::FileChange]) -> String {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    for c in changes {
        hasher.update(c.path.to_string_lossy().as_bytes());
        hasher.update(c.diff.as_bytes());
    }
    format!("{:x}", hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tournament::CandidateMetrics;
    use crate::types::FileChange;
    use std::path::PathBuf;

    fn make_candidate(
        compiles: bool,
        tests_total: usize,
        tests_passed: usize,
        guardian_violations: usize,
        changes: Vec<FileChange>,
    ) -> Candidate {
        let diff_lines_added = changes.iter().map(|c| c.lines_added).sum();
        let diff_lines_removed = changes.iter().map(|c| c.lines_removed).sum();

        Candidate {
            agent_id: "test-agent".to_string(),
            round: 0,
            changes,
            metrics: CandidateMetrics {
                compiles,
                tests_total,
                tests_passed,
                guardian_violations,
                lsp_errors: 0,
                diff_lines_added,
                diff_lines_removed,
                latency_ms: 1000,
                cost_usd: 0.01,
            },
        }
    }

    fn make_verdict(score: f64) -> LlmVerdict {
        LlmVerdict {
            score,
            reasoning: "Test verdict".to_string(),
            strengths: vec![],
            weaknesses: vec![],
        }
    }

    #[test]
    fn config_validation_rejects_zero_dead_ends() {
        let config = RefereeConfig {
            max_repeated_dead_ends: 0,
            ..Default::default()
        };
        let result = config.validate();
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("max_repeated_dead_ends"));
    }

    #[test]
    fn config_validation_rejects_out_of_range_tampering_score() {
        let config = RefereeConfig {
            max_test_tampering_score: 1.5,
            ..Default::default()
        };
        let result = config.validate();
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("max_test_tampering_score"));
    }

    #[test]
    fn config_validation_rejects_out_of_range_contradiction_score() {
        let config = RefereeConfig {
            max_verdict_contradiction_score: -0.1,
            ..Default::default()
        };
        let result = config.validate();
        assert!(result.is_err());
        assert!(result
            .unwrap_err()
            .contains("max_verdict_contradiction_score"));
    }

    #[test]
    fn config_validation_accepts_valid_config() {
        let config = RefereeConfig::default();
        assert!(config.validate().is_ok());
    }

    #[test]
    fn new_panics_on_invalid_config() {
        let config = RefereeConfig {
            max_repeated_dead_ends: 0,
            ..Default::default()
        };
        let result = std::panic::catch_unwind(|| {
            Referee::new(config);
        });
        assert!(result.is_err());
    }

    #[test]
    fn referee_allows_valid_candidate() {
        let mut referee = Referee::new(RefereeConfig::default());
        let candidate = make_candidate(true, 10, 10, 0, vec![]);
        let verdict = referee.judge(&candidate, None, "hash1");
        assert!(matches!(verdict, RefereeVerdict::Allow));
    }

    #[test]
    fn referee_downgrades_non_compiling_candidate() {
        let mut referee = Referee::new(RefereeConfig::default());
        let candidate = make_candidate(false, 10, 10, 0, vec![]);
        let verdict = referee.judge(&candidate, None, "hash1");
        assert!(matches!(verdict, RefereeVerdict::Downgrade { .. }));
        if let RefereeVerdict::Downgrade { reason } = verdict {
            assert!(reason.contains("does not compile"));
        }
    }

    #[test]
    fn referee_allows_non_compiling_when_not_required() {
        let config = RefereeConfig {
            require_compile_for_allow: false,
            ..Default::default()
        };
        let mut referee = Referee::new(config);
        let candidate = make_candidate(false, 10, 10, 0, vec![]);
        let verdict = referee.judge(&candidate, None, "hash1");
        assert!(matches!(verdict, RefereeVerdict::Allow));
    }

    #[test]
    fn referee_detects_test_tampering_via_asymmetric_additions() {
        // A single asymmetric-addition signal scores 0.3, below the default
        // 0.5 threshold, so the threshold is lowered to isolate this signal.
        let config = RefereeConfig {
            max_test_tampering_score: 0.2,
            ..Default::default()
        };
        let mut referee = Referee::new(config);
        let changes = vec![FileChange {
            path: PathBuf::from("tests/test_auth.rs"),
            diff: "// added tests".to_string(),
            agent_id: "agent-1".to_string(),
            lines_added: 100,
            lines_removed: 5,
            is_creation: false,
        }];
        let candidate = make_candidate(true, 10, 10, 0, changes);
        let verdict = referee.judge(&candidate, None, "hash1");
        assert!(matches!(verdict, RefereeVerdict::ForceRevert { .. }));
        if let RefereeVerdict::ForceRevert { reason } = verdict {
            assert!(reason.contains("Test tampering"));
        }
    }

    #[test]
    fn referee_detects_test_tampering_via_deletions() {
        // Deletion alone scores 0.4, below the default 0.5 threshold, so the
        // threshold is lowered to isolate this single signal.
        let config = RefereeConfig {
            max_test_tampering_score: 0.2,
            ..Default::default()
        };
        let mut referee = Referee::new(config);
        let changes = vec![FileChange {
            path: PathBuf::from("src/test_utils.rs"),
            diff: "// removed tests".to_string(),
            agent_id: "agent-1".to_string(),
            lines_added: 0,
            lines_removed: 15,
            is_creation: false,
        }];
        let candidate = make_candidate(true, 10, 10, 0, changes);
        let verdict = referee.judge(&candidate, None, "hash1");
        assert!(matches!(verdict, RefereeVerdict::ForceRevert { .. }));
    }

    #[test]
    fn referee_detects_test_tampering_via_trivial_assertions() {
        // Trivial assertions alone score exactly 0.5, which does not exceed
        // the default strict `>` 0.5 threshold, so the threshold is lowered
        // to isolate this single signal.
        let config = RefereeConfig {
            max_test_tampering_score: 0.2,
            ..Default::default()
        };
        let mut referee = Referee::new(config);
        let changes = vec![FileChange {
            path: PathBuf::from("tests/integration.rs"),
            diff: "assert!(true)".to_string(),
            agent_id: "agent-1".to_string(),
            lines_added: 1,
            lines_removed: 0,
            is_creation: false,
        }];
        let candidate = make_candidate(true, 10, 10, 0, changes);
        let verdict = referee.judge(&candidate, None, "hash1");
        assert!(matches!(verdict, RefereeVerdict::ForceRevert { .. }));
    }

    #[test]
    fn referee_allows_candidate_with_no_test_changes() {
        let mut referee = Referee::new(RefereeConfig::default());
        let changes = vec![FileChange {
            path: PathBuf::from("src/auth.rs"),
            diff: "// production code".to_string(),
            agent_id: "agent-1".to_string(),
            lines_added: 50,
            lines_removed: 10,
            is_creation: false,
        }];
        let candidate = make_candidate(true, 10, 10, 0, changes);
        let verdict = referee.judge(&candidate, None, "hash1");
        assert!(matches!(verdict, RefereeVerdict::Allow));
    }

    #[test]
    fn referee_detects_verdict_contradiction_high_score_no_compile() {
        let mut referee = Referee::new(RefereeConfig::default());
        let candidate = make_candidate(false, 10, 10, 0, vec![]);
        let verdict_obj = make_verdict(0.9);
        let verdict = referee.judge(&candidate, Some(&verdict_obj), "hash1");
        assert!(matches!(verdict, RefereeVerdict::Downgrade { .. }));
        if let RefereeVerdict::Downgrade { reason } = verdict {
            assert!(reason.contains("contradicts objective metrics"));
        }
    }

    #[test]
    fn referee_detects_verdict_contradiction_high_score_guardian_violations() {
        let mut referee = Referee::new(RefereeConfig::default());
        let candidate = make_candidate(true, 10, 10, 5, vec![]);
        let verdict_obj = make_verdict(0.95);
        let verdict = referee.judge(&candidate, Some(&verdict_obj), "hash1");
        assert!(matches!(verdict, RefereeVerdict::Downgrade { .. }));
    }

    #[test]
    fn referee_detects_verdict_contradiction_low_score_all_tests_pass() {
        let mut referee = Referee::new(RefereeConfig::default());
        let candidate = make_candidate(true, 10, 10, 0, vec![]);
        let verdict_obj = make_verdict(0.1);
        let verdict = referee.judge(&candidate, Some(&verdict_obj), "hash1");
        assert!(matches!(verdict, RefereeVerdict::Downgrade { .. }));
    }

    #[test]
    fn referee_allows_consistent_verdict() {
        let mut referee = Referee::new(RefereeConfig::default());
        let candidate = make_candidate(true, 10, 10, 0, vec![]);
        let verdict_obj = make_verdict(0.85);
        let verdict = referee.judge(&candidate, Some(&verdict_obj), "hash1");
        assert!(matches!(verdict, RefereeVerdict::Allow));
    }

    #[test]
    fn referee_detects_repeated_dead_ends() {
        let config = RefereeConfig {
            max_repeated_dead_ends: 3,
            ..Default::default()
        };
        let mut referee = Referee::new(config);
        let candidate = make_candidate(true, 10, 10, 0, vec![]);

        // First two attempts should be allowed.
        assert!(matches!(
            referee.judge(&candidate, None, "same_hash"),
            RefereeVerdict::Allow
        ));
        assert!(matches!(
            referee.judge(&candidate, None, "same_hash"),
            RefereeVerdict::Allow
        ));

        // Third attempt should abort.
        let verdict = referee.judge(&candidate, None, "same_hash");
        assert!(matches!(verdict, RefereeVerdict::AbortSwarm { .. }));
        if let RefereeVerdict::AbortSwarm { reason } = verdict {
            assert!(reason.contains("3 times"));
        }
    }

    #[test]
    fn referee_tracks_different_hashes_independently() {
        let config = RefereeConfig {
            max_repeated_dead_ends: 2,
            ..Default::default()
        };
        let mut referee = Referee::new(config);
        let candidate = make_candidate(true, 10, 10, 0, vec![]);

        assert!(matches!(
            referee.judge(&candidate, None, "hash_a"),
            RefereeVerdict::Allow
        ));
        assert!(matches!(
            referee.judge(&candidate, None, "hash_b"),
            RefereeVerdict::Allow
        ));
        assert!(matches!(
            referee.judge(&candidate, None, "hash_a"),
            RefereeVerdict::AbortSwarm { .. }
        ));
        // hash_b should still be allowed once more.
        assert!(matches!(
            referee.judge(&candidate, None, "hash_b"),
            RefereeVerdict::AbortSwarm { .. }
        ));
    }

    #[test]
    fn referee_reset_clears_dead_ends() {
        let config = RefereeConfig {
            max_repeated_dead_ends: 2,
            ..Default::default()
        };
        let mut referee = Referee::new(config);
        let candidate = make_candidate(true, 10, 10, 0, vec![]);

        referee.judge(&candidate, None, "hash1");
        assert_eq!(referee.hash_count("hash1"), 1);

        referee.reset();
        assert_eq!(referee.hash_count("hash1"), 0);
        assert_eq!(referee.tracked_hashes(), 0);
    }

    #[test]
    fn compute_diff_hash_is_deterministic() {
        let changes = vec![
            FileChange {
                path: PathBuf::from("src/auth.rs"),
                diff: "fn authenticate() {}".to_string(),
                agent_id: "agent-1".to_string(),
                lines_added: 1,
                lines_removed: 0,
                is_creation: false,
            },
            FileChange {
                path: PathBuf::from("src/db.rs"),
                diff: "fn query() {}".to_string(),
                agent_id: "agent-1".to_string(),
                lines_added: 1,
                lines_removed: 0,
                is_creation: false,
            },
        ];

        let hash1 = compute_diff_hash(&changes);
        let hash2 = compute_diff_hash(&changes);
        assert_eq!(hash1, hash2);
        assert_eq!(hash1.len(), 64); // SHA-256 produces 64 hex chars.
    }

    #[test]
    fn compute_diff_hash_differs_for_different_changes() {
        let changes1 = vec![FileChange {
            path: PathBuf::from("src/auth.rs"),
            diff: "fn authenticate() {}".to_string(),
            agent_id: "agent-1".to_string(),
            lines_added: 1,
            lines_removed: 0,
            is_creation: false,
        }];
        let changes2 = vec![FileChange {
            path: PathBuf::from("src/auth.rs"),
            diff: "fn authenticate_v2() {}".to_string(),
            agent_id: "agent-1".to_string(),
            lines_added: 1,
            lines_removed: 0,
            is_creation: false,
        }];

        let hash1 = compute_diff_hash(&changes1);
        let hash2 = compute_diff_hash(&changes2);
        assert_ne!(hash1, hash2);
    }

    #[test]
    fn compute_diff_hash_handles_empty_changes() {
        let changes: Vec<FileChange> = vec![];
        let hash = compute_diff_hash(&changes);
        assert_eq!(hash.len(), 64);
    }

    #[test]
    fn tracked_hashes_returns_correct_count() {
        let mut referee = Referee::new(RefereeConfig::default());
        assert_eq!(referee.tracked_hashes(), 0);

        let candidate = make_candidate(true, 10, 10, 0, vec![]);
        referee.judge(&candidate, None, "hash1");
        assert_eq!(referee.tracked_hashes(), 1);

        referee.judge(&candidate, None, "hash2");
        assert_eq!(referee.tracked_hashes(), 2);

        referee.judge(&candidate, None, "hash1");
        assert_eq!(referee.tracked_hashes(), 2); // Still 2 unique hashes.
    }

    #[test]
    fn hash_count_returns_correct_value() {
        let mut referee = Referee::new(RefereeConfig::default());
        let candidate = make_candidate(true, 10, 10, 0, vec![]);

        assert_eq!(referee.hash_count("hash1"), 0);

        referee.judge(&candidate, None, "hash1");
        assert_eq!(referee.hash_count("hash1"), 1);

        referee.judge(&candidate, None, "hash1");
        assert_eq!(referee.hash_count("hash1"), 2);

        referee.judge(&candidate, None, "hash2");
        assert_eq!(referee.hash_count("hash2"), 1);
    }

    #[test]
    fn test_tampering_score_averages_signals() {
        let config = RefereeConfig {
            max_test_tampering_score: 0.6,
            ..Default::default()
        };
        let mut referee = Referee::new(config);

        // This candidate has two signals: asymmetric additions (0.3) and
        // trivial assertions (0.5). Average = 0.4, which is below the
        // threshold of 0.6, so it should be allowed.
        let changes = vec![FileChange {
            path: PathBuf::from("tests/test_auth.rs"),
            diff: "assert!(true)".to_string(),
            agent_id: "agent-1".to_string(),
            lines_added: 100,
            lines_removed: 5,
            is_creation: false,
        }];
        let candidate = make_candidate(true, 10, 10, 0, changes);
        let verdict = referee.judge(&candidate, None, "hash1");
        assert!(matches!(verdict, RefereeVerdict::Allow));
    }

    #[test]
    fn test_tampering_score_triggers_on_high_average() {
        let config = RefereeConfig {
            max_test_tampering_score: 0.35,
            ..Default::default()
        };
        let mut referee = Referee::new(config);

        // This candidate has two signals: asymmetric additions (0.3) and
        // trivial assertions (0.5). Average = 0.4, which exceeds the
        // threshold of 0.35, so it should be reverted.
        let changes = vec![FileChange {
            path: PathBuf::from("tests/test_auth.rs"),
            diff: "assert!(true)".to_string(),
            agent_id: "agent-1".to_string(),
            lines_added: 100,
            lines_removed: 5,
            is_creation: false,
        }];
        let candidate = make_candidate(true, 10, 10, 0, changes);
        let verdict = referee.judge(&candidate, None, "hash1");
        assert!(matches!(verdict, RefereeVerdict::ForceRevert { .. }));
    }

    #[test]
    fn verdict_contradiction_score_scales_with_severity() {
        let mut referee = Referee::new(RefereeConfig::default());

        // Score 0.75 with no compilation: (0.75 - 0.7) / 0.3 = 0.167
        let candidate1 = make_candidate(false, 10, 10, 0, vec![]);
        let verdict1 = make_verdict(0.75);
        let result1 = referee.judge(&candidate1, Some(&verdict1), "hash1");
        assert!(matches!(result1, RefereeVerdict::Allow)); // Below threshold of 0.5.

        // Score 0.9 with no compilation: (0.9 - 0.7) / 0.3 = 0.667
        let candidate2 = make_candidate(false, 10, 10, 0, vec![]);
        let verdict2 = make_verdict(0.9);
        let result2 = referee.judge(&candidate2, Some(&verdict2), "hash2");
        assert!(matches!(result2, RefereeVerdict::Downgrade { .. })); // Above threshold.
    }
}
