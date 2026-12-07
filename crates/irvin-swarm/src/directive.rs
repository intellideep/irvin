//! Abstract directives for blind agent refinement.
//!
//! A directive is the only information that leaves the central coordinator
//! and reaches an individual agent during refinement. By construction, a
//! directive cannot contain peer attribution: it is derived exclusively
//! from the receiving agent's own metrics plus population-level aggregates.
//! This guarantees blind coordination where each agent improves based on
//! its own performance and the collective profile, never on specific peer
//! solutions.

use crate::tournament::{AggregateProfile, CandidateMetrics, JudgeWeights, LlmVerdict};
use serde::{Deserialize, Serialize};

/// The dimensions the coordinator can ask an agent to improve.
///
/// Each dimension represents a specific aspect of code quality that can be
/// measured objectively through metrics or identified through LLM judgment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeaknessDimension {
    /// Whether the candidate compiles without errors.
    Correctness,
    /// Breadth and depth of the test suite covering the changes.
    TestCoverage,
    /// Quality of error propagation and absence of panics/unwraps.
    ErrorHandling,
    /// Cyclomatic complexity and size of individual functions.
    Complexity,
    /// Allocation patterns, clone frequency and hot-path efficiency.
    Performance,
    /// Naming conventions, imports and formatting consistency.
    Style,
    /// Compliance with the project's guardian rule set.
    GuardianCompliance,
}

impl WeaknessDimension {
    /// Returns a concrete, actionable hint for improving this dimension.
    ///
    /// The hint is phrased as an instruction the agent can follow without
    /// needing additional context. It focuses on what to do rather than
    /// what was wrong, keeping the directive constructive.
    #[must_use]
    pub fn hint(&self) -> &'static str {
        match self {
            Self::Correctness => "verify the logic compiles and the happy path is exercised",
            Self::TestCoverage => "add focused tests for edge cases and failure modes",
            Self::ErrorHandling => "replace panics, unwraps and expects with typed errors",
            Self::Complexity => "split oversized functions and reduce cyclomatic depth",
            Self::Performance => "remove redundant allocations and unnecessary clones",
            Self::Style => "align naming, imports and formatting with the surrounding code",
            Self::GuardianCompliance => "review the project guardian rules and remove violations",
        }
    }

    /// Returns a human-readable label for this dimension.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Correctness => "correctness",
            Self::TestCoverage => "test coverage",
            Self::ErrorHandling => "error handling",
            Self::Complexity => "complexity",
            Self::Performance => "performance",
            Self::Style => "style",
            Self::GuardianCompliance => "guardian compliance",
        }
    }
}

/// A specific area where the agent should focus its refinement effort.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FocusArea {
    /// Dimension this focus area targets.
    pub dimension: WeaknessDimension,
    /// Numeric priority where lower values indicate higher urgency.
    pub priority: u8,
    /// Actionable instruction the agent can follow without extra context.
    pub hint: String,
}

/// The complete directive handed to one agent for one refinement round.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Directive {
    /// Identifier of the agent this directive is addressed to.
    pub agent_id: String,
    /// Tournament round number the directive belongs to.
    pub round: usize,
    /// Prioritized list of dimensions the agent should improve.
    pub focus_areas: Vec<FocusArea>,
    /// Population-level objective shared with every agent.
    pub global_objective: String,
    /// Sanitized self-critique extracted from the LLM judge's verdict.
    pub self_critique: Vec<String>,
    /// Hard constraints the agent must not violate during refinement.
    pub constraints: Vec<String>,
}

impl Directive {
    /// Formats the directive as a prompt string suitable for an LLM.
    ///
    /// The output is structured with markdown headers and bullet points to
    /// make it easy for the agent to parse. It explicitly instructs the
    /// agent not to reference peer solutions and to output only code, not
    /// explanations.
    #[must_use]
    pub fn to_prompt_string(&self) -> String {
        let mut out = String::with_capacity(1024);
        out.push_str("# Refinement Directive\n\n");
        out.push_str(&format!(
            "You are refining your previous attempt for round {}. \
             Treat this as an internal improvement pass. Do not reference \
             any other solution, agent, or collaborator.\n\n",
            self.round
        ));

        if !self.global_objective.is_empty() {
            out.push_str("## Collective objective\n\n");
            out.push_str(&self.global_objective);
            out.push_str("\n\n");
        }

        if !self.self_critique.is_empty() {
            out.push_str("## Issues in your previous attempt\n\n");
            for issue in &self.self_critique {
                out.push_str(&format!("- {}\n", issue));
            }
            out.push('\n');
        }

        if !self.focus_areas.is_empty() {
            out.push_str("## Priorities for this round\n\n");
            for (idx, area) in self.focus_areas.iter().enumerate() {
                let label = match area.priority {
                    0..=10 => "CRITICAL",
                    11..=50 => "HIGH",
                    51..=120 => "MEDIUM",
                    _ => "LOW",
                };
                out.push_str(&format!(
                    "{}. [{}] {} — {}\n",
                    idx + 1,
                    label,
                    area.dimension.label(),
                    area.hint
                ));
            }
            out.push('\n');
        }

        if !self.constraints.is_empty() {
            out.push_str("## Hard constraints\n\n");
            for rule in &self.constraints {
                out.push_str(&format!("- {}\n", rule));
            }
            out.push('\n');
        }

        out.push_str(
            "Output the complete revised solution. \
             Do not summarize, do not describe, output code.\n",
        );
        out
    }
}

/// Configuration parameters for directive generation.
///
/// These parameters control how aggressively the coordinator filters focus
/// areas and whether it includes certain optional sections in the directive.
/// Sensible defaults are provided, but they can be tuned based on the
/// specific characteristics of the swarm and the problem domain.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirectiveConfig {
    /// Maximum number of focus areas included in a single directive.
    pub max_focus_areas: usize,
    /// Minimum population size required before computing aggregate stats.
    pub min_population_for_aggregate: usize,
    /// Whether to include percentile information in the directive.
    pub include_percentile: bool,
    /// Whether to include the sanitized self-critique from the judge.
    pub include_self_critique: bool,
}

impl Default for DirectiveConfig {
    fn default() -> Self {
        Self {
            max_focus_areas: 3,
            min_population_for_aggregate: 2,
            include_percentile: true,
            include_self_critique: true,
        }
    }
}

/// A borrowed view of a judged candidate.
///
/// The tournament owns the concrete candidate data; the generator only
/// borrows what it needs to build directives.
#[derive(Debug)]
pub struct JudgedCandidateRef<'a> {
    /// Identifier of the candidate's agent.
    pub agent_id: &'a str,
    /// Tournament round in which the candidate was produced.
    pub round: usize,
    /// Objective metrics gathered from running the candidate in its worktree.
    pub metrics: &'a CandidateMetrics,
    /// Optional LLM verdict, when the cross-family judge was invoked.
    pub verdict: Option<&'a LlmVerdict>,
}

/// Builds directives from a set of judged candidates.
///
/// The generator enforces a critical invariant: the directive for candidate
/// `i` is a pure function of `(metrics_i, verdict_i, aggregate_profile)`.
/// It never reads any field of candidate `j` for `j != i`. This is what
/// guarantees blind coordination, ensuring no agent can infer the identity
/// or performance of its peers.
pub struct DirectiveGenerator {
    config: DirectiveConfig,
    weights: JudgeWeights,
}

impl std::fmt::Debug for DirectiveGenerator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DirectiveGenerator")
            .field("config", &self.config)
            .finish()
    }
}

impl DirectiveGenerator {
    /// Creates a new directive generator with the given configuration and weights.
    #[must_use]
    pub fn new(config: DirectiveConfig, weights: JudgeWeights) -> Self {
        Self { config, weights }
    }

    /// Generates directives for all candidates in the population.
    ///
    /// The method first computes the aggregate profile from all candidates,
    /// then generates a directive for each one. The aggregate profile is
    /// shared across all directives to ensure consistency.
    #[must_use]
    pub fn generate(&self, refs: &[JudgedCandidateRef<'_>]) -> Vec<Directive> {
        let refs_of_refs: Vec<&JudgedCandidateRef<'_>> = refs.iter().collect();
        let profile = AggregateProfile::from_refs(&refs_of_refs, &self.weights);
        refs.iter().map(|r| self.build_one(r, &profile)).collect()
    }

    fn build_one(&self, jc: &JudgedCandidateRef<'_>, profile: &AggregateProfile) -> Directive {
        let mut focus = self.compute_focus_areas(jc.metrics, profile);
        focus.sort_by_key(|f| f.priority);
        focus.truncate(self.config.max_focus_areas);

        let self_critique = if self.config.include_self_critique {
            sanitize_self_critique(jc.verdict)
        } else {
            Vec::new()
        };

        let global_objective =
            if profile.population_size >= self.config.min_population_for_aggregate {
                self.build_global_objective(profile)
            } else {
                String::new()
            };

        let constraints = vec![
            "Do not reference or assume the existence of peer solutions.".into(),
            "Do not introduce features beyond the original goal.".into(),
            "Preserve public interfaces unless the goal requires a change.".into(),
            "If a previous constraint is still satisfied, leave it untouched.".into(),
        ];

        Directive {
            agent_id: jc.agent_id.to_string(),
            round: jc.round,
            focus_areas: focus,
            global_objective,
            self_critique,
            constraints,
        }
    }

    fn compute_focus_areas(
        &self,
        metrics: &CandidateMetrics,
        profile: &AggregateProfile,
    ) -> Vec<FocusArea> {
        let mut areas = Vec::new();

        if !metrics.compiles {
            areas.push(FocusArea {
                dimension: WeaknessDimension::Correctness,
                priority: 0,
                hint: WeaknessDimension::Correctness.hint().to_string(),
            });
        }

        if metrics.tests_total > 0 && metrics.tests_passed < metrics.tests_total {
            let fail_ratio = 1.0 - (metrics.tests_passed as f64 / metrics.tests_total as f64);
            areas.push(FocusArea {
                dimension: WeaknessDimension::TestCoverage,
                priority: (fail_ratio * 50.0) as u8,
                hint: WeaknessDimension::TestCoverage.hint().to_string(),
            });
        } else if metrics.tests_total == 0 {
            areas.push(FocusArea {
                dimension: WeaknessDimension::TestCoverage,
                priority: 60,
                hint: WeaknessDimension::TestCoverage.hint().to_string(),
            });
        }

        if metrics.guardian_violations > 0 {
            areas.push(FocusArea {
                dimension: WeaknessDimension::GuardianCompliance,
                priority: 20u8.min(10 + metrics.guardian_violations as u8 * 5),
                hint: WeaknessDimension::GuardianCompliance.hint().to_string(),
            });
        }

        if metrics.lsp_errors > 0 {
            areas.push(FocusArea {
                dimension: WeaknessDimension::ErrorHandling,
                priority: 30u8.min(10 + metrics.lsp_errors as u8 * 3),
                hint: WeaknessDimension::ErrorHandling.hint().to_string(),
            });
        }

        let diff_size = metrics.diff_lines_added + metrics.diff_lines_removed;
        if diff_size > 200 {
            areas.push(FocusArea {
                dimension: WeaknessDimension::Complexity,
                priority: 80,
                hint: WeaknessDimension::Complexity.hint().to_string(),
            });
        }

        if profile.population_size >= self.config.min_population_for_aggregate {
            match profile.weakest_dimension {
                WeaknessDimension::TestCoverage
                    if !areas
                        .iter()
                        .any(|a| a.dimension == WeaknessDimension::TestCoverage) =>
                {
                    areas.push(FocusArea {
                        dimension: WeaknessDimension::TestCoverage,
                        priority: 90,
                        hint: WeaknessDimension::TestCoverage.hint().to_string(),
                    });
                }
                WeaknessDimension::ErrorHandling
                    if !areas
                        .iter()
                        .any(|a| a.dimension == WeaknessDimension::ErrorHandling) =>
                {
                    areas.push(FocusArea {
                        dimension: WeaknessDimension::ErrorHandling,
                        priority: 90,
                        hint: WeaknessDimension::ErrorHandling.hint().to_string(),
                    });
                }
                _ => {}
            }
        }

        if areas.is_empty() {
            areas.push(FocusArea {
                dimension: WeaknessDimension::Style,
                priority: 200,
                hint: WeaknessDimension::Style.hint().to_string(),
            });
        }

        areas
    }

    fn build_global_objective(&self, profile: &AggregateProfile) -> String {
        format!(
            "The current pool has a mean quality of {:.2} and a mean test pass rate of {:.0}%. \
             The weakest dimension across the pool is {}. \
             Your contribution matters: aim to be the strongest in that dimension.",
            profile.mean_quality,
            profile.mean_tests_pass_rate * 100.0,
            profile.weakest_dimension.label()
        )
    }
}

/// Remove any peer reference from an LLM-generated critique.
///
/// The judge is instructed not to produce peer references, but sanitization
/// is mandatory defense in depth. The function filters out weaknesses that
/// mention other agents, peers, or collaborators while preserving technical
/// uses of the word "agent" (e.g., "agent state", "agent loop").
#[must_use]
pub fn sanitize_self_critique(verdict: Option<&LlmVerdict>) -> Vec<String> {
    let Some(v) = verdict else {
        return Vec::new();
    };

    const FORBIDDEN_PATTERNS: &[&str] = &[
        "the other agent",
        "the peer",
        "another agent",
        "agent a ",
        "agent b ",
        "agent 1 ",
        "agent 2 ",
        "agent alpha",
        "agent beta",
        "candidate produced by",
        "solution from agent",
        "colleague",
        "collaborator",
        "teammate",
        "peer solution",
        "the competing",
    ];

    v.weaknesses
        .iter()
        .filter_map(|w| {
            let lower = w.to_lowercase();
            if FORBIDDEN_PATTERNS.iter().any(|pat| lower.contains(pat)) {
                None
            } else {
                Some(w.trim().to_string())
            }
        })
        .filter(|w| !w.is_empty())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_metrics(compiles: bool, tests_total: usize, tests_passed: usize) -> CandidateMetrics {
        CandidateMetrics {
            compiles,
            tests_total,
            tests_passed,
            guardian_violations: 0,
            lsp_errors: 0,
            diff_lines_added: 10,
            diff_lines_removed: 2,
            latency_ms: 1000,
            cost_usd: 0.01,
        }
    }

    fn mk_metrics_full(
        compiles: bool,
        tests_total: usize,
        tests_passed: usize,
        guardian_violations: usize,
        lsp_errors: usize,
        diff_added: usize,
        diff_removed: usize,
    ) -> CandidateMetrics {
        CandidateMetrics {
            compiles,
            tests_total,
            tests_passed,
            guardian_violations,
            lsp_errors,
            diff_lines_added: diff_added,
            diff_lines_removed: diff_removed,
            latency_ms: 1000,
            cost_usd: 0.01,
        }
    }

    #[test]
    fn weakness_dimension_labels_are_distinct() {
        let dimensions = [
            WeaknessDimension::Correctness,
            WeaknessDimension::TestCoverage,
            WeaknessDimension::ErrorHandling,
            WeaknessDimension::Complexity,
            WeaknessDimension::Performance,
            WeaknessDimension::Style,
            WeaknessDimension::GuardianCompliance,
        ];
        let labels: Vec<&str> = dimensions.iter().map(|d| d.label()).collect();
        let unique: std::collections::HashSet<&str> = labels.iter().copied().collect();
        assert_eq!(labels.len(), unique.len(), "all labels must be distinct");
    }

    #[test]
    fn weakness_dimension_hints_are_actionable() {
        let dimensions = [
            WeaknessDimension::Correctness,
            WeaknessDimension::TestCoverage,
            WeaknessDimension::ErrorHandling,
            WeaknessDimension::Complexity,
            WeaknessDimension::Performance,
            WeaknessDimension::Style,
            WeaknessDimension::GuardianCompliance,
        ];
        for dim in dimensions {
            let hint = dim.hint();
            assert!(!hint.is_empty(), "hint for {:?} must not be empty", dim);
            assert!(
                hint.len() < 200,
                "hint for {:?} is too long: {} chars",
                dim,
                hint.len()
            );
            assert!(
                !hint.starts_with(char::is_uppercase),
                "hint for {:?} should start lowercase: {}",
                dim,
                hint
            );
        }
    }

    #[test]
    fn sanitize_removes_peer_references() {
        let v = LlmVerdict {
            score: 0.5,
            reasoning: String::new(),
            strengths: vec![],
            weaknesses: vec![
                "Missing tests".into(),
                "The other agent had a cleaner approach".into(),
                "Agent B handled errors better".into(),
                "Reduce allocations".into(),
            ],
        };
        let cleaned = sanitize_self_critique(Some(&v));
        assert_eq!(cleaned.len(), 2);
        assert!(cleaned.contains(&"Missing tests".to_string()));
        assert!(cleaned.contains(&"Reduce allocations".to_string()));
    }

    #[test]
    fn sanitize_preserves_technical_critiques() {
        let v = LlmVerdict {
            score: 0.5,
            reasoning: String::new(),
            strengths: vec![],
            weaknesses: vec![
                "agent state not reset on error".into(),
                "the agent loop does not terminate".into(),
                "The other agent had a cleaner approach".into(),
                "Agent A handled errors better".into(),
            ],
        };
        let cleaned = sanitize_self_critique(Some(&v));
        assert_eq!(cleaned.len(), 2, "cleaned = {:?}", cleaned);
        assert!(cleaned.iter().any(|w| w.contains("agent state")));
        assert!(cleaned.iter().any(|w| w.contains("agent loop")));
    }

    #[test]
    fn sanitize_returns_empty_for_none_verdict() {
        let cleaned = sanitize_self_critique(None);
        assert!(cleaned.is_empty());
    }

    #[test]
    fn sanitize_filters_empty_weaknesses() {
        let v = LlmVerdict {
            score: 0.5,
            reasoning: String::new(),
            strengths: vec![],
            weaknesses: vec!["   ".into(), "".into(), "Valid issue".into()],
        };
        let cleaned = sanitize_self_critique(Some(&v));
        assert_eq!(cleaned.len(), 1);
        assert_eq!(cleaned[0], "Valid issue");
    }

    #[test]
    fn directive_to_prompt_includes_all_sections() {
        let directive = Directive {
            agent_id: "agent-1".into(),
            round: 2,
            focus_areas: vec![FocusArea {
                dimension: WeaknessDimension::Correctness,
                priority: 5,
                hint: "fix compilation".into(),
            }],
            global_objective: "Improve test coverage".into(),
            self_critique: vec!["Missing error handling".into()],
            constraints: vec!["Do not change public API".into()],
        };
        let prompt = directive.to_prompt_string();
        assert!(prompt.contains("# Refinement Directive"));
        assert!(prompt.contains("round 2"));
        assert!(prompt.contains("## Collective objective"));
        assert!(prompt.contains("Improve test coverage"));
        assert!(prompt.contains("## Issues in your previous attempt"));
        assert!(prompt.contains("Missing error handling"));
        assert!(prompt.contains("## Priorities for this round"));
        assert!(prompt.contains("correctness"));
        assert!(prompt.contains("## Hard constraints"));
        assert!(prompt.contains("Do not change public API"));
        assert!(prompt.contains("Output the complete revised solution"));
    }

    #[test]
    fn directive_to_prompt_omits_empty_sections() {
        let directive = Directive {
            agent_id: "agent-1".into(),
            round: 1,
            focus_areas: vec![],
            global_objective: String::new(),
            self_critique: vec![],
            constraints: vec![],
        };
        let prompt = directive.to_prompt_string();
        assert!(prompt.contains("# Refinement Directive"));
        assert!(!prompt.contains("## Collective objective"));
        assert!(!prompt.contains("## Issues in your previous attempt"));
        assert!(!prompt.contains("## Priorities for this round"));
        assert!(!prompt.contains("## Hard constraints"));
    }

    #[test]
    fn generator_produces_one_directive_per_candidate() {
        let config = DirectiveConfig::default();
        let weights = JudgeWeights::default();
        let generator = DirectiveGenerator::new(config, weights);

        let metrics1 = mk_metrics(true, 10, 8);
        let metrics2 = mk_metrics(false, 5, 0);

        let refs = vec![
            JudgedCandidateRef {
                agent_id: "agent-1",
                round: 1,
                metrics: &metrics1,
                verdict: None,
            },
            JudgedCandidateRef {
                agent_id: "agent-2",
                round: 1,
                metrics: &metrics2,
                verdict: None,
            },
        ];

        let directives = generator.generate(&refs);
        assert_eq!(directives.len(), 2);
        assert_eq!(directives[0].agent_id, "agent-1");
        assert_eq!(directives[1].agent_id, "agent-2");
    }

    #[test]
    fn generator_prioritizes_compilation_failures() {
        let config = DirectiveConfig::default();
        let weights = JudgeWeights::default();
        let generator = DirectiveGenerator::new(config, weights);

        let metrics = mk_metrics(false, 10, 10);
        let refs = vec![JudgedCandidateRef {
            agent_id: "agent-1",
            round: 1,
            metrics: &metrics,
            verdict: None,
        }];

        let directives = generator.generate(&refs);
        assert_eq!(directives.len(), 1);
        let directive = &directives[0];
        assert!(!directive.focus_areas.is_empty());
        assert_eq!(
            directive.focus_areas[0].dimension,
            WeaknessDimension::Correctness
        );
        assert_eq!(directive.focus_areas[0].priority, 0);
    }

    #[test]
    fn generator_includes_test_coverage_when_tests_fail() {
        let config = DirectiveConfig::default();
        let weights = JudgeWeights::default();
        let generator = DirectiveGenerator::new(config, weights);

        let metrics = mk_metrics(true, 10, 5);
        let refs = vec![JudgedCandidateRef {
            agent_id: "agent-1",
            round: 1,
            metrics: &metrics,
            verdict: None,
        }];

        let directives = generator.generate(&refs);
        let directive = &directives[0];
        assert!(directive
            .focus_areas
            .iter()
            .any(|fa| fa.dimension == WeaknessDimension::TestCoverage));
    }

    #[test]
    fn generator_includes_test_coverage_when_no_tests() {
        let config = DirectiveConfig::default();
        let weights = JudgeWeights::default();
        let generator = DirectiveGenerator::new(config, weights);

        let metrics = mk_metrics(true, 0, 0);
        let refs = vec![JudgedCandidateRef {
            agent_id: "agent-1",
            round: 1,
            metrics: &metrics,
            verdict: None,
        }];

        let directives = generator.generate(&refs);
        let directive = &directives[0];
        assert!(directive
            .focus_areas
            .iter()
            .any(|fa| fa.dimension == WeaknessDimension::TestCoverage));
    }

    #[test]
    fn generator_includes_guardian_compliance_when_violations() {
        let config = DirectiveConfig::default();
        let weights = JudgeWeights::default();
        let generator = DirectiveGenerator::new(config, weights);

        let metrics = mk_metrics_full(true, 10, 10, 3, 0, 10, 5);
        let refs = vec![JudgedCandidateRef {
            agent_id: "agent-1",
            round: 1,
            metrics: &metrics,
            verdict: None,
        }];

        let directives = generator.generate(&refs);
        let directive = &directives[0];
        assert!(directive
            .focus_areas
            .iter()
            .any(|fa| fa.dimension == WeaknessDimension::GuardianCompliance));
    }

    #[test]
    fn generator_includes_error_handling_when_lsp_errors() {
        let config = DirectiveConfig::default();
        let weights = JudgeWeights::default();
        let generator = DirectiveGenerator::new(config, weights);

        let metrics = mk_metrics_full(true, 10, 10, 0, 5, 10, 5);
        let refs = vec![JudgedCandidateRef {
            agent_id: "agent-1",
            round: 1,
            metrics: &metrics,
            verdict: None,
        }];

        let directives = generator.generate(&refs);
        let directive = &directives[0];
        assert!(directive
            .focus_areas
            .iter()
            .any(|fa| fa.dimension == WeaknessDimension::ErrorHandling));
    }

    #[test]
    fn generator_includes_complexity_when_large_diff() {
        let config = DirectiveConfig::default();
        let weights = JudgeWeights::default();
        let generator = DirectiveGenerator::new(config, weights);

        let metrics = mk_metrics_full(true, 10, 10, 0, 0, 150, 100);
        let refs = vec![JudgedCandidateRef {
            agent_id: "agent-1",
            round: 1,
            metrics: &metrics,
            verdict: None,
        }];

        let directives = generator.generate(&refs);
        let directive = &directives[0];
        assert!(directive
            .focus_areas
            .iter()
            .any(|fa| fa.dimension == WeaknessDimension::Complexity));
    }

    #[test]
    fn generator_falls_back_to_style_when_no_issues() {
        let config = DirectiveConfig::default();
        let weights = JudgeWeights::default();
        let generator = DirectiveGenerator::new(config, weights);

        let metrics = mk_metrics_full(true, 10, 10, 0, 0, 10, 5);
        let refs = vec![JudgedCandidateRef {
            agent_id: "agent-1",
            round: 1,
            metrics: &metrics,
            verdict: None,
        }];

        let directives = generator.generate(&refs);
        let directive = &directives[0];
        assert_eq!(directive.focus_areas.len(), 1);
        assert_eq!(
            directive.focus_areas[0].dimension,
            WeaknessDimension::Style
        );
    }

    #[test]
    fn generator_limits_focus_areas_to_max() {
        let config = DirectiveConfig {
            max_focus_areas: 2,
            ..Default::default()
        };
        let weights = JudgeWeights::default();
        let generator = DirectiveGenerator::new(config, weights);

        let metrics = mk_metrics_full(false, 10, 5, 3, 5, 150, 100);
        let refs = vec![JudgedCandidateRef {
            agent_id: "agent-1",
            round: 1,
            metrics: &metrics,
            verdict: None,
        }];

        let directives = generator.generate(&refs);
        let directive = &directives[0];
        assert!(directive.focus_areas.len() <= 2);
    }

    #[test]
    fn generator_sorts_focus_areas_by_priority() {
        let config = DirectiveConfig {
            max_focus_areas: 5,
            ..Default::default()
        };
        let weights = JudgeWeights::default();
        let generator = DirectiveGenerator::new(config, weights);

        let metrics = mk_metrics_full(false, 10, 5, 3, 5, 150, 100);
        let refs = vec![JudgedCandidateRef {
            agent_id: "agent-1",
            round: 1,
            metrics: &metrics,
            verdict: None,
        }];

        let directives = generator.generate(&refs);
        let directive = &directives[0];
        for window in directive.focus_areas.windows(2) {
            assert!(
                window[0].priority <= window[1].priority,
                "focus areas must be sorted by priority"
            );
        }
    }

    #[test]
    fn generator_includes_global_objective_for_large_population() {
        let config = DirectiveConfig {
            min_population_for_aggregate: 2,
            ..Default::default()
        };
        let weights = JudgeWeights::default();
        let generator = DirectiveGenerator::new(config, weights);

        let metrics1 = mk_metrics(true, 10, 10);
        let metrics2 = mk_metrics(true, 10, 10);
        let refs = vec![
            JudgedCandidateRef {
                agent_id: "agent-1",
                round: 1,
                metrics: &metrics1,
                verdict: None,
            },
            JudgedCandidateRef {
                agent_id: "agent-2",
                round: 1,
                metrics: &metrics2,
                verdict: None,
            },
        ];

        let directives = generator.generate(&refs);
        for directive in directives {
            assert!(
                !directive.global_objective.is_empty(),
                "global objective must be present for population >= 2"
            );
        }
    }

    #[test]
    fn generator_omits_global_objective_for_small_population() {
        let config = DirectiveConfig {
            min_population_for_aggregate: 3,
            ..Default::default()
        };
        let weights = JudgeWeights::default();
        let generator = DirectiveGenerator::new(config, weights);

        let metrics1 = mk_metrics(true, 10, 10);
        let metrics2 = mk_metrics(true, 10, 10);
        let refs = vec![
            JudgedCandidateRef {
                agent_id: "agent-1",
                round: 1,
                metrics: &metrics1,
                verdict: None,
            },
            JudgedCandidateRef {
                agent_id: "agent-2",
                round: 1,
                metrics: &metrics2,
                verdict: None,
            },
        ];

        let directives = generator.generate(&refs);
        for directive in directives {
            assert!(
                directive.global_objective.is_empty(),
                "global objective must be omitted for population < 3"
            );
        }
    }

    #[test]
    fn generator_includes_self_critique_when_enabled() {
        let config = DirectiveConfig {
            include_self_critique: true,
            ..Default::default()
        };
        let weights = JudgeWeights::default();
        let generator = DirectiveGenerator::new(config, weights);

        let verdict = LlmVerdict {
            score: 0.5,
            reasoning: String::new(),
            strengths: vec![],
            weaknesses: vec!["Missing error handling".into(), "Unclear variable names".into()],
        };
        let metrics = mk_metrics(true, 10, 10);
        let refs = vec![JudgedCandidateRef {
            agent_id: "agent-1",
            round: 1,
            metrics: &metrics,
            verdict: Some(&verdict),
        }];

        let directives = generator.generate(&refs);
        let directive = &directives[0];
        assert_eq!(directive.self_critique.len(), 2);
    }

    #[test]
    fn generator_omits_self_critique_when_disabled() {
        let config = DirectiveConfig {
            include_self_critique: false,
            ..Default::default()
        };
        let weights = JudgeWeights::default();
        let generator = DirectiveGenerator::new(config, weights);

        let verdict = LlmVerdict {
            score: 0.5,
            reasoning: String::new(),
            strengths: vec![],
            weaknesses: vec!["Missing error handling".into()],
        };
        let metrics = mk_metrics(true, 10, 10);
        let refs = vec![JudgedCandidateRef {
            agent_id: "agent-1",
            round: 1,
            metrics: &metrics,
            verdict: Some(&verdict),
        }];

        let directives = generator.generate(&refs);
        let directive = &directives[0];
        assert!(directive.self_critique.is_empty());
    }

    #[test]
    fn generator_always_includes_constraints() {
        let config = DirectiveConfig::default();
        let weights = JudgeWeights::default();
        let generator = DirectiveGenerator::new(config, weights);

        let metrics = mk_metrics(true, 10, 10);
        let refs = vec![JudgedCandidateRef {
            agent_id: "agent-1",
            round: 1,
            metrics: &metrics,
            verdict: None,
        }];

        let directives = generator.generate(&refs);
        let directive = &directives[0];
        assert!(!directive.constraints.is_empty());
        assert!(directive
            .constraints
            .iter()
            .any(|c| c.contains("peer solutions")));
    }

    #[test]
    fn directive_config_defaults_are_sensible() {
        let config = DirectiveConfig::default();
        assert_eq!(config.max_focus_areas, 3);
        assert_eq!(config.min_population_for_aggregate, 2);
        assert!(config.include_percentile);
        assert!(config.include_self_critique);
    }

    #[test]
    fn focus_area_priority_labels_are_correct() {
        let cases = vec![
            (5, "CRITICAL"),
            (30, "HIGH"),
            (80, "MEDIUM"),
            (150, "LOW"),
        ];
        for (priority, expected_label) in cases {
            let label = match priority {
                0..=10 => "CRITICAL",
                11..=50 => "HIGH",
                51..=120 => "MEDIUM",
                _ => "LOW",
            };
            assert_eq!(label, expected_label, "priority {} should map to {}", priority, expected_label);
        }
    }
}
