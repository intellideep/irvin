//! Feedback collector that learns provider preferences from the outcomes of
//! past routing decisions. The smart router consults this collector before
//! scoring candidates: when the history shows a clear preference for a
//! particular provider at a given complexity tier, the router short-circuits
//! the scoring pipeline and returns that provider directly.
//!
//! The collector maintains two indexes: a primary index by complexity tier
//! for fast lookups, and a secondary index by normalized instruction for
//! fine-grained pattern matching. When the router has the instruction
//! available, it queries the secondary index first; if insufficient samples
//! exist, it falls back to the primary index.

use crate::complexity::TaskComplexity;
use parking_lot::RwLock;
use std::collections::HashMap;
use tracing::debug;

/// A single feedback record produced when the smart router finishes a call
/// and the caller reports whether the response was acceptable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoutingFeedback {
    /// Provider that handled the request.
    pub provider: String,
    /// Whether the caller accepted the response as satisfactory.
    pub accepted: bool,
    /// Unix timestamp when the feedback was recorded.
    pub timestamp: u64,
    /// Normalized instruction key for pattern matching. Empty string if
    /// the instruction was too short or generic to be useful.
    pub instruction_key: String,
}

/// Minimum number of samples required before the collector will express a
/// preference. Below this threshold the signal is too noisy to trust.
const DEFAULT_MIN_SAMPLES: usize = 5;

/// Minimum samples for instruction-specific preference. Lower than the
/// general threshold because instruction-specific queries are more targeted.
const DEFAULT_MIN_INSTRUCTION_SAMPLES: usize = 3;

/// Acceptance ratio above which a provider is considered preferred.
const DEFAULT_ACCEPTANCE_THRESHOLD: f64 = 0.7;

/// Maximum number of feedback records kept per complexity tier.
const DEFAULT_MAX_RECORDS_PER_TIER: usize = 1_000;

/// Collects routing outcomes and exposes the provider that has
/// historically performed best for each complexity tier or instruction.
#[derive(Debug)]
pub struct FeedbackCollector {
    /// Primary index: complexity tier → feedback records
    history: RwLock<HashMap<TaskComplexity, Vec<RoutingFeedback>>>,
    min_samples: usize,
    min_instruction_samples: usize,
    acceptance_threshold: f64,
    max_records_per_tier: usize,
}

impl FeedbackCollector {
    /// Build a collector with the default thresholds.
    pub fn new() -> Self {
        Self {
            history: RwLock::new(HashMap::new()),
            min_samples: DEFAULT_MIN_SAMPLES,
            min_instruction_samples: DEFAULT_MIN_INSTRUCTION_SAMPLES,
            acceptance_threshold: DEFAULT_ACCEPTANCE_THRESHOLD,
            max_records_per_tier: DEFAULT_MAX_RECORDS_PER_TIER,
        }
    }

    /// Build a collector with custom thresholds.
    pub fn with_thresholds(
        min_samples: usize,
        min_instruction_samples: usize,
        acceptance_threshold: f64,
        max_records_per_tier: usize,
    ) -> Self {
        Self {
            history: RwLock::new(HashMap::new()),
            min_samples,
            min_instruction_samples,
            acceptance_threshold,
            max_records_per_tier,
        }
    }

    /// Normalize an instruction into a stable key for pattern matching.
    /// Removes punctuation, lowercases, filters stopwords, and sorts tokens
    /// to create a bag-of-words representation that is invariant to
    /// rephrasing.
    fn normalize_instruction(instruction: &str) -> String {
        const STOPWORDS: &[&str] = &[
            "the", "a", "an", "of", "to", "in", "on", "at", "for", "with",
            "and", "or", "but", "is", "are", "was", "were", "be", "been",
            "please", "can", "could", "would", "should", "i", "we", "you",
            "it", "this", "that", "fix", "do", "make",
        ];

        let mut tokens: Vec<String> = instruction
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| {
                let token: &str = *t;
                token.len() >= 2 && !STOPWORDS.contains(&token)
            })
            .map(String::from)
            .collect();

        if tokens.is_empty() {
            return String::new();
        }

        tokens.sort();
        tokens.dedup();
        tokens.join(" ")
    }

    /// Record the outcome of a routing decision. The instruction is
    /// normalized and stored alongside the feedback for pattern matching.
    pub fn record_feedback(
        &self,
        instruction: &str,
        complexity: TaskComplexity,
        provider: &str,
        accepted: bool,
    ) {
        let instruction_key = Self::normalize_instruction(instruction);

        let feedback = RoutingFeedback {
            provider: provider.to_string(),
            accepted,
            timestamp: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
            instruction_key: instruction_key.clone(),
        };

        let mut history = self.history.write();
        let bucket = history.entry(complexity).or_insert_with(Vec::new);
        bucket.push(feedback);
        if bucket.len() > self.max_records_per_tier {
            let drain_count = bucket.len() - self.max_records_per_tier;
            bucket.drain(..drain_count);
        }

        debug!(
            complexity = ?complexity,
            provider = provider,
            accepted = accepted,
            instruction_key = %instruction_key,
            tier_size = bucket.len(),
            "Recorded routing feedback"
        );
    }

    /// Return the provider that has historically performed best for the
    /// given complexity tier, or `None` when the history is too sparse.
    /// This is the fast path used by the smart router when the instruction
    /// is not available or too generic.
    pub fn get_provider_preference(&self, complexity: TaskComplexity) -> Option<String> {
        let history = self.history.read();
        let Some(records) = history.get(&complexity) else {
            return None;
        };

        let mut provider_scores: HashMap<String, (usize, usize)> = HashMap::new();
        for feedback in records {
            let entry = provider_scores
                .entry(feedback.provider.clone())
                .or_insert((0, 0));
            entry.0 += 1;
            if feedback.accepted {
                entry.1 += 1;
            }
        }

        provider_scores
            .into_iter()
            .filter(|(_, (total, accepted))| {
                *total >= self.min_samples
                    && (*accepted as f64 / *total as f64) > self.acceptance_threshold
            })
            .max_by(|a, b| {
                let (total_a, accepted_a) = a.1;
                let (total_b, accepted_b) = b.1;
                accepted_a
                    .cmp(&accepted_b)
                    .then_with(|| total_a.cmp(&total_b))
            })
            .map(|(provider, _)| provider)
    }

    /// Return the provider that has historically performed best for the
    /// given instruction and complexity tier. This method first searches
    /// for feedback records with a matching normalized instruction key;
    /// if insufficient samples exist, it falls back to the general
    /// complexity-based preference.
    ///
    /// This is the preferred method when the smart router has the
    /// instruction available, as it provides more targeted recommendations.
    pub fn get_provider_preference_for_instruction(
        &self,
        instruction: &str,
        complexity: TaskComplexity,
    ) -> Option<String> {
        let instruction_key = Self::normalize_instruction(instruction);
        if instruction_key.is_empty() {
            return self.get_provider_preference(complexity);
        }

        let history = self.history.read();
        let Some(records) = history.get(&complexity) else {
            return self.get_provider_preference(complexity);
        };

        // First pass: look for exact instruction matches
        let mut instruction_scores: HashMap<String, (usize, usize)> = HashMap::new();
        for feedback in records {
            if feedback.instruction_key == instruction_key {
                let entry = instruction_scores
                    .entry(feedback.provider.clone())
                    .or_insert((0, 0));
                entry.0 += 1;
                if feedback.accepted {
                    entry.1 += 1;
                }
            }
        }

        // If we have enough instruction-specific samples, use them
        if let Some((provider, _)) = instruction_scores
            .into_iter()
            .filter(|(_, (total, accepted))| {
                *total >= self.min_instruction_samples
                    && (*accepted as f64 / *total as f64) > self.acceptance_threshold
            })
            .max_by(|a, b| {
                let (total_a, accepted_a) = a.1;
                let (total_b, accepted_b) = b.1;
                accepted_a
                    .cmp(&accepted_b)
                    .then_with(|| total_a.cmp(&total_b))
            })
        {
            debug!(
                instruction_key = %instruction_key,
                provider = %provider,
                "Using instruction-specific preference"
            );
            return Some(provider);
        }

        // Fall back to complexity-based preference
        debug!(
            instruction_key = %instruction_key,
            "Insufficient instruction-specific samples, falling back to complexity preference"
        );
        drop(history);
        self.get_provider_preference(complexity)
    }

    /// Return the number of feedback records stored for a given tier.
    pub fn tier_size(&self, complexity: TaskComplexity) -> usize {
        self.history
            .read()
            .get(&complexity)
            .map(Vec::len)
            .unwrap_or(0)
    }

    /// Drop every stored record.
    pub fn clear(&self) {
        self.history.write().clear();
    }
}

impl Default for FeedbackCollector {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_instruction_is_invariant_to_rephrasing() {
        let key1 = FeedbackCollector::normalize_instruction("fix the bug in auth");
        let key2 = FeedbackCollector::normalize_instruction("bug fix auth");
        let key3 = FeedbackCollector::normalize_instruction("please fix auth bug");
        assert_eq!(key1, key2);
        assert_eq!(key2, key3);
    }

    #[test]
    fn normalize_instruction_filters_stopwords() {
        let key = FeedbackCollector::normalize_instruction("please refactor the entire module");
        assert_eq!(key, "entire module refactor");
    }

    #[test]
    fn normalize_instruction_returns_empty_for_generic_text() {
        let key = FeedbackCollector::normalize_instruction("fix it please");
        assert_eq!(key, "");
    }

    #[test]
    fn instruction_specific_preference_overrides_general() {
        let collector = FeedbackCollector::with_thresholds(5, 2, 0.7, 1000);

        // General preference for Simple tasks: openai wins
        for _ in 0..10 {
            collector.record_feedback("generic task", TaskComplexity::Simple, "openai", true);
        }
        for _ in 0..5 {
            collector.record_feedback("generic task", TaskComplexity::Simple, "anthropic", true);
        }

        // But for "fix auth bug" specifically, anthropic wins
        for _ in 0..5 {
            collector.record_feedback("fix auth bug", TaskComplexity::Simple, "anthropic", true);
        }
        for _ in 0..2 {
            collector.record_feedback("fix auth bug", TaskComplexity::Simple, "openai", false);
        }

        // General query returns openai
        let general = collector.get_provider_preference(TaskComplexity::Simple);
        assert_eq!(general.as_deref(), Some("openai"));

        // Instruction-specific query returns anthropic
        let specific = collector.get_provider_preference_for_instruction(
            "fix the auth bug",
            TaskComplexity::Simple,
        );
        assert_eq!(specific.as_deref(), Some("anthropic"));
    }

    #[test]
    fn instruction_specific_falls_back_when_insufficient_samples() {
        let collector = FeedbackCollector::with_thresholds(5, 3, 0.7, 1000);

        // Only 2 samples for this specific instruction (below threshold)
        collector.record_feedback("fix auth bug", TaskComplexity::Simple, "anthropic", true);
        collector.record_feedback("fix auth bug", TaskComplexity::Simple, "anthropic", true);

        // But 10 samples for general Simple tasks
        for _ in 0..10 {
            collector.record_feedback("generic", TaskComplexity::Simple, "openai", true);
        }

        // Should fall back to general preference
        let result = collector.get_provider_preference_for_instruction(
            "fix auth bug",
            TaskComplexity::Simple,
        );
        assert_eq!(result.as_deref(), Some("openai"));
    }

    #[test]
    fn new_collector_is_empty() {
        let collector = FeedbackCollector::new();
        assert_eq!(collector.tier_size(TaskComplexity::Simple), 0);
        assert!(collector.get_provider_preference(TaskComplexity::Simple).is_none());
    }

    #[test]
    fn get_preference_returns_none_below_min_samples() {
        let collector = FeedbackCollector::new();
        for _ in 0..4 {
            collector.record_feedback("fix typo", TaskComplexity::Simple, "openai", true);
        }
        assert!(collector.get_provider_preference(TaskComplexity::Simple).is_none());
    }

    #[test]
    fn get_preference_returns_provider_above_acceptance_threshold() {
        let collector = FeedbackCollector::new();
        for _ in 0..8 {
            collector.record_feedback("fix typo", TaskComplexity::Simple, "openai", true);
        }
        for _ in 0..2 {
            collector.record_feedback("fix typo", TaskComplexity::Simple, "openai", false);
        }
        let preferred = collector.get_provider_preference(TaskComplexity::Simple);
        assert_eq!(preferred.as_deref(), Some("openai"));
    }

    #[test]
    fn history_evicts_oldest_records_when_bucket_full() {
        let collector = FeedbackCollector::with_thresholds(1, 1, 0.5, 5);
        for i in 0..10 {
            let provider = if i < 5 { "old-provider" } else { "new-provider" };
            collector.record_feedback("x", TaskComplexity::Simple, provider, true);
        }
        assert_eq!(collector.tier_size(TaskComplexity::Simple), 5);
        assert_eq!(
            collector.get_provider_preference(TaskComplexity::Simple).as_deref(),
            Some("new-provider")
        );
    }

    #[test]
    fn clear_removes_every_record() {
        let collector = FeedbackCollector::new();
        collector.record_feedback("a", TaskComplexity::Simple, "openai", true);
        collector.record_feedback("b", TaskComplexity::Complex, "anthropic", true);
        collector.clear();
        assert_eq!(collector.tier_size(TaskComplexity::Simple), 0);
        assert_eq!(collector.tier_size(TaskComplexity::Complex), 0);
    }
}
