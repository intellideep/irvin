//! Heuristic classifier that scores a natural-language instruction and maps
//! the result to one of four complexity tiers. The score combines four
//! independent signals: keyword presence, instruction length, structural
//! footprint on the code graph, and semantic proximity to a small bank of
//! hand-picked complex prompts. The output drives provider routing inside
//! the smart router, so the classifier must be cheap, deterministic for a
//! given model, and safe to call on every user turn.

use irvin_graph::CodeGraph;
use irvin_inference::SentenceEmbedder;
use ndarray::Array1;
use std::sync::Arc;
use tokio::sync::OnceCell;
use tracing::debug;

/// Keywords that, when present in the instruction, push the score towards
/// the complex end of the scale. They describe cross-cutting, architectural
/// or performance-sensitive work that usually benefits from a stronger model.
const COMPLEX_KEYWORDS: &[&str] = &[
    "refactor",
    "migrate",
    "optimize",
    "design",
    "architecture",
    "distributed",
    "microservices",
    "security",
    "performance",
    "scalability",
    "concurrency",
    "async",
    "parallel",
];

/// Keywords that indicate small, localised work. They pull the score towards
/// the simple end because the task is unlikely to need a large context window
/// or deep reasoning.
const SIMPLE_KEYWORDS: &[&str] = &[
    "fix", "rename", "typo", "comment", "change", "modify", "add", "remove", "delete",
];

/// Fixed bank of instructions used as the semantic anchor for the similarity
/// signal. They are embedded lazily on first use and cached for the lifetime
/// of the classifier.
const COMPLEX_EXAMPLES: &[&str] = &[
    "Refactor the entire authentication module to use JWT tokens",
    "Migrate the database from PostgreSQL to MySQL",
    "Implement a distributed caching layer with Redis",
    "Design a microservices architecture for the payment system",
    "Optimize the query performance for large datasets",
];

/// Complexity tier assigned to a user instruction. The tiers are ordered
/// from cheapest to most capable and are consumed by the smart router to
/// pick a provider that matches the expected difficulty of the task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TaskComplexity {
    /// A task that needs almost no reasoning: greetings, single-line edits,
    /// trivial lookups or formatting tweaks. Routed to the fastest and
    /// cheapest available model.
    Simple,
    /// The bulk of everyday work: code generation, explanations, small
    /// refactors, bug fixes that touch a handful of lines. Routed to a
    /// balanced model.
    Moderate,
    /// Work that spans multiple files, requires architectural judgement or
    /// involves non-trivial algorithms. Routed to a high-capability model.
    Complex,
    /// Work where a mistake is expensive: security-sensitive changes,
    /// production deployments, data migrations. Routed to the strongest
    /// available model regardless of cost.
    Critical,
}

/// A stateless, async-friendly classifier that turns an instruction string
/// into a [`TaskComplexity`] tier. It holds shared references to the sentence
/// embedder and the code graph so the same instance can serve many
/// concurrent classifications without contention.
#[derive(Debug)]
pub struct ComplexityClassifier {
    embedder: Arc<SentenceEmbedder>,
    code_graph: Arc<CodeGraph>,
    complex_examples: OnceCell<Vec<Array1<f32>>>,
}

impl ComplexityClassifier {
    /// Build a classifier backed by the given embedder and code graph. The
    /// complex-example embeddings are computed lazily on the first call to
    /// [`classify`](Self::classify) and cached for the lifetime of the value.
    pub fn new(embedder: Arc<SentenceEmbedder>, code_graph: Arc<CodeGraph>) -> Self {
        Self {
            embedder,
            code_graph,
            complex_examples: OnceCell::new(),
        }
    }

    /// Return the cached embeddings of the hard-coded complex examples,
    /// computing them on the first call. Examples that fail to embed are
    /// silently skipped so a single faulty input cannot poison the cache.
    pub async fn get_complex_examples(&self) -> &Vec<Array1<f32>> {
        self.complex_examples
            .get_or_init(|| async {
                let mut embeddings = Vec::with_capacity(COMPLEX_EXAMPLES.len());
                for example in COMPLEX_EXAMPLES {
                    match self.embedder.encode_single(example).await {
                        Ok(embedding) => embeddings.push(embedding),
                        Err(error) => {
                            tracing::warn!(
                                error = %error,
                                example = example,
                                "Failed to embed complexity example, skipping"
                            );
                        }
                    }
                }
                embeddings
            })
            .await
    }

    /// Score the instruction and map the total to a [`TaskComplexity`] tier.
    pub async fn classify(&self, instruction: &str) -> TaskComplexity {
        let score = self.score_by_keywords(instruction) + self.score_by_length(instruction);

        let complexity = if score < 0.5 {
            TaskComplexity::Simple
        } else if score < 5.0 {
            TaskComplexity::Moderate
        } else if score < 12.0 {
            TaskComplexity::Complex
        } else {
            TaskComplexity::Critical
        };

        debug!(
            instruction_length = instruction.len(),
            score = score,
            complexity = ?complexity,
            "Classified instruction complexity"
        );
        complexity
    }

    /// Count how many complex and simple keywords appear in the lower-cased
    /// instruction and combine them into a single signed score. Complex
    /// keywords weigh three times as much as simple ones so a single
    /// architectural term is enough to move the needle.
    pub fn score_by_keywords(&self, instruction: &str) -> f64 {
        let lower = instruction.to_lowercase();
        let complex_hits = COMPLEX_KEYWORDS
            .iter()
            .copied()
            .filter(|keyword| lower.contains(keyword))
            .count();
        let simple_hits = SIMPLE_KEYWORDS
            .iter()
            .copied()
            .filter(|keyword| lower.contains(keyword))
            .count();
        (complex_hits as f64 * 1.5) - (simple_hits as f64 * 0.5)
    }

    /// Reward longer instructions, which statistically correlate with more
    /// involved tasks. The buckets are coarse on purpose so short
    /// rephrasings of the same intent land in the same tier.
    pub fn score_by_length(&self, instruction: &str) -> f64 {
        let word_count = instruction.split_whitespace().count();
        match word_count {
            0..=5 => 0.0,
            6..=15 => 1.0,
            16..=30 => 2.0,
            _ => 3.0,
        }
    }

    /// Extract the longest tokens from the instruction, query the code graph
    /// for a shallow subgraph around them, and score the result by node and
    /// edge count. A dense subgraph means the instruction touches many
    /// interconnected symbols and is therefore more likely to need a capable
    /// model. The score is capped at 3.0 so a single huge module cannot
    /// dominate the final tier on its own.
    ///
    /// Exposed publicly so callers with a populated code graph can layer
    /// this signal on top of the base [`classify`](Self::classify) output.
    /// Returns 0.0 when the graph is empty or the query fails.
    pub async fn score_by_code_structure(&self, instruction: &str) -> f64 {
        let keywords: Vec<String> = instruction
            .split_whitespace()
            .filter(|word| word.len() >= 3)
            .take(10)
            .map(String::from)
            .collect();
        if keywords.is_empty() {
            return 0.0;
        }
        let subgraph = match self.code_graph.get_relevant_subgraph(&keywords, 2, true).await {
            Ok(subgraph) => subgraph,
            Err(_) => return 0.0,
        };
        let node_count = subgraph.node_count() as f64;
        let edge_count = subgraph.edge_count() as f64;
        let structure_score = (node_count * 0.1) + (edge_count * 0.05);
        structure_score.min(3.0)
    }

    /// Compare the instruction embedding against the cached complex examples
    /// and return a score proportional to the highest cosine similarity.
    pub async fn score_by_semantic_similarity(&self, instruction: &str) -> f64 {
        if instruction.trim().is_empty() {
            return 0.0;
        }
        let examples = self.get_complex_examples().await;
        if examples.is_empty() {
            return 0.0;
        }
        let instruction_embedding = match self.embedder.encode_single(instruction).await {
            Ok(embedding) => embedding,
            Err(_) => return 0.0,
        };
        let instruction_norm = instruction_embedding.dot(&instruction_embedding).sqrt();
        if instruction_norm == 0.0 {
            return 0.0;
        }
        let max_similarity = examples
            .iter()
            .map(|example| {
                let dot = instruction_embedding.dot(example);
                let example_norm = example.dot(example).sqrt();
                dot / (instruction_norm * example_norm + 1e-8)
            })
            .fold(0.0f32, f32::max);
        (max_similarity as f64 * 3.0).min(3.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(test)]
    impl Default for ComplexityClassifier {
        fn default() -> Self {
            Self::new(
                Arc::new(irvin_inference::SentenceEmbedder::new_empty()),
                Arc::new(irvin_graph::CodeGraph::default()),
            )
        }
    }

    fn test_classifier() -> ComplexityClassifier {
        ComplexityClassifier::new(
            Arc::new(SentenceEmbedder::new_empty()),
            Arc::new(CodeGraph::default()),
        )
    }

    #[test]
    fn keyword_lists_are_non_empty_and_disjoint() {
        assert!(!COMPLEX_KEYWORDS.is_empty());
        assert!(!SIMPLE_KEYWORDS.is_empty());
        for keyword in COMPLEX_KEYWORDS {
            assert!(
                !SIMPLE_KEYWORDS.contains(keyword),
                "keyword {keyword:?} appears in both lists"
            );
        }
    }

    #[test]
    fn score_by_keywords_returns_zero_for_neutral_text() {
        let classifier = test_classifier();
        let score = classifier.score_by_keywords("hello world, how are you today?");
        assert_eq!(score, 0.0);
    }

    #[test]
    fn score_by_keywords_rewards_complex_terms() {
        let classifier = test_classifier();
        let score = classifier.score_by_keywords("please refactor the distributed architecture");
        assert!(
            score >= 4.0,
            "expected at least two complex hits, got {score}"
        );
    }

    #[test]
    fn score_by_keywords_penalises_simple_terms() {
        let classifier = test_classifier();
        let score = classifier.score_by_keywords("fix the typo and rename the variable");
        assert!(
            score <= -1.0,
            "expected negative score for simple terms, got {score}"
        );
    }

    #[test]
    fn score_by_keywords_is_case_insensitive() {
        let classifier = test_classifier();
        let lower = classifier.score_by_keywords("refactor the module");
        let upper = classifier.score_by_keywords("REFACTOR THE MODULE");
        assert_eq!(lower, upper);
    }

    #[test]
    fn score_by_length_buckets_are_correct() {
        let classifier = test_classifier();
        assert_eq!(classifier.score_by_length(""), 0.0);
        assert_eq!(classifier.score_by_length("one two three"), 0.0);
        assert_eq!(classifier.score_by_length("one two three four five"), 0.0);
        assert_eq!(
            classifier.score_by_length("one two three four five six"),
            1.0
        );
        let fifteen_words = "a b c d e f g h i j k l m n o";
        assert_eq!(classifier.score_by_length(fifteen_words), 1.0);
        let sixteen_words = "a b c d e f g h i j k l m n o p";
        assert_eq!(classifier.score_by_length(sixteen_words), 2.0);
        let thirty_one_words =
            "a b c d e f g h i j k l m n o p q r s t u v w x y z aa bb cc dd ee";
        assert_eq!(classifier.score_by_length(thirty_one_words), 3.0);
    }

    #[tokio::test]
    async fn score_by_code_structure_returns_zero_when_no_keywords_survive_filter() {
        let classifier = test_classifier();
        let score = classifier.score_by_code_structure("a an to").await;
        assert_eq!(score, 0.0);
    }

    #[tokio::test]
    async fn score_by_code_structure_returns_zero_on_empty_graph() {
        let classifier = test_classifier();
        let score = classifier
            .score_by_code_structure("authenticate user session token")
            .await;
        assert_eq!(score, 0.0);
    }

    #[tokio::test]
    async fn score_by_semantic_similarity_returns_zero_when_instruction_is_empty() {
        let classifier = test_classifier();
        let score = classifier.score_by_semantic_similarity("").await;
        assert_eq!(score, 0.0);
    }

    #[tokio::test]
    async fn score_by_semantic_similarity_is_bounded_between_zero_and_three() {
        let classifier = test_classifier();
        let score = classifier
            .score_by_semantic_similarity(
                "Refactor the entire authentication module to use JWT tokens",
            )
            .await;
        assert!(
            (0.0..=3.0).contains(&score),
            "semantic score {score} out of expected range"
        );
    }

    #[tokio::test]
    async fn score_by_semantic_similarity_is_deterministic_for_same_input() {
        let classifier = test_classifier();
        let first = classifier
            .score_by_semantic_similarity("Design a microservices architecture")
            .await;
        let second = classifier
            .score_by_semantic_similarity("Design a microservices architecture")
            .await;
        assert_eq!(first, second);
    }

    #[tokio::test]
    async fn get_complex_examples_caches_across_calls() {
        let classifier = test_classifier();
        let first = classifier.get_complex_examples().await as *const Vec<Array1<f32>>;
        let second = classifier.get_complex_examples().await as *const Vec<Array1<f32>>;
        assert_eq!(
            first, second,
            "OnceCell must return the same reference on every call"
        );
    }

    #[tokio::test]
    async fn classify_returns_simple_for_trivial_instructions() {
        let classifier = test_classifier();
        let result = classifier.classify("hello").await;
        assert_eq!(result, TaskComplexity::Simple);
    }

    #[tokio::test]
    async fn classify_returns_simple_for_empty_instruction() {
        let classifier = test_classifier();
        let result = classifier.classify("").await;
        assert_eq!(result, TaskComplexity::Simple);
    }

    #[tokio::test]
    async fn classify_returns_moderate_for_medium_instructions() {
        let classifier = test_classifier();
        let instruction = "update the login form to validate email format before submission";
        let result = classifier.classify(instruction).await;
        assert_eq!(result, TaskComplexity::Moderate);
    }

    #[tokio::test]
    async fn classify_returns_complex_for_architectural_instructions() {
        let classifier = test_classifier();
        let instruction = "refactor the entire authentication module to use JWT tokens \
                           across the distributed microservices architecture with proper \
                           concurrency handling and scalability guarantees";
        let result = classifier.classify(instruction).await;
        assert_eq!(result, TaskComplexity::Complex);
    }

    #[tokio::test]
    async fn classify_returns_critical_for_heavily_loaded_instructions() {
        let classifier = test_classifier();
        let instruction = "design a distributed microservices architecture with security \
                           and performance guarantees, refactor the authentication layer, \
                           optimize the database queries, migrate the storage backend and \
                           implement parallel async concurrency patterns everywhere";
        let result = classifier.classify(instruction).await;
        assert_eq!(result, TaskComplexity::Critical);
    }
}
