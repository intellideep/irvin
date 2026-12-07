//! Tunable parameters for the search subsystem.
//!
//! `SearchConfig` is the single source of truth for every knob that affects how
//! the index is built, how queries are scored and how results are ranked. It is
//! constructed from a `SearchSubsystemConfig` (the wire-compatible struct shared
//! across the Irvin workspace) and enriched with search-specific defaults that
//! do not belong in the global configuration layer.
//!
//! The config is immutable once built. A `SearchIndex` stores it behind an `Arc`
//! and consults it on every query, so callers that need to tweak a parameter at
//! runtime must build a new index rather than mutating the existing one. This
//! keeps the retrieval path lock-free and makes the persisted snapshot
//! self-describing: an index saved with one config can be loaded back and behave
//! identically even if the global defaults have changed in the meantime.

use irvin_config::SearchSubsystemConfig;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Dimension of the sentence embeddings produced by the all-MiniLM-L6-v2 model.
///
/// This is the only embedding model currently supported by the search crate, so
/// the value is exposed as a constant rather than a configurable field. If a
/// second model is added in the future, the dimension should move into
/// `SearchConfig` and be persisted alongside the index so that loading a
/// snapshot built with a different model fails fast instead of producing
/// garbage cosine similarities.
pub const EMBEDDING_DIM: usize = 384;

/// Default multiplier applied to `top_k` when querying the vector index.
///
/// Retrieving more candidates than strictly needed gives the hybrid fusion step
/// room to promote documents that score well on both axes. A value of three has
/// empirically worked well for code search corpora up to a few hundred
/// thousand chunks; going higher increases latency linearly without measurable
/// recall gains on the benchmarks we run.
pub const DEFAULT_VECTOR_OVERSAMPLE: usize = 3;

/// Default bonus added to the fused score when a document appears in both the
/// BM25 and vector result sets.
///
/// The bonus rewards agreement between the two retrieval signals and is
/// expressed as a fraction of the larger of the two normalized scores. A value
/// of 0.1 is small enough to never invert the ranking produced by the weighted
/// sum, but large enough to break ties in favour of documents that both
/// retrievers agree on.
pub const DEFAULT_AGREEMENT_BONUS: f32 = 0.1;

/// Minimum token length accepted by the BM25 tokenizer.
///
/// Tokens shorter than this are dropped because they are almost always
/// substrings of real identifiers (`fn`, `if`, `i`, `x`) and pollute the
/// posting lists with noise. Two characters is the smallest value that still
/// keeps meaningful bigrams like `ok` or `id` while filtering single-letter
/// loop variables.
pub const DEFAULT_MIN_TOKEN_LEN: usize = 2;

/// Validated, immutable configuration for a search index.
///
/// Instances are cheap to clone (the struct is small and usually held behind an
/// `Arc`) and safe to share across threads. Every field has a documented
/// default and a validation rule enforced by [`SearchConfig::try_from`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchConfig {
    /// Cap on the number of documents a single BM25 posting list can hold
    /// before the oldest entries are evicted. Bounds memory on repositories
    /// with very common tokens like `return` or `function`.
    pub max_postings_per_term: usize,
    /// Maximum number of embedding computations dispatched concurrently during
    /// index build. Each task holds a clone of the sentence embedder, so this
    /// is effectively the peak parallelism of the build phase.
    pub embedding_concurrency: usize,
    /// Default `top_k` used by [`hybrid_search`] when the caller passes `0`.
    pub default_top_k: usize,
    /// Default `alpha` used by [`hybrid_search`] when the caller passes a
    /// value outside `[0.0, 1.0]`. `1.0` means pure BM25, `0.0` means pure
    /// vector search, `0.5` gives equal weight to both.
    pub default_alpha: f32,
    /// Default graph expansion depth used to enrich each result with its
    /// structural neighborhood. `1` returns only direct callers/callees, `2`
    /// adds the next hop and so on.
    pub default_depth: usize,
    /// HNSW connectivity (number of edges per node). Higher values improve
    /// recall at the cost of memory and insertion latency.
    pub hnsw_connectivity: usize,
    /// HNSW search expansion factor used during insertions.
    pub hnsw_expansion_add: usize,
    /// HNSW search expansion factor used during queries.
    pub hnsw_expansion_search: usize,
    /// Multiplier applied to `top_k` when querying the vector index. A value
    /// of `3` means the vector retriever returns `3 * top_k` candidates so
    /// the fusion step has room to promote documents that agree with BM25.
    pub vector_oversample: usize,
    /// Bonus added to the fused score when a document appears in both the
    /// BM25 and vector result sets, expressed as a fraction of the larger of
    /// the two normalized scores.
    pub agreement_bonus: f32,
    /// Minimum token length accepted by the BM25 tokenizer. Tokens shorter
    /// than this are dropped alongside stopwords.
    pub min_token_len: usize,
    /// Expected dimension of the embedding vectors. Must match the output of
    /// the sentence embedder used at build time; loading a snapshot whose
    /// stored dimension differs from the active embedder fails fast.
    pub embedding_dim: usize,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self::from_subsystem(&SearchSubsystemConfig::default())
    }
}

impl SearchConfig {
    /// Builds a `SearchConfig` from the wire-compatible `SearchSubsystemConfig`
    /// applying search-specific defaults for the fields that are not part of
    /// the global configuration layer.
    #[must_use]
    pub fn from_subsystem(subsystem: &SearchSubsystemConfig) -> Self {
        Self {
            max_postings_per_term: subsystem.max_postings_per_term,
            embedding_concurrency: subsystem.embedding_concurrency,
            default_top_k: subsystem.default_top_k,
            default_alpha: subsystem.default_alpha,
            default_depth: subsystem.default_depth,
            hnsw_connectivity: subsystem.hnsw_connectivity,
            hnsw_expansion_add: subsystem.hnsw_expansion_add,
            hnsw_expansion_search: subsystem.hnsw_expansion_search,
            vector_oversample: DEFAULT_VECTOR_OVERSAMPLE,
            agreement_bonus: DEFAULT_AGREEMENT_BONUS,
            min_token_len: DEFAULT_MIN_TOKEN_LEN,
            embedding_dim: EMBEDDING_DIM,
        }
    }

    /// Wraps the config in an `Arc` ready to be stored inside a `SearchIndex`.
    #[must_use]
    pub fn into_shared(self) -> Arc<Self> {
        Arc::new(self)
    }

    /// Validates every field against its documented invariants.
    ///
    /// Returns a human-readable error describing the first invalid field
    /// encountered. Callers are expected to run this once at index
    /// construction time and treat a failure as a configuration error rather
    /// than a runtime one.
    pub fn validate(&self) -> Result<(), SearchConfigError> {
        if self.max_postings_per_term == 0 {
            return Err(SearchConfigError::InvalidField {
                field: "max_postings_per_term",
                reason: "must be greater than zero",
            });
        }
        if self.embedding_concurrency == 0 {
            return Err(SearchConfigError::InvalidField {
                field: "embedding_concurrency",
                reason: "must be greater than zero",
            });
        }
        if self.default_top_k == 0 {
            return Err(SearchConfigError::InvalidField {
                field: "default_top_k",
                reason: "must be greater than zero",
            });
        }
        if !(0.0..=1.0).contains(&self.default_alpha) {
            return Err(SearchConfigError::InvalidField {
                field: "default_alpha",
                reason: "must be in the range [0.0, 1.0]",
            });
        }
        if self.hnsw_connectivity == 0 {
            return Err(SearchConfigError::InvalidField {
                field: "hnsw_connectivity",
                reason: "must be greater than zero",
            });
        }
        if self.vector_oversample == 0 {
            return Err(SearchConfigError::InvalidField {
                field: "vector_oversample",
                reason: "must be greater than zero",
            });
        }
        if self.agreement_bonus < 0.0 {
            return Err(SearchConfigError::InvalidField {
                field: "agreement_bonus",
                reason: "must be non-negative",
            });
        }
        if self.min_token_len == 0 {
            return Err(SearchConfigError::InvalidField {
                field: "min_token_len",
                reason: "must be greater than zero",
            });
        }
        if self.embedding_dim == 0 {
            return Err(SearchConfigError::InvalidField {
                field: "embedding_dim",
                reason: "must be greater than zero",
            });
        }
        Ok(())
    }

    /// Returns `true` when the two configs are compatible for the purpose of
    /// loading a persisted snapshot.
    ///
    /// Two configs are compatible when they agree on the embedding dimension
    /// (which determines the shape of every stored vector) and on the BM25
    /// posting-list cap (which affects how the snapshot was pruned before
    /// being written). The remaining fields are retrieval-time knobs that can
    /// safely differ between the writer and the reader.
    #[must_use]
    pub fn is_load_compatible_with(&self, persisted: &Self) -> bool {
        self.embedding_dim == persisted.embedding_dim
            && self.max_postings_per_term == persisted.max_postings_per_term
    }
}

/// Error returned by [`SearchConfig::validate`].
#[derive(Debug, Clone, thiserror::Error)]
pub enum SearchConfigError {
    /// A configuration field has an invalid value.
    #[error("invalid search config field `{field}`: {reason}")]
    InvalidField {
        /// Name of the invalid field.
        field: &'static str,
        /// Human-readable explanation of why the value is invalid.
        reason: &'static str,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_valid() {
        let config = SearchConfig::default();
        config.validate().expect("default config must validate");
    }

    #[test]
    fn from_subsystem_preserves_all_fields() {
        let mut subsystem = SearchSubsystemConfig::default();
        subsystem.max_postings_per_term = 1234;
        subsystem.embedding_concurrency = 16;
        subsystem.default_top_k = 7;
        subsystem.default_alpha = 0.42;
        subsystem.default_depth = 3;
        subsystem.hnsw_connectivity = 32;

        let config = SearchConfig::from_subsystem(&subsystem);

        assert_eq!(config.max_postings_per_term, 1234);
        assert_eq!(config.embedding_concurrency, 16);
        assert_eq!(config.default_top_k, 7);
        assert!((config.default_alpha - 0.42).abs() < f32::EPSILON);
        assert_eq!(config.default_depth, 3);
        assert_eq!(config.hnsw_connectivity, 32);
        assert_eq!(config.vector_oversample, DEFAULT_VECTOR_OVERSAMPLE);
        assert!((config.agreement_bonus - DEFAULT_AGREEMENT_BONUS).abs() < f32::EPSILON);
        assert_eq!(config.embedding_dim, EMBEDDING_DIM);
    }

    #[test]
    fn validate_rejects_zero_postings_cap() {
        let mut config = SearchConfig::default();
        config.max_postings_per_term = 0;
        let err = config.validate().unwrap_err();
        assert!(err.to_string().contains("max_postings_per_term"));
    }

    #[test]
    fn validate_rejects_alpha_out_of_range() {
        let mut config = SearchConfig::default();
        config.default_alpha = 1.5;
        assert!(config.validate().is_err());

        config.default_alpha = -0.1;
        assert!(config.validate().is_err());
    }

    #[test]
    fn validate_rejects_negative_agreement_bonus() {
        let mut config = SearchConfig::default();
        config.agreement_bonus = -0.05;
        assert!(config.validate().is_err());
    }

    #[test]
    fn load_compatibility_depends_on_dim_and_postings() {
        let a = SearchConfig::default();
        let mut b = a.clone();
        assert!(a.is_load_compatible_with(&b));

        b.default_top_k = 999;
        assert!(a.is_load_compatible_with(&b), "retrieval knobs may differ");

        b = a.clone();
        b.embedding_dim = 768;
        assert!(!a.is_load_compatible_with(&b), "different dims are incompatible");

        b = a.clone();
        b.max_postings_per_term = 10_000;
        assert!(
            !a.is_load_compatible_with(&b),
            "different posting caps are incompatible"
        );
    }

    #[test]
    fn config_roundtrips_through_serde() {
        let original = SearchConfig {
            max_postings_per_term: 42,
            embedding_concurrency: 8,
            default_top_k: 5,
            default_alpha: 0.3,
            default_depth: 2,
            hnsw_connectivity: 16,
            hnsw_expansion_add: 100,
            hnsw_expansion_search: 100,
            vector_oversample: 4,
            agreement_bonus: 0.15,
            min_token_len: 3,
            embedding_dim: 384,
        };
        let json = serde_json::to_string(&original).unwrap();
        let restored: SearchConfig = serde_json::from_str(&json).unwrap();

        assert_eq!(restored.max_postings_per_term, 42);
        assert_eq!(restored.vector_oversample, 4);
        assert!((restored.agreement_bonus - 0.15).abs() < f32::EPSILON);
        assert_eq!(restored.min_token_len, 3);
    }
}
