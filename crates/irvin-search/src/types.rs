//! Data structures shared across the search indexer, retriever and persistence
//! layers. This module is intentionally small and free of runtime dependencies
//! beyond `serde` and `petgraph` so that every other module in the crate can
//! import it without pulling in heavy transitive dependencies.

use irvin_core::{CodeNode, EntityType, RelationType};
use petgraph::graph::DiGraph;
use serde::{Deserialize, Serialize};

/// Minimal indexable unit of code.
///
/// A `SearchChunk` is the atomic record that the BM25 posting lists, the vector
/// index and the metadata map all agree on. The `id` field is the cross-index
/// key and follows the convention `{entity_type}:{file_path}:{name}` so that
/// collisions across files are impossible and the id is human-readable in logs
/// and persisted snapshots.
///
/// The `content` field is what gets tokenized by BM25 and embedded by the
/// sentence model. It typically contains the function signature followed by the
/// source body, which gives both retrievers enough signal to rank the chunk
/// highly for queries that mention either the name or the implementation
/// details.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchChunk {
    /// Unique identifier following the pattern `{entity_type}:{file_path}:{name}`.
    pub id: String,
    /// Corresponding node ID in the `CodeGraph`.
    pub node_id: String,
    /// File path relative to the repository root.
    pub file_path: String,
    /// Full source code content (signature plus body).
    pub content: String,
    /// Type of the code entity.
    pub entity_type: EntityType,
    /// Short name of the entity.
    pub name: String,
    /// Signature for functions and classes, empty for other entity types.
    pub signature: String,
    /// IDs of related nodes (outgoing and incoming edges in the graph).
    pub relations: Vec<String>,
    /// Start line in the source file, 1-indexed, zero when unknown.
    pub line_start: usize,
    /// End line in the source file, 1-indexed, zero when unknown.
    pub line_end: usize,
}

/// Single search result enriched with the structural neighborhood of the
/// matched chunk.
///
/// The `score` field is the fused relevance value produced by the retriever
/// after combining the normalized BM25 and vector scores with the configured
/// alpha weight and agreement bonus. The original per-signal scores are kept
/// in `bm25_score` and `vector_score` so that callers can implement their own
/// re-ranking or display the breakdown to the user.
///
/// The `subgraph` is a shallow expansion of the matched chunk pulled from the
/// code graph at retrieval time. It is returned as an owned `DiGraph` rather
/// than a reference because the retriever may be serving many concurrent
/// queries and the graph itself is behind a `RwLock`.
#[derive(Debug, Clone)]
pub struct SearchResult {
    /// The matched code chunk.
    pub chunk: SearchChunk,
    /// Combined relevance score after fusion.
    pub score: f32,
    /// Normalized BM25 text relevance score in `[0, 1]`.
    pub bm25_score: f32,
    /// Normalized vector similarity score in `[0, 1]`.
    pub vector_score: f32,
    /// Related code graph subgraph expanded around the matched chunk.
    pub subgraph: DiGraph<CodeNode, RelationType>,
    /// Pre-formatted context string ready for LLM consumption.
    pub formatted_context: String,
}

/// Aggregate statistics describing the current state of a search index.
///
/// The `last_built` timestamp is stored as seconds since the UNIX epoch so the
/// struct remains `Copy`-friendly and serializes to a compact JSON number. A
/// value of `None` means the index has never been built, which is the case for
/// a freshly constructed `SearchIndex` before the first call to
/// `build_full_index`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SearchStats {
    /// Total number of indexed chunks.
    pub chunk_count: usize,
    /// Total number of distinct files that contributed at least one chunk.
    pub file_count: usize,
    /// Chunk count grouped by entity type label.
    pub by_entity_type: std::collections::HashMap<String, usize>,
    /// UNIX timestamp in seconds when the index was last built.
    pub last_built: Option<u64>,
    /// Wall-clock time taken by the last build, in milliseconds.
    pub build_time_ms: u64,
}

/// Filter for restricting a search query to a subset of entity types.
///
/// The filter is applied after scoring, during the result-building phase, so a
/// query that matches many chunks of the wrong type still pays the retrieval
/// cost. This is a deliberate trade-off: applying the filter earlier would
/// require either running two separate retrievals or teaching the vector index
/// about entity-type partitions, both of which add complexity that is not
/// justified for the typical top-k values used in code search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EntityTypeFilter {
    /// Match every entity type.
    All,
    /// Functions and methods only.
    Function,
    /// Classes, structs, enums and traits.
    Class,
    /// File-level nodes.
    File,
    /// Import statements.
    Import,
}

impl EntityTypeFilter {
    /// Parses a filter from a user-supplied string.
    ///
    /// The comparison is case-insensitive and accepts a few common aliases:
    /// `func`, `method` and `fn` all map to `Function`; `struct`, `enum` and
    /// `trait` all map to `Class`; `*` is accepted as a synonym for `All`.
    /// Returns `None` when the input does not match any known variant so the
    /// caller can decide whether to fall back to `All` or report an error.
    #[must_use]
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_lowercase().as_str() {
            "all" | "*" => Some(Self::All),
            "function" | "func" | "method" | "fn" => Some(Self::Function),
            "class" | "struct" | "enum" | "trait" => Some(Self::Class),
            "file" => Some(Self::File),
            "import" | "use" => Some(Self::Import),
            _ => None,
        }
    }

    /// Returns true when `entity` satisfies this filter.
    ///
    /// `EntityType::External` is intentionally not exposed as a filter variant
    /// because external symbols are not indexed as chunks in the first place.
    /// Passing `External` here always returns `false` unless the filter is
    /// `All`, which matches everything.
    #[must_use]
    pub fn matches(self, entity: EntityType) -> bool {
        match self {
            Self::All => true,
            Self::Function => matches!(entity, EntityType::Function),
            Self::Class => matches!(entity, EntityType::Class),
            Self::File => matches!(entity, EntityType::File),
            Self::Import => matches!(entity, EntityType::Import),
        }
    }
}

impl Default for EntityTypeFilter {
    fn default() -> Self {
        Self::All
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_chunk(id: &str, entity_type: EntityType, content: &str) -> SearchChunk {
        SearchChunk {
            id: id.to_string(),
            node_id: id.to_string(),
            file_path: format!("src/{}.rs", id),
            content: content.to_string(),
            entity_type,
            name: id.to_string(),
            signature: format!("fn {}()", id),
            relations: Vec::new(),
            line_start: 1,
            line_end: 5,
        }
    }

    #[test]
    fn from_str_opt_accepts_canonical_names() {
        assert_eq!(EntityTypeFilter::from_str_opt("all"), Some(EntityTypeFilter::All));
        assert_eq!(
            EntityTypeFilter::from_str_opt("function"),
            Some(EntityTypeFilter::Function)
        );
        assert_eq!(
            EntityTypeFilter::from_str_opt("class"),
            Some(EntityTypeFilter::Class)
        );
        assert_eq!(
            EntityTypeFilter::from_str_opt("file"),
            Some(EntityTypeFilter::File)
        );
        assert_eq!(
            EntityTypeFilter::from_str_opt("import"),
            Some(EntityTypeFilter::Import)
        );
    }

    #[test]
    fn from_str_opt_accepts_common_aliases() {
        assert_eq!(
            EntityTypeFilter::from_str_opt("func"),
            Some(EntityTypeFilter::Function)
        );
        assert_eq!(
            EntityTypeFilter::from_str_opt("method"),
            Some(EntityTypeFilter::Function)
        );
        assert_eq!(
            EntityTypeFilter::from_str_opt("fn"),
            Some(EntityTypeFilter::Function)
        );
        assert_eq!(
            EntityTypeFilter::from_str_opt("struct"),
            Some(EntityTypeFilter::Class)
        );
        assert_eq!(
            EntityTypeFilter::from_str_opt("enum"),
            Some(EntityTypeFilter::Class)
        );
        assert_eq!(
            EntityTypeFilter::from_str_opt("trait"),
            Some(EntityTypeFilter::Class)
        );
        assert_eq!(
            EntityTypeFilter::from_str_opt("use"),
            Some(EntityTypeFilter::Import)
        );
        assert_eq!(
            EntityTypeFilter::from_str_opt("*"),
            Some(EntityTypeFilter::All)
        );
    }

    #[test]
    fn from_str_opt_is_case_insensitive_and_trims_whitespace() {
        assert_eq!(
            EntityTypeFilter::from_str_opt("FUNCTION"),
            Some(EntityTypeFilter::Function)
        );
        assert_eq!(
            EntityTypeFilter::from_str_opt("Func"),
            Some(EntityTypeFilter::Function)
        );
        assert_eq!(
            EntityTypeFilter::from_str_opt("  class  "),
            Some(EntityTypeFilter::Class)
        );
        assert_eq!(
            EntityTypeFilter::from_str_opt("\tALL\n"),
            Some(EntityTypeFilter::All)
        );
    }

    #[test]
    fn from_str_opt_returns_none_for_unknown_input() {
        assert_eq!(EntityTypeFilter::from_str_opt("invalid"), None);
        assert_eq!(EntityTypeFilter::from_str_opt(""), None);
        assert_eq!(EntityTypeFilter::from_str_opt("variable"), None);
        assert_eq!(EntityTypeFilter::from_str_opt("external"), None);
    }

    #[test]
    fn matches_returns_true_for_matching_entity_types() {
        assert!(EntityTypeFilter::All.matches(EntityType::Function));
        assert!(EntityTypeFilter::All.matches(EntityType::Class));
        assert!(EntityTypeFilter::All.matches(EntityType::File));
        assert!(EntityTypeFilter::All.matches(EntityType::Import));
        assert!(EntityTypeFilter::All.matches(EntityType::External));

        assert!(EntityTypeFilter::Function.matches(EntityType::Function));
        assert!(EntityTypeFilter::Class.matches(EntityType::Class));
        assert!(EntityTypeFilter::File.matches(EntityType::File));
        assert!(EntityTypeFilter::Import.matches(EntityType::Import));
    }

    #[test]
    fn matches_returns_false_for_non_matching_entity_types() {
        assert!(!EntityTypeFilter::Function.matches(EntityType::Class));
        assert!(!EntityTypeFilter::Function.matches(EntityType::File));
        assert!(!EntityTypeFilter::Function.matches(EntityType::Import));
        assert!(!EntityTypeFilter::Function.matches(EntityType::External));

        assert!(!EntityTypeFilter::Class.matches(EntityType::Function));
        assert!(!EntityTypeFilter::File.matches(EntityType::Function));
        assert!(!EntityTypeFilter::Import.matches(EntityType::Function));
    }

    #[test]
    fn external_entity_only_matches_all_filter() {
        assert!(EntityTypeFilter::All.matches(EntityType::External));
        assert!(!EntityTypeFilter::Function.matches(EntityType::External));
        assert!(!EntityTypeFilter::Class.matches(EntityType::External));
        assert!(!EntityTypeFilter::File.matches(EntityType::External));
        assert!(!EntityTypeFilter::Import.matches(EntityType::External));
    }

    #[test]
    fn default_filter_is_all() {
        assert_eq!(EntityTypeFilter::default(), EntityTypeFilter::All);
    }

    #[test]
    fn entity_type_filter_can_be_used_as_hash_map_key() {
        use std::collections::HashMap;

        let mut map: HashMap<EntityTypeFilter, usize> = HashMap::new();
        map.insert(EntityTypeFilter::Function, 42);
        map.insert(EntityTypeFilter::Class, 7);

        assert_eq!(map.get(&EntityTypeFilter::Function), Some(&42));
        assert_eq!(map.get(&EntityTypeFilter::Class), Some(&7));
        assert_eq!(map.get(&EntityTypeFilter::All), None);
    }

    #[test]
    fn search_chunk_roundtrips_through_json() {
        let original = make_chunk("validate_token", EntityType::Function, "fn validate_token() {}");
        let json = serde_json::to_string(&original).expect("serialize");
        let restored: SearchChunk = serde_json::from_str(&json).expect("deserialize");

        assert_eq!(restored.id, "validate_token");
        assert_eq!(restored.entity_type, EntityType::Function);
        assert_eq!(restored.content, "fn validate_token() {}");
        assert_eq!(restored.line_start, 1);
        assert_eq!(restored.line_end, 5);
    }

    #[test]
    fn search_chunk_preserves_all_entity_types_through_json() {
        for entity_type in [
            EntityType::Function,
            EntityType::Class,
            EntityType::File,
            EntityType::Import,
            EntityType::External,
        ] {
            let chunk = make_chunk("symbol", entity_type, "content");
            let json = serde_json::to_string(&chunk).expect("serialize");
            let restored: SearchChunk = serde_json::from_str(&json).expect("deserialize");
            assert_eq!(
                restored.entity_type, entity_type,
                "entity_type {:?} did not survive JSON roundtrip",
                entity_type
            );
        }
    }

    #[test]
    fn search_stats_default_is_empty() {
        let stats = SearchStats::default();
        assert_eq!(stats.chunk_count, 0);
        assert_eq!(stats.file_count, 0);
        assert!(stats.by_entity_type.is_empty());
        assert_eq!(stats.last_built, None);
        assert_eq!(stats.build_time_ms, 0);
    }

    #[test]
    fn search_stats_roundtrips_through_json() {
        let mut by_entity = std::collections::HashMap::new();
        by_entity.insert("function".to_string(), 42);
        by_entity.insert("class".to_string(), 7);

        let original = SearchStats {
            chunk_count: 100,
            file_count: 25,
            by_entity_type: by_entity,
            last_built: Some(1_700_000_000),
            build_time_ms: 1234,
        };

        let json = serde_json::to_string(&original).expect("serialize");
        let restored: SearchStats = serde_json::from_str(&json).expect("deserialize");

        assert_eq!(restored.chunk_count, 100);
        assert_eq!(restored.file_count, 25);
        assert_eq!(restored.by_entity_type.get("function"), Some(&42));
        assert_eq!(restored.by_entity_type.get("class"), Some(&7));
        assert_eq!(restored.last_built, Some(1_700_000_000));
        assert_eq!(restored.build_time_ms, 1234);
    }

    #[test]
    fn search_stats_deserializes_missing_last_built_as_none() {
        let json = r#"{
            "chunk_count": 5,
            "file_count": 2,
            "by_entity_type": {},
            "build_time_ms": 100
        }"#;

        let stats: SearchStats = serde_json::from_str(json).expect("deserialize");
        assert_eq!(stats.last_built, None);
        assert_eq!(stats.chunk_count, 5);
    }

    #[test]
    fn entity_type_filter_roundtrips_through_json() {
        for filter in [
            EntityTypeFilter::All,
            EntityTypeFilter::Function,
            EntityTypeFilter::Class,
            EntityTypeFilter::File,
            EntityTypeFilter::Import,
        ] {
            let json = serde_json::to_string(&filter).expect("serialize");
            let restored: EntityTypeFilter = serde_json::from_str(&json).expect("deserialize");
            assert_eq!(restored, filter);
        }
    }

    #[test]
    fn search_result_is_cloneable() {
        let chunk = make_chunk("my_func", EntityType::Function, "fn my_func() {}");
        let result = SearchResult {
            chunk,
            score: 0.95,
            bm25_score: 0.8,
            vector_score: 0.7,
            subgraph: DiGraph::new(),
            formatted_context: "context".to_string(),
        };

        let cloned = result.clone();
        assert_eq!(cloned.score, 0.95);
        assert_eq!(cloned.chunk.id, "my_func");
        assert_eq!(cloned.formatted_context, "context");
    }
}
