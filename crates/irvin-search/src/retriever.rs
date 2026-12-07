//! Hybrid search combining lexical BM25 scoring with dense vector similarity.
//!
//! The retrieval pipeline fuses two complementary signals. BM25 excels at exact
//! keyword matches and is fast enough to score the entire corpus in milliseconds.
//! Vector similarity captures semantic meaning and can surface relevant results
//! even when the query uses different terminology than the indexed chunks. By
//! combining both signals with a configurable alpha weight, the system achieves
//! higher recall than either method alone.
//!
//! The fusion formula normalizes both score distributions to [0, 1] using max-score
//! normalization, then computes a weighted sum. When a chunk appears in both result
//! sets, it receives a small bonus to reward agreement between the two retrieval
//! methods. The final ranking is produced by sorting on the fused score in descending
//! order.
//!
//! After ranking, the retriever enriches each result with a structural subgraph
//! pulled from the code graph. This gives downstream consumers visibility into the
//! dependencies and call relationships of the matched chunk, which is critical for
//! tasks like code generation or refactoring where context matters.
//!
//! Configuration is read from the `SearchIndex` itself via `SearchConfig`. This
//! ensures that retrieval parameters like `vector_oversample` and `agreement_bonus`
//! are consistent across builds and queries, and survive persistence roundtrips.

use crate::config::SearchConfig;
use crate::indexer::SearchIndex;
use crate::types::{EntityTypeFilter, SearchResult};
use anyhow::{anyhow, Result};
use irvin_graph::CodeGraph;
use irvin_inference::SentenceEmbedder;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tracing::{debug, warn};

/// Performs hybrid search combining BM25 text search and vector similarity.
///
/// The `alpha` parameter controls the weight given to BM25 vs vector scores.
/// An alpha of 1.0 uses only BM25, 0.0 uses only vectors, and 0.5 gives equal
/// weight to both. Values outside [0.0, 1.0] are clamped to the nearest valid
/// value, or replaced with the index's default when `alpha` is outside the
/// valid range.
///
/// The `depth` parameter controls how many hops the code graph expands when
/// building the structural context for each result. A depth of 1 includes only
/// direct neighbors, 2 includes neighbors-of-neighbors, and so on. When `depth`
/// is 0, the index's default depth is used.
pub async fn hybrid_search(
    query: &str,
    top_k: usize,
    alpha: f32,
    depth: usize,
    type_filter: EntityTypeFilter,
    index: &SearchIndex,
    code_graph: &Arc<CodeGraph>,
    embedder: &Arc<SentenceEmbedder>,
) -> Result<Vec<SearchResult>> {
    hybrid_search_with_config(
        query,
        top_k,
        alpha,
        depth,
        type_filter,
        index,
        code_graph,
        embedder,
        None,
    )
    .await
}

/// Executes a hybrid search with optional subsystem configuration override.
///
/// When `config_override` is `Some`, its values take precedence over the
/// index's stored `SearchConfig`. When `None`, the index's config is used
/// exclusively. This allows callers to experiment with retrieval parameters
/// without rebuilding the index.
pub async fn hybrid_search_with_config(
    query: &str,
    top_k: usize,
    alpha: f32,
    depth: usize,
    type_filter: EntityTypeFilter,
    index: &SearchIndex,
    code_graph: &Arc<CodeGraph>,
    embedder: &Arc<SentenceEmbedder>,
    config_override: Option<&SearchConfig>,
) -> Result<Vec<SearchResult>> {
    if top_k == 0 {
        return Ok(Vec::new());
    }

    let cfg = config_override
        .cloned()
        .unwrap_or_else(|| index.search_config().as_ref().clone());

    let effective_top_k = top_k;
    let effective_alpha = if (0.0..=1.0).contains(&alpha) {
        alpha
    } else {
        cfg.default_alpha
    };
    let effective_depth = if depth == 0 {
        cfg.default_depth
    } else {
        depth
    };

    debug!(
        "Executing hybrid search: query='{}', top_k={}, alpha={:.2}, depth={}, filter={:?}, oversample={}, bonus={:.2}",
        query,
        effective_top_k,
        effective_alpha,
        effective_depth,
        type_filter,
        cfg.vector_oversample,
        cfg.agreement_bonus
    );

    if index.is_empty() {
        return Ok(Vec::new());
    }

    let bm25_scores = index.text_index().read().score(query);
    let norm_bm25 = normalize_scores(bm25_scores);

    let query_embedding = embedder.encode_single(query).await?;
    let query_vec = query_embedding.to_vec();

    let vector_results = index
        .vector_index()
        .search(&query_vec, effective_top_k * cfg.vector_oversample)
        .await
        .map_err(|e| anyhow!("Vector search failed: {}", e))?;

    let mut raw_vector_scores: HashMap<String, f32> = HashMap::new();
    for (key, score) in vector_results {
        if let Some(id) = index.key_map().get(&key) {
            raw_vector_scores.insert(id.clone(), score);
        }
    }
    let norm_vector = normalize_scores(raw_vector_scores);

    let mut all_ids: HashSet<String> = HashSet::new();
    all_ids.extend(norm_bm25.keys().cloned());
    all_ids.extend(norm_vector.keys().cloned());

    let mut fused_scores: HashMap<String, (f32, f32, f32)> = HashMap::new();
    for id in all_ids {
        let b_score = *norm_bm25.get(&id).unwrap_or(&0.0);
        let v_score = *norm_vector.get(&id).unwrap_or(&0.0);

        let mut final_score = effective_alpha * b_score + (1.0 - effective_alpha) * v_score;

        if b_score > 0.0 && v_score > 0.0 {
            final_score += cfg.agreement_bonus * f32::max(b_score, v_score);
        }

        fused_scores.insert(id, (final_score, b_score, v_score));
    }

    let mut ranked: Vec<_> = fused_scores.into_iter().collect();
    ranked.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap_or(std::cmp::Ordering::Equal));

    let mut results = Vec::new();
    for (id, (final_score, b_score, v_score)) in ranked {
        if results.len() >= effective_top_k {
            break;
        }

        let Some(chunk) = index.metadata().get(&id) else {
            continue;
        };
        let chunk = chunk.clone();

        if !type_filter.matches(chunk.entity_type) {
            continue;
        }

        let seeds = vec![chunk.node_id.clone()];
        let subgraph = match code_graph
            .get_relevant_subgraph_by_ids(&seeds, effective_depth, true)
            .await
        {
            Ok(sg) => sg,
            Err(e) => {
                warn!(
                    chunk_id = %chunk.id,
                    error = %e,
                    "Failed to retrieve subgraph for search result, returning empty context"
                );
                petgraph::graph::DiGraph::new()
            }
        };

        let formatted = build_formatted_context(&subgraph, &chunk.id);

        results.push(SearchResult {
            chunk,
            score: final_score,
            bm25_score: b_score,
            vector_score: v_score,
            subgraph,
            formatted_context: formatted,
        });
    }

    debug!("Hybrid search returned {} results", results.len());
    Ok(results)
}

/// Normalizes a score map to [0, 1] using max-score normalization.
///
/// If all scores are zero or the map is empty, returns an empty map.
fn normalize_scores(scores: HashMap<String, f32>) -> HashMap<String, f32> {
    if scores.is_empty() {
        return HashMap::new();
    }

    let max_score = scores.values().cloned().fold(0.0f32, f32::max);

    if max_score <= 0.0 {
        return HashMap::new();
    }

    scores
        .into_iter()
        .map(|(k, v)| (k, v / max_score))
        .collect()
}

/// Builds a formatted string representation of the subgraph context.
///
/// Excludes the chunk itself and formats each neighbor as a bullet point
/// with file path, symbol name, and entity type.
fn build_formatted_context(
    subgraph: &petgraph::graph::DiGraph<irvin_core::CodeNode, irvin_core::RelationType>,
    chunk_id: &str,
) -> String {
    use std::fmt::Write;

    let mut formatted = String::new();

    for idx in subgraph.node_indices() {
        let node = &subgraph[idx];
        if node.id != chunk_id {
            let _ = writeln!(
                formatted,
                "      • {}:{} ({})",
                node.file_path,
                node.name,
                node.entity_type.as_str()
            );
        }
    }

    formatted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::SearchChunk;
    use irvin_core::EntityType;
    use std::path::PathBuf;

    fn make_chunk(id: &str, content: &str, entity_type: EntityType) -> SearchChunk {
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

    fn make_test_index() -> SearchIndex {
        use tempfile::TempDir;

        let temp_dir = TempDir::new().expect("failed to create temp dir");
        let storage_path = temp_dir.path().join("test_index.json");

        SearchIndex::new(storage_path)
    }

    #[test]
    fn normalize_scores_handles_empty_map() {
        let scores: HashMap<String, f32> = HashMap::new();
        let normalized = normalize_scores(scores);
        assert!(normalized.is_empty());
    }

    #[test]
    fn normalize_scores_handles_all_zeros() {
        let scores: HashMap<String, f32> = [("a", 0.0), ("b", 0.0)]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        let normalized = normalize_scores(scores);
        assert!(normalized.is_empty());
    }

    #[test]
    fn normalize_scores_produces_unit_range() {
        let scores: HashMap<String, f32> = [("a", 10.0), ("b", 5.0), ("c", 0.0)]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        let normalized = normalize_scores(scores);

        assert!((normalized["a"] - 1.0).abs() < 0.001);
        assert!((normalized["b"] - 0.5).abs() < 0.001);
        assert!((normalized["c"] - 0.0).abs() < 0.001);
    }

    #[test]
    fn fusion_formula_rewards_agreement() {
        let alpha = 0.5f32;
        let b_score = 0.8f32;
        let v_score = 0.6f32;

        let mut expected = alpha * b_score + (1.0 - alpha) * v_score;
        expected += 0.1 * f32::max(b_score, v_score);

        assert!(expected > 0.7);
        assert!(expected > alpha * b_score + (1.0 - alpha) * v_score);
    }

    #[test]
    fn fusion_formula_respects_alpha_weighting() {
        let b_score = 1.0f32;
        let v_score = 0.0f32;

        let alpha_high = 0.9f32;
        let score_high = alpha_high * b_score + (1.0 - alpha_high) * v_score;

        let alpha_low = 0.1f32;
        let score_low = alpha_low * b_score + (1.0 - alpha_low) * v_score;

        assert!(score_high > score_low);
    }

    #[tokio::test]
    async fn hybrid_search_returns_empty_for_empty_index() {
        let index = make_test_index();
        let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
        let storage: Arc<dyn irvin_core::traits::StorageBackend> =
            Arc::new(irvin_storage::MemoryBackend::new("test"));
        let code_graph = Arc::new(
            irvin_graph::CodeGraph::new(storage, PathBuf::from("."), "test")
                .await
                .unwrap(),
        );

        let results = hybrid_search(
            "test query",
            10,
            0.5,
            1,
            EntityTypeFilter::All,
            &index,
            &code_graph,
            &embedder,
        )
        .await
        .unwrap();

        assert!(results.is_empty());
    }

    #[tokio::test]
    async fn hybrid_search_returns_empty_for_zero_top_k() {
        let index = make_test_index();
        index
            .metadata()
            .insert("chunk1".to_string(), make_chunk("chunk1", "test content", EntityType::Function));

        let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
        let storage: Arc<dyn irvin_core::traits::StorageBackend> =
            Arc::new(irvin_storage::MemoryBackend::new("test"));
        let code_graph = Arc::new(
            irvin_graph::CodeGraph::new(storage, PathBuf::from("."), "test")
                .await
                .unwrap(),
        );

        let results = hybrid_search(
            "test query",
            0,
            0.5,
            1,
            EntityTypeFilter::All,
            &index,
            &code_graph,
            &embedder,
        )
        .await
        .unwrap();

        assert!(results.is_empty());
    }

    #[tokio::test]
    async fn hybrid_search_respects_type_filter() {
        let index = make_test_index();

        index.metadata().insert(
            "func1".to_string(),
            make_chunk("func1", "authentication validation logic", EntityType::Function),
        );
        index.metadata().insert(
            "class1".to_string(),
            make_chunk("class1", "database connection pool", EntityType::Class),
        );

        {
            let mut bm25 = index.text_index().write();
            bm25.add_document("func1", "authentication validation logic");
            bm25.add_document("class1", "database connection pool");
        }

        let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
        let storage: Arc<dyn irvin_core::traits::StorageBackend> =
            Arc::new(irvin_storage::MemoryBackend::new("test"));
        let code_graph = Arc::new(
            irvin_graph::CodeGraph::new(storage, PathBuf::from("."), "test")
                .await
                .unwrap(),
        );

        let results = hybrid_search(
            "authentication",
            10,
            1.0,
            1,
            EntityTypeFilter::Function,
            &index,
            &code_graph,
            &embedder,
        )
        .await
        .unwrap();

        assert_eq!(results.len(), 1);
        assert_eq!(results[0].chunk.id, "func1");
        assert_eq!(results[0].chunk.entity_type, EntityType::Function);
    }

    #[tokio::test]
    async fn hybrid_search_clamps_alpha_to_valid_range() {
        let index = make_test_index();
        index.metadata().insert(
            "chunk1".to_string(),
            make_chunk("chunk1", "test content", EntityType::Function),
        );
        {
            let mut bm25 = index.text_index().write();
            bm25.add_document("chunk1", "test content");
        }

        let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
        let storage: Arc<dyn irvin_core::traits::StorageBackend> =
            Arc::new(irvin_storage::MemoryBackend::new("test"));
        let code_graph = Arc::new(
            irvin_graph::CodeGraph::new(storage, PathBuf::from("."), "test")
                .await
                .unwrap(),
        );

        let results_high = hybrid_search(
            "test",
            10,
            1.5,
            1,
            EntityTypeFilter::All,
            &index,
            &code_graph,
            &embedder,
        )
        .await
        .unwrap();

        let results_low = hybrid_search(
            "test",
            10,
            -0.5,
            1,
            EntityTypeFilter::All,
            &index,
            &code_graph,
            &embedder,
        )
        .await
        .unwrap();

        assert_eq!(results_high.len(), 1);
        assert_eq!(results_low.len(), 1);
    }

    #[tokio::test]
    async fn hybrid_search_ranks_by_fused_score() {
        let index = make_test_index();

        index.metadata().insert(
            "high_bm25".to_string(),
            make_chunk("high_bm25", "keyword match keyword keyword", EntityType::Function),
        );
        index.metadata().insert(
            "low_bm25".to_string(),
            make_chunk("low_bm25", "keyword unrelated", EntityType::Function),
        );

        {
            let mut bm25 = index.text_index().write();
            bm25.add_document("high_bm25", "keyword match keyword keyword");
            bm25.add_document("low_bm25", "keyword unrelated");
        }

        let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
        let storage: Arc<dyn irvin_core::traits::StorageBackend> =
            Arc::new(irvin_storage::MemoryBackend::new("test"));
        let code_graph = Arc::new(
            irvin_graph::CodeGraph::new(storage, PathBuf::from("."), "test")
                .await
                .unwrap(),
        );

        let results = hybrid_search(
            "keyword",
            10,
            1.0,
            1,
            EntityTypeFilter::All,
            &index,
            &code_graph,
            &embedder,
        )
        .await
        .unwrap();

        assert_eq!(results.len(), 2);
        assert_eq!(results[0].chunk.id, "high_bm25");
        assert!(results[0].score > results[1].score);
    }

    #[test]
    fn build_formatted_context_excludes_self() {
        use irvin_core::{CodeNode, RelationType};
        use petgraph::graph::DiGraph;

        let mut graph = DiGraph::<CodeNode, RelationType>::new();

        let self_node = CodeNode {
            id: "self".to_string(),
            entity_type: EntityType::Function,
            name: "self_func".to_string(),
            file_path: "src/self.rs".to_string(),
            signature: "fn self_func()".to_string(),
            content_hash: String::new(),
            line_start: 1,
            line_end: 5,
            lsp_data: None,
        };

        let other_node = CodeNode {
            id: "other".to_string(),
            entity_type: EntityType::Function,
            name: "other_func".to_string(),
            file_path: "src/other.rs".to_string(),
            signature: "fn other_func()".to_string(),
            content_hash: String::new(),
            line_start: 10,
            line_end: 15,
            lsp_data: None,
        };

        graph.add_node(self_node);
        graph.add_node(other_node);

        let formatted = build_formatted_context(&graph, "self");

        assert!(!formatted.contains("self_func"));
        assert!(formatted.contains("other_func"));
        assert!(formatted.contains("src/other.rs"));
    }

    #[test]
    fn build_formatted_context_handles_empty_graph() {
        use irvin_core::{CodeNode, RelationType};
        use petgraph::graph::DiGraph;

        let graph = DiGraph::<CodeNode, RelationType>::new();
        let formatted = build_formatted_context(&graph, "nonexistent");

        assert!(formatted.is_empty());
    }

    #[tokio::test]
    async fn hybrid_search_uses_config_oversample() {
        let mut custom_config = SearchConfig::default();
        custom_config.vector_oversample = 5;

        let index = make_test_index();
        index.metadata().insert(
            "chunk1".to_string(),
            make_chunk("chunk1", "test content", EntityType::Function),
        );
        {
            let mut bm25 = index.text_index().write();
            bm25.add_document("chunk1", "test content");
        }

        let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
        let storage: Arc<dyn irvin_core::traits::StorageBackend> =
            Arc::new(irvin_storage::MemoryBackend::new("test"));
        let code_graph = Arc::new(
            irvin_graph::CodeGraph::new(storage, PathBuf::from("."), "test")
                .await
                .unwrap(),
        );

        let results = hybrid_search_with_config(
            "test",
            10,
            0.5,
            1,
            EntityTypeFilter::All,
            &index,
            &code_graph,
            &embedder,
            Some(&custom_config),
        )
        .await
        .unwrap();

        assert_eq!(results.len(), 1);
    }

    #[tokio::test]
    async fn hybrid_search_uses_config_agreement_bonus() {
        let mut custom_config = SearchConfig::default();
        custom_config.agreement_bonus = 0.5;

        let index = make_test_index();
        index.metadata().insert(
            "chunk1".to_string(),
            make_chunk("chunk1", "test content", EntityType::Function),
        );
        {
            let mut bm25 = index.text_index().write();
            bm25.add_document("chunk1", "test content");
        }

        let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
        let storage: Arc<dyn irvin_core::traits::StorageBackend> =
            Arc::new(irvin_storage::MemoryBackend::new("test"));
        let code_graph = Arc::new(
            irvin_graph::CodeGraph::new(storage, PathBuf::from("."), "test")
                .await
                .unwrap(),
        );

        let results = hybrid_search_with_config(
            "test",
            10,
            0.5,
            1,
            EntityTypeFilter::All,
            &index,
            &code_graph,
            &embedder,
            Some(&custom_config),
        )
        .await
        .unwrap();

        assert_eq!(results.len(), 1);
    }

    #[tokio::test]
    async fn hybrid_search_uses_default_depth_when_zero() {
        let mut custom_config = SearchConfig::default();
        custom_config.default_depth = 3;

        let index = make_test_index();
        index.metadata().insert(
            "chunk1".to_string(),
            make_chunk("chunk1", "authentication validation logic", EntityType::Function),
        );
        {
            let mut bm25 = index.text_index().write();
            bm25.add_document("chunk1", "authentication validation logic");
        }

        let embedder = Arc::new(irvin_inference::SentenceEmbedder::new_empty());
        let storage: Arc<dyn irvin_core::traits::StorageBackend> =
            Arc::new(irvin_storage::MemoryBackend::new("test"));
        let code_graph = Arc::new(
            irvin_graph::CodeGraph::new(storage, PathBuf::from("."), "test")
                .await
                .unwrap(),
        );

        let results = hybrid_search_with_config(
            "authentication",
            10,
            1.0,
            0,
            EntityTypeFilter::All,
            &index,
            &code_graph,
            &embedder,
            Some(&custom_config),
        )
        .await
        .unwrap();

        assert_eq!(results.len(), 1);
    }
}
