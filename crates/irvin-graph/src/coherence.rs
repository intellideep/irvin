//! Coherence scoring for evaluating how well a compression mask preserves the
//! structural relationships of the underlying code dependency graph.
//!
//! After the compression pipeline prunes context blocks, the resulting mask may
//! sever edges that connected important symbols. This module quantifies that
//! damage by measuring the fraction of original graph edges that survive among
//! the kept nodes, then penalizing orphaned nodes whose dependencies were
//! discarded. The returned score feeds directly into the integrity verifier so
//! that a compression pass which destroys critical connectivity is flagged for
//! fallback.
use ndarray::Array2;
use tracing::debug;

/// Measures how well a compression mask preserves the edge structure of a
/// dependency graph represented as an adjacency matrix.
///
/// The mask is a per-node keep/discard vector where values above 0.5 indicate
/// the node survived compression. The adjacency matrix encodes directed edges
/// between those same nodes. The score is the ratio of edges whose both
/// endpoints are kept relative to the total edge count, reduced by a penalty
/// for every kept node whose incoming dependencies were entirely discarded.
/// Each orphan contributes a fixed 0.2 penalty to discourage masks that
/// preserve a node while dropping everything it depends on.
///
/// Returns 0.0 when no nodes are kept, and 1.0 when the graph contains no
/// edges (nothing to preserve). The final value is clamped to the 0.0 to 1.0
/// range. The mask length must equal both dimensions of the adjacency matrix;
/// callers are responsible for upholding this invariant.
#[must_use]
pub fn calculate_graph_coherence(mask: &[f32], adj_mask: &Array2<bool>) -> f32 {
    let kept_indices: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter(|(_, &m)| m > 0.5)
        .map(|(i, _)| i)
        .collect();

    if kept_indices.is_empty() {
        return 0.0;
    }

    let original_edges = adj_mask.iter().filter(|&&x| x).count();

    if original_edges == 0 {
        return 1.0;
    }

    let mut kept_edges = 0usize;
    for &i in &kept_indices {
        for &j in &kept_indices {
            if adj_mask[[i, j]] {
                kept_edges += 1;
            }
        }
    }

    let coherence = kept_edges as f32 / original_edges as f32;

    let mut orphan_penalty = 0.0f32;
    let node_count = adj_mask.nrows();
    for &i in &kept_indices {
        let has_dependencies = (0..node_count).any(|j| adj_mask[[j, i]]);
        if has_dependencies {
            let dependencies_kept = (0..node_count)
                .filter(|&j| adj_mask[[j, i]] && mask[j] > 0.5)
                .count();
            if dependencies_kept == 0 {
                orphan_penalty += 0.2;
            }
        }
    }

    let final_score = (coherence - orphan_penalty).clamp(0.0, 1.0);

    debug!(
        "Graph coherence: {:.3} (edges: {}/{}, orphan_penalty: {:.2})",
        final_score, kept_edges, original_edges, orphan_penalty
    );

    final_score
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_adjacency(edges: &[(usize, usize)], size: usize) -> Array2<bool> {
        let mut data = vec![false; size * size];
        for &(from, to) in edges {
            data[from * size + to] = true;
        }
        Array2::from_shape_vec((size, size), data)
            .expect("adjacency matrix shape mismatch")
    }

    #[test]
    fn perfect_coherence_when_all_nodes_kept() {
        let mask = vec![1.0, 1.0, 1.0];
        let adj = build_adjacency(&[(0, 1), (1, 2)], 3);

        let score = calculate_graph_coherence(&mask, &adj);
        assert!((score - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn returns_zero_when_no_nodes_kept() {
        let mask = vec![0.0, 0.0, 0.0];
        let adj = build_adjacency(&[(0, 1), (1, 2)], 3);

        let score = calculate_graph_coherence(&mask, &adj);
        assert_eq!(score, 0.0);
    }

    #[test]
    fn returns_one_when_graph_has_no_edges() {
        let mask = vec![1.0, 0.0, 1.0];
        let adj = Array2::from_shape_fn((3, 3), |_| false);
        let score = calculate_graph_coherence(&mask, &adj);
        assert_eq!(score, 1.0);
    }

    #[test]
    fn partial_coherence_when_edge_endpoints_discarded() {
        let mask = vec![1.0, 0.0, 1.0];
        let adj = build_adjacency(&[(0, 1), (1, 2), (0, 2)], 3);

        let score = calculate_graph_coherence(&mask, &adj);
        let expected = 1.0f32 / 3.0;
        assert!((score - expected).abs() < 0.01);
    }

    #[test]
    fn orphan_penalty_applied_when_dependencies_removed() {
        let mask = vec![0.0, 1.0, 1.0];
        let adj = build_adjacency(&[(0, 1), (1, 2)], 3);

        let score = calculate_graph_coherence(&mask, &adj);
        // kept=[1,2], original_edges=2, kept_edges=1 (edge 1->2)
        // coherence=0.5, node 1 has dep from node 0 (not kept) -> penalty 0.2
        // final = 0.5 - 0.2 = 0.3
        assert!(score < 1.0, "score was {}", score);
        assert!(score > 0.0, "score was {}", score);
        assert!((score - 0.3).abs() < 0.01, "expected ~0.3, got {}", score);
    }

    #[test]
    fn orphan_penalty_accumulates_per_orphaned_node() {
        let mask = vec![0.0, 0.0, 1.0, 1.0];
        let adj = build_adjacency(&[(0, 2), (1, 3), (2, 3)], 4);

        let score = calculate_graph_coherence(&mask, &adj);
        // kept=[2,3], original_edges=3
        // kept_edges: adj[[2,3]]=true -> 1
        // coherence = 1/3
        // node 2: dep from node 0 (mask[0]=0) -> penalty 0.2
        // node 3: dep from node 1 (mask[1]=0) AND node 2 (mask[2]=1.0, kept) -> no penalty
        // final = 1/3 - 0.2 = 0.1333...
        let coherence = 1.0f32 / 3.0;
        let expected = (coherence - 0.2).clamp(0.0, 1.0);
        assert!(
            (score - expected).abs() < 0.01,
            "expected {}, got {}",
            expected,
            score
        );
    }

    #[test]
    fn no_orphan_penalty_when_dependencies_are_kept() {
        let mask = vec![1.0, 1.0, 1.0];
        let adj = build_adjacency(&[(0, 1), (0, 2)], 3);

        let score = calculate_graph_coherence(&mask, &adj);
        assert!((score - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn single_node_kept_with_no_edges_scores_one() {
        let mask = vec![0.0, 1.0, 0.0];
        let adj = Array2::from_shape_fn((3, 3), |_| false);
        let score = calculate_graph_coherence(&mask, &adj);
        assert_eq!(score, 1.0);
    }

    #[test]
    fn single_node_kept_with_incoming_edge_gets_orphan_penalty() {
        let mask = vec![0.0, 1.0, 0.0];
        let adj = build_adjacency(&[(0, 1)], 3);

        let score = calculate_graph_coherence(&mask, &adj);
        assert!(score < 1.0);
        assert_eq!(score, 0.0);
    }

    #[test]
    fn self_loop_counts_as_kept_edge() {
        let mask = vec![1.0, 0.0];
        let adj = build_adjacency(&[(0, 0)], 2);

        let score = calculate_graph_coherence(&mask, &adj);
        assert!((score - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn threshold_boundary_at_half() {
        let mask = vec![0.5, 0.51];
        let adj = build_adjacency(&[(0, 1)], 2);

        let score = calculate_graph_coherence(&mask, &adj);
        assert_eq!(score, 0.0);
    }

    #[test]
    fn score_never_exceeds_one_or_drops_below_zero() {
        let mask = vec![0.0, 0.0, 1.0, 1.0, 1.0];
        let adj = build_adjacency(&[(0, 2), (1, 3), (2, 4), (3, 4)], 5);

        let score = calculate_graph_coherence(&mask, &adj);
        assert!((0.0..=1.0).contains(&score));
    }

    #[test]
    fn dense_graph_partial_mask() {
        let mask = vec![1.0, 1.0, 0.0, 0.0];
        let adj = build_adjacency(
            &[(0, 1), (1, 0), (0, 2), (2, 3), (1, 3), (3, 2)],
            4,
        );

        let score = calculate_graph_coherence(&mask, &adj);
        let kept_edges = 2;
        let total_edges = 6;
        let expected = kept_edges as f32 / total_edges as f32;
        assert!((score - expected).abs() < 0.01);
    }

    #[test]
    fn empty_mask_returns_zero_regardless_of_graph() {
        let mask: Vec<f32> = vec![];
        let adj = Array2::from_shape_fn((3, 3), |_| false);
        let score = calculate_graph_coherence(&mask, &adj);
        assert_eq!(score, 0.0);
    }
}
