//! Breadth-first subgraph extraction engine for querying code dependency
//! structures by entity name.
//!
//! Given a set of seed entity names, this module resolves them against the
//! case-insensitive name index and performs a bounded BFS traversal over the
//! code dependency graph. Predecessor edges (dependents) are always followed;
//! successor edges (dependencies) are followed only when explicitly enabled.
//! The resulting subgraph is a self-contained DiGraph suitable for formatting
//! into LLM context blocks or for further structural analysis.
//!
//! This module is the primary query mechanism used by CodeGraph, the swarm
//! context assigner, the impact analyzer, and the search indexer to extract
//! relevant code neighborhoods around symbols of interest.
use dashmap::DashMap;
use irvin_core::{CodeNode, RelationType, Result};
use parking_lot::RwLock;
use petgraph::graph::{DiGraph, NodeIndex};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use tracing::debug;

/// Bounded BFS query that extracts a connected subgraph rooted at a set of
/// named entities.
///
/// The query resolves each seed name against the shared name index using
/// case-insensitive matching, then expands outward through the dependency
/// graph up to a configurable depth. Predecessor traversal (who depends on
/// this entity) is always performed. Successor traversal (what this entity
/// depends on) is controlled by the include_successors flag. The output is a
/// new DiGraph containing only the visited nodes and the edges that connect
/// them, preserving the original node data and relation types.
#[derive(Debug, Clone)]
pub struct SubgraphQuery {
    max_depth: usize,
    include_successors: bool,
}

impl SubgraphQuery {
    /// Creates a query configured with the given traversal depth and
    /// directionality. A max_depth of zero returns only the seed nodes
    /// themselves with no traversal. Setting include_successors to true
    /// causes the BFS to follow outgoing edges in addition to incoming ones,
    /// producing a bidirectional neighborhood around each seed.
    #[must_use]
    pub fn new(max_depth: usize, include_successors: bool) -> Self {
        Self {
            max_depth,
            include_successors,
        }
    }

    /// Returns the maximum BFS depth this query will traverse from each seed.
    #[must_use]
    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Returns whether successor (outgoing) edges are followed during
    /// traversal in addition to predecessor (incoming) edges.
    #[must_use]
    pub fn include_successors(&self) -> bool {
        self.include_successors
    }

    /// Executes the BFS subgraph extraction against the given graph and name
    /// index.
    ///
    /// Each seed string is uppercased and looked up in the name index to find
    /// matching node indices. If no seeds resolve to any node, an empty graph
    /// is returned. The BFS visits predecessors unconditionally and successors
    /// only when include_successors is set, stopping expansion once max_depth
    /// hops have been reached from any seed. The resulting subgraph preserves
    /// all node data and only includes edges whose both endpoints are within
    /// the visited set.
    pub fn execute(
        &self,
        graph: &Arc<RwLock<DiGraph<CodeNode, RelationType>>>,
        name_index: &Arc<DashMap<String, Vec<NodeIndex>>>,
        seeds: &[String],
    ) -> Result<DiGraph<CodeNode, RelationType>> {
        let graph_guard = graph.read();

        let mut seed_indices: HashSet<NodeIndex> = HashSet::new();
        for seed in seeds {
            let seed_upper = seed.to_uppercase();
            if let Some(indices) = name_index.get(&seed_upper) {
                for &idx in indices.iter() {
                    seed_indices.insert(idx);
                }
            }
        }

        if seed_indices.is_empty() {
            debug!("No seed nodes found for query");
            return Ok(DiGraph::new());
        }

        debug!("Found {} seed nodes", seed_indices.len());

        let mut visited: HashSet<NodeIndex> = seed_indices.clone();
        let mut queue: VecDeque<(NodeIndex, usize)> =
            seed_indices.iter().map(|&idx| (idx, 0)).collect();

        while let Some((current, depth)) = queue.pop_front() {
            if depth >= self.max_depth {
                continue;
            }

            for pred in graph_guard.neighbors_directed(current, petgraph::Direction::Incoming) {
                if visited.insert(pred) {
                    queue.push_back((pred, depth + 1));
                }
            }

            if self.include_successors {
                for succ in graph_guard.neighbors_directed(current, petgraph::Direction::Outgoing)
                {
                    if visited.insert(succ) {
                        queue.push_back((succ, depth + 1));
                    }
                }
            }
        }

        debug!("BFS visited {} nodes", visited.len());

        let mut subgraph = DiGraph::new();
        let mut node_map: HashMap<NodeIndex, NodeIndex> = HashMap::new();

        for &old_idx in &visited {
            let node = graph_guard[old_idx].clone();
            let new_idx = subgraph.add_node(node);
            node_map.insert(old_idx, new_idx);
        }

        for edge in graph_guard.edge_indices() {
            if let Some((source, target)) = graph_guard.edge_endpoints(edge) {
                if visited.contains(&source) && visited.contains(&target) {
                    let new_source = node_map[&source];
                    let new_target = node_map[&target];
                    let relation = graph_guard[edge];
                    subgraph.add_edge(new_source, new_target, relation);
                }
            }
        }

        debug!(
            "Subgraph created: {} nodes, {} edges",
            subgraph.node_count(),
            subgraph.edge_count()
        );

        Ok(subgraph)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_core::EntityType;

    fn make_node(id: &str, name: &str, entity_type: EntityType) -> CodeNode {
        CodeNode::new(id, entity_type, name, "src/test.rs")
    }

    fn build_test_graph() -> (
        Arc<RwLock<DiGraph<CodeNode, RelationType>>>,
        Arc<DashMap<String, Vec<NodeIndex>>>,
        HashMap<&'static str, NodeIndex>,
    ) {
        let mut graph = DiGraph::new();
        let name_index: Arc<DashMap<String, Vec<NodeIndex>>> = Arc::new(DashMap::new());
        let mut id_map = HashMap::new();

        let a = graph.add_node(make_node("file:a", "main.rs", EntityType::File));
        let b = graph.add_node(make_node("class:a:Engine", "Engine", EntityType::Class));
        let c = graph.add_node(make_node("func:a:start", "start", EntityType::Function));
        let d = graph.add_node(make_node("func:a:stop", "stop", EntityType::Function));
        let e = graph.add_node(make_node("func:a:helper", "helper", EntityType::Function));

        graph.add_edge(a, b, RelationType::Contains);
        graph.add_edge(b, c, RelationType::Contains);
        graph.add_edge(b, d, RelationType::Contains);
        graph.add_edge(c, e, RelationType::Calls);

        for (idx, node_name) in [
            (a, "MAIN.RS"),
            (b, "ENGINE"),
            (c, "START"),
            (d, "STOP"),
            (e, "HELPER"),
        ] {
            name_index
                .entry(node_name.to_string())
                .or_insert_with(Vec::new)
                .push(idx);
        }

        id_map.insert("a", a);
        id_map.insert("b", b);
        id_map.insert("c", c);
        id_map.insert("d", d);
        id_map.insert("e", e);

        (Arc::new(RwLock::new(graph)), name_index, id_map)
    }

    #[test]
    fn query_stores_configuration() {
        let query = SubgraphQuery::new(3, false);
        assert_eq!(query.max_depth(), 3);
        assert!(!query.include_successors());
    }

    #[test]
    fn empty_seeds_return_empty_graph() {
        let (graph, name_index, _) = build_test_graph();
        let query = SubgraphQuery::new(2, true);

        let result = query.execute(&graph, &name_index, &[]).unwrap();
        assert_eq!(result.node_count(), 0);
        assert_eq!(result.edge_count(), 0);
    }

    #[test]
    fn unmatched_seeds_return_empty_graph() {
        let (graph, name_index, _) = build_test_graph();
        let query = SubgraphQuery::new(2, true);

        let seeds = vec!["nonexistent_symbol".to_string()];
        let result = query.execute(&graph, &name_index, &seeds).unwrap();
        assert_eq!(result.node_count(), 0);
    }

    #[test]
    fn seed_resolution_is_case_insensitive() {
        let (graph, name_index, _) = build_test_graph();
        let query = SubgraphQuery::new(0, false);

        let seeds = vec!["engine".to_string()];
        let result = query.execute(&graph, &name_index, &seeds).unwrap();
        assert_eq!(result.node_count(), 1);

        let node = &result[result.node_indices().next().unwrap()];
        assert_eq!(node.name, "Engine");
    }

    #[test]
    fn zero_depth_returns_only_seeds() {
        let (graph, name_index, _) = build_test_graph();
        let query = SubgraphQuery::new(0, true);

        let seeds = vec!["Engine".to_string()];
        let result = query.execute(&graph, &name_index, &seeds).unwrap();
        assert_eq!(result.node_count(), 1);
        assert_eq!(result.edge_count(), 0);
    }

    #[test]
    fn predecessors_traversed_by_default() {
        let (graph, name_index, _) = build_test_graph();
        let query = SubgraphQuery::new(1, false);

        let seeds = vec!["Engine".to_string()];
        let result = query.execute(&graph, &name_index, &seeds).unwrap();

        assert_eq!(result.node_count(), 2);
        let names: Vec<&str> = result
            .node_indices()
            .map(|idx| result[idx].name.as_str())
            .collect();
        assert!(names.contains(&"Engine"));
        assert!(names.contains(&"main.rs"));
    }

    #[test]
    fn successors_traversed_when_enabled() {
        let (graph, name_index, _) = build_test_graph();
        let query = SubgraphQuery::new(1, true);

        let seeds = vec!["Engine".to_string()];
        let result = query.execute(&graph, &name_index, &seeds).unwrap();

        assert_eq!(result.node_count(), 4);
        let names: Vec<&str> = result
            .node_indices()
            .map(|idx| result[idx].name.as_str())
            .collect();
        assert!(names.contains(&"Engine"));
        assert!(names.contains(&"main.rs"));
        assert!(names.contains(&"start"));
        assert!(names.contains(&"stop"));
    }

    #[test]
    fn depth_limits_traversal() {
        let (graph, name_index, _) = build_test_graph();
        let query = SubgraphQuery::new(1, true);

        let seeds = vec!["start".to_string()];
        let result = query.execute(&graph, &name_index, &seeds).unwrap();

        let names: Vec<&str> = result
            .node_indices()
            .map(|idx| result[idx].name.as_str())
            .collect();
        assert!(names.contains(&"start"));
        assert!(names.contains(&"Engine"));
        assert!(names.contains(&"helper"));
        assert!(!names.contains(&"main.rs"));
    }

    #[test]
    fn edges_preserved_between_visited_nodes() {
        let (graph, name_index, _) = build_test_graph();
        let query = SubgraphQuery::new(2, true);

        let seeds = vec!["Engine".to_string()];
        let result = query.execute(&graph, &name_index, &seeds).unwrap();

        assert!(result.edge_count() >= 2);

        let has_contains = result.edge_indices().any(|e| {
            result[e] == RelationType::Contains
        });
        assert!(has_contains);
    }

    #[test]
    fn multiple_seeds_merge_results() {
        let (graph, name_index, _) = build_test_graph();
        let query = SubgraphQuery::new(1, true);

        let seeds = vec!["start".to_string(), "stop".to_string()];
        let result = query.execute(&graph, &name_index, &seeds).unwrap();

        let names: Vec<&str> = result
            .node_indices()
            .map(|idx| result[idx].name.as_str())
            .collect();
        assert!(names.contains(&"start"));
        assert!(names.contains(&"stop"));
        assert!(names.contains(&"Engine"));
    }

    #[test]
    fn duplicate_seeds_do_not_duplicate_nodes() {
        let (graph, name_index, _) = build_test_graph();
        let query = SubgraphQuery::new(1, true);

        let seeds = vec!["Engine".to_string(), "ENGINE".to_string(), "engine".to_string()];
        let result = query.execute(&graph, &name_index, &seeds).unwrap();

        let engine_count = result
            .node_indices()
            .filter(|&idx| result[idx].name == "Engine")
            .count();
        assert_eq!(engine_count, 1);
    }

    #[test]
    fn node_data_preserved_in_subgraph() {
        let (graph, name_index, _) = build_test_graph();
        let query = SubgraphQuery::new(0, false);

        let seeds = vec!["start".to_string()];
        let result = query.execute(&graph, &name_index, &seeds).unwrap();

        let node = &result[result.node_indices().next().unwrap()];
        assert_eq!(node.id, "func:a:start");
        assert_eq!(node.entity_type, EntityType::Function);
        assert_eq!(node.file_path, "src/test.rs");
    }

    #[test]
    fn relation_types_preserved_in_subgraph() {
        let (graph, name_index, _) = build_test_graph();
        let query = SubgraphQuery::new(2, true);

        let seeds = vec!["start".to_string()];
        let result = query.execute(&graph, &name_index, &seeds).unwrap();

        let relations: Vec<RelationType> = result.edge_indices().map(|e| result[e]).collect();
        assert!(relations.contains(&RelationType::Contains));
        assert!(relations.contains(&RelationType::Calls));
    }

    #[test]
    fn large_depth_does_not_panic() {
        let (graph, name_index, _) = build_test_graph();
        let query = SubgraphQuery::new(100, true);

        let seeds = vec!["helper".to_string()];
        let result = query.execute(&graph, &name_index, &seeds).unwrap();

        assert_eq!(result.node_count(), 5);
    }

    #[test]
    fn isolated_node_returns_single_node_no_edges() {
        let mut graph = DiGraph::new();
        let name_index: Arc<DashMap<String, Vec<NodeIndex>>> = Arc::new(DashMap::new());

        let idx = graph.add_node(make_node("func:isolated", "lonely", EntityType::Function));
        name_index
            .entry("LONELY".to_string())
            .or_insert_with(Vec::new)
            .push(idx);

        let graph = Arc::new(RwLock::new(graph));
        let query = SubgraphQuery::new(5, true);

        let seeds = vec!["lonely".to_string()];
        let result = query.execute(&graph, &name_index, &seeds).unwrap();

        assert_eq!(result.node_count(), 1);
        assert_eq!(result.edge_count(), 0);
    }

    #[test]
    fn query_is_cloneable_and_reusable() {
        let query = SubgraphQuery::new(2, true);
        let cloned = query.clone();

        assert_eq!(cloned.max_depth(), query.max_depth());
        assert_eq!(cloned.include_successors(), query.include_successors());

        let (graph, name_index, _) = build_test_graph();
        let seeds = vec!["Engine".to_string()];

        let r1 = query.execute(&graph, &name_index, &seeds).unwrap();
        let r2 = cloned.execute(&graph, &name_index, &seeds).unwrap();

        assert_eq!(r1.node_count(), r2.node_count());
        assert_eq!(r1.edge_count(), r2.edge_count());
    }

    #[test]
    fn successors_only_mode_skips_predecessors() {
        let mut graph = DiGraph::new();
        let name_index: Arc<DashMap<String, Vec<NodeIndex>>> = Arc::new(DashMap::new());

        let a = graph.add_node(make_node("a", "parent", EntityType::File));
        let b = graph.add_node(make_node("b", "child", EntityType::Function));
        let c = graph.add_node(make_node("c", "dep", EntityType::Function));

        graph.add_edge(a, b, RelationType::Contains);
        graph.add_edge(b, c, RelationType::Calls);

        for (idx, name) in [(a, "PARENT"), (b, "CHILD"), (c, "DEP")] {
            name_index
                .entry(name.to_string())
                .or_insert_with(Vec::new)
                .push(idx);
        }

        let graph = Arc::new(RwLock::new(graph));

        let query_no_succ = SubgraphQuery::new(1, false);
        let seeds = vec!["child".to_string()];
        let result = query_no_succ.execute(&graph, &name_index, &seeds).unwrap();
        let names: Vec<&str> = result.node_indices().map(|i| result[i].name.as_str()).collect();
        assert!(names.contains(&"child"));
        assert!(names.contains(&"parent"));
        assert!(!names.contains(&"dep"));

        let query_with_succ = SubgraphQuery::new(1, true);
        let result = query_with_succ.execute(&graph, &name_index, &seeds).unwrap();
        let names: Vec<&str> = result.node_indices().map(|i| result[i].name.as_str()).collect();
        assert!(names.contains(&"child"));
        assert!(names.contains(&"parent"));
        assert!(names.contains(&"dep"));
    }

    #[test]
    fn subgraph_edge_count_matches_expected_topology() {
        let (graph, name_index, _) = build_test_graph();
        let query = SubgraphQuery::new(10, true);

        let seeds = vec!["main.rs".to_string()];
        let result = query.execute(&graph, &name_index, &seeds).unwrap();

        assert_eq!(result.node_count(), 5);
        assert_eq!(result.edge_count(), 4);
    }
}
