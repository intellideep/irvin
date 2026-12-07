//! Code dependency graph engine for multi-language source analysis.
//!
//! This crate builds and maintains a directed graph of code entities extracted
//! from a repository using tree-sitter parsers. It tracks files, classes,
//! functions, and imports as nodes, and relationships such as containment,
//! inheritance, calls, and imports as edges. The graph supports incremental
//! re-indexing when individual files change, real-time file watching via
//! notify, subgraph queries for context injection into LLM prompts, and
//! coherence scoring to evaluate how well a compression mask preserves
//! structural relationships.
//!
//! The primary entry point is CodeGraph, which owns the petgraph DiGraph and
//! exposes methods for indexing, querying, and formatting subgraphs. The
//! UniversalCodeParser handles multi-language AST extraction with a regex
//! fallback for unsupported grammars. SubgraphQuery performs BFS traversal
//! from seed entities, and SubgraphFormatter renders the resulting subgraph
//! into MessageBlocks suitable for the compression pipeline.
pub mod code_graph;
pub mod coherence;
pub mod formatter;
pub mod parser;
pub mod subgraph;
pub mod watcher;

pub use code_graph::CodeGraph;
pub use coherence::calculate_graph_coherence;
pub use formatter::SubgraphFormatter;
pub use parser::UniversalCodeParser;
pub use subgraph::SubgraphQuery;
pub use watcher::{FileChangeEvent, FileChangeType, FileWatcher, GraphUpdater};

pub use irvin_core::{CodeNode, EntityType, RelationType};

/// Cargo version
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_not_empty() {
        assert!(!VERSION.is_empty());
    }

    #[test]
    fn version_follows_semver_format() {
        let parts: Vec<&str> = VERSION.split('.').collect();
        assert_eq!(parts.len(), 3);
        for part in &parts {
            assert!(part.parse::<u32>().is_ok());
        }
    }

    #[test]
    fn reexported_types_are_accessible() {
        let node = CodeNode::new("test:id", EntityType::Function, "test_fn", "src/lib.rs");
        assert_eq!(node.name, "test_fn");
        assert_eq!(node.entity_type, EntityType::Function);
        assert_eq!(node.file_path, "src/lib.rs");
    }

    #[test]
    fn relation_type_variants_are_distinct() {
        let contains = RelationType::Contains;
        let inherits = RelationType::Inherits;
        let calls = RelationType::Calls;
        let imports = RelationType::Imports;

        assert_ne!(contains, inherits);
        assert_ne!(calls, imports);
        assert_ne!(contains, calls);
        assert_ne!(inherits, imports);
    }

    #[test]
    fn entity_type_as_str_returns_stable_labels() {
        assert_eq!(EntityType::File.as_str(), "file");
        assert_eq!(EntityType::Class.as_str(), "class");
        assert_eq!(EntityType::Function.as_str(), "function");
        assert_eq!(EntityType::Import.as_str(), "import");
        assert_eq!(EntityType::External.as_str(), "external");
    }

    #[test]
    fn coherence_returns_zero_for_empty_mask() {
        let mask: Vec<f32> = vec![];
        let adj = ndarray::Array2::from_shape_fn((3, 3), |_| false);
        let score = calculate_graph_coherence(&mask, &adj);
        assert_eq!(score, 0.0);
    }

    #[test]
    fn coherence_returns_one_for_no_edges() {
        let mask = vec![1.0, 1.0];
        let adj = ndarray::Array2::from_shape_fn((3, 3), |_| false);
        let score = calculate_graph_coherence(&mask, &adj);
        assert_eq!(score, 1.0);
    }

    #[test]
    fn coherence_perfect_when_all_kept() {
        let mask = vec![1.0, 1.0, 1.0];
        let mut adj = ndarray::Array2::from_elem((3, 3), false);
        adj[[0, 1]] = true;
        adj[[1, 2]] = true;
        let score = calculate_graph_coherence(&mask, &adj);
        assert!((score - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn subgraph_query_construction() {
        let query = SubgraphQuery::new(3, true);
        let _ = format!("{:?}", query);
    }

    #[test]
    fn universal_code_parser_initializes() {
        let parser = UniversalCodeParser::new();
        assert!(parser.is_ok());
    }

    #[test]
    fn compute_hash_is_deterministic() {
        let content = "fn main() { println!(\"hello\"); }";
        let hash_a = UniversalCodeParser::compute_hash_static(content);
        let hash_b = UniversalCodeParser::compute_hash_static(content);
        assert_eq!(hash_a, hash_b);
        assert_eq!(hash_a.len(), 16);
    }

    #[test]
    fn compute_hash_differs_for_different_content() {
        let hash_a = UniversalCodeParser::compute_hash_static("fn a() {}");
        let hash_b = UniversalCodeParser::compute_hash_static("fn b() {}");
        assert_ne!(hash_a, hash_b);
    }
}
