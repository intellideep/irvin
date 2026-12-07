//! Converts code dependency subgraphs into structured MessageBlock sequences
//! suitable for injection into LLM context windows.
//!
//! The formatter receives a subgraph extracted by the CodeGraph query engine
//! and produces one MessageBlock per source file, grouping entities
//! hierarchically (files, imports, classes, functions) so the downstream
//! compression pipeline can treat each file as an atomic constraint block.
//! When source inclusion is enabled the formatter reads the original file from
//! disk and embeds line-range snippets alongside entity signatures, giving the
//! model both structural and textual context without exceeding token budgets.
use irvin_core::{BlockType, CodeNode, EntityType, MessageBlock, Result};
use petgraph::graph::{DiGraph, NodeIndex};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use time::OffsetDateTime;
use tokio::fs;
use tracing::debug;
use uuid::Uuid;

/// Transforms a code subgraph into a sequence of MessageBlocks grouped by
/// source file, each marked as a Constraint block for the compression ledger.
///
/// The formatter sorts entities within each file in hierarchical order so
/// that file-level metadata appears first, followed by imports, classes, and
/// functions. This ordering helps the downstream policy model reason about
/// structural dependencies before encountering implementation details.
#[derive(Debug)]
pub struct SubgraphFormatter {
    repo_path: PathBuf,
}

impl SubgraphFormatter {
    /// Creates a formatter rooted at the given repository path. All relative
    /// file paths found in the subgraph are resolved against this root when
    /// reading source content from disk.
    #[must_use]
    pub fn new(repo_path: &Path) -> Self {
        Self {
            repo_path: repo_path.to_path_buf(),
        }
    }

    /// Converts a subgraph into MessageBlocks and a per-node content map.
    ///
    /// Each source file present in the subgraph produces one MessageBlock of
    /// type Constraint with is_ledger set to true, ensuring the compression
    /// pipeline never discards structural context. The returned HashMap maps
    /// node IDs to their individual formatted snippets so callers can
    /// reference specific entities without re-parsing the blocks.
    ///
    /// When include_source is true the formatter reads each file from disk
    /// and embeds the relevant line ranges inside fenced code blocks. Files
    /// that cannot be read are silently skipped for source content while
    /// still producing structural metadata.
    pub async fn format(
        &self,
        subgraph: &DiGraph<CodeNode, irvin_core::RelationType>,
        include_source: bool,
    ) -> Result<(Vec<MessageBlock>, HashMap<String, String>)> {
        let mut blocks = Vec::new();
        let mut node_content_map = HashMap::new();

        let mut files: HashMap<String, Vec<(NodeIndex, &CodeNode)>> = HashMap::new();

        for idx in subgraph.node_indices() {
            let node = &subgraph[idx];
            files
                .entry(node.file_path.clone())
                .or_default()
                .push((idx, node));
        }

        for (file_path, mut nodes_in_file) in files {
            nodes_in_file.sort_by_key(|(_, node)| entity_sort_order(node.entity_type));

            let entity_counts = compute_entity_counts(&nodes_in_file);
            let entity_summary: Vec<String> = entity_counts
                .iter()
                .map(|(kind, count)| format!("{}×{}", kind, count))
                .collect();

            let mut content_parts = vec![format!(
                "# --- FILE: {} ({}) ---",
                file_path,
                entity_summary.join(", ")
            )];

            let file_lines = if include_source {
                self.read_file_lines(&file_path).await
            } else {
                Vec::new()
            };

            for (_idx, node) in &nodes_in_file {
                let snippet = self.format_node(node, &file_lines, include_source);
                node_content_map.insert(node.id.clone(), snippet.clone());
                content_parts.push(snippet);
            }

            let content = content_parts.join("\n");
            let raw = content_parts
                .iter()
                .skip(1)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n");

            let block = MessageBlock {
                role: "system".to_string(),
                content: content.clone(),
                raw_content: if raw.is_empty() { None } else { Some(raw) },
                token_count: content.len() / 4,
                block_type: BlockType::Constraint,
                timestamp: OffsetDateTime::now_utc(),
                session_id: Uuid::new_v4().to_string(),
                metadata: HashMap::new(),
                is_ledger: true,
            };

            blocks.push(block);
        }

        debug!(
            "Formatted subgraph: {} blocks, {} nodes",
            blocks.len(),
            subgraph.node_count()
        );

        Ok((blocks, node_content_map))
    }

    /// Reads a file from disk relative to the repository root and returns
    /// its lines as a vector of owned strings. Returns an empty vector when
    /// the file does not exist or cannot be read.
    async fn read_file_lines(&self, file_path: &str) -> Vec<String> {
        let abs_path = self.repo_path.join(file_path);
        match fs::read_to_string(&abs_path).await {
            Ok(content) => content.lines().map(String::from).collect(),
            Err(_) => Vec::new(),
        }
    }

    /// Renders a single code node into a text snippet containing its type
    /// label, name, signature, and optionally the source lines when available.
    fn format_node(
        &self,
        node: &CodeNode,
        file_lines: &[String],
        include_source: bool,
    ) -> String {
        match node.entity_type {
            EntityType::File => String::new(),
            EntityType::Import => {
                format!("import {}", node.name)
            }
            _ => {
                let mut snippet = format!(
                    "\n# {}: {}\n# Signature: {}",
                    node.entity_type.as_str().to_uppercase(),
                    node.name,
                    node.signature
                );

                if include_source
                    && !file_lines.is_empty()
                    && node.line_start > 0
                    && node.line_end > 0
                {
                    let start = (node.line_start - 1).min(file_lines.len());
                    let end = node.line_end.min(file_lines.len());
                    if start < end {
                        let code_snippet = file_lines[start..end].join("\n");
                        if !code_snippet.is_empty() {
                            snippet.push_str(&format!("\n```rust\n{}\n```", code_snippet));
                        }
                    }
                } else {
                    snippet.push_str(&format!(
                        "\n# Lines: {}-{}",
                        node.line_start, node.line_end
                    ));
                }

                snippet
            }
        }
    }
}

/// Returns the sort priority for an entity type so that files appear first,
/// then imports, classes, functions, and external references last.
fn entity_sort_order(entity_type: EntityType) -> u8 {
    match entity_type {
        EntityType::File => 0,
        EntityType::Import => 1,
        EntityType::Class => 2,
        EntityType::Function => 3,
        EntityType::External => 4,
    }
}

/// Counts how many nodes of each entity type exist within a file group.
fn compute_entity_counts(nodes: &[(NodeIndex, &CodeNode)]) -> HashMap<&'static str, usize> {
    let mut counts: HashMap<&'static str, usize> = HashMap::new();
    for (_, node) in nodes {
        *counts.entry(node.entity_type.as_str()).or_insert(0) += 1;
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_core::RelationType;

    fn make_node(id: &str, name: &str, entity_type: EntityType, file_path: &str) -> CodeNode {
        CodeNode::new(id, entity_type, name, file_path)
    }

    fn make_node_with_lines(
        id: &str,
        name: &str,
        entity_type: EntityType,
        file_path: &str,
        line_start: usize,
        line_end: usize,
    ) -> CodeNode {
        let mut node = CodeNode::new(id, entity_type, name, file_path);
        node.line_start = line_start;
        node.line_end = line_end;
        node
    }

    #[test]
    fn formatter_stores_repo_path() {
        let formatter = SubgraphFormatter::new(Path::new("/tmp/my-project"));
        assert_eq!(formatter.repo_path, PathBuf::from("/tmp/my-project"));
    }

    #[tokio::test]
    async fn format_empty_subgraph_returns_empty_results() {
        let formatter = SubgraphFormatter::new(Path::new("."));
        let subgraph: DiGraph<CodeNode, RelationType> = DiGraph::new();

        let (blocks, node_map) = formatter.format(&subgraph, false).await.unwrap();

        assert!(blocks.is_empty());
        assert!(node_map.is_empty());
    }

    #[tokio::test]
    async fn format_single_file_node_produces_one_block() {
        let formatter = SubgraphFormatter::new(Path::new("."));
        let mut subgraph: DiGraph<CodeNode, RelationType> = DiGraph::new();

        let file_node = make_node("file:src/main.rs", "main.rs", EntityType::File, "src/main.rs");
        subgraph.add_node(file_node);

        let (blocks, node_map) = formatter.format(&subgraph, false).await.unwrap();

        assert_eq!(blocks.len(), 1);
        assert!(node_map.contains_key("file:src/main.rs"));
        assert!(blocks[0].content.contains("# --- FILE: src/main.rs"));
        assert_eq!(blocks[0].block_type, BlockType::Constraint);
        assert!(blocks[0].is_ledger);
    }

    #[tokio::test]
    async fn format_groups_nodes_by_file() {
        let formatter = SubgraphFormatter::new(Path::new("."));
        let mut subgraph: DiGraph<CodeNode, RelationType> = DiGraph::new();

        let file_a = make_node("file:a.rs", "a.rs", EntityType::File, "src/a.rs");
        let func_a = make_node("func:a:foo", "foo", EntityType::Function, "src/a.rs");
        let file_b = make_node("file:b.rs", "b.rs", EntityType::File, "src/b.rs");
        let func_b = make_node("func:b:bar", "bar", EntityType::Function, "src/b.rs");

        subgraph.add_node(file_a);
        subgraph.add_node(func_a);
        subgraph.add_node(file_b);
        subgraph.add_node(func_b);

        let (blocks, node_map) = formatter.format(&subgraph, false).await.unwrap();

        assert_eq!(blocks.len(), 2);
        assert_eq!(node_map.len(), 4);

        let block_contents: Vec<&str> = blocks.iter().map(|b| b.content.as_str()).collect();
        assert!(block_contents.iter().any(|c| c.contains("src/a.rs")));
        assert!(block_contents.iter().any(|c| c.contains("src/b.rs")));
    }

    #[tokio::test]
    async fn format_sorts_entities_hierarchically() {
        let formatter = SubgraphFormatter::new(Path::new("."));
        let mut subgraph: DiGraph<CodeNode, RelationType> = DiGraph::new();

        let func_node = make_node("func:x:run", "run", EntityType::Function, "src/lib.rs");
        let class_node = make_node("class:x:Engine", "Engine", EntityType::Class, "src/lib.rs");
        let import_node = make_node("import:x:std", "std", EntityType::Import, "src/lib.rs");
        let file_node = make_node("file:x:lib.rs", "lib.rs", EntityType::File, "src/lib.rs");

        subgraph.add_node(func_node);
        subgraph.add_node(class_node);
        subgraph.add_node(import_node);
        subgraph.add_node(file_node);

        let (blocks, _) = formatter.format(&subgraph, false).await.unwrap();

        assert_eq!(blocks.len(), 1);
        let content = &blocks[0].content;

        let file_pos = content.find("# --- FILE:").unwrap();
        let import_pos = content.find("import std").unwrap();
        let class_pos = content.find("CLASS: Engine").unwrap();
        let func_pos = content.find("FUNCTION: run").unwrap();

        assert!(file_pos < import_pos);
        assert!(import_pos < class_pos);
        assert!(class_pos < func_pos);
    }

    #[tokio::test]
    async fn format_includes_entity_summary_in_header() {
        let formatter = SubgraphFormatter::new(Path::new("."));
        let mut subgraph: DiGraph<CodeNode, RelationType> = DiGraph::new();

        let file_node = make_node("file:x:m.rs", "m.rs", EntityType::File, "src/m.rs");
        let func_1 = make_node("func:x:a", "alpha", EntityType::Function, "src/m.rs");
        let func_2 = make_node("func:x:b", "beta", EntityType::Function, "src/m.rs");

        subgraph.add_node(file_node);
        subgraph.add_node(func_1);
        subgraph.add_node(func_2);

        let (blocks, _) = formatter.format(&subgraph, false).await.unwrap();

        assert_eq!(blocks.len(), 1);
        assert!(blocks[0].content.contains("function×2"));
        assert!(blocks[0].content.contains("file×1"));
    }

    #[tokio::test]
    async fn format_import_node_renders_import_statement() {
        let formatter = SubgraphFormatter::new(Path::new("."));
        let mut subgraph: DiGraph<CodeNode, RelationType> = DiGraph::new();

        let import_node = make_node("import:x:serde", "serde", EntityType::Import, "src/m.rs");
        subgraph.add_node(import_node);

        let (_, node_map) = formatter.format(&subgraph, false).await.unwrap();

        assert_eq!(node_map["import:x:serde"], "import serde");
    }

    #[tokio::test]
    async fn format_function_node_without_source_shows_lines() {
        let formatter = SubgraphFormatter::new(Path::new("."));
        let mut subgraph: DiGraph<CodeNode, RelationType> = DiGraph::new();

        let func_node =
            make_node_with_lines("func:x:calc", "calc", EntityType::Function, "src/m.rs", 10, 25);
        subgraph.add_node(func_node);

        let (_, node_map) = formatter.format(&subgraph, false).await.unwrap();

        let snippet = &node_map["func:x:calc"];
        assert!(snippet.contains("FUNCTION: calc"));
        assert!(snippet.contains("# Lines: 10-25"));
        assert!(!snippet.contains("```"));
    }

    #[tokio::test]
    async fn format_file_entity_produces_empty_snippet() {
        let formatter = SubgraphFormatter::new(Path::new("."));
        let mut subgraph: DiGraph<CodeNode, RelationType> = DiGraph::new();

        let file_node = make_node("file:x:lib.rs", "lib.rs", EntityType::File, "src/lib.rs");
        subgraph.add_node(file_node);

        let (_, node_map) = formatter.format(&subgraph, false).await.unwrap();

        assert_eq!(node_map["file:x:lib.rs"], "");
    }

    #[tokio::test]
    async fn format_with_source_reads_file_from_disk() {
        let tmp = tempfile::tempdir().unwrap();
        let src_dir = tmp.path().join("src");
        std::fs::create_dir_all(&src_dir).unwrap();
        std::fs::write(
            src_dir.join("example.rs"),
            "fn main() {\n    println!(\"hello\");\n}\n",
        )
        .unwrap();

        let formatter = SubgraphFormatter::new(tmp.path());
        let mut subgraph: DiGraph<CodeNode, RelationType> = DiGraph::new();

        let func_node = make_node_with_lines(
            "func:x:main",
            "main",
            EntityType::Function,
            "src/example.rs",
            1,
            3,
        );
        subgraph.add_node(func_node);

        let (_, node_map) = formatter.format(&subgraph, true).await.unwrap();

        let snippet = &node_map["func:x:main"];
        assert!(snippet.contains("```rust"));
        assert!(snippet.contains("fn main()"));
        assert!(snippet.contains("println!"));
    }

    #[tokio::test]
    async fn format_with_missing_file_falls_back_to_line_metadata() {
        let formatter = SubgraphFormatter::new(Path::new("/nonexistent/path"));
        let mut subgraph: DiGraph<CodeNode, RelationType> = DiGraph::new();

        let func_node = make_node_with_lines(
            "func:x:missing",
            "missing_fn",
            EntityType::Function,
            "src/gone.rs",
            5,
            15,
        );
        subgraph.add_node(func_node);

        let (_, node_map) = formatter.format(&subgraph, true).await.unwrap();

        let snippet = &node_map["func:x:missing"];
        assert!(snippet.contains("# Lines: 5-15"));
        assert!(!snippet.contains("```"));
    }

    #[tokio::test]
    async fn format_block_has_correct_metadata() {
        let formatter = SubgraphFormatter::new(Path::new("."));
        let mut subgraph: DiGraph<CodeNode, RelationType> = DiGraph::new();

        let node = make_node("file:x:t.rs", "t.rs", EntityType::File, "src/t.rs");
        subgraph.add_node(node);

        let (blocks, _) = formatter.format(&subgraph, false).await.unwrap();

        assert_eq!(blocks.len(), 1);
        let block = &blocks[0];
        assert_eq!(block.role, "system");
        assert_eq!(block.block_type, BlockType::Constraint);
        assert!(block.is_ledger);
        assert!(!block.session_id.is_empty());
        assert!(block.token_count > 0);
    }

    #[tokio::test]
    async fn format_raw_content_excludes_file_header() {
        let formatter = SubgraphFormatter::new(Path::new("."));
        let mut subgraph: DiGraph<CodeNode, RelationType> = DiGraph::new();

        let file_node = make_node("file:x:r.rs", "r.rs", EntityType::File, "src/r.rs");
        let func_node = make_node("func:x:work", "work", EntityType::Function, "src/r.rs");
        subgraph.add_node(file_node);
        subgraph.add_node(func_node);

        let (blocks, _) = formatter.format(&subgraph, false).await.unwrap();

        let block = &blocks[0];
        assert!(block.raw_content.is_some());
        let raw = block.raw_content.as_ref().unwrap();
        assert!(!raw.contains("# --- FILE:"));
        assert!(raw.contains("FUNCTION: work"));
    }

    #[tokio::test]
    async fn format_multiple_files_produces_independent_blocks() {
        let formatter = SubgraphFormatter::new(Path::new("."));
        let mut subgraph: DiGraph<CodeNode, RelationType> = DiGraph::new();

        for i in 0..5 {
            let file_id = format!("file:x:f{}.rs", i);
            let file_path = format!("src/f{}.rs", i);
            let node = make_node(&file_id, &format!("f{}.rs", i), EntityType::File, &file_path);
            subgraph.add_node(node);
        }

        let (blocks, node_map) = formatter.format(&subgraph, false).await.unwrap();

        assert_eq!(blocks.len(), 5);
        assert_eq!(node_map.len(), 5);
    }

    #[tokio::test]
    async fn format_preserves_edges_information_in_nodes() {
        let formatter = SubgraphFormatter::new(Path::new("."));
        let mut subgraph: DiGraph<CodeNode, RelationType> = DiGraph::new();

        let class_node = make_node("class:x:Api", "Api", EntityType::Class, "src/api.rs");
        let func_node = make_node("func:x:handle", "handle", EntityType::Function, "src/api.rs");

        let class_idx = subgraph.add_node(class_node);
        let func_idx = subgraph.add_node(func_node);
        subgraph.add_edge(class_idx, func_idx, RelationType::Contains);

        let (blocks, node_map) = formatter.format(&subgraph, false).await.unwrap();

        assert_eq!(blocks.len(), 1);
        assert!(node_map.contains_key("class:x:Api"));
        assert!(node_map.contains_key("func:x:handle"));
    }

    #[test]
    fn entity_sort_order_is_monotonic() {
        assert!(entity_sort_order(EntityType::File) < entity_sort_order(EntityType::Import));
        assert!(entity_sort_order(EntityType::Import) < entity_sort_order(EntityType::Class));
        assert!(entity_sort_order(EntityType::Class) < entity_sort_order(EntityType::Function));
        assert!(entity_sort_order(EntityType::Function) < entity_sort_order(EntityType::External));
    }

    #[test]
    fn compute_entity_counts_groups_correctly() {
        let node_a = make_node("a", "a", EntityType::Function, "f.rs");
        let node_b = make_node("b", "b", EntityType::Function, "f.rs");
        let node_c = make_node("c", "c", EntityType::Class, "f.rs");

        let nodes = vec![
            (NodeIndex::new(0), &node_a),
            (NodeIndex::new(1), &node_b),
            (NodeIndex::new(2), &node_c),
        ];

        let counts = compute_entity_counts(&nodes);

        assert_eq!(counts["function"], 2);
        assert_eq!(counts["class"], 1);
        assert!(!counts.contains_key("file"));
    }

    #[tokio::test]
    async fn format_node_with_zero_lines_skips_source_block() {
        let formatter = SubgraphFormatter::new(Path::new("."));
        let node = make_node("func:x:zero", "zero_fn", EntityType::Function, "src/z.rs");

        let file_lines = vec!["line 1".to_string(), "line 2".to_string()];
        let snippet = formatter.format_node(&node, &file_lines, true);

        assert!(snippet.contains("# Lines: 0-0"));
        assert!(!snippet.contains("```"));
    }

    #[tokio::test]
    async fn format_node_with_out_of_bounds_lines_clamps() {
        let formatter = SubgraphFormatter::new(Path::new("."));
        let node =
            make_node_with_lines("func:x:oob", "oob_fn", EntityType::Function, "src/o.rs", 1, 100);

        let file_lines = vec!["only one line".to_string()];
        let snippet = formatter.format_node(&node, &file_lines, true);

        assert!(snippet.contains("```rust"));
        assert!(snippet.contains("only one line"));
    }
}
