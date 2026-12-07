//! Impact analysis for the changelog subsystem.
//!
//! The impact analyzer inspects the code dependency graph to estimate the
//! consequences of a set of file changes. It identifies the code entities
//! that were directly modified, the downstream dependencies that may break
//! because they call, import or inherit from something that changed, the
//! public API surface that was added, removed or altered, and an overall
//! risk level that downstream callers can use to decide whether human
//! review or approval is required.

use super::types::{
    AffectedNode, DependencyImpact, ImpactAnalysis, PublicApiChange, PublicApiChangeType,
    RiskLevel,
};
use irvin_core::RelationType;
use irvin_graph::CodeGraph;
use petgraph::graph::{DiGraph, EdgeIndex, NodeIndex};
use std::collections::{HashMap, HashSet};
use std::path::{PathBuf, Path};
use std::sync::Arc;
use tracing::{debug, warn};

/// Analyzes the impact of file changes using the CodeGraph.
#[derive(Debug)]
pub struct ImpactAnalyzer {
    code_graph: Arc<CodeGraph>,
    project_root: PathBuf,
}

impl ImpactAnalyzer {
    /// Create a new impact analyzer.
    #[must_use]
    pub fn new(code_graph: Arc<CodeGraph>, project_root: PathBuf) -> Self {
        Self { code_graph, project_root }
    }

    /// Analyze the impact of a set of file changes.
    ///
    /// Modified and deleted files are reduced to file stems and used as
    /// seeds for a depth two CodeGraph query that walks successors. When no
    /// seeds can be derived the function returns an analysis that explains
    /// that only configuration or non code files were affected. When the
    /// query succeeds but the resulting subgraph is empty the analysis
    /// reports that the files were modified without any structural impact.
    /// When the query fails the analysis is returned with the Low risk
    /// level and a summary that includes the underlying error so the
    /// changelog pipeline can continue.
    pub async fn analyze(
        &self,
        modified_files: &[PathBuf],
        deleted_files: &[PathBuf],
        new_files: &[PathBuf],
    ) -> ImpactAnalysis {
        let mut all_files: Vec<PathBuf> = Vec::new();
        all_files.extend_from_slice(modified_files);
        all_files.extend_from_slice(new_files);
        all_files.extend_from_slice(deleted_files);

        let mut analysis = ImpactAnalysis {
            files_modified: all_files,
            nodes_affected: Vec::new(),
            downstream_dependencies: Vec::new(),
            public_api_changes: Vec::new(),
            risk_level: RiskLevel::Low,
            summary: String::new(),
        };

        if modified_files.is_empty() && deleted_files.is_empty() && new_files.is_empty() {
            analysis.summary =
                "No code entities affected (configuration or non-code files only).".to_string();
            return analysis;
        }

        let seeds: Vec<String> = modified_files
            .iter()
            .chain(deleted_files.iter())
            .chain(new_files.iter())
            .flat_map(|p| {
                let mut s = Vec::new();
                if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                    s.push(stem.to_string());
                }
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    s.push(name.to_string());
                }
                s
            })
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();

        let subgraph_by_seeds = if !seeds.is_empty() {
            match self
                .code_graph
                .get_relevant_subgraph(&seeds, 2, true)
                .await
            {
                Ok(sg) if sg.node_count() > 0 => Some(sg),
                Ok(_) => None,
                Err(e) => {
                    warn!("CodeGraph seed query failed: {}", e);
                    None
                }
            }
        } else {
            None
        };

        let subgraph = match subgraph_by_seeds {
            Some(sg) => sg,
            None => self.build_subgraph_by_file_paths(modified_files, deleted_files, new_files),
        };

        if subgraph.node_count() == 0 {
            analysis.summary = format!(
                "{} file(s) changed but no code entities found in graph (possibly non-code files).",
                analysis.files_modified.len()
            );
            return analysis;
        }

        let modified_paths: HashSet<String> = modified_files
            .iter()
            .chain(deleted_files.iter())
            .chain(new_files.iter())
            .flat_map(|p| Self::path_variants(p, &self.project_root))
            .collect();

        let mut public_symbols_modified: Vec<(String, String)> = Vec::new();

        for idx in subgraph.node_indices() {
            let node = &subgraph[idx];
            if node.entity_type == irvin_core::EntityType::File {
                continue;
            }

            let is_directly_modified = Self::node_matches_any_path(node, &modified_paths, &self.project_root);

            if is_directly_modified {
                analysis.nodes_affected.push(AffectedNode {
                    node_id: node.id.clone(),
                    entity_type: node.entity_type.as_str().to_string(),
                    name: node.name.clone(),
                    file_path: node.file_path.clone(),
                    directly_modified: true,
                });

                let is_public = node.signature.contains("pub ")
                    || node.signature.contains("export ")
                    || node.signature.contains("public ");
                if is_public {
                    public_symbols_modified.push((node.name.clone(), node.file_path.clone()));
                }
            }
        }

        self.analyze_downstream_dependencies(&subgraph, &modified_paths, &mut analysis);
        self.detect_public_api_changes(
            &public_symbols_modified,
            deleted_files,
            new_files,
            &subgraph,
            &mut analysis,
        );

        analysis.risk_level = self.assess_risk_level(&analysis);
        analysis.summary = self.generate_summary(&analysis);

        debug!(
            "Impact analysis complete: {} nodes affected, {} downstream deps, risk={:?}",
            analysis.nodes_affected.len(),
            analysis.downstream_dependencies.len(),
            analysis.risk_level
        );

        analysis
    }

    /// Builds a directed subgraph from the code graph using non-file nodes whose
    /// `file_path` matches any modified or deleted path. Because stored paths can
    /// vary in format, it expands targets across equivalent representations such as
    /// canonical, project-relative, prefix-stripped, and filename-only forms,
    /// then connects matching nodes that are neighbors in the graph.
    fn build_subgraph_by_file_paths(
        &self,
        modified_files: &[PathBuf],
        deleted_files: &[PathBuf],
        new_files: &[PathBuf],
    ) -> DiGraph<irvin_core::CodeNode, irvin_core::RelationType> {
        let target_variants: HashSet<String> = modified_files
            .iter()
            .chain(deleted_files.iter())
            .chain(new_files.iter())
            .flat_map(|p| Self::path_variants(p, &self.project_root))
            .collect();

        if target_variants.is_empty() {
            return DiGraph::new();
        }

        let all_nodes = self.code_graph.get_all_nodes();
        let matching: Vec<irvin_core::CodeNode> = all_nodes
            .into_iter()
            .filter(|n| {
                if n.entity_type == irvin_core::EntityType::File {
                    return false;
                }
                let v = Self::path_variants(&PathBuf::from(&n.file_path), &self.project_root);
                v.iter().any(|variant| target_variants.contains(variant))
            })
            .collect();

        if matching.is_empty() {
            return DiGraph::new();
        }

        let matching_ids: HashSet<String> = matching.iter().map(|n| n.id.clone()).collect();
        let mut subgraph = DiGraph::new();
        let mut id_to_idx: HashMap<String, petgraph::graph::NodeIndex> = HashMap::new();

        for node in &matching {
            let idx = subgraph.add_node(node.clone());
            id_to_idx.insert(node.id.clone(), idx);
        }

        for node in &matching {
            for neighbor_id in self.code_graph.get_node_neighbors(&node.id) {
                if matching_ids.contains(&neighbor_id) {
                    if let (Some(&src), Some(&tgt)) =
                        (id_to_idx.get(&node.id), id_to_idx.get(&neighbor_id))
                    {
                        if subgraph.find_edge(src, tgt).is_none() {
                            subgraph.add_edge(src, tgt, irvin_core::RelationType::Contains);
                        }
                    }
                }
            }
        }

        subgraph
    }

    /// Generates candidate string forms of a path so lookups remain resilient
    /// when `node.file_path` uses a different formatting convention. It collects
    /// the raw display string, canonicalized path if available, path relative to
    /// `project_root`, common path prefixes stripped, and the base file name.
    fn path_variants(path: &Path, project_root: &Path) -> Vec<String> {
        let mut out = Vec::new();
        let s = path.display().to_string();

        out.push(s.clone());

        if let Ok(canon) = path.canonicalize() {
            out.push(canon.display().to_string());
        }

        if let Ok(rel) = path.strip_prefix(project_root) {
            out.push(rel.display().to_string());
        }

        if path.is_absolute() {
            if let Ok(rel) = path.strip_prefix(project_root) {
                let rel_str = rel.display().to_string();
                if !out.contains(&rel_str) {
                    out.push(rel_str);
                }
            }
        }

        for prefix in &["/home/", "./", "../"] {
            if let Some(stripped) = s.strip_prefix(*prefix) {
                out.push(stripped.to_string());
            }
        }

        if let Some(fname) = path.file_name().and_then(|n| n.to_str()) {
            out.push(fname.to_string());
        }

        out
    }

    /// Checks whether a code node's `file_path` matches any entry in `variants`
    /// after generating path representations relative to `project_root`.
    fn node_matches_any_path(
        node: &irvin_core::CodeNode,
        variants: &HashSet<String>,
        project_root: &Path,
    ) -> bool {
        let node_variants = Self::path_variants(&PathBuf::from(&node.file_path), project_root);
        node_variants.iter().any(|v| variants.contains(v))
    }

    /// Analyze downstream dependencies from the subgraph.
    ///
    /// The function walks every node in the subgraph, skips file level
    /// nodes and directly modified nodes, and reports the ones that have
    /// an incoming edge from a file that was modified. The incoming edges
    /// are indexed once before the node walk so the traversal is linear in
    /// the number of nodes and edges instead of quadratic. The resulting
    /// list is deduplicated by dependent name and file path, keeping the
    /// first occurrence that was observed.
    fn analyze_downstream_dependencies(
        &self,
        subgraph: &DiGraph<irvin_core::CodeNode, RelationType>,
        modified_paths: &HashSet<String>,
        analysis: &mut ImpactAnalysis,
    ) {
        let mut incoming: HashMap<NodeIndex, Vec<(EdgeIndex, NodeIndex)>> = HashMap::new();
        for edge_idx in subgraph.edge_indices() {
            if let Some((source, target)) = subgraph.edge_endpoints(edge_idx) {
                incoming
                    .entry(target)
                    .or_default()
                    .push((edge_idx, source));
            }
        }

        for idx in subgraph.node_indices() {
            let node = &subgraph[idx];

            if node.entity_type == irvin_core::EntityType::File {
                continue;
            }
            if Self::node_matches_any_path(node, modified_paths, &self.project_root) {
                continue;
            }

            let Some(edges) = incoming.get(&idx) else {
                continue;
            };

            for &(edge_idx, source) in edges {
                let source_node = &subgraph[source];
                if !Self::node_matches_any_path(source_node, modified_paths, &self.project_root) {
                    continue;
                }

                let relation = subgraph[edge_idx];
                let risk_note = match relation {
                    RelationType::Calls => format!(
                        "Calls '{}' which was modified — verify compatibility",
                        source_node.name
                    ),
                    RelationType::Imports => format!(
                        "Imports from '{}' which was modified — check exports",
                        source_node.file_path
                    ),
                    RelationType::Inherits => format!(
                        "Inherits from '{}' which was modified — verify interface",
                        source_node.name
                    ),
                    RelationType::Contains => continue,
                };

                analysis.downstream_dependencies.push(DependencyImpact {
                    dependent_name: node.name.clone(),
                    file_path: node.file_path.clone(),
                    relation_type: relation.as_str().to_string(),
                    risk_note,
                });
            }
        }

        let mut seen: HashSet<(String, String)> = HashSet::new();
        analysis
            .downstream_dependencies
            .retain(|dep| seen.insert((dep.dependent_name.clone(), dep.file_path.clone())));
    }

    /// Detect public API changes from modified and deleted symbols.
    ///
    /// Modified public symbols are recorded as signature changes because
    /// the analyzer does not compare old and new signatures; any change to
    /// a public symbol is treated as potentially breaking. Symbols
    /// belonging to deleted files are recorded as removals when their
    /// signature carries a pub or export marker. New files are accepted
    /// for completeness but do not currently contribute to the list.
    fn detect_public_api_changes(
        &self,
        public_symbols_modified: &[(String, String)],
        deleted_files: &[PathBuf],
        new_files: &[PathBuf],
        subgraph: &DiGraph<irvin_core::CodeNode, RelationType>,
        analysis: &mut ImpactAnalysis,
    ) {
        // Modified public symbols become signature changes.
        for (name, path) in public_symbols_modified {
            analysis.public_api_changes.push(PublicApiChange {
                symbol: name.clone(),
                file_path: path.clone(),
                change_type: PublicApiChangeType::SignatureChanged,
                description: format!(
                    "Public symbol '{}' in '{}' was modified. Callers may need updates.",
                    name, path
                ),
            });
        }

        // Deleted files contribute removed public symbols.
        for deleted_path in deleted_files {
            let path_str = deleted_path.display().to_string();
            for idx in subgraph.node_indices() {
                let node = &subgraph[idx];
                if node.file_path == path_str && node.entity_type != irvin_core::EntityType::File
                {
                    let is_public =
                        node.signature.contains("pub ") || node.signature.contains("export ");
                    if is_public {
                        analysis.public_api_changes.push(PublicApiChange {
                            symbol: node.name.clone(),
                            file_path: path_str.clone(),
                            change_type: PublicApiChangeType::Removed,
                            description: format!(
                                "Public symbol '{}' removed (file deleted).",
                                node.name
                            ),
                        });
                    }
                }
            }
        }

        for new_path in new_files {
            let path_str = new_path.display().to_string();
            for idx in subgraph.node_indices() {
                let node = &subgraph[idx];
                if node.file_path == path_str
                    && node.entity_type != irvin_core::EntityType::File
                {
                    let is_public = node.signature.contains("pub ")
                        || node.signature.contains("export ")
                        || node.signature.contains("def ");
                    if is_public {
                        analysis.public_api_changes.push(PublicApiChange {
                            symbol: node.name.clone(),
                            file_path: path_str.clone(),
                            change_type: PublicApiChangeType::Added,
                            description: format!(
                                "New public symbol '{}' added in '{}'.",
                                node.name, path_str
                            ),
                        });
                    }
                }
            }
        }
    }

    /// Assess the overall risk level for the analysis.
    ///
    /// The rules are evaluated in order and the first one that matches
    /// wins. Removing a public API is always critical. Three or more
    /// public API changes, or ten or more downstream dependencies, are
    /// high. Any public API change, or three or more downstream
    /// dependencies, are medium. Everything else is low.
    fn assess_risk_level(&self, analysis: &ImpactAnalysis) -> RiskLevel {
        // Critical: public API removals.
        if analysis
            .public_api_changes
            .iter()
            .any(|c| c.change_type == PublicApiChangeType::Removed)
        {
            return RiskLevel::Critical;
        }

        // High: multiple public API changes or many downstream deps.
        if analysis.public_api_changes.len() >= 3 {
            return RiskLevel::High;
        }
        if analysis.downstream_dependencies.len() >= 10 {
            return RiskLevel::High;
        }

        // Medium: any public API change or some downstream deps.
        if !analysis.public_api_changes.is_empty() {
            return RiskLevel::Medium;
        }
        if analysis.downstream_dependencies.len() >= 3 {
            return RiskLevel::Medium;
        }

        RiskLevel::Low
    }

    /// Build a human readable summary of the analysis.
    ///
    /// The summary lists the number of modified code entities, downstream
    /// impacts and public API changes that were detected, and finishes
    /// with the risk level and its icon. When nothing was detected the
    /// summary reports the number of files that were modified without any
    /// structural impact.
    fn generate_summary(&self, analysis: &ImpactAnalysis) -> String {
        let mut parts = Vec::new();

        let node_count = analysis.nodes_affected.len();
        if node_count > 0 {
            parts.push(format!("{} code entities modified", node_count));
        }

        let dep_count = analysis.downstream_dependencies.len();
        if dep_count > 0 {
            parts.push(format!("{} potential downstream impacts", dep_count));
        }

        let api_count = analysis.public_api_changes.len();
        if api_count > 0 {
            parts.push(format!("{} public API changes", api_count));
        }

        if parts.is_empty() {
            format!(
                "{} file(s) changed with no structural impact detected.",
                analysis.files_modified.len()
            )
        } else {
            format!(
                "{}. Risk level: {} {}",
                parts.join(", "),
                analysis.risk_level.icon(),
                analysis.risk_level
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_core::StorageBackend;
    use irvin_storage::MemoryBackend;

    async fn empty_analyzer() -> ImpactAnalyzer {
        let storage: Arc<dyn StorageBackend> = Arc::new(MemoryBackend::new("test-workspace"));
        let graph = CodeGraph::new(storage, std::env::temp_dir(), "test-workspace")
            .await
            .expect("CodeGraph::new failed in test helper");
        ImpactAnalyzer::new(Arc::new(graph))
    }

    fn signature_change(name: &str) -> PublicApiChange {
        PublicApiChange {
            symbol: name.to_string(),
            file_path: "src/lib.rs".to_string(),
            change_type: PublicApiChangeType::SignatureChanged,
            description: String::new(),
        }
    }

    fn removal(name: &str) -> PublicApiChange {
        PublicApiChange {
            symbol: name.to_string(),
            file_path: "src/lib.rs".to_string(),
            change_type: PublicApiChangeType::Removed,
            description: String::new(),
        }
    }

    fn downstream(name: &str) -> DependencyImpact {
        DependencyImpact {
            dependent_name: name.to_string(),
            file_path: "src/other.rs".to_string(),
            relation_type: "Calls".to_string(),
            risk_note: String::new(),
        }
    }

    fn affected(name: &str) -> AffectedNode {
        AffectedNode {
            node_id: name.to_string(),
            entity_type: "Function".to_string(),
            name: name.to_string(),
            file_path: "src/lib.rs".to_string(),
            directly_modified: true,
        }
    }

    #[tokio::test]
    async fn risk_is_low_when_nothing_is_detected() {
        let analyzer = empty_analyzer().await;
        let analysis = ImpactAnalysis::default();
        assert_eq!(analyzer.assess_risk_level(&analysis), RiskLevel::Low);
    }

    #[tokio::test]
    async fn risk_is_critical_when_a_public_api_is_removed() {
        let analyzer = empty_analyzer().await;
        let analysis = ImpactAnalysis {
            public_api_changes: vec![removal("foo")],
            ..Default::default()
        };
        assert_eq!(analyzer.assess_risk_level(&analysis), RiskLevel::Critical);
    }

    #[tokio::test]
    async fn risk_is_critical_even_when_other_changes_are_small() {
        let analyzer = empty_analyzer().await;
        let analysis = ImpactAnalysis {
            public_api_changes: vec![removal("foo"), signature_change("bar")],
            downstream_dependencies: vec![downstream("a")],
            ..Default::default()
        };
        assert_eq!(analyzer.assess_risk_level(&analysis), RiskLevel::Critical);
    }

    #[tokio::test]
    async fn risk_is_high_for_three_public_api_changes() {
        let analyzer = empty_analyzer().await;
        let analysis = ImpactAnalysis {
            public_api_changes: vec![
                signature_change("a"),
                signature_change("b"),
                signature_change("c"),
            ],
            ..Default::default()
        };
        assert_eq!(analyzer.assess_risk_level(&analysis), RiskLevel::High);
    }

    #[tokio::test]
    async fn risk_is_high_for_ten_downstream_dependencies() {
        let analyzer = empty_analyzer().await;
        let analysis = ImpactAnalysis {
            downstream_dependencies: (0..10)
                .map(|i| downstream(&format!("dep{i}")))
                .collect(),
            ..Default::default()
        };
        assert_eq!(analyzer.assess_risk_level(&analysis), RiskLevel::High);
    }

    #[tokio::test]
    async fn risk_is_medium_for_a_single_public_api_change() {
        let analyzer = empty_analyzer().await;
        let analysis = ImpactAnalysis {
            public_api_changes: vec![signature_change("foo")],
            ..Default::default()
        };
        assert_eq!(analyzer.assess_risk_level(&analysis), RiskLevel::Medium);
    }

    #[tokio::test]
    async fn risk_is_medium_for_a_few_downstream_dependencies() {
        let analyzer = empty_analyzer().await;
        let analysis = ImpactAnalysis {
            downstream_dependencies: vec![downstream("a"), downstream("b"), downstream("c")],
            ..Default::default()
        };
        assert_eq!(analyzer.assess_risk_level(&analysis), RiskLevel::Medium);
    }

    #[tokio::test]
    async fn risk_is_low_for_two_downstream_dependencies() {
        let analyzer = empty_analyzer().await;
        let analysis = ImpactAnalysis {
            downstream_dependencies: vec![downstream("a"), downstream("b")],
            ..Default::default()
        };
        assert_eq!(analyzer.assess_risk_level(&analysis), RiskLevel::Low);
    }

    #[tokio::test]
    async fn summary_reports_file_count_when_nothing_is_affected() {
        let analyzer = empty_analyzer().await;
        let analysis = ImpactAnalysis {
            files_modified: vec![PathBuf::from("src/lib.rs"), PathBuf::from("src/main.rs")],
            ..Default::default()
        };
        let summary = analyzer.generate_summary(&analysis);
        assert!(summary.contains("2 file(s) modified"));
        assert!(summary.contains("no structural impact"));
    }

    #[tokio::test]
    async fn summary_combines_every_category_when_present() {
        let analyzer = empty_analyzer().await;
        let analysis = ImpactAnalysis {
            files_modified: vec![PathBuf::from("src/lib.rs")],
            nodes_affected: vec![affected("foo")],
            downstream_dependencies: vec![downstream("bar")],
            public_api_changes: vec![signature_change("foo")],
            ..Default::default()
        };
        let summary = analyzer.generate_summary(&analysis);
        assert!(summary.contains("1 code entities modified"));
        assert!(summary.contains("1 potential downstream impacts"));
        assert!(summary.contains("1 public API changes"));
        assert!(summary.contains("Risk level"));
    }

    #[tokio::test]
    async fn summary_skips_missing_categories() {
        let analyzer = empty_analyzer().await;
        let analysis = ImpactAnalysis {
            files_modified: vec![PathBuf::from("src/lib.rs")],
            nodes_affected: vec![affected("foo"), affected("bar")],
            ..Default::default()
        };
        let summary = analyzer.generate_summary(&analysis);
        assert!(summary.contains("2 code entities modified"));
        assert!(!summary.contains("downstream"));
        assert!(!summary.contains("public API"));
    }

    #[tokio::test]
    async fn analyze_reports_no_structural_impact_when_the_graph_is_empty() {
        let analyzer = empty_analyzer().await;
        let analysis = analyzer
            .analyze(&[PathBuf::from("config/app.yaml")], &[], &[])
            .await;
        assert_eq!(analysis.risk_level, RiskLevel::Low);
        assert!(analysis.nodes_affected.is_empty());
        assert!(analysis.public_api_changes.is_empty());
        assert!(analysis.downstream_dependencies.is_empty());
        assert!(analysis.summary.contains("no code entities found in graph"));
    }

    #[tokio::test]
    async fn analyze_short_circuits_when_no_seeds_can_be_derived() {
        let analyzer = empty_analyzer().await;
        // The root path has no file stem, so no seeds are produced and
        // the analyzer returns the configuration summary without
        // querying the graph.
        let analysis = analyzer.analyze(&[PathBuf::from("/")], &[], &[]).await;
        assert_eq!(analysis.risk_level, RiskLevel::Low);
        assert!(analysis.summary.contains("configuration"));
        assert!(analysis.nodes_affected.is_empty());
    }

    #[tokio::test]
    async fn analyze_records_the_modified_files_in_the_result() {
        let analyzer = empty_analyzer().await;
        let modified = vec![PathBuf::from("src/lib.rs")];
        let analysis = analyzer.analyze(&modified, &[], &[]).await;
        assert_eq!(analysis.files_modified, modified);
    }

    #[tokio::test]
    async fn downstream_dependencies_reports_calls_relation() {
        use irvin_core::{CodeNode, EntityType};

        let analyzer = empty_analyzer().await;
        let mut g: DiGraph<CodeNode, RelationType> = DiGraph::new();

        let callee = g.add_node(
            CodeNode::new("f:callee", EntityType::Function, "callee", "src/a.rs")
        );
        let caller = g.add_node(
            CodeNode::new("f:caller", EntityType::Function, "caller", "src/b.rs")
        );
        g.add_edge(callee, caller, RelationType::Calls);

        let mut analysis = ImpactAnalysis::default();
        let mut modified = HashSet::new();
        modified.insert("src/a.rs".to_string());

        analyzer.analyze_downstream_dependencies(&g, &modified, &mut analysis);

        assert_eq!(analysis.downstream_dependencies.len(), 1);
        let dep = &analysis.downstream_dependencies[0];
        assert_eq!(dep.dependent_name, "caller");
        assert_eq!(dep.file_path, "src/b.rs");
        assert_eq!(dep.relation_type, "calls");
        assert!(dep.risk_note.contains("callee"));
    }

    #[tokio::test]
    async fn downstream_dependencies_ignores_contains_edges() {
        use irvin_core::{CodeNode, EntityType};

        let analyzer = empty_analyzer().await;
        let mut g: DiGraph<CodeNode, RelationType> = DiGraph::new();

        // Misma dirección: archivo modificado → "dependiente" (para el edge Contains)
        let parent = g.add_node(
            CodeNode::new("f:parent", EntityType::File, "parent", "src/a.rs")
        );
        let child = g.add_node(
            CodeNode::new("f:child", EntityType::Function, "child", "src/b.rs")
        );
        g.add_edge(parent, child, RelationType::Contains);

        let mut analysis = ImpactAnalysis::default();
        let mut modified = HashSet::new();
        modified.insert("src/a.rs".to_string());

        analyzer.analyze_downstream_dependencies(&g, &modified, &mut analysis);
        assert!(analysis.downstream_dependencies.is_empty());
    }

    #[tokio::test]
    async fn downstream_dependencies_dedups_same_dependent() {
        use irvin_core::{CodeNode, EntityType};

        let analyzer = empty_analyzer().await;
        let mut g: DiGraph<CodeNode, RelationType> = DiGraph::new();
        let a = g.add_node(CodeNode::new("f:a", EntityType::Function, "a", "src/a.rs"));
        let b = g.add_node(CodeNode::new("f:b", EntityType::Function, "b", "src/b.rs"));
        let c = g.add_node(CodeNode::new("f:c", EntityType::Function, "c", "src/c.rs"));

        g.add_edge(a, c, RelationType::Calls);
        g.add_edge(b, c, RelationType::Calls);

        let mut analysis = ImpactAnalysis::default();
        let mut modified = HashSet::new();
        modified.insert("src/a.rs".to_string());
        modified.insert("src/b.rs".to_string());

        analyzer.analyze_downstream_dependencies(&g, &modified, &mut analysis);

        assert_eq!(analysis.downstream_dependencies.len(), 1);
        assert_eq!(analysis.downstream_dependencies[0].dependent_name, "c");
        assert_eq!(analysis.downstream_dependencies[0].file_path, "src/c.rs");
    }

    #[tokio::test]
    async fn detect_public_api_changes_marks_signature_changes() {
        use irvin_core::CodeNode;

        let analyzer = empty_analyzer().await;
        let g: DiGraph<CodeNode, RelationType> = DiGraph::new();

        let symbols = vec![("my_public_fn".to_string(), "src/lib.rs".to_string())];
        let mut analysis = ImpactAnalysis::default();

        analyzer.detect_public_api_changes(&symbols, &[], &[], &g, &mut analysis);

        assert_eq!(analysis.public_api_changes.len(), 1);
        let change = &analysis.public_api_changes[0];
        assert_eq!(change.symbol, "my_public_fn");
        assert_eq!(change.file_path, "src/lib.rs");
        assert_eq!(change.change_type, PublicApiChangeType::SignatureChanged);
        assert!(change.description.contains("my_public_fn"));
    }

    #[tokio::test]
    async fn detect_public_api_changes_marks_removed_symbols_from_deleted_files() {
        use irvin_core::{CodeNode, EntityType};

        let analyzer = empty_analyzer().await;
        let mut g: DiGraph<CodeNode, RelationType> = DiGraph::new();

        g.add_node(
            CodeNode::new("f:gone", EntityType::Function, "gone", "src/deleted.rs")
                .with_signature("pub fn gone()")
        );
        g.add_node(
            CodeNode::new("f:priv", EntityType::Function, "priv", "src/deleted.rs")
                .with_signature("fn priv()")
        );

        let deleted = vec![PathBuf::from("src/deleted.rs")];
        let mut analysis = ImpactAnalysis::default();

        analyzer.detect_public_api_changes(&[], &deleted, &[], &g, &mut analysis);

        assert_eq!(analysis.public_api_changes.len(), 1);
        let change = &analysis.public_api_changes[0];
        assert_eq!(change.symbol, "gone");
        assert_eq!(change.change_type, PublicApiChangeType::Removed);
    }

    #[tokio::test]
    async fn detect_public_api_changes_empty_when_nothing_public() {
        use irvin_core::{CodeNode, EntityType};

        let analyzer = empty_analyzer().await;
        let mut g: DiGraph<CodeNode, RelationType> = DiGraph::new();
        g.add_node(
            CodeNode::new("f:priv", EntityType::Function, "priv", "src/deleted.rs")
                .with_signature("fn priv()")
        );

        let deleted = vec![PathBuf::from("src/deleted.rs")];
        let mut analysis = ImpactAnalysis::default();

        analyzer.detect_public_api_changes(&[], &deleted, &[], &g, &mut analysis);

        assert!(analysis.public_api_changes.is_empty());
    }
}
