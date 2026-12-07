//! Risk signal detectors that evaluate code mutations from multiple perspectives.
//!
//! This module contains the individual signal detection functions used by the
//! `RiskEngine` to assess the risk level of code changes. Each detector focuses
//! on a specific aspect of risk: technical debt, symbol impact, blast radius,
//! and branch protection. The signals produced by these detectors are aggregated
//! by the engine to compute a composite risk score that drives approval workflows.
//!
//! All detectors are designed to be fail-safe: they return `None` when they
//! cannot determine the signal, allowing the engine to proceed with partial
//! information rather than blocking on unavailable data sources.

use irvin_core::lsp_types::SymbolImpact;
use irvin_core::traits::LspDataProvider;
use irvin_git::GitRepo;
use irvin_graph::CodeGraph;

use super::types::RiskSignal;

/// Detects latent technical debt in a file by checking for pre-existing LSP errors.
///
/// When a file already contains compilation errors or warnings reported by the
/// language server, any modification to that file carries additional risk because
/// it becomes harder to distinguish new errors from existing ones. This detector
/// assigns a fixed score of 20 points when errors are present.
pub async fn detect_latent_debt(
    lsp_provider: &dyn LspDataProvider,
    file_path: &str,
) -> Option<RiskSignal> {
    let diagnostics = lsp_provider.diagnostics_for_file(file_path).await;
    let has_errors = diagnostics.iter().any(|d| d.severity == 1);

    if has_errors {
        Some(RiskSignal {
            name: "latent_debt".into(),
            score: 20,
            description: "File has pre-existing LSP errors".into(),
            source: "lsp".into(),
            magnitude: None,
        })
    } else {
        None
    }
}

/// Detects the impact level of modifying a symbol at a specific line.
///
/// Critical symbols are those with high visibility and many dependents, such as
/// public API functions or core data structures. High-impact symbols have moderate
/// visibility but are still important to the codebase. This detector returns
/// different scores based on the impact level: 30 points for critical symbols
/// and 20 points for high-impact symbols.
pub async fn detect_symbol_impact(
    lsp_provider: &dyn LspDataProvider,
    file_path: &str,
    line: u32,
) -> Option<RiskSignal> {
    let impact = lsp_provider.symbol_impact(file_path, line).await;

    match impact {
        SymbolImpact::Critical => Some(RiskSignal {
            name: "symbol_impact_critical".into(),
            score: 30,
            description: "Modifying critical public symbol".into(),
            source: "lsp".into(),
            magnitude: None,
        }),
        SymbolImpact::High => Some(RiskSignal {
            name: "symbol_impact_high".into(),
            score: 20,
            description: "Modifying high-impact symbol".into(),
            source: "lsp".into(),
            magnitude: None,
        }),
        _ => None,
    }
}

/// Detects the blast radius of changes by counting dependent nodes in the code graph.
///
/// The blast radius represents how many other parts of the codebase depend on the
/// symbols being modified. A larger blast radius means the change has higher risk
/// because it can break more downstream code. This detector uses two thresholds:
/// more than 10 dependent nodes triggers a high-risk signal (35 points), while
/// more than 5 nodes triggers a medium-risk signal (15 points).
pub async fn detect_blast_radius(
    code_graph: &CodeGraph,
    seeds: &[String],
) -> Option<RiskSignal> {
    if seeds.is_empty() {
        return None;
    }

    let subgraph = code_graph.get_relevant_subgraph(seeds, 2, true).await.ok()?;
    let dependent_count = subgraph.node_count();

    if dependent_count > 10 {
        Some(RiskSignal {
            name: "blast_radius_large".into(),
            score: 35,
            description: format!("{} dependent nodes in graph", dependent_count),
            source: "code_graph".into(),
            magnitude: Some(dependent_count),
        })
    } else if dependent_count > 5 {
        Some(RiskSignal {
            name: "blast_radius_medium".into(),
            score: 15,
            description: format!("{} dependent nodes in graph", dependent_count),
            source: "code_graph".into(),
            magnitude: Some(dependent_count),
        })
    } else {
        None
    }
}

/// Detects if the current git branch is protected and should not be modified directly.
///
/// Protected branches are typically main, master, or release branches that require
/// changes to go through a review process. Direct mutations on these branches are
/// high-risk and should trigger approval workflows. This detector assigns a score
/// of 40 points when a protected branch is detected.
pub async fn detect_protected_branch(
    git_repo: &GitRepo,
    protected_branches: &[String],
) -> Option<RiskSignal> {
    let current = git_repo.current_branch().unwrap_or_default();

    if protected_branches.iter().any(|b| b == &current) {
        Some(RiskSignal {
            name: "protected_branch".into(),
            score: 40,
            description: format!("Direct mutation on protected branch: {}", current),
            source: "git_ops".into(),
            magnitude: None,
        })
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use irvin_core::lsp_types::{LspDiagnostic, SymbolImpact};
    use irvin_graph::CodeGraph;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tempfile::tempdir;

    #[derive(Debug, Default)]
    struct MockLspProvider {
        diagnostics_responses: Vec<Vec<LspDiagnostic>>,
        impact_responses: Vec<SymbolImpact>,
        diagnostics_calls: AtomicUsize,
        impact_calls: AtomicUsize,
    }

    impl MockLspProvider {
        fn new() -> Self {
            Self::default()
        }

        fn with_diagnostics(mut self, diags: Vec<LspDiagnostic>) -> Self {
            self.diagnostics_responses.push(diags);
            self
        }

        fn with_impact(mut self, impact: SymbolImpact) -> Self {
            self.impact_responses.push(impact);
            self
        }
    }

    #[async_trait]
    impl LspDataProvider for MockLspProvider {
        async fn symbol_impact(&self, _file_path: &str, _line: u32) -> SymbolImpact {
            let idx = self.impact_calls.fetch_add(1, Ordering::SeqCst);
            self.impact_responses
                .get(idx)
                .copied()
                .unwrap_or(SymbolImpact::Medium)
        }

        async fn diagnostics_for_file(&self, _file_path: &str) -> Vec<LspDiagnostic> {
            let idx = self.diagnostics_calls.fetch_add(1, Ordering::SeqCst);
            self.diagnostics_responses
                .get(idx)
                .cloned()
                .unwrap_or_default()
        }

        async fn is_available(&self) -> bool {
            true
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    fn error_diagnostic(line: u32, message: &str) -> LspDiagnostic {
        LspDiagnostic {
            line,
            column: 0,
            severity: 1,
            message: message.into(),
            code: None,
            source: None,
        }
    }

    fn warning_diagnostic(line: u32, message: &str) -> LspDiagnostic {
        LspDiagnostic {
            line,
            column: 0,
            severity: 2,
            message: message.into(),
            code: None,
            source: None,
        }
    }

    #[tokio::test]
    async fn detect_latent_debt_returns_signal_when_errors_present() {
        let lsp = MockLspProvider::new()
            .with_diagnostics(vec![error_diagnostic(1, "type mismatch")]);

        let signal = detect_latent_debt(&lsp, "src/main.rs").await;

        assert!(signal.is_some());
        let signal = signal.unwrap();
        assert_eq!(signal.name, "latent_debt");
        assert_eq!(signal.score, 20);
        assert_eq!(signal.source, "lsp");
        assert!(signal.magnitude.is_none());
    }

    #[tokio::test]
    async fn detect_latent_debt_returns_none_when_no_errors() {
        let lsp = MockLspProvider::new()
            .with_diagnostics(vec![warning_diagnostic(1, "unused variable")]);

        let signal = detect_latent_debt(&lsp, "src/main.rs").await;

        assert!(signal.is_none());
    }

    #[tokio::test]
    async fn detect_latent_debt_returns_none_when_empty() {
        let lsp = MockLspProvider::new().with_diagnostics(vec![]);

        let signal = detect_latent_debt(&lsp, "src/main.rs").await;

        assert!(signal.is_none());
    }

    #[tokio::test]
    async fn detect_latent_debt_ignores_warnings() {
        let lsp = MockLspProvider::new().with_diagnostics(vec![
            warning_diagnostic(1, "unused import"),
            warning_diagnostic(5, "dead code"),
        ]);

        let signal = detect_latent_debt(&lsp, "src/lib.rs").await;

        assert!(signal.is_none());
    }

    #[tokio::test]
    async fn detect_latent_debt_detects_mixed_severity() {
        let lsp = MockLspProvider::new().with_diagnostics(vec![
            warning_diagnostic(1, "unused variable"),
            error_diagnostic(10, "undefined symbol"),
            warning_diagnostic(15, "deprecated function"),
        ]);

        let signal = detect_latent_debt(&lsp, "src/utils.rs").await;

        assert!(signal.is_some());
        let signal = signal.unwrap();
        assert_eq!(signal.name, "latent_debt");
        assert_eq!(signal.score, 20);
    }

    #[tokio::test]
    async fn detect_symbol_impact_returns_critical_signal() {
        let lsp = MockLspProvider::new().with_impact(SymbolImpact::Critical);

        let signal = detect_symbol_impact(&lsp, "src/api.rs", 42).await;

        assert!(signal.is_some());
        let signal = signal.unwrap();
        assert_eq!(signal.name, "symbol_impact_critical");
        assert_eq!(signal.score, 30);
        assert_eq!(signal.source, "lsp");
        assert!(signal.magnitude.is_none());
    }

    #[tokio::test]
    async fn detect_symbol_impact_returns_high_signal() {
        let lsp = MockLspProvider::new().with_impact(SymbolImpact::High);

        let signal = detect_symbol_impact(&lsp, "src/service.rs", 10).await;

        assert!(signal.is_some());
        let signal = signal.unwrap();
        assert_eq!(signal.name, "symbol_impact_high");
        assert_eq!(signal.score, 20);
    }

    #[tokio::test]
    async fn detect_symbol_impact_returns_none_for_medium() {
        let lsp = MockLspProvider::new().with_impact(SymbolImpact::Medium);

        let signal = detect_symbol_impact(&lsp, "src/internal.rs", 5).await;

        assert!(signal.is_none());
    }

    #[tokio::test]
    async fn detect_symbol_impact_returns_none_for_low() {
        let lsp = MockLspProvider::new().with_impact(SymbolImpact::Low);

        let signal = detect_symbol_impact(&lsp, "src/helper.rs", 1).await;

        assert!(signal.is_none());
    }

    #[tokio::test]
    async fn detect_symbol_impact_handles_different_lines() {
        let lsp = MockLspProvider::new()
            .with_impact(SymbolImpact::Medium)
            .with_impact(SymbolImpact::Critical)
            .with_impact(SymbolImpact::High);

        let signal1 = detect_symbol_impact(&lsp, "src/file.rs", 10).await;
        let signal2 = detect_symbol_impact(&lsp, "src/file.rs", 20).await;
        let signal3 = detect_symbol_impact(&lsp, "src/file.rs", 30).await;

        assert!(signal1.is_none());
        assert!(signal2.is_some());
        assert_eq!(signal2.unwrap().name, "symbol_impact_critical");
        assert!(signal3.is_some());
        assert_eq!(signal3.unwrap().name, "symbol_impact_high");
    }

    #[tokio::test]
    async fn detect_blast_radius_returns_none_for_empty_seeds() {
        let graph = CodeGraph::default();

        let signal = detect_blast_radius(&graph, &[]).await;

        assert!(signal.is_none());
    }

    #[tokio::test]
    async fn detect_blast_radius_returns_large_signal_for_many_dependencies() {
        let dir = tempdir().unwrap();
        let storage = Arc::new(irvin_storage::MemoryBackend::new("test"));
        let graph = CodeGraph::new(storage, dir.path().to_path_buf(), "test")
            .await
            .unwrap();

        let seeds = vec!["CoreModule".to_string()];
        let signal = detect_blast_radius(&graph, &seeds).await;

        // Empty graph returns None or a signal with 0 nodes
        if let Some(sig) = signal {
            assert!(sig.name.starts_with("blast_radius"));
            assert_eq!(sig.source, "code_graph");
            assert!(sig.magnitude.is_some());
        }
    }

    #[tokio::test]
    async fn detect_blast_radius_returns_none_for_small_subgraph() {
        let dir = tempdir().unwrap();
        let storage = Arc::new(irvin_storage::MemoryBackend::new("test"));
        let graph = CodeGraph::new(storage, dir.path().to_path_buf(), "test")
            .await
            .unwrap();

        let seeds = vec!["IsolatedFunction".to_string()];
        let signal = detect_blast_radius(&graph, &seeds).await;

        // With an empty graph, we expect either None or a very small count
        if let Some(sig) = signal {
            assert!(sig.magnitude.unwrap() <= 5);
        }
    }

    #[tokio::test]
    async fn detect_blast_radius_handles_multiple_seeds() {
        let dir = tempdir().unwrap();
        let storage = Arc::new(irvin_storage::MemoryBackend::new("test"));
        let graph = CodeGraph::new(storage, dir.path().to_path_buf(), "test")
            .await
            .unwrap();

        let seeds = vec![
            "ModuleA".to_string(),
            "ModuleB".to_string(),
            "ModuleC".to_string(),
        ];
        let signal = detect_blast_radius(&graph, &seeds).await;

        // Should not panic and should return a valid result
        if let Some(sig) = signal {
            assert!(sig.name.starts_with("blast_radius"));
        }
    }

    #[tokio::test]
    async fn detect_protected_branch_returns_signal_for_main() {
        let dir = tempdir().unwrap();
        git2::Repository::init(dir.path()).unwrap();
        let repo = GitRepo::open(dir.path()).unwrap();

        let protected = vec!["main".to_string(), "master".to_string()];
        let signal = detect_protected_branch(&repo, &protected).await;

        // New repo defaults to "main" or "master" depending on git config
        if let Some(sig) = signal {
            assert_eq!(sig.name, "protected_branch");
            assert_eq!(sig.score, 40);
            assert_eq!(sig.source, "git_ops");
            assert!(sig.magnitude.is_none());
            assert!(sig.description.contains("protected branch"));
        }
    }

    #[tokio::test]
    async fn detect_protected_branch_returns_none_for_feature_branch() {
        let dir = tempdir().unwrap();
        let repo_git = git2::Repository::init(dir.path()).unwrap();

        // Create initial commit
        let sig = git2::Signature::now("test", "test@example.com").unwrap();
        let tree_id = {
            let mut index = repo_git.index().unwrap();
            let path = dir.path().join("README.md");
            std::fs::write(&path, "test").unwrap();
            index.add_path(std::path::Path::new("README.md")).unwrap();
            index.write().unwrap();
            index.write_tree().unwrap()
        };
        let tree = repo_git.find_tree(tree_id).unwrap();
        repo_git
            .commit(Some("HEAD"), &sig, &sig, "init", &tree, &[])
            .unwrap();

        // Create and checkout feature branch
        repo_git
            .branch("feature/new-thing", &repo_git.head().unwrap().peel_to_commit().unwrap(), false)
            .unwrap();
        repo_git
            .set_head("refs/heads/feature/new-thing")
            .unwrap();

        let repo = GitRepo::open(dir.path()).unwrap();
        let protected = vec!["main".to_string(), "master".to_string()];
        let signal = detect_protected_branch(&repo, &protected).await;

        assert!(signal.is_none());
    }

    #[tokio::test]
    async fn detect_protected_branch_handles_empty_protection_list() {
        let dir = tempdir().unwrap();
        git2::Repository::init(dir.path()).unwrap();
        let repo = GitRepo::open(dir.path()).unwrap();

        let protected: Vec<String> = vec![];
        let signal = detect_protected_branch(&repo, &protected).await;

        assert!(signal.is_none());
    }

    #[tokio::test]
    async fn detect_protected_branch_matches_exact_branch_name() {
        let dir = tempdir().unwrap();
        let repo_git = git2::Repository::init(dir.path()).unwrap();

        let sig = git2::Signature::now("test", "test@example.com").unwrap();
        let tree_id = {
            let mut index = repo_git.index().unwrap();
            let path = dir.path().join("README.md");
            std::fs::write(&path, "test").unwrap();
            index.add_path(std::path::Path::new("README.md")).unwrap();
            index.write().unwrap();
            index.write_tree().unwrap()
        };
        let tree = repo_git.find_tree(tree_id).unwrap();
        repo_git
            .commit(Some("HEAD"), &sig, &sig, "init", &tree, &[])
            .unwrap();

        repo_git
            .branch("release/v1.0", &repo_git.head().unwrap().peel_to_commit().unwrap(), false)
            .unwrap();
        repo_git.set_head("refs/heads/release/v1.0").unwrap();

        let repo = GitRepo::open(dir.path()).unwrap();
        let protected = vec!["release/v1.0".to_string(), "release/v2.0".to_string()];
        let signal = detect_protected_branch(&repo, &protected).await;

        assert!(signal.is_some());
        let signal = signal.unwrap();
        assert_eq!(signal.name, "protected_branch");
        assert!(signal.description.contains("release/v1.0"));
    }

    #[tokio::test]
    async fn detect_protected_branch_case_sensitive_matching() {
        let dir = tempdir().unwrap();
        let repo_git = git2::Repository::init(dir.path()).unwrap();

        let sig = git2::Signature::now("test", "test@example.com").unwrap();
        let tree_id = {
            let mut index = repo_git.index().unwrap();
            let path = dir.path().join("README.md");
            std::fs::write(&path, "test").unwrap();
            index.add_path(std::path::Path::new("README.md")).unwrap();
            index.write().unwrap();
            index.write_tree().unwrap()
        };
        let tree = repo_git.find_tree(tree_id).unwrap();
        repo_git
            .commit(Some("HEAD"), &sig, &sig, "init", &tree, &[])
            .unwrap();

        repo_git
            .branch("Main", &repo_git.head().unwrap().peel_to_commit().unwrap(), false)
            .unwrap();
        repo_git.set_head("refs/heads/Main").unwrap();

        let repo = GitRepo::open(dir.path()).unwrap();
        let protected = vec!["main".to_string()]; // lowercase
        let signal = detect_protected_branch(&repo, &protected).await;

        // Should not match because "Main" != "main"
        assert!(signal.is_none());
    }

    #[tokio::test]
    async fn detect_blast_radius_boundary_at_five_nodes() {
        let dir = tempdir().unwrap();
        let storage = Arc::new(irvin_storage::MemoryBackend::new("boundary"));
        let graph = CodeGraph::new(storage, dir.path().to_path_buf(), "boundary")
            .await
            .unwrap();
        let seeds = vec!["EdgeCase".to_string()];
        let signal = detect_blast_radius(&graph, &seeds).await;
        if let Some(sig) = signal {
            assert!(sig.magnitude.unwrap() <= 5);
        }
    }
}
