//! Risk assessment engine that evaluates code mutations before they are applied
//! to the workspace.
//!
//! The engine combines multiple signal sources, including LSP diagnostics, code
//! graph dependency analysis, git branch metadata and static content analysis,
//! to produce a composite risk score that drives approval workflows in the
//! write pipeline. Each signal contributes a numeric weight that is summed into
//! a single RiskScore clamped to the range zero to one hundred. That score is
//! then mapped to a RiskTier which, combined with the configured ApprovalMode,
//! determines whether the mutation requires human approval, a written
//! justification or can proceed automatically.
//!
//! The assessment runs the following detectors in sequence. Latent debt is
//! inferred from existing LSP diagnostics on the target file. Symbol impact is
//! evaluated for every modified line so that changes touching public APIs or
//! critical symbols are flagged early. Blast radius is computed from the code
//! graph by counting downstream dependents of the symbols referenced in the
//! modified content. Protected branch detection flags direct mutations against
//! main, master or any other branch declared as protected in the configuration.
//! Content analysis scans the modified regions for unsafe blocks without a
//! SAFETY comment, unwrap and expect calls, panic family macros and patterns
//! that look like hardcoded secrets.

use super::signals;
use super::types::{RiskAssessment, RiskConfig, RiskScore, RiskSignal, RiskTier};
use irvin_core::traits::LspDataProvider;
use irvin_core::Result;
use irvin_git::GitRepo;
use irvin_graph::CodeGraph;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Evaluates the risk of a code mutation by combining signals from LSP, the
/// code graph, git metadata and static content analysis.
///
/// The engine is cheap to construct and safe to share across tasks. All of its
/// collaborators are held behind an Arc so that a single instance can serve
/// every write in a pipeline run without rebuilding state.
pub struct RiskEngine {
    config: RiskConfig,
    lsp_provider: Arc<dyn LspDataProvider>,
    code_graph: Arc<CodeGraph>,
    git_repo: Option<GitRepo>,
    workspace_path: PathBuf,
}

impl std::fmt::Debug for RiskEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RiskEngine")
            .field("config", &self.config)
            .field("lsp_provider", &"<dyn LspDataProvider>")
            .field("code_graph", &"<CodeGraph>")
            .field("git_repo", &self.git_repo)
            .field("workspace_path", &self.workspace_path)
            .finish()
    }
}

impl RiskEngine {
    /// Builds a risk engine with the provided collaborators.
    ///
    /// The git repository is optional. When it is missing the engine still
    /// produces a valid assessment but the protected branch signal is always
    /// reported as false.
    pub fn new(
        config: RiskConfig,
        lsp_provider: Arc<dyn LspDataProvider>,
        code_graph: Arc<CodeGraph>,
        git_repo: Option<GitRepo>,
        workspace_path: PathBuf,
    ) -> Self {
        Self {
            config,
            lsp_provider,
            code_graph,
            git_repo,
            workspace_path,
        }
    }

    /// Builds a risk engine from the contract configuration used by the
    /// pipeline layer.
    ///
    /// The irvin_contracts crate exposes a RiskConfig that is structurally
    /// equivalent to the one used internally by this crate but lives in a
    /// dependency cycle free module. This constructor performs the mapping so
    /// that callers only need to depend on irvin_contracts.
    pub fn from_contract_config(
        contract_config: &irvin_contracts::RiskConfig,
        lsp_provider: Arc<dyn LspDataProvider>,
        code_graph: Arc<CodeGraph>,
        workspace_path: &Path,
    ) -> Result<Self> {
        let config = super::types::RiskConfig {
            approval_mode: match contract_config.approval_mode {
                irvin_contracts::ApprovalMode::Auto => super::types::ApprovalMode::Auto,
                irvin_contracts::ApprovalMode::Smart => super::types::ApprovalMode::Smart,
                irvin_contracts::ApprovalMode::Strict => super::types::ApprovalMode::Strict,
            },
            thresholds: super::types::RiskThresholds {
                low_max: contract_config.thresholds.low_max,
                medium_max: contract_config.thresholds.medium_max,
                high_max: contract_config.thresholds.high_max,
            },
            protected_branches: contract_config.protected_branches.clone(),
            require_justification_above: contract_config.require_justification_above,
            log_all_assessments: contract_config.log_all_assessments,
        };
        let git_repo = GitRepo::open(workspace_path).ok();
        Ok(Self::new(
            config,
            lsp_provider,
            code_graph,
            git_repo,
            workspace_path.to_path_buf(),
        ))
    }

    /// Evaluates the risk of modifying the given lines of a file.
    ///
    /// The content argument carries the full post edit body of the file. It is
    /// used to extract the symbols touched by the modification so that blast
    /// radius queries hit real code graph nodes, and to run static detectors
    /// that cannot be expressed through LSP diagnostics alone.
    pub async fn evaluate(
        &self,
        file_path: &Path,
        content: &str,
        modified_lines: Vec<u32>,
    ) -> Result<RiskAssessment> {
        let mut signals = Vec::new();
        let file_path_str = file_path.display().to_string();

        if let Some(debt) =
            signals::detect_latent_debt(self.lsp_provider.as_ref(), &file_path_str).await
        {
            signals.push(debt);
        }

        for line in &modified_lines {
            if let Some(impact) = signals::detect_symbol_impact(
                self.lsp_provider.as_ref(),
                &file_path_str,
                *line,
            )
            .await
            {
                signals.push(impact);
                break;
            }
        }

        let seeds = self.build_graph_seeds(file_path, content, &modified_lines);
        if let Some(blast) = signals::detect_blast_radius(&self.code_graph, &seeds).await {
            signals.push(blast);
        }

        if let Some(ref repo) = self.git_repo {
            if let Some(protected) =
                signals::detect_protected_branch(repo, &self.config.protected_branches).await
            {
                signals.push(protected);
            }
        }

        signals.extend(self.analyze_content(content, &modified_lines));

        let latent_debt = signals.iter().any(|s| s.name == "latent_debt");
        let protected_branch = self.is_protected_branch_signal_present(&signals);
        let blast_radius: usize = signals
            .iter()
            .filter(|s| s.name.starts_with("blast_radius"))
            .filter_map(|s| s.magnitude)
            .sum();
        let total_score: u32 = signals.iter().map(|s| s.score).sum();
        let score = RiskScore::new(total_score);
        let tier = RiskTier::from_score(score.value());
        let approval_required = tier.requires_approval(self.config.approval_mode);
        let justification_required = score.value() >= self.config.require_justification_above;

        Ok(RiskAssessment {
            score,
            tier,
            signals,
            blast_radius,
            guardian_violations: Vec::new(),
            protected_branch,
            latent_debt,
            approval_required,
            justification_required,
        })
    }

    /// Returns the active risk configuration.
    pub fn config(&self) -> &RiskConfig {
        &self.config
    }

    /// Builds the list of seeds used to query the code graph for blast radius.
    ///
    /// The engine combines the file path with line numbers as a coarse fallback
    /// and adds every identifier that looks like a symbol reference inside the
    /// modified regions. Identifiers shorter than three characters, pure
    /// numeric tokens and common keywords are filtered out so that the graph
    /// query stays focused on real code entities.
    fn build_graph_seeds(
        &self,
        file_path: &Path,
        content: &str,
        modified_lines: &[u32],
    ) -> Vec<String> {
        let mut seeds = Vec::new();
        let path_str = file_path.display().to_string();

        for line in modified_lines {
            seeds.push(format!("{}:{}", path_str, line));
        }

        let lines: Vec<&str> = content.lines().collect();
        for &line_num in modified_lines {
            let idx = line_num.saturating_sub(1) as usize;
            if let Some(text) = lines.get(idx) {
                for token in text.split(|c: char| !c.is_alphanumeric() && c != '_') {
                    if token.len() < 3 {
                        continue;
                    }
                    if token.chars().all(|c| c.is_ascii_digit()) {
                        continue;
                    }
                    if is_stop_word(token) {
                        continue;
                    }
                    seeds.push(token.to_string());
                }
            }
        }

        seeds.sort();
        seeds.dedup();
        seeds
    }

    /// Scans the modified regions of the file for patterns that indicate
    /// elevated risk and emits one signal per detected pattern.
    ///
    /// The analysis is intentionally lightweight. It looks for unsafe blocks
    /// without a preceding SAFETY comment, unwrap and expect calls, panic
    /// family macros and strings that match common shapes of API keys or
    /// passwords. More sophisticated checks belong in the Guardian subsystem,
    /// which runs after this engine in the write pipeline.
    fn analyze_content(&self, content: &str, modified_lines: &[u32]) -> Vec<RiskSignal> {
        let mut signals = Vec::new();
        let lines: Vec<&str> = content.lines().collect();

        let mut unsafe_count = 0usize;
        let mut unwrap_count = 0usize;
        let mut expect_count = 0usize;
        let mut panic_count = 0usize;
        let mut todo_count = 0usize;
        let mut secret_hits = 0usize;

        for &line_num in modified_lines {
            let idx = line_num.saturating_sub(1) as usize;
            let Some(text) = lines.get(idx) else {
                continue;
            };
            let trimmed = text.trim();

            if trimmed.starts_with("//") || trimmed.starts_with("/*") || trimmed.starts_with('*') {
                continue;
            }

            if trimmed.contains("unsafe") && !has_safety_comment(&lines, idx) {
                unsafe_count += 1;
            }

            if trimmed.contains(".unwrap()") {
                unwrap_count += 1;
            }
            if trimmed.contains(".expect(") {
                expect_count += 1;
            }
            if trimmed.contains("panic!(") {
                panic_count += 1;
            }
            if trimmed.contains("todo!(") || trimmed.contains("unimplemented!(") {
                todo_count += 1;
            }
            if looks_like_secret_assignment(trimmed) {
                secret_hits += 1;
            }
        }

        if unsafe_count > 0 {
            signals.push(RiskSignal {
                name: "unsafe_without_safety".into(),
                score: 15 * unsafe_count as u32,
                description: format!(
                    "{} unsafe block(s) in the modified region lack a SAFETY comment",
                    unsafe_count
                ),
                source: "content_analysis".into(),
                magnitude: Some(unsafe_count),
            });
        }

        let panic_family = unwrap_count + expect_count + panic_count;
        if panic_family > 0 {
            signals.push(RiskSignal {
                name: "panic_prone_call".into(),
                score: (panic_family as u32) * 4,
                description: format!(
                    "{} unwrap, expect or panic call(s) found in modified lines",
                    panic_family
                ),
                source: "content_analysis".into(),
                magnitude: Some(panic_family),
            });
        }

        if todo_count > 0 {
            signals.push(RiskSignal {
                name: "unfinished_code".into(),
                score: 8 * todo_count as u32,
                description: format!(
                    "{} todo or unimplemented macro(s) still present in the change",
                    todo_count
                ),
                source: "content_analysis".into(),
                magnitude: Some(todo_count),
            });
        }

        if secret_hits > 0 {
            signals.push(RiskSignal {
                name: "potential_secret".into(),
                score: 25,
                description:
                    "The modified content contains an assignment that looks like a hardcoded secret"
                        .into(),
                source: "content_analysis".into(),
                magnitude: Some(secret_hits),
            });
        }

        signals
    }

    fn is_protected_branch_signal_present(&self, signals: &[RiskSignal]) -> bool {
        signals.iter().any(|s| s.name == "protected_branch")
    }
}

/// Returns true when the line immediately preceding the given index contains a
/// SAFETY comment. Rust convention requires that every unsafe block be
/// preceded by a comment explaining why the operation is sound.
fn has_safety_comment(lines: &[&str], unsafe_index: usize) -> bool {
    let mut cursor = unsafe_index;
    while cursor > 0 {
        cursor -= 1;
        let previous = lines[cursor].trim();
        if previous.is_empty() {
            continue;
        }
        if previous.starts_with("//") {
            return previous.to_ascii_uppercase().contains("SAFETY");
        }
        return false;
    }
    false
}

/// Performs a best effort check for assignments that look like hardcoded
/// secrets. The detector looks for common key names followed by a quoted
/// string literal that is long enough to be a real credential.
fn looks_like_secret_assignment(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    let candidates = [
        "api_key",
        "apikey",
        "secret",
        "password",
        "passwd",
        "token",
        "private_key",
        "access_key",
    ];
    let matched = candidates.iter().any(|keyword| lower.contains(keyword));
    if !matched {
        return false;
    }
    let quoted = extract_quoted_value(line);
    match quoted {
        Some(value) => value.len() >= 16 && !value.chars().all(|c| c == '*'),
        None => false,
    }
}

fn extract_quoted_value(line: &str) -> Option<String> {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let quote = bytes[i];
        if quote == b'"' || quote == b'\'' {
            let start = i + 1;
            let mut end = start;
            while end < bytes.len() && bytes[end] != quote {
                if bytes[end] == b'\\' {
                    end += 1;
                }
                end += 1;
            }
            if end < bytes.len() {
                return Some(line[start..end].to_string());
            }
        }
        i += 1;
    }
    None
}

/// Filters out tokens that are too generic to be useful as code graph seeds.
fn is_stop_word(token: &str) -> bool {
    matches!(
        token,
        "let"
            | "mut"
            | "pub"
            | "use"
            | "mod"
            | "fn"
            | "struct"
            | "enum"
            | "impl"
            | "trait"
            | "type"
            | "self"
            | "super"
            | "crate"
            | "true"
            | "false"
            | "None"
            | "Some"
            | "Ok"
            | "Err"
            | "return"
            | "break"
            | "continue"
            | "match"
            | "loop"
            | "while"
            | "for"
            | "async"
            | "await"
            | "move"
            | "ref"
            | "where"
            | "const"
            | "static"
            | "extern"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use irvin_core::lsp_types::{LspDiagnostic, SymbolImpact};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tempfile::tempdir;

    #[derive(Debug, Default)]
    struct MockLspProvider {
        impact_responses: Vec<SymbolImpact>,
        diagnostics_responses: Vec<Vec<LspDiagnostic>>,
        available: bool,
        impact_calls: AtomicUsize,
        diagnostics_calls: AtomicUsize,
    }

    impl MockLspProvider {
        fn new() -> Self {
            Self::default()
        }

        fn with_impact(mut self, impact: SymbolImpact) -> Self {
            self.impact_responses.push(impact);
            self
        }

        fn with_diagnostics(mut self, diags: Vec<LspDiagnostic>) -> Self {
            self.diagnostics_responses.push(diags);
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
            self.available
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    fn default_engine(
        lsp: Arc<dyn LspDataProvider>,
        workspace: PathBuf,
    ) -> RiskEngine {
        RiskEngine::new(
            RiskConfig::default(),
            lsp,
            Arc::new(CodeGraph::default()),
            None,
            workspace,
        )
    }

    fn engine_with_config(
        lsp: Arc<dyn LspDataProvider>,
        config: RiskConfig,
        workspace: PathBuf,
    ) -> RiskEngine {
        RiskEngine::new(
            config,
            lsp,
            Arc::new(CodeGraph::default()),
            None,
            workspace,
        )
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

    #[test]
    fn new_stores_configuration_and_workspace_path() {
        let dir = tempdir().unwrap();
        let config = RiskConfig {
            require_justification_above: 42,
            ..RiskConfig::default()
        };
        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let engine = RiskEngine::new(
            config,
            lsp,
            Arc::new(CodeGraph::default()),
            None,
            dir.path().to_path_buf(),
        );

        assert_eq!(engine.config().require_justification_above, 42);
        assert_eq!(engine.workspace_path, dir.path());
        assert!(engine.git_repo.is_none());
    }

    #[test]
    fn debug_format_omits_trait_objects() {
        let dir = tempdir().unwrap();
        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let engine = default_engine(lsp, dir.path().to_path_buf());
        let rendered = format!("{:?}", engine);
        assert!(rendered.contains("RiskEngine"));
        assert!(rendered.contains("<dyn LspDataProvider>"));
        assert!(rendered.contains("<CodeGraph>"));
    }

    #[test]
    fn from_contract_config_maps_all_approval_modes() {
        let dir = tempdir().unwrap();
        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let graph = Arc::new(CodeGraph::default());

        for (contract, expected) in [
            (
                irvin_contracts::ApprovalMode::Auto,
                super::super::types::ApprovalMode::Auto,
            ),
            (
                irvin_contracts::ApprovalMode::Smart,
                super::super::types::ApprovalMode::Smart,
            ),
            (
                irvin_contracts::ApprovalMode::Strict,
                super::super::types::ApprovalMode::Strict,
            ),
        ] {
            let contract_config = irvin_contracts::RiskConfig {
                approval_mode: contract,
                thresholds: irvin_contracts::RiskThresholds {
                    low_max: 10,
                    medium_max: 40,
                    high_max: 80,
                },
                protected_branches: vec!["release".into()],
                require_justification_above: 55,
                log_all_assessments: false,
            };
            let engine = RiskEngine::from_contract_config(
                &contract_config,
                Arc::clone(&lsp),
                Arc::clone(&graph),
                dir.path(),
            )
            .unwrap();
            assert_eq!(engine.config.approval_mode, expected);
            assert_eq!(engine.config.thresholds.low_max, 10);
            assert_eq!(engine.config.thresholds.medium_max, 40);
            assert_eq!(engine.config.thresholds.high_max, 80);
            assert_eq!(engine.config.protected_branches, vec!["release".to_string()]);
            assert_eq!(engine.config.require_justification_above, 55);
            assert!(!engine.config.log_all_assessments);
        }
    }

    #[test]
    fn from_contract_config_opens_git_repo_when_present() {
        let dir = tempdir().unwrap();
        git2::Repository::init(dir.path()).unwrap();
        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let graph = Arc::new(CodeGraph::default());
        let contract = irvin_contracts::RiskConfig::default();
        let engine =
            RiskEngine::from_contract_config(&contract, lsp, graph, dir.path()).unwrap();
        assert!(engine.git_repo.is_some());
    }

    #[test]
    fn from_contract_config_succeeds_without_git_repo() {
        let dir = tempdir().unwrap();
        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let graph = Arc::new(CodeGraph::default());
        let contract = irvin_contracts::RiskConfig::default();
        let engine =
            RiskEngine::from_contract_config(&contract, lsp, graph, dir.path()).unwrap();
        assert!(engine.git_repo.is_none());
    }

    #[test]
    fn risk_score_is_clamped_at_one_hundred() {
        assert_eq!(RiskScore::new(0).value(), 0);
        assert_eq!(RiskScore::new(50).value(), 50);
        assert_eq!(RiskScore::new(100).value(), 100);
        assert_eq!(RiskScore::new(1_000).value(), 100);
    }

    #[test]
    fn risk_tier_mapping_follows_documented_thresholds() {
        assert_eq!(RiskTier::from_score(0), RiskTier::Low);
        assert_eq!(RiskTier::from_score(30), RiskTier::Low);
        assert_eq!(RiskTier::from_score(31), RiskTier::Medium);
        assert_eq!(RiskTier::from_score(70), RiskTier::Medium);
        assert_eq!(RiskTier::from_score(71), RiskTier::High);
        assert_eq!(RiskTier::from_score(90), RiskTier::High);
        assert_eq!(RiskTier::from_score(91), RiskTier::Critical);
    }

    #[test]
    fn approval_required_respects_mode_and_tier() {
        use super::super::types::ApprovalMode;

        assert!(!RiskTier::Low.requires_approval(ApprovalMode::Auto));
        assert!(!RiskTier::High.requires_approval(ApprovalMode::Auto));
        assert!(RiskTier::Critical.requires_approval(ApprovalMode::Auto));

        assert!(!RiskTier::Low.requires_approval(ApprovalMode::Smart));
        assert!(RiskTier::Medium.requires_approval(ApprovalMode::Smart));
        assert!(RiskTier::Critical.requires_approval(ApprovalMode::Smart));

        assert!(RiskTier::Low.requires_approval(ApprovalMode::Strict));
        assert!(RiskTier::Critical.requires_approval(ApprovalMode::Strict));
    }

    #[tokio::test]
    async fn evaluate_returns_baseline_assessment_for_empty_file() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("empty.rs");
        std::fs::write(&file, "").unwrap();

        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let assessment = engine.evaluate(&file, "", vec![]).await.unwrap();
        assert_eq!(assessment.score.value(), 0);
        assert_eq!(assessment.tier, RiskTier::Low);
        assert!(assessment.signals.is_empty());
        assert_eq!(assessment.blast_radius, 0);
        assert!(!assessment.protected_branch);
        assert!(!assessment.latent_debt);
        assert!(!assessment.approval_required);
        assert!(!assessment.justification_required);
    }

    #[tokio::test]
    async fn evaluate_flags_latent_debt_when_lsp_reports_errors() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("dirty.rs");
        std::fs::write(&file, "fn ok() {}
").unwrap();

        let lsp: Arc<dyn LspDataProvider> = Arc::new(
            MockLspProvider::new()
                .with_diagnostics(vec![error_diagnostic(1, "unused import")]),
        );
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let assessment = engine.evaluate(&file, "fn ok() {}", vec![1]).await.unwrap();

        assert!(assessment.latent_debt);
        assert!(assessment
            .signals
            .iter()
            .any(|s| s.name == "latent_debt" && s.score == 20));
    }

    #[tokio::test]
    async fn evaluate_adds_symbol_impact_signal_on_critical() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("api.rs");
        std::fs::write(&file, "pub fn exposed() {}").unwrap();

        let lsp: Arc<dyn LspDataProvider> =
            Arc::new(MockLspProvider::new().with_impact(SymbolImpact::Critical));
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let assessment = engine
            .evaluate(&file, "pub fn exposed() {}", vec![1])
            .await
            .unwrap();

        let impact_signal = assessment
            .signals
            .iter()
            .find(|s| s.name == "symbol_impact_critical");
        assert!(impact_signal.is_some());
        assert_eq!(impact_signal.unwrap().score, 30);
    }

    #[tokio::test]
    async fn evaluate_skips_impact_when_medium() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("private.rs");
        std::fs::write(&file, "fn helper() {}").unwrap();

        let lsp: Arc<dyn LspDataProvider> =
            Arc::new(MockLspProvider::new().with_impact(SymbolImpact::Medium));
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let assessment = engine
            .evaluate(&file, "fn helper() {}", vec![1])
            .await
            .unwrap();

        assert!(!assessment
            .signals
            .iter()
            .any(|s| s.name.starts_with("symbol_impact")));
    }

    #[tokio::test]
    async fn evaluate_detects_protected_branch_via_git_repo() {
        let dir = tempdir().unwrap();
        let repo = git2::Repository::init(dir.path()).unwrap();
        {
            let sig = repo.signature().unwrap_or_else(|_| {
                git2::Signature::now("test", "test@example.com").unwrap()
            });
            let tree_id = {
                let mut index = repo.index().unwrap();
                let path = dir.path().join("README.md");
                std::fs::write(&path, "hi").unwrap();
                index
                    .add_path(Path::new("README.md"))
                    .unwrap();
                index.write().unwrap();
                index.write_tree().unwrap()
            };
            let tree = repo.find_tree(tree_id).unwrap();
            repo.commit(Some("HEAD"), &sig, &sig, "init", &tree, &[])
                .unwrap();
        }
        let git_repo = GitRepo::open(dir.path()).ok();

        let file = dir.path().join("src.rs");
        std::fs::write(&file, "// change").unwrap();

        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let config = RiskConfig {
            protected_branches: vec!["master".into(), "main".into()],
            ..RiskConfig::default()
        };
        let engine = RiskEngine::new(
            config,
            lsp,
            Arc::new(CodeGraph::default()),
            git_repo,
            dir.path().to_path_buf(),
        );

        let assessment = engine.evaluate(&file, "// change", vec![1]).await.unwrap();

        let head = repo.head().unwrap();
        let branch_name = head.shorthand().unwrap_or("");
        let expected = branch_name == "master" || branch_name == "main";
        assert_eq!(assessment.protected_branch, expected);
        if expected {
            assert!(assessment
                .signals
                .iter()
                .any(|s| s.name == "protected_branch"));
        }
    }

    #[tokio::test]
    async fn evaluate_without_git_repo_never_sets_protected_branch() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("x.rs");
        std::fs::write(&file, "x").unwrap();

        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let assessment = engine.evaluate(&file, "x", vec![1]).await.unwrap();
        assert!(!assessment.protected_branch);
    }

    #[tokio::test]
    async fn evaluate_sets_justification_when_above_threshold() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("risky.rs");
        let content = "fn bad() {
    let x = something().unwrap();
    let y = other().unwrap();
    let z = panic!(\"x\");
}
";
        std::fs::write(&file, content).unwrap();

        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let config = RiskConfig {
            require_justification_above: 5,
            ..RiskConfig::default()
        };
        let engine = engine_with_config(lsp, config, dir.path().to_path_buf());

        let assessment = engine
            .evaluate(&file, content, vec![2, 3, 4])
            .await
            .unwrap();

        assert!(assessment.score.value() >= 5);
        assert!(assessment.justification_required);
    }

    #[tokio::test]
    async fn evaluate_approval_required_in_smart_mode_for_non_low_tier() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("x.rs");
        let content = "fn risky() { something().unwrap(); }";
        std::fs::write(&file, content).unwrap();

        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let config = RiskConfig {
            approval_mode: super::super::types::ApprovalMode::Smart,
            ..RiskConfig::default()
        };
        let engine = engine_with_config(lsp, config, dir.path().to_path_buf());

        let assessment = engine.evaluate(&file, content, vec![1]).await.unwrap();

        if assessment.tier == RiskTier::Low {
            assert!(!assessment.approval_required);
        } else {
            assert!(assessment.approval_required);
        }
    }

    #[tokio::test]
    async fn evaluate_strict_mode_always_requires_approval_when_score_positive() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("x.rs");
        let content = "fn x() { a().unwrap(); }";
        std::fs::write(&file, content).unwrap();

        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let config = RiskConfig {
            approval_mode: super::super::types::ApprovalMode::Strict,
            ..RiskConfig::default()
        };
        let engine = engine_with_config(lsp, config, dir.path().to_path_buf());

        let assessment = engine.evaluate(&file, content, vec![1]).await.unwrap();
        assert!(assessment.approval_required);
    }

    #[tokio::test]
    async fn analyze_content_flags_unsafe_without_safety_comment() {
        let dir = tempdir().unwrap();
        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let content = "fn do_it() {
    unsafe { *ptr = 1; }
    unsafe { *ptr = 2; }
}
";
        let signals = engine.analyze_content(content, &[2, 3]);
        let unsafe_signal = signals.iter().find(|s| s.name == "unsafe_without_safety");
        assert!(unsafe_signal.is_some());
        assert_eq!(unsafe_signal.unwrap().magnitude, Some(2));
        assert_eq!(unsafe_signal.unwrap().score, 30);
    }

    #[tokio::test]
    async fn analyze_content_ignores_unsafe_with_safety_comment() {
        let dir = tempdir().unwrap();
        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let content = "fn do_it() {
    // SAFETY: ptr is valid here
    unsafe { *ptr = 1; }
}
";
        let signals = engine.analyze_content(content, &[3]);
        assert!(!signals.iter().any(|s| s.name == "unsafe_without_safety"));
    }

    #[tokio::test]
    async fn analyze_content_counts_panic_family_calls() {
        let dir = tempdir().unwrap();
        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let content = "fn bad() {
    let a = x.unwrap();
    let b = y.expect(\"z\");
    panic!(\"no\");
}
";
        let signals = engine.analyze_content(content, &[2, 3, 4]);
        let panic_signal = signals.iter().find(|s| s.name == "panic_prone_call");
        assert!(panic_signal.is_some());
        assert_eq!(panic_signal.unwrap().magnitude, Some(3));
        assert_eq!(panic_signal.unwrap().score, 12);
    }

    #[tokio::test]
    async fn analyze_content_detects_todo_and_unimplemented() {
        let dir = tempdir().unwrap();
        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let content = "fn stub() {
    todo!();
    unimplemented!();
}
";
        let signals = engine.analyze_content(content, &[2, 3]);
        let todo_signal = signals.iter().find(|s| s.name == "unfinished_code");
        assert!(todo_signal.is_some());
        assert_eq!(todo_signal.unwrap().magnitude, Some(2));
        assert_eq!(todo_signal.unwrap().score, 16);
    }

    #[tokio::test]
    async fn analyze_content_flags_potential_secret_assignments() {
        let dir = tempdir().unwrap();
        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let content = "const API_KEY: &str = \"ak_live_1234567890abcdef\";
let password = \"supersecretpassword1\";
";
        let signals = engine.analyze_content(content, &[1, 2]);
        let secret_signal = signals.iter().find(|s| s.name == "potential_secret");
        assert!(secret_signal.is_some());
        assert_eq!(secret_signal.unwrap().score, 25);
        assert_eq!(secret_signal.unwrap().magnitude, Some(2));
    }

    #[tokio::test]
    async fn analyze_content_ignores_secret_looking_line_inside_comment() {
        let dir = tempdir().unwrap();
        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let content = "// api_key = \"example_value_placeholder1\"
";
        let signals = engine.analyze_content(content, &[1]);
        assert!(signals.is_empty());
    }

    #[tokio::test]
    async fn analyze_content_ignores_short_or_masked_secrets() {
        let dir = tempdir().unwrap();
        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let content = "let token = \"short\";
let api_key = \"****************\";
";
        let signals = engine.analyze_content(content, &[1, 2]);
        assert!(!signals.iter().any(|s| s.name == "potential_secret"));
    }

    #[tokio::test]
    async fn analyze_content_ignores_lines_outside_modified_range() {
        let dir = tempdir().unwrap();
        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let content = "fn safe() {}
fn risky() { x().unwrap(); }
";
        let signals = engine.analyze_content(content, &[1]);
        assert!(signals.is_empty());
    }

    #[test]
    fn build_graph_seeds_combines_paths_and_identifiers() {
        let dir = tempdir().unwrap();
        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let file = dir.path().join("src/lib.rs");
        let content = "pub fn compute_total(items: &[Item]) -> u64 { items.len() as u64 }
";
        let seeds = engine.build_graph_seeds(&file, content, &[1]);

        let path_seed = format!("{}:1", file.display());
        assert!(seeds.contains(&path_seed));
        assert!(seeds.contains(&"compute_total".to_string()));
        assert!(seeds.contains(&"items".to_string()));
        assert!(seeds.contains(&"Item".to_string()));
    }

    #[test]
    fn build_graph_seeds_filters_stop_words_and_short_tokens() {
        let dir = tempdir().unwrap();
        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let file = dir.path().join("a.rs");
        let content = "pub fn run() -> bool { let x = true; x }
";
        let seeds = engine.build_graph_seeds(&file, content, &[1]);

        assert!(!seeds.contains(&"let".to_string()));
        assert!(!secrets_contains_token(&seeds, "fn"));
        assert!(!seeds.contains(&"true".to_string()));
        assert!(!seeds.iter().any(|s| s == "x"));
        assert!(seeds.contains(&"run".to_string()));
        assert!(seeds.contains(&"bool".to_string()));
    }

    #[test]
    fn build_graph_seeds_drops_pure_numeric_tokens() {
        let dir = tempdir().unwrap();
        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let file = dir.path().join("n.rs");
        let content = "const LIMIT: u32 = 42;
";
        let seeds = engine.build_graph_seeds(&file, content, &[1]);

        assert!(!seeds.contains(&"42".to_string()));
        assert!(seeds.contains(&"LIMIT".to_string()));
    }

    #[test]
    fn build_graph_seeds_deduplicates_output() {
        let dir = tempdir().unwrap();
        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let file = dir.path().join("dup.rs");
        let content = "fn foo() { foo(); foo(); }
";
        let seeds = engine.build_graph_seeds(&file, content, &[1]);
        let foo_count = seeds.iter().filter(|s| *s == "foo").count();
        assert_eq!(foo_count, 1);
    }

    #[test]
    fn build_graph_seeds_handles_modified_line_out_of_range() {
        let dir = tempdir().unwrap();
        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let file = dir.path().join("short.rs");
        let content = "fn only_one() {}";

        // When the modified line is out of range, only the legacy path:line seed
        // is included. No identifiers are extracted because line 99 doesn't exist
        // in the content.
        let seeds = engine.build_graph_seeds(&file, content, &[99]);

        let path_seed = format!("{}:99", file.display());
        assert!(seeds.contains(&path_seed));

        // "only_one" is NOT extracted because we only analyze modified lines,
        // and line 99 doesn't exist in this 1-line file
        assert!(!seeds.contains(&"only_one".to_string()));
    }

    #[test]
    fn has_safety_comment_detects_safety_prefix() {
        let lines = vec![
            "// SAFETY: the pointer comes from a valid allocation",
            "unsafe { *ptr = 1; }",
        ];
        assert!(has_safety_comment(&lines, 1));
    }

    #[test]
    fn has_safety_comment_accepts_lowercase_safety() {
        let lines = vec!["// safety: this is fine", "unsafe { call(); }"];
        assert!(has_safety_comment(&lines, 1));
    }

    #[test]
    fn has_safety_comment_rejects_unrelated_comment() {
        let lines = vec!["// this does something", "unsafe { call(); }"];
        assert!(!has_safety_comment(&lines, 1));
    }

    #[test]
    fn has_safety_comment_skips_blank_lines() {
        let lines = vec![
            "// SAFETY: documented",
            "",
            "    ",
            "unsafe { call(); }",
        ];
        assert!(has_safety_comment(&lines, 3));
    }

    #[test]
    fn has_safety_comment_stops_at_non_comment_line() {
        let lines = vec![
            "// SAFETY: documented",
            "let intermediate = 1;",
            "unsafe { call(); }",
        ];
        assert!(!has_safety_comment(&lines, 2));
    }

    #[test]
    fn has_safety_comment_returns_false_at_top_of_file() {
        let lines = vec!["unsafe { call(); }"];
        assert!(!has_safety_comment(&lines, 0));
    }

    #[test]
    fn looks_like_secret_assignment_accepts_real_credentials() {
        assert!(looks_like_secret_assignment(
            "let api_key = \"ak_live_abcdef_1234567890\";"
        ));
        assert!(looks_like_secret_assignment(
            "PASSWORD=\"this_is_a_real_password_123\""
        ));
        assert!(looks_like_secret_assignment(
            "private_key = 'BEGIN_RSA_PRIVATE_KEY_DATA'"
        ));
    }

    #[test]
    fn looks_like_secret_assignment_rejects_short_or_empty_values() {
        assert!(!looks_like_secret_assignment("let token = \"abc\";"));
        assert!(!looks_like_secret_assignment("api_key = \"\";"));
        assert!(!looks_like_secret_assignment("let password;"));
    }

    #[test]
    fn looks_like_secret_assignment_rejects_masked_values() {
        assert!(!looks_like_secret_assignment(
            "api_key = \"********************\""
        ));
    }

    #[test]
    fn looks_like_secret_assignment_rejects_unrelated_lines() {
        assert!(!looks_like_secret_assignment("let count = 42;"));
        assert!(!looks_like_secret_assignment("println!(\"hello\");"));
    }

    #[test]
    fn extract_quoted_value_handles_double_quotes() {
        assert_eq!(
            extract_quoted_value("let x = \"hello world\";"),
            Some("hello world".into())
        );
    }

    #[test]
    fn extract_quoted_value_handles_single_quotes() {
        assert_eq!(
            extract_quoted_value("let x = 'single';"),
            Some("single".into())
        );
    }

    #[test]
    fn extract_quoted_value_handles_escaped_quotes() {
        assert_eq!(
            extract_quoted_value(r#"let x = "has \" escape";"#),
            Some("has \\\" escape".into())
        );
    }

    #[test]
    fn extract_quoted_value_returns_none_without_quotes() {
        assert_eq!(extract_quoted_value("no quotes here"), None);
    }

    #[test]
    fn extract_quoted_value_returns_none_when_unclosed() {
        assert_eq!(extract_quoted_value("let x = \"unclosed;"), None);
    }

    #[test]
    fn is_stop_word_recognizes_common_rust_keywords() {
        for word in [
            "let", "mut", "pub", "use", "mod", "fn", "struct", "enum", "impl", "trait",
            "self", "true", "false", "None", "Some", "Ok", "Err", "return", "async",
            "await", "match", "loop", "while", "for", "const", "static", "extern",
        ] {
            assert!(is_stop_word(word), "expected '{}' to be a stop word", word);
        }
    }

    #[test]
    fn is_stop_word_rejects_user_identifiers() {
        for word in [
            "calculate_total",
            "UserProfile",
            "handleRequest",
            "main",
            "run",
        ] {
            assert!(
                !is_stop_word(word),
                "expected '{}' NOT to be a stop word",
                word
            );
        }
    }

    #[tokio::test]
    async fn evaluate_combines_multiple_signals_into_composite_score() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("combo.rs");
        let content = "fn combo() {
    // this has everything
    let a = fetch().unwrap();
    unsafe { *ptr = 1; }
    todo!();
    let api_key = \"ak_live_abcdef_1234567890\";
}
";
        std::fs::write(&file, content).unwrap();

        let lsp: Arc<dyn LspDataProvider> = Arc::new(
            MockLspProvider::new()
                .with_diagnostics(vec![error_diagnostic(1, "unused")])
                .with_impact(SymbolImpact::High),
        );
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let assessment = engine
            .evaluate(&file, content, vec![3, 4, 5, 6])
            .await
            .unwrap();

        let names: Vec<&str> = assessment.signals.iter().map(|s| s.name.as_str()).collect();
        assert!(names.contains(&"latent_debt"));
        assert!(names.contains(&"symbol_impact_high"));
        assert!(names.contains(&"unsafe_without_safety"));
        assert!(names.contains(&"panic_prone_call"));
        assert!(names.contains(&"unfinished_code"));
        assert!(names.contains(&"potential_secret"));

        assert!(assessment.score.value() > 0);
        assert!(assessment.score.value() <= 100);
    }

    #[tokio::test]
    async fn evaluate_blast_radius_sums_magnitudes_of_blast_signals() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("blast.rs");
        std::fs::write(&file, "fn ok() {}").unwrap();

        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let assessment = engine.evaluate(&file, "fn ok() {}", vec![1]).await.unwrap();

        let expected: usize = assessment
            .signals
            .iter()
            .filter(|s| s.name.starts_with("blast_radius"))
            .filter_map(|s| s.magnitude)
            .sum();
        assert_eq!(assessment.blast_radius, expected);
    }

    #[tokio::test]
    async fn evaluate_tier_follows_composite_score() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("tier.rs");
        let content = "fn x() { let a = y().unwrap(); }";
        std::fs::write(&file, content).unwrap();

        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let assessment = engine
            .evaluate(&file, content, vec![1])
            .await
            .unwrap();

        let expected_tier = RiskTier::from_score(assessment.score.value());
        assert_eq!(assessment.tier, expected_tier);
    }

    #[tokio::test]
    async fn evaluate_guardian_violations_is_always_empty() {
        let dir = tempdir().unwrap();
        let file = dir.path().join("g.rs");
        std::fs::write(&file, "fn g() {}").unwrap();

        let lsp: Arc<dyn LspDataProvider> = Arc::new(MockLspProvider::new());
        let engine = default_engine(lsp, dir.path().to_path_buf());

        let assessment = engine.evaluate(&file, "fn g() {}", vec![1]).await.unwrap();
        assert!(assessment.guardian_violations.is_empty());
    }

    fn secrets_contains_token(seeds: &[String], token: &str) -> bool {
        seeds.iter().any(|s| s == token)
    }
}
