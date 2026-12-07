//! Rule enforcement engine that evaluates code against compiled Guardian rules.
//!
//! The enforcer owns two collections of rules. The first collection comes
//! from the workspace YAML file and is compiled when the engine starts or
//! when the rule file changes. The second collection comes from the memory
//! indexer and reflects rules that were learned during earlier sessions.
//! Both collections are queried together whenever a file or a diff needs to
//! be evaluated.
//!
//! Evaluation happens in two distinct modes. Content evaluation receives
//! the full text of a file and dispatches to `CompiledRule::check_content`,
//! which can run regex matchers, structural matchers and file level
//! counters. Diff evaluation receives a unified diff and dispatches to
//! `CompiledRule::check_diff`, which only runs regex matchers and diff
//! counters because a diff does not contain enough information to
//! reconstruct the file for structural analysis. The two modes are kept
//! separate so a diff cannot accidentally be treated as content, which
//! would scan the unified diff headers as if they were source lines.
//!
//! Rule loading from memory is idempotent. Each call to `load_rules`
//! clears both the YAML rule set and the learned rule set before
//! repopulating them, so repeated reloads never duplicate entries.
//!
//! File globs are matched against a workspace relative path. Callers
//! often pass absolute paths, either because they assembled them from
//! the workspace root or because they came from a Git status entry. The
//! `glob_target` helper rewrites those paths to their workspace relative
//! form before evaluating the glob, so a user can write `src/*.rs` in
//! their YAML and expect it to match files under `src` regardless of
//! how the caller built the path. Violations still report the original
//! path so error messages point at the real location.

//! Violation enrichment is optional. The enforcer is constructed without
//! a code graph through `RuleEnforcer::new`, and callers that have one
//! attach it with `RuleEnforcer::with_code_graph`. When a graph is
//! attached, each content violation whose line falls inside a parsed
//! symbol carries the number of dependents that symbol has plus a
//! qualitative impact tier. Without a graph the two fields stay `None`
//! and the evaluation behaves exactly as before.

use super::compiler::{CompiledRule, RuleMatcher, ViolationSeverity};
use irvin_core::{IrvinError, Result};
use irvin_graph::{parser::UniversalCodeParser, CodeGraph};
use irvin_memory::MemoryIndexer;
use parking_lot::RwLock;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing::{debug, info, warn};

/// A single violation found during enforcement.
///
/// The fields mirror the ones produced by the compiler so that callers do
/// not need to know which layer produced the violation. The `format`
/// helper renders the violation as a single human readable block that the
/// interceptors and the CLI can print directly.
#[derive(Debug, Clone)]
pub struct Violation {
    /// Identifier of the rule that produced this violation.
    pub rule_id: String,
    /// Severity carried over from the compiled rule.
    pub severity: ViolationSeverity,
    /// Human readable explanation of what was detected.
    pub message: String,
    /// Path of the file where the violation was found. The caller's
    /// original path is preserved here even when glob matching used a
    /// workspace relative form.
    pub file_path: String,
    /// One based line number where the violation was found.
    pub line: usize,
    /// Optional fix suggestion copied from the compiled rule.
    pub suggested_fix: Option<String>,
    /// Number of symbols that depend on the one this violation fired on.
    ///
    /// Populated only when the enforcer was built with a code graph and the
    /// violating line falls inside a known symbol. A value of zero means the
    /// symbol exists in the graph but nothing depends on it yet. `None` means
    /// the graph was not attached or the symbol could not be resolved.
    pub blast_radius: Option<usize>,
    /// Qualitative tier derived from `blast_radius`.
    ///
    /// One of `low`, `medium`, `high` or `critical`. Clients that only care
    /// about the severity of the impact can read this without deciding their
    /// own thresholds. Populated together with `blast_radius`.
    pub impact_tier: Option<String>,
}

impl Violation {
    /// Renders the violation as a two line block suitable for terminal output.
    ///
    /// When graph enrichment is present the block gains an extra line with
    /// the dependent count and its impact tier.
    pub fn format(&self) -> String {
        let mut out = format!(
            "{}:{} - {} [{}]",
            self.file_path, self.line, self.message, self.severity
        );
        if let Some(radius) = self.blast_radius {
            if let Some(ref tier) = self.impact_tier {
                out.push_str(&format!(
                    "\n  Blast radius: {} dependents ({})",
                    radius, tier
                ));
            }
        }
        out.push_str(&format!(
            "\n  Suggestion: {}",
            self.suggested_fix
                .as_deref()
                .unwrap_or("No suggestion available")
        ));
        out
    }
}

impl From<super::compiler::Violation> for Violation {
    fn from(v: super::compiler::Violation) -> Self {
        Self {
            rule_id: v.rule_id,
            severity: v.severity,
            message: v.message,
            file_path: v.file_path,
            line: v.line,
            suggested_fix: v.suggested_fix,
            blast_radius: None,
            impact_tier: None,
        }
    }
}

/// Evaluates files and diffs against the active set of Guardian rules.
///
/// The enforcer is created once per engine and shared across subsystems
/// through an `Arc`. It holds the shared memory indexer used to fetch
/// learned rules, the shared parser used by structural matchers during
/// content evaluation, and optionally a code graph used to enrich
/// violations with the blast radius of the offending symbol. The
/// workspace path determines where the YAML rule file is read from and is
/// also the base against which absolute file paths are rewritten before
/// glob matching.
#[derive(Debug)]
pub struct RuleEnforcer {
    memory_indexer: Arc<MemoryIndexer>,
    code_graph: Option<Arc<CodeGraph>>,
    parser: Arc<UniversalCodeParser>,
    workspace_path: PathBuf,
    yaml_rules: RwLock<Vec<CompiledRule>>,
    learned_rules: RwLock<Vec<CompiledRule>>,
}

impl RuleEnforcer {
    /// Build an enforcer without a code graph.
    ///
    /// The enforcer works fully without a graph. The graph is attached with
    /// [`RuleEnforcer::with_code_graph`] when the caller wants violations
    /// enriched with the blast radius of the offending symbol.
    pub fn new(
        memory_indexer: Arc<MemoryIndexer>,
        parser: Arc<UniversalCodeParser>,
        workspace_path: PathBuf,
    ) -> Self {
        Self {
            memory_indexer,
            code_graph: None,
            parser,
            workspace_path,
            yaml_rules: RwLock::new(Vec::new()),
            learned_rules: RwLock::new(Vec::new()),
        }
    }

    /// Attach a code graph.
    ///
    /// When attached, every violation whose target line falls inside a known
    /// symbol carries the number of dependents that symbol has, plus a
    /// qualitative impact tier. The graph is queried in-memory, so the cost
    /// per violation is a single hash lookup on the node id.
    #[must_use]
    pub fn with_code_graph(mut self, graph: Arc<CodeGraph>) -> Self {
        self.code_graph = Some(graph);
        self
    }

    /// Evaluates a single file's content against the active rule set.
    ///
    /// This is a convenience wrapper over `evaluate_code` that converts
    /// the path to a `PathBuf` and swallows any error by returning an
    /// empty violation list. It exists for callers that do not want to
    /// handle the error path explicitly, such as the asynchronous rule
    /// reload pipeline.
    pub async fn check_file(
        &self,
        file_path: &Path,
        content: &str,
    ) -> Vec<Violation> {
        self.evaluate_code(&file_path.to_path_buf(), content)
            .await
            .unwrap_or_default()
    }

    /// Loads and compiles every active rule.
    ///
    /// Rules come from two sources. The workspace YAML file is read if it
    /// exists, otherwise the embedded defaults are parsed instead, which
    /// guarantees that a fresh workspace still has the standard safety
    /// net in place. After the YAML set is compiled and installed, the
    /// learned rules are repopulated from the memory indexer. Both
    /// collections are cleared at the start of the call so that a reload
    /// reflects the current state of the world and never duplicates
    /// entries.
    ///
    /// Returns the total number of rules that are now active.
    pub async fn load_rules(&self) -> Result<usize> {
        let rules_path =
            super::rules_file::GuardianRuleFile::default_path(&self.workspace_path);

        let rule_file = if rules_path.exists() {
            match super::rules_file::GuardianRuleFile::load(&rules_path) {
                Ok(f) => f,
                Err(e) => {
                    warn!(
                        path = %rules_path.display(),
                        error = %e,
                        "failed to load workspace rules, falling back to embedded defaults"
                    );
                    Self::embedded_defaults()?
                }
            }
        } else {
            debug!(
                path = %rules_path.display(),
                "no workspace rule file present, using embedded defaults"
            );
            Self::embedded_defaults()?
        };

        let mut compiled_yaml: Vec<CompiledRule> = Vec::with_capacity(rule_file.rules.len());
        for entry in &rule_file.rules {
            if !entry.enabled {
                continue;
            }
            let severity = Self::parse_severity(&entry.severity);
            if let Some(rule) = Self::compile_entry(entry, severity) {
                compiled_yaml.push(rule);
            }
        }

        let yaml_count = compiled_yaml.len();
        *self.yaml_rules.write() = compiled_yaml;

        self.learned_rules.write().clear();
        let learned_count = self.load_memory_rules();

        let total = yaml_count + learned_count;
        info!(
            yaml = yaml_count,
            learned = learned_count,
            path = %rules_path.display(),
            "guardian rules loaded"
        );
        Ok(total)
    }

    fn parse_severity(raw: &str) -> ViolationSeverity {
        match raw {
            "error" => ViolationSeverity::Error,
            "warning" => ViolationSeverity::Warning,
            _ => ViolationSeverity::Info,
        }
    }

    fn compile_entry(
        entry: &super::rules_file::GuardianRuleEntry,
        severity: ViolationSeverity,
    ) -> Option<CompiledRule> {
        use super::rules_file::{AstConstraintEntry, GuardianRulePattern};

        let matcher = match &entry.pattern {
            GuardianRulePattern::Regex { pattern } => {
                match regex::Regex::new(pattern) {
                    Ok(re) => RuleMatcher::Regex(re),
                    Err(e) => {
                        warn!(
                            rule_id = %entry.id,
                            pattern = %pattern,
                            error = %e,
                            "invalid regex pattern, rule skipped"
                        );
                        return None;
                    }
                }
            }
            GuardianRulePattern::Ast { constraint, .. } => {
                let c = constraint.as_ref()?;
                match c {
                    AstConstraintEntry::MaxLines { max } => {
                        RuleMatcher::FunctionLineLimit { max: *max }
                    }
                    AstConstraintEntry::MaxMethods { max } => {
                        RuleMatcher::ClassMethodLimit { max: *max }
                    }
                    AstConstraintEntry::MaxFileLines { max } => {
                        RuleMatcher::FileLineLimit { max: *max }
                    }
                }
            }
        };

        Some(CompiledRule {
            id: entry.id.clone(),
            description: entry.description.clone(),
            severity,
            file_glob: entry.file_glob.clone(),
            suggested_fix: entry.suggested_fix.clone(),
            matcher,
        })
    }

    fn embedded_defaults() -> Result<super::rules_file::GuardianRuleFile> {
        let yaml = super::rules_file::default_rules_template();
        serde_yaml::from_str(&yaml)
            .map_err(|e| IrvinError::config(format!("Failed to parse embedded rules: {}", e)))
    }

    fn load_memory_rules(&self) -> usize {
        let memories = self.memory_indexer.get_all_active();
        let mut rules = self.learned_rules.write();
        let mut added = 0usize;
        for entry in &memories {
            let looks_like_rule = entry
                .tags
                .iter()
                .any(|t| t == "guardian_rule" || t.starts_with("pattern:"));
            if !looks_like_rule {
                continue;
            }
            let severity = match entry.priority {
                irvin_memory::MemoryPriority::Critical | irvin_memory::MemoryPriority::High => {
                    ViolationSeverity::Error
                }
                _ => ViolationSeverity::Warning,
            };
            let Ok(re) = regex::Regex::new(&entry.content) else {
                debug!(
                    entry_id = %entry.id,
                    "memory entry contains invalid regex, rule skipped"
                );
                continue;
            };
            let id_tail: String = entry.id.chars().take(8).collect();
            let description_tail: String = entry.content.chars().take(80).collect();
            rules.push(CompiledRule {
                id: format!("memory_{}", id_tail),
                description: format!("Learned: {}", description_tail),
                severity,
                file_glob: None,
                suggested_fix: None,
                matcher: RuleMatcher::Regex(re),
            });
            added += 1;
        }
        if added > 0 {
            debug!(count = added, "loaded learned guardian rules from memory");
        }
        added
    }

    /// Reloads every rule from its source.
    ///
    /// This is the entry point used by the background rule reloader and
    /// by the CLI when a user adds or edits rules interactively. The call
    /// is idempotent and safe to run repeatedly.
    pub async fn reload_rules(&self) -> Result<usize> {
        info!("reloading guardian rules");
        self.load_rules().await
    }

    /// Returns a snapshot of the currently active YAML rules.
    pub fn yaml_rules(&self) -> Vec<CompiledRule> {
        self.yaml_rules.read().clone()
    }

    /// Returns a snapshot of the currently active learned rules.
    pub fn learned_rules(&self) -> Vec<CompiledRule> {
        self.learned_rules.read().clone()
    }

    /// Returns the total number of rules across both sources.
    pub fn rule_count(&self) -> usize {
        self.yaml_rules.read().len() + self.learned_rules.read().len()
    }

    /// Rewrites an absolute path so that it is relative to the workspace
    /// when the file lives inside the workspace. Paths that are already
    /// relative, or that live outside the workspace, are returned
    /// unchanged.
    ///
    /// This lets users write globs such as `src/*.rs` in their YAML and
    /// expect them to match workspace relative paths, regardless of how
    /// the caller assembled the path. The original path is preserved in
    /// the violation message so that error reports still point at the
    /// real file on disk.
    fn glob_target(&self, file_path: &str) -> String {
        let path = Path::new(file_path);
        if path.is_absolute() {
            if let Ok(rel) = path.strip_prefix(&self.workspace_path) {
                return rel.to_string_lossy().into_owned();
            }
        }
        file_path.to_string()
    }

    /// Enrich a violation with graph-derived impact information.
    ///
    /// Looks up the symbol that contains the violation line by scanning the
    /// nodes the parser produced for the file. When the graph is attached and
    /// a matching symbol exists, records how many symbols depend on it and
    /// maps that count to a tier. A violation whose line falls outside any
    /// symbol, or one in a file the parser could not handle, leaves both
    /// fields as `None` and the violation is returned unchanged.
    fn enrich_with_graph(&self, violation: &mut Violation, parsed_nodes: &[irvin_core::CodeNode]) {
        let graph = match &self.code_graph {
            Some(g) => g,
            None => return,
        };

        let target = parsed_nodes.iter().find(|node| {
            node.entity_type != irvin_core::EntityType::File
                && node.line_start <= violation.line
                && violation.line <= node.line_end
        });

        let node = match target {
            Some(n) => n,
            None => return,
        };

        let dependents = graph.get_dependents(&node.id);
        let radius = dependents.len();
        violation.blast_radius = Some(radius);
        violation.impact_tier = Some(
            match radius {
                0..=2 => "low",
                3..=5 => "medium",
                6..=10 => "high",
                _ => "critical",
            }
            .to_string(),
        );
    }

    /// Evaluates a file's content against every rule that applies to it.
    ///
    /// The path is used both for selecting rules through their file globs
    /// and for reporting violations. Rule selection uses the workspace
    /// relative form when the input is absolute, so user supplied globs
    /// behave consistently. The violation message keeps the original
    /// path so the user sees a location they can act on.
    ///
    /// The parser is passed through to structural matchers so that
    /// functions and classes can be analysed on real syntax rather than
    /// on text heuristics.
    pub async fn evaluate_code(
        &self,
        file_path: &PathBuf,
        content: &str,
    ) -> Result<Vec<Violation>> {
        let display_path = file_path.display().to_string();
        let match_path = self.glob_target(&display_path);
        debug!(
            path = %display_path,
            match_path = %match_path,
            "evaluating content against guardian rules"
        );

        // Parse once for the whole evaluation so enrichment does not re-run
        // the tree-sitter parser for every rule.
        let parsed_nodes: Vec<irvin_core::CodeNode> = if self.code_graph.is_some() {
            match self.parser.parse(file_path, content) {
                Ok((nodes, _edges)) => nodes,
                Err(e) => {
                    debug!(
                        path = %display_path,
                        error = %e,
                        "parser failed during rule evaluation, blast radius will be omitted"
                    );
                    Vec::new()
                }
            }
        } else {
            Vec::new()
        };

        let yaml_snapshot = self.yaml_rules.read().clone();
        let learned_snapshot = self.learned_rules.read().clone();

        let mut violations = Vec::new();
        for rule in yaml_snapshot.iter().chain(learned_snapshot.iter()) {
            if !rule.applies_to_file(&match_path) {
                continue;
            }
            if let Some(v) = rule.check_content(&match_path, content, &self.parser) {
                let mut violation: Violation = v.into();
                violation.file_path = display_path.clone();
                self.enrich_with_graph(&mut violation, &parsed_nodes);
                violations.push(violation);
            }
        }

        if !violations.is_empty() {
            warn!(
                path = %display_path,
                count = violations.len(),
                "guardian found violations in file content"
            );
        }
        Ok(violations)
    }

    /// Evaluates a set of proposed diffs against the active rule set.
    ///
    /// Each entry is a pair of file path and unified diff text. Only the
    /// additions in the diff are scanned, so a violation is never reported
    /// because a forbidden pattern was removed. Structural matchers are
    /// skipped for diffs because a unified diff cannot be reconstructed
    /// into full file content without the original source. This is the
    /// entry point used by the swarm judge to obtain deterministic hints
    /// before scoring.
    pub async fn evaluate_diffs(
        &self,
        diffs: &[(String, String)],
    ) -> Result<Vec<Violation>> {
        let mut all = Vec::new();
        for (path, diff) in diffs {
            all.extend(self.evaluate_diff(path, diff));
        }
        Ok(all)
    }

    fn evaluate_diff(&self, file_path: &str, diff: &str) -> Vec<Violation> {
        let match_path = self.glob_target(file_path);
        let yaml_snapshot = self.yaml_rules.read().clone();
        let learned_snapshot = self.learned_rules.read().clone();

        let mut violations = Vec::new();
        for rule in yaml_snapshot.iter().chain(learned_snapshot.iter()) {
            if !rule.applies_to_file(&match_path) {
                continue;
            }
            if let Some(mut v) = rule.check_diff(&match_path, diff) {
                v.file_path = file_path.to_string();
                violations.push(v.into());
            }
        }

        if !violations.is_empty() {
            warn!(
                path = %file_path,
                count = violations.len(),
                "guardian found violations in diff"
            );
        }

        violations
    }

    /// Evaluates Guardian rules against content held in memory.
    ///
    /// Unlike `evaluate_multi_file`, this method never touches the disk.
    /// It is used by the pre apply path when the file does not exist yet
    /// or when the content is being staged in a buffer before the write
    /// pipeline commits it.
    pub async fn evaluate_content_map(
        &self,
        files: &[(PathBuf, String)],
    ) -> Result<Vec<Violation>> {
        debug!(
            file_count = files.len(),
            "evaluating in-memory content against guardian rules"
        );
        let mut all_violations = Vec::new();
        for (file_path, content) in files {
            let violations = self.evaluate_code(file_path, content).await?;
            all_violations.extend(violations);
        }
        Ok(all_violations)
    }

    /// Evaluates Guardian rules against files on disk.
    ///
    /// The file contents are read inside this call, which makes it
    /// suitable for the pre commit pipeline where the staged files have
    /// already been written by git. Use `evaluate_content_map` when the
    /// content is already in memory to avoid an extra read.
    pub async fn evaluate_multi_file(
        &self,
        file_paths: &[PathBuf],
    ) -> Result<Vec<Violation>> {
        debug!(
            file_count = file_paths.len(),
            "evaluating files on disk against guardian rules"
        );

        let mut all_violations = Vec::new();
        for file_path in file_paths {
            let content = tokio::fs::read_to_string(file_path)
                .await
                .map_err(|e| {
                    IrvinError::storage(format!(
                        "Failed to read file {}: {}",
                        file_path.display(),
                        e
                    ))
                })?;
            let violations = self.evaluate_code(file_path, &content).await?;
            all_violations.extend(violations);
        }

        Ok(all_violations)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_inference::SentenceEmbedder;
    use tempfile::TempDir;

    async fn make_enforcer(workspace: PathBuf) -> RuleEnforcer {
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let memory_indexer = Arc::new(
            MemoryIndexer::new_in_memory(embedder)
                .await
                .expect("in-memory memory indexer"),
        );
        let parser = Arc::new(UniversalCodeParser::new().expect("parser"));
        RuleEnforcer::new(memory_indexer, parser, workspace)
    }

    async fn write_rules(workspace: &std::path::Path, yaml: &str) {
        let dir = workspace.join(".irvin");
        tokio::fs::create_dir_all(&dir)
            .await
            .expect("create .irvin directory");
        tokio::fs::write(dir.join("guardian_rules.yaml"), yaml)
            .await
            .expect("write guardian rules");
    }

    async fn make_enforcer_with_rules(yaml: &str) -> (RuleEnforcer, TempDir) {
        let dir = TempDir::new().expect("tempdir");
        write_rules(dir.path(), yaml).await;
        let enforcer = make_enforcer(dir.path().to_path_buf()).await;
        enforcer.load_rules().await.expect("load rules");
        (enforcer, dir)
    }

    const NO_UNWRAP_RULE: &str = r#"
version: 1
rules:
  - id: no-unwrap
    description: "Avoid .unwrap() in production code"
    severity: error
    pattern:
      type: regex
      pattern: '\.unwrap\(\)'
"#;

    const NO_UNWRAP_RS_ONLY: &str = r#"
version: 1
rules:
  - id: no-unwrap-rs
    description: "Avoid .unwrap() in Rust files"
    severity: error
    pattern:
      type: regex
      pattern: '\.unwrap\(\)'
    file_glob: "*.rs"
"#;

    const NO_UNWRAP_IN_SRC: &str = r#"
version: 1
rules:
  - id: no-unwrap-in-src
    description: "Avoid .unwrap() under src/"
    severity: error
    pattern:
      type: regex
      pattern: '\.unwrap\(\)'
    file_glob: "src/*.rs"
"#;

    #[tokio::test]
    async fn new_enforcer_has_no_rules_until_loaded() {
        let dir = TempDir::new().unwrap();
        let enforcer = make_enforcer(dir.path().to_path_buf()).await;
        assert_eq!(enforcer.rule_count(), 0);
    }

    #[tokio::test]
    async fn load_rules_without_file_uses_embedded_defaults() {
        let dir = TempDir::new().unwrap();
        let enforcer = make_enforcer(dir.path().to_path_buf()).await;
        let count = enforcer.load_rules().await.expect("load rules");
        assert!(
            count > 0,
            "embedded defaults must contribute at least one rule"
        );
        assert_eq!(count, enforcer.rule_count());
    }

    #[tokio::test]
    async fn load_rules_is_idempotent_across_reloads() {
        let (enforcer, _dir) = make_enforcer_with_rules(NO_UNWRAP_RULE).await;
        let first = enforcer.rule_count();
        enforcer.reload_rules().await.expect("reload");
        enforcer.reload_rules().await.expect("reload");
        assert_eq!(
            enforcer.rule_count(),
            first,
            "reloads must not duplicate rules"
        );
    }

    #[tokio::test]
    async fn evaluate_code_reports_regex_violation() {
        let (enforcer, _dir) = make_enforcer_with_rules(NO_UNWRAP_RULE).await;
        let content = "fn main() {\n    let v = compute().unwrap();\n}\n";
        let violations = enforcer
            .evaluate_code(&PathBuf::from("src/main.rs"), content)
            .await
            .expect("evaluate");
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].rule_id, "no-unwrap");
        assert_eq!(violations[0].line, 2);
        assert_eq!(violations[0].severity, ViolationSeverity::Error);
    }

    #[tokio::test]
    async fn evaluate_code_reports_no_violation_when_content_is_clean() {
        let (enforcer, _dir) = make_enforcer_with_rules(NO_UNWRAP_RULE).await;
        let content = "fn main() {\n    let v = compute()?;\n    Ok(())\n}\n";
        let violations = enforcer
            .evaluate_code(&PathBuf::from("src/main.rs"), content)
            .await
            .expect("evaluate");
        assert!(violations.is_empty());
    }

    #[tokio::test]
    async fn file_glob_restricts_evaluation_to_matching_files() {
        let (enforcer, _dir) = make_enforcer_with_rules(NO_UNWRAP_RS_ONLY).await;
        let content = "value.unwrap()\n";

        let matching = enforcer
            .evaluate_code(&PathBuf::from("main.rs"), content)
            .await
            .expect("evaluate");
        assert_eq!(matching.len(), 1);

        let non_matching = enforcer
            .evaluate_code(&PathBuf::from("script.py"), content)
            .await
            .expect("evaluate");
        assert!(non_matching.is_empty());
    }

    #[tokio::test]
    async fn relative_user_glob_matches_absolute_evaluation_path() {
        let (enforcer, dir) = make_enforcer_with_rules(NO_UNWRAP_IN_SRC).await;

        let inside_src = dir.path().join("src").join("main.rs");
        let outside_src = dir.path().join("tests").join("helper.rs");

        let inside_violations = enforcer
            .evaluate_code(&inside_src, "value.unwrap()\n")
            .await
            .expect("evaluate");
        assert_eq!(
            inside_violations.len(),
            1,
            "glob 'src/*.rs' must match the absolute path under src/"
        );

        let outside_violations = enforcer
            .evaluate_code(&outside_src, "value.unwrap()\n")
            .await
            .expect("evaluate");
        assert!(
            outside_violations.is_empty(),
            "glob 'src/*.rs' must not match paths outside src/"
        );
    }

    #[tokio::test]
    async fn violation_reports_original_path_not_match_path() {
        let (enforcer, dir) = make_enforcer_with_rules(NO_UNWRAP_IN_SRC).await;
        let inside_src = dir.path().join("src").join("main.rs");
        let violations = enforcer
            .evaluate_code(&inside_src, "value.unwrap()\n")
            .await
            .expect("evaluate");
        assert_eq!(violations.len(), 1);
        assert_eq!(
            violations[0].file_path,
            inside_src.display().to_string(),
            "violation must report the caller supplied path, not the relative one"
        );
    }

    #[tokio::test]
    async fn relative_glob_works_for_diff_evaluation_too() {
        let (enforcer, dir) = make_enforcer_with_rules(NO_UNWRAP_IN_SRC).await;
        let inside = dir.path().join("src").join("main.rs");
        let inside_str = inside.display().to_string();
        let diff = "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1,1 +1,1 @@\n-old\n+value.unwrap()\n";
        let violations = enforcer
            .evaluate_diffs(&[(inside_str.clone(), diff.to_string())])
            .await
            .expect("evaluate");
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].file_path, inside_str);

        let outside = dir.path().join("tests").join("helper.rs");
        let outside_str = outside.display().to_string();
        let violations = enforcer
            .evaluate_diffs(&[(outside_str, diff.to_string())])
            .await
            .expect("evaluate");
        assert!(violations.is_empty());
    }

    #[tokio::test]
    async fn path_outside_workspace_falls_back_to_original_form() {
        // A path outside the workspace cannot be relativized, so the
        // glob sees the original string. A bare `*.rs` glob still
        // matches it because `*` crosses separators, but a directory
        // scoped glob like `src/*.rs` should not.
        let dir = TempDir::new().unwrap();
        write_rules(dir.path(), NO_UNWRAP_IN_SRC).await;
        let enforcer = make_enforcer(dir.path().to_path_buf()).await;
        enforcer.load_rules().await.expect("load rules");

        let outside = PathBuf::from("/somewhere/else/main.rs");
        let violations = enforcer
            .evaluate_code(&outside, "value.unwrap()\n")
            .await
            .expect("evaluate");
        assert!(violations.is_empty());
    }

    #[tokio::test]
    async fn evaluate_diffs_scans_only_added_lines() {
        let (enforcer, _dir) = make_enforcer_with_rules(NO_UNWRAP_RULE).await;

        let deletion_only = "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1,2 +1,2 @@\n-let v = compute().unwrap();\n+let v = compute()?;\n";
        let violations = enforcer
            .evaluate_diffs(&[("src/main.rs".to_string(), deletion_only.to_string())])
            .await
            .expect("evaluate");
        assert!(
            violations.is_empty(),
            "removed lines must not trigger violations"
        );

        let addition_only = "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1,2 +1,2 @@\n-let v = compute()?;\n+let v = compute().unwrap();\n";
        let violations = enforcer
            .evaluate_diffs(&[("src/main.rs".to_string(), addition_only.to_string())])
            .await
            .expect("evaluate");
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].rule_id, "no-unwrap");
    }

    #[tokio::test]
    async fn evaluate_diffs_ignores_diff_headers() {
        let yaml = r#"
version: 1
rules:
  - id: no-result-identifier
    description: "Forbid the word 'result' in added lines"
    severity: warning
    pattern:
      type: regex
      pattern: '\bresult\b'
"#;
        let (enforcer, _dir) = make_enforcer_with_rules(yaml).await;

        // The filename contains the forbidden token, but the diff body
        // does not. If the enforcer scanned the headers, the `+++ b/`
        // line would trigger a false positive.
        let diff = "--- a/result.rs\n+++ b/result.rs\n@@ -1,1 +1,1 @@\n-old\n+new\n";
        let violations = enforcer
            .evaluate_diffs(&[("result.rs".to_string(), diff.to_string())])
            .await
            .expect("evaluate");
        assert!(
            violations.is_empty(),
            "diff headers must not be treated as added content"
        );
    }

    #[tokio::test]
    async fn evaluate_content_map_checks_each_file_independently() {
        let (enforcer, _dir) = make_enforcer_with_rules(NO_UNWRAP_RULE).await;
        let files = vec![
            (PathBuf::from("clean.rs"), "value?\n".to_string()),
            (PathBuf::from("dirty.rs"), "value.unwrap()\n".to_string()),
        ];
        let violations = enforcer
            .evaluate_content_map(&files)
            .await
            .expect("evaluate");
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].file_path, "dirty.rs");
    }

    #[tokio::test]
    async fn evaluate_multi_file_reads_from_disk() {
        let dir = TempDir::new().unwrap();
        write_rules(dir.path(), NO_UNWRAP_RULE).await;
        let enforcer = make_enforcer(dir.path().to_path_buf()).await;
        enforcer.load_rules().await.expect("load rules");

        let file_a = dir.path().join("clean.rs");
        let file_b = dir.path().join("dirty.rs");
        tokio::fs::write(&file_a, "value?\n").await.unwrap();
        tokio::fs::write(&file_b, "value.unwrap()\n").await.unwrap();

        let violations = enforcer
            .evaluate_multi_file(&[file_a, file_b])
            .await
            .expect("evaluate");
        assert_eq!(violations.len(), 1);
        assert!(violations[0].file_path.ends_with("dirty.rs"));
    }

    #[tokio::test]
    async fn evaluate_multi_file_reports_missing_file() {
        let dir = TempDir::new().unwrap();
        write_rules(dir.path(), NO_UNWRAP_RULE).await;
        let enforcer = make_enforcer(dir.path().to_path_buf()).await;
        enforcer.load_rules().await.expect("load rules");

        let missing = dir.path().join("does-not-exist.rs");
        let result = enforcer.evaluate_multi_file(&[missing]).await;
        assert!(result.is_err(), "missing file must produce an error");
    }

    #[tokio::test]
    async fn structural_rule_skipped_in_diff_mode() {
        let yaml = r#"
version: 1
rules:
  - id: short-functions
    description: "Functions must be short"
    severity: warning
    pattern:
      type: ast
      query: "(function_item) @func"
      language: rust
      constraint:
        type: max_lines
        max: 3
"#;
        let (enforcer, _dir) = make_enforcer_with_rules(yaml).await;

        // A long function would violate the rule in content mode, but
        // in diff mode the structural matcher has no way to compute the
        // span and must skip silently.
        let diff = "--- a/x.rs\n+++ b/x.rs\n@@ -1,5 +1,9 @@\n+fn long() {\n+a();\n+b();\n+c();\n+d();\n+e();\n+}\n";
        let violations = enforcer
            .evaluate_diffs(&[("x.rs".to_string(), diff.to_string())])
            .await
            .expect("evaluate");
        assert!(violations.is_empty());
    }

    #[tokio::test]
    async fn structural_rule_fires_in_content_mode() {
        let yaml = r#"
version: 1
rules:
  - id: short-functions
    description: "Functions must be short"
    severity: warning
    pattern:
      type: ast
      query: "(function_item) @func"
      language: rust
      constraint:
        type: max_lines
        max: 3
"#;
        let (enforcer, _dir) = make_enforcer_with_rules(yaml).await;

        let content = "\
fn tiny() {\n\
    let x = 1;\n\
}\n\
fn big() {\n\
    let a = 1;\n\
    let b = 2;\n\
    let c = 3;\n\
    let d = 4;\n\
}\n";
        let violations = enforcer
            .evaluate_code(&PathBuf::from("x.rs"), content)
            .await
            .expect("evaluate");
        assert_eq!(violations.len(), 1);
        assert!(violations[0].message.contains("big"));
        assert_eq!(violations[0].line, 4);
    }

    #[tokio::test]
    async fn file_line_limit_rule_fires_through_the_enforcer() {
        let yaml = r#"
version: 1
rules:
  - id: cap
    description: "cap file length"
    severity: warning
    pattern:
      type: ast
      query: "(source_file) @root"
      language: rust
      constraint:
        type: max_file_lines
        max: 3
"#;
        let (enforcer, _dir) = make_enforcer_with_rules(yaml).await;
        let content = "line one\nline two\nline three\nline four\n";
        let violations = enforcer
            .evaluate_code(&PathBuf::from("big.rs"), content)
            .await
            .expect("evaluate");
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].rule_id, "cap");
    }

    #[tokio::test]
    async fn file_line_limit_does_not_fire_when_under_cap() {
        let yaml = r#"
version: 1
rules:
  - id: cap
    description: "cap file length"
    severity: warning
    pattern:
      type: ast
      query: "(source_file) @root"
      language: rust
      constraint:
        type: max_file_lines
        max: 100
"#;
        let (enforcer, _dir) = make_enforcer_with_rules(yaml).await;
        let content = "fn main() {\n    let x = 1;\n}\n";
        let violations = enforcer
            .evaluate_code(&PathBuf::from("small.rs"), content)
            .await
            .expect("evaluate");
        assert!(violations.is_empty());
    }

    #[tokio::test]
    async fn method_limit_rule_fires_through_the_enforcer() {
        let yaml = r#"
version: 1
rules:
  - id: cap-methods
    description: "cap method count per class"
    severity: warning
    pattern:
      type: ast
      query: "(class_declaration) @cls"
      language: rust
      constraint:
        type: max_methods
        max: 1
"#;
        let (enforcer, _dir) = make_enforcer_with_rules(yaml).await;
        let content = r#"class Big:
    def one(self):
        pass
    def two(self):
        pass
"#;
        let violations = enforcer
            .evaluate_code(&PathBuf::from("big.py"), content)
            .await
            .expect("evaluate");
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].rule_id, "cap-methods");
    }

    #[tokio::test]
    async fn disabled_rules_are_skipped_during_loading() {
        let yaml = r#"
version: 1
rules:
  - id: no-unwrap
    description: "Avoid unwrap"
    severity: error
    enabled: false
    pattern:
      type: regex
      pattern: '\.unwrap\(\)'
"#;
        let (enforcer, _dir) = make_enforcer_with_rules(yaml).await;
        assert_eq!(enforcer.rule_count(), 0);
    }

    #[tokio::test]
    async fn severity_is_mapped_from_yaml() {
        let yaml = r#"
version: 1
rules:
  - id: info-rule
    description: "info"
    severity: info
    pattern:
      type: regex
      pattern: 'AAA'
  - id: warning-rule
    description: "warning"
    severity: warning
    pattern:
      type: regex
      pattern: 'BBB'
  - id: error-rule
    description: "error"
    severity: error
    pattern:
      type: regex
      pattern: 'CCC'
"#;
        let (enforcer, _dir) = make_enforcer_with_rules(yaml).await;
        let rules = enforcer.yaml_rules();
        let by_id = |id: &str| {
            rules
                .iter()
                .find(|r| r.id == id)
                .map(|r| r.severity)
                .unwrap_or_else(|| panic!("rule {} not found", id))
        };
        assert_eq!(by_id("info-rule"), ViolationSeverity::Info);
        assert_eq!(by_id("warning-rule"), ViolationSeverity::Warning);
        assert_eq!(by_id("error-rule"), ViolationSeverity::Error);
    }

    #[tokio::test]
    async fn invalid_regex_in_yaml_is_skipped() {
        let yaml = r#"
version: 1
rules:
  - id: broken
    description: "broken pattern"
    severity: error
    pattern:
      type: regex
      pattern: '[unclosed'
  - id: valid
    description: "valid pattern"
    severity: warning
    pattern:
      type: regex
      pattern: 'TODO'
"#;
        let (enforcer, _dir) = make_enforcer_with_rules(yaml).await;
        let rules = enforcer.yaml_rules();
        assert_eq!(rules.len(), 1, "only the valid rule should be kept");
        assert_eq!(rules[0].id, "valid");
    }

    #[test]
    fn violation_format_includes_suggestion() {
        let violation = Violation {
            rule_id: "rule".to_string(),
            severity: ViolationSeverity::Error,
            message: "something happened".to_string(),
            file_path: "src/main.rs".to_string(),
            line: 42,
            suggested_fix: Some("do this instead".to_string()),
            blast_radius: None,
            impact_tier: None,
        };
        let rendered = violation.format();
        assert!(rendered.contains("src/main.rs:42"));
        assert!(rendered.contains("do this instead"));
    }

    #[test]
    fn violation_format_handles_missing_suggestion() {
        let violation = Violation {
            rule_id: "rule".to_string(),
            severity: ViolationSeverity::Info,
            message: "note".to_string(),
            file_path: "src/main.rs".to_string(),
            line: 1,
            suggested_fix: None,
            blast_radius: None,
            impact_tier: None,
        };
        let rendered = violation.format();
        assert!(rendered.contains("No suggestion available"));
    }

    #[tokio::test]
    async fn check_file_returns_violations_for_dirty_content() {
        let (enforcer, _dir) = make_enforcer_with_rules(NO_UNWRAP_RULE).await;
        let violations = enforcer
            .check_file(std::path::Path::new("bad.rs"), "value.unwrap()\n")
            .await;
        assert_eq!(violations.len(), 1);
    }

    #[tokio::test]
    async fn check_file_returns_empty_for_clean_content() {
        let (enforcer, _dir) = make_enforcer_with_rules(NO_UNWRAP_RULE).await;
        let violations = enforcer
            .check_file(std::path::Path::new("ok.rs"), "value?\n")
            .await;
        assert!(violations.is_empty());
    }

    #[tokio::test]
    async fn yaml_rules_accessor_returns_loaded_rules() {
        let (enforcer, _dir) = make_enforcer_with_rules(NO_UNWRAP_RULE).await;
        let rules = enforcer.yaml_rules();
        assert_eq!(rules.len(), 1);
        assert_eq!(rules[0].id, "no-unwrap");
    }

    #[tokio::test]
    async fn learned_rules_accessor_is_empty_without_memory() {
        let (enforcer, _dir) = make_enforcer_with_rules(NO_UNWRAP_RULE).await;
        assert!(enforcer.learned_rules().is_empty());
    }

    #[tokio::test]
    async fn load_rules_falls_back_to_defaults_on_malformed_yaml() {
        let dir = TempDir::new().unwrap();
        let irvin_dir = dir.path().join(".irvin");
        tokio::fs::create_dir_all(&irvin_dir).await.unwrap();
        tokio::fs::write(
            irvin_dir.join("guardian_rules.yaml"),
            "this is not: valid yaml: [broken",
        )
        .await
        .unwrap();
        let enforcer = make_enforcer(dir.path().to_path_buf()).await;
        let count = enforcer.load_rules().await.expect("must fall back");
        assert!(count > 0);
    }

    #[tokio::test]
    async fn ast_rule_without_constraint_is_skipped() {
        let yaml = r#"
version: 1
rules:
  - id: no-constraint
    description: "ast without constraint"
    severity: warning
    pattern:
      type: ast
      query: "(function_item) @func"
      language: rust
"#;
        let (enforcer, _dir) = make_enforcer_with_rules(yaml).await;
        assert_eq!(enforcer.rule_count(), 0);
    }

    #[tokio::test]
    async fn evaluate_code_reports_multiple_violations_in_one_file() {
        let yaml = r#"
version: 1
rules:
  - id: rule-a
    description: "rule A"
    severity: warning
    pattern:
      type: regex
      pattern: 'AAA'
  - id: rule-b
    description: "rule B"
    severity: error
    pattern:
      type: regex
      pattern: 'BBB'
"#;
        let (enforcer, _dir) = make_enforcer_with_rules(yaml).await;
        let content = "AAA\nBBB\n";
        let violations = enforcer
            .evaluate_code(&PathBuf::from("test.rs"), content)
            .await
            .expect("evaluate");
        assert_eq!(violations.len(), 2);
    }

    #[tokio::test]
    async fn evaluate_multi_file_aggregates_violations_across_files() {
        let dir = TempDir::new().unwrap();
        write_rules(dir.path(), NO_UNWRAP_RULE).await;
        let enforcer = make_enforcer(dir.path().to_path_buf()).await;
        enforcer.load_rules().await.expect("load rules");

        let a = dir.path().join("a.rs");
        let b = dir.path().join("b.rs");
        let c = dir.path().join("c.rs");
        tokio::fs::write(&a, "value.unwrap()\n").await.unwrap();
        tokio::fs::write(&b, "value.unwrap()\n").await.unwrap();
        tokio::fs::write(&c, "value?\n").await.unwrap();

        let violations = enforcer
            .evaluate_multi_file(&[a, b, c])
            .await
            .expect("evaluate");
        assert_eq!(violations.len(), 2);
    }

    #[tokio::test]
    async fn evaluate_code_works_with_relative_path() {
        let (enforcer, _dir) = make_enforcer_with_rules(NO_UNWRAP_RULE).await;
        let content = "value.unwrap()\n";
        let violations = enforcer
            .evaluate_code(&PathBuf::from("any/path/file.rs"), content)
            .await
            .expect("evaluate");
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].file_path, "any/path/file.rs");
    }

    #[tokio::test]
    async fn glob_target_relative_path_is_unchanged() {
        let dir = TempDir::new().unwrap();
        let enforcer = make_enforcer(dir.path().to_path_buf()).await;
        assert_eq!(enforcer.glob_target("src/main.rs"), "src/main.rs");
    }

    #[tokio::test]
    async fn glob_target_absolute_path_inside_workspace_is_relativized() {
        let dir = TempDir::new().unwrap();
        let enforcer = make_enforcer(dir.path().to_path_buf()).await;
        let absolute = dir.path().join("src").join("main.rs");
        let target = enforcer.glob_target(&absolute.display().to_string());
        assert_eq!(target, "src/main.rs");
    }

    #[tokio::test]
    async fn glob_target_absolute_path_outside_workspace_is_unchanged() {
        let dir = TempDir::new().unwrap();
        let enforcer = make_enforcer(dir.path().to_path_buf()).await;
        assert_eq!(enforcer.glob_target("/elsewhere/main.rs"), "/elsewhere/main.rs");
    }

    #[tokio::test]
    async fn learned_rules_from_memory_are_loaded() {
        use irvin_memory::{MemoryEntry, MemoryPriority, MemoryScope};
        let dir = TempDir::new().unwrap();
        write_rules(dir.path(), NO_UNWRAP_RULE).await;

        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let memory_indexer = Arc::new(
            MemoryIndexer::new_in_memory(embedder)
                .await
                .expect("in-memory memory indexer"),
        );
        let mut entry = MemoryEntry::from_note(
            r"\bFOOBAR\b".to_string(),
            irvin_memory::DEFAULT_AGENT_ID,
            MemoryScope::global(),
            MemoryPriority::High,
            vec!["guardian_rule".to_string()],
            None,
        );
        entry.embedding = Some(vec![0.0_f32; 384]);
        memory_indexer.index(entry).await.expect("index memory");

        let parser = Arc::new(UniversalCodeParser::new().expect("parser"));
        let enforcer = RuleEnforcer::new(
            memory_indexer,
            parser,
            dir.path().to_path_buf(),
        );
        let count = enforcer.load_rules().await.expect("load");
        assert!(count >= 2, "one YAML rule plus one learned rule");
        assert_eq!(enforcer.learned_rules().len(), 1);
    }

    #[tokio::test]
    async fn without_graph_violations_omit_impact_fields() {
        let (enforcer, _dir) = make_enforcer_with_rules(NO_UNWRAP_RULE).await;

        let violations = enforcer
            .evaluate_code(
                &PathBuf::from("src/main.rs"),
                "fn target() {\n    let v = compute().unwrap();\n}\n",
            )
            .await
            .expect("evaluate");
        assert_eq!(violations.len(), 1);
        assert_eq!(violations[0].blast_radius, None);
        assert_eq!(violations[0].impact_tier, None);
        assert!(!violations[0].format().contains("Blast radius"));
    }

    #[tokio::test]
    async fn learned_rules_use_error_severity_for_critical_priority() {
        use irvin_memory::{MemoryEntry, MemoryPriority, MemoryScope};
        let dir = TempDir::new().unwrap();
        write_rules(dir.path(), NO_UNWRAP_RULE).await;

        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let memory_indexer = Arc::new(
            MemoryIndexer::new_in_memory(embedder)
                .await
                .expect("in-memory memory indexer"),
        );
        let mut entry = MemoryEntry::from_note(
            r"\bCRIT\b".to_string(),
            irvin_memory::DEFAULT_AGENT_ID,
            MemoryScope::global(),
            MemoryPriority::Critical,
            vec!["guardian_rule".to_string()],
            None,
        );
        entry.embedding = Some(vec![0.0_f32; 384]);
        memory_indexer.index(entry).await.expect("index memory");

        let parser = Arc::new(UniversalCodeParser::new().expect("parser"));
        let enforcer = RuleEnforcer::new(
            memory_indexer,
            parser,
            dir.path().to_path_buf(),
        );
        enforcer.load_rules().await.expect("load");
        assert_eq!(enforcer.learned_rules()[0].severity, ViolationSeverity::Error);
    }

    #[tokio::test]
    async fn learned_rules_use_warning_severity_for_normal_priority() {
        use irvin_memory::{MemoryEntry, MemoryPriority, MemoryScope};
        let dir = TempDir::new().unwrap();
        write_rules(dir.path(), NO_UNWRAP_RULE).await;

        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let memory_indexer = Arc::new(
            MemoryIndexer::new_in_memory(embedder)
                .await
                .expect("in-memory memory indexer"),
        );
        let mut entry = MemoryEntry::from_note(
            r"\bNORM\b".to_string(),
            irvin_memory::DEFAULT_AGENT_ID,
            MemoryScope::global(),
            MemoryPriority::Normal,
            vec!["pattern:foo".to_string()],
            None,
        );
        entry.embedding = Some(vec![0.0_f32; 384]);
        memory_indexer.index(entry).await.expect("index memory");

        let parser = Arc::new(UniversalCodeParser::new().expect("parser"));
        let enforcer = RuleEnforcer::new(
            memory_indexer,
            parser,
            dir.path().to_path_buf(),
        );
        enforcer.load_rules().await.expect("load");
        assert_eq!(enforcer.learned_rules()[0].severity, ViolationSeverity::Warning);
    }

    #[tokio::test]
    async fn learned_rules_skip_invalid_regex() {
        use irvin_memory::{MemoryEntry, MemoryPriority, MemoryScope};
        let dir = TempDir::new().unwrap();
        write_rules(dir.path(), NO_UNWRAP_RULE).await;

        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let memory_indexer = Arc::new(
            MemoryIndexer::new_in_memory(embedder)
                .await
                .expect("in-memory memory indexer"),
        );
        let mut entry = MemoryEntry::from_note(
            "[unclosed".to_string(),
            irvin_memory::DEFAULT_AGENT_ID,
            MemoryScope::global(),
            MemoryPriority::High,
            vec!["guardian_rule".to_string()],
            None,
        );
        entry.embedding = Some(vec![0.0_f32; 384]);
        memory_indexer.index(entry).await.expect("index memory");

        let parser = Arc::new(UniversalCodeParser::new().expect("parser"));
        let enforcer = RuleEnforcer::new(
            memory_indexer,
            parser,
            dir.path().to_path_buf(),
        );
        enforcer.load_rules().await.expect("load");
        assert!(enforcer.learned_rules().is_empty());
    }

    #[tokio::test]
    async fn learned_rules_skip_entries_without_rule_tags() {
        use irvin_memory::{MemoryEntry, MemoryPriority, MemoryScope};
        let dir = TempDir::new().unwrap();
        write_rules(dir.path(), NO_UNWRAP_RULE).await;

        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let memory_indexer = Arc::new(
            MemoryIndexer::new_in_memory(embedder)
                .await
                .expect("in-memory memory indexer"),
        );
        let mut entry = MemoryEntry::from_note(
            r"\bIGNORED\b".to_string(),
            irvin_memory::DEFAULT_AGENT_ID,
            MemoryScope::global(),
            MemoryPriority::High,
            vec!["unrelated".to_string()],
            None,
        );
        entry.embedding = Some(vec![0.0_f32; 384]);
        memory_indexer.index(entry).await.expect("index memory");

        let parser = Arc::new(UniversalCodeParser::new().expect("parser"));
        let enforcer = RuleEnforcer::new(
            memory_indexer,
            parser,
            dir.path().to_path_buf(),
        );
        enforcer.load_rules().await.expect("load");
        assert!(enforcer.learned_rules().is_empty());
    }

    #[tokio::test]
    async fn learned_rule_fires_against_matching_content() {
        use irvin_memory::{MemoryEntry, MemoryPriority, MemoryScope};
        let dir = TempDir::new().unwrap();
        write_rules(dir.path(), NO_UNWRAP_RULE).await;

        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let memory_indexer = Arc::new(
            MemoryIndexer::new_in_memory(embedder)
                .await
                .expect("in-memory memory indexer"),
        );
        let mut entry = MemoryEntry::from_note(
            r"\bFORBIDDEN_TOKEN\b".to_string(),
            irvin_memory::DEFAULT_AGENT_ID,
            MemoryScope::global(),
            MemoryPriority::High,
            vec!["guardian_rule".to_string()],
            None,
        );
        entry.embedding = Some(vec![0.0_f32; 384]);
        memory_indexer.index(entry).await.expect("index memory");

        let parser = Arc::new(UniversalCodeParser::new().expect("parser"));
        let enforcer = RuleEnforcer::new(
            memory_indexer,
            parser,
            dir.path().to_path_buf(),
        );
        enforcer.load_rules().await.expect("load");

        let violations = enforcer
            .evaluate_code(&PathBuf::from("test.rs"), "let x = FORBIDDEN_TOKEN;\n")
            .await
            .expect("evaluate");
        assert_eq!(violations.len(), 1);
        assert!(violations[0].rule_id.starts_with("memory_"));
    }

    #[tokio::test]
    async fn disabled_rule_mixed_with_enabled_rule_keeps_only_enabled() {
        let yaml = r#"
version: 1
rules:
  - id: enabled-rule
    description: "active"
    severity: error
    pattern:
      type: regex
      pattern: 'AAA'
  - id: disabled-rule
    description: "inactive"
    severity: error
    enabled: false
    pattern:
      type: regex
      pattern: 'BBB'
"#;
        let (enforcer, _dir) = make_enforcer_with_rules(yaml).await;
        let rules = enforcer.yaml_rules();
        assert_eq!(rules.len(), 1);
        assert_eq!(rules[0].id, "enabled-rule");
    }

    #[tokio::test]
    async fn yaml_max_lines_constraint_maps_to_function_line_limit() {
        let yaml = r#"
version: 1
rules:
  - id: short-fn
    description: "short functions"
    severity: warning
    pattern:
      type: ast
      query: "(function_item) @func"
      language: rust
      constraint:
        type: max_lines
        max: 5
"#;
        let (enforcer, _dir) = make_enforcer_with_rules(yaml).await;
        let rules = enforcer.yaml_rules();
        assert_eq!(rules.len(), 1);
        match &rules[0].matcher {
            RuleMatcher::FunctionLineLimit { max } => assert_eq!(*max, 5),
            other => panic!("expected FunctionLineLimit, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn yaml_max_methods_constraint_maps_to_class_method_limit() {
        let yaml = r#"
version: 1
rules:
  - id: cap-methods
    description: "cap methods"
    severity: warning
    pattern:
      type: ast
      query: "(class_declaration) @cls"
      language: rust
      constraint:
        type: max_methods
        max: 3
"#;
        let (enforcer, _dir) = make_enforcer_with_rules(yaml).await;
        let rules = enforcer.yaml_rules();
        assert_eq!(rules.len(), 1);
        match &rules[0].matcher {
            RuleMatcher::ClassMethodLimit { max } => assert_eq!(*max, 3),
            other => panic!("expected ClassMethodLimit, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn file_glob_that_matches_nothing_prevents_all_violations() {
        let yaml = r#"
version: 1
rules:
  - id: no-unwrap-python
    description: "unwraps in python"
    severity: error
    pattern:
      type: regex
      pattern: '\.unwrap\(\)'
    file_glob: "**/*.py"
"#;
        let (enforcer, _dir) = make_enforcer_with_rules(yaml).await;
        // Rust file. Glob only matches .py so the rule must not fire.
        let violations = enforcer
            .evaluate_code(&PathBuf::from("src/main.rs"), "value.unwrap()\n")
            .await
            .expect("evaluate");
        assert!(violations.is_empty());
    }

    #[tokio::test]
    async fn multiple_files_produce_isolated_violations() {
        let yaml = r#"
version: 1
rules:
  - id: rule-a
    description: "rule A"
    severity: warning
    pattern:
      type: regex
      pattern: 'AAA'
  - id: rule-b
    description: "rule B"
    severity: error
    pattern:
      type: regex
      pattern: 'BBB'
"#;
        let (enforcer, _dir) = make_enforcer_with_rules(yaml).await;
        let files = vec![
            (PathBuf::from("a.rs"), "AAA\n".to_string()),
            (PathBuf::from("b.rs"), "BBB\n".to_string()),
            (PathBuf::from("c.rs"), "AAA\nBBB\n".to_string()),
        ];
        let violations = enforcer
            .evaluate_content_map(&files)
            .await
            .expect("evaluate");
        assert_eq!(violations.len(), 4);
        let files_affected: std::collections::HashSet<_> =
            violations.iter().map(|v| v.file_path.clone()).collect();
        assert_eq!(files_affected.len(), 3);
    }

    #[tokio::test]
    async fn evaluate_code_reports_violations_from_yaml_and_learned_together() {
        use irvin_memory::{MemoryEntry, MemoryPriority, MemoryScope};
        let yaml = r#"
version: 1
rules:
  - id: yaml-rule
    description: "from yaml"
    severity: warning
    pattern:
      type: regex
      pattern: 'YAMLTOKEN'
"#;
        let dir = TempDir::new().unwrap();
        write_rules(dir.path(), yaml).await;

        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let memory_indexer = Arc::new(
            MemoryIndexer::new_in_memory(embedder)
                .await
                .expect("in-memory memory indexer"),
        );
        let mut entry = MemoryEntry::from_note(
            "MEMORYTOKEN".to_string(),
            irvin_memory::DEFAULT_AGENT_ID,
            MemoryScope::global(),
            MemoryPriority::High,
            vec!["guardian_rule".to_string()],
            None,
        );
        entry.embedding = Some(vec![0.0_f32; 384]);
        memory_indexer.index(entry).await.expect("index memory");

        let parser = Arc::new(UniversalCodeParser::new().expect("parser"));
        let enforcer = RuleEnforcer::new(
            memory_indexer,
            parser,
            dir.path().to_path_buf(),
        );
        enforcer.load_rules().await.expect("load");

        let content = "YAMLTOKEN\nMEMORYTOKEN\n";
        let violations = enforcer
            .evaluate_code(&PathBuf::from("test.rs"), content)
            .await
            .expect("evaluate");
        assert_eq!(violations.len(), 2);
        let ids: std::collections::HashSet<_> =
            violations.iter().map(|v| v.rule_id.clone()).collect();
        assert!(ids.contains("yaml-rule"));
        assert!(ids.iter().any(|id| id.starts_with("memory_")));
    }
}
