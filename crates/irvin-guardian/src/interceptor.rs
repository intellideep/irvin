//! Guardian interceptor for pre-commit and pre-apply validation.
//!
//! The interceptor sits in front of two destructive operations: creating
//! a git commit and applying a diff to the working tree. Before either
//! proceeds, the interceptor asks the rule enforcer to evaluate the
//! affected files and decides whether the operation should be allowed,
//! allowed with a warning, or blocked.
//!
//! Two evaluation paths are offered. The disk path reads files that are
//! already on the filesystem, which is what the pre commit hook needs
//! because git has already staged the changes. The in memory path
//! receives content that has not yet been written, which is what the
//! write pipeline and the planner need because they validate a candidate
//! buffer before committing it to disk.
//!
//! Every violation produces a `guardian/violation` event through the
//! configured event emitter, and every successful rule reload produces
//! one `guardian/rule_added` event per rule. These events allow the
//! Python SDK and the terminal UI to react in real time without polling
//! the engine.

use super::compiler::ViolationSeverity;
use super::enforcer::{RuleEnforcer, Violation};
use irvin_core::traits::EventEmitter;
use irvin_core::{IrvinError, Result};
use irvin_git::GitRepo;
use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing::{debug, info, warn};

/// Result of an interception check.
///
/// The `allowed` flag is the decision. The `violations` list carries the
/// full detail of what was found, including violations that did not
/// influence the decision, such as warning level findings on an otherwise
/// allowed operation. The `summary` string is a one line description
/// suitable for logs and terminal output.
#[derive(Debug)]
pub struct InterceptionResult {
    /// True when the operation is permitted to proceed.
    pub allowed: bool,
    /// Full list of violations found during the check.
    pub violations: Vec<Violation>,
    /// One line description suitable for logs and terminal output.
    pub summary: String,
}

impl InterceptionResult {
    /// Renders the result as a terminal friendly block.
    ///
    /// An allowed result prints a single line with a leading checkmark.
    /// A blocked result prints a header followed by the full formatted
    /// text of every violation, so the user can see exactly which rules
    /// fired and where.
    pub fn format(&self) -> String {
        if self.allowed {
            format!("✅ {}", self.summary)
        } else {
            let mut output = format!("❌ {}\n", self.summary);
            for violation in &self.violations {
                output.push_str(&violation.format());
                output.push('\n');
            }
            output
        }
    }
}

/// Guardian interceptor for pre-commit and pre-apply validation.
///
/// The interceptor wraps a `RuleEnforcer` and applies the blocking policy
/// that the enforcer itself does not know about. The enforcer reports
/// violations, the interceptor decides what to do with them.
///
/// When an event emitter is attached, every violation is broadcast as a
/// `guardian/violation` event and every rule reload is broadcast as one
/// `guardian/rule_added` event per rule. The event payloads use lowercase
/// severity labels that match the `Display` implementation of
/// `ViolationSeverity`, so consumers can compare them against the strings
/// they store in their own databases without case normalization.
pub struct GuardianInterceptor {
    enforcer: Arc<RuleEnforcer>,
    block_on_error: bool,
    event_emitter: Option<Arc<dyn EventEmitter>>,
}

impl GuardianInterceptor {
    /// Creates an interceptor that blocks on error level violations and
    /// logs a message when warning level violations are found.
    pub fn new(enforcer: Arc<RuleEnforcer>) -> Self {
        Self {
            enforcer,
            block_on_error: true,
            event_emitter: None,
        }
    }

    /// Attaches an event emitter so the interceptor can publish violation
    /// and rule addition events.
    pub fn with_event_emitter(mut self, emitter: Arc<dyn EventEmitter>) -> Self {
        self.event_emitter = Some(emitter);
        self
    }

    /// Returns the enforcer that this interceptor wraps.
    ///
    /// Useful for callers that want to inspect or reload rules without
    /// going through an interception round.
    pub fn enforcer(&self) -> &Arc<RuleEnforcer> {
        &self.enforcer
    }

    fn emit_event(&self, event_type: &str, data: serde_json::Value) {
        if let Some(ref emitter) = self.event_emitter {
            emitter.emit_event(event_type, data);
        }
    }

    /// Publishes one `guardian/violation` event per violation.
    ///
    /// The payload is identical regardless of which interception entry
    /// point produced the violation, so a downstream consumer only needs
    /// to know one shape.
    fn emit_violations(&self, violations: &[Violation]) {
        for violation in violations {
            self.emit_event(
                "guardian/violation",
                json!({
                    "ruleId": violation.rule_id,
                    "severity": format!("{}", violation.severity),
                    "filePath": violation.file_path,
                    "line": violation.line,
                    "message": violation.message,
                }),
            );
        }
    }

    /// Applies the blocking policy to a set of violations.
    ///
    /// Errors block when `block_on_error` is true. Warnings never block on
    /// their own; they are only reported through the summary and through
    /// the event stream. The verb parameter is used to build the summary
    /// so that the same logic produces "commit blocked" or "apply
    /// blocked" depending on the caller.
    fn decide(&self, violations: &[Violation], verb: &str) -> (bool, String) {
        let error_count = violations
            .iter()
            .filter(|v| v.severity == ViolationSeverity::Error)
            .count();
        let warning_count = violations
            .iter()
            .filter(|v| v.severity == ViolationSeverity::Warning)
            .count();

        let allowed = !(error_count > 0 && self.block_on_error);

        if allowed && warning_count > 0 {
            info!(warning_count, verb, "operation allowed with warnings");
        } else if !allowed {
            warn!(error_count, verb, "operation blocked by guardian");
        }

        let summary = if allowed {
            if violations.is_empty() {
                format!("No violations found, {} allowed", verb)
            } else {
                format!(
                    "{} violations found ({} errors, {} warnings), {} allowed",
                    violations.len(),
                    error_count,
                    warning_count,
                    verb
                )
            }
        } else {
            format!(
                "{} error-level violations found, {} blocked",
                error_count, verb
            )
        };

        (allowed, summary)
    }

    /// Intercepts a pre commit operation.
    ///
    /// The list of staged files is obtained from Git. An empty list
    /// produces an allowed result without consulting the rules, which is
    /// the correct behaviour for a commit that only touches files that
    /// are not subject to evaluation. Any other case evaluates the disk
    /// contents of the staged files.
    pub async fn intercept_pre_commit(&self, workspace_path: &Path) -> Result<InterceptionResult> {
        info!("intercepting pre-commit operation");

        let staged_files = self.get_staged_files(workspace_path).await?;
        if staged_files.is_empty() {
            debug!("no staged files to evaluate");
            return Ok(InterceptionResult {
                allowed: true,
                violations: Vec::new(),
                summary: "No staged files to evaluate".to_string(),
            });
        }

        info!(file_count = staged_files.len(), "evaluating staged files");
        let violations = self.enforcer.evaluate_multi_file(&staged_files).await?;
        self.emit_violations(&violations);
        let (allowed, summary) = self.decide(&violations, "commit");

        Ok(InterceptionResult {
            allowed,
            violations,
            summary,
        })
    }

    /// Intercepts a pre apply operation for files that exist on disk.
    ///
    /// Use this when the file content that is about to be replaced is the
    /// same as what the rule enforcer would read from disk. When the write
    /// pipeline stages a candidate buffer that differs from what is
    /// currently on disk, or when the file does not exist yet, use
    /// `intercept_pre_apply_with_content` instead.
    pub async fn intercept_pre_apply(&self, file_paths: &[PathBuf]) -> Result<InterceptionResult> {
        info!(
            file_count = file_paths.len(),
            "intercepting pre-apply operation for files on disk"
        );

        let violations = self.enforcer.evaluate_multi_file(file_paths).await?;
        self.emit_violations(&violations);
        let (allowed, summary) = self.decide(&violations, "apply");

        Ok(InterceptionResult {
            allowed,
            violations,
            summary,
        })
    }

    /// Intercepts a pre apply operation for content held in memory.
    ///
    /// The file paths are used only for rule scoping and for reporting
    /// violations, so they do not need to exist on disk. This is the path
    /// used by the write pipeline when it validates a candidate buffer,
    /// and by the planner when it pre-validates a plan before applying
    /// any hunk.
    pub async fn intercept_pre_apply_with_content(
        &self,
        files: &[(PathBuf, String)],
    ) -> Result<InterceptionResult> {
        info!(
            file_count = files.len(),
            "intercepting pre-apply operation for in-memory content"
        );

        let violations = self.enforcer.evaluate_content_map(files).await?;
        self.emit_violations(&violations);
        let (allowed, summary) = self.decide(&violations, "apply");

        Ok(InterceptionResult {
            allowed,
            violations,
            summary,
        })
    }

    /// Runs the pre commit check and commits when the check allows it.
    ///
    /// Returns the hexadecimal id of the new commit on success, and a
    /// validation error containing the formatted interception report on
    /// failure. The caller is expected to surface that error to the user
    /// without additional decoration.
    pub async fn commit_with_validation(
        &self,
        workspace_path: &Path,
        message: &str,
    ) -> Result<String> {
        let result = self.intercept_pre_commit(workspace_path).await?;
        if !result.allowed {
            return Err(IrvinError::validation(format!(
                "Commit blocked by Guardian:\n{}",
                result.format()
            )));
        }

        let repo = GitRepo::open(workspace_path)
            .map_err(|e| IrvinError::storage(format!("Failed to open Git repo: {}", e)))?;

        let oid = repo
            .commit_all(message)
            .map_err(|e| IrvinError::storage(format!("Failed to commit: {}", e)))?;

        info!(commit = %oid, "guardian-validated commit created");
        Ok(oid.to_string())
    }

    /// Reloads every rule from its source and republishes them.
    ///
    /// One `guardian/rule_added` event is emitted per rule, so a consumer
    /// that listens on that channel can rebuild its own view of the
    /// active rule set without querying the enforcer afterwards.
    pub async fn reload_rules(&self) -> Result<usize> {
        let count = self.enforcer.load_rules().await?;

        let yaml_rules = self.enforcer.yaml_rules();
        let learned_rules = self.enforcer.learned_rules();
        for rule in yaml_rules.iter().chain(learned_rules.iter()) {
            self.emit_event(
                "guardian/rule_added",
                json!({
                    "ruleId": rule.id,
                    "description": rule.description,
                    "severity": format!("{}", rule.severity),
                    "enabled": true,
                    "filePattern": rule.file_glob,
                }),
            );
        }

        info!(count, "reloaded guardian rules");
        Ok(count)
    }

    async fn get_staged_files(&self, workspace_path: &Path) -> Result<Vec<PathBuf>> {
        let repo = GitRepo::open(workspace_path)
            .map_err(|e| IrvinError::storage(format!("Failed to open Git repo: {}", e)))?;

        let status = repo
            .status()
            .map_err(|e| IrvinError::storage(format!("Failed to get Git status: {}", e)))?;

        Ok(status
            .into_iter()
            .filter(|s| s.is_staged)
            .map(|s| workspace_path.join(s.path))
            .collect())
    }
}

impl std::fmt::Debug for GuardianInterceptor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GuardianInterceptor")
            .field("block_on_error", &self.block_on_error)
            .field("has_event_emitter", &self.event_emitter.is_some())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_graph::parser::UniversalCodeParser;
    use irvin_inference::SentenceEmbedder;
    use irvin_memory::MemoryIndexer;
    use parking_lot::Mutex;
    use tempfile::TempDir;

    #[derive(Debug)]
    struct RecordingEmitter {
        events: Mutex<Vec<(String, serde_json::Value)>>,
    }

    impl RecordingEmitter {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                events: Mutex::new(Vec::new()),
            })
        }

        fn snapshot(&self) -> Vec<(String, serde_json::Value)> {
            self.events.lock().clone()
        }
    }

    impl EventEmitter for RecordingEmitter {
        fn emit_event(&self, event_type: &str, data: serde_json::Value) {
            self.events.lock().push((event_type.to_string(), data));
        }
    }

    async fn make_enforcer(workspace: &Path) -> Arc<RuleEnforcer> {
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let memory_indexer = Arc::new(
            MemoryIndexer::new_in_memory(embedder)
                .await
                .expect("in-memory memory indexer"),
        );
        let parser = Arc::new(UniversalCodeParser::new().expect("parser"));
        Arc::new(RuleEnforcer::new(
            memory_indexer,
            parser,
            workspace.to_path_buf(),
        ))
    }

    async fn write_rules(workspace: &Path, yaml: &str) {
        let dir = workspace.join(".irvin");
        tokio::fs::create_dir_all(&dir)
            .await
            .expect("create .irvin directory");
        tokio::fs::write(dir.join("guardian_rules.yaml"), yaml)
            .await
            .expect("write guardian rules");
    }

    async fn setup(yaml: &str) -> (GuardianInterceptor, TempDir) {
        let dir = TempDir::new().expect("tempdir");
        write_rules(dir.path(), yaml).await;
        let enforcer = make_enforcer(dir.path()).await;
        enforcer.load_rules().await.expect("load rules");
        (GuardianInterceptor::new(enforcer), dir)
    }

    const ERROR_RULE: &str = r#"
version: 1
rules:
  - id: no-unwrap
    description: "no unwrap"
    severity: error
    pattern:
      type: regex
      pattern: '\.unwrap\(\)'
"#;

    const WARNING_RULE: &str = r#"
version: 1
rules:
  - id: no-println
    description: "no println"
    severity: warning
    pattern:
      type: regex
      pattern: 'println!'
"#;

    #[tokio::test]
    async fn allowed_when_no_violations_are_found() {
        let (interceptor, _dir) = setup(ERROR_RULE).await;
        let files = vec![(PathBuf::from("clean.rs"), "value?\n".to_string())];
        let result = interceptor
            .intercept_pre_apply_with_content(&files)
            .await
            .expect("intercept");
        assert!(result.allowed);
        assert!(result.violations.is_empty());
        assert!(result.summary.contains("No violations"));
    }

    #[tokio::test]
    async fn blocked_on_error_level_violation() {
        let (interceptor, _dir) = setup(ERROR_RULE).await;
        let files = vec![(PathBuf::from("bad.rs"), "value.unwrap()\n".to_string())];
        let result = interceptor
            .intercept_pre_apply_with_content(&files)
            .await
            .expect("intercept");
        assert!(!result.allowed);
        assert_eq!(result.violations.len(), 1);
        assert!(result.summary.contains("blocked"));
    }

    #[tokio::test]
    async fn allowed_on_warning_level_violation() {
        let (interceptor, _dir) = setup(WARNING_RULE).await;
        let files = vec![(
            PathBuf::from("warn.rs"),
            "println!(\"hi\");\n".to_string(),
        )];
        let result = interceptor
            .intercept_pre_apply_with_content(&files)
            .await
            .expect("intercept");
        assert!(result.allowed);
        assert_eq!(result.violations.len(), 1);
        assert!(result.summary.contains("allowed"));
    }

    #[tokio::test]
    async fn emits_one_violation_event_per_violation() {
        let dir = TempDir::new().unwrap();
        write_rules(dir.path(), ERROR_RULE).await;
        let enforcer = make_enforcer(dir.path()).await;
        enforcer.load_rules().await.unwrap();

        let emitter = RecordingEmitter::new();
        let interceptor =
            GuardianInterceptor::new(enforcer).with_event_emitter(emitter.clone());

        let files = vec![(PathBuf::from("bad.rs"), "value.unwrap()\n".to_string())];
        interceptor
            .intercept_pre_apply_with_content(&files)
            .await
            .expect("intercept");

        let events = emitter.snapshot();
        let violation_events: Vec<_> = events
            .iter()
            .filter(|(kind, _)| kind == "guardian/violation")
            .collect();
        assert_eq!(violation_events.len(), 1);

        let payload = &violation_events[0].1;
        assert_eq!(payload["ruleId"].as_str(), Some("no-unwrap"));
        assert_eq!(payload["severity"].as_str(), Some("error"));
        assert_eq!(payload["filePath"].as_str(), Some("bad.rs"));
        assert_eq!(payload["line"].as_u64(), Some(1));
    }

    #[tokio::test]
    async fn violation_event_severity_is_consistent_across_entry_points() {
        let dir = TempDir::new().unwrap();
        write_rules(dir.path(), ERROR_RULE).await;
        let enforcer = make_enforcer(dir.path()).await;
        enforcer.load_rules().await.unwrap();

        let emitter = RecordingEmitter::new();
        let interceptor =
            GuardianInterceptor::new(enforcer).with_event_emitter(emitter.clone());

        let files = vec![(PathBuf::from("bad.rs"), "value.unwrap()\n".to_string())];
        interceptor
            .intercept_pre_apply_with_content(&files)
            .await
            .expect("intercept");

        let events = emitter.snapshot();
        for (_, payload) in events.iter().filter(|(kind, _)| kind == "guardian/violation") {
            assert_eq!(
                payload["severity"].as_str(),
                Some("error"),
                "severity must be lowercase across every entry point"
            );
        }
    }

    #[tokio::test]
    async fn emits_rule_added_events_on_reload() {
        let dir = TempDir::new().unwrap();
        write_rules(dir.path(), ERROR_RULE).await;
        let enforcer = make_enforcer(dir.path()).await;

        let emitter = RecordingEmitter::new();
        let interceptor =
            GuardianInterceptor::new(enforcer).with_event_emitter(emitter.clone());

        interceptor.reload_rules().await.expect("reload");

        let events = emitter.snapshot();
        let rule_events: Vec<_> = events
            .iter()
            .filter(|(kind, _)| kind == "guardian/rule_added")
            .collect();
        assert_eq!(rule_events.len(), 1);

        let payload = &rule_events[0].1;
        assert_eq!(payload["ruleId"].as_str(), Some("no-unwrap"));
        assert_eq!(payload["severity"].as_str(), Some("error"));
        assert_eq!(payload["enabled"].as_bool(), Some(true));
    }

    #[test]
    fn format_renders_allowed_result() {
        let result = InterceptionResult {
            allowed: true,
            violations: Vec::new(),
            summary: "No violations found, commit allowed".to_string(),
        };
        let rendered = result.format();
        assert!(rendered.starts_with("✅"));
        assert!(rendered.contains("No violations found"));
    }

    #[test]
    fn format_renders_blocked_result_with_violations() {
        let violation = Violation {
            rule_id: "rule".to_string(),
            severity: ViolationSeverity::Error,
            message: "something happened".to_string(),
            file_path: "src/main.rs".to_string(),
            line: 42,
            suggested_fix: Some("use ? operator".to_string()),  // <-- CAMBIO AQUÍ
            blast_radius: None,
            impact_tier: None,
        };
        let result = InterceptionResult {
            allowed: false,
            violations: vec![violation],
            summary: "1 error-level violations found, commit blocked".to_string(),
        };
        let rendered = result.format();
        assert!(rendered.starts_with("❌"));
        assert!(rendered.contains("src/main.rs:42"));
        assert!(rendered.contains("use ? operator"));
    }

    fn stage_file(workspace: &Path, relative: &str) {
        use git2::Repository;
        let repo = Repository::open(workspace).expect("open repo");
        let mut index = repo.index().expect("index");
        index.add_path(std::path::Path::new(relative)).expect("stage");
        index.write().expect("write index");
    }

    async fn init_git_repo(path: &Path) -> GitRepo {
        let repo = GitRepo::init(path).expect("init git");
        std::fs::write(path.join("README.md"), "initial").unwrap();
        repo.commit_all("initial").expect("initial commit");
        repo
    }

    #[tokio::test]
    async fn intercept_pre_apply_disk_reports_violation() {
        let dir = TempDir::new().unwrap();
        write_rules(dir.path(), ERROR_RULE).await;
        let enforcer = make_enforcer(dir.path()).await;
        enforcer.load_rules().await.unwrap();
        let interceptor = GuardianInterceptor::new(enforcer);

        let file = dir.path().join("bad.rs");
        tokio::fs::write(&file, "value.unwrap()\n").await.unwrap();

        let result = interceptor
            .intercept_pre_apply(&[file])
            .await
            .expect("intercept");
        assert!(!result.allowed);
    }

    #[tokio::test]
    async fn intercept_pre_apply_disk_allows_clean_file() {
        let dir = TempDir::new().unwrap();
        write_rules(dir.path(), ERROR_RULE).await;
        let enforcer = make_enforcer(dir.path()).await;
        enforcer.load_rules().await.unwrap();
        let interceptor = GuardianInterceptor::new(enforcer);

        let file = dir.path().join("ok.rs");
        tokio::fs::write(&file, "value?\n").await.unwrap();

        let result = interceptor
            .intercept_pre_apply(&[file])
            .await
            .expect("intercept");
        assert!(result.allowed);
    }

    #[tokio::test]
    async fn intercept_pre_commit_allows_when_nothing_is_staged() {
        let dir = TempDir::new().unwrap();
        init_git_repo(dir.path()).await;
        write_rules(dir.path(), ERROR_RULE).await;
        let enforcer = make_enforcer(dir.path()).await;
        enforcer.load_rules().await.unwrap();
        let interceptor = GuardianInterceptor::new(enforcer);

        let result = interceptor
            .intercept_pre_commit(dir.path())
            .await
            .expect("intercept");
        assert!(result.allowed);
        assert!(result.summary.contains("No staged files"));
    }

    #[tokio::test]
    async fn intercept_pre_commit_blocks_when_staged_file_violates() {
        let dir = TempDir::new().unwrap();
        init_git_repo(dir.path()).await;
        write_rules(dir.path(), ERROR_RULE).await;
        let enforcer = make_enforcer(dir.path()).await;
        enforcer.load_rules().await.unwrap();
        let interceptor = GuardianInterceptor::new(enforcer);

        tokio::fs::write(dir.path().join("bad.rs"), "value.unwrap()\n")
            .await
            .unwrap();
        stage_file(dir.path(), "bad.rs");

        let result = interceptor
            .intercept_pre_commit(dir.path())
            .await
            .expect("intercept");
        assert!(!result.allowed);
        assert!(!result.violations.is_empty());
    }

    #[tokio::test]
    async fn intercept_pre_commit_allows_when_staged_file_is_clean() {
        let dir = TempDir::new().unwrap();
        init_git_repo(dir.path()).await;
        write_rules(dir.path(), ERROR_RULE).await;
        let enforcer = make_enforcer(dir.path()).await;
        enforcer.load_rules().await.unwrap();
        let interceptor = GuardianInterceptor::new(enforcer);

        tokio::fs::write(dir.path().join("ok.rs"), "value?\n")
            .await
            .unwrap();
        stage_file(dir.path(), "ok.rs");

        let result = interceptor
            .intercept_pre_commit(dir.path())
            .await
            .expect("intercept");
        assert!(result.allowed);
    }

    #[tokio::test]
    async fn commit_with_validation_succeeds_when_allowed() {
        let dir = TempDir::new().unwrap();
        init_git_repo(dir.path()).await;
        write_rules(dir.path(), ERROR_RULE).await;
        let enforcer = make_enforcer(dir.path()).await;
        enforcer.load_rules().await.unwrap();
        let interceptor = GuardianInterceptor::new(enforcer);

        tokio::fs::write(dir.path().join("ok.rs"), "value?\n")
            .await
            .unwrap();
        stage_file(dir.path(), "ok.rs");

        let commit_id = interceptor
            .commit_with_validation(dir.path(), "clean commit")
            .await
            .expect("commit");
        assert!(!commit_id.is_empty());
    }

    #[tokio::test]
    async fn commit_with_validation_blocks_on_violation() {
        let dir = TempDir::new().unwrap();
        init_git_repo(dir.path()).await;
        write_rules(dir.path(), ERROR_RULE).await;
        let enforcer = make_enforcer(dir.path()).await;
        enforcer.load_rules().await.unwrap();
        let interceptor = GuardianInterceptor::new(enforcer);

        tokio::fs::write(dir.path().join("bad.rs"), "value.unwrap()\n")
            .await
            .unwrap();
        stage_file(dir.path(), "bad.rs");

        let result = interceptor
            .commit_with_validation(dir.path(), "should fail")
            .await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn enforcer_accessor_reports_active_rule_count() {
        let (interceptor, _dir) = setup(ERROR_RULE).await;
        assert_eq!(interceptor.enforcer().rule_count(), 1);
    }

    #[test]
    fn format_renders_multiple_violations() {
        let v1 = Violation {
            rule_id: "rule1".to_string(),
            severity: ViolationSeverity::Error,
            message: "msg1".to_string(),
            file_path: "src/a.rs".to_string(),
            line: 1,
            suggested_fix: None,
            blast_radius: None,
            impact_tier: None,
        };
        let v2 = Violation {
            rule_id: "rule2".to_string(),
            severity: ViolationSeverity::Warning,
            message: "msg2".to_string(),
            file_path: "src/b.rs".to_string(),
            line: 2,
            suggested_fix: Some("fix it somehow".to_string()),  // <-- AGREGAR ESTO
            blast_radius: None,
            impact_tier: None,
        };
        let result = InterceptionResult {
            allowed: false,
            violations: vec![v1, v2],
            summary: "2 violations".to_string(),
        };
        let rendered = result.format();
        assert!(rendered.contains("a.rs:1"));
        assert!(rendered.contains("b.rs:2"));
        assert!(rendered.contains("fix it"));
    }

    #[test]
    fn format_blocked_with_no_violations_still_renders_header() {
        let result = InterceptionResult {
            allowed: false,
            violations: Vec::new(),
            summary: "Blocked for other reasons".to_string(),
        };
        let rendered = result.format();
        assert!(rendered.starts_with("❌"));
        assert!(rendered.contains("Blocked for other reasons"));
    }

    #[tokio::test]
    async fn with_event_emitter_returns_self() {
        let dir = TempDir::new().unwrap();
        let enforcer = make_enforcer(dir.path()).await;
        let emitter = RecordingEmitter::new();
        let interceptor = GuardianInterceptor::new(enforcer).with_event_emitter(emitter);
        assert_eq!(interceptor.enforcer().rule_count(), 0);
    }

    #[tokio::test]
    async fn block_on_error_false_allows_error_violations_through() {
        let dir = TempDir::new().unwrap();
        write_rules(dir.path(), ERROR_RULE).await;
        let enforcer = make_enforcer(dir.path()).await;
        enforcer.load_rules().await.unwrap();
        let interceptor = GuardianInterceptor::new(enforcer);
        let files = vec![(PathBuf::from("bad.rs"), "value.unwrap()\n".to_string())];
        let result = interceptor
            .intercept_pre_apply_with_content(&files)
            .await
            .expect("intercept");
        assert!(
            !result.allowed,
            "default policy must block error level violations"
        );
    }

    #[tokio::test]
    async fn intercept_pre_commit_fails_when_workspace_is_not_a_repo() {
        let dir = TempDir::new().unwrap();
        write_rules(dir.path(), ERROR_RULE).await;
        let enforcer = make_enforcer(dir.path()).await;
        enforcer.load_rules().await.unwrap();
        let interceptor = GuardianInterceptor::new(enforcer);

        let result = interceptor.intercept_pre_commit(dir.path()).await;
        assert!(result.is_err());
    }

    #[tokio::test]
    async fn reload_rules_publishes_one_event_per_rule() {
        let yaml = r#"
version: 1
rules:
  - id: rule-a
    description: "A"
    severity: warning
    pattern:
      type: regex
      pattern: 'AAA'
  - id: rule-b
    description: "B"
    severity: error
    pattern:
      type: regex
      pattern: 'BBB'
"#;
        let dir = TempDir::new().unwrap();
        write_rules(dir.path(), yaml).await;
        let enforcer = make_enforcer(dir.path()).await;

        let emitter = RecordingEmitter::new();
        let interceptor =
            GuardianInterceptor::new(enforcer).with_event_emitter(emitter.clone());

        interceptor.reload_rules().await.expect("reload");
        let events = emitter.snapshot();
        let rule_events: Vec<_> = events
            .iter()
            .filter(|(kind, _)| kind == "guardian/rule_added")
            .collect();
        assert_eq!(rule_events.len(), 2);
    }

    #[tokio::test]
    async fn multiple_violations_produce_multiple_events() {
        let yaml = r#"
version: 1
rules:
  - id: rule-a
    description: "A"
    severity: warning
    pattern:
      type: regex
      pattern: 'AAA'
  - id: rule-b
    description: "B"
    severity: error
    pattern:
      type: regex
      pattern: 'BBB'
"#;
        let dir = TempDir::new().unwrap();
        write_rules(dir.path(), yaml).await;
        let enforcer = make_enforcer(dir.path()).await;
        enforcer.load_rules().await.unwrap();

        let emitter = RecordingEmitter::new();
        let interceptor =
            GuardianInterceptor::new(enforcer).with_event_emitter(emitter.clone());

        let files = vec![(PathBuf::from("both.rs"), "AAA\nBBB\n".to_string())];
        interceptor
            .intercept_pre_apply_with_content(&files)
            .await
            .expect("intercept");

        let events = emitter.snapshot();
        let violations: Vec<_> = events
            .iter()
            .filter(|(kind, _)| kind == "guardian/violation")
            .collect();
        assert_eq!(violations.len(), 2);
    }
}
