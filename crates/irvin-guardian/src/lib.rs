//! Rule enforcement engine: intercept, validate and block unsafe changes.
//!
//! The crate exposes four modules. `compiler` transforms rule phrases and
//! YAML entries into executable matchers. `enforcer` owns the active rule
//! set and evaluates files and diffs against it. `interceptor` wraps the
//! enforcer with the blocking policy and the event stream that the rest
//! of the workspace listens to. `rules_file` defines the on disk YAML
//! format that users edit to add or modify rules.
//!
//! Two free functions are provided at the crate root. `create_guardian`
//! builds a fully initialized interceptor from an already constructed
//! memory indexer, code graph and parser, and loads the active rules in
//! one step so callers do not need to remember to reload afterwards.
//! `reload_rules` is a thin convenience wrapper that forwards to the
//! interceptor's own reload method, kept for callers that do not want to
//! reach into the interceptor's public API directly.

pub mod compiler;
pub mod enforcer;
pub mod interceptor;
pub mod rules_file;

pub use compiler::{
    AstConstraint, CompiledRule, RuleCompiler, RuleMatcher, RulePattern, ViolationSeverity,
};
pub use enforcer::{RuleEnforcer, Violation as EnforcerViolation};
pub use interceptor::{GuardianInterceptor, InterceptionResult};
pub use rules_file::{
    default_rules_template, AstConstraintEntry, GuardianRuleEntry, GuardianRuleFile,
    GuardianRulePattern,
};

use std::path::PathBuf;
use std::sync::Arc;

/// Builds a Guardian interceptor with its rules already loaded.
///
/// The memory indexer supplies the learned rules that were persisted in
/// earlier sessions, the parser is used by the structural matchers during
/// content evaluation, and the code graph is attached to the enforcer so
/// every violation carries the blast radius of the offending symbol. The
/// workspace path determines where the on disk rule file is read from.
///
/// The returned interceptor is ready for use. If the workspace rule file
/// is missing, the embedded defaults are installed instead, so a fresh
/// workspace still has the standard safety net in place.
pub async fn create_guardian(
    memory_indexer: Arc<irvin_memory::MemoryIndexer>,
    code_graph: Arc<irvin_graph::CodeGraph>,
    parser: Arc<irvin_graph::parser::UniversalCodeParser>,
    workspace_path: PathBuf,
) -> irvin_core::Result<Arc<GuardianInterceptor>> {
    let enforcer = Arc::new(
        RuleEnforcer::new(memory_indexer, parser, workspace_path)
            .with_code_graph(code_graph),
    );
    let rule_count = enforcer.load_rules().await?;
    tracing::info!(rule_count, "guardian initialized");
    Ok(Arc::new(GuardianInterceptor::new(enforcer)))
}

/// Reloads the rules on an existing interceptor.
///
/// This is a convenience wrapper over `GuardianInterceptor::reload_rules`
/// kept for callers that build interceptors through `create_guardian` and
/// do not want to reach into the interceptor's methods directly. The call
/// is idempotent and safe to run repeatedly.
pub async fn reload_rules(interceptor: &GuardianInterceptor) -> irvin_core::Result<usize> {
    interceptor.reload_rules().await
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_inference::SentenceEmbedder;
    use tempfile::TempDir;

    async fn make_guardian(workspace: &std::path::Path) -> Arc<GuardianInterceptor> {
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let memory_indexer = Arc::new(
            irvin_memory::MemoryIndexer::new_in_memory(embedder)
                .await
                .expect("in-memory memory indexer"),
        );
        let code_graph = Arc::new(irvin_graph::CodeGraph::default());
        let parser = Arc::new(
            irvin_graph::parser::UniversalCodeParser::new().expect("parser"),
        );
        create_guardian(memory_indexer, code_graph, parser, workspace.to_path_buf())
            .await
            .expect("create guardian")
    }

    #[tokio::test]
    async fn create_guardian_loads_embedded_defaults_when_no_file_exists() {
        let dir = TempDir::new().unwrap();
        let interceptor = make_guardian(dir.path()).await;
        let rule_count = interceptor.enforcer().rule_count();
        assert!(
            rule_count > 0,
            "embedded defaults must contribute at least one rule"
        );
    }

    #[tokio::test]
    async fn create_guardian_installs_workspace_rules_when_present() {
        let dir = TempDir::new().unwrap();
        let irvin_dir = dir.path().join(".irvin");
        tokio::fs::create_dir_all(&irvin_dir).await.unwrap();
        let yaml = r#"
version: 1
rules:
  - id: no-unwrap
    description: "Avoid unwrap"
    severity: error
    pattern:
      type: regex
      pattern: '\.unwrap\(\)'
"#;
        tokio::fs::write(irvin_dir.join("guardian_rules.yaml"), yaml)
            .await
            .unwrap();

        let interceptor = make_guardian(dir.path()).await;
        let rules = interceptor.enforcer().yaml_rules();
        assert_eq!(rules.len(), 1);
        assert_eq!(rules[0].id, "no-unwrap");
    }

    #[tokio::test]
    async fn reload_rules_is_idempotent_through_the_free_function() {
        let dir = TempDir::new().unwrap();
        let interceptor = make_guardian(dir.path()).await;
        let first = interceptor.enforcer().rule_count();
        let second = reload_rules(&interceptor).await.expect("reload");
        let third = reload_rules(&interceptor).await.expect("reload");
        assert_eq!(first, second);
        assert_eq!(second, third);
    }

    #[tokio::test]
    async fn created_guardian_blocks_error_level_violations() {
        let dir = TempDir::new().unwrap();
        let irvin_dir = dir.path().join(".irvin");
        tokio::fs::create_dir_all(&irvin_dir).await.unwrap();
        let yaml = r#"
version: 1
rules:
  - id: no-unwrap
    description: "Avoid unwrap"
    severity: error
    pattern:
      type: regex
      pattern: '\.unwrap\(\)'
"#;
        tokio::fs::write(irvin_dir.join("guardian_rules.yaml"), yaml)
            .await
            .unwrap();

        let interceptor = make_guardian(dir.path()).await;
        let files = vec![(PathBuf::from("bad.rs"), "value.unwrap()\n".to_string())];
        let result = interceptor
            .intercept_pre_apply_with_content(&files)
            .await
            .expect("intercept");
        assert!(!result.allowed);
    }
}
