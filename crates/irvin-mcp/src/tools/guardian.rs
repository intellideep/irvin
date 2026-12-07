//! Guardian rule enforcement MCP tools.
//!
//! Guardian protects the workspace from unsafe changes: it runs every
//! prospective edit through a rule set of regex and AST constraints and
//! reports violations. Rules live in `.irvin/guardian_rules.yaml`, which is
//! meant to be committed and reviewed like code.
//!
//! The MCP surface covers the full rule lifecycle. `guardian_validate` runs
//! the active rule set against a file or a chunk of content. `guardian_list_rules`
//! returns every rule, both the ones declared in the YAML file and the ones
//! learned from memory. `guardian_add_rule` and `guardian_remove_rule` edit
//! the YAML file and reload the enforcer immediately, so a subsequent
//! validation sees the change without a restart.
//!
//! The file is bootstrapped from an embedded template on the first write, so
//! a workspace that has never had a rules file keeps the built-in
//! protections when a user adds a custom rule on top.

use crate::tools::{require_string, require_subsystem, resolve_path, McpTools};
use irvin_core::{IrvinError, Result};
use irvin_guardian::{GuardianRuleEntry, GuardianRuleFile, GuardianRulePattern};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::Arc;

/// Handle to the Guardian subsystem.
///
/// Wraps the interceptor behind an `Arc` so the MCP server and the rest of
/// the engine share the same enforcer. Rule reloads are visible to every
/// caller because the interceptor and its enforcer hold the rules behind a
/// `RwLock`.
#[derive(Debug, Clone)]
pub struct GuardianHandle {
    pub(crate) guardian: Arc<irvin_guardian::GuardianInterceptor>,
}

impl GuardianHandle {
    /// Wrap a guardian interceptor in a handle.
    #[must_use]
    pub fn new(guardian: Arc<irvin_guardian::GuardianInterceptor>) -> Self {
        Self { guardian }
    }
}

/// JSON schemas for the Guardian tool family.
///
/// Returns an empty vector when the handle is absent, which is how the
/// dispatcher decides to omit this family from the catalog entirely.
pub fn catalog(guardian_enabled: bool) -> Vec<Value> {
    if !guardian_enabled {
        return Vec::new();
    }
    vec![
        json!({
            "name": "guardian_validate",
            "description": "Run the guardian rule set against a file. When 'content' is provided it is validated in place; otherwise the file is read from disk.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path relative to the workspace root, or absolute inside it"
                    },
                    "content": {
                        "type": "string",
                        "description": "Optional content to validate instead of reading the file"
                    }
                },
                "required": ["file_path"]
            }
        }),
        json!({
            "name": "guardian_list_rules",
            "description": "Return every active guardian rule, including YAML-defined and memory-learned ones.",
            "inputSchema": { "type": "object", "properties": {} }
        }),
        json!({
            "name": "guardian_add_rule",
            "description": "Create or replace a guardian rule. Persisted to .irvin/guardian_rules.yaml and reloaded immediately.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id":          { "type": "string" },
                    "description": { "type": "string" },
                    "severity": {
                        "type": "string",
                        "enum": ["info", "warning", "error"],
                        "description": "Violation severity"
                    },
                    "pattern": {
                        "type": "string",
                        "description": "Regular expression matched against each line"
                    },
                    "file_glob": {
                        "type": "string",
                        "description": "Optional glob restricting the rule (e.g. '**/*.rs'). When omitted the rule applies to every file."
                    }
                },
                "required": ["id", "description", "severity", "pattern"]
            }
        }),
        json!({
            "name": "guardian_remove_rule",
            "description": "Remove a guardian rule by id. Persisted to .irvin/guardian_rules.yaml and reloaded immediately. Returns 'not_found' when no rule carries the id.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": { "type": "string" }
                },
                "required": ["id"]
            }
        }),
    ]
}

/// Validate a severity string against the values the enforcer understands.
///
/// `RuleEnforcer::parse_severity` silently downgrades anything it does not
/// recognise to `info`, so a typo in a rule's severity would turn an `error`
/// rule into noise without the caller noticing. This helper rejects the bad
/// value at the MCP boundary instead.
fn normalize_severity(raw: &str) -> Result<String> {
    match raw.to_lowercase().as_str() {
        "error" | "warning" | "info" => Ok(raw.to_lowercase()),
        other => Err(IrvinError::validation(format!(
            "Invalid severity '{}': expected 'info', 'warning', or 'error'",
            other
        ))),
    }
}

/// Load the workspace rule file, seeding it from the embedded template when
/// it does not exist yet.
///
/// The seed exists because adding a custom rule to a workspace that has never
/// had a rules file would otherwise silently drop the built-in protections.
/// The function returns the parsed file and its on-disk path, so the caller
/// can mutate the file and hand both back to [`persist_and_reload`].
///
/// A YAML file that exists but cannot be parsed is reported as an internal
/// error rather than silently replaced; the caller is expected to fix the
/// file, not to lose whatever rules it contained.
fn load_or_seed_rule_file(tools: &McpTools) -> Result<(GuardianRuleFile, PathBuf)> {
    let workspace = tools.require_workspace()?;
    let path = GuardianRuleFile::default_path(workspace);

    if path.exists() {
        let rule_file = GuardianRuleFile::load(&path).map_err(|e| {
            IrvinError::internal(format!("Failed to load guardian rules: {}", e))
        })?;
        return Ok((rule_file, path));
    }

    let template = irvin_guardian::default_rules_template();
    let rule_file: GuardianRuleFile = serde_yaml::from_str(&template).map_err(|e| {
        IrvinError::internal(format!("Embedded guardian rules are malformed: {}", e))
    })?;
    Ok((rule_file, path))
}

/// Persist a rule file and reload the enforcer.
///
/// The two operations must happen together: saving without reloading would
/// leave the enforcer serving the previous rule set until the next process
/// restart, and reloading without saving would lose the change on the next
/// reload. The function returns the total rule count the enforcer reports
/// after the reload so the caller can hand it back to the client.
async fn persist_and_reload(
    tools: &McpTools,
    rule_file: &GuardianRuleFile,
    path: &std::path::Path,
) -> Result<usize> {
    rule_file.save(path).map_err(|e| {
        IrvinError::internal(format!("Failed to save guardian rules: {}", e))
    })?;
    let handle = require_subsystem(&tools.context().guardian, "guardian")?;
    let count = handle.guardian.reload_rules().await.map_err(|e| {
        IrvinError::internal(format!("Guardian reload failed: {}", e))
    })?;
    Ok(count)
}

/// Validate content against the active rule set.
///
/// When `content` is provided it is validated in place; otherwise the file
/// at `file_path` is read from disk. The path is resolved through
/// [`resolve_path`] in both cases, so a traversal attempt fails before any
/// filesystem call, and an absolute path outside the workspace is rejected.
///
/// The response reports the violations in the order the enforcer returns
/// them, each with the rule id, severity, line number and suggested fix when
/// the rule declares one. When the enforcer runs with a code graph, each
/// violation inside a known symbol also carries `blast_radius` and
/// `impact_tier`; those fields are omitted when no graph is attached.
pub async fn validate(tools: &McpTools, args: &Value) -> Result<Value> {
    let handle = require_subsystem(&tools.context().guardian, "guardian")?;
    let file_path = require_string(args, "file_path")?;
    let resolved = resolve_path(tools, file_path)?;

    let content = match args.get("content").and_then(Value::as_str) {
        Some(c) => c.to_string(),
        None => tokio::fs::read_to_string(&resolved).await.map_err(|e| {
            IrvinError::storage(format!("Failed to read {}: {}", file_path, e))
        })?,
    };

    let violations = handle
        .guardian
        .enforcer()
        .evaluate_code(&resolved, &content)
        .await
        .map_err(|e| IrvinError::internal(format!("Guardian validation failed: {}", e)))?;

    Ok(json!({
        "file_path": file_path,
        "violation_count": violations.len(),
        "violations": violations.iter().map(violation_to_json).collect::<Vec<_>>(),
    }))
}

/// List every active rule.
///
/// Reports the rules declared in the YAML file and the ones learned from
/// memory separately, plus a total. The caller that only needs the count can
/// read `count`; a caller that wants to inspect the rules reads `rules`,
/// which concatenates both sources.
pub async fn list_rules(tools: &McpTools) -> Result<Value> {
    let handle = require_subsystem(&tools.context().guardian, "guardian")?;
    let enforcer = handle.guardian.enforcer();
    let yaml_rules = enforcer.yaml_rules();
    let learned_rules = enforcer.learned_rules();

    Ok(json!({
        "count": yaml_rules.len() + learned_rules.len(),
        "yaml_count": yaml_rules.len(),
        "learned_count": learned_rules.len(),
        "rules": yaml_rules.iter().chain(learned_rules.iter()).map(|r| json!({
            "id": r.id,
            "description": r.description,
            "severity": r.severity.to_string(),
            "file_glob": r.file_glob,
            "suggested_fix": r.suggested_fix,
        })).collect::<Vec<_>>(),
    }))
}

/// Create or replace a rule by id.
///
/// The regex is validated before anything touches disk, so a bad pattern
/// does not leave a partially-written YAML file. When a rule with the same
/// id already exists it is replaced in place; the response distinguishes a
/// creation from an update with the `operation` field.
///
/// `file_glob` is optional. Omitting it means the rule applies to every file
/// the enforcer evaluates.
pub async fn add_rule(tools: &McpTools, args: &Value) -> Result<Value> {
    let id = require_string(args, "id")?.to_string();
    let description = require_string(args, "description")?.to_string();
    let severity = normalize_severity(require_string(args, "severity")?)?;
    let pattern = require_string(args, "pattern")?.to_string();
    let file_glob = args.get("file_glob").and_then(Value::as_str).map(String::from);

    regex::Regex::new(&pattern).map_err(|e| {
        IrvinError::validation(format!("Invalid regex pattern: {}", e))
    })?;

    let (mut rule_file, path) = load_or_seed_rule_file(tools)?;
    let was_update = rule_file.rules.iter().any(|r| r.id == id);
    rule_file.rules.retain(|r| r.id != id);
    rule_file.rules.push(GuardianRuleEntry {
        id: id.clone(),
        description,
        severity,
        pattern: GuardianRulePattern::Regex { pattern },
        file_glob,
        suggested_fix: None,
        enabled: true,
    });

    let total = persist_and_reload(tools, &rule_file, &path).await?;

    Ok(json!({
        "id": id,
        "operation": if was_update { "updated" } else { "created" },
        "total_rules": total,
    }))
}

/// Remove a rule by id.
///
/// The response distinguishes a successful removal from a no-op on an id
/// that no rule carries, so the caller can detect a typo without a second
/// round trip. In both cases the response reports the current total rule
/// count so the caller can confirm the enforcer is in the expected state.
pub async fn remove_rule(tools: &McpTools, args: &Value) -> Result<Value> {
    let id = require_string(args, "id")?.to_string();

    let (mut rule_file, path) = load_or_seed_rule_file(tools)?;
    let before = rule_file.rules.len();
    rule_file.rules.retain(|r| r.id != id);
    let removed = before - rule_file.rules.len();

    if removed == 0 {
        let handle = require_subsystem(&tools.context().guardian, "guardian")?;
        let total = handle.guardian.enforcer().rule_count();
        return Ok(json!({
            "id": id,
            "removed": 0,
            "status": "not_found",
            "total_rules": total,
        }));
    }

    let total = persist_and_reload(tools, &rule_file, &path).await?;

    Ok(json!({
        "id": id,
        "removed": removed,
        "status": "removed",
        "total_rules": total,
    }))
}

/// Project a violation onto its wire representation.
///
/// `blast_radius` and `impact_tier` are omitted from the JSON when the
/// enforcer ran without a code graph. A client that only cares about rule
/// results sees the same shape it saw before, and a client that wants the
/// impact information sees two extra fields when they are available.
fn violation_to_json(v: &irvin_guardian::EnforcerViolation) -> Value {
    let mut payload = json!({
        "rule_id": v.rule_id,
        "severity": v.severity.to_string(),
        "message": v.message,
        "line": v.line,
        "suggested_fix": v.suggested_fix,
    });
    if let Some(radius) = v.blast_radius {
        payload["blast_radius"] = json!(radius);
    }
    if let Some(ref tier) = v.impact_tier {
        payload["impact_tier"] = json!(tier);
    }
    payload
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::McpToolsContext;
    use irvin_graph::parser::UniversalCodeParser;
    use irvin_inference::SentenceEmbedder;
    use irvin_memory::MemoryIndexer;
    use tempfile::TempDir;

    #[test]
    fn catalog_is_empty_when_disabled() {
        assert!(catalog(false).is_empty());
    }

    #[test]
    fn catalog_lists_all_four_guardian_tools() {
        let entries = catalog(true);
        let names: Vec<&str> = entries
            .iter()
            .filter_map(|v| v["name"].as_str())
            .collect();
        assert_eq!(names.len(), 4);
        for expected in [
            "guardian_validate",
            "guardian_list_rules",
            "guardian_add_rule",
            "guardian_remove_rule",
        ] {
            assert!(names.contains(&expected), "missing tool: {}", expected);
        }
    }

    #[test]
    fn every_catalog_entry_declares_an_object_input_schema() {
        for entry in catalog(true) {
            let name = entry["name"].as_str().expect("name");
            assert!(entry["inputSchema"].is_object(), "{} schema", name);
            assert_eq!(entry["inputSchema"]["type"], "object", "{} type", name);
        }
    }

    #[test]
    fn catalog_documents_severity_enum() {
        let entries = catalog(true);
        let add = entries
            .iter()
            .find(|v| v["name"] == "guardian_add_rule")
            .expect("guardian_add_rule in catalog");
        let values: Vec<&str> = add["inputSchema"]["properties"]["severity"]["enum"]
            .as_array()
            .expect("severity enum")
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert_eq!(values, vec!["info", "warning", "error"]);
    }

    #[test]
    fn add_rule_requires_four_fields() {
        let entries = catalog(true);
        let add = entries
            .iter()
            .find(|v| v["name"] == "guardian_add_rule")
            .expect("guardian_add_rule present");
        let mut required: Vec<&str> = add["inputSchema"]["required"]
            .as_array()
            .expect("required array")
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        required.sort_unstable();
        assert_eq!(required, vec!["description", "id", "pattern", "severity"]);
    }

    #[test]
    fn validate_requires_only_file_path() {
        let entries = catalog(true);
        let validate = entries
            .iter()
            .find(|v| v["name"] == "guardian_validate")
            .expect("guardian_validate present");
        let required: Vec<&str> = validate["inputSchema"]["required"]
            .as_array()
            .expect("required array")
            .iter()
            .filter_map(|v| v.as_str())
            .collect();
        assert_eq!(required, vec!["file_path"]);
    }

    #[test]
    fn normalize_severity_accepts_known_values() {
        assert_eq!(normalize_severity("error").expect("error"), "error");
        assert_eq!(normalize_severity("warning").expect("warning"), "warning");
        assert_eq!(normalize_severity("info").expect("info"), "info");
    }

    #[test]
    fn normalize_severity_is_case_insensitive() {
        assert_eq!(normalize_severity("ERROR").expect("ERROR"), "error");
        assert_eq!(normalize_severity("Warning").expect("Warning"), "warning");
        assert_eq!(normalize_severity("Info").expect("Info"), "info");
    }

    #[test]
    fn normalize_severity_rejects_unknown_values() {
        let err = normalize_severity("critical").expect_err("unknown severity");
        assert!(matches!(err, IrvinError::Validation { .. }));
        assert!(err.to_string().contains("critical"));
    }

    async fn make_guardian_tools(workspace: &std::path::Path) -> Option<McpTools> {
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let memory_indexer = Arc::new(MemoryIndexer::new_in_memory(embedder).await.ok()?);
        let parser = Arc::new(UniversalCodeParser::new().ok()?);
        let enforcer = Arc::new(irvin_guardian::RuleEnforcer::new(
            memory_indexer,
            parser,
            workspace.to_path_buf(),
        ));
        enforcer.load_rules().await.ok()?;
        let interceptor = Arc::new(irvin_guardian::GuardianInterceptor::new(enforcer));

        Some(McpTools::from_context(McpToolsContext {
            guardian: Some(GuardianHandle::new(interceptor)),
            workspace_path: Some(workspace.to_path_buf()),
            ..Default::default()
        }))
    }

    async fn tools_or_skip(workspace: &std::path::Path) -> Option<McpTools> {
        let tools = make_guardian_tools(workspace).await;
        if tools.is_none() {
            eprintln!("skipping: guardian parser unavailable in this environment");
        }
        tools
    }

    fn rule_ids(rules: &Value) -> Vec<String> {
        rules["rules"]
            .as_array()
            .expect("rules array")
            .iter()
            .filter_map(|rule| rule["id"].as_str().map(String::from))
            .collect()
    }

    #[tokio::test]
    async fn list_rules_requires_a_handle() {
        let tools = McpTools::from_context(McpToolsContext::default());
        let err = tools
            .dispatch("guardian_list_rules", &json!({}))
            .await
            .expect_err("missing handle must fail");
        assert!(matches!(err, IrvinError::Config { .. }));
    }

    #[tokio::test]
    async fn list_rules_seeds_the_workspace_file_from_embedded_defaults() {
        let dir = TempDir::new().expect("tempdir");
        let Some(tools) = tools_or_skip(dir.path()).await else {
            return;
        };

        let rules = tools
            .dispatch("guardian_list_rules", &json!({}))
            .await
            .expect("list_rules");
        let ids = rule_ids(&rules);
        assert!(
            ids.contains(&"no-unwrap".to_string()),
            "the embedded default rules must be loaded on first use, got {:?}",
            ids
        );
    }

    #[tokio::test]
    async fn add_rule_persists_and_appears_in_list() {
        let dir = TempDir::new().expect("tempdir");
        let Some(tools) = tools_or_skip(dir.path()).await else {
            return;
        };

        let out = tools
            .dispatch(
                "guardian_add_rule",
                &json!({
                    "id": "no-todo",
                    "description": "Reject TODO comments",
                    "severity": "warning",
                    "pattern": r"TODO",
                    "file_glob": "**/*.rs"
                }),
            )
            .await
            .expect("add_rule");
        assert_eq!(out["operation"], "created");
        assert!(out["total_rules"].as_u64().expect("total") > 0);

        let rules = tools
            .dispatch("guardian_list_rules", &json!({}))
            .await
            .expect("list_rules");
        let ids = rule_ids(&rules);
        assert!(ids.contains(&"no-todo".to_string()));
        assert!(
            ids.contains(&"no-unwrap".to_string()),
            "the embedded default rules must not be lost when a new rule is added"
        );
    }

    #[tokio::test]
    async fn add_rule_persists_the_file_glob_and_description() {
        let dir = TempDir::new().expect("tempdir");
        let Some(tools) = tools_or_skip(dir.path()).await else {
            return;
        };

        tools
            .dispatch(
                "guardian_add_rule",
                &json!({
                    "id": "globbed",
                    "description": "Only applies to Python",
                    "severity": "info",
                    "pattern": r"print\(",
                    "file_glob": "**/*.py",
                }),
            )
            .await
            .expect("add_rule");

        let rules = tools
            .dispatch("guardian_list_rules", &json!({}))
            .await
            .expect("list_rules");
        let entry = rules["rules"]
            .as_array()
            .expect("rules array")
            .iter()
            .find(|rule| rule["id"] == "globbed")
            .expect("rule present");
        assert_eq!(entry["description"], "Only applies to Python");
        assert_eq!(entry["file_glob"], "**/*.py");
        assert_eq!(entry["severity"], "info");
    }

    #[tokio::test]
    async fn add_rule_without_file_glob_leaves_it_unset() {
        let dir = TempDir::new().expect("tempdir");
        let Some(tools) = tools_or_skip(dir.path()).await else {
            return;
        };

        tools
            .dispatch(
                "guardian_add_rule",
                &json!({
                    "id": "global-rule",
                    "description": "Applies everywhere",
                    "severity": "warning",
                    "pattern": "forbidden",
                }),
            )
            .await
            .expect("add_rule");

        let rules = tools
            .dispatch("guardian_list_rules", &json!({}))
            .await
            .expect("list_rules");
        let entry = rules["rules"]
            .as_array()
            .expect("rules array")
            .iter()
            .find(|rule| rule["id"] == "global-rule")
            .expect("rule present");
        assert!(
            entry["file_glob"].is_null(),
            "file_glob must be absent when not provided, got {}",
            entry["file_glob"]
        );
    }

    #[tokio::test]
    async fn add_same_id_twice_reports_update_not_create() {
        let dir = TempDir::new().expect("tempdir");
        let Some(tools) = tools_or_skip(dir.path()).await else {
            return;
        };

        let first = tools
            .dispatch(
                "guardian_add_rule",
                &json!({
                    "id": "x",
                    "description": "first",
                    "severity": "warning",
                    "pattern": "foo",
                }),
            )
            .await
            .expect("first add");
        assert_eq!(first["operation"], "created");

        let second = tools
            .dispatch(
                "guardian_add_rule",
                &json!({
                    "id": "x",
                    "description": "second",
                    "severity": "error",
                    "pattern": "bar",
                }),
            )
            .await
            .expect("second add");
        assert_eq!(second["operation"], "updated");
    }

    #[tokio::test]
    async fn update_does_not_duplicate_the_rule() {
        let dir = TempDir::new().expect("tempdir");
        let Some(tools) = tools_or_skip(dir.path()).await else {
            return;
        };

        for severity in ["info", "warning", "error"] {
            tools
                .dispatch(
                    "guardian_add_rule",
                    &json!({
                        "id": "repeated",
                        "description": "repeated",
                        "severity": severity,
                        "pattern": "x",
                    }),
                )
                .await
                .expect("add");
        }

        let rules = tools
            .dispatch("guardian_list_rules", &json!({}))
            .await
            .expect("list_rules");
        let occurrences = rules["rules"]
            .as_array()
            .expect("rules array")
            .iter()
            .filter(|rule| rule["id"] == "repeated")
            .count();
        assert_eq!(occurrences, 1);
    }

    #[tokio::test]
    async fn remove_rule_deletes_it_from_the_file_and_the_enforcer() {
        let dir = TempDir::new().expect("tempdir");
        let Some(tools) = tools_or_skip(dir.path()).await else {
            return;
        };

        tools
            .dispatch(
                "guardian_add_rule",
                &json!({
                    "id": "temp-rule",
                    "description": "to be removed",
                    "severity": "info",
                    "pattern": "never-matches",
                }),
            )
            .await
            .expect("add");

        let removed = tools
            .dispatch("guardian_remove_rule", &json!({ "id": "temp-rule" }))
            .await
            .expect("remove");
        assert_eq!(removed["status"], "removed");
        assert_eq!(removed["removed"], 1);

        let rules = tools
            .dispatch("guardian_list_rules", &json!({}))
            .await
            .expect("list_rules");
        let ids = rule_ids(&rules);
        assert!(!ids.contains(&"temp-rule".to_string()));
    }

    #[tokio::test]
    async fn remove_unknown_rule_reports_not_found() {
        let dir = TempDir::new().expect("tempdir");
        let Some(tools) = tools_or_skip(dir.path()).await else {
            return;
        };

        let out = tools
            .dispatch("guardian_remove_rule", &json!({ "id": "ghost" }))
            .await
            .expect("remove unknown");
        assert_eq!(out["status"], "not_found");
        assert_eq!(out["removed"], 0);
        assert!(out["total_rules"].is_number());
    }

    #[tokio::test]
    async fn validate_flags_content_matching_a_custom_rule() {
        let dir = TempDir::new().expect("tempdir");
        let Some(tools) = tools_or_skip(dir.path()).await else {
            return;
        };

        tools
            .dispatch(
                "guardian_add_rule",
                &json!({
                    "id": "no-forbidden-word",
                    "description": "Reject the word 'forbidden'",
                    "severity": "error",
                    "pattern": "forbidden",
                }),
            )
            .await
            .expect("add");

        let out = tools
            .dispatch(
                "guardian_validate",
                &json!({
                    "file_path": "src/main.rs",
                    "content": "let x = 1;\n// forbidden thing\nlet y = 2;\n",
                }),
            )
            .await
            .expect("validate");
        assert_eq!(out["violation_count"], 1);
        assert_eq!(out["violations"][0]["rule_id"], "no-forbidden-word");
        assert_eq!(out["violations"][0]["severity"], "error");
        assert_eq!(out["violations"][0]["line"], 2);
    }

    #[tokio::test]
    async fn validate_reports_blast_radius_when_a_graph_is_attached() {
        use irvin_graph::parser::UniversalCodeParser;
        use irvin_graph::CodeGraph;
        use irvin_guardian::{GuardianInterceptor, RuleEnforcer};

        let dir = TempDir::new().expect("tempdir");
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let indexer = Arc::new(
            MemoryIndexer::new_in_memory(embedder)
                .await
                .expect("memory indexer"),
        );
        let Some(parser) = UniversalCodeParser::new().ok() else {
            return;
        };
        let graph = Arc::new(CodeGraph::default());
        let enforcer = Arc::new(
            RuleEnforcer::new(
                indexer,
                Arc::new(parser),
                dir.path().to_path_buf(),
            )
            .with_code_graph(Arc::clone(&graph)),
        );
        enforcer.load_rules().await.expect("load rules");
        let interceptor = Arc::new(GuardianInterceptor::new(enforcer));

        let tools = McpTools::from_context(McpToolsContext {
            guardian: Some(GuardianHandle::new(interceptor)),
            workspace_path: Some(dir.path().to_path_buf()),
            ..Default::default()
        });

        tools
            .dispatch(
                "guardian_add_rule",
                &json!({
                    "id": "no-forbidden",
                    "description": "no forbidden token",
                    "severity": "warning",
                    "pattern": "forbidden",
                }),
            )
            .await
            .expect("add rule");

        let out = tools
            .dispatch(
                "guardian_validate",
                &json!({
                    "file_path": "src/main.rs",
                    "content": "fn target() {\n    let x = \"forbidden\";\n}\n",
                }),
            )
            .await
            .expect("validate");

        assert_eq!(out["violation_count"], 1);
        let violation = &out["violations"][0];
        // The symbol is `target`, present in the parsed AST but not yet
        // present in the graph because the graph was never indexed. The
        // enforcer reports zero dependents rather than omitting the field,
        // which lets the client distinguish "graph attached, no dependents"
        // from "graph absent".
        assert!(violation["blast_radius"].is_number());
        assert_eq!(violation["blast_radius"], 0);
        assert_eq!(violation["impact_tier"], "low");
    }

    #[tokio::test]
    async fn validate_with_inline_content_does_not_read_from_disk() {
        let dir = TempDir::new().expect("tempdir");
        let Some(tools) = tools_or_skip(dir.path()).await else {
            return;
        };

        // The path does not exist on disk, but because content is provided
        // the resolver only needs to confirm it stays inside the workspace.
        let out = tools
            .dispatch(
                "guardian_validate",
                &json!({
                    "file_path": "does/not/exist.rs",
                    "content": "println!(\"hello\");\n",
                }),
            )
            .await
            .expect("validate with inline content");
        assert!(out["violation_count"].is_number());
    }

    #[tokio::test]
    async fn validate_without_content_reads_from_disk() {
        let dir = TempDir::new().expect("tempdir");
        let Some(tools) = tools_or_skip(dir.path()).await else {
            return;
        };

        tools
            .dispatch(
                "guardian_add_rule",
                &json!({
                    "id": "no-magic-number",
                    "description": "Reject the literal 42",
                    "severity": "warning",
                    "pattern": r"\b42\b",
                }),
            )
            .await
            .expect("add");

        std::fs::write(dir.path().join("check.rs"), "let answer = 42;\n")
            .expect("write fixture");

        let out = tools
            .dispatch("guardian_validate", &json!({ "file_path": "check.rs" }))
            .await
            .expect("validate");
        assert_eq!(out["violation_count"], 1);
    }

    #[tokio::test]
    async fn validate_on_a_missing_file_reports_a_storage_error() {
        let dir = TempDir::new().expect("tempdir");
        let Some(tools) = tools_or_skip(dir.path()).await else {
            return;
        };

        let err = tools
            .dispatch(
                "guardian_validate",
                &json!({ "file_path": "missing.rs" }),
            )
            .await
            .expect_err("missing file must fail");
        assert!(matches!(err, IrvinError::Storage { .. }));
    }

    #[tokio::test]
    async fn add_rule_rejects_invalid_regex() {
        let dir = TempDir::new().expect("tempdir");
        let Some(tools) = tools_or_skip(dir.path()).await else {
            return;
        };

        let err = tools
            .dispatch(
                "guardian_add_rule",
                &json!({
                    "id": "broken",
                    "description": "unclosed group",
                    "severity": "error",
                    "pattern": "(unclosed",
                }),
            )
            .await
            .expect_err("invalid regex must fail");
        assert!(matches!(err, IrvinError::Validation { .. }));
    }

    #[tokio::test]
    async fn add_rule_rejects_unknown_severity() {
        let dir = TempDir::new().expect("tempdir");
        let Some(tools) = tools_or_skip(dir.path()).await else {
            return;
        };

        let err = tools
            .dispatch(
                "guardian_add_rule",
                &json!({
                    "id": "x",
                    "description": "x",
                    "severity": "critical",
                    "pattern": "x",
                }),
            )
            .await
            .expect_err("unknown severity must fail");
        assert!(matches!(err, IrvinError::Validation { .. }));
    }

    #[tokio::test]
    async fn add_rule_rejects_extra_properties() {
        let dir = TempDir::new().expect("tempdir");
        let Some(tools) = tools_or_skip(dir.path()).await else {
            return;
        };

        let err = tools
            .dispatch(
                "guardian_add_rule",
                &json!({
                    "id": "x",
                    "description": "x",
                    "severity": "info",
                    "pattern": "x",
                    "enabled": false,
                }),
            )
            .await
            .expect_err("extra property must be rejected");
        let message = err.to_string();
        assert!(
            message.contains("Invalid arguments") || message.contains("additional"),
            "unexpected error: {}",
            message
        );
    }

    #[tokio::test]
    async fn validate_rejects_path_traversal() {
        let dir = TempDir::new().expect("tempdir");
        let Some(tools) = tools_or_skip(dir.path()).await else {
            return;
        };

        let err = tools
            .dispatch(
                "guardian_validate",
                &json!({ "file_path": "../../etc/passwd" }),
            )
            .await
            .expect_err("traversal must fail");
        assert!(matches!(err, IrvinError::Validation { .. }));
    }

    #[tokio::test]
    async fn validate_rejects_absolute_path_outside_workspace() {
        let dir = TempDir::new().expect("tempdir");
        let Some(tools) = tools_or_skip(dir.path()).await else {
            return;
        };

        let err = tools
            .dispatch("guardian_validate", &json!({ "file_path": "/etc/passwd" }))
            .await
            .expect_err("absolute path outside workspace must fail");
        assert!(matches!(err, IrvinError::Validation { .. }));
    }

    #[tokio::test]
    async fn validate_requires_a_workspace_when_content_is_absent() {
        // No workspace path and no content: the resolver has nowhere to
        // resolve against, so the call fails before touching the filesystem.
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let memory_indexer = MemoryIndexer::new_in_memory(embedder)
            .await
            .expect("memory indexer");
        let Some(parser) = UniversalCodeParser::new().ok() else {
            return;
        };
        let enforcer = Arc::new(irvin_guardian::RuleEnforcer::new(
            Arc::new(memory_indexer),
            Arc::new(parser),
            std::path::PathBuf::from("."),
        ));
        let interceptor = Arc::new(irvin_guardian::GuardianInterceptor::new(enforcer));
        let tools = McpTools::from_context(McpToolsContext {
            guardian: Some(GuardianHandle::new(interceptor)),
            ..Default::default()
        });

        let err = tools
            .dispatch("guardian_validate", &json!({ "file_path": "any.rs" }))
            .await
            .expect_err("missing workspace must fail");
        assert!(matches!(err, IrvinError::Config { .. }));
    }
}
