//! On-disk YAML definitions for Guardian rules.
//!
//! The rules file lives at `.irvin/guardian_rules.yaml` inside the
//! workspace. It is versioned alongside the code and can be reviewed in
//! pull requests like any other configuration. The file is parsed by
//! `GuardianRuleFile::load` and written back by `GuardianRuleFile::save`.
//! The embedded default template is returned by `default_rules_template`
//! for callers that want to scaffold a new workspace or restore the
//! standard safety net after a user has cleared the file.
//!
//! File globs in this file are matched by the `glob-match` crate, which
//! follows the standard shell convention: `*` matches any sequence of
//! characters except the path separator, and `**` matches zero or more
//! directory levels. A pattern like `*.rs` therefore only matches files
//! at the workspace root, while `**/*.rs` matches files at any depth
//! including the root. The template uses the recursive form so that the
//! standard rules apply to the whole tree.
//!
//! The `max_file_lines` constraint was added to close a gap between the
//! compiler, which already knew how to build a file level limit matcher,
//! and the YAML schema, which could not express it. The default template
//! ships with a `max-file-lines` rule that uses it so the feature is
//! exercised end to end from a fresh install.

use irvin_core::{IrvinError, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Top level structure of the Guardian rules YAML file.
///
/// The `version` field is reserved for forward compatibility. The
/// current loader accepts any version number without validating it, and
/// callers that need to migrate older files should compare the version
/// against their own known set before invoking `load`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuardianRuleFile {
    /// Schema version of the file. Currently always `1`.
    pub version: u32,
    /// Ordered list of rule definitions.
    pub rules: Vec<GuardianRuleEntry>,
}

/// A single rule entry as declared in the YAML rules file.
///
/// Only `id`, `description`, `severity` and `pattern` are required. A
/// rule without an explicit `file_glob` applies to every file that the
/// enforcer evaluates. A rule with `enabled: false` is parsed but skipped
/// during compilation, which lets users keep a rule in the file for
/// documentation purposes without activating it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GuardianRuleEntry {
    /// Unique identifier for the rule within the file.
    pub id: String,
    /// Human readable description shown in violation reports.
    pub description: String,
    /// Severity label as a string, one of "error", "warning" or "info".
    pub severity: String,
    /// The pattern to evaluate, either a regex or an AST constraint.
    pub pattern: GuardianRulePattern,
    /// Optional glob that scopes the rule to a subset of files.
    #[serde(default)]
    pub file_glob: Option<String>,
    /// Optional text suggesting how to fix a violation.
    #[serde(default)]
    pub suggested_fix: Option<String>,
    /// Whether the rule participates in evaluation. Defaults to true.
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_true() -> bool {
    true
}

/// Discriminated union for the two pattern types accepted by a rule.
///
/// The `type` field in the YAML selects the variant. A regex pattern is
/// matched against individual lines. An AST pattern carries a tree-sitter
/// query and an optional numeric constraint; the enforcer currently uses
/// only the constraint and ignores the query text, so the query serves as
/// documentation of intent rather than as an active filter.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum GuardianRulePattern {
    /// A regular expression matched against each added line.
    #[serde(rename = "regex")]
    Regex {
        /// The regular expression source string.
        pattern: String,
    },
    /// A structural pattern carrying a tree-sitter query and an
    /// optional numeric constraint.
    #[serde(rename = "ast")]
    Ast {
        /// Tree-sitter query string describing the structural pattern.
        query: String,
        /// Programming language identifier the query was authored for.
        language: String,
        /// Optional numeric constraint applied after the query match.
        constraint: Option<AstConstraintEntry>,
    },
}

/// Numeric constraints available to AST rules.
///
/// `MaxLines` limits the span of a single function. `MaxMethods` limits
/// the number of method declarations inside a class. `MaxFileLines`
/// limits the total number of lines in the file and is the only
/// constraint that does not require parsing, though it is exposed through
/// the AST pattern for consistency with the other limits.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum AstConstraintEntry {
    /// Maximum span allowed for a single function.
    #[serde(rename = "max_lines")]
    MaxLines {
        /// Maximum number of lines allowed.
        max: usize,
    },
    /// Maximum number of method declarations allowed per class.
    #[serde(rename = "max_methods")]
    MaxMethods {
        /// Maximum number of methods allowed.
        max: usize,
    },
    /// Maximum number of lines allowed in a file.
    #[serde(rename = "max_file_lines")]
    MaxFileLines {
        /// Maximum number of lines allowed.
        max: usize,
    },
}

impl GuardianRuleFile {
    /// Loads and parses a rules file from disk.
    ///
    /// A missing file surfaces as a storage error so that callers can
    /// distinguish it from a syntactically broken file and fall back to
    /// the embedded defaults when appropriate.
    pub fn load(path: &Path) -> Result<Self> {
        let content = std::fs::read_to_string(path).map_err(|e| {
            IrvinError::storage(format!(
                "Failed to read rules file {}: {}",
                path.display(),
                e
            ))
        })?;
        serde_yaml::from_str(&content)
            .map_err(|e| IrvinError::config(format!("Invalid YAML in rules file: {}", e)))
    }

    /// Serializes the rules file and writes it to disk.
    ///
    /// Parent directories are created if they do not exist. The write is
    /// performed in place rather than through a temporary file because
    /// the caller is expected to hold the workspace lock during the
    /// operation, which is what the SDK does when it appends a rule
    /// interactively.
    pub fn save(&self, path: &Path) -> Result<()> {
        let content = serde_yaml::to_string(self).map_err(|e| {
            IrvinError::internal(format!("Failed to serialize rules: {}", e))
        })?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| {
                IrvinError::storage(format!("Failed to create rules directory: {}", e))
            })?;
        }
        std::fs::write(path, content)
            .map_err(|e| IrvinError::storage(format!("Failed to write rules file: {}", e)))?;
        Ok(())
    }

    /// Returns the canonical path for the workspace rules file.
    pub fn default_path(workspace: &Path) -> PathBuf {
        workspace.join(".irvin").join("guardian_rules.yaml")
    }
}

/// Returns the embedded template that ships with the crate.
///
/// The template is installed into a workspace the first time the
/// guardian runs without an existing rules file. It is also the source
/// of truth for the `load_rules` fallback path in the enforcer, so any
/// change here immediately becomes the default behaviour for workspaces
/// that have not customized their rules.
///
/// Globs use the plain `*.rs` form because `glob-match` treats `*` as
/// crossing path separators. The recursive `**/` prefix would require at
/// least one separator before the filename and would drop root level
/// files like `build.rs`.
pub fn default_rules_template() -> String {
    r#"# Irvin Guardian Rules
# Versionable via Git. Auditable in PRs.
# Docs: https://irvin.ai/docs/guardian
#
# File globs follow the shell convention: `*` does not cross path
# separators, while `**` matches zero or more directories. Use "**/*.rs"
# to match files at any depth, including the workspace root.
version: 1
rules:
  - id: no-unwrap
    description: "Avoid .unwrap() in production code"
    severity: error
    pattern:
      type: regex
      pattern: '\.unwrap\(\)'
    file_glob: "**/*.rs"
    suggested_fix: "Use ? operator or match expression"

  - id: no-println-prod
    description: "Use tracing macros instead of println!"
    severity: warning
    pattern:
      type: regex
      pattern: 'println!\('
    file_glob: "**/*.rs"
    suggested_fix: "Replace with tracing::info! or tracing::debug!"

  - id: max-function-lines
    description: "Functions should not exceed 50 lines"
    severity: warning
    pattern:
      type: ast
      query: "(function_item) @func"
      language: rust
      constraint:
        type: max_lines
        max: 50

  - id: max-file-lines
    description: "Source files should not exceed 1000 lines"
    severity: warning
    pattern:
      type: ast
      query: "(source_file) @root"
      language: rust
      constraint:
        type: max_file_lines
        max: 1000

  - id: no-hardcoded-secrets
    description: "Detect potential hardcoded secrets"
    severity: error
    pattern:
      type: regex
      pattern: '(?i)(api[_-]?key|secret|password|token)\s*[:=]\s*["\x27][A-Za-z0-9+/=]{16,}'
    file_glob: "**/*.{py,js,ts,rs,go,java}"
    suggested_fix: "Use environment variables or a secrets manager"

  - id: unsafe-without-safety
    description: "unsafe block without a // SAFETY comment"
    severity: error
    pattern:
      type: regex
      pattern: '^\s*unsafe\s'
    file_glob: "**/*.rs"
    suggested_fix: "Add a // SAFETY: comment justifying the unsafe block"

  - id: sql-injection-risk
    description: "SQL query built by string concatenation or format!"
    severity: error
    pattern:
      type: regex
      pattern: '(?i)(SELECT|INSERT|UPDATE|DELETE).*(\+|\{\})'
    file_glob: "**/*.{rs,py,js,ts,go,java}"
    suggested_fix: "Use parameterized queries instead of string interpolation"

  - id: command-injection-risk
    description: "Shell command built from dynamic input"
    severity: error
    pattern:
      type: regex
      pattern: 'Command::new\(.*\).*(format!|\+)'
    file_glob: "**/*.rs"
    suggested_fix: "Pass arguments as a vector, do not build the command string"
"#
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use tempfile::TempDir;

    fn parse_template() -> GuardianRuleFile {
        serde_yaml::from_str(&default_rules_template())
            .expect("embedded template must parse")
    }

    fn matches(pattern: &str, path: &str) -> bool {
        glob_match::glob_match(pattern, path)
    }

    #[test]
    fn embedded_template_parses() {
        let file = parse_template();
        assert_eq!(file.version, 1);
        assert!(!file.rules.is_empty());
    }

    #[test]
    fn every_template_rule_has_id_and_description() {
        let file = parse_template();
        for rule in &file.rules {
            assert!(!rule.id.is_empty(), "rule id must not be empty");
            assert!(
                !rule.description.is_empty(),
                "rule {} is missing a description",
                rule.id
            );
        }
    }

    #[test]
    fn every_template_rule_has_a_recognised_severity() {
        let file = parse_template();
        for rule in &file.rules {
            assert!(
                matches!(rule.severity.as_str(), "error" | "warning" | "info"),
                "rule {} has unexpected severity '{}'",
                rule.id,
                rule.severity
            );
        }
    }

    #[test]
    fn template_rule_ids_are_unique() {
        let file = parse_template();
        let mut seen = HashSet::new();
        for rule in &file.rules {
            assert!(
                seen.insert(rule.id.clone()),
                "duplicate rule id in template: {}",
                rule.id
            );
        }
    }

    #[test]
    fn plain_glob_only_matches_workspace_root() {
        // glob-match follows the shell convention: `*` does not cross
        // path separators. A plain `*.rs` pattern matches files at the
        // workspace root but misses everything inside subdirectories.
        let cases = [
            ("*.rs", "main.rs", true),
            ("*.rs", "src/main.rs", false),
            ("*.rs", "/home/user/project/src/main.rs", false),
            ("*.rs", "crates/foo/src/lib.rs", false),
            ("*.rs", "main.py", false),
            ("*.{py,js,ts,rs,go,java}", "app.py", true),
            ("*.{py,js,ts,rs,go,java}", "src/app.py", false),
        ];
        for (pattern, path, expected) in cases {
            assert_eq!(
                matches(pattern, path),
                expected,
                "glob '{}' on '{}'",
                pattern,
                path
            );
        }
    }

    #[test]
    fn recursive_glob_matches_files_at_any_depth() {
        // The `**/` prefix matches zero or more directory levels, so it
        // includes the workspace root as well. This is why the template
        // uses the recursive form.
        let cases = [
            ("**/*.rs", "build.rs", true),
            ("**/*.rs", "main.rs", true),
            ("**/*.rs", "src/main.rs", true),
            ("**/*.rs", "/home/user/project/src/main.rs", true),
            ("**/*.rs", "crates/foo/src/lib.rs", true),
            ("**/*.{py,js,ts,rs,go,java}", "app.py", true),
            ("**/*.{py,js,ts,rs,go,java}", "a/b/c/script.ts", true),
            ("**/*.{py,js,ts,rs,go,java}", "src/readme.md", false),
        ];
        for (pattern, path, expected) in cases {
            assert_eq!(
                matches(pattern, path),
                expected,
                "glob '{}' on '{}'",
                pattern,
                path
            );
        }
    }

    #[test]
    fn ast_rules_without_glob_apply_everywhere() {
        let file = parse_template();
        let ast_rule = file
            .rules
            .iter()
            .find(|r| r.id == "max-function-lines")
            .expect("template must contain the function line rule");
        assert!(ast_rule.file_glob.is_none());

        let file_line_rule = file
            .rules
            .iter()
            .find(|r| r.id == "max-file-lines")
            .expect("template must contain the file line rule");
        assert!(file_line_rule.file_glob.is_none());
    }

    #[test]
    fn round_trip_preserves_content() {
        let original = parse_template();
        let yaml = serde_yaml::to_string(&original).expect("serialize");
        let back: GuardianRuleFile = serde_yaml::from_str(&yaml).expect("deserialize");
        assert_eq!(back.version, original.version);
        assert_eq!(back.rules.len(), original.rules.len());
        for (a, b) in original.rules.iter().zip(back.rules.iter()) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.severity, b.severity);
            assert_eq!(a.file_glob, b.file_glob);
        }
    }

    #[test]
    fn save_and_load_round_trip_on_disk() {
        let dir = TempDir::new().unwrap();
        let path = GuardianRuleFile::default_path(dir.path());

        let file = parse_template();
        file.save(&path).expect("save");

        let loaded = GuardianRuleFile::load(&path).expect("load");
        assert_eq!(loaded.version, file.version);
        assert_eq!(loaded.rules.len(), file.rules.len());
    }

    #[test]
    fn save_creates_missing_parent_directories() {
        let dir = TempDir::new().unwrap();
        let path = dir
            .path()
            .join("nested")
            .join("dir")
            .join("rules.yaml");
        let file = parse_template();
        file.save(&path).expect("save");
        assert!(path.exists());
    }

    #[test]
    fn load_reports_missing_file_as_storage_error() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("missing.yaml");
        let err = GuardianRuleFile::load(&path).expect_err("missing file must error");
        assert_eq!(err.category(), "storage");
    }

    #[test]
    fn load_reports_invalid_yaml_as_config_error() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("broken.yaml");
        std::fs::write(&path, "version: 1\nrules: [not-a-list").unwrap();
        let err = GuardianRuleFile::load(&path).expect_err("invalid YAML must error");
        assert_eq!(err.category(), "config");
    }

    #[test]
    fn default_path_is_under_irvin_directory() {
        let workspace = Path::new("/tmp/workspace");
        let path = GuardianRuleFile::default_path(workspace);
        assert_eq!(
            path,
            PathBuf::from("/tmp/workspace/.irvin/guardian_rules.yaml")
        );
    }

    #[test]
    fn disabled_rule_is_preserved_through_serialization() {
        let yaml = r#"
version: 1
rules:
  - id: disabled-rule
    description: "kept for reference"
    severity: warning
    enabled: false
    pattern:
      type: regex
      pattern: 'TODO'
"#;
        let file: GuardianRuleFile = serde_yaml::from_str(yaml).unwrap();
        assert!(!file.rules[0].enabled);

        let serialized = serde_yaml::to_string(&file).unwrap();
        let back: GuardianRuleFile = serde_yaml::from_str(&serialized).unwrap();
        assert!(!back.rules[0].enabled);
    }

    #[test]
    fn missing_optional_fields_default_correctly() {
        let yaml = r#"
version: 1
rules:
  - id: minimal
    description: "only required fields"
    severity: info
    pattern:
      type: regex
      pattern: 'foo'
"#;
        let file: GuardianRuleFile = serde_yaml::from_str(yaml).unwrap();
        let rule = &file.rules[0];
        assert!(rule.file_glob.is_none());
        assert!(rule.suggested_fix.is_none());
        assert!(rule.enabled);
    }

    #[test]
    fn function_line_constraint_parses_from_yaml() {
        let yaml = r#"
version: 1
rules:
  - id: capped
    description: "cap the function size"
    severity: warning
    pattern:
      type: ast
      query: "(function_item) @func"
      language: rust
      constraint:
        type: max_lines
        max: 42
"#;
        let file: GuardianRuleFile = serde_yaml::from_str(yaml).unwrap();
        match &file.rules[0].pattern {
            GuardianRulePattern::Ast {
                constraint: Some(AstConstraintEntry::MaxLines { max }),
                ..
            } => assert_eq!(*max, 42),
            other => panic!("unexpected pattern: {:?}", other),
        }
    }

    #[test]
    fn class_method_constraint_parses_from_yaml() {
        let yaml = r#"
version: 1
rules:
  - id: capped-methods
    description: "cap the method count"
    severity: warning
    pattern:
      type: ast
      query: "(class_declaration) @cls"
      language: rust
      constraint:
        type: max_methods
        max: 10
"#;
        let file: GuardianRuleFile = serde_yaml::from_str(yaml).unwrap();
        match &file.rules[0].pattern {
            GuardianRulePattern::Ast {
                constraint: Some(AstConstraintEntry::MaxMethods { max }),
                ..
            } => assert_eq!(*max, 10),
            other => panic!("unexpected pattern: {:?}", other),
        }
    }

    #[test]
    fn file_line_constraint_parses_from_yaml() {
        let yaml = r#"
version: 1
rules:
  - id: file-size-cap
    description: "cap file length"
    severity: warning
    pattern:
      type: ast
      query: "(source_file) @root"
      language: rust
      constraint:
        type: max_file_lines
        max: 1000
"#;
        let file: GuardianRuleFile = serde_yaml::from_str(yaml).unwrap();
        match &file.rules[0].pattern {
            GuardianRulePattern::Ast {
                constraint: Some(AstConstraintEntry::MaxFileLines { max }),
                ..
            } => assert_eq!(*max, 1000),
            other => panic!("unexpected pattern: {:?}", other),
        }
    }

    #[test]
    fn template_file_line_rule_uses_file_constraint() {
        let file = parse_template();
        let rule = file
            .rules
            .iter()
            .find(|r| r.id == "max-file-lines")
            .expect("template must contain max-file-lines");
        match &rule.pattern {
            GuardianRulePattern::Ast {
                constraint: Some(AstConstraintEntry::MaxFileLines { max }),
                ..
            } => assert_eq!(*max, 1000),
            other => panic!("max-file-lines must use MaxFileLines, got {:?}", other),
        }
    }

    #[test]
    fn empty_rules_list_parses() {
        let yaml = "version: 1\nrules: []\n";
        let file: GuardianRuleFile = serde_yaml::from_str(yaml).unwrap();
        assert!(file.rules.is_empty());
    }

    #[test]
    fn load_handles_non_ascii_content() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("rules.yaml");
        let yaml = r#"
version: 1
rules:
  - id: accented
    description: "Descripción con acentos y ñ"
    severity: warning
    pattern:
      type: regex
      pattern: 'ñ'
"#;
        std::fs::write(&path, yaml).unwrap();
        let file = GuardianRuleFile::load(&path).unwrap();
        assert_eq!(file.rules[0].description, "Descripción con acentos y ñ");
    }

    #[test]
    fn save_overwrites_existing_file() {
        let dir = TempDir::new().unwrap();
        let path = GuardianRuleFile::default_path(dir.path());
        let file = parse_template();
        file.save(&path).unwrap();

        let mut smaller = file.clone();
        smaller.rules.truncate(1);
        smaller.save(&path).unwrap();

        let reloaded = GuardianRuleFile::load(&path).unwrap();
        assert_eq!(reloaded.rules.len(), 1);
    }

    #[test]
    fn unknown_extra_fields_are_ignored() {
        let yaml = r#"
version: 1
rules:
  - id: annotated
    description: "with an extra note"
    severity: warning
    extra_note: "this is ignored"
    pattern:
      type: regex
      pattern: 'foo'
"#;
        let file: GuardianRuleFile = serde_yaml::from_str(yaml).unwrap();
        assert_eq!(file.rules[0].id, "annotated");
    }

    #[test]
    fn template_can_be_saved_and_reloaded_without_loss() {
        let original = parse_template();
        let dir = TempDir::new().unwrap();
        let path = GuardianRuleFile::default_path(dir.path());
        original.save(&path).unwrap();
        let reloaded = GuardianRuleFile::load(&path).unwrap();

        assert_eq!(reloaded.rules.len(), original.rules.len());
        for (a, b) in original.rules.iter().zip(reloaded.rules.iter()) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.severity, b.severity);
            assert_eq!(a.file_glob, b.file_glob);
            assert_eq!(a.enabled, b.enabled);
        }
    }

    #[test]
    fn load_rejects_non_utf8_file() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("binary.yaml");
        std::fs::write(&path, &[0xFF_u8, 0xFE, 0xFD, 0xFC]).unwrap();
        let err = GuardianRuleFile::load(&path).expect_err("non-utf8 must error");
        assert_eq!(err.category(), "storage");
    }

    #[test]
    fn template_uses_recursive_glob_for_all_scoped_rules() {
        let file = parse_template();
        for rule in &file.rules {
            if let Some(glob) = &rule.file_glob {
                assert!(
                    glob.starts_with("**/"),
                    "rule '{}' has non-recursive glob '{}'",
                    rule.id,
                    glob
                );
            }
        }
    }

    #[test]
    fn template_has_expected_rule_count() {
        let file = parse_template();
        assert_eq!(file.rules.len(), 8);
    }

    #[test]
    fn loader_accepts_any_version_number() {
        let yaml = "version: 99\nrules: []\n";
        let file: GuardianRuleFile = serde_yaml::from_str(yaml).unwrap();
        assert_eq!(file.version, 99);
    }

    #[test]
    fn ast_pattern_round_trips_through_yaml() {
        let original = parse_template();
        let yaml = serde_yaml::to_string(&original).expect("serialize");
        let back: GuardianRuleFile = serde_yaml::from_str(&yaml).expect("deserialize");

        let original_ast = original
            .rules
            .iter()
            .find(|r| r.id == "max-function-lines")
            .expect("template must contain max-function-lines");
        let back_ast = back
            .rules
            .iter()
            .find(|r| r.id == "max-function-lines")
            .expect("round trip must preserve the ast rule");

        match (&original_ast.pattern, &back_ast.pattern) {
            (
                GuardianRulePattern::Ast {
                    language: l1,
                    constraint: Some(AstConstraintEntry::MaxLines { max: m1 }),
                    ..
                },
                GuardianRulePattern::Ast {
                    language: l2,
                    constraint: Some(AstConstraintEntry::MaxLines { max: m2 }),
                    ..
                },
            ) => {
                assert_eq!(l1, l2);
                assert_eq!(m1, m2);
            }
            _ => panic!("ast rule did not round trip"),
        }
    }

    #[test]
    fn template_rule_descriptions_are_unique() {
        let file = parse_template();
        let mut seen = std::collections::HashSet::new();
        for rule in &file.rules {
            assert!(
                seen.insert(&rule.description),
                "duplicate description in template: {}",
                rule.description
            );
        }
    }

    #[test]
    fn template_severity_distribution_is_sane() {
        let file = parse_template();
        let errors = file.rules.iter().filter(|r| r.severity == "error").count();
        let warnings = file.rules.iter().filter(|r| r.severity == "warning").count();
        assert!(errors >= 4, "expected at least four error rules");
        assert!(warnings >= 2, "expected at least two warning rules");
    }
}
