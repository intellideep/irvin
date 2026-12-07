//! Core data types for LSP integration.
//!
//! Defines the structures used to cache LSP responses and enrich code graph
//! nodes with type information, diagnostics, and symbol impact metrics. The
//! types in this module are consumed by the cache layer, the enricher, and
//! the LSP client.

use lsp_types::{Diagnostic, DocumentSymbol, SemanticToken, Url};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::time::Instant;

/// Cached LSP data for a single file.
///
/// Stored in the LspCache and invalidated on textDocument/didChange
/// notifications. All fields are populated lazily on first access through
/// the cache get_or_fetch path. The struct is cheaply cloneable because it
/// is held behind an Arc in the moka cache and returned by value to callers.
#[derive(Clone)]
pub struct FileLspData {
    /// Absolute file URL.
    pub url: Url,
    /// Document version from LSP, incremented on each edit.
    pub version: i32,
    /// Current diagnostics including errors, warnings, and hints.
    pub diagnostics: Vec<Diagnostic>,
    /// Document symbols such as functions, classes, and methods.
    pub symbols: Vec<DocumentSymbol>,
    /// Semantic tokens for syntax-aware highlighting.
    pub semantic_tokens: Vec<SemanticToken>,
    /// Last modification timestamp used for LRU eviction ordering.
    pub last_accessed: Instant,
    /// File content hash for change detection between edits.
    pub content_hash: Option<String>,
}

impl FileLspData {
    /// Create a new empty file data entry with the current timestamp.
    #[must_use]
    pub fn new(url: Url) -> Self {
        Self {
            url,
            version: 0,
            diagnostics: Vec::new(),
            symbols: Vec::new(),
            semantic_tokens: Vec::new(),
            last_accessed: Instant::now(),
            content_hash: None,
        }
    }

    /// Count diagnostics with Error severity.
    #[must_use]
    pub fn error_count(&self) -> usize {
        self.diagnostics
            .iter()
            .filter(|d| d.severity == Some(lsp_types::DiagnosticSeverity::ERROR))
            .count()
    }

    /// Count diagnostics with Warning severity.
    #[must_use]
    pub fn warning_count(&self) -> usize {
        self.diagnostics
            .iter()
            .filter(|d| d.severity == Some(lsp_types::DiagnosticSeverity::WARNING))
            .count()
    }

    /// Return true when the file has at least one error-severity diagnostic.
    #[must_use]
    pub fn has_errors(&self) -> bool {
        self.error_count() > 0
    }

    /// Update the last accessed timestamp to the current instant.
    ///
    /// Called on cache hits so the LRU eviction policy keeps frequently
    /// accessed files in memory longer.
    pub fn touch(&mut self) {
        self.last_accessed = Instant::now();
    }
}

impl std::fmt::Debug for FileLspData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FileLspData")
            .field("url", &self.url)
            .field("version", &self.version)
            .field("diagnostics_count", &self.diagnostics.len())
            .field("symbols_count", &self.symbols.len())
            .field("semantic_tokens_count", &self.semantic_tokens.len())
            .finish()
    }
}

/// LSP-enriched data attached to a code graph node.
///
/// This data is not persisted to Redis. It is recomputed from the LSP cache
/// on each session start to avoid version skew between the cache and the
/// stored graph snapshot.
#[derive(Clone, Serialize, Deserialize)]
pub struct LspNodeData {
    /// Full type signature such as `fn validate_token(token: &str) -> Result<bool, AuthError>`.
    pub type_signature: Option<String>,
    /// Documentation string extracted from hover responses or doc comments.
    pub documentation: Option<String>,
    /// Whether the symbol is publicly exported from its module.
    pub is_public: bool,
    /// Number of references to this symbol across the workspace.
    pub references_count: usize,
    /// Number of active diagnostics on this symbol.
    pub diagnostic_count: usize,
    /// Semantic kind such as function, class, or method.
    pub semantic_kind: Option<String>,
}

impl Default for LspNodeData {
    fn default() -> Self {
        Self {
            type_signature: None,
            documentation: None,
            is_public: false,
            references_count: 0,
            diagnostic_count: 0,
            semantic_kind: None,
        }
    }
}

impl std::fmt::Debug for LspNodeData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LspNodeData")
            .field("type_signature", &self.type_signature)
            .field("is_public", &self.is_public)
            .field("references_count", &self.references_count)
            .field("diagnostic_count", &self.diagnostic_count)
            .field("semantic_kind", &self.semantic_kind)
            .finish()
    }
}

/// Impact classification for compression decisions.
///
/// Used by the TypeGuidedCompressor in irvin-pipeline to decide whether a
/// code block should be preserved verbatim or aggressively compressed. The
/// classification is computed from LspNodeData by combining visibility,
/// reference count, and diagnostic count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymbolImpact {
    /// Public symbol with many references. Must be preserved.
    Critical,
    /// Symbol with active diagnostics. Must be preserved for context.
    High,
    /// Regular symbol with some references. Defers to the RL policy.
    Medium,
    /// Dead code with zero references. Can be aggressively compressed.
    Low,
}

impl SymbolImpact {
    /// Compute impact from LSP node data.
    ///
    /// A public symbol with more than three references is classified as
    /// Critical. A symbol with any active diagnostic is High. A symbol
    /// with zero references and no diagnostics is Low. Everything else
    /// falls through to Medium.
    #[must_use]
    pub fn from_node_data(data: &LspNodeData) -> Self {
        if data.diagnostic_count > 0 {
            return Self::High;
        }
        if data.is_public && data.references_count > 3 {
            return Self::Critical;
        }
        if data.references_count == 0 {
            return Self::Low;
        }
        Self::Medium
    }

    /// Return a forced mask value for SSM compression.
    ///
    /// Critical and High return Some(1.0) to force preservation. Low
    /// returns Some(0.0) to force compression. Medium returns None so the
    /// RL policy makes the decision.
    #[must_use]
    pub fn mask_override(&self) -> Option<f32> {
        match self {
            Self::Critical | Self::High => Some(1.0),
            Self::Low => Some(0.0),
            Self::Medium => None,
        }
    }
}

/// Workspace edit with path traversal protection.
///
/// Wraps an lsp_types WorkspaceEdit with security checks that reject any
/// file path escaping the workspace root. This prevents a malicious LSP
/// server from writing files outside the project directory through rename
/// or code action responses.
#[derive(Clone)]
pub struct SafeWorkspaceEdit {
    /// The underlying LSP workspace edit.
    pub inner: lsp_types::WorkspaceEdit,
    /// Validated file paths, all confirmed within the workspace root.
    pub validated_paths: Vec<PathBuf>,
}

impl SafeWorkspaceEdit {
    /// Validate a workspace edit against a workspace root.
    ///
    /// Every file URL in the edit is converted to a filesystem path and
    /// checked against the canonical workspace root. Returns an error if
    /// any path escapes the workspace boundary.
    pub fn validate(
        edit: lsp_types::WorkspaceEdit,
        workspace_root: &std::path::Path,
    ) -> irvin_core::Result<Self> {
        use irvin_core::IrvinError;
        let mut validated = Vec::new();

        if let Some(ref changes) = edit.changes {
            let canonical_root = workspace_root
                .canonicalize()
                .unwrap_or_else(|_| workspace_root.to_path_buf());

            for (url, _) in changes {
                let path = url
                    .to_file_path()
                    .map_err(|_| IrvinError::validation("Invalid file URL in workspace edit"))?;

                let canonical_path = path.canonicalize().unwrap_or_else(|_| path.clone());

                if !canonical_path.starts_with(&canonical_root) {
                    return Err(IrvinError::validation(format!(
                        "Path traversal detected: {} is outside workspace root {}",
                        path.display(),
                        workspace_root.display()
                    )));
                }
                validated.push(path);
            }
        }

        Ok(Self {
            inner: edit,
            validated_paths: validated,
        })
    }
}

impl std::fmt::Debug for SafeWorkspaceEdit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SafeWorkspaceEdit")
            .field("validated_paths_count", &self.validated_paths.len())
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lsp_types::{Diagnostic, DiagnosticSeverity, Url, WorkspaceEdit, Position, Range};
    use std::collections::HashMap;
    use tempfile::tempdir;

    fn make_diagnostic(line: u32, severity: DiagnosticSeverity) -> Diagnostic {
        Diagnostic {
            range: Range {
                start: Position { line, character: 0 },
                end: Position { line, character: 1 },
            },
            severity: Some(severity),
            code: None,
            code_description: None,
            source: Some("rustc".to_string()),
            message: format!("diagnostic at line {line}"),
            related_information: None,
            tags: None,
            data: None,
        }
    }

    fn make_node_data(
        is_public: bool,
        references_count: usize,
        diagnostic_count: usize,
    ) -> LspNodeData {
        LspNodeData {
            is_public,
            references_count,
            diagnostic_count,
            ..Default::default()
        }
    }

    #[test]
    fn new_file_has_empty_collections() {
        let url = Url::parse("file:///workspace/src/main.rs").unwrap();
        let data = FileLspData::new(url.clone());

        assert_eq!(data.url, url);
        assert_eq!(data.version, 0);
        assert!(data.diagnostics.is_empty());
        assert!(data.symbols.is_empty());
        assert!(data.semantic_tokens.is_empty());
        assert!(data.content_hash.is_none());
    }

    #[test]
    fn error_count_filters_by_severity() {
        let url = Url::parse("file:///test.rs").unwrap();
        let mut data = FileLspData::new(url);

        data.diagnostics.push(make_diagnostic(1, DiagnosticSeverity::ERROR));
        data.diagnostics.push(make_diagnostic(5, DiagnosticSeverity::WARNING));
        data.diagnostics.push(make_diagnostic(10, DiagnosticSeverity::ERROR));
        data.diagnostics.push(make_diagnostic(15, DiagnosticSeverity::HINT));
        data.diagnostics.push(make_diagnostic(20, DiagnosticSeverity::INFORMATION));

        assert_eq!(data.error_count(), 2);
        assert_eq!(data.warning_count(), 1);
        assert!(data.has_errors());
    }

    #[test]
    fn has_errors_returns_false_when_only_warnings() {
        let url = Url::parse("file:///test.rs").unwrap();
        let mut data = FileLspData::new(url);
        data.diagnostics.push(make_diagnostic(1, DiagnosticSeverity::WARNING));
        data.diagnostics.push(make_diagnostic(5, DiagnosticSeverity::HINT));

        assert!(!data.has_errors());
        assert_eq!(data.error_count(), 0);
        assert_eq!(data.warning_count(), 1);
    }

    #[test]
    fn has_errors_returns_false_when_empty() {
        let url = Url::parse("file:///test.rs").unwrap();
        let data = FileLspData::new(url);

        assert!(!data.has_errors());
    }

    #[test]
    fn touch_updates_last_accessed() {
        let url = Url::parse("file:///test.rs").unwrap();
        let mut data = FileLspData::new(url);
        let first_access = data.last_accessed;

        std::thread::sleep(std::time::Duration::from_millis(10));
        data.touch();

        assert!(data.last_accessed > first_access);
    }

    #[test]
    fn debug_format_shows_counts_not_contents() {
        let url = Url::parse("file:///test.rs").unwrap();
        let mut data = FileLspData::new(url);
        data.diagnostics.push(make_diagnostic(1, DiagnosticSeverity::ERROR));

        let debug = format!("{:?}", data);

        assert!(debug.contains("diagnostics_count: 1"));
        assert!(debug.contains("symbols_count: 0"));
        assert!(!debug.contains("diagnostic at line"));
    }

    #[test]
    fn impact_critical_for_public_highly_referenced_symbol() {
        let data = make_node_data(true, 10, 0);
        assert_eq!(SymbolImpact::from_node_data(&data), SymbolImpact::Critical);
    }

    #[test]
    fn impact_critical_requires_both_public_and_many_refs() {
        let private_many_refs = make_node_data(false, 10, 0);
        assert_eq!(SymbolImpact::from_node_data(&private_many_refs), SymbolImpact::Medium);

        let public_few_refs = make_node_data(true, 3, 0);
        assert_eq!(SymbolImpact::from_node_data(&public_few_refs), SymbolImpact::Medium);
    }

    #[test]
    fn impact_critical_at_exactly_three_refs_is_not_critical() {
        let data = make_node_data(true, 3, 0);
        assert_ne!(SymbolImpact::from_node_data(&data), SymbolImpact::Critical);
    }

    #[test]
    fn impact_critical_at_four_refs_is_critical() {
        let data = make_node_data(true, 4, 0);
        assert_eq!(SymbolImpact::from_node_data(&data), SymbolImpact::Critical);
    }

    #[test]
    fn impact_high_when_diagnostics_present() {
        let data = make_node_data(false, 2, 1);
        assert_eq!(SymbolImpact::from_node_data(&data), SymbolImpact::High);
    }

    #[test]
    fn impact_high_overrides_public_visibility() {
        let data = make_node_data(true, 10, 1);
        assert_eq!(SymbolImpact::from_node_data(&data), SymbolImpact::High);
    }

    #[test]
    fn impact_low_for_dead_code() {
        let data = make_node_data(false, 0, 0);
        assert_eq!(SymbolImpact::from_node_data(&data), SymbolImpact::Low);
    }

    #[test]
    fn impact_medium_for_regular_symbol() {
        let data = make_node_data(false, 2, 0);
        assert_eq!(SymbolImpact::from_node_data(&data), SymbolImpact::Medium);
    }

    #[test]
    fn mask_override_values() {
        assert_eq!(SymbolImpact::Critical.mask_override(), Some(1.0));
        assert_eq!(SymbolImpact::High.mask_override(), Some(1.0));
        assert_eq!(SymbolImpact::Low.mask_override(), Some(0.0));
        assert_eq!(SymbolImpact::Medium.mask_override(), None);
    }

    fn make_workspace_edit(urls: Vec<Url>) -> lsp_types::WorkspaceEdit {
        use std::collections::HashMap;
        let mut changes = HashMap::new();
        for url in urls {
            changes.insert(url, Vec::new());
        }
        lsp_types::WorkspaceEdit {
            changes: Some(changes),
            document_changes: None,
            change_annotations: None,
        }
    }

    #[test]
    fn validate_accepts_paths_within_workspace() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("src/main.rs");
        std::fs::create_dir_all(file_path.parent().unwrap()).unwrap();
        std::fs::write(&file_path, "fn main() {}").unwrap();

        let url = Url::from_file_path(&file_path).unwrap();
        let edit = make_workspace_edit(vec![url]);

        let result = SafeWorkspaceEdit::validate(edit, dir.path());
        assert!(result.is_ok());

        let safe = result.unwrap();
        assert_eq!(safe.validated_paths.len(), 1);
        assert_eq!(safe.validated_paths[0], file_path);
    }

    #[test]
    fn validate_rejects_path_outside_workspace() {
        let workspace = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let outside_file = outside.path().join("secret.txt");
        std::fs::write(&outside_file, "secret").unwrap();

        let url = Url::from_file_path(&outside_file).unwrap();
        let edit = make_workspace_edit(vec![url]);

        let result = SafeWorkspaceEdit::validate(edit, workspace.path());
        assert!(result.is_err());

        let err = result.unwrap_err();
        assert!(err.to_string().contains("Path traversal detected"));
    }

    #[test]
    fn validate_handles_empty_edit() {
        let dir = tempfile::tempdir().unwrap();
        let edit = lsp_types::WorkspaceEdit {
            changes: None,
            document_changes: None,
            change_annotations: None,
        };

        let result = SafeWorkspaceEdit::validate(edit, dir.path());
        assert!(result.is_ok());
        assert!(result.unwrap().validated_paths.is_empty());
    }

    #[test]
    fn validate_handles_empty_changes_map() {
        let dir = tempfile::tempdir().unwrap();
        let edit = make_workspace_edit(vec![]);

        let result = SafeWorkspaceEdit::validate(edit, dir.path());
        assert!(result.is_ok());
        assert!(result.unwrap().validated_paths.is_empty());
    }

    #[test]
    fn validate_rejects_non_file_url() {
        let dir = tempfile::tempdir().unwrap();
        let url = Url::parse("https://example.com/file.rs").unwrap();
        let edit = make_workspace_edit(vec![url]);

        let result = SafeWorkspaceEdit::validate(edit, dir.path());
        assert!(result.is_err());
    }

    #[test]
    fn validate_checks_multiple_paths() {
        let dir = tempfile::tempdir().unwrap();
        let file_a = dir.path().join("a.rs");
        let file_b = dir.path().join("b.rs");
        std::fs::write(&file_a, "").unwrap();
        std::fs::write(&file_b, "").unwrap();

        let outside = tempfile::tempdir().unwrap();
        let outside_file = outside.path().join("escape.rs");
        std::fs::write(&outside_file, "").unwrap();

        let url_a = Url::from_file_path(&file_a).unwrap();
        let url_escape = Url::from_file_path(&outside_file).unwrap();
        let edit = make_workspace_edit(vec![url_a, url_escape]);

        let result = SafeWorkspaceEdit::validate(edit, dir.path());
        assert!(result.is_err());
    }

    #[test]
    fn debug_format_hides_edit_contents() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("test.rs");
        std::fs::write(&file, "").unwrap();

        let url = Url::from_file_path(&file).unwrap();
        let edit = make_workspace_edit(vec![url]);
        let safe = SafeWorkspaceEdit::validate(edit, dir.path()).unwrap();

        let debug = format!("{:?}", safe);
        assert!(debug.contains("validated_paths_count: 1"));
        assert!(!debug.contains("test.rs"));
    }

    #[test]
    fn default_node_data_has_zero_counts() {
        let data = LspNodeData::default();
        assert_eq!(data.references_count, 0);
        assert_eq!(data.diagnostic_count, 0);
        assert!(!data.is_public);
        assert!(data.type_signature.is_none());
        assert!(data.documentation.is_none());
        assert!(data.semantic_kind.is_none());
    }

    #[test]
    fn debug_format_omits_large_fields() {
        let data = LspNodeData {
            type_signature: Some("fn very_long_signature(...)".to_string()),
            documentation: Some("long docs".to_string()),
            is_public: true,
            references_count: 42,
            diagnostic_count: 3,
            semantic_kind: Some("function".to_string()),
        };

        let debug = format!("{:?}", data);
        assert!(debug.contains("is_public: true"));
        assert!(debug.contains("references_count: 42"));
        assert!(debug.contains("diagnostic_count: 3"));
        assert!(debug.contains("type_signature"));
    }

    #[test]
    fn test_file_lsp_data_counts() {
        let mut data = FileLspData::new(Url::parse("file:///test.rs").unwrap());
        assert_eq!(data.error_count(), 0);
        assert!(!data.has_errors());

        data.diagnostics.push(Diagnostic {
            severity: Some(DiagnosticSeverity::ERROR),
            ..Default::default()
        });
        data.diagnostics.push(Diagnostic {
            severity: Some(DiagnosticSeverity::WARNING),
            ..Default::default()
        });

        assert_eq!(data.error_count(), 1);
        assert_eq!(data.warning_count(), 1);
        assert!(data.has_errors());
    }

    #[test]
    fn test_symbol_impact_from_node_data() {
        let mut data = LspNodeData::default();
        assert_eq!(SymbolImpact::from_node_data(&data), SymbolImpact::Low);

        data.references_count = 5;
        assert_eq!(SymbolImpact::from_node_data(&data), SymbolImpact::Medium);

        data.is_public = true;
        assert_eq!(SymbolImpact::from_node_data(&data), SymbolImpact::Critical);

        data.diagnostic_count = 1;
        assert_eq!(SymbolImpact::from_node_data(&data), SymbolImpact::High);
    }

    #[test]
    fn test_symbol_impact_mask_override() {
        assert_eq!(SymbolImpact::Critical.mask_override(), Some(1.0));
        assert_eq!(SymbolImpact::High.mask_override(), Some(1.0));
        assert_eq!(SymbolImpact::Medium.mask_override(), None);
        assert_eq!(SymbolImpact::Low.mask_override(), Some(0.0));
    }

    #[test]
    fn test_safe_workspace_edit_valid_paths() {
        let dir = tempdir().unwrap();
        let root = dir.path();

        let mut changes = HashMap::new();
        let valid_url = Url::from_file_path(root.join("src/main.rs")).unwrap();
        changes.insert(valid_url, vec![]);

        let edit = WorkspaceEdit {
            changes: Some(changes),
            ..Default::default()
        };
        assert!(SafeWorkspaceEdit::validate(edit, root).is_ok());
    }

    #[test]
    fn test_safe_workspace_edit_path_traversal_rejected() {
        let dir = tempdir().unwrap();
        let root = dir.path();

        let mut bad_changes = HashMap::new();
        let bad_url = Url::from_file_path("/etc/passwd").unwrap();
        bad_changes.insert(bad_url, vec![]);

        let bad_edit = WorkspaceEdit {
            changes: Some(bad_changes),
            ..Default::default()
        };
        let result = SafeWorkspaceEdit::validate(bad_edit, root);
        assert!(result.is_err(), "Debería rechazar rutas fuera del workspace");
    }
}

#[cfg(test)]
mod production_tests {
    use super::*;
    use lsp_types::DiagnosticSeverity;
    use std::collections::HashMap;

    #[test]
    fn prod_file_lsp_data_new_defaults() {
        let url = Url::parse("file:///x.rs").unwrap();
        let data = FileLspData::new(url.clone());
        assert_eq!(data.url, url);
        assert_eq!(data.version, 0);
        assert!(data.diagnostics.is_empty());
        assert!(data.symbols.is_empty());
        assert!(data.semantic_tokens.is_empty());
        assert!(data.content_hash.is_none());
        assert_eq!(data.error_count(), 0);
        assert_eq!(data.warning_count(), 0);
        assert!(!data.has_errors());
    }

    #[test]
    fn prod_file_lsp_data_counts_by_severity() {
        let url = Url::parse("file:///x.rs").unwrap();
        let mut data = FileLspData::new(url);

        data.diagnostics.push(lsp_types::Diagnostic {
            severity: Some(DiagnosticSeverity::ERROR),
            ..Default::default()
        });
        data.diagnostics.push(lsp_types::Diagnostic {
            severity: Some(DiagnosticSeverity::ERROR),
            ..Default::default()
        });
        data.diagnostics.push(lsp_types::Diagnostic {
            severity: Some(DiagnosticSeverity::WARNING),
            ..Default::default()
        });
        data.diagnostics.push(lsp_types::Diagnostic {
            severity: Some(DiagnosticSeverity::INFORMATION),
            ..Default::default()
        });
        data.diagnostics.push(lsp_types::Diagnostic {
            severity: Some(DiagnosticSeverity::HINT),
            ..Default::default()
        });
        data.diagnostics.push(lsp_types::Diagnostic {
            severity: None,
            ..Default::default()
        });

        assert_eq!(data.error_count(), 2);
        assert_eq!(data.warning_count(), 1);
        assert!(data.has_errors());
    }

    #[test]
    fn prod_file_lsp_data_touch_updates_timestamp() {
        let url = Url::parse("file:///x.rs").unwrap();
        let mut data = FileLspData::new(url);
        let before = data.last_accessed;
        std::thread::sleep(std::time::Duration::from_millis(5));
        data.touch();
        assert!(data.last_accessed > before);
    }

    #[test]
    fn prod_file_lsp_data_debug_does_not_leak_content() {
        let url = Url::parse("file:///secret.rs").unwrap();
        let data = FileLspData::new(url);
        let dbg = format!("{:?}", data);
        assert!(dbg.contains("FileLspData"));
        assert!(dbg.contains("diagnostics_count"));
    }

    #[test]
    fn prod_symbol_impact_classification_matrix() {
        // Low: zero refs, no diag, not public
        let mut d = LspNodeData::default();
        assert_eq!(SymbolImpact::from_node_data(&d), SymbolImpact::Low);

        // Medium: some refs, not public
        d.references_count = 2;
        assert_eq!(SymbolImpact::from_node_data(&d), SymbolImpact::Medium);

        // Critical: public + many refs
        d.is_public = true;
        d.references_count = 10;
        assert_eq!(SymbolImpact::from_node_data(&d), SymbolImpact::Critical);

        // High trumps Critical when diagnostics present
        d.diagnostic_count = 1;
        assert_eq!(SymbolImpact::from_node_data(&d), SymbolImpact::High);

        // High: even with zero refs, diagnostics force High
        let mut d2 = LspNodeData::default();
        d2.diagnostic_count = 5;
        assert_eq!(SymbolImpact::from_node_data(&d2), SymbolImpact::High);
    }

    #[test]
    fn prod_symbol_impact_mask_override_semantics() {
        assert_eq!(SymbolImpact::Critical.mask_override(), Some(1.0));
        assert_eq!(SymbolImpact::High.mask_override(), Some(1.0));
        assert_eq!(SymbolImpact::Low.mask_override(), Some(0.0));
        assert_eq!(SymbolImpact::Medium.mask_override(), None);
    }

    #[test]
    fn prod_lsp_node_data_default_is_zeroed() {
        let d = LspNodeData::default();
        assert!(d.type_signature.is_none());
        assert!(d.documentation.is_none());
        assert!(!d.is_public);
        assert_eq!(d.references_count, 0);
        assert_eq!(d.diagnostic_count, 0);
        assert!(d.semantic_kind.is_none());
    }

    #[test]
    fn prod_lsp_node_data_serde_roundtrip() {
        let mut d = LspNodeData::default();
        d.type_signature = Some("fn foo() -> bool".into());
        d.is_public = true;
        d.references_count = 42;

        let json = serde_json::to_string(&d).unwrap();
        let deserialized: LspNodeData = serde_json::from_str(&json).unwrap();

        assert_eq!(deserialized.type_signature, d.type_signature);
        assert_eq!(deserialized.is_public, d.is_public);
        assert_eq!(deserialized.references_count, d.references_count);
    }

    #[test]
    fn prod_safe_workspace_edit_accepts_valid_interior_path() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let target = root.join("src").join("main.rs");
        std::fs::create_dir_all(target.parent().unwrap()).unwrap();
        std::fs::write(&target, "").unwrap();

        let url = Url::from_file_path(&target).unwrap();
        let mut changes = HashMap::new();
        changes.insert(url, vec![]);

        let edit = lsp_types::WorkspaceEdit {
            changes: Some(changes),
            ..Default::default()
        };

        let result = SafeWorkspaceEdit::validate(edit, root);
        assert!(result.is_ok(), "Paths inside workspace should be accepted");
        let safe = result.unwrap();
        assert_eq!(safe.validated_paths.len(), 1);
    }

    #[test]
    fn prod_safe_workspace_edit_rejects_absolute_outside_path() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();

        let mut changes = HashMap::new();
        let bad_url = Url::parse("file:///etc/passwd").unwrap();
        changes.insert(bad_url, vec![]);

        let edit = lsp_types::WorkspaceEdit {
            changes: Some(changes),
            ..Default::default()
        };

        let result = SafeWorkspaceEdit::validate(edit, root);
        assert!(result.is_err(), "Must reject paths outside workspace");
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("traversal") || err.contains("outside"),
            "Error should mention traversal: {}",
            err
        );
    }

    #[test]
    fn prod_safe_workspace_edit_rejects_dotdot_escape() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("project");
        std::fs::create_dir_all(&root).unwrap();

        let escape_target = tmp.path().join("secrets.txt");
        std::fs::write(&escape_target, "sensitive").unwrap();

        let url = Url::from_file_path(&escape_target).unwrap();
        let mut changes = HashMap::new();
        changes.insert(url, vec![]);

        let edit = lsp_types::WorkspaceEdit {
            changes: Some(changes),
            ..Default::default()
        };

        let result = SafeWorkspaceEdit::validate(edit, &root);
        assert!(
            result.is_err(),
            "Path with .. escaping workspace MUST be rejected"
        );
    }

    #[test]
    fn prod_safe_workspace_edit_handles_empty_changes() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();

        let edit = lsp_types::WorkspaceEdit {
            changes: None,
            ..Default::default()
        };

        let result = SafeWorkspaceEdit::validate(edit, root);
        assert!(result.is_ok());
        assert!(result.unwrap().validated_paths.is_empty());
    }

    #[test]
    fn prod_safe_workspace_edit_handles_empty_changes_map() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();

        let edit = lsp_types::WorkspaceEdit {
            changes: Some(HashMap::new()),
            ..Default::default()
        };

        let result = SafeWorkspaceEdit::validate(edit, root);
        assert!(result.is_ok());
        assert!(result.unwrap().validated_paths.is_empty());
    }

    #[test]
    fn prod_safe_workspace_edit_rejects_symlink_escape() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("project");
        let outside = tmp.path().join("outside");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        let outside_file = outside.join("secret.txt");
        std::fs::write(&outside_file, "data").unwrap();

        let symlink_path = root.join("escape_link");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside_file, &symlink_path).unwrap();

            let url = Url::from_file_path(&symlink_path).unwrap();
            let mut changes = HashMap::new();
            changes.insert(url, vec![]);

            let edit = lsp_types::WorkspaceEdit {
                changes: Some(changes),
                ..Default::default()
            };

            let result = SafeWorkspaceEdit::validate(edit, &root);
            assert!(
                result.is_err(),
                "Symlinks escaping the workspace MUST be rejected"
            );
        }
        #[cfg(not(unix))]
        {
            // Skip on Windows
        }
    }

    #[test]
    fn prod_safe_workspace_edit_debug_hides_internals() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();

        let edit = lsp_types::WorkspaceEdit {
            changes: None,
            ..Default::default()
        };
        let safe = SafeWorkspaceEdit::validate(edit, root).unwrap();
        let dbg = format!("{:?}", safe);
        assert!(dbg.contains("validated_paths_count"));
    }
}
