//! Language-server-protocol types shared across the Irvin workspace.
//!
//! This module holds the minimal set of data structures that irvin-core needs
//! in order to express code intelligence without depending on the full
//! lsp-types crate. It covers three concerns. The first is LspNodeData, the
//! optional enrichment that the LSP layer attaches to a CodeNode before the
//! graph feeds the compression pipeline. Every field is optional or defaulted
//! so that nodes parsed by tree-sitter alone remain valid. The second is
//! SymbolImpact, the coarse classification used by the TypeGuidedCompressor
//! and the risk engine when deciding whether a symbol should be preserved,
//! deferred to the reinforcement-learning policy, or aggressively compressed.
//! The third is the diagnostic and workspace-edit surface used by the diff
//! validator and the write pipeline to decide whether a proposed change is
//! safe to apply before the working tree is touched.
//!
//! None of these types depend on an active LSP server. They describe what the
//! LSP layer observed so that downstream subsystems can act on those
//! observations without re-querying the servers.

use serde::{Deserialize, Serialize};

/// LSP-enriched data attached to a [`crate::CodeNode`].
///
/// This data is not persisted to Redis. It is recomputed from the LSP cache
/// at every session start so that stale signatures from an older workspace
/// snapshot can never leak into a running session.
///
/// All fields are Option<T> or default valued. A node that was produced by
/// the tree-sitter parser without any LSP server available still deserializes
/// cleanly and reports `is_enriched() == false`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct LspNodeData {
    /// Full type signature, for example
    /// `fn validate_token(token: &str) -> Result<bool, AuthError>`.
    pub type_signature: Option<String>,
    /// Documentation string extracted from hover or from doc comments.
    pub documentation: Option<String>,
    /// True when the symbol is publicly exported by its module.
    pub is_public: bool,
    /// Number of references across the whole workspace.
    pub references_count: usize,
    /// Number of active diagnostics (errors and warnings) on this symbol.
    pub diagnostic_count: usize,
    /// Semantic kind reported by the LSP layer, for example function or class.
    pub semantic_kind: Option<String>,
}

impl LspNodeData {
    /// Creates an empty value representing a node that has not been enriched.
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    /// Returns true when any LSP-derived field carries information.
    ///
    /// A node is considered enriched when it has a type signature, some
    /// documentation, at least one reference, at least one diagnostic, or is
    /// publicly exported. The semantic kind is deliberately ignored here
    /// because it is derived from the tree-sitter entity type rather than
    /// from the language server.
    #[must_use]
    pub fn is_enriched(&self) -> bool {
        self.type_signature.is_some()
            || self.documentation.is_some()
            || self.references_count > 0
            || self.diagnostic_count > 0
            || self.is_public
    }

    /// Computes the impact classification that downstream compressors use.
    #[must_use]
    pub fn impact(&self) -> SymbolImpact {
        SymbolImpact::from_node_data(self)
    }
}

/// Impact classification for compression decisions.
///
/// The TypeGuidedCompressor reads this classification together with the
/// reinforcement-learning policy to decide whether a block must be preserved
/// verbatim, deferred to the policy, or aggressively compressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SymbolImpact {
    /// A public symbol with many references. It must be preserved.
    Critical,
    /// A symbol with active diagnostics. It must be preserved so the
    /// downstream model can see the errors and reason about them.
    High,
    /// A regular symbol. The reinforcement-learning policy decides.
    Medium,
    /// Dead code with no references and no public visibility. It can be
    /// aggressively compressed.
    Low,
}

impl SymbolImpact {
    /// Computes the impact from the LSP node data.
    ///
    /// The rules are evaluated in order. A public symbol with more than three
    /// references is critical. Otherwise, any diagnostic promotes the symbol
    /// to high. A non-public symbol with zero references is low. Anything
    /// else falls back to medium.
    #[must_use]
    pub fn from_node_data(data: &LspNodeData) -> Self {
        if data.is_public && data.references_count > 3 {
            return Self::Critical;
        }
        if data.diagnostic_count > 0 {
            return Self::High;
        }
        if data.references_count == 0 && !data.is_public {
            return Self::Low;
        }
        Self::Medium
    }

    /// Returns the mask override that the SSM compressor must apply.
    ///
    /// Critical and high impact symbols return `Some(1.0)` to force
    /// preservation, low impact symbols return `Some(0.0)` to force
    /// compression, and medium impact symbols return `None` so that the
    /// reinforcement-learning policy decides.
    #[must_use]
    pub fn mask_override(&self) -> Option<f32> {
        match self {
            Self::Critical | Self::High => Some(1.0),
            Self::Low => Some(0.0),
            Self::Medium => None,
        }
    }

    /// Returns the lowercase label used in logs, telemetry, and prompts.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Critical => "critical",
            Self::High => "high",
            Self::Medium => "medium",
            Self::Low => "low",
        }
    }
}

impl std::fmt::Display for SymbolImpact {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Result of validating a diff against the LSP diagnostics produced by the
/// language servers that are active in the workspace.
///
/// The diff validator populates this report and the write pipeline reads it
/// to decide whether a change should be applied, rejected, or sent through
/// the healer before the file reaches the working tree.
#[derive(Debug, Clone, Default)]
pub struct DiffValidationReport {
    /// Errors that the diff introduces and that were not present before.
    pub new_errors: Vec<LspDiagnostic>,
    /// Warnings that the diff introduces and that were not present before.
    pub new_warnings: Vec<LspDiagnostic>,
    /// Errors that were present before the diff and disappear after it.
    pub resolved_errors: Vec<LspDiagnostic>,
    /// Suggested auto-fix produced by an LSP code action, if any.
    pub suggested_fix: Option<String>,
    /// True when the diff does not introduce any new error.
    pub is_safe: bool,
}

impl DiffValidationReport {
    /// Creates a report describing a safe diff with no diagnostics.
    #[must_use]
    pub fn safe() -> Self {
        Self {
            is_safe: true,
            ..Default::default()
        }
    }

    /// Creates a report describing a diff that introduces the given errors.
    #[must_use]
    pub fn with_errors(errors: Vec<LspDiagnostic>) -> Self {
        Self {
            new_errors: errors,
            is_safe: false,
            ..Default::default()
        }
    }

    /// Renders a multi-line summary suitable for terminal output.
    #[must_use]
    pub fn format_display(&self) -> String {
        let mut out = String::new();
        if self.is_safe {
            out.push_str("✓ Diff validation passed\n");
            if !self.resolved_errors.is_empty() {
                out.push_str(&format!(
                    "  Fixed {} error(s)\n",
                    self.resolved_errors.len()
                ));
            }
        } else {
            out.push_str(&format!(
                "✗ Diff introduces {} error(s):\n",
                self.new_errors.len()
            ));
            for err in &self.new_errors {
                out.push_str(&format!(
                    "  Line {}: {}\n",
                    err.line.saturating_add(1),
                    err.message
                ));
            }
            if let Some(ref fix) = self.suggested_fix {
                out.push_str(&format!("\nSuggested fix:\n{}\n", fix));
            }
        }
        out
    }

    /// Returns true when the report carries at least one new error.
    ///
    /// This is the signal used by the write pipeline to decide whether the
    /// healer must be invoked before the change is accepted.
    #[must_use]
    pub fn has_critical_errors(&self) -> bool {
        !self.new_errors.is_empty()
    }
}

/// Minimal representation of an LSP diagnostic.
///
/// This mirrors the parts of `lsp_types::Diagnostic` that Irvin actually
/// consumes, which keeps irvin-core free of the full lsp-types dependency
/// while still letting callers reason about severity, position, and code.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct LspDiagnostic {
    /// Zero-indexed line number.
    pub line: u32,
    /// Zero-indexed column.
    pub column: u32,
    /// Severity. One means error, two means warning, three means information,
    /// and four means hint. Zero is treated as an unset diagnostic.
    pub severity: u8,
    /// Human-readable message.
    pub message: String,
    /// Optional diagnostic code such as `E0308`.
    pub code: Option<String>,
    /// Optional source such as `rust-analyzer` or `pyright`.
    pub source: Option<String>,
}

impl LspDiagnostic {
    /// Returns true when the severity is error.
    #[must_use]
    pub fn is_error(&self) -> bool {
        self.severity == 1
    }

    /// Returns true when the severity is warning.
    #[must_use]
    pub fn is_warning(&self) -> bool {
        self.severity == 2
    }
}

/// A workspace edit together with the list of paths that survived validation.
///
/// The write pipeline never trusts a rename or a multi-file edit coming from
/// an LSP server until every target path has been checked to live inside the
/// workspace. This structure is the value that leaves that check.
#[derive(Debug, Clone, Default)]
pub struct SafeWorkspaceEdit {
    /// Per-file text edits.
    pub changes: Vec<FileTextEdit>,
    /// Paths that were confirmed to live inside the workspace root.
    pub validated_paths: Vec<std::path::PathBuf>,
}

/// The set of text edits that target a single file.
#[derive(Debug, Clone, Default)]
pub struct FileTextEdit {
    /// Absolute path to the file.
    pub path: std::path::PathBuf,
    /// Edits to apply in the order they are listed.
    pub edits: Vec<TextEdit>,
}

/// A single text replacement expressed as a range and the new text.
#[derive(Debug, Clone, Default)]
pub struct TextEdit {
    /// Zero-indexed start line.
    pub start_line: u32,
    /// Zero-indexed start column.
    pub start_col: u32,
    /// Zero-indexed end line.
    pub end_line: u32,
    /// Zero-indexed end column.
    pub end_col: u32,
    /// Replacement text.
    pub new_text: String,
}

impl SafeWorkspaceEdit {
    /// Validates every target path against the workspace root.
    ///
    /// Paths that cannot be canonicalized, for example because the file does
    /// not exist yet, are compared lexically against the canonical root. Any
    /// path that resolves outside the root causes the call to fail with a
    /// validation error so the caller can abort the edit before it is
    /// applied.
    pub fn validate(
        changes: Vec<FileTextEdit>,
        workspace_root: &std::path::Path,
    ) -> crate::Result<Self> {
        use crate::IrvinError;
        let canonical_root = workspace_root
            .canonicalize()
            .unwrap_or_else(|_| workspace_root.to_path_buf());
        let mut validated = Vec::with_capacity(changes.len());

        for change in &changes {
            if change
                .path
                .components()
                .any(|c| matches!(c, std::path::Component::ParentDir))
            {
                return Err(IrvinError::validation(format!(
                    "Path traversal detected: {} contains parent directory components",
                    change.path.display()
                )));
            }

            let canonical_path = change
                .path
                .canonicalize()
                .unwrap_or_else(|_| change.path.clone());

            if !canonical_path.starts_with(&canonical_root) {
                return Err(IrvinError::validation(format!(
                    "Path traversal detected: {} is outside workspace root {}",
                    change.path.display(),
                    workspace_root.display()
                )));
            }
            validated.push(change.path.clone());
        }

        Ok(Self {
            changes,
            validated_paths: validated,
        })
    }

    /// Returns the total number of edits across every file.
    #[must_use]
    pub fn total_edits(&self) -> usize {
        self.changes.iter().map(|c| c.edits.len()).sum()
    }

    /// Returns the list of paths that passed validation.
    #[must_use]
    pub fn affected_files(&self) -> &[std::path::PathBuf] {
        &self.validated_paths
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use tempfile::TempDir;

    fn diagnostic_at(line: u32, message: &str) -> LspDiagnostic {
        LspDiagnostic {
            line,
            column: 0,
            severity: 1,
            message: message.to_string(),
            code: None,
            source: None,
        }
    }

    fn file_edit(path: PathBuf, edit_count: usize) -> FileTextEdit {
        FileTextEdit {
            path,
            edits: (0..edit_count).map(|_| TextEdit::default()).collect(),
        }
    }

    #[test]
    fn lsp_node_data_default_reports_no_enrichment() {
        let data = LspNodeData::default();
        assert!(!data.is_enriched());
        assert_eq!(data.impact(), SymbolImpact::Low);
    }

    #[test]
    fn lsp_node_data_empty_matches_default() {
        let data = LspNodeData::empty();
        assert_eq!(data, LspNodeData::default());
    }

    #[test]
    fn lsp_node_data_signature_marks_enriched() {
        let data = LspNodeData {
            type_signature: Some("fn a()".into()),
            ..Default::default()
        };
        assert!(data.is_enriched());
    }

    #[test]
    fn lsp_node_data_documentation_marks_enriched() {
        let data = LspNodeData {
            documentation: Some("does things".into()),
            ..Default::default()
        };
        assert!(data.is_enriched());
    }

    #[test]
    fn lsp_node_data_references_mark_enriched() {
        let data = LspNodeData {
            references_count: 1,
            ..Default::default()
        };
        assert!(data.is_enriched());
    }

    #[test]
    fn lsp_node_data_diagnostics_mark_enriched() {
        let data = LspNodeData {
            diagnostic_count: 1,
            ..Default::default()
        };
        assert!(data.is_enriched());
    }

    #[test]
    fn lsp_node_data_public_marker_alone_marks_enriched() {
        let data = LspNodeData {
            is_public: true,
            ..Default::default()
        };
        assert!(data.is_enriched());
    }

    #[test]
    fn lsp_node_data_semantic_kind_alone_does_not_mark_enriched() {
        // semantic_kind is derived from the tree-sitter entity type, not from
        // an LSP server, so it must not flip the enrichment flag on its own.
        let data = LspNodeData {
            semantic_kind: Some("function".into()),
            ..Default::default()
        };
        assert!(!data.is_enriched());
    }

    #[test]
    fn lsp_node_data_serde_roundtrip_preserves_every_field() {
        let original = LspNodeData {
            type_signature: Some("fn a() -> u32".into()),
            documentation: Some("docs".into()),
            is_public: true,
            references_count: 7,
            diagnostic_count: 2,
            semantic_kind: Some("function".into()),
        };
        let encoded = serde_json::to_string(&original).unwrap();
        let decoded: LspNodeData = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, original);
    }

    #[test]
    fn symbol_impact_critical_requires_public_and_more_than_three_refs() {
        let data = LspNodeData {
            is_public: true,
            references_count: 2,
            diagnostic_count: 1,
            ..Default::default()
        };
        assert_eq!(SymbolImpact::from_node_data(&data), SymbolImpact::High);
    }

    #[test]
    fn symbol_impact_boundary_at_three_refs_is_not_critical() {
        let data = LspNodeData {
            is_public: true,
            references_count: 3,
            ..Default::default()
        };
        assert_eq!(SymbolImpact::from_node_data(&data), SymbolImpact::Medium);
    }

    #[test]
    fn symbol_impact_private_high_ref_count_is_not_critical() {
        let data = LspNodeData {
            is_public: false,
            references_count: 100,
            ..Default::default()
        };
        assert_eq!(SymbolImpact::from_node_data(&data), SymbolImpact::Medium);
    }

    #[test]
    fn symbol_impact_diagnostic_promotes_public_symbol_to_high() {
        let data = LspNodeData {
            is_public: true,
            references_count: 2,
            diagnostic_count: 1,
            ..Default::default()
        };
        assert_eq!(SymbolImpact::from_node_data(&data), SymbolImpact::High);
    }

    #[test]
    fn symbol_impact_diagnostic_promotes_private_symbol_to_high() {
        let data = LspNodeData {
            is_public: false,
            references_count: 2,
            diagnostic_count: 1,
            ..Default::default()
        };
        assert_eq!(SymbolImpact::from_node_data(&data), SymbolImpact::High);
    }

    #[test]
    fn symbol_impact_private_with_no_references_is_low() {
        let data = LspNodeData {
            is_public: false,
            references_count: 0,
            diagnostic_count: 0,
            ..Default::default()
        };
        assert_eq!(SymbolImpact::from_node_data(&data), SymbolImpact::Low);
    }

    #[test]
    fn symbol_impact_public_with_no_references_is_medium() {
        let data = LspNodeData {
            is_public: true,
            references_count: 0,
            ..Default::default()
        };
        assert_eq!(SymbolImpact::from_node_data(&data), SymbolImpact::Medium);
    }

    #[test]
    fn symbol_impact_private_with_references_is_medium() {
        let data = LspNodeData {
            is_public: false,
            references_count: 1,
            ..Default::default()
        };
        assert_eq!(SymbolImpact::from_node_data(&data), SymbolImpact::Medium);
    }

    #[test]
    fn symbol_impact_mask_override_table() {
        assert_eq!(SymbolImpact::Critical.mask_override(), Some(1.0));
        assert_eq!(SymbolImpact::High.mask_override(), Some(1.0));
        assert_eq!(SymbolImpact::Medium.mask_override(), None);
        assert_eq!(SymbolImpact::Low.mask_override(), Some(0.0));
    }

    #[test]
    fn symbol_impact_as_str_and_display_match() {
        for (impact, label) in [
            (SymbolImpact::Critical, "critical"),
            (SymbolImpact::High, "high"),
            (SymbolImpact::Medium, "medium"),
            (SymbolImpact::Low, "low"),
        ] {
            assert_eq!(impact.as_str(), label);
            assert_eq!(format!("{impact}"), label);
        }
    }

    #[test]
    fn symbol_impact_serde_roundtrip() {
        for impact in [
            SymbolImpact::Critical,
            SymbolImpact::High,
            SymbolImpact::Medium,
            SymbolImpact::Low,
        ] {
            let encoded = serde_json::to_string(&impact).unwrap();
            let decoded: SymbolImpact = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, impact);
        }
    }

    #[test]
    fn lsp_diagnostic_severity_helpers_are_exhaustive() {
        let error = LspDiagnostic {
            severity: 1,
            ..Default::default()
        };
        assert!(error.is_error());
        assert!(!error.is_warning());

        let warning = LspDiagnostic {
            severity: 2,
            ..Default::default()
        };
        assert!(!warning.is_error());
        assert!(warning.is_warning());

        let hint = LspDiagnostic {
            severity: 4,
            ..Default::default()
        };
        assert!(!hint.is_error());
        assert!(!hint.is_warning());
    }

    #[test]
    fn lsp_diagnostic_default_is_unset() {
        let d = LspDiagnostic::default();
        assert_eq!(d.severity, 0);
        assert!(!d.is_error());
        assert!(!d.is_warning());
    }

    #[test]
    fn lsp_diagnostic_serde_roundtrip() {
        let original = LspDiagnostic {
            line: 12,
            column: 4,
            severity: 1,
            message: "type mismatch".into(),
            code: Some("E0308".into()),
            source: Some("rust-analyzer".into()),
        };
        let encoded = serde_json::to_string(&original).unwrap();
        let decoded: LspDiagnostic = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, original);
    }

    #[test]
    fn diff_validation_report_safe_has_no_diagnostics() {
        let report = DiffValidationReport::safe();
        assert!(report.is_safe);
        assert!(report.new_errors.is_empty());
        assert!(report.new_warnings.is_empty());
        assert!(report.resolved_errors.is_empty());
        assert!(report.suggested_fix.is_none());
        assert!(!report.has_critical_errors());
    }

    #[test]
    fn diff_validation_report_with_errors_marks_unsafe() {
        let report = DiffValidationReport::with_errors(vec![diagnostic_at(1, "boom")]);
        assert!(!report.is_safe);
        assert!(report.has_critical_errors());
        assert_eq!(report.new_errors.len(), 1);
    }

    #[test]
    fn diff_validation_report_default_is_unsafe() {
        // The derive-level default leaves is_safe as false, which means a
        // freshly built report with no diagnostics still reports unsafe until
        // the caller explicitly opts into safe().
        let report = DiffValidationReport::default();
        assert!(!report.is_safe);
    }

    #[test]
    fn diff_validation_report_safe_display_has_check_marker() {
        let report = DiffValidationReport::safe();
        let rendered = report.format_display();
        assert!(rendered.starts_with('✓'));
        assert!(rendered.contains("passed"));
        assert!(!rendered.contains("Fixed"));
    }

    #[test]
    fn diff_validation_report_safe_display_lists_resolved_errors() {
        let mut report = DiffValidationReport::safe();
        report.resolved_errors.push(diagnostic_at(0, "was broken"));
        report.resolved_errors.push(diagnostic_at(1, "also broken"));
        let rendered = report.format_display();
        assert!(rendered.contains("Fixed 2 error(s)"));
    }

    #[test]
    fn diff_validation_report_unsafe_display_lists_errors_one_based() {
        let report = DiffValidationReport::with_errors(vec![
            diagnostic_at(5, "type mismatch"),
            diagnostic_at(0, "missing import"),
        ]);
        let rendered = report.format_display();
        assert!(rendered.starts_with('✗'));
        assert!(rendered.contains("Diff introduces 2 error(s)"));
        assert!(rendered.contains("Line 6: type mismatch"));
        assert!(rendered.contains("Line 1: missing import"));
    }

    #[test]
    fn diff_validation_report_unsafe_display_renders_suggested_fix() {
        let mut report = DiffValidationReport::with_errors(vec![diagnostic_at(0, "bad")]);
        report.suggested_fix = Some("use ? operator".into());
        let rendered = report.format_display();
        assert!(rendered.contains("Suggested fix:"));
        assert!(rendered.contains("use ? operator"));
    }

    #[test]
    fn diff_validation_report_unsafe_without_fix_omits_section() {
        let report = DiffValidationReport::with_errors(vec![diagnostic_at(0, "bad")]);
        let rendered = report.format_display();
        assert!(!rendered.contains("Suggested fix"));
    }

    #[test]
    fn safe_workspace_edit_accepts_paths_inside_workspace() {
        let tmp = TempDir::new().unwrap();
        let inside = tmp.path().join("src").join("lib.rs");
        std::fs::create_dir_all(inside.parent().unwrap()).unwrap();
        std::fs::write(&inside, "fn main() {}").unwrap();

        let changes = vec![file_edit(inside.clone(), 2)];
        let edit = SafeWorkspaceEdit::validate(changes, tmp.path()).unwrap();
        assert_eq!(edit.affected_files(), &[inside.clone()]);
        assert_eq!(edit.total_edits(), 2);
    }

    #[test]
    fn safe_workspace_edit_rejects_path_outside_workspace() {
        let workspace = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        let outside_file = outside.path().join("secret.rs");
        std::fs::write(&outside_file, "fn secret() {}").unwrap();

        let changes = vec![file_edit(outside_file, 1)];
        let result = SafeWorkspaceEdit::validate(changes, workspace.path());
        assert!(result.is_err());
        let err = result.unwrap_err();
        assert!(err.to_string().contains("Path traversal detected"));
    }

    #[test]
    fn safe_workspace_edit_rejects_parent_traversal_component() {
        // A path that explicitly walks upwards must be rejected even when the
        // target does not exist and cannot be canonicalized.
        let workspace = TempDir::new().unwrap();
        let sneaky = workspace.path().join("..").join("escape.rs");
        let changes = vec![file_edit(sneaky, 1)];
        let result = SafeWorkspaceEdit::validate(changes, workspace.path());
        assert!(result.is_err());
    }

    #[test]
    fn safe_workspace_edit_total_edits_is_empty_for_no_changes() {
        let edit = SafeWorkspaceEdit::default();
        assert_eq!(edit.total_edits(), 0);
        assert!(edit.affected_files().is_empty());
    }

    #[test]
    fn safe_workspace_edit_total_edits_sums_across_files() {
        let edit = SafeWorkspaceEdit {
            changes: vec![
                file_edit(PathBuf::from("/tmp/a.rs"), 2),
                file_edit(PathBuf::from("/tmp/b.rs"), 3),
                file_edit(PathBuf::from("/tmp/c.rs"), 0),
            ],
            validated_paths: Vec::new(),
        };
        assert_eq!(edit.total_edits(), 5);
    }
}
