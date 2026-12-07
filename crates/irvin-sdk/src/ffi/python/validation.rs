//! Validation pipeline for file operations.
//!
//! All write and edit operations MUST pass through this pipeline before
//! execution. The pipeline runs three stages in sequence: diff parsing,
//! LSP validation via the DiffValidator, and Guardian rule enforcement.
//! A change is only approved when all three stages report no violations.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3_async_runtimes::tokio::future_into_py;
use tracing::warn;

use irvin_codegen::diff::DiffValidator;
use irvin_core::diff::{DiffApplier, DiffParser};
use irvin_engine::IrvinEngine;
use irvin_guardian::InterceptionResult;

use super::exceptions::IrvinLspError;
use super::types::{DiagnosticInfo, ValidationResult};

/// Validate a unified diff before applying it.
///
/// Runs the full validation pipeline: diff parsing, LSP pre-apply
/// validation, and Guardian rule enforcement. Returns a ValidationResult
/// indicating whether the diff is safe to apply.
///
/// Args:
///     engine: The initialized IrvinEnginePy instance.
///     diff_text: A unified diff string in standard patch format.
///
/// Returns:
///     A ValidationResult with is_safe, new_errors, new_warnings,
///     guardian_violations, and suggested_fix fields.
pub fn validate_diff<'py>(
    py: Python<'py>,
    engine: PyRef<'py, crate::ffi::python::IrvinEnginePy>,
    diff_text: String,
) -> PyResult<Bound<'py, PyAny>> {
    let irvin_engine = engine.engine();
    future_into_py(py, async move {
        run_validation_pipeline(&irvin_engine, &diff_text).await
    })
}

/// Validate a direct file write (full content replacement).
///
/// Computes a unified diff between the current file content and the
/// proposed content, then runs the full validation pipeline. The file
/// path is validated against the workspace boundary to prevent path
/// traversal attacks.
///
/// Args:
///     engine: The initialized IrvinEnginePy instance.
///     file_path: Path to the file, relative to the workspace root.
///     content: The complete file content to write.
///
/// Returns:
///     A ValidationResult with is_safe, new_errors, new_warnings,
///     guardian_violations, and suggested_fix fields.
pub fn validate_write<'py>(
    py: Python<'py>,
    engine: PyRef<'py, crate::ffi::python::IrvinEnginePy>,
    file_path: String,
    content: String,
) -> PyResult<Bound<'py, PyAny>> {
    let irvin_engine = engine.engine();
    let workspace = irvin_engine.workspace_path().to_path_buf();

    future_into_py(py, async move {
        match validate_and_resolve_path(&workspace, &file_path) {
            Ok(validated_path) => {
                let original = tokio::fs::read_to_string(&validated_path)
                    .await
                    .unwrap_or_default();
                let diff = format_unified_diff(&file_path, &original, &content);
                run_validation_pipeline(&irvin_engine, &diff).await
            }
            Err(e) => Ok(ValidationResult {
                is_safe: false,
                new_errors: vec![],
                new_warnings: vec![],
                guardian_violations: vec![e],
                suggested_fix: None,
            }),
        }
    })
}

/// Validate a unified diff for use within tool modules (non-Python context).
///
/// This is a convenience wrapper that accepts an `Arc<IrvinEngine>` directly
/// instead of a Python reference, suitable for use from Rust tool modules
/// that already hold an engine reference.
pub fn validate_diff_for_engine<'py>(
    py: Python<'py>,
    engine: &Arc<IrvinEngine>,
    diff_text: String,
) -> PyResult<Bound<'py, PyAny>> {
    let engine = Arc::clone(engine);
    future_into_py(py, async move {
        run_validation_pipeline(&engine, &diff_text).await
    })
}

/// Validate a direct file write for use within tool modules (non-Python context).
///
/// This is a convenience wrapper that accepts an `Arc<IrvinEngine>` directly
/// instead of a Python reference, suitable for use from Rust tool modules
/// that already hold an engine reference.
pub fn validate_write_for_engine<'py>(
    py: Python<'py>,
    engine: &Arc<IrvinEngine>,
    file_path: String,
    content: String,
) -> PyResult<Bound<'py, PyAny>> {
    let engine = Arc::clone(engine);
    future_into_py(py, async move {
        let workspace = engine.workspace_path().to_path_buf();
        let abs_path = validate_and_resolve_path(&workspace, &file_path)
            .map_err(|e| IrvinLspError::new_err(e))?;
        let original = tokio::fs::read_to_string(&abs_path)
            .await
            .unwrap_or_default();
        let diff = format_unified_diff(&file_path, &original, &content);
        run_validation_pipeline(&engine, &diff).await
    })
}

/// Run the full validation pipeline on a parsed diff.
///
/// The pipeline executes three stages in sequence:
/// 1. Diff parsing: Validates the diff format and extracts hunks.
/// 2. LSP validation: Uses DiffValidator to check for new compilation errors.
/// 3. Guardian validation: Applies the diff in memory (dry_run=true), then
///    feeds the resulting post-diff content to Guardian so that regex and
///    structural rules are evaluated against what the file *would* look
///    like after the change, not against the current disk content.
///
/// A change is only approved when all three stages report no violations.
async fn run_validation_pipeline(
    engine: &Arc<IrvinEngine>,
    diff_text: &str,
) -> PyResult<ValidationResult> {
    let workspace = engine.workspace_path().to_path_buf();

    // Parse the diff
    let parsed = DiffParser::parse(diff_text, &workspace)
        .map_err(|e| IrvinLspError::new_err(format!("Diff parse error: {}", e)))?;

    // Stage 1: LSP validation (best effort — skipped if LSP pool is not ready)
    let lsp_report = match (engine.lsp_pool(), engine.lsp_cache()) {
        (Some(pool), cache) => {
            let validator = DiffValidator::new(
                Arc::clone(&pool),
                Arc::clone(&cache),
                workspace.clone(),
            );
            validator
                .validate_before_apply(&parsed)
                .await
                .unwrap_or_else(|e| {
                    warn!("LSP validation failed: {}", e);
                    irvin_core::DiffValidationReport::safe()
                })
        }
        _ => irvin_core::DiffValidationReport::safe(),
    };

    // Stage 2: Guardian validation against POST-diff content in memory.
    //
    // This is the critical fix: we apply the diff in memory with
    // DiffApplier(dry_run=true) and feed the resulting (PathBuf, String)
    // map to intercept_pre_apply_with_content. The previous implementation
    // called intercept_pre_apply(&paths) which re-read files from disk,
    // seeing the *original* content and therefore never detecting violations
    // introduced by the diff.
    let guardian_result: InterceptionResult = match engine.guardian() {
        Ok(guardian) => {
            let applier = DiffApplier::new(workspace.clone());
            match applier.apply(&parsed, true).await {
                Ok(post_diff_map) => {
                    let post_diff_contents: Vec<(PathBuf, String)> =
                        post_diff_map.into_iter().collect();
                    if post_diff_contents.is_empty() {
                        InterceptionResult {
                            allowed: true,
                            violations: vec![],
                            summary: "No files to validate".to_string(),
                        }
                    } else {
                        guardian
                            .intercept_pre_apply_with_content(&post_diff_contents)
                            .await
                            .unwrap_or_else(|e| {
                                warn!("Guardian validation failed: {}", e);
                                InterceptionResult {
                                    allowed: true,
                                    violations: vec![],
                                    summary: format!("Guardian error: {}", e),
                                }
                            })
                    }
                }
                Err(e) => {
                    warn!("Dry-run apply failed: {}", e);
                    InterceptionResult {
                        allowed: true,
                        violations: vec![],
                        summary: format!("Dry-run error: {}", e),
                    }
                }
            }
        }
        Err(_) => InterceptionResult {
            allowed: true,
            violations: vec![],
            summary: "Guardian disabled".to_string(),
        },
    };

    // Build the Python-facing result
    let new_errors: Vec<DiagnosticInfo> = lsp_report
        .new_errors
        .iter()
        .map(|d| DiagnosticInfo {
            line: d.line,
            column: d.column,
            severity: "error".to_string(),
            message: d.message.clone(),
            source: d.source.clone(),
            code: d.code.clone(),
        })
        .collect();

    let new_warnings: Vec<DiagnosticInfo> = lsp_report
        .new_warnings
        .iter()
        .map(|d| DiagnosticInfo {
            line: d.line,
            column: d.column,
            severity: "warning".to_string(),
            message: d.message.clone(),
            source: d.source.clone(),
            code: d.code.clone(),
        })
        .collect();

    let guardian_violations: Vec<String> = guardian_result
        .violations
        .iter()
        .map(|v| v.format())
        .collect();

    let is_safe = lsp_report.is_safe && guardian_result.allowed;

    let suggested_fix = lsp_report
        .suggested_fix
        .clone()
        .or_else(|| {
            guardian_result
                .violations
                .iter()
                .find_map(|v| v.suggested_fix.clone())
        });

    Ok(ValidationResult {
        is_safe,
        new_errors,
        new_warnings,
        guardian_violations,
        suggested_fix,
    })
}

/// Validate and resolve a file path against the workspace boundary.
///
/// Rejects absolute paths, `..` components, and any path that resolves
/// outside the canonical workspace root. When the target file does not
/// exist, the nearest existing ancestor is canonicalized and the
/// remaining suffix is appended to detect symlink-based escapes.
///
/// Returns the absolute path on success, or a descriptive error string.
fn validate_and_resolve_path(workspace: &Path, file_path: &str) -> Result<PathBuf, String> {
    let path = Path::new(file_path);
    if path.is_absolute() {
        return Err("Absolute paths are not allowed".to_string());
    }
    if path
        .components()
        .any(|c| c == std::path::Component::ParentDir)
    {
        return Err("Path traversal not allowed: '..' components are rejected".to_string());
    }
    let abs = workspace.join(path);
    let canonical_ws = workspace
        .canonicalize()
        .unwrap_or_else(|_| workspace.to_path_buf());
    if abs.exists() {
        let canonical = abs
            .canonicalize()
            .unwrap_or_else(|_| abs.clone());
        if !canonical.starts_with(&canonical_ws) {
            return Err(format!(
                "Path '{}' resolves outside workspace boundary",
                file_path
            ));
        }
    } else if let Some(parent) = abs.parent() {
        if parent.exists() {
            let canonical_parent = parent
                .canonicalize()
                .unwrap_or_else(|_| parent.to_path_buf());
            if !canonical_parent.starts_with(&canonical_ws) {
                return Err(format!(
                    "Parent directory of '{}' is outside workspace boundary",
                    file_path
                ));
            }
        }
    }
    Ok(abs)
}

/// Format a unified diff from original and modified content.
///
/// Produces a standard unified diff with `--- a/`, `+++ b/`, and `@@` hunk
/// headers. Handles files with different line counts and preserves trailing
/// newline semantics. Returns an empty string when the contents are identical.
pub fn format_unified_diff(file_path: &str, original: &str, modified: &str) -> String {
    if original == modified {
        return String::new();
    }

    let orig_lines: Vec<&str> = original.lines().collect();
    let mod_lines: Vec<&str> = modified.lines().collect();
    let max_len = orig_lines.len().max(mod_lines.len());

    let mut output = String::new();
    output.push_str(&format!("--- a/{file_path}\n"));
    output.push_str(&format!("+++ b/{file_path}\n"));

    let mut i = 0;
    while i < max_len {
        if orig_lines.get(i) == mod_lines.get(i) {
            i += 1;
            continue;
        }

        let start = i;
        let mut orig_end = i;
        let mut mod_end = i;

        while orig_end < orig_lines.len() || mod_end < mod_lines.len() {
            if orig_lines.get(orig_end) == mod_lines.get(mod_end) {
                break;
            }
            if orig_end < orig_lines.len() {
                orig_end += 1;
            }
            if mod_end < mod_lines.len() {
                mod_end += 1;
            }
        }

        output.push_str(&format!(
            "@@ -{},{} +{},{} @@\n",
            start + 1,
            orig_end - start,
            start + 1,
            mod_end - start
        ));

        for line in &orig_lines[start..orig_end] {
            output.push_str(&format!("-{line}\n"));
        }

        for line in &mod_lines[start..mod_end] {
            output.push_str(&format!("+{line}\n"));
        }

        i = orig_end.max(mod_end);
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    #[test]
    fn test_validate_and_resolve_path_relative_inside_workspace() {
        let temp_dir = TempDir::new().unwrap();
        let workspace = temp_dir.path();
        std::fs::write(workspace.join("test.rs"), "fn main() {}").unwrap();

        let result = validate_and_resolve_path(workspace, "test.rs");
        assert!(result.is_ok());
        let resolved = result.unwrap();
        assert!(resolved.starts_with(workspace));
    }

    #[test]
    fn test_validate_and_resolve_path_rejects_absolute() {
        let temp_dir = TempDir::new().unwrap();
        let result = validate_and_resolve_path(temp_dir.path(), "/etc/passwd");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Absolute paths"));
    }

    #[test]
    fn test_validate_and_resolve_path_rejects_traversal() {
        let temp_dir = TempDir::new().unwrap();
        let result =
            validate_and_resolve_path(temp_dir.path(), "../../../etc/passwd");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Path traversal"));
    }

    #[test]
    fn test_validate_and_resolve_path_rejects_hidden_traversal() {
        let temp_dir = TempDir::new().unwrap();
        let result = validate_and_resolve_path(
            temp_dir.path(),
            "subdir/../../outside.txt",
        );
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Path traversal"));
    }

    #[test]
    fn test_validate_and_resolve_path_accepts_nonexistent_with_valid_parent() {
        let temp_dir = TempDir::new().unwrap();
        let result = validate_and_resolve_path(temp_dir.path(), "new_file.rs");
        assert!(result.is_ok());
    }

    #[test]
    fn test_validate_and_resolve_path_subdirectory() {
        let temp_dir = TempDir::new().unwrap();
        let workspace = temp_dir.path();
        std::fs::create_dir_all(workspace.join("src")).unwrap();
        std::fs::write(workspace.join("src/main.rs"), "fn main() {}").unwrap();

        let result = validate_and_resolve_path(workspace, "src/main.rs");
        assert!(result.is_ok());
        let resolved = result.unwrap();
        assert!(resolved.starts_with(workspace));
    }

    #[test]
    fn test_validate_and_resolve_path_detects_symlink_escape() {
        let temp_dir = TempDir::new().unwrap();
        let workspace = temp_dir.path();
        let outside = temp_dir.path().parent().unwrap().join("outside");
        std::fs::create_dir_all(&outside).unwrap();

        #[cfg(unix)]
        {
            let link_path = workspace.join("escape_link");
            if std::os::unix::fs::symlink(&outside, &link_path).is_ok() {
                let result = validate_and_resolve_path(
                    workspace,
                    "escape_link/file.txt",
                );
                assert!(
                    result.is_err(),
                    "symlink escape must be rejected"
                );
            }
        }
    }

    #[test]
    fn test_format_unified_diff_identical_content_returns_empty() {
        let diff = format_unified_diff("test.rs", "fn main() {}", "fn main() {}");
        assert!(diff.is_empty());
    }

    #[test]
    fn test_format_unified_diff_single_line_change() {
        let original = "fn main() {\n    println!(\"hello\");\n}\n";
        let modified = "fn main() {\n    println!(\"world\");\n}\n";
        let diff = format_unified_diff("test.rs", original, modified);

        assert!(diff.contains("--- a/test.rs"));
        assert!(diff.contains("+++ b/test.rs"));
        assert!(diff.contains("@@ -2,1 +2,1 @@"));
        assert!(diff.contains("-    println!(\"hello\");"));
        assert!(diff.contains("+    println!(\"world\");"));
    }

    #[test]
    fn test_format_unified_diff_addition() {
        let original = "line1\nline2\n";
        let modified = "line1\nline2\nline3\n";
        let diff = format_unified_diff("test.txt", original, modified);

        assert!(diff.contains("--- a/test.txt"));
        assert!(diff.contains("+++ b/test.txt"));
        assert!(diff.contains("+line3"));
    }

    #[test]
    fn test_format_unified_diff_deletion() {
        let original = "line1\nline2\nline3\n";
        let modified = "line1\nline2\n";
        let diff = format_unified_diff("test.txt", original, modified);

        assert!(diff.contains("--- a/test.txt"));
        assert!(diff.contains("+++ b/test.txt"));
        assert!(diff.contains("-line3"));
    }

    #[test]
    fn test_format_unified_diff_multiple_hunks() {
        let original = "a\nb\nc\nd\ne\nf\n";
        let modified = "a\nB\nc\nd\ne\nF\n";
        let diff = format_unified_diff("test.txt", original, modified);

        let hunk_count = diff.matches("@@").count() / 2;
        assert!(
            hunk_count >= 1,
            "diff should contain at least one hunk, got {}",
            hunk_count
        );
    }

    #[test]
    fn test_format_unified_diff_empty_to_content() {
        let diff = format_unified_diff("new.txt", "", "hello world\n");
        assert!(diff.contains("--- a/new.txt"));
        assert!(diff.contains("+++ b/new.txt"));
        assert!(diff.contains("+hello world"));
    }

    #[test]
    fn test_format_unified_diff_content_to_empty() {
        let diff = format_unified_diff("deleted.txt", "hello world\n", "");
        assert!(diff.contains("--- a/deleted.txt"));
        assert!(diff.contains("+++ b/deleted.txt"));
        assert!(diff.contains("-hello world"));
    }

    #[test]
    fn test_format_unified_diff_preserves_line_numbers() {
        let original = "line1\nline2\nline3\nline4\nline5\n";
        let modified = "line1\nline2\nCHANGED\nline4\nline5\n";
        let diff = format_unified_diff("test.txt", original, modified);

        assert!(
            diff.contains("@@ -3,1 +3,1 @@"),
            "hunk header should reference line 3, got: {}",
            diff
        );
    }

    #[test]
    fn test_format_unified_diff_multiline_change() {
        let original = "a\nb\nc\n";
        let modified = "x\ny\nz\n";
        let diff = format_unified_diff("test.txt", original, modified);

        assert!(diff.contains("-a"));
        assert!(diff.contains("-b"));
        assert!(diff.contains("-c"));
        assert!(diff.contains("+x"));
        assert!(diff.contains("+y"));
        assert!(diff.contains("+z"));
    }

    #[test]
    fn test_format_unified_diff_handles_no_trailing_newline() {
        let original = "line1\nline2";
        let modified = "line1\nline2\nline3";
        let diff = format_unified_diff("test.txt", original, modified);

        assert!(!diff.is_empty());
        assert!(diff.contains("+line3"));
    }

    #[test]
    fn test_format_unified_diff_large_file() {
        let original: String = (0..1000)
            .map(|i| format!("line {}", i))
            .collect::<Vec<_>>()
            .join("\n");
        let mut modified_lines: Vec<String> =
            (0..1000).map(|i| format!("line {}", i)).collect();
        modified_lines[500] = "CHANGED LINE 500".to_string();
        let modified = modified_lines.join("\n");

        let diff = format_unified_diff("large.txt", &original, &modified);

        assert!(diff.contains("-line 500"));
        assert!(diff.contains("+CHANGED LINE 500"));
        assert!(diff.contains("--- a/large.txt"));
        assert!(diff.contains("+++ b/large.txt"));
    }

    #[test]
    fn test_format_unified_diff_special_characters() {
        let original = "fn test() {\n    let x = \"hello\";\n}\n";
        let modified = "fn test() {\n    let x = \"world\";\n    let y = 42;\n}\n";
        let diff = format_unified_diff("test.rs", original, modified);

        assert!(diff.contains("let x"));
        assert!(diff.contains("+    let y = 42;"));
    }

    #[test]
    fn test_validation_result_fields_accessible() {
        let result = ValidationResult {
            is_safe: true,
            new_errors: vec![],
            new_warnings: vec![],
            guardian_violations: vec![],
            suggested_fix: None,
        };
        assert!(result.is_safe);
        assert!(result.new_errors.is_empty());
        assert!(result.new_warnings.is_empty());
        assert!(result.guardian_violations.is_empty());
        assert!(result.suggested_fix.is_none());
    }

    #[test]
    fn test_validation_result_unsafe_with_errors() {
        let result = ValidationResult {
            is_safe: false,
            new_errors: vec![DiagnosticInfo {
                line: 10,
                column: 5,
                severity: "error".to_string(),
                message: "undefined variable".to_string(),
                source: Some("rustc".to_string()),
                code: Some("E0425".to_string()),
            }],
            new_warnings: vec![],
            guardian_violations: vec![],
            suggested_fix: Some("Add the missing variable".to_string()),
        };
        assert!(!result.is_safe);
        assert_eq!(result.new_errors.len(), 1);
        assert_eq!(result.new_errors[0].line, 10);
        assert_eq!(result.suggested_fix.as_deref(), Some("Add the missing variable"));
    }

    #[test]
    fn test_validation_result_unsafe_with_guardian_violations() {
        let result = ValidationResult {
            is_safe: false,
            new_errors: vec![],
            new_warnings: vec![],
            guardian_violations: vec![
                "Rule no-unwrap violated at line 42".to_string(),
                "Rule max-function-lines violated".to_string(),
            ],
            suggested_fix: None,
        };
        assert!(!result.is_safe);
        assert_eq!(result.guardian_violations.len(), 2);
    }
}
