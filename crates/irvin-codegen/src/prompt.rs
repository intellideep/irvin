//! Prompt context types and LSP diagnostics retrieval for code generation.
//!
//! This module is a thin boundary between the code generation crate and the
//! language server. It re-exports the prompt context structs that live in
//! `irvin_core::prompt` so that callers of this crate do not need to reach
//! into the core crate directly, and it exposes [`get_file_diagnostics`], a
//! best-effort helper that resolves the language of a file, borrows or spawns
//! the appropriate client from the pool and asks the cache for the current
//! diagnostics.
//!
//! The helper is intentionally forgiving. A missing file, an unknown
//! extension, an uninitialized client or a transport error all collapse to
//! `None` because callers use the result to enrich a prompt and must never
//! fail the enclosing operation just because diagnostics were unavailable.
//! Every skipped path is logged at `debug` or `warn` level so that operators
//! can distinguish a clean run from a degraded one, and each diagnostic is
//! converted to the compact [`LspDiagnostic`] representation with the severity
//! and code fields normalised for downstream consumers.
//!
//! # Severity normalisation
//!
//! Language servers report severity as an optional
//! `lsp_types::DiagnosticSeverity` enumeration. The helper flattens that into
//! a `u8` following the LSP specification: `1` for errors, `2` for warnings,
//! `3` for information and `4` for hints. A missing severity is treated as a
//! hint (`4`), which matches the conservative default that the specification
//! itself recommends when the field is absent.
//!
//! # Diagnostic code normalisation
//!
//! The LSP `code` field can be either a number or a string. The helper
//! renders both variants to their `String` form so that consumers do not have
//! to carry the `NumberOrString` enum across the module boundary. Non-numeric
//! codes produced by some servers (`clippy::unwrap_used`,
//! `rust-analyzer::mismatched-types`) survive the conversion verbatim.

pub use irvin_core::prompt::{
    AffectedFile, CodeSnippet, EditPromptContext, FixPromptContext, PromptBuilder,
    RefactorPromptContext, RefactorType,
};
pub use irvin_core::LspDiagnostic;

use std::path::Path;
use std::sync::Arc;
use tracing::{debug, warn};

/// Retrieves LSP diagnostics for a given file.
///
/// The function resolves the language of the file from its extension, obtains
/// a client for that language through the pool, checks that the client is
/// initialized, and then asks the cache for the current diagnostics. Only the
/// error, warning, information and hint severities are mapped to the compact
/// [`LspDiagnostic`] representation, with an unknown severity defaulting to
/// hint. The `code` and `source` fields are preserved verbatim so that
/// consumers can surface the original tool name and diagnostic identifier.
///
/// The function returns `None` in each of the following cases, and every one
/// of them is logged at `debug` or `warn` level:
///
/// - The file does not exist on disk.
/// - The file has no extension, or the extension is not recognised by the
///   language server pool.
/// - The pool cannot spawn or borrow a client for the resolved language.
/// - The client is alive but not yet initialized (still handshaking).
/// - The file path cannot be converted to a `file://` URL.
/// - The cache lookup fails with a transport error.
/// - The cache returns an empty diagnostic list.
///
/// Returning `None` for an empty list is deliberate: callers use the presence
/// of `Some(vec![...])` as the signal that diagnostics are worth embedding in
/// the prompt. An empty list would only add noise.
pub async fn get_file_diagnostics(
    lsp_pool: &Arc<irvin_lsp::LspPool>,
    lsp_cache: &Arc<irvin_lsp::LspCache>,
    workspace_root: &Path,
    file_path: &Path,
) -> Option<Vec<LspDiagnostic>> {
    if !file_path.exists() {
        debug!(
            path = %file_path.display(),
            "lsp diagnostics skipped because the file does not exist"
        );
        return None;
    }

    let ext = match file_path.extension().and_then(|e| e.to_str()) {
        Some(ext) => ext,
        None => {
            debug!(
                path = %file_path.display(),
                "lsp diagnostics skipped because the file has no extension"
            );
            return None;
        }
    };

    let language = match irvin_lsp::Language::from_extension(ext) {
        Some(language) => language,
        None => {
            debug!(
                path = %file_path.display(),
                extension = %ext,
                "lsp diagnostics skipped because the extension is not recognised"
            );
            return None;
        }
    };

    let client = match lsp_pool.get_or_spawn(workspace_root, language).await {
        Ok(client) => client,
        Err(err) => {
            warn!(
                language = %language,
                error = %err,
                "lsp diagnostics skipped because the client could not be spawned"
            );
            return None;
        }
    };

    if !client.is_initialized() {
        debug!(
            language = %language,
            "lsp diagnostics skipped because the client is not initialized"
        );
        return None;
    }

    let url = match lsp_types::Url::from_file_path(file_path) {
        Ok(url) => url,
        Err(_) => {
            warn!(
                path = %file_path.display(),
                "lsp diagnostics skipped because the file path is not a valid file url"
            );
            return None;
        }
    };

    let diags = lsp_cache.diagnostics(&url).await;
    if !diags.is_empty() {
        let lsp_diags: Vec<LspDiagnostic> = diags
            .into_iter()
            .map(convert_diagnostic)
            .collect();
        debug!(
            path = %file_path.display(),
            count = lsp_diags.len(),
            "lsp diagnostics fetched"
        );
        Some(lsp_diags)
    } else {
        debug!(
            path = %file_path.display(),
            "lsp diagnostics returned no issues"
        );
        None
    }
}

/// Converts a raw LSP diagnostic into the compact representation used by the
/// rest of the crate.
///
/// Severity is normalised to the numeric form defined by the LSP
/// specification: `1` for error, `2` for warning, `3` for information and `4`
/// for hint. A missing severity is mapped to hint because that is the least
/// alarming interpretation and it avoids silently dropping a diagnostic that
/// the server chose not to classify. The `code` field accepts both the numeric
/// and the string variants defined by `lsp_types::NumberOrString` and renders
/// both to a plain string, which keeps consumers free of the enum.
fn convert_diagnostic(d: lsp_types::Diagnostic) -> LspDiagnostic {
    LspDiagnostic {
        line: d.range.start.line,
        column: d.range.start.character,
        severity: d
            .severity
            .map(|s| match s {
                lsp_types::DiagnosticSeverity::ERROR => 1,
                lsp_types::DiagnosticSeverity::WARNING => 2,
                lsp_types::DiagnosticSeverity::INFORMATION => 3,
                lsp_types::DiagnosticSeverity::HINT => 4,
                _ => 4,
            })
            .unwrap_or(4),
        message: d.message,
        code: d.code.as_ref().map(|c| match c {
            lsp_types::NumberOrString::Number(n) => format!("{}", n),
            lsp_types::NumberOrString::String(s) => s.clone(),
        }),
        source: d.source,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_lsp::cache::LspCache;
    use irvin_lsp::pool::LspPool;
    use lsp_types::{
        Diagnostic, DiagnosticSeverity, NumberOrString, Position, Range,
    };
    use std::path::PathBuf;
    use tempfile::TempDir;

    fn pool() -> Arc<LspPool> {
        use irvin_lsp::pool::Language;
        let pool = LspPool::new();
        for lang in [
            Language::Rust,
            Language::Python,
            Language::TypeScript,
            Language::JavaScript,
            Language::Go,
            Language::Java,
        ] {
            pool.set_command(lang, "/nonexistent/irvin-test-lsp-binary");
        }
        Arc::new(pool)
    }

    fn cache() -> Arc<LspCache> {
        Arc::new(LspCache::new())
    }

    fn workspace() -> PathBuf {
        PathBuf::from("/tmp/irvin_codegen_prompt_tests")
    }

    fn make_diagnostic(
        line: u32,
        character: u32,
        severity: Option<DiagnosticSeverity>,
        message: &str,
        code: Option<NumberOrString>,
        source: Option<&str>,
    ) -> Diagnostic {
        Diagnostic {
            range: Range {
                start: Position { line, character },
                end: Position { line, character: character + 1 },
            },
            severity,
            code,
            code_description: None,
            source: source.map(String::from),
            message: message.to_string(),
            related_information: None,
            tags: None,
            data: None,
        }
    }

    fn make_temp_file(dir: &TempDir, name: &str, content: &str) -> PathBuf {
        let path = dir.path().join(name);
        std::fs::write(&path, content).expect("temp file write must succeed");
        path
    }

    mod convert_diagnostic_tests {
        use super::*;

        #[test]
        fn preserves_line_and_column() {
            let d = make_diagnostic(42, 7, Some(DiagnosticSeverity::ERROR), "boom", None, None);
            let out = convert_diagnostic(d);
            assert_eq!(out.line, 42);
            assert_eq!(out.column, 7);
            assert_eq!(out.message, "boom");
        }

        #[test]
        fn maps_error_severity_to_one() {
            let d = make_diagnostic(0, 0, Some(DiagnosticSeverity::ERROR), "e", None, None);
            assert_eq!(convert_diagnostic(d).severity, 1);
        }

        #[test]
        fn maps_warning_severity_to_two() {
            let d = make_diagnostic(0, 0, Some(DiagnosticSeverity::WARNING), "w", None, None);
            assert_eq!(convert_diagnostic(d).severity, 2);
        }

        #[test]
        fn maps_information_severity_to_three() {
            let d = make_diagnostic(0, 0, Some(DiagnosticSeverity::INFORMATION), "i", None, None);
            assert_eq!(convert_diagnostic(d).severity, 3);
        }

        #[test]
        fn maps_hint_severity_to_four() {
            let d = make_diagnostic(0, 0, Some(DiagnosticSeverity::HINT), "h", None, None);
            assert_eq!(convert_diagnostic(d).severity, 4);
        }

        #[test]
        fn missing_severity_defaults_to_hint() {
            let d = make_diagnostic(0, 0, None, "unclassified", None, None);
            assert_eq!(convert_diagnostic(d).severity, 4);
        }

        #[test]
        fn numeric_code_is_rendered_as_decimal_string() {
            let d = make_diagnostic(
                0,
                0,
                Some(DiagnosticSeverity::ERROR),
                "m",
                Some(NumberOrString::Number(1234)),
                None,
            );
            assert_eq!(convert_diagnostic(d).code.as_deref(), Some("1234"));
        }

        #[test]
        fn string_code_is_preserved_verbatim() {
            let d = make_diagnostic(
                0,
                0,
                Some(DiagnosticSeverity::WARNING),
                "m",
                Some(NumberOrString::String("clippy::unwrap_used".to_string())),
                None,
            );
            assert_eq!(
                convert_diagnostic(d).code.as_deref(),
                Some("clippy::unwrap_used")
            );
        }

        #[test]
        fn missing_code_is_none() {
            let d = make_diagnostic(0, 0, Some(DiagnosticSeverity::ERROR), "m", None, None);
            assert!(convert_diagnostic(d).code.is_none());
        }

        #[test]
        fn source_is_preserved_verbatim() {
            let d = make_diagnostic(
                0,
                0,
                Some(DiagnosticSeverity::ERROR),
                "m",
                None,
                Some("rust-analyzer"),
            );
            assert_eq!(convert_diagnostic(d).source.as_deref(), Some("rust-analyzer"));
        }

        #[test]
        fn missing_source_is_none() {
            let d = make_diagnostic(0, 0, Some(DiagnosticSeverity::ERROR), "m", None, None);
            assert!(convert_diagnostic(d).source.is_none());
        }

        #[test]
        fn message_with_unicode_is_preserved() {
            let d = make_diagnostic(
                0,
                0,
                Some(DiagnosticSeverity::ERROR),
                "no se encontró «función» — 型が一致しません",
                None,
                None,
            );
            assert_eq!(
                convert_diagnostic(d).message,
                "no se encontró «función» — 型が一致しません"
            );
        }
    }

    #[tokio::test]
    async fn missing_file_returns_none() {
        let result = get_file_diagnostics(
            &pool(),
            &cache(),
            &workspace(),
            &workspace().join("definitely_missing_file_2f8b.rs"),
        )
        .await;
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn file_without_extension_returns_none() {
        let dir = TempDir::new().expect("temp dir");
        let path = make_temp_file(&dir, "irvin_prompt_no_extension", "content");
        let result = get_file_diagnostics(&pool(), &cache(), &workspace(), &path).await;
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn unrecognised_extension_returns_none() {
        let dir = TempDir::new().expect("temp dir");
        let path = make_temp_file(
            &dir,
            "irvin_prompt_unknown.irvin_unknown_extension",
            "content",
        );
        let result = get_file_diagnostics(&pool(), &cache(), &workspace(), &path).await;
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn missing_directory_returns_none_before_touching_lsp() {
        let missing = PathBuf::from("/nonexistent/irvin/workspace/file.rs");
        let result = get_file_diagnostics(&pool(), &cache(), &workspace(), &missing).await;
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn known_extension_without_initialised_client_returns_none() {
        let dir = TempDir::new().expect("temp dir");
        let path = make_temp_file(&dir, "irvin_prompt_known.rs", "fn main() {}\n");
        let result = get_file_diagnostics(&pool(), &cache(), &workspace(), &path).await;
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn every_known_extension_is_recognised_before_the_client_check() {
        let dir = TempDir::new().expect("temp dir");
        for (name, body) in [
            ("a.rs", "fn main() {}\n"),
            ("a.py", "def main(): pass\n"),
            ("a.js", "function main() {}\n"),
            ("a.ts", "function main(): void {}\n"),
            ("a.go", "package main\n"),
            ("a.java", "class Main {}\n"),
        ] {
            let path = make_temp_file(&dir, name, body);
            let result = get_file_diagnostics(&pool(), &cache(), &workspace(), &path).await;
            assert!(
                result.is_none(),
                "expected None for {name} without a running client"
            );
        }
    }

    #[tokio::test]
    async fn directory_path_returns_none() {
        let dir = TempDir::new().expect("temp dir");
        let nested = dir.path().join("nested.rs");
        std::fs::create_dir_all(&nested).expect("create nested dir");
        let result = get_file_diagnostics(&pool(), &cache(), &workspace(), &nested).await;
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn dotfile_without_extension_returns_none() {
        let dir = TempDir::new().expect("temp dir");
        let path = make_temp_file(&dir, ".gitignore", "target/\n");
        let result = get_file_diagnostics(&pool(), &cache(), &workspace(), &path).await;
        assert!(result.is_none());
    }
}
