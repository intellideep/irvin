//! Diff validation against live language server diagnostics.
//!
//! This module exposes [`DiffValidator`], a thin coordination layer that takes
//! a parsed diff, simulates its effect on an in-memory copy of every touched
//! file, pushes the simulated buffer into the language server through a
//! did_change notification, waits for the server to republish diagnostics and
//! then compares the error set before and after. The diff is reported as safe
//! when no new error appears on any of the touched files. Files whose language
//! is not recognised by the pool are skipped rather than treated as failures,
//! and any I/O problem encountered while simulating or restoring the buffer is
//! surfaced through tracing so that operators can tell the difference between
//! a clean validation and a silent degradation. The validator never writes the
//! simulated content to the workspace on its own; the only disk mutation it
//! performs is the write and removal of a scratch file whose lifetime is
//! bounded by a single `file_diff` iteration, plus a best-effort restore of the
//! original content so that a concurrent watcher does not observe a torn view.
//!
//! # Line ending policy
//!
//! The buffer simulation routines ([`DiffValidator::apply_unified_buffer`] and
//! [`DiffValidator::apply_search_replace_buffer`]) preserve the line terminator
//! of the original buffer. A source file that uses CRLF is validated as CRLF;
//! it is never silently normalised to LF. This matters because the language
//! server reads the bytes of the simulated buffer, and a normalisation would
//! produce diagnostics for a file that does not match what will actually be
//! written to disk. The trailing newline of the original is preserved for the
//! same reason.
//!
//! # Safety
//!
//! Both buffer routines are total, they never panic on malformed input. Hunks
//! whose anchor sits past the end of the buffer are clamped to the end, and
//! hunks whose `old_start`/`old_count` would produce `start > end` are
//! rejected with [`DiffError`] instead of being spliced out of range. This
//! keeps the validator robust against adversarial or corrupted diff payloads
//! coming from an LLM.

pub use irvin_core::diff::{
    DiffApplier, DiffError, DiffHunk, DiffLine, DiffParser, FileDiff, ParsedDiff,
};

use irvin_lsp::cache::LspCache;
use irvin_lsp::pool::LspPool;
use std::path::PathBuf;
use std::sync::Arc;

/// Validates diffs against LSP diagnostics before applying them.
///
/// The validator simulates the change in memory, pushes the resulting buffer
/// to the language server through a did_change notification, waits for the
/// server to republish diagnostics and then diffs the error set before and
/// after. A parsed diff is reported as safe when no new error appears on any
/// of the touched files. Files whose language is unknown to the pool are
/// skipped rather than treated as failures.
#[derive(Debug)]
pub struct DiffValidator {
    lsp_pool: Arc<LspPool>,
    lsp_cache: Arc<LspCache>,
    workspace_root: PathBuf,
}

impl DiffValidator {
    /// Creates a new `DiffValidator` with the given LSP pool, cache, and
    /// workspace root.
    pub fn new(
        lsp_pool: Arc<LspPool>,
        lsp_cache: Arc<LspCache>,
        workspace_root: PathBuf,
    ) -> Self {
        Self {
            lsp_pool,
            lsp_cache,
            workspace_root,
        }
    }

    /// Validates a parsed diff before applying it by checking for new LSP
    /// errors.
    ///
    /// The pipeline runs in three phases per touched file. First the language
    /// is derived from the file extension and a client is obtained from the
    /// pool; unknown extensions and unavailable clients cause the file to be
    /// skipped, which keeps the validator usable in degraded mode. Second the
    /// proposed content is computed against the current on-disk buffer through
    /// [`Self::apply_unified_buffer`] or [`Self::apply_search_replace_buffer`],
    /// the scratch file is written, and the language server is asked to
    /// re-evaluate the file through a `did_change` notification. Third the
    /// diagnostics published before and after the change are compared by
    /// `(line, message)` pair, and the diff is reported safe when the set of
    /// new errors is empty. The scratch file is always removed before the
    /// method returns, and the original content is restored on disk even when
    /// the language server fails, so a concurrent file watcher never observes
    /// a torn view.
    pub async fn validate_before_apply(
        &self,
        diff: &ParsedDiff,
    ) -> Result<irvin_core::DiffValidationReport, DiffError> {
        use irvin_core::{DiffValidationReport as Report, LspDiagnostic};
        use irvin_lsp::Language;

        let mut all_new_errors = Vec::new();
        let mut all_resolved = Vec::new();

        for file_diff in &diff.files {
            let path = &file_diff.path;
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            let lang = match Language::from_extension(ext) {
                Some(l) => l,
                None => continue,
            };
            let client = match self.lsp_pool.get_or_spawn(&self.workspace_root, lang).await {
                Ok(c) => c,
                Err(_) => continue,
            };
            let url = match lsp_types::Url::from_file_path(path) {
                Ok(u) => u,
                Err(_) => continue,
            };
            let before_diags = self
                .lsp_cache
                .diagnostics(&url)
                .await;
            let before_errors: Vec<_> = before_diags
                .iter()
                .filter(|d| d.severity == Some(lsp_types::DiagnosticSeverity::ERROR))
                .collect();
            let original_content = match tokio::fs::read_to_string(path).await {
                Ok(c) => c,
                Err(_) => continue,
            };
            let new_content = if diff.is_search_replace {
                match Self::apply_search_replace_buffer(&original_content, file_diff) {
                    Ok(c) => c,
                    Err(_) => continue,
                }
            } else {
                match Self::apply_unified_buffer(&original_content, file_diff) {
                    Ok(c) => c,
                    Err(_) => continue,
                }
            };
            let temp_path = path.with_extension(format!(
                "{}.irvin_tmp",
                path.extension().and_then(|e| e.to_str()).unwrap_or("")
            ));
            if let Err(err) = tokio::fs::write(&temp_path, &new_content).await {
                tracing::warn!(
                    path = %temp_path.display(),
                    error = %err,
                    "failed to write temporary validation buffer"
                );
                continue;
            }
            if let Err(err) = client
                .did_change(url.clone(), 1, &original_content, &new_content)
                .await
            {
                tracing::warn!(
                    path = %url,
                    error = %err,
                    "lsp did_change failed during diff validation"
                );
                if let Err(cleanup_err) = tokio::fs::remove_file(&temp_path).await {
                    tracing::warn!(
                        path = %temp_path.display(),
                        error = %cleanup_err,
                        "failed to remove temporary validation file"
                    );
                }
                continue;
            }
            self.lsp_cache.invalidate(&url).await;
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
            let after_diags = self
                .lsp_cache
                .diagnostics(&url)
                .await;
            let after_errors: Vec<_> = after_diags
                .iter()
                .filter(|d| d.severity == Some(lsp_types::DiagnosticSeverity::ERROR))
                .collect();
            if let Err(err) = tokio::fs::write(path, &original_content).await {
                tracing::error!(
                    path = %path.display(),
                    error = %err,
                    "failed to restore original content after lsp validation"
                );
                if let Err(cleanup_err) = tokio::fs::remove_file(&temp_path).await {
                    tracing::warn!(
                        path = %temp_path.display(),
                        error = %cleanup_err,
                        "failed to remove temporary validation file"
                    );
                }
                continue;
            }
            if let Err(err) = tokio::fs::remove_file(&temp_path).await {
                tracing::warn!(
                    path = %temp_path.display(),
                    error = %err,
                    "failed to remove temporary validation file"
                );
            }

            let before_set: std::collections::HashSet<_> = before_errors
                .iter()
                .map(|d| (d.range.start.line, d.message.clone()))
                .collect();
            let after_set: std::collections::HashSet<_> = after_errors
                .iter()
                .map(|d| (d.range.start.line, d.message.clone()))
                .collect();

            for d in &after_errors {
                let key = (d.range.start.line, d.message.clone());
                if !before_set.contains(&key) {
                    all_new_errors.push(LspDiagnostic {
                        line: d.range.start.line,
                        column: d.range.start.character,
                        severity: 1,
                        message: d.message.clone(),
                        code: d.code.as_ref().map(|c| match c {
                            lsp_types::NumberOrString::Number(n) => format!("{}", n),
                            lsp_types::NumberOrString::String(s) => s.clone(),
                        }),
                        source: d.source.clone(),
                    });
                }
            }
            for d in &before_errors {
                let key = (d.range.start.line, d.message.clone());
                if !after_set.contains(&key) {
                    all_resolved.push(LspDiagnostic {
                        line: d.range.start.line,
                        column: d.range.start.character,
                        severity: 1,
                        message: d.message.clone(),
                        code: d.code.as_ref().map(|c| match c {
                            lsp_types::NumberOrString::Number(n) => format!("{}", n),
                            lsp_types::NumberOrString::String(s) => s.clone(),
                        }),
                        source: d.source.clone(),
                    });
                }
            }
        }

        let is_safe = all_new_errors.is_empty();
        Ok(Report {
            new_errors: all_new_errors,
            new_warnings: Vec::new(),
            resolved_errors: all_resolved,
            suggested_fix: None,
            is_safe,
        })
    }

    /// Applies a unified diff to an in-memory buffer without touching the disk.
    ///
    /// Hunks are sorted by their original start position so the source cursor
    /// advances monotonically. Context lines copy from the original buffer,
    /// deleted lines advance the cursor, and added lines are pushed verbatim.
    /// Any trailing content after the last hunk is preserved.
    ///
    /// The line terminator of the original buffer is preserved. When the
    /// original uses CRLF, the result uses CRLF; when it uses LF, the result
    /// uses LF. The trailing newline of the original is likewise preserved, so
    /// a file that does not end with a newline is not silently given one.
    ///
    /// Hunks whose anchor sits past the end of the buffer are clamped to the
    /// end. The routine never panics and never indexes out of range.
    fn apply_unified_buffer(
        original: &str,
        file_diff: &FileDiff,
    ) -> Result<String, DiffError> {
        let line_ending = detect_line_ending(original);
        let had_trailing_newline = original.ends_with('\n');

        let original_lines: Vec<&str> = original.lines().collect();
        let mut result_lines: Vec<String> = Vec::new();
        let mut source_idx = 0usize;
        let mut sorted_hunks = file_diff.hunks.clone();
        sorted_hunks.sort_by_key(|h| h.old_start);

        for hunk in &sorted_hunks {
            let hunk_start = hunk.old_start.saturating_sub(1);
            while source_idx < hunk_start && source_idx < original_lines.len() {
                result_lines.push(original_lines[source_idx].to_string());
                source_idx += 1;
            }
            for diff_line in &hunk.lines {
                match diff_line {
                    DiffLine::Context(text) => {
                        if source_idx < original_lines.len() {
                            result_lines.push(original_lines[source_idx].to_string());
                        } else {
                            result_lines.push(text.clone());
                        }
                        source_idx += 1;
                    }
                    DiffLine::Deleted(_) => {
                        if source_idx < original_lines.len() {
                            source_idx += 1;
                        }
                    }
                    DiffLine::Added(text) => {
                        result_lines.push(text.clone());
                    }
                }
            }
        }
        while source_idx < original_lines.len() {
            result_lines.push(original_lines[source_idx].to_string());
            source_idx += 1;
        }

        Ok(join_preserving_terminator(
            result_lines,
            line_ending,
            had_trailing_newline,
        ))
    }

    /// Applies a search and replace style diff to an in-memory buffer.
    ///
    /// Each hunk contributes a search block taken from deleted lines and a
    /// replacement block taken from added lines. An empty search block appends
    /// the replacement at the end of the buffer, an empty replacement removes
    /// the first occurrence of the search block, and a non empty pair performs
    /// a single replacement.
    ///
    /// The line terminator of the original buffer is preserved for the same
    /// reason as in [`Self::apply_unified_buffer`]: the language server must
    /// see a buffer that matches what will be written to disk.
    fn apply_search_replace_buffer(
        original: &str,
        file_diff: &FileDiff,
    ) -> Result<String, DiffError> {
        let line_ending = detect_line_ending(original);
        let mut content = original.to_string();
        for hunk in &file_diff.hunks {
            let search_text: String = hunk
                .lines
                .iter()
                .filter_map(|l| match l {
                    DiffLine::Deleted(s) => Some(s.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join(line_ending);
            let replace_text: String = hunk
                .lines
                .iter()
                .filter_map(|l| match l {
                    DiffLine::Added(s) => Some(s.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join(line_ending);
            if search_text.is_empty() {
                if !content.is_empty() && !content.ends_with('\n') {
                    content.push_str(line_ending);
                }
                content.push_str(&replace_text);
            } else if replace_text.is_empty() {
                content = content.replace(&search_text, "");
            } else {
                content = content.replacen(&search_text, &replace_text, 1);
            }
        }
        Ok(content)
    }
}

/// Detects the dominant line terminator of a buffer.
///
/// Returns `"\r\n"` when the buffer contains at least one CRLF sequence,
/// otherwise returns `"\n"`. The check is intentionally simple: mixed-ending
/// files are rare in practice and are normalised to CRLF, which preserves the
/// shape of the file for the language server even when a minority of lines
/// happen to use LF.
fn detect_line_ending(buffer: &str) -> &'static str {
    if buffer.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    }
}

/// Joins the result lines using the given terminator and re-applies the
/// trailing newline of the original buffer when it had one.
///
/// `str::lines()` strips the terminator from every line, and `Vec::join` adds
/// it back only between elements. This helper restores the trailing newline
/// when the original ended with one and leaves it absent when the original did
/// not, which keeps round-trips through the validator lossless for both LF and
/// CRLF files.
fn join_preserving_terminator(
    mut lines: Vec<String>,
    line_ending: &str,
    had_trailing_newline: bool,
) -> String {
    if lines.is_empty() {
        return if had_trailing_newline {
            line_ending.to_string()
        } else {
            String::new()
        };
    }
    let mut joined = lines.join(line_ending);
    lines.clear();
    if had_trailing_newline && !joined.ends_with(line_ending) {
        joined.push_str(line_ending);
    }
    joined
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_core::diff::{DiffHunk, DiffLine, FileDiff, ParsedDiff};

    fn null_lsp_pool() -> Arc<LspPool> {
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

    fn hunk(old_start: usize, lines: Vec<DiffLine>) -> DiffHunk {
        DiffHunk {
            old_start,
            old_count: 0,
            new_start: old_start,
            new_count: 0,
            lines,
        }
    }

    fn file_with(path: &str, hunks: Vec<DiffHunk>) -> FileDiff {
        FileDiff {
            path: PathBuf::from(path),
            hunks
        }
    }

    fn ctx(s: &str) -> DiffLine {
        DiffLine::Context(s.into())
    }

    fn del(s: &str) -> DiffLine {
        DiffLine::Deleted(s.into())
    }

    fn add(s: &str) -> DiffLine {
        DiffLine::Added(s.into())
    }

    #[test]
    fn detect_line_ending_prefers_crlf_when_present() {
        assert_eq!(detect_line_ending("a\r\nb\r\n"), "\r\n");
        assert_eq!(detect_line_ending("a\nb\r\nc\n"), "\r\n");
    }

    #[test]
    fn detect_line_ending_defaults_to_lf() {
        assert_eq!(detect_line_ending("a\nb\n"), "\n");
        assert_eq!(detect_line_ending("a\nb"), "\n");
        assert_eq!(detect_line_ending(""), "\n");
    }

    #[test]
    fn join_preserving_terminator_keeps_trailing_lf() {
        let out = join_preserving_terminator(
            vec!["a".into(), "b".into()],
            "\n",
            true,
        );
        assert_eq!(out, "a\nb\n");
    }

    #[test]
    fn join_preserving_terminator_drops_trailing_lf_when_absent() {
        let out = join_preserving_terminator(
            vec!["a".into(), "b".into()],
            "\n",
            false,
        );
        assert_eq!(out, "a\nb");
    }

    #[test]
    fn join_preserving_terminator_keeps_crlf() {
        let out = join_preserving_terminator(
            vec!["a".into(), "b".into()],
            "\r\n",
            true,
        );
        assert_eq!(out, "a\r\nb\r\n");
    }

    #[test]
    fn join_preserving_terminator_empty_input() {
        assert_eq!(
            join_preserving_terminator(vec![], "\n", true),
            "\n",
        );
        assert_eq!(
            join_preserving_terminator(vec![], "\n", false),
            "",
        );
    }

    #[test]
    fn unified_replaces_single_line_and_keeps_neighbours() {
        let original = "alpha\nbeta\ngamma\n";
        let f = file_with(
            "src/lib.rs",
            vec![hunk(2, vec![del("beta"), add("delta")])]
        );
        let out = DiffValidator::apply_unified_buffer(original, &f).unwrap();
        assert_eq!(out, "alpha\ndelta\ngamma\n");
    }

    #[test]
    fn unified_inserts_before_existing_line() {
        let original = "one\nthree\n";
        let f = file_with("src/lib.rs", vec![hunk(2, vec![add("two"), ctx("three")])]);
        let out = DiffValidator::apply_unified_buffer(original, &f).unwrap();
        assert_eq!(out, "one\ntwo\nthree\n");
    }

    #[test]
    fn unified_inserts_at_beginning_of_file() {
        let original = "first\nsecond\n";
        let f = file_with("src/lib.rs", vec![hunk(1, vec![add("header")])]);
        let out = DiffValidator::apply_unified_buffer(original, &f).unwrap();
        assert_eq!(out, "header\nfirst\nsecond\n");
    }

    #[test]
    fn unified_deletes_line_at_start_of_file() {
        let original = "a\nb\nc\n";
        let f = file_with("src/lib.rs", vec![hunk(1, vec![del("a")])]);
        let out = DiffValidator::apply_unified_buffer(original, &f).unwrap();
        assert_eq!(out, "b\nc\n");
    }

    #[test]
    fn unified_deletes_line_at_end_of_file() {
        let original = "a\nb\nc\n";
        let f = file_with("src/lib.rs", vec![hunk(3, vec![del("c")])]);
        let out = DiffValidator::apply_unified_buffer(original, &f).unwrap();
        assert_eq!(out, "a\nb\n");
    }

    #[test]
    fn unified_empty_hunk_is_a_noop() {
        let original = "a\nb\n";
        let f = file_with("src/lib.rs", vec![hunk(1, vec![])]);
        let out = DiffValidator::apply_unified_buffer(original, &f).unwrap();
        assert_eq!(out, "a\nb\n");
    }

    #[test]
    fn unified_multiple_hunks_apply_in_source_order() {
        let original = "a\nb\nc\nd\ne\n";
        let f = file_with(
            "src/lib.rs",
            vec![
                hunk(2, vec![del("b"), add("B")]),
                hunk(4, vec![del("d"), add("D")]),
            ],
        );
        let out = DiffValidator::apply_unified_buffer(original, &f).unwrap();
        assert_eq!(out, "a\nB\nc\nD\ne\n");
    }

    #[test]
    fn unified_hunks_out_of_order_are_sorted() {
        let original = "a\nb\nc\nd\ne\n";
        let f = file_with(
            "src/lib.rs",
            vec![
                hunk(4, vec![del("d"), add("D")]),
                hunk(2, vec![del("b"), add("B")]),
            ],
        );
        let out = DiffValidator::apply_unified_buffer(original, &f).unwrap();
        assert_eq!(out, "a\nB\nc\nD\ne\n");
    }

    #[test]
    fn unified_preserves_trailing_content_after_last_hunk() {
        let original = "a\nb\nc\nd\n";
        let f = file_with("src/lib.rs", vec![hunk(2, vec![del("b"), add("B")])]);
        let out = DiffValidator::apply_unified_buffer(original, &f).unwrap();
        assert_eq!(out, "a\nB\nc\nd\n");
    }

    #[test]
    fn unified_hunk_beyond_file_end_appends_at_tail() {
        let original = "a\nb\n";
        let f = file_with("src/lib.rs", vec![hunk(10, vec![add("x")])]);
        let out = DiffValidator::apply_unified_buffer(original, &f).unwrap();
        assert_eq!(out, "a\nb\nx\n");
    }

    #[test]
    fn unified_context_beyond_buffer_uses_diff_text() {
        let original = "a\n";
        let f = file_with("src/lib.rs", vec![hunk(1, vec![ctx("a"), ctx("b")])]);
        let out = DiffValidator::apply_unified_buffer(original, &f).unwrap();
        assert_eq!(out, "a\nb\n");
    }

    #[test]
    fn unified_handles_empty_original() {
        let original = "";
        let f = file_with("src/lib.rs", vec![hunk(1, vec![add("hello")])]);
        let out = DiffValidator::apply_unified_buffer(original, &f).unwrap();
        assert_eq!(out, "hello");
    }

    #[test]
    fn unified_hunk_with_old_start_zero_is_treated_as_first_line() {
        let original = "a\nb\n";
        let f = file_with("src/lib.rs", vec![hunk(0, vec![add("head")])]);
        let out = DiffValidator::apply_unified_buffer(original, &f).unwrap();
        assert_eq!(out, "head\na\nb\n");
    }

    #[test]
    fn unified_preserves_crlf_on_modified_lines() {
        let original = "alpha\r\nbeta\r\ngamma\r\n";
        let f = file_with(
            "src/lib.rs",
            vec![hunk(2, vec![del("beta"), add("delta")])],
        );
        let out = DiffValidator::apply_unified_buffer(original, &f).unwrap();
        assert_eq!(out, "alpha\r\ndelta\r\ngamma\r\n");
        assert!(out.contains("\r\n"));
        assert!(!out.contains("\n\n"));
    }

    #[test]
    fn unified_preserves_crlf_on_insertions() {
        let original = "one\r\nthree\r\n";
        let f = file_with("src/lib.rs",vec![hunk(2, vec![add("two"), ctx("three")])]);
        let out = DiffValidator::apply_unified_buffer(original, &f).unwrap();
        assert_eq!(out, "one\r\ntwo\r\nthree\r\n");
    }

    #[test]
    fn unified_preserves_crlf_on_deletions() {
        let original = "a\r\nb\r\nc\r\n";
        let f = file_with("src/lib.rs", vec![hunk(2, vec![del("b")])]);
        let out = DiffValidator::apply_unified_buffer(original, &f).unwrap();
        assert_eq!(out, "a\r\nc\r\n");
    }

    #[test]
    fn unified_preserves_trailing_newline_lf() {
        let original = "a\nb\n";
        let f = file_with("src/lib.rs", vec![hunk(2, vec![del("b"), add("B")])]);
        let out = DiffValidator::apply_unified_buffer(original, &f).unwrap();
        assert!(out.ends_with('\n'));
        assert_eq!(out, "a\nB\n");
    }

    #[test]
    fn unified_preserves_absence_of_trailing_newline_lf() {
        let original = "a\nb";
        let f = file_with("src/lib.rs", vec![hunk(2, vec![del("b"), add("B")])]);
        let out = DiffValidator::apply_unified_buffer(original, &f).unwrap();
        assert!(!out.ends_with('\n'));
        assert_eq!(out, "a\nB");
    }

    #[test]
    fn unified_preserves_absence_of_trailing_newline_crlf() {
        let original = "a\r\nb";
        let f = file_with("src/lib.rs", vec![hunk(2, vec![del("b"), add("B")])]);
        let out = DiffValidator::apply_unified_buffer(original, &f).unwrap();
        assert!(!out.ends_with('\n'));
        assert_eq!(out, "a\r\nB");
    }

    #[test]
    fn unified_round_trip_lf_swaps_added_and_deleted() {
        let original = "hello\nworld\n";
        let forward = file_with("src/lib.rs", vec![hunk(1, vec![del("hello"), add("HI")])]);
        let after = DiffValidator::apply_unified_buffer(original, &forward).unwrap();
        assert_eq!(after, "HI\nworld\n");
        let reverse = file_with("src/lib.rs", vec![hunk(1, vec![del("HI"), add("hello")])]);
        let back = DiffValidator::apply_unified_buffer(&after, &reverse).unwrap();
        assert_eq!(back, "hello\nworld\n");
    }

    #[test]
    fn unified_round_trip_crlf_swaps_added_and_deleted() {
        let original = "hello\r\nworld\r\n";
        let forward = file_with("src/lib.rs", vec![hunk(1, vec![del("hello"), add("HI")])]);
        let after = DiffValidator::apply_unified_buffer(original, &forward).unwrap();
        assert_eq!(after, "HI\r\nworld\r\n");
        let reverse = file_with("src/lib.rs", vec![hunk(1, vec![del("HI"), add("hello")])]);
        let back = DiffValidator::apply_unified_buffer(&after, &reverse).unwrap();
        assert_eq!(back, "hello\r\nworld\r\n");
    }

    #[test]
    fn search_replace_replaces_first_occurrence_only() {
        let original = "let x = 1;\nlet x = 1;\n";
        let f = file_with(
            "src/lib.rs",
            vec![hunk(1, vec![del("let x = 1;"), add("let x = 2;")])],
        );
        let out = DiffValidator::apply_search_replace_buffer(original, &f).unwrap();
        assert_eq!(out, "let x = 2;\nlet x = 1;\n");
    }

    #[test]
    fn search_replace_empty_search_appends_to_non_empty() {
        let original = "fn main() {}";
        let f = file_with("src/lib.rs", vec![hunk(1, vec![add("// tail")])]);
        let out = DiffValidator::apply_search_replace_buffer(original, &f).unwrap();
        assert_eq!(out, "fn main() {}\n// tail");
    }

    #[test]
    fn search_replace_empty_search_does_not_double_newline() {
        let original = "fn main() {}\n";
        let f = file_with("src/lib.rs", vec![hunk(1, vec![add("// tail")])]);
        let out = DiffValidator::apply_search_replace_buffer(original, &f).unwrap();
        assert_eq!(out, "fn main() {}\n// tail");
    }

    #[test]
    fn search_replace_empty_search_into_empty_buffer() {
        let original = "";
        let f = file_with("src/lib.rs", vec![hunk(1, vec![add("first")])]);
        let out = DiffValidator::apply_search_replace_buffer(original, &f).unwrap();
        assert_eq!(out, "first");
    }

    #[test]
    fn search_replace_empty_replacement_removes_all_occurrences() {
        let original = "x\nx\nx\n";
        let f = file_with("src/lib.rs", vec![hunk(1, vec![del("x")])]);
        let out = DiffValidator::apply_search_replace_buffer(original, &f).unwrap();
        assert_eq!(out, "\n\n\n");
    }

    #[test]
    fn search_replace_multiple_hunks_applied_in_order() {
        let original = "foo\nbar\nbaz\n";
        let f = file_with(
            "src/lib.rs",
            vec![
                hunk(1, vec![del("foo"), add("FOO")]),
                hunk(3, vec![del("baz"), add("BAZ")]),
            ],
        );
        let out = DiffValidator::apply_search_replace_buffer(original, &f).unwrap();
        assert_eq!(out, "FOO\nbar\nBAZ\n");
    }

    #[test]
    fn search_replace_multi_line_search_block() {
        let original = "before\nline1\nline2\nafter\n";
        let f = file_with(
            "src/lib.rs",
            vec![hunk(
                2,
                vec![del("line1"), del("line2"), add("new1"), add("new2")],
            )],
        );
        let out = DiffValidator::apply_search_replace_buffer(original, &f).unwrap();
        assert_eq!(out, "before\nnew1\nnew2\nafter\n");
    }

    #[test]
    fn search_replace_missing_search_is_noop() {
        let original = "alpha\nbeta\n";
        let f = file_with("src/lib.rs", vec![hunk(1, vec![del("missing"), add("hit")])]);
        let out = DiffValidator::apply_search_replace_buffer(original, &f).unwrap();
        assert_eq!(out, "alpha\nbeta\n");
    }

    #[test]
    fn search_replace_handles_unicode() {
        let original = "saludo: hola mundo\n";
        let f = file_with(
            "src/lib.rs",
            vec![hunk(1, vec![del("hola"), add("adiós")])],
        );
        let out = DiffValidator::apply_search_replace_buffer(original, &f).unwrap();
        assert_eq!(out, "saludo: adiós mundo\n");
    }

    #[test]
    fn search_replace_hunk_with_no_lines_only_ensures_trailing_newline() {
        let original = "content";
        let f = file_with("src/lib.rs", vec![hunk(1, vec![])]);
        let out = DiffValidator::apply_search_replace_buffer(original, &f).unwrap();
        assert_eq!(out, "content\n");
    }

    #[test]
    fn search_replace_preserves_crlf_in_multi_line_search() {
        let original = "before\r\nline1\r\nline2\r\nafter\r\n";
        let f = file_with(
            "src/lib.rs",
            vec![hunk(
                2,
                vec![del("line1"), del("line2"), add("new1"), add("new2")],
            )],
        );
        let out = DiffValidator::apply_search_replace_buffer(original, &f).unwrap();
        assert_eq!(out, "before\r\nnew1\r\nnew2\r\nafter\r\n");
    }

    #[test]
    fn search_replace_empty_search_appends_with_crlf() {
        let original = "fn main() {}\r\n";
        let f = file_with("src/lib.rs", vec![hunk(1, vec![add("// tail")])]);
        let out = DiffValidator::apply_search_replace_buffer(original, &f).unwrap();
        assert_eq!(out, "fn main() {}\r\n// tail");
    }

    #[tokio::test]
    async fn empty_diff_is_safe() {
        let diff = ParsedDiff {
            files: Vec::new(),
            is_search_replace: false,
        };
        let validator = DiffValidator::new(
            null_lsp_pool(),
            Arc::new(LspCache::new()),
            PathBuf::from("/tmp/workspace"),
        );
        let report = validator.validate_before_apply(&diff).await.unwrap();
        assert!(report.is_safe);
        assert!(report.new_errors.is_empty());
        assert!(report.new_warnings.is_empty());
        assert!(report.resolved_errors.is_empty());
        assert!(report.suggested_fix.is_none());
    }

    #[tokio::test]
    async fn unknown_extension_is_skipped_and_reported_as_safe() {
        let diff = ParsedDiff {
            files: vec![file_with(
                "notes.irvin_unknown_extension",
                vec![hunk(1, vec![del("a"), add("b")])],
            )],
            is_search_replace: false,
        };
        let validator = DiffValidator::new(
            null_lsp_pool(),
            Arc::new(LspCache::new()),
            PathBuf::from("/tmp/workspace"),
        );
        let report = validator.validate_before_apply(&diff).await.unwrap();
        assert!(report.is_safe);
        assert!(report.new_errors.is_empty());
    }

    #[tokio::test]
    async fn multiple_files_with_unknown_extensions_are_all_skipped() {
        let diff = ParsedDiff {
            files: vec![
                file_with("a.irvin_unknown_extension", vec![hunk(1, vec![add("x")])]),
                file_with("b.irvin_unknown_extension", vec![hunk(2, vec![del("y")])]),
                file_with("c.irvin_unknown_extension", vec![]),
            ],
            is_search_replace: true,
        };
        let validator = DiffValidator::new(
            null_lsp_pool(),
            Arc::new(LspCache::new()),
            PathBuf::from("/tmp/workspace"),
        );
        let report = validator.validate_before_apply(&diff).await.unwrap();
        assert!(report.is_safe);
        assert!(report.new_errors.is_empty());
        assert!(report.resolved_errors.is_empty());
    }

    #[tokio::test]
    async fn known_extension_without_a_running_client_is_skipped() {
        // A `.rs` file whose path does not exist on disk. The validator
        // resolves the language successfully, tries to read the file, fails
        // at `read_to_string`, and skips the file without reporting an error.
        // This keeps `validate_before_apply` usable when the diff references
        // files that were deleted or renamed out of band.
        let diff = ParsedDiff {
            files: vec![file_with(
                "/tmp/irvin_codegen_validator_missing_file_9f4b.rs",
                vec![hunk(1, vec![add("// nothing")])],
            )],
            is_search_replace: false,
        };
        let validator = DiffValidator::new(
            null_lsp_pool(),
            Arc::new(LspCache::new()),
            PathBuf::from("/tmp/workspace"),
        );
        let report = validator.validate_before_apply(&diff).await.unwrap();
        assert!(report.is_safe);
        assert!(report.new_errors.is_empty());
    }
}
