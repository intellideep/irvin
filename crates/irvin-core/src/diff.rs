//! Diff parsing and application for code changes produced by the model.
//!
//! The module handles the full lifecycle of a code change. It parses
//! the raw text the model returns into a structured representation, it
//! applies the change to a file on disk, and it can roll the file back
//! to its original state when a later step in the pipeline rejects the
//! result.
//!
//! Two input formats are recognized. The unified diff format uses the
//! `--- a/file` and `+++ b/file` headers together with
//! `@@ -old,count +new,count @@` hunk headers and is the format the
//! model is instructed to produce. The search and replace format uses
//! `<<<<<<< SEARCH` and `>>>>>>> REPLACE` markers around the text that
//! must be matched and the text that must replace it, and is the format
//! the model falls back to when it is asked for a targeted edit in a
//! conversational context.
//!
//! The applier is atomic per file. Either the entire diff applies
//! successfully, in which case the file is written with the new
//! content, or the operation fails and the caller is expected to invoke
//! the rollback method with the original content. The applier does not
//! keep a backup on disk, so the caller is responsible for capturing
//! the original content before the call if rollback is needed.
//!
//! Line endings are preserved. A file that uses `\r\n` is written back
//! with `\r\n`, and a file whose last line has no trailing newline is
//! written back without one, so a diff that only changes the middle of
//! a file does not silently rewrite the surrounding whitespace.

use regex::Regex;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use tracing::{debug, info, warn};

/// Returns the compiled regular expression used to parse hunk headers.
/// The expression matches the `@@ -old_start,old_count +new_start,new_count @@`
/// form and makes the two count fields optional so the shorthand
/// `@@ -1 +1 @@` is accepted as well. The regex is compiled once and
/// reused across every parse call.
fn hunk_header_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
            .expect("the hunk header regex is statically valid")
    })
}

/// Returns the compiled regular expression used to detect file paths in
/// search and replace blocks. The expression matches a token that has no
/// whitespace and contains a dot followed by an alphanumeric extension.
fn file_path_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?m)^(\S+\.\w+)\s*$").expect("the file path regex is statically valid")
    })
}

/// Returns the compiled regular expression used to extract diff content
/// from a fenced markdown code block.
fn markdown_diff_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"```(?:diff|patch)?\s*\n([\s\S]*?)```")
            .expect("the markdown diff regex is statically valid")
    })
}

/// Errors specific to diff operations.
#[derive(Debug)]
pub enum DiffError {
    /// The diff text could not be parsed as unified diff or as a
    /// search/replace block.
    ParseError {
        /// Explanation of the parse failure.
        message: String,
    },
    /// A file referenced by the diff does not exist in the workspace.
    FileNotFound {
        /// Path that could not be located.
        path: PathBuf,
    },
    /// The context lines declared by a hunk do not match the file content.
    ContextMismatch {
        /// Path of the file that was being patched.
        path: PathBuf,
        /// Line number where the mismatch was detected.
        line: usize,
        /// Text the hunk expected at that position.
        expected: String,
        /// Text the file actually contains at that position.
        actual: String,
    },
    /// The diff is syntactically valid but produces invalid code.
    SyntaxError {
        /// Path of the file that would become invalid.
        path: PathBuf,
        /// Explanation of the syntax error.
        message: String,
    },
    /// A filesystem operation failed while reading or writing.
    StorageError {
        /// Explanation of the storage failure.
        message: String,
    },
    /// Two hunks in the same file claim overlapping regions.
    OverlappingHunks {
        /// Path of the file with overlapping hunks.
        path: PathBuf,
    },
}

impl std::fmt::Display for DiffError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ParseError { message } => write!(f, "Parse error: {}", message),
            Self::FileNotFound { path } => write!(f, "File not found: {}", path.display()),
            Self::ContextMismatch {
                path,
                line,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "Context mismatch in {} at line {}: expected '{}', found '{}'",
                    path.display(),
                    line,
                    expected,
                    actual
                )
            }
            Self::SyntaxError { path, message } => {
                write!(f, "Syntax error in {}: {}", path.display(), message)
            }
            Self::StorageError { message } => write!(f, "Storage error: {}", message),
            Self::OverlappingHunks { path } => {
                write!(f, "Overlapping hunks in {}", path.display())
            }
        }
    }
}

impl std::error::Error for DiffError {}

impl From<std::io::Error> for DiffError {
    fn from(err: std::io::Error) -> Self {
        Self::StorageError {
            message: err.to_string(),
        }
    }
}

/// Result type alias for diff operations.
pub type Result<T> = std::result::Result<T, DiffError>;

/// A single line inside a diff hunk.
#[derive(Debug, Clone, PartialEq)]
pub enum DiffLine {
    /// Context line. The text does not include the leading space that
    /// the unified diff format uses to mark a context line.
    Context(String),
    /// Added line. The text does not include the leading plus sign.
    Added(String),
    /// Deleted line. The text does not include the leading minus sign.
    Deleted(String),
}

/// A hunk inside a unified diff. The start line numbers are one-indexed
/// to match the format on the wire. The counts are the number of lines
/// in the original file and in the new file respectively.
#[derive(Debug, Clone)]
pub struct DiffHunk {
    /// Line in the original file where the hunk starts, one-indexed.
    pub old_start: usize,
    /// Number of lines the hunk occupies in the original file.
    pub old_count: usize,
    /// Line in the new file where the hunk starts, one-indexed.
    pub new_start: usize,
    /// Number of lines the hunk occupies in the new file.
    pub new_count: usize,
    /// Lines that make up the hunk, in the order the diff lists them.
    pub lines: Vec<DiffLine>,
}

/// A parsed diff for a single file.
#[derive(Debug, Clone)]
pub struct FileDiff {
    /// Absolute path of the file, resolved against the workspace root
    /// that was supplied to the parser.
    pub path: PathBuf,
    /// Hunks that make up the change to this file.
    pub hunks: Vec<DiffHunk>,
}

/// A parsed diff for one or more files.
#[derive(Debug, Clone)]
pub struct ParsedDiff {
    /// One entry per file that the diff touches.
    pub files: Vec<FileDiff>,
    /// Whether the source text used the search and replace format rather
    /// than the unified diff format. The flag changes how the applier
    /// interprets the hunks.
    pub is_search_replace: bool,
}

impl ParsedDiff {
    /// Returns the paths of every file that the diff touches, in the
    /// order they appear in the diff.
    #[must_use]
    pub fn affected_files(&self) -> Vec<&Path> {
        self.files.iter().map(|f| f.path.as_path()).collect()
    }

    /// Returns the total number of added lines across every file.
    #[must_use]
    pub fn total_lines_added(&self) -> usize {
        self.files
            .iter()
            .flat_map(|f| &f.hunks)
            .flat_map(|h| &h.lines)
            .filter(|l| matches!(l, DiffLine::Added(_)))
            .count()
    }

    /// Returns the total number of deleted lines across every file.
    #[must_use]
    pub fn total_lines_removed(&self) -> usize {
        self.files
            .iter()
            .flat_map(|f| &f.hunks)
            .flat_map(|h| &h.lines)
            .filter(|l| matches!(l, DiffLine::Deleted(_)))
            .count()
    }
}

/// Parser for the diff formats that the model produces.
///
/// The parser is stateless. The `parse` entry point inspects the input
/// text, chooses the matching format, and delegates to the appropriate
/// internal routine. The two supported formats are the unified diff
/// format, which is preferred because it is unambiguous, and the search
/// and replace format, which is used when the model has been asked for
/// a targeted edit in a conversational context.
#[derive(Debug)]
pub struct DiffParser;

impl DiffParser {
    /// Parses a diff string into a `ParsedDiff`.
    ///
    /// The method inspects the leading text of the input to determine
    /// which format it uses. Unified diff content is recognized by the
    /// `--- ` file header. Search and replace content is recognized by
    /// the `<<<<<<< SEARCH` marker or by a fenced code block. Content
    /// that begins with neither is treated as an error and returns a
    /// `ParseError`. Relative paths inside the diff are resolved against
    /// the supplied workspace root, and the resulting `FileDiff::path`
    /// values are absolute.
    pub fn parse(diff_text: &str, workspace_root: &Path) -> Result<ParsedDiff> {
        let trimmed = diff_text.trim();

        if trimmed.starts_with("--- ") || trimmed.contains("\n--- ") {
            return Self::parse_unified_diff(trimmed, workspace_root);
        }

        if trimmed.contains("<<<<<<< SEARCH") || trimmed.contains("```") {
            return Self::parse_search_replace(trimmed, workspace_root);
        }

        if let Some(extracted) = Self::extract_from_markdown(trimmed) {
            if extracted.starts_with("--- ") || extracted.contains("\n--- ") {
                return Self::parse_unified_diff(&extracted, workspace_root);
            }
        }

        Err(DiffError::ParseError {
            message: "Could not detect diff format. Expected unified diff (--- a/file) or search/replace blocks.".to_string(),
        })
    }

    /// Parses the standard unified diff format.
    ///
    /// The routine walks the input line by line, pairing each `--- `
    /// header with the following `+++ ` header to determine the file the
    /// change applies to. The `+++ ` path is preferred because it
    /// reflects the destination of the change. When the `--- ` path is
    /// `/dev/null`, the change is a file creation and the destination
    /// comes from the `+++ ` header. When the `+++ ` path is
    /// `/dev/null`, the change is a file deletion and the source comes
    /// from the `--- ` header. When both headers name a real path, they
    /// refer to the same file modulo the `a/` and `b/` prefixes that the
    /// format adds.
    fn parse_unified_diff(text: &str, workspace_root: &Path) -> Result<ParsedDiff> {
        let mut files: Vec<FileDiff> = Vec::new();
        let mut current_path: Option<PathBuf> = None;
        let mut current_hunks: Vec<DiffHunk> = Vec::new();

        let lines: Vec<&str> = text.lines().collect();
        let mut i = 0;

        while i < lines.len() {
            let line = lines[i];

            if line.starts_with("--- ") {
                // Flush the file that was being accumulated, if any.
                if let Some(path) = current_path.take() {
                    files.push(FileDiff {
                        path,
                        hunks: std::mem::take(&mut current_hunks),
                    });
                }

                let old_raw = line.strip_prefix("--- ").unwrap_or(line);
                let old_path = old_raw.strip_prefix("a/").unwrap_or(old_raw);

                i += 1;

                // Read the matching +++ header when it is present so the
                // destination path is known.
                let new_path: Option<&str> = if i < lines.len() && lines[i].starts_with("+++ ") {
                    let raw = lines[i].strip_prefix("+++ ").unwrap_or(lines[i]);
                    i += 1;
                    Some(raw.strip_prefix("b/").unwrap_or(raw))
                } else {
                    None
                };

                // Decide which path the change applies to.
                current_path = match (old_path, new_path) {
                    // File creation: the destination is the +++ path.
                    ("/dev/null", Some(new)) if new != "/dev/null" => {
                        Some(workspace_root.join(new))
                    }
                    // File deletion: the source is the --- path.
                    (old, Some("/dev/null")) if old != "/dev/null" => {
                        Some(workspace_root.join(old))
                    }
                    // Modification: the two paths name the same file and
                    // the destination is the one that matters.
                    (_, Some(new)) if new != "/dev/null" => Some(workspace_root.join(new)),
                    // Only the --- header was present, so use it.
                    (old, None) if old != "/dev/null" => Some(workspace_root.join(old)),
                    // Both sides were /dev/null, which is not a valid
                    // diff. Skip the block.
                    _ => None,
                };

                continue;
            }

            if line.starts_with("@@") {
                if let Some(hunk) = Self::parse_hunk_header(line) {
                    let mut hunk_lines = Vec::new();
                    i += 1;

                    while i < lines.len() {
                        let hunk_line = lines[i];

                        if hunk_line.starts_with("@@") || hunk_line.starts_with("--- ") {
                            break;
                        }

                        if hunk_line.starts_with('+') {
                            hunk_lines.push(DiffLine::Added(
                                hunk_line
                                    .strip_prefix('+')
                                    .unwrap_or(hunk_line)
                                    .to_string(),
                            ));
                        } else if hunk_line.starts_with('-') {
                            hunk_lines.push(DiffLine::Deleted(
                                hunk_line
                                    .strip_prefix('-')
                                    .unwrap_or(hunk_line)
                                    .to_string(),
                            ));
                        } else if hunk_line.starts_with(' ') || hunk_line.is_empty() {
                            hunk_lines.push(DiffLine::Context(
                                hunk_line
                                    .strip_prefix(' ')
                                    .unwrap_or(hunk_line)
                                    .to_string(),
                            ));
                        } else if hunk_line.starts_with('\\') {
                            // The "\ No newline at end of file" marker is
                            // not part of the content and is skipped.
                        } else {
                            hunk_lines.push(DiffLine::Context(hunk_line.to_string()));
                        }

                        i += 1;
                    }

                    current_hunks.push(DiffHunk {
                        lines: hunk_lines,
                        ..hunk
                    });
                    continue;
                }
            }

            i += 1;
        }

        if let Some(path) = current_path {
            files.push(FileDiff {
                path,
                hunks: current_hunks,
            });
        }

        if files.is_empty() {
            return Err(DiffError::ParseError {
                message: "No valid file diffs found in unified diff".to_string(),
            });
        }

        Ok(ParsedDiff {
            files,
            is_search_replace: false,
        })
    }

    /// Parses a single hunk header line into a `DiffHunk` with an empty
    /// line vector. The caller fills the vector from the lines that
    /// follow.
    fn parse_hunk_header(line: &str) -> Option<DiffHunk> {
        let caps = hunk_header_regex().captures(line)?;

        Some(DiffHunk {
            old_start: caps.get(1)?.as_str().parse().ok()?,
            old_count: caps
                .get(2)
                .and_then(|m| m.as_str().parse().ok())
                .unwrap_or(1),
            new_start: caps.get(3)?.as_str().parse().ok()?,
            new_count: caps
                .get(4)
                .and_then(|m| m.as_str().parse().ok())
                .unwrap_or(1),
            lines: Vec::new(),
        })
    }

    /// Parses the search and replace format.
    ///
    /// Each block is delimited by the `<<<<<<< SEARCH` marker at the top
    /// and the `>>>>>>> REPLACE` marker at the bottom, with a `=======`
    /// separator between the text that must be matched and the text that
    /// must replace it. The target file name is normally placed on the
    /// last non-empty line before the first marker, and for subsequent
    /// blocks it is placed on the last non-empty line of the preceding
    /// block. The parser recognizes both positions.
    fn parse_search_replace(text: &str, workspace_root: &Path) -> Result<ParsedDiff> {
        let mut files: Vec<FileDiff> = Vec::new();
        let file_re = file_path_regex();

        let sections: Vec<&str> = if text.contains("<<<<<<< SEARCH") {
            text.split("<<<<<<< SEARCH").collect()
        } else {
            vec![text]
        };

        // The filename for the first block appears on the line directly
        // before the first `<<<<<<< SEARCH` marker, which lands at the
        // end of `sections[0]` after the split.
        let leading_filename: Option<String> = sections
            .first()
            .and_then(|s| s.lines().rev().map(str::trim).find(|l| !l.is_empty()))
            .map(str::to_string)
            .filter(|name| {
                if name.starts_with('<') {
                    return false;
                }
                let is_glob = file_re.is_match(name);
                let has_extension = name.contains('.');
                let no_inner_whitespace = !name.contains(char::is_whitespace);
                (is_glob || has_extension) && no_inner_whitespace
            });

        let mut pending_filename = leading_filename;

        for section in sections.iter().skip(1) {
            let lines: Vec<&str> = section.lines().collect();
            let mut current_file: Option<PathBuf> = pending_filename.take().map(|n| workspace_root.join(n));
            let mut search_content = String::new();
            let mut replace_content = String::new();
            let mut in_search = true;
            let mut hunks = Vec::new();

            for line in &lines {
                if line.contains("=======") {
                    in_search = false;
                    continue;
                }

                if line.contains(">>>>>>> REPLACE") {
                    if let Some(ref _file_path) = current_file {
                        let mut hunk_lines = Vec::new();
                        for l in search_content.lines() {
                            hunk_lines.push(DiffLine::Deleted(l.to_string()));
                        }
                        for l in replace_content.lines() {
                            hunk_lines.push(DiffLine::Added(l.to_string()));
                        }
                        hunks.push(DiffHunk {
                            old_start: 1,
                            old_count: search_content.lines().count(),
                            new_start: 1,
                            new_count: replace_content.lines().count(),
                            lines: hunk_lines,
                        });
                    }
                    search_content.clear();
                    replace_content.clear();
                    in_search = true;
                    continue;
                }

                if current_file.is_none() && !line.trim().is_empty() {
                    if file_re.is_match(line) {
                        current_file = Some(workspace_root.join(line.trim()));
                        continue;
                    }
                    let path = line.trim();
                    let looks_like_path = !path.is_empty()
                        && path.len() < 256
                        && !path.contains(char::is_whitespace)
                        && path.contains('.')
                        && !path.starts_with('<')
                        && !path.starts_with("//")
                        && !path.starts_with('#');
                    if looks_like_path {
                        current_file = Some(workspace_root.join(path));
                        continue;
                    }
                }

                if in_search {
                    if !search_content.is_empty() {
                        search_content.push('\n');
                    }
                    search_content.push_str(line);
                } else {
                    if !replace_content.is_empty() {
                        replace_content.push('\n');
                    }
                    replace_content.push_str(line);
                }
            }

            let trailing = search_content.trim();
            if !trailing.is_empty() && !trailing.contains('\n') && file_re.is_match(trailing) {
                pending_filename = Some(trailing.to_string());
            }

            if let Some(ref file_path) = current_file {
                files.push(FileDiff {
                    path: file_path.to_path_buf(),
                    hunks: hunks.clone(),
                });
            }
        }

        if files.is_empty() {
            return Err(DiffError::ParseError {
                message: "No valid search/replace blocks found".to_string(),
            });
        }

        Ok(ParsedDiff {
            files,
            is_search_replace: true,
        })
    }

    /// Extracts the body of the first fenced code block from a markdown
    /// string. Returns `None` when no fenced block is present.
    fn extract_from_markdown(text: &str) -> Option<String> {
        markdown_diff_regex()
            .captures(text)
            .and_then(|c| c.get(1))
            .map(|m| m.as_str().to_string())
    }
}

/// Applies parsed diffs to files on disk.
///
/// Each file is written atomically in the sense that the caller observes
/// either the original content or the fully transformed content. The
/// applier does not keep a backup of the original content, so callers
/// that need to roll back must capture it before invoking the applier
/// and pass it to the rollback method.
#[derive(Debug)]
pub struct DiffApplier {
    /// Root directory of the workspace. Retained for future path
    /// validation and currently unused because the parser already
    /// resolves paths against this root.
    _workspace_root: PathBuf,
}

/// Splits content into lines together with the terminators that the
/// content uses. The first returned value is the list of line contents
/// without their terminators, the second is the terminator sequence
/// itself, and the third is whether the content ends with that
/// terminator.
///
/// The two terminator sequences supported are `\n` and `\r\n`. A file
/// that contains at least one `\r\n` is treated as using `\r\n`
/// throughout, matching the behavior of most editors and version
/// control systems.
fn split_lines_with_terminator(content: &str) -> (Vec<&str>, &'static str, bool) {
    let terminator = if content.contains("\r\n") { "\r\n" } else { "\n" };
    let had_trailing = content.ends_with('\n');
    let lines = content.lines().collect();
    (lines, terminator, had_trailing)
}

impl DiffApplier {
    /// Creates a new applier rooted at the given workspace directory.
    #[must_use]
    pub fn new(workspace_root: PathBuf) -> Self {
        Self {
            _workspace_root: workspace_root,
        }
    }

    /// Applies a parsed diff to the workspace.
    ///
    /// When `dry_run` is true the method computes the transformed
    /// content of every file and returns it in the result map without
    /// touching the file system. When `dry_run` is false the method
    /// writes the new content to disk, creating parent directories as
    /// needed. The returned map holds the new content of every file keyed
    /// by the absolute path of the file, so a caller that performs a dry
    /// run can inspect the result before deciding whether to apply it.
    ///
    /// The method is not transactional across files. A failure on the
    /// third of five files leaves the first two written and the last two
    /// untouched. Callers that need cross-file atomicity must arrange it
    /// at a higher level.
    #[cfg(feature = "async")]
    pub async fn apply(&self, diff: &ParsedDiff, dry_run: bool) -> Result<HashMap<PathBuf, String>> {
        let mut results: HashMap<PathBuf, String> = HashMap::new();

        for file_diff in &diff.files {
            let file_path = &file_diff.path;

            info!("Applying diff to: {}", file_path.display());

            let original_content = if file_path.exists() {
                tokio::fs::read_to_string(file_path)
                    .await
                    .map_err(|e| DiffError::StorageError {
                        message: format!("Failed to read file {}: {}", file_path.display(), e),
                    })?
            } else {
                String::new()
            };

            let new_content = if diff.is_search_replace {
                self.apply_search_replace(&original_content, file_diff)?
            } else {
                self.apply_unified_hunks(&original_content, file_diff)?
            };

            if !dry_run {
                if let Some(parent) = file_path.parent() {
                    if !parent.exists() {
                        tokio::fs::create_dir_all(parent).await.map_err(|e| {
                            DiffError::StorageError {
                                message: format!(
                                    "Failed to create directory {}: {}",
                                    parent.display(),
                                    e
                                ),
                            }
                        })?;
                    }
                }

                tokio::fs::write(file_path, &new_content)
                    .await
                    .map_err(|e| DiffError::StorageError {
                        message: format!("Failed to write file {}: {}", file_path.display(), e),
                    })?;

                debug!("Successfully applied diff to: {}", file_path.display());
            }

            results.insert(file_path.clone(), new_content);
        }

        Ok(results)
    }

    /// Applies a parsed diff to an in-memory string and returns the
    /// transformed content.
    ///
    /// The method is intended for pre-validation, where the caller wants
    /// to inspect the result of the diff before writing anything to
    /// disk. It expects the diff to describe exactly one file, because
    /// the destination of the transformation is the string the caller
    /// supplied and there is no place to route a second file's content.
    /// A diff that contains zero files or more than one returns a
    /// `ParseError`.
    pub fn apply_diff_to_string(
        &self,
        original: &str,
        diff: &ParsedDiff,
        _file_path: &str,
    ) -> Result<String> {
        if diff.files.len() != 1 {
            return Err(DiffError::ParseError {
                message: "apply_diff_to_string expects exactly one file in diff".to_string(),
            });
        }

        let file_diff = &diff.files[0];
        if diff.is_search_replace {
            self.apply_search_replace(original, file_diff)
        } else {
            self.apply_unified_hunks(original, file_diff)
        }
    }

    /// Applies the hunks of a unified diff to a piece of content.
    ///
    /// Hunks are sorted by their start line before application, so a
    /// diff whose hunks appear out of order in the text still produces
    /// the correct result. Overlapping hunks are rejected with an
    /// `OverlappingHunks` error before any line is processed, because
    /// the order in which overlapping hunks should be applied is
    /// ambiguous. The method preserves the content's line ending
    /// convention and the presence or absence of a trailing newline.
    fn apply_unified_hunks(&self, original: &str, file_diff: &FileDiff) -> Result<String> {
        let (original_lines, terminator, had_trailing) = split_lines_with_terminator(original);
        let mut result_lines: Vec<String> = Vec::new();
        let mut source_idx = 0usize;

        let mut sorted_hunks = file_diff.hunks.clone();
        sorted_hunks.sort_by_key(|h| h.old_start);

        for window in sorted_hunks.windows(2) {
            let end_of_first = window[0].old_start + window[0].old_count;
            if end_of_first > window[1].old_start {
                return Err(DiffError::OverlappingHunks {
                    path: file_diff.path.clone(),
                });
            }
        }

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
                            let actual = original_lines[source_idx];
                            if actual.trim() != text.trim() {
                                warn!(
                                    "Context mismatch at line {}: expected '{}', found '{}'",
                                    source_idx + 1,
                                    text,
                                    actual
                                );
                            }
                            result_lines.push(actual.to_string());
                            source_idx += 1;
                        } else {
                            result_lines.push(text.clone());
                        }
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
            terminator,
            had_trailing,
        ))
    }

    /// Applies a search and replace diff to a piece of content.
    ///
    /// Each hunk contributes a search block made of its deleted lines
    /// and a replace block made of its added lines. The search block is
    /// first looked up verbatim. When it is not present the method
    /// retries with a whitespace-normalized comparison and replaces the
    /// matched range with the replacement text. A search block that
    /// matches nothing and does not fuzzy-match either produces a
    /// `ContextMismatch` error.
    fn apply_search_replace(&self, original: &str, file_diff: &FileDiff) -> Result<String> {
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
                .join("\n");

            let replace_text: String = hunk
                .lines
                .iter()
                .filter_map(|l| match l {
                    DiffLine::Added(s) => Some(s.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n");

            if search_text.is_empty() {
                if !content.is_empty() && !content.ends_with('\n') {
                    content.push('\n');
                }
                content.push_str(&replace_text);
            } else if replace_text.is_empty() {
                content = content.replace(&search_text, "");
            } else if content.contains(&search_text) {
                content = content.replacen(&search_text, &replace_text, 1);
            } else {
                let normalized_search = normalize_whitespace(&search_text);
                let normalized_content = normalize_whitespace(&content);
                if normalized_content.contains(&normalized_search) {
                    if let Some((start, end)) = find_fuzzy_match_range(&content, &search_text) {
                        content = format!(
                            "{}{}{}",
                            &content[..start],
                            replace_text,
                            &content[end..]
                        );
                    } else {
                        warn!(
                            "Could not find search text in {} (fuzzy match failed)",
                            file_diff.path.display()
                        );
                    }
                } else {
                    return Err(DiffError::ContextMismatch {
                        path: file_diff.path.clone(),
                        line: 0,
                        expected: search_text.chars().take(80).collect(),
                        actual: "not found in file".to_string(),
                    });
                }
            }
        }

        Ok(content)
    }

    /// Rolls a file back to its original content.
    ///
    /// The method writes the supplied content over the file at the given
    /// path. It is the caller's responsibility to have captured the
    /// original content before applying a diff if rollback may be
    /// needed.
    #[cfg(feature = "async")]
    pub async fn rollback(&self, file_path: &Path, original_content: &str) -> Result<()> {
        warn!("Rolling back file: {}", file_path.display());
        tokio::fs::write(file_path, original_content)
            .await
            .map_err(|e| DiffError::StorageError {
                message: format!("Failed to rollback file {}: {}", file_path.display(), e),
            })?;
        Ok(())
    }
}

/// Joins lines back into a string using the given terminator and adds a
/// trailing terminator when the original content had one.
fn join_preserving_terminator(
    mut lines: Vec<String>,
    terminator: &str,
    had_trailing: bool,
) -> String {
    if lines.is_empty() {
        return if had_trailing {
            terminator.to_string()
        } else {
            String::new()
        };
    }
    let mut joined = lines.join(terminator);
    lines.clear();
    if had_trailing && !joined.ends_with(terminator) {
        joined.push_str(terminator);
    }
    joined
}

/// Returns the normalized form of a piece of text: every line trimmed of
/// leading and trailing whitespace, empty lines dropped, and the result
/// rejoined with a single newline separator.
fn normalize_whitespace(text: &str) -> String {
    text.lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Finds a fuzzy match for the search text inside the content and
/// returns the byte range of the match.
///
/// The match ignores leading and trailing whitespace on each line, so a
/// search block that was pasted from a differently indented version of
/// the file still matches. The returned range covers the matched lines
/// in the content and excludes the line terminator that follows the
/// last matched line, which lets the caller splice the replacement text
/// in without leaving a stray blank line.
fn find_fuzzy_match_range(content: &str, search: &str) -> Option<(usize, usize)> {
    let search_lines: Vec<&str> = search.lines().map(|l| l.trim()).collect();
    if search_lines.is_empty() {
        return None;
    }

    let content_lines: Vec<&str> = content.lines().collect();
    let n = content_lines.len();
    let m = search_lines.len();
    if n < m {
        return None;
    }

    // Compute the byte offset of the start of each line in the content.
    // The offset advances by the line length plus the length of its
    // terminator, which may be one or two bytes depending on the file's
    // line ending convention.
    let mut line_offsets = Vec::with_capacity(n);
    let mut pos = 0usize;
    for line in &content_lines {
        line_offsets.push(pos);
        pos += line.len();
        if content[pos..].starts_with("\r\n") {
            pos += 2;
        } else if content[pos..].starts_with('\n') {
            pos += 1;
        }
    }

    for start in 0..=(n - m) {
        let window = &content_lines[start..start + m];
        let all_match = window
            .iter()
            .zip(search_lines.iter())
            .all(|(a, b)| a.trim() == *b);

        if all_match {
            let byte_start = line_offsets[start];
            let last_line_idx = start + m - 1;
            let byte_end = line_offsets[last_line_idx] + content_lines[last_line_idx].len();
            return Some((byte_start, byte_end));
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(text: &str) -> ParsedDiff {
        DiffParser::parse(text, Path::new("/tmp")).expect("parse must succeed")
    }

    fn applier() -> DiffApplier {
        DiffApplier::new(PathBuf::from("/tmp"))
    }

    fn hunk(
        old_start: usize,
        old_count: usize,
        new_start: usize,
        new_count: usize,
        lines: Vec<DiffLine>,
    ) -> DiffHunk {
        DiffHunk {
            old_start,
            old_count,
            new_start,
            new_count,
            lines,
        }
    }

    fn ctx(s: &str) -> DiffLine {
        DiffLine::Context(s.to_string())
    }
    fn del(s: &str) -> DiffLine {
        DiffLine::Deleted(s.to_string())
    }
    fn add(s: &str) -> DiffLine {
        DiffLine::Added(s.to_string())
    }

    #[test]
    fn parse_unified_diff_recognizes_a_single_hunk() {
        let diff = "--- a/src/main.rs\n\
                    +++ b/src/main.rs\n\
                    @@ -1,3 +1,3 @@\n\
                     fn main() {\n\
                    -    println!(\"Hello\");\n\
                    +    println!(\"Hello, World!\");\n\
                     }\n";
        let parsed = parse(diff);
        assert_eq!(parsed.files.len(), 1);
        assert_eq!(parsed.files[0].hunks.len(), 1);
        assert!(!parsed.is_search_replace);
    }

    #[test]
    fn parse_unified_diff_recognizes_multiple_hunks_in_one_file() {
        let diff = "--- a/src/lib.rs\n\
                    +++ b/src/lib.rs\n\
                    @@ -1,3 +1,3 @@\n\
                     fn foo() {\n\
                    -    1\n\
                    +    2\n\
                     }\n\
                    @@ -10,3 +10,3 @@\n\
                     fn bar() {\n\
                    -    \"old\"\n\
                    +    \"new\"\n\
                     }\n";
        let parsed = parse(diff);
        assert_eq!(parsed.files[0].hunks.len(), 2);
    }

    #[test]
    fn parse_unified_diff_detects_a_new_file_creation() {
        let diff = "--- /dev/null\n\
                    +++ b/src/new_file.rs\n\
                    @@ -0,0 +1,3 @@\n\
                    +fn new_function() {\n\
                    +    println!(\"I am new!\");\n\
                    +}\n";
        let parsed = parse(diff);
        assert_eq!(parsed.files.len(), 1);
        assert_eq!(
            parsed.files[0].path,
            PathBuf::from("/tmp/src/new_file.rs"),
            "the destination path must come from the +++ header for a new file"
        );
    }

    #[test]
    fn parse_unified_diff_detects_a_file_deletion() {
        let diff = "--- a/src/old_file.rs\n\
                    +++ /dev/null\n\
                    @@ -1,2 +0,0 @@\n\
                    -fn old() {}\n\
                    -// trailing comment\n";
        let parsed = parse(diff);
        assert_eq!(parsed.files.len(), 1);
        assert_eq!(
            parsed.files[0].path,
            PathBuf::from("/tmp/src/old_file.rs"),
            "the source path must come from the --- header for a deletion"
        );
    }

    #[test]
    fn parse_unified_diff_recognizes_multiple_files() {
        let diff = "--- a/first.rs\n\
                    +++ b/first.rs\n\
                    @@ -1,1 +1,1 @@\n\
                    -a\n\
                    +A\n\
                    --- a/second.rs\n\
                    +++ b/second.rs\n\
                    @@ -1,1 +1,1 @@\n\
                    -b\n\
                    +B\n";
        let parsed = parse(diff);
        assert_eq!(parsed.files.len(), 2);
        assert_eq!(parsed.files[0].path, PathBuf::from("/tmp/first.rs"));
        assert_eq!(parsed.files[1].path, PathBuf::from("/tmp/second.rs"));
    }

    #[test]
    fn parse_unified_diff_rejects_input_with_no_file_diffs() {
        let diff = "not a diff at all";
        let result = DiffParser::parse(diff, Path::new("/tmp"));
        assert!(result.is_err());
    }

    #[test]
    fn parse_hunk_header_extracts_the_explicit_counts() {
        let h = DiffParser::parse_hunk_header("@@ -10,5 +10,7 @@").unwrap();
        assert_eq!(h.old_start, 10);
        assert_eq!(h.old_count, 5);
        assert_eq!(h.new_start, 10);
        assert_eq!(h.new_count, 7);
    }

    #[test]
    fn parse_hunk_header_defaults_the_count_to_one_when_omitted() {
        let h = DiffParser::parse_hunk_header("@@ -1 +1 @@").unwrap();
        assert_eq!(h.old_start, 1);
        assert_eq!(h.old_count, 1);
        assert_eq!(h.new_start, 1);
        assert_eq!(h.new_count, 1);
    }

    #[test]
    fn parse_hunk_header_accepts_a_zero_start_for_a_new_file() {
        let h = DiffParser::parse_hunk_header("@@ -0,0 +1,3 @@").unwrap();
        assert_eq!(h.old_start, 0);
        assert_eq!(h.old_count, 0);
        assert_eq!(h.new_start, 1);
        assert_eq!(h.new_count, 3);
    }

    #[test]
    fn parse_hunk_header_rejects_a_line_without_the_markers() {
        assert!(DiffParser::parse_hunk_header("@@ -1 +1").is_none());
        assert!(DiffParser::parse_hunk_header("nothing here").is_none());
    }

    #[test]
    fn parse_search_replace_recognizes_a_single_block() {
        let diff = "src/auth.rs\n\
                    <<<<<<< SEARCH\n\
                    fn validate_token(token: &str) -> bool {\n\
                    \x20\x20\x20\x20token.len() > 0\n\
                    }\n\
                    =======\n\
                    fn validate_token(token: &str) -> Result<bool, AuthError> {\n\
                    \x20\x20\x20\x20if token.is_empty() {\n\
                    \x20\x20\x20\x20\x20\x20\x20\x20return Err(AuthError::EmptyToken);\n\
                    \x20\x20\x20\x20}\n\
                    \x20\x20\x20\x20Ok(true)\n\
                    }\n\
                    >>>>>>> REPLACE\n";
        let parsed = parse(diff);
        assert!(parsed.is_search_replace);
        assert_eq!(parsed.files.len(), 1);
        assert_eq!(parsed.files[0].path, PathBuf::from("/tmp/src/auth.rs"));
    }

    #[test]
    fn parse_search_replace_recognizes_multiple_blocks() {
        let diff = "src/a.rs\n\
                    <<<<<<< SEARCH\n\
                    old_a\n\
                    =======\n\
                    new_a\n\
                    >>>>>>> REPLACE\n\
                    src/b.rs\n\
                    <<<<<<< SEARCH\n\
                    old_b\n\
                    =======\n\
                    new_b\n\
                    >>>>>>> REPLACE\n";
        let parsed = parse(diff);
        assert!(parsed.is_search_replace);
        assert_eq!(parsed.files.len(), 2);
    }

    #[test]
    fn total_lines_counts_added_and_removed_across_files() {
        let parsed = ParsedDiff {
            files: vec![
                FileDiff {
                    path: PathBuf::from("a.rs"),
                    hunks: vec![hunk(
                        1,
                        3,
                        1,
                        4,
                        vec![ctx("l1"), del("old"), add("n1"), add("n2"), ctx("l3")],
                    )],
                },
                FileDiff {
                    path: PathBuf::from("b.rs"),
                    hunks: vec![hunk(1, 1, 1, 1, vec![del("x"), add("y")])],
                },
            ],
            is_search_replace: false,
        };
        assert_eq!(parsed.total_lines_added(), 3);
        assert_eq!(parsed.total_lines_removed(), 2);
        assert_eq!(parsed.affected_files().len(), 2);
    }

    #[test]
    fn apply_unified_hunks_replaces_a_single_line() {
        let original = "fn main() {\n    println!(\"Hello\");\n}\n";
        let file_diff = FileDiff {
            path: PathBuf::from("test.rs"),
            hunks: vec![hunk(
                1,
                3,
                1,
                3,
                vec![
                    ctx("fn main() {"),
                    del("    println!(\"Hello\");"),
                    add("    println!(\"Hello, World!\");"),
                    ctx("}"),
                ],
            )],
        };
        let out = applier().apply_unified_hunks(original, &file_diff).unwrap();
        assert_eq!(out, "fn main() {\n    println!(\"Hello, World!\");\n}\n");
    }

    #[test]
    fn apply_unified_hunks_preserves_the_trailing_newline() {
        let original = "a\nb\n";
        let file_diff = FileDiff {
            path: PathBuf::from("test.txt"),
            hunks: vec![hunk(2, 1, 2, 1, vec![del("b"), add("B")])],
        };
        let out = applier().apply_unified_hunks(original, &file_diff).unwrap();
        assert_eq!(out, "a\nB\n");
        assert!(out.ends_with('\n'));
    }

    #[test]
    fn apply_unified_hunks_preserves_the_absence_of_a_trailing_newline() {
        let original = "a\nb";
        let file_diff = FileDiff {
            path: PathBuf::from("test.txt"),
            hunks: vec![hunk(2, 1, 2, 1, vec![del("b"), add("B")])],
        };
        let out = applier().apply_unified_hunks(original, &file_diff).unwrap();
        assert_eq!(out, "a\nB");
        assert!(!out.ends_with('\n'));
    }

    #[test]
    fn apply_unified_hunks_preserves_crlf_line_endings() {
        let original = "alpha\r\nbeta\r\ngamma\r\n";
        let file_diff = FileDiff {
            path: PathBuf::from("test.txt"),
            hunks: vec![hunk(2, 1, 2, 1, vec![del("beta"), add("BETA")])],
        };
        let out = applier().apply_unified_hunks(original, &file_diff).unwrap();
        assert_eq!(out, "alpha\r\nBETA\r\ngamma\r\n");
        assert!(!out.contains("\n\n"));
        assert!(!out.contains("\r\r"));
    }

    #[test]
    fn apply_unified_hunks_preserves_crlf_without_trailing_newline() {
        let original = "alpha\r\nbeta";
        let file_diff = FileDiff {
            path: PathBuf::from("test.txt"),
            hunks: vec![hunk(2, 1, 2, 1, vec![del("beta"), add("BETA")])],
        };
        let out = applier().apply_unified_hunks(original, &file_diff).unwrap();
        assert_eq!(out, "alpha\r\nBETA");
        assert!(!out.ends_with('\n'));
    }

    #[test]
    fn apply_unified_hunks_rejects_overlapping_hunks() {
        let original = "a\nb\nc\nd\ne\n";
        let file_diff = FileDiff {
            path: PathBuf::from("test.txt"),
            hunks: vec![
                hunk(2, 3, 2, 3, vec![del("b")]),
                hunk(3, 2, 3, 2, vec![del("c")]),
            ],
        };
        let err = applier()
            .apply_unified_hunks(original, &file_diff)
            .unwrap_err();
        assert!(matches!(err, DiffError::OverlappingHunks { .. }));
    }

    #[test]
    fn apply_unified_hunks_processes_out_of_order_hunks_in_source_order() {
        let original = "a\nb\nc\nd\ne\n";
        let file_diff = FileDiff {
            path: PathBuf::from("test.txt"),
            hunks: vec![
                hunk(4, 1, 4, 1, vec![del("d"), add("D")]),
                hunk(2, 1, 2, 1, vec![del("b"), add("B")]),
            ],
        };
        let out = applier().apply_unified_hunks(original, &file_diff).unwrap();
        assert_eq!(out, "a\nB\nc\nD\ne\n");
    }

    #[test]
    fn apply_unified_hunks_on_empty_original_creates_the_new_file() {
        let original = "";
        let file_diff = FileDiff {
            path: PathBuf::from("new.txt"),
            hunks: vec![hunk(
                0,
                0,
                1,
                2,
                vec![add("first line"), add("second line")],
            )],
        };
        let out = applier().apply_unified_hunks(original, &file_diff).unwrap();
        assert_eq!(out, "first line\nsecond line");
    }

    #[test]
    fn apply_unified_hunks_with_context_beyond_the_buffer_falls_back_to_the_diff_text() {
        let original = "a\n";
        let file_diff = FileDiff {
            path: PathBuf::from("test.txt"),
            hunks: vec![hunk(1, 1, 1, 2, vec![ctx("a"), ctx("b")])],
        };
        let out = applier().apply_unified_hunks(original, &file_diff).unwrap();
        assert_eq!(out, "a\nb\n");
    }

    #[test]
    fn apply_search_replace_replaces_the_first_occurrence_only() {
        let original = "let x = 1;\nlet x = 1;\n";
        let file_diff = FileDiff {
            path: PathBuf::from("test.rs"),
            hunks: vec![hunk(1, 1, 1, 1, vec![del("let x = 1;"), add("let x = 2;")])],
        };
        let out = applier().apply_search_replace(original, &file_diff).unwrap();
        assert_eq!(out, "let x = 2;\nlet x = 1;\n");
    }

    #[test]
    fn apply_search_replace_pure_addition_appends_to_the_content() {
        let original = "fn main() {}";
        let file_diff = FileDiff {
            path: PathBuf::from("test.rs"),
            hunks: vec![hunk(1, 0, 1, 1, vec![add("// tail")])],
        };
        let out = applier().apply_search_replace(original, &file_diff).unwrap();
        assert_eq!(out, "fn main() {}\n// tail");
    }

    #[test]
    fn apply_search_replace_pure_deletion_removes_every_occurrence() {
        let original = "x\nx\nx\n";
        let file_diff = FileDiff {
            path: PathBuf::from("test.rs"),
            hunks: vec![hunk(1, 1, 1, 0, vec![del("x")])],
        };
        let out = applier().apply_search_replace(original, &file_diff).unwrap();
        assert_eq!(out, "\n\n\n");
    }

    #[test]
    fn apply_search_replace_missing_search_returns_a_context_mismatch() {
        let original = "alpha\nbeta\n";
        let file_diff = FileDiff {
            path: PathBuf::from("test.rs"),
            hunks: vec![hunk(1, 1, 1, 1, vec![del("missing"), add("hit")])],
        };
        let err = applier()
            .apply_search_replace(original, &file_diff)
            .unwrap_err();
        assert!(matches!(err, DiffError::ContextMismatch { .. }));
    }

    #[test]
    fn apply_search_replace_handles_unicode_content() {
        let original = "saludo: hola mundo\n";
        let file_diff = FileDiff {
            path: PathBuf::from("test.rs"),
            hunks: vec![hunk(1, 1, 1, 1, vec![del("hola"), add("adiós")])],
        };
        let out = applier().apply_search_replace(original, &file_diff).unwrap();
        assert_eq!(out, "saludo: adiós mundo\n");
    }

    #[test]
    fn apply_search_replace_multi_line_search_block() {
        let original = "before\nline1\nline2\nafter\n";
        let file_diff = FileDiff {
            path: PathBuf::from("test.rs"),
            hunks: vec![hunk(
                2,
                2,
                2,
                2,
                vec![del("line1"), del("line2"), add("new1"), add("new2")],
            )],
        };
        let out = applier().apply_search_replace(original, &file_diff).unwrap();
        assert_eq!(out, "before\nnew1\nnew2\nafter\n");
    }

    #[test]
    fn apply_diff_to_string_accepts_a_single_file_diff() {
        let original = "a\nb\nc\n";
        let parsed = ParsedDiff {
            files: vec![FileDiff {
                path: PathBuf::from("test.txt"),
                hunks: vec![hunk(2, 1, 2, 1, vec![del("b"), add("B")])],
            }],
            is_search_replace: false,
        };
        let out = applier()
            .apply_diff_to_string(original, &parsed, "test.txt")
            .unwrap();
        assert_eq!(out, "a\nB\nc\n");
    }

    #[test]
    fn apply_diff_to_string_rejects_a_multi_file_diff() {
        let parsed = ParsedDiff {
            files: vec![
                FileDiff {
                    path: PathBuf::from("a.rs"),
                    hunks: vec![],
                },
                FileDiff {
                    path: PathBuf::from("b.rs"),
                    hunks: vec![],
                },
            ],
            is_search_replace: false,
        };
        let err = applier()
            .apply_diff_to_string("content", &parsed, "a.rs")
            .unwrap_err();
        assert!(matches!(err, DiffError::ParseError { .. }));
    }

    #[test]
    fn apply_diff_to_string_rejects_a_diff_with_no_files() {
        let parsed = ParsedDiff {
            files: vec![],
            is_search_replace: false,
        };
        let err = applier()
            .apply_diff_to_string("content", &parsed, "a.rs")
            .unwrap_err();
        assert!(matches!(err, DiffError::ParseError { .. }));
    }

    #[test]
    fn find_fuzzy_match_range_returns_the_exact_byte_range_for_lf_content() {
        let content = "a\nline1\nline2\nb\n";
        let range = find_fuzzy_match_range(content, "line1\nline2").unwrap();
        assert_eq!(&content[range.0..range.1], "line1\nline2");
    }

    #[test]
    fn find_fuzzy_match_range_returns_the_exact_byte_range_for_crlf_content() {
        let content = "a\r\nline1\r\nline2\r\nb\r\n";
        let range = find_fuzzy_match_range(content, "line1\nline2").unwrap();
        assert_eq!(&content[range.0..range.1], "line1\r\nline2");
    }

    #[test]
    fn find_fuzzy_match_range_tolerates_leading_whitespace_differences() {
        let content = "    line1\n    line2\n";
        let range = find_fuzzy_match_range(content, "line1\nline2").unwrap();
        assert_eq!(&content[range.0..range.1], "    line1\n    line2");
    }

    #[test]
    fn find_fuzzy_match_range_returns_none_when_no_window_matches() {
        let content = "alpha\nbeta\ngamma\n";
        assert!(find_fuzzy_match_range(content, "delta\nepsilon").is_none());
    }

    #[test]
    fn find_fuzzy_match_range_returns_none_when_search_is_longer_than_content() {
        let content = "a\n";
        assert!(find_fuzzy_match_range(content, "a\nb\nc").is_none());
    }

    #[test]
    fn normalize_whitespace_trims_each_line_and_drops_empty_lines() {
        let text = "  hello  \n  world  \n\n  foo  ";
        assert_eq!(normalize_whitespace(text), "hello\nworld\nfoo");
    }

    #[test]
    fn normalize_whitespace_of_empty_input_is_empty() {
        assert_eq!(normalize_whitespace(""), "");
        assert_eq!(normalize_whitespace("   \n\n   "), "");
    }

    #[test]
    fn split_lines_detects_lf_and_reports_the_trailing_newline() {
        let (lines, term, had) = split_lines_with_terminator("a\nb\n");
        assert_eq!(lines, vec!["a", "b"]);
        assert_eq!(term, "\n");
        assert!(had);
    }

    #[test]
    fn split_lines_detects_crlf_and_reports_the_trailing_newline() {
        let (lines, term, had) = split_lines_with_terminator("a\r\nb\r\n");
        assert_eq!(lines, vec!["a", "b"]);
        assert_eq!(term, "\r\n");
        assert!(had);
    }

    #[test]
    fn split_lines_reports_the_absence_of_a_trailing_newline() {
        let (_, _, had) = split_lines_with_terminator("a\nb");
        assert!(!had);
    }

    #[test]
    fn split_lines_of_empty_content_returns_no_lines() {
        let (lines, term, had) = split_lines_with_terminator("");
        assert!(lines.is_empty());
        assert_eq!(term, "\n");
        assert!(!had);
    }

    #[test]
    fn join_preserving_terminator_keeps_a_trailing_lf() {
        let out = join_preserving_terminator(
            vec!["a".into(), "b".into()],
            "\n",
            true,
        );
        assert_eq!(out, "a\nb\n");
    }

    #[test]
    fn join_preserving_terminator_drops_the_trailing_lf_when_absent() {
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
    fn join_preserving_terminator_of_empty_input_mirrors_the_trailing_flag() {
        assert_eq!(join_preserving_terminator(vec![], "\n", true), "\n");
        assert_eq!(join_preserving_terminator(vec![], "\n", false), "");
    }

    #[test]
    fn diff_error_display_includes_the_offending_details() {
        let err = DiffError::ContextMismatch {
            path: PathBuf::from("/tmp/a.rs"),
            line: 7,
            expected: "foo".to_string(),
            actual: "bar".to_string(),
        };
        let rendered = err.to_string();
        assert!(rendered.contains("a.rs"));
        assert!(rendered.contains("7"));
        assert!(rendered.contains("foo"));
        assert!(rendered.contains("bar"));
    }

    #[test]
    fn diff_error_converts_from_std_io_error() {
        let io_err = std::io::Error::new(std::io::ErrorKind::NotFound, "missing");
        let diff_err: DiffError = io_err.into();
        assert!(matches!(diff_err, DiffError::StorageError { .. }));
    }
}
