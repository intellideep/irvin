//! Stacktrace analysis and error diagnosis.
//!
//! This module turns raw error output from a build, test run or runtime
//! crash into a structured `ErrorDiagnosis` that the healer can act on.
//! The analyzer detects the programming language of the error, extracts
//! the source location where the failure originated, classifies the
//! failure into an `ErrorType` and proposes a `FixStrategy` that the
//! downstream remediation loop uses to steer the LLM prompt.
//!
//! Five languages are supported today: Rust, Python, JavaScript and
//! TypeScript, Go and Java. Each language has its own set of regexes
//! used to parse its error format. The regexes are compiled once per
//! process through a `OnceLock` and shared across every analyzer
//! instance, so constructing a new `StacktraceAnalyzer` is essentially
//! free and safe under concurrent first use.
//!
//! Extracted locations are always resolved against the workspace root.
//! A relative path in the error message becomes an absolute path inside
//! the workspace; an absolute path is left untouched. This lets
//! downstream consumers open the file without repeating the resolution
//! logic, and it keeps the diagnosis portable between machines where
//! the workspace lives at different absolute paths.

use regex::Regex;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use tracing::{debug, trace};

/// Location of an error in the codebase.
///
/// The path is always the resolved, absolute form when a workspace root
/// was supplied to the analyzer. Line and column numbers are one based,
/// matching what a text editor displays. The snippet, when present,
/// contains the surrounding source lines with no line number prefixes.
#[derive(Debug, Clone)]
pub struct ErrorLocation {
    /// Path of the file where the error was found.
    pub file_path: PathBuf,
    /// One based line number of the error.
    pub line: usize,
    /// One based column number when the error format provides it. The
    /// Rust and JavaScript extractors populate this field. Python, Go
    /// and Java leave it as `None` because their stack traces do not
    /// carry a column reliably.
    pub column: Option<usize>,
    /// A few lines of source centered on the error line, read from disk
    /// at analysis time. `None` when the file could not be read or the
    /// line is past the end of the file.
    pub snippet: Option<String>,
}

/// Type of error detected from stacktrace analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorType {
    /// A compile time error such as a type mismatch or a missing symbol.
    CompilationError,
    /// A runtime panic or uncaught exception.
    RuntimePanic,
    /// A test assertion failure.
    TestFailure,
    /// A missing import or unresolved module.
    ImportError,
    /// The error could not be classified into any of the categories above.
    Unknown,
}

impl std::fmt::Display for ErrorType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::CompilationError => write!(f, "Compilation Error"),
            Self::RuntimePanic => write!(f, "Runtime Panic"),
            Self::TestFailure => write!(f, "Test Failure"),
            Self::ImportError => write!(f, "Import Error"),
            Self::Unknown => write!(f, "Unknown Error"),
        }
    }
}

/// Suggested fix strategy based on error analysis.
///
/// The strategy is a hint for the LLM prompt builder. It narrows the
/// space of plausible fixes so that the model does not have to infer
/// the category of the error from the raw message alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixStrategy {
    /// Replace `unwrap` or `expect` calls with proper error handling.
    AddErrorHandling,
    /// Add a missing import or fix a module path.
    FixImport,
    /// Resolve a type mismatch or a missing type annotation.
    FixTypeMismatch,
    /// Fix a test assertion or the value it compares against.
    FixAssertion,
    /// Add a bounds check or switch from indexing to `get`.
    FixBoundsCheck,
    /// Let the LLM decide based on the full error context.
    Generic,
}

impl FixStrategy {
    /// Returns a short human readable description of the strategy.
    pub fn description(&self) -> &'static str {
        match self {
            Self::AddErrorHandling => {
                "Add proper error handling (replace unwrap/expect with ? or match)"
            }
            Self::FixImport => "Add missing import or fix module path",
            Self::FixTypeMismatch => "Fix type mismatch or type annotation",
            Self::FixAssertion => "Fix test assertion or expected value",
            Self::FixBoundsCheck => "Add bounds check or use .get() instead of indexing",
            Self::Generic => "Analyze and fix the error",
        }
    }
}

/// Complete error diagnosis from stacktrace analysis.
#[derive(Debug, Clone)]
pub struct ErrorDiagnosis {
    /// The exact error text that was analyzed.
    pub original_message: String,
    /// Classified error type.
    pub error_type: ErrorType,
    /// Location where the error most likely originates.
    pub primary_location: Option<ErrorLocation>,
    /// Other files or frames involved in the failure.
    pub related_locations: Vec<ErrorLocation>,
    /// Keywords extracted for CodeGraph queries.
    pub keywords: Vec<String>,
    /// Suggested fix strategy.
    pub suggested_strategy: FixStrategy,
    /// Programming language detected from the error format.
    pub language: String,
}

/// Stacktrace analyzer with multi-language support.
///
/// Construct once per workspace and reuse. Construction is cheap because
/// the regexes are cached process wide.
#[derive(Debug)]
pub struct StacktraceAnalyzer {
    patterns: &'static StacktracePatterns,
    workspace_root: PathBuf,
}

impl StacktraceAnalyzer {
    /// Creates a new analyzer rooted at the given workspace.
    #[must_use]
    pub fn new(workspace_root: PathBuf) -> Self {
        Self {
            patterns: patterns(),
            workspace_root,
        }
    }

    /// Analyzes an error message or stacktrace.
    ///
    /// Detects the language, classifies the error, extracts the primary
    /// and related locations, pulls keywords for graph queries and
    /// suggests a fix strategy. Every field of the resulting diagnosis
    /// is populated even when the extraction is partial, so the caller
    /// can rely on the shape without checking for nulls.
    pub fn analyze(&self, error_message: &str) -> ErrorDiagnosis {
        debug!("analyzing error message ({} chars)", error_message.len());

        let language = self.detect_language(error_message);
        debug!(language = %language, "detected language");

        let error_type = self.classify_error_type(error_message, &language);
        let primary_location = self.extract_primary_location(error_message, &language);
        let related_locations = self.extract_related_locations(error_message, &language);
        let keywords = self.extract_keywords(error_message, &language);
        let suggested_strategy = self.suggest_fix_strategy(error_message, &error_type, &language);

        trace!(
            error_type = %error_type,
            language = %language,
            primary_line = ?primary_location.as_ref().map(|l| l.line),
            related_count = related_locations.len(),
            keyword_count = keywords.len(),
            "diagnosis complete"
        );

        ErrorDiagnosis {
            original_message: error_message.to_string(),
            error_type,
            primary_location,
            related_locations,
            keywords,
            suggested_strategy,
            language,
        }
    }

    fn detect_language(&self, error_message: &str) -> String {
        let lower = error_message.to_lowercase();

        if lower.contains("error[e")
            || lower.contains("panicked at")
            || lower.contains("--> src/")
            || lower.contains("cargo test")
            || lower.contains("rustc")
        {
            return "rust".to_string();
        }

        if lower.contains("traceback (most recent call last)")
            || lower.contains("file \"")
            || lower.contains("pytest")
            || lower.contains("raise ")
        {
            return "python".to_string();
        }

        let looks_like_js_path = lower.contains(".js:")
            || lower.contains(".ts:")
            || lower.contains(".jsx:")
            || lower.contains(".tsx:");
        if (lower.contains("at ") && looks_like_js_path)
            || lower.contains("jest")
            || lower.contains("mocha")
            || lower.contains("typeerror:")
        {
            return "javascript".to_string();
        }

        if lower.contains("go test")
            || lower.contains("--- fail:")
            || lower.contains("panic:")
            || lower.contains(".go:")
        {
            return "go".to_string();
        }

        if lower.contains("junit")
            || lower.contains("tests run:")
            || lower.contains("at com.")
            || lower.contains("exception:")
        {
            return "java".to_string();
        }

        "unknown".to_string()
    }

    fn classify_error_type(&self, error_message: &str, language: &str) -> ErrorType {
        let lower = error_message.to_lowercase();

        match language {
            "rust" => {
                if self.patterns.rust.panic.is_match(error_message) {
                    return ErrorType::RuntimePanic;
                }
                if lower.contains("error[e") {
                    if lower.contains("cannot find") || lower.contains("unresolved import") {
                        return ErrorType::ImportError;
                    }
                    return ErrorType::CompilationError;
                }
                if lower.contains("test result: failed") {
                    return ErrorType::TestFailure;
                }
            }
            "python" => {
                if lower.contains("traceback") {
                    if lower.contains("importerror") || lower.contains("modulenotfounderror") {
                        return ErrorType::ImportError;
                    }
                    return ErrorType::RuntimePanic;
                }
                if lower.contains("failed") {
                    return ErrorType::TestFailure;
                }
            }
            "javascript" => {
                if lower.contains("referenceerror") {
                    return ErrorType::ImportError;
                }
                if lower.contains("typeerror") {
                    return ErrorType::CompilationError;
                }
                if lower.contains("failed") || lower.contains("✕") {
                    return ErrorType::TestFailure;
                }
                if lower.contains("error:") {
                    return ErrorType::RuntimePanic;
                }
            }
            "go" => {
                if lower.contains("--- fail:") {
                    return ErrorType::TestFailure;
                }
                if lower.contains("panic:") {
                    return ErrorType::RuntimePanic;
                }
            }
            "java" => {
                if lower.contains("failures:") || lower.contains("tests run:") {
                    return ErrorType::TestFailure;
                }
                if lower.contains("exception") {
                    return ErrorType::RuntimePanic;
                }
            }
            _ => {}
        }

        ErrorType::Unknown
    }

    fn extract_primary_location(
        &self,
        error_message: &str,
        language: &str,
    ) -> Option<ErrorLocation> {
        match language {
            "rust" => self.extract_rust_location(error_message),
            "python" => self.extract_python_location(error_message),
            "javascript" => self.extract_js_location(error_message),
            "go" => self.extract_go_location(error_message),
            "java" => self.extract_java_location(error_message),
            _ => None,
        }
    }

    fn extract_rust_location(&self, error_message: &str) -> Option<ErrorLocation> {
        let patterns = &self.patterns.rust;

        if let Some(caps) = patterns.panic.captures(error_message) {
            let file_path = caps.get(2)?.as_str();
            let line: usize = caps.get(3)?.as_str().parse().ok()?;
            let column: usize = caps
                .get(4)
                .and_then(|c| c.as_str().parse().ok())
                .unwrap_or(1);
            return Some(self.location(file_path, line, Some(column)));
        }

        if let Some(caps) = patterns.location_arrow.captures(error_message) {
            let file_path = caps.get(1)?.as_str();
            let line: usize = caps.get(2)?.as_str().parse().ok()?;
            let column: usize = caps
                .get(3)
                .and_then(|c| c.as_str().parse().ok())
                .unwrap_or(1);
            return Some(self.location(file_path, line, Some(column)));
        }

        None
    }

    fn extract_python_location(&self, error_message: &str) -> Option<ErrorLocation> {
        // Python tracebacks list frames from outermost to innermost, so
        // the last frame is the closest to the actual failure. Skip any
        // frame that cannot be parsed instead of aborting the whole
        // extraction, because a single malformed line should not hide
        // the location of the failing frame.
        let mut last_location: Option<ErrorLocation> = None;
        for caps in self
            .patterns
            .python
            .traceback_line
            .captures_iter(error_message)
        {
            let (Some(file), Some(line_str)) = (caps.get(1), caps.get(2)) else {
                continue;
            };
            let Ok(line) = line_str.as_str().parse::<usize>() else {
                continue;
            };
            last_location = Some(self.location(file.as_str(), line, None));
        }
        last_location
    }

    fn extract_js_location(&self, error_message: &str) -> Option<ErrorLocation> {
        for caps in self.patterns.js.stack_line.captures_iter(error_message) {
            let (Some(file), Some(line_str)) = (caps.get(2), caps.get(3)) else {
                continue;
            };
            let file_path = file.as_str();
            if file_path.contains("node_modules") || file_path.contains("internal/") {
                continue;
            }
            let Ok(line) = line_str.as_str().parse::<usize>() else {
                continue;
            };
            let column: usize = caps
                .get(4)
                .and_then(|c| c.as_str().parse().ok())
                .unwrap_or(1);
            return Some(self.location(file_path, line, Some(column)));
        }
        None
    }

    fn extract_go_location(&self, error_message: &str) -> Option<ErrorLocation> {
        for caps in self
            .patterns
            .go
            .error_location
            .captures_iter(error_message)
        {
            let (Some(file), Some(line_str)) = (caps.get(1), caps.get(2)) else {
                continue;
            };
            let Ok(line) = line_str.as_str().parse::<usize>() else {
                continue;
            };
            return Some(self.location(file.as_str(), line, None));
        }
        None
    }

    fn extract_java_location(&self, error_message: &str) -> Option<ErrorLocation> {
        for caps in self.patterns.java.stack_line.captures_iter(error_message) {
            let (Some(file), Some(line_str)) = (caps.get(2), caps.get(3)) else {
                continue;
            };
            let Ok(line) = line_str.as_str().parse::<usize>() else {
                continue;
            };
            return Some(self.location(file.as_str(), line, None));
        }
        None
    }

    fn extract_related_locations(
        &self,
        error_message: &str,
        language: &str,
    ) -> Vec<ErrorLocation> {
        const MAX_RELATED: usize = 5;
        let mut locations = Vec::new();
        let mut seen_files = std::collections::HashSet::new();

        let record = |caps: &regex::Captures<'_>,
                      file_group: usize,
                      line_group: usize,
                      locations: &mut Vec<ErrorLocation>,
                      seen_files: &mut std::collections::HashSet<String>| {
            let (Some(file), Some(line_str)) = (caps.get(file_group), caps.get(line_group)) else {
                return;
            };
            let file_path = file.as_str();
            if file_path.contains("node_modules") {
                return;
            }
            if !seen_files.insert(file_path.to_string()) {
                return;
            }
            if let Ok(line) = line_str.as_str().parse::<usize>() {
                locations.push(self.location(file_path, line, None));
            }
        };

        match language {
            "rust" => {
                for caps in self
                    .patterns
                    .rust
                    .location_arrow
                    .captures_iter(error_message)
                {
                    record(&caps, 1, 2, &mut locations, &mut seen_files);
                    if locations.len() >= MAX_RELATED {
                        break;
                    }
                }
            }
            "python" => {
                for caps in self
                    .patterns
                    .python
                    .traceback_line
                    .captures_iter(error_message)
                {
                    record(&caps, 1, 2, &mut locations, &mut seen_files);
                    if locations.len() >= MAX_RELATED {
                        break;
                    }
                }
            }
            "javascript" => {
                for caps in self.patterns.js.stack_line.captures_iter(error_message) {
                    record(&caps, 2, 3, &mut locations, &mut seen_files);
                    if locations.len() >= MAX_RELATED {
                        break;
                    }
                }
            }
            _ => {}
        }

        locations
    }

    fn extract_keywords(&self, error_message: &str, language: &str) -> Vec<String> {
        let mut keywords: Vec<String> = Vec::new();
        let patterns = &self.patterns.keywords;

        match language {
            "rust" => {
                for caps in self
                    .patterns
                    .rust
                    .undefined_symbol
                    .captures_iter(error_message)
                {
                    if let Some(sym) = caps.get(1) {
                        keywords.push(sym.as_str().to_string());
                    }
                }
                for caps in patterns.rust_type_name.captures_iter(error_message) {
                    if let Some(t) = caps.get(1) {
                        let t_str = t.as_str();
                        let is_builtin = matches!(
                            t_str,
                            "Result" | "Option" | "Some" | "None" | "Ok" | "Err"
                        );
                        if !is_builtin {
                            keywords.push(t_str.to_string());
                        }
                    }
                }
                for caps in patterns.rust_symbol_path.captures_iter(error_message) {
                    if let Some(t) = caps.get(1) {
                        keywords.push(t.as_str().to_string());
                    }
                }
            }
            "python" => {
                for caps in patterns.python_name.captures_iter(error_message) {
                    if let Some(t) = caps.get(1) {
                        keywords.push(t.as_str().to_string());
                    }
                }
            }
            "javascript" => {
                if let Some(caps) = self.patterns.js.reference_error.captures(error_message) {
                    if let Some(msg) = caps.get(1) {
                        if let Some(name_caps) = patterns.js_undefined_name.captures(msg.as_str()) {
                            if let Some(name) = name_caps.get(1) {
                                keywords.push(name.as_str().to_string());
                            }
                        }
                    }
                }
            }
            _ => {}
        }

        keywords.sort();
        keywords.dedup();
        keywords.truncate(10);
        keywords
    }

    fn suggest_fix_strategy(
        &self,
        error_message: &str,
        error_type: &ErrorType,
        language: &str,
    ) -> FixStrategy {
        let lower = error_message.to_lowercase();
        let patterns = &self.patterns.rust;

        match language {
            "rust" => {
                if patterns.unwrap_panic.is_match(error_message)
                    || patterns.expect_panic.is_match(error_message)
                {
                    return FixStrategy::AddErrorHandling;
                }
                if patterns.index_oob.is_match(error_message) {
                    return FixStrategy::FixBoundsCheck;
                }
                if lower.contains("cannot find") || lower.contains("unresolved import") {
                    return FixStrategy::FixImport;
                }
                if lower.contains("mismatched types") || lower.contains("expected `") {
                    return FixStrategy::FixTypeMismatch;
                }
            }
            "python" => {
                if lower.contains("importerror") || lower.contains("modulenotfounderror") {
                    return FixStrategy::FixImport;
                }
                if lower.contains("assertionerror") {
                    return FixStrategy::FixAssertion;
                }
            }
            "javascript" => {
                if lower.contains("referenceerror") {
                    return FixStrategy::FixImport;
                }
                if lower.contains("typeerror") {
                    return FixStrategy::FixTypeMismatch;
                }
            }
            _ => {}
        }

        match error_type {
            ErrorType::ImportError => FixStrategy::FixImport,
            ErrorType::TestFailure => FixStrategy::FixAssertion,
            _ => FixStrategy::Generic,
        }
    }

    fn location(&self, file_path: &str, line: usize, column: Option<usize>) -> ErrorLocation {
        let abs_path = self.resolve_path(file_path);
        let snippet = self.read_snippet(&abs_path, line);
        ErrorLocation {
            file_path: abs_path,
            line,
            column,
            snippet,
        }
    }

    fn resolve_path(&self, file_path: &str) -> PathBuf {
        let path = Path::new(file_path);
        if path.is_absolute() {
            path.to_path_buf()
        } else {
            self.workspace_root.join(path)
        }
    }

    /// Reads up to three lines before and three after the target line,
    /// returning them as a single newline joined string. Returns `None`
    /// when the file does not exist, cannot be read or the target line
    /// is past the end of the file.
    fn read_snippet(&self, file_path: &Path, line: usize) -> Option<String> {
        let content = std::fs::read_to_string(file_path).ok()?;
        let lines: Vec<&str> = content.lines().collect();
        if lines.is_empty() {
            return None;
        }

        // Convert from one indexed line to zero indexed index and take
        // a symmetric window around it. Line 1 and the last line clamp
        // naturally because of the saturating subtraction and the min
        // against the line count.
        let target_idx = line.saturating_sub(1);
        if target_idx >= lines.len() {
            return None;
        }
        let start = target_idx.saturating_sub(3);
        let end = (target_idx + 4).min(lines.len());
        Some(lines[start..end].join("\n"))
    }
}


/// Process wide cache of every regex the analyzer uses.
///
/// Compiling a regex is expensive and the patterns never change, so they
/// are built once on first use and reused for the lifetime of the
/// process. Wrapping them in a `OnceLock` also makes initialization safe
/// when several analyzers are constructed concurrently.
static PATTERNS: OnceLock<StacktracePatterns> = OnceLock::new();

fn patterns() -> &'static StacktracePatterns {
    PATTERNS.get_or_init(StacktracePatterns::build)
}


#[derive(Debug)]
struct StacktracePatterns {
    rust: RustPatterns,
    python: PythonPatterns,
    js: JsPatterns,
    go: GoPatterns,
    java: JavaPatterns,
    keywords: KeywordPatterns,
}

#[derive(Debug)]
struct RustPatterns {
    panic: Regex,
    location_arrow: Regex,
    unwrap_panic: Regex,
    expect_panic: Regex,
    index_oob: Regex,
    undefined_symbol: Regex,
}

#[derive(Debug)]
struct PythonPatterns {
    traceback_line: Regex,
}

#[derive(Debug)]
struct JsPatterns {
    stack_line: Regex,
    reference_error: Regex,
}

#[derive(Debug)]
struct GoPatterns {
    error_location: Regex,
}

#[derive(Debug)]
struct JavaPatterns {
    stack_line: Regex,
}

#[derive(Debug)]
struct KeywordPatterns {
    rust_type_name: Regex,
    rust_symbol_path: Regex,
    python_name: Regex,
    js_undefined_name: Regex,
}

impl StacktracePatterns {
    fn build() -> Self {
        Self {
            rust: RustPatterns {
                panic: Regex::new(
                    r"thread\s+'[^']+'\s+panicked\s+at\s+'([^']+)',\s*([^:]+):(\d+):(\d+)",
                )
                .expect("static rust panic regex"),
                location_arrow: Regex::new(r"(?m)^\s*-->\s*([^:]+):(\d+):(\d+)")
                    .expect("static rust location arrow regex"),
                unwrap_panic: Regex::new(
                    r"called\s+`Option::unwrap\(\)`\s+on\s+a\s+`None`\s+value",
                )
                .expect("static rust unwrap panic regex"),
                expect_panic: Regex::new(
                    r"called\s+`Result::unwrap\(\)`\s+on\s+an\s+`Err`\s+value",
                )
                .expect("static rust expect panic regex"),
                index_oob: Regex::new(
                    r"index\s+out\s+of\s+bounds:\s+the\s+len\s+is\s+(\d+)\s+but\s+the\s+index\s+is\s+(\d+)",
                )
                .expect("static rust index out of bounds regex"),
                undefined_symbol: Regex::new(
                    r"cannot\s+find\s+(?:value|function|type)\s+`([^`]+)`",
                )
                .expect("static rust undefined symbol regex"),
            },
            python: PythonPatterns {
                traceback_line: Regex::new(r#"(?m)^\s*File\s+"([^"]+)",\s+line\s+(\d+)"#)
                    .expect("static python traceback regex"),
            },
            js: JsPatterns {
                stack_line: Regex::new(r"(?m)^\s+at\s+(?:(\w+)\s+)?\(?([^:]+):(\d+):(\d+)\)?")
                    .expect("static js stack line regex"),
                reference_error: Regex::new(r"^ReferenceError:\s*(.+)")
                    .expect("static js reference error regex"),
            },
            go: GoPatterns {
                error_location: Regex::new(r"(?m)^\s+([^:]+\.go):(\d+)")
                    .expect("static go error location regex"),
            },
            java: JavaPatterns {
                stack_line: Regex::new(r"(?m)^\s+at\s+([\w.]+)\(([^:]+):(\d+)\)")
                    .expect("static java stack line regex"),
            },
            keywords: KeywordPatterns {
                rust_type_name: Regex::new(r"`([A-Z][a-zA-Z0-9_]+)`")
                    .expect("static rust type name regex"),
                rust_symbol_path: Regex::new(r"`([a-z_][a-zA-Z0-9_:]*)`")
                    .expect("static rust symbol path regex"),
                python_name: Regex::new(r"([A-Z][a-zA-Z0-9_]+)")
                    .expect("static python name regex"),
                js_undefined_name: Regex::new(r"(\w+)\s+is not defined")
                    .expect("static js undefined name regex"),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn analyzer() -> StacktraceAnalyzer {
        StacktraceAnalyzer::new(PathBuf::from("/workspace"))
    }

    fn analyzer_at(root: &Path) -> StacktraceAnalyzer {
        StacktraceAnalyzer::new(root.to_path_buf())
    }

    #[test]
    fn detect_language_rust_from_compilation_error() {
        let a = analyzer();
        let msg = "error[E0308]: mismatched types\n  --> src/main.rs:10:5";
        assert_eq!(a.detect_language(msg), "rust");
    }

    #[test]
    fn detect_language_rust_from_panic() {
        let a = analyzer();
        let msg = "thread 'main' panicked at 'oops', src/lib.rs:5:1";
        assert_eq!(a.detect_language(msg), "rust");
    }

    #[test]
    fn detect_language_rust_from_cargo_test() {
        let a = analyzer();
        assert_eq!(a.detect_language("running cargo test"), "rust");
    }

    #[test]
    fn detect_language_python_from_traceback() {
        let a = analyzer();
        let msg = "Traceback (most recent call last):\n  File \"main.py\", line 10";
        assert_eq!(a.detect_language(msg), "python");
    }

    #[test]
    fn detect_language_python_from_pytest() {
        let a = analyzer();
        assert_eq!(a.detect_language("pytest failed"), "python");
    }

    #[test]
    fn detect_language_javascript_from_type_error() {
        let a = analyzer();
        let msg = "TypeError: Cannot read property 'x' of undefined\n    at process (app.js:10:5)";
        assert_eq!(a.detect_language(msg), "javascript");
    }

    #[test]
    fn detect_language_javascript_from_jest() {
        let a = analyzer();
        assert_eq!(a.detect_language("jest tests failed"), "javascript");
    }

    #[test]
    fn detect_language_go_from_test_failure() {
        let a = analyzer();
        let msg = "--- FAIL: TestSomething (0.00s)\n    /path/to/file.go:10";
        assert_eq!(a.detect_language(msg), "go");
    }

    #[test]
    fn detect_language_go_from_panic() {
        let a = analyzer();
        assert_eq!(a.detect_language("panic: runtime error: index out of range"), "go");
    }

    #[test]
    fn detect_language_java_from_junit() {
        let a = analyzer();
        assert_eq!(a.detect_language("JUnit tests run: 5"), "java");
    }

    #[test]
    fn detect_language_java_from_stack() {
        let a = analyzer();
        assert_eq!(a.detect_language("    at com.example.Foo.bar(Foo.java:10)"), "java");
    }

    #[test]
    fn detect_language_returns_unknown_for_unrelated_input() {
        let a = analyzer();
        assert_eq!(a.detect_language("this is just text"), "unknown");
    }

    #[test]
    fn detect_language_handles_empty_input() {
        let a = analyzer();
        assert_eq!(a.detect_language(""), "unknown");
    }

    #[test]
    fn classify_rust_panic_is_runtime_panic() {
        let a = analyzer();
        let msg = "thread 'main' panicked at 'called `Option::unwrap()` on a `None` value', src/main.rs:10:5";
        assert_eq!(a.classify_error_type(msg, "rust"), ErrorType::RuntimePanic);
    }

    #[test]
    fn classify_rust_compilation_error() {
        let a = analyzer();
        let msg = "error[E0308]: mismatched types\n  --> src/main.rs:10:5\n  expected `bool`, found `i32`";
        assert_eq!(a.classify_error_type(msg, "rust"), ErrorType::CompilationError);
    }

    #[test]
    fn classify_rust_import_error() {
        let a = analyzer();
        let msg = "error[E0432]: unresolved import `crate::missing_module`";
        assert_eq!(a.classify_error_type(msg, "rust"), ErrorType::ImportError);
    }

    #[test]
    fn classify_rust_undefined_symbol_is_import_error() {
        let a = analyzer();
        let msg = "error[E0425]: cannot find value `x` in this scope";
        assert_eq!(a.classify_error_type(msg, "rust"), ErrorType::ImportError);
    }

    #[test]
    fn classify_rust_test_failure() {
        let a = analyzer();
        let msg = "test result: failed. 1 passed; 1 failed; 0 ignored";
        assert_eq!(a.classify_error_type(msg, "rust"), ErrorType::TestFailure);
    }

    #[test]
    fn classify_python_traceback_is_runtime_panic() {
        let a = analyzer();
        let msg = "Traceback (most recent call last):\n  File \"a.py\", line 1\nValueError: bad";
        assert_eq!(a.classify_error_type(msg, "python"), ErrorType::RuntimePanic);
    }

    #[test]
    fn classify_python_import_error() {
        let a = analyzer();
        let msg = "Traceback (most recent call last):\nImportError: no module named foo";
        assert_eq!(a.classify_error_type(msg, "python"), ErrorType::ImportError);
    }

    #[test]
    fn classify_python_test_failure() {
        let a = analyzer();
        assert_eq!(a.classify_error_type("test failed", "python"), ErrorType::TestFailure);
    }

    #[test]
    fn classify_javascript_reference_error_is_import_error() {
        let a = analyzer();
        let msg = "ReferenceError: foo is not defined";
        assert_eq!(a.classify_error_type(msg, "javascript"), ErrorType::ImportError);
    }

    #[test]
    fn classify_javascript_type_error_is_compilation_error() {
        let a = analyzer();
        let msg = "TypeError: Cannot read property 'x' of undefined";
        assert_eq!(a.classify_error_type(msg, "javascript"), ErrorType::CompilationError);
    }

    #[test]
    fn classify_javascript_test_failure() {
        let a = analyzer();
        let msg = "✕ should do something";
        assert_eq!(a.classify_error_type(msg, "javascript"), ErrorType::TestFailure);
    }

    #[test]
    fn classify_go_test_failure() {
        let a = analyzer();
        let msg = "--- FAIL: TestAdd (0.00s)";
        assert_eq!(a.classify_error_type(msg, "go"), ErrorType::TestFailure);
    }

    #[test]
    fn classify_go_panic_is_runtime_panic() {
        let a = analyzer();
        let msg = "panic: runtime error";
        assert_eq!(a.classify_error_type(msg, "go"), ErrorType::RuntimePanic);
    }

    #[test]
    fn classify_java_test_failure() {
        let a = analyzer();
        let msg = "Tests run: 5, Failures: 1";
        assert_eq!(a.classify_error_type(msg, "java"), ErrorType::TestFailure);
    }

    #[test]
    fn classify_java_exception_is_runtime_panic() {
        let a = analyzer();
        let msg = "java.lang.NullPointerException: oops";
        assert_eq!(a.classify_error_type(msg, "java"), ErrorType::RuntimePanic);
    }

    #[test]
    fn classify_unknown_language_returns_unknown() {
        let a = analyzer();
        assert_eq!(a.classify_error_type("something happened", "unknown"), ErrorType::Unknown);
    }

    #[test]
    fn extract_rust_primary_location_from_panic() {
        let a = analyzer();
        let loc = a
            .extract_primary_location(
                "thread 'main' panicked at 'test', src/main.rs:42:13",
                "rust",
            )
            .expect("location");
        assert_eq!(loc.line, 42);
        assert_eq!(loc.column, Some(13));
        assert!(loc.file_path.to_string_lossy().ends_with("src/main.rs"));
    }

    #[test]
    fn extract_rust_primary_location_from_arrow() {
        let a = analyzer();
        let loc = a
            .extract_primary_location(
                "error[E0308]: mismatched types\n  --> src/lib.rs:25:9",
                "rust",
            )
            .expect("location");
        assert_eq!(loc.line, 25);
        assert_eq!(loc.column, Some(9));
    }

    #[test]
    fn extract_python_location_picks_last_frame() {
        let a = analyzer();
        let error = "Traceback (most recent call last):\n  File \"src/app.py\", line 10, in main\n    helper()\n  File \"src/helper.py\", line 42, in helper\n    raise ValueError\nValueError: bad";
        let loc = a.extract_primary_location(error, "python").expect("location");
        assert_eq!(loc.line, 42);
        assert!(loc.file_path.to_string_lossy().ends_with("helper.py"));
    }

    #[test]
    fn extract_python_location_skips_malformed_frame() {
        // Regression test. the old implementation aborted the whole
        // extraction when a single frame failed to parse. Now it skips
        // that frame and keeps the last valid one.
        let a = analyzer();
        let error = "Traceback (most recent call last):\n  File \"src/a.py\", line 1, in x\n    pass\n  File \"src/b.py\", line not_a_number\n  File \"src/c.py\", line 42, in y\n    pass\n";
        let loc = a.extract_primary_location(error, "python").expect("location");
        assert_eq!(loc.line, 42);
        assert!(loc.file_path.to_string_lossy().ends_with("c.py"));
    }

    #[test]
    fn extract_javascript_primary_location() {
        let a = analyzer();
        let msg = "TypeError: oops\n    at doThing (src/app.js:42:15)";
        let loc = a.extract_primary_location(msg, "javascript").expect("location");
        assert_eq!(loc.line, 42);
        assert_eq!(loc.column, Some(15));
    }

    #[test]
    fn extract_javascript_location_skips_node_modules() {
        let a = analyzer();
        let msg = "Error\n    at node_modules/lib/index.js:1:1\n    at src/app.js:42:15";
        let loc = a.extract_primary_location(msg, "javascript").expect("location");
        assert_eq!(loc.line, 42);
        assert!(loc.file_path.to_string_lossy().ends_with("app.js"));
    }

    #[test]
    fn extract_go_primary_location() {
        let a = analyzer();
        let msg = "--- FAIL: TestFoo\n    /home/user/project/main.go:42";
        let loc = a.extract_primary_location(msg, "go").expect("location");
        assert_eq!(loc.line, 42);
        assert!(loc.file_path.to_string_lossy().ends_with("main.go"));
    }

    #[test]
    fn extract_java_primary_location() {
        let a = analyzer();
        let msg = "Exception in thread \"main\"\n    at com.example.Foo.bar(Foo.java:42)";
        let loc = a.extract_primary_location(msg, "java").expect("location");
        assert_eq!(loc.line, 42);
        assert!(loc.file_path.to_string_lossy().ends_with("Foo.java"));
    }

    #[test]
    fn extract_primary_location_returns_none_for_empty_input() {
        let a = analyzer();
        assert!(a.extract_primary_location("", "rust").is_none());
        assert!(a.extract_primary_location("", "python").is_none());
    }

    #[test]
    fn extract_related_locations_rust_deduplicates_files() {
        let a = analyzer();
        let msg = "error[E0308]\n  --> src/a.rs:10:5\n  --> src/b.rs:20:9\n  --> src/a.rs:30:1";
        let related = a.extract_related_locations(msg, "rust");
        assert_eq!(related.len(), 2);
        let files: Vec<_> = related
            .iter()
            .map(|l| l.file_path.file_name().unwrap().to_string_lossy().to_string())
            .collect();
        assert!(files.contains(&"a.rs".to_string()));
        assert!(files.contains(&"b.rs".to_string()));
    }

    #[test]
    fn extract_related_locations_javascript_skips_node_modules() {
        let a = analyzer();
        let msg = "Error\n    at node_modules/lib/a.js:1:1\n    at src/a.js:10:5\n    at src/b.js:20:5";
        let related = a.extract_related_locations(msg, "javascript");
        assert_eq!(related.len(), 2);
        for loc in &related {
            assert!(!loc.file_path.to_string_lossy().contains("node_modules"));
        }
    }

    #[test]
    fn extract_related_locations_limits_to_five() {
        let a = analyzer();
        let msg = "error\n  --> src/a.rs:1:1\n  --> src/b.rs:2:1\n  --> src/c.rs:3:1\n  --> src/d.rs:4:1\n  --> src/e.rs:5:1\n  --> src/f.rs:6:1";
        let related = a.extract_related_locations(msg, "rust");
        assert_eq!(related.len(), 5);
    }

    #[test]
    fn extract_related_locations_returns_empty_for_unknown_language() {
        let a = analyzer();
        assert!(a.extract_related_locations("noise", "unknown").is_empty());
    }

    #[test]
    fn extract_keywords_rust_undefined_symbol() {
        let a = analyzer();
        let kws = a.extract_keywords(
            "error[E0432]: unresolved import `crate::auth::validate_token`",
            "rust",
        );
        assert!(kws.iter().any(|k| k.contains("crate") || k.contains("validate")));
    }

    #[test]
    fn extract_keywords_rust_skips_builtin_types() {
        let a = analyzer();
        let msg = "expected `Result`, found `Option`, but got `CustomType`";
        let kws = a.extract_keywords(msg, "rust");
        assert!(!kws.iter().any(|k| k == "Result"));
        assert!(!kws.iter().any(|k| k == "Option"));
        assert!(kws.iter().any(|k| k == "CustomType"));
    }

    #[test]
    fn extract_keywords_python_capitalized_names() {
        let a = analyzer();
        let kws = a.extract_keywords("ValueError: invalid Foo for Bar", "python");
        assert!(kws.iter().any(|k| k == "ValueError"));
        assert!(kws.iter().any(|k| k == "Foo"));
        assert!(kws.iter().any(|k| k == "Bar"));
    }

    #[test]
    fn extract_keywords_javascript_reference_error() {
        let a = analyzer();
        let kws = a.extract_keywords("ReferenceError: myHelper is not defined", "javascript");
        assert_eq!(kws, vec!["myHelper".to_string()]);
    }

    #[test]
    fn extract_keywords_deduplicates_and_limits_to_ten() {
        let a = analyzer();
        let msg = "`Foo` `Foo` `Bar` `Baz` `Qux` `Quux` `Corge` `Grault` `Garply` `Waldo` `Fred` `Plugh` `Xyzzy`";
        let kws = a.extract_keywords(msg, "rust");
        assert!(kws.len() <= 10);
        let unique: std::collections::HashSet<_> = kws.iter().collect();
        assert_eq!(unique.len(), kws.len());
    }

    #[test]
    fn suggest_fix_strategy_unwrap_panic() {
        let a = analyzer();
        let strategy = a.suggest_fix_strategy(
            "called `Option::unwrap()` on a `None` value",
            &ErrorType::RuntimePanic,
            "rust",
        );
        assert_eq!(strategy, FixStrategy::AddErrorHandling);
    }

    #[test]
    fn suggest_fix_strategy_expect_panic() {
        let a = analyzer();
        let strategy = a.suggest_fix_strategy(
            "called `Result::unwrap()` on an `Err` value",
            &ErrorType::RuntimePanic,
            "rust",
        );
        assert_eq!(strategy, FixStrategy::AddErrorHandling);
    }

    #[test]
    fn suggest_fix_strategy_index_out_of_bounds() {
        let a = analyzer();
        let strategy = a.suggest_fix_strategy(
            "index out of bounds: the len is 5 but the index is 10",
            &ErrorType::RuntimePanic,
            "rust",
        );
        assert_eq!(strategy, FixStrategy::FixBoundsCheck);
    }

    #[test]
    fn suggest_fix_strategy_cannot_find() {
        let a = analyzer();
        let strategy = a.suggest_fix_strategy(
            "cannot find value `missing_var` in this scope",
            &ErrorType::ImportError,
            "rust",
        );
        assert_eq!(strategy, FixStrategy::FixImport);
    }

    #[test]
    fn suggest_fix_strategy_mismatched_types() {
        let a = analyzer();
        let strategy = a.suggest_fix_strategy(
            "mismatched types: expected `bool`, found `i32`",
            &ErrorType::CompilationError,
            "rust",
        );
        assert_eq!(strategy, FixStrategy::FixTypeMismatch);
    }

    #[test]
    fn suggest_fix_strategy_python_import_error() {
        let a = analyzer();
        let strategy = a.suggest_fix_strategy(
            "ModuleNotFoundError: No module named 'foo'",
            &ErrorType::ImportError,
            "python",
        );
        assert_eq!(strategy, FixStrategy::FixImport);
    }

    #[test]
    fn suggest_fix_strategy_python_assertion_error() {
        let a = analyzer();
        let strategy = a.suggest_fix_strategy(
            "AssertionError: expected 1, got 2",
            &ErrorType::TestFailure,
            "python",
        );
        assert_eq!(strategy, FixStrategy::FixAssertion);
    }

    #[test]
    fn suggest_fix_strategy_javascript_reference_error() {
        let a = analyzer();
        let strategy = a.suggest_fix_strategy(
            "ReferenceError: foo is not defined",
            &ErrorType::ImportError,
            "javascript",
        );
        assert_eq!(strategy, FixStrategy::FixImport);
    }

    #[test]
    fn suggest_fix_strategy_javascript_type_error() {
        let a = analyzer();
        let strategy = a.suggest_fix_strategy(
            "TypeError: Cannot read property 'x'",
            &ErrorType::CompilationError,
            "javascript",
        );
        assert_eq!(strategy, FixStrategy::FixTypeMismatch);
    }

    #[test]
    fn suggest_fix_strategy_falls_back_by_error_type() {
        let a = analyzer();
        let strategy =
            a.suggest_fix_strategy("some unknown message", &ErrorType::ImportError, "go");
        assert_eq!(strategy, FixStrategy::FixImport);

        let strategy =
            a.suggest_fix_strategy("some unknown message", &ErrorType::TestFailure, "go");
        assert_eq!(strategy, FixStrategy::FixAssertion);
    }

    #[test]
    fn suggest_fix_strategy_falls_back_to_generic() {
        let a = analyzer();
        let strategy =
            a.suggest_fix_strategy("some unknown message", &ErrorType::Unknown, "unknown");
        assert_eq!(strategy, FixStrategy::Generic);
    }

    #[test]
    fn resolve_path_keeps_absolute_paths_untouched() {
        let a = analyzer();
        let result = a.resolve_path("/absolute/path.rs");
        assert_eq!(result, PathBuf::from("/absolute/path.rs"));
    }

    #[test]
    fn resolve_path_joins_workspace_for_relative_paths() {
        let a = analyzer();
        let result = a.resolve_path("src/main.rs");
        assert_eq!(result, PathBuf::from("/workspace/src/main.rs"));
    }

    #[test]
    fn read_snippet_returns_none_for_missing_file() {
        let dir = TempDir::new().unwrap();
        let a = analyzer_at(dir.path());
        let missing = dir.path().join("does-not-exist.rs");
        assert!(a.read_snippet(&missing, 1).is_none());
    }

    #[test]
    fn read_snippet_returns_symmetric_window_around_target() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("test.rs");
        std::fs::write(
            &file,
            "line1\nline2\nline3\nline4\nline5\nline6\nline7\nline8\nline9\nline10\n",
        )
        .unwrap();

        let a = analyzer_at(dir.path());
        let snippet = a.read_snippet(&file, 5).expect("snippet");

        // Line 5 is the target. The window should include three lines
        // before (2, 3, 4) and three after (6, 7, 8).
        assert!(snippet.contains("line2"));
        assert!(snippet.contains("line5"));
        assert!(snippet.contains("line8"));
        assert!(!snippet.contains("line1"));
        assert!(!snippet.contains("line9"));
    }

    #[test]
    fn read_snippet_clamps_at_start_of_file() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("test.rs");
        std::fs::write(&file, "a\nb\nc\nd\ne\nf\ng\nh\n").unwrap();

        let a = analyzer_at(dir.path());
        let snippet = a.read_snippet(&file, 1).expect("snippet");
        assert!(snippet.contains('a'));
        assert!(snippet.contains('d'));
    }

    #[test]
    fn read_snippet_returns_none_when_target_past_end() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("test.rs");
        std::fs::write(&file, "a\nb\nc\n").unwrap();

        let a = analyzer_at(dir.path());
        assert!(a.read_snippet(&file, 10).is_none());
    }

    #[test]
    fn read_snippet_returns_none_for_empty_file() {
        let dir = TempDir::new().unwrap();
        let file = dir.path().join("empty.rs");
        std::fs::write(&file, "").unwrap();

        let a = analyzer_at(dir.path());
        assert!(a.read_snippet(&file, 1).is_none());
    }

    #[test]
    fn analyze_rust_panic_produces_full_diagnosis() {
        let a = analyzer();
        let msg = "thread 'main' panicked at 'called `Option::unwrap()` on a `None` value', src/main.rs:42:13";
        let diag = a.analyze(msg);

        assert_eq!(diag.language, "rust");
        assert_eq!(diag.error_type, ErrorType::RuntimePanic);
        assert_eq!(diag.suggested_strategy, FixStrategy::AddErrorHandling);
        let loc = diag.primary_location.expect("primary location");
        assert_eq!(loc.line, 42);
        assert_eq!(loc.column, Some(13));
    }

    #[test]
    fn analyze_unknown_input_produces_unknown_diagnosis() {
        let a = analyzer();
        let diag = a.analyze("nothing to see here");
        assert_eq!(diag.language, "unknown");
        assert_eq!(diag.error_type, ErrorType::Unknown);
        assert_eq!(diag.suggested_strategy, FixStrategy::Generic);
        assert!(diag.primary_location.is_none());
        assert!(diag.related_locations.is_empty());
    }

    #[test]
    fn analyze_preserves_original_message() {
        let a = analyzer();
        let msg = "some error text that will not classify";
        let diag = a.analyze(msg);
        assert_eq!(diag.original_message, msg);
    }

    #[test]
    fn analyze_javascript_produces_full_diagnosis() {
        let a = analyzer();
        let msg = "ReferenceError: helper is not defined\n    at run (src/app.js:42:15)";
        let diag = a.analyze(msg);

        assert_eq!(diag.language, "javascript");
        assert_eq!(diag.error_type, ErrorType::ImportError);
        assert_eq!(diag.suggested_strategy, FixStrategy::FixImport);
        assert!(diag.keywords.contains(&"helper".to_string()));
    }

    #[test]
    fn error_type_display_is_human_readable() {
        assert_eq!(ErrorType::CompilationError.to_string(), "Compilation Error");
        assert_eq!(ErrorType::RuntimePanic.to_string(), "Runtime Panic");
        assert_eq!(ErrorType::TestFailure.to_string(), "Test Failure");
        assert_eq!(ErrorType::ImportError.to_string(), "Import Error");
        assert_eq!(ErrorType::Unknown.to_string(), "Unknown Error");
    }

    #[test]
    fn fix_strategy_description_is_non_empty_for_every_variant() {
        for strategy in [
            FixStrategy::AddErrorHandling,
            FixStrategy::FixImport,
            FixStrategy::FixTypeMismatch,
            FixStrategy::FixAssertion,
            FixStrategy::FixBoundsCheck,
            FixStrategy::Generic,
        ] {
            assert!(!strategy.description().is_empty());
        }
    }

    #[test]
    fn extract_keywords_rust_symbol_path() {
        let a = analyzer();
        let kws = a.extract_keywords(
            "error[E0432]: unresolved import `crate::auth::validate_token`",
            "rust",
        );
        assert!(kws.iter().any(|k| k == "crate::auth::validate_token"));
    }

    #[test]
    fn extract_related_locations_python() {
        let a = analyzer();
        let msg = "Traceback (most recent call last):\n  \
                   File \"a.py\", line 1, in f\n    pass\n  \
                   File \"b.py\", line 2, in g\n    pass";
        let related = a.extract_related_locations(msg, "python");
        assert_eq!(related.len(), 2);
    }

    #[test]
    fn extract_related_locations_go_and_java_are_empty() {
        // Documents that the extractor currently only handles rust,
        // python and javascript.
        let a = analyzer();
        assert!(a.extract_related_locations("    /proj/main.go:42", "go").is_empty());
        assert!(a.extract_related_locations("    at com.Foo.bar(Foo.java:10)", "java").is_empty());
    }

    #[test]
    fn analyze_python_runtime_value_error() {
        let a = analyzer();
        let msg = "Traceback (most recent call last):\n  \
                   File \"app.py\", line 5\nValueError: bad";
        let d = a.analyze(msg);
        assert_eq!(d.language, "python");
        assert_eq!(d.error_type, ErrorType::RuntimePanic);
        assert_eq!(d.suggested_strategy, FixStrategy::Generic);
    }
}
