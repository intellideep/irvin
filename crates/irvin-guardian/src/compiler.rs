//! Rule compilation and pattern matching for the Guardian enforcement engine.
//!
//! A rule reaches the compiler in one of two forms. Natural language
//! phrases such as "no usar unwrap" or "functions under 30 lines" are
//! produced by users typing rules, and structured entries with an
//! explicit regex pattern or AST constraint are produced by the workspace
//! rule file. Both forms are converted into a `CompiledRule` that can be
//! evaluated against raw file content or against a unified diff.
//!
//! Four families of matcher are produced. Regex matchers scan individual
//! lines for textual patterns. Diff counter matchers (`MaxLines` and
//! `MaxMethods`) count additions in a unified diff and are the fallback
//! for phrases that do not map to a richer matcher. Structural matchers
//! (`FunctionLineLimit`, `ClassMethodLimit` and `FileLineLimit`) parse
//! the file with the shared `UniversalCodeParser` and enforce numeric
//! limits on the shape of the code itself.
//!
//! Structural matchers only run against full file content. A unified diff
//! does not carry enough information to reconstruct the file, so when
//! `check_diff` encounters a structural matcher it logs a debug trace and
//! returns no violation. This is a deliberate limitation: the pre apply
//! path always has the content at hand, and the pre commit path can be
//! extended later if structural enforcement on diffs becomes a
//! requirement.
//!
//! Parsing is the expensive step. A single file is parsed once per
//! evaluation call and the result is not cached here. Callers that need
//! to run many structural rules against the same file should either
//! cache the parse themselves or rely on the higher level
//! `RuleEnforcer`, which already holds the shared parser and can batch
//! evaluations.

use irvin_core::{EntityType, IrvinError, Result};
use irvin_graph::parser::UniversalCodeParser;
use serde::{ser::SerializeMap, Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, RwLock};
use tracing::{debug, info};

/// A compiled Guardian rule ready for evaluation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledRule {
    /// Unique identifier for the rule, taken from the phrase or the YAML
    /// `id` field.
    pub id: String,
    /// Human readable description shown in violation reports.
    pub description: String,
    /// Severity assigned to the rule when it fires.
    pub severity: ViolationSeverity,
    /// Optional glob that scopes the rule to a subset of files. When
    /// absent, the rule applies to every file the enforcer evaluates.
    pub file_glob: Option<String>,
    /// Optional text suggesting how to fix a violation produced by the
    /// rule.
    pub suggested_fix: Option<String>,
    /// The evaluation strategy that decides whether a rule fires.
    pub matcher: RuleMatcher,
}

impl CompiledRule {
    /// Returns true when the rule applies to the given file path.
    ///
    /// A rule with no glob applies everywhere. A rule with a glob applies
    /// when the glob matches the full path, using the same syntax accepted
    /// by `glob_match`, which is the syntax used elsewhere in the project
    /// for file scoping.
    pub fn applies_to_file(&self, file_path: &str) -> bool {
        match &self.file_glob {
            Some(glob) => {
                if glob_match::glob_match(glob, file_path) {
                    return true;
                }

                if let Some(stripped) = glob.strip_prefix("**/") {
                    if glob_match::glob_match(stripped, file_path) {
                        return true;
                    }
                }
                false
            }
            None => true,
        }
    }

    /// Evaluates the rule against a unified diff.
    ///
    /// Only added lines are inspected. Removed lines and hunk headers are
    /// ignored so that a rule never fires because a forbidden pattern was
    /// deleted. Regex matchers scan each added line, and diff counters
    /// count additions directly. Structural matchers are skipped because
    /// reconstructing the file from a diff would require the original
    /// content and the hunk application logic, neither of which is
    /// available here.
    pub fn check_diff(&self, file_path: &str, diff_text: &str) -> Option<Violation> {
        if !self.applies_to_file(file_path) {
            return None;
        }
        match &self.matcher {
            RuleMatcher::Regex(re) => {
                let added_lines = diff_text.lines().enumerate().filter_map(|(i, l)| {
                    if l.starts_with('+') && !l.starts_with("+++") {
                        Some((i + 1, &l[1..]))
                    } else {
                        None
                    }
                });
                for (line_num, line_content) in added_lines {
                    if re.is_match(line_content) {
                        return Some(self.violation(
                            file_path,
                            line_num,
                            format!(
                                "{}: pattern '{}' matched at line {}",
                                self.description,
                                re.as_str(),
                                line_num
                            ),
                        ));
                    }
                }
                None
            }
            RuleMatcher::MaxLines(max) => {
                let added_count = diff_text
                    .lines()
                    .filter(|l| l.starts_with('+') && !l.starts_with("+++"))
                    .count();
                if added_count > *max {
                    Some(self.violation(
                        file_path,
                        1,
                        format!(
                            "{}: {} lines added exceeds maximum of {}",
                            self.description, added_count, max
                        ),
                    ))
                } else {
                    None
                }
            }
            RuleMatcher::MaxMethods(max) => {
                let method_count = diff_text
                    .lines()
                    .filter(|l| {
                        let t = l.trim_start_matches('+').trim();
                        t.starts_with("fn ")
                            || t.starts_with("pub fn ")
                            || t.starts_with("def ")
                            || t.starts_with("function ")
                    })
                    .count();
                if method_count > *max {
                    Some(self.violation(
                        file_path,
                        1,
                        format!(
                            "{}: {} methods added exceeds maximum of {}",
                            self.description, method_count, max
                        ),
                    ))
                } else {
                    None
                }
            }
            RuleMatcher::FunctionLineLimit { .. }
            | RuleMatcher::ClassMethodLimit { .. }
            | RuleMatcher::FileLineLimit { .. } => {
                debug!(
                    rule = %self.id,
                    file = %file_path,
                    "structural rule skipped for diff: full file content is not available"
                );
                None
            }
        }
    }

    /// Evaluates the rule against the full content of a file.
    ///
    /// Regex matchers scan each line and report the first hit. Diff
    /// counter matchers fall back to whole file semantics when given
    /// content instead of a diff, counting total lines or total method
    /// declarations rather than additions. Structural matchers hand the
    /// content to the parser, walk the resulting nodes, and enforce the
    /// corresponding limit.
    ///
    /// Line numbers in the returned violation are one based, matching
    /// what a human reader would see in an editor.
    pub fn check_content(
        &self,
        file_path: &str,
        content: &str,
        parser: &UniversalCodeParser,
    ) -> Option<Violation> {
        if !self.applies_to_file(file_path) {
            return None;
        }
        match &self.matcher {
            RuleMatcher::Regex(re) => {
                for (line_idx, line) in content.lines().enumerate() {
                    if re.is_match(line) {
                        return Some(self.violation(
                            file_path,
                            line_idx + 1,
                            format!(
                                "{}: pattern '{}' matched at line {}",
                                self.description,
                                re.as_str(),
                                line_idx + 1
                            ),
                        ));
                    }
                }
                None
            }
            RuleMatcher::MaxLines(max) => {
                let count = content.lines().count();
                if count > *max {
                    Some(self.violation(
                        file_path,
                        1,
                        format!(
                            "{}: file has {} lines (max {})",
                            self.description, count, max
                        ),
                    ))
                } else {
                    None
                }
            }
            RuleMatcher::MaxMethods(max) => {
                let count = content
                    .lines()
                    .filter(|l| {
                        let t = l.trim();
                        t.starts_with("fn ")
                            || t.starts_with("pub fn ")
                            || t.starts_with("async fn ")
                            || t.starts_with("pub async fn ")
                            || t.starts_with("def ")
                            || t.starts_with("function ")
                            || t.starts_with("public ")
                    })
                    .count();
                if count > *max {
                    Some(self.violation(
                        file_path,
                        1,
                        format!(
                            "{}: file has {} methods (max {})",
                            self.description, count, max
                        ),
                    ))
                } else {
                    None
                }
            }
            RuleMatcher::FunctionLineLimit { max } => {
                self.check_function_line_limit(file_path, content, *max, parser)
            }
            RuleMatcher::ClassMethodLimit { max } => {
                self.check_class_method_limit(file_path, content, *max, parser)
            }
            RuleMatcher::FileLineLimit { max } => {
                let count = content.lines().count();
                if count > *max {
                    Some(self.violation(
                        file_path,
                        1,
                        format!(
                            "{}: file has {} lines (max {})",
                            self.description, count, max
                        ),
                    ))
                } else {
                    None
                }
            }
        }
    }

    fn check_function_line_limit(
        &self,
        file_path: &str,
        content: &str,
        max: usize,
        parser: &UniversalCodeParser,
    ) -> Option<Violation> {
        let nodes = self.parse_or_skip(file_path, content, parser)?;
        for node in nodes.iter().filter(|n| n.entity_type == EntityType::Function) {
            if node.line_end < node.line_start {
                continue;
            }
            let span = node.line_end - node.line_start + 1;
            if span > max {
                return Some(self.violation(
                    file_path,
                    node.line_start,
                    format!(
                        "{}: function '{}' spans {} lines (max {})",
                        self.description, node.name, span, max
                    ),
                ));
            }
        }
        None
    }

    fn check_class_method_limit(
        &self,
        file_path: &str,
        content: &str,
        max: usize,
        parser: &UniversalCodeParser,
    ) -> Option<Violation> {
        let nodes = self.parse_or_skip(file_path, content, parser)?;
        for class in nodes.iter().filter(|n| n.entity_type == EntityType::Class) {
            let method_count = nodes
                .iter()
                .filter(|n| n.entity_type == EntityType::Function && belongs_to_class(n, class))
                .take(max + 1)
                .count();
            if method_count > max {
                return Some(self.violation(
                    file_path,
                    class.line_start,
                    format!(
                        "{}: class '{}' declares {} methods (max {})",
                        self.description, class.name, method_count, max
                    ),
                ));
            }
        }
        None
    }

    fn parse_or_skip(
        &self,
        file_path: &str,
        content: &str,
        parser: &UniversalCodeParser,
    ) -> Option<Vec<irvin_core::CodeNode>> {
        match parser.parse(Path::new(file_path), content) {
            Ok((nodes, _edges)) => Some(nodes),
            Err(e) => {
                debug!(
                    rule = %self.id,
                    file = %file_path,
                    error = %e,
                    "structural rule skipped: file could not be parsed"
                );
                None
            }
        }
    }

    fn violation(&self, file_path: &str, line: usize, message: String) -> Violation {
        Violation {
            rule_id: self.id.clone(),
            severity: self.severity,
            message,
            file_path: file_path.to_string(),
            line,
            suggested_fix: self.suggested_fix.clone(),
        }
    }
}

/// The uncompiled pattern shape produced before a `CompiledRule` is built.
#[derive(Debug, Clone)]
pub enum RulePattern {
    /// A structural pattern expressed as a Tree-sitter query string.
    ///
    /// The query text is retained for logging and future expansion. The
    /// optional constraint determines the concrete `RuleMatcher` produced
    /// at compile time. The language field is metadata only: the parser
    /// dispatches by file extension, so the same compiled rule can be
    /// evaluated against any file the parser recognises.
    Ast {
        /// Tree-sitter query string describing the structural pattern.
        query: String,
        /// Programming language identifier the query was authored for.
        language: String,
        /// Optional numeric constraint applied after the query match.
        constraint: Option<AstConstraint>,
    },
    /// A textual pattern expressed as a regular expression.
    Regex {
        /// The regular expression source string.
        pattern: String,
        /// Optional glob that scopes the pattern to a subset of files.
        file_glob: Option<String>,
    },
}

impl RulePattern {
    /// Compiles the embedded regex if this is a `Regex` variant.
    pub fn regex_pattern(&self) -> Option<regex::Regex> {
        match self {
            Self::Regex { pattern, .. } => regex::Regex::new(pattern).ok(),
            _ => None,
        }
    }
}

impl Serialize for RulePattern {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct RulePatternSer<'a> {
            kind: &'a str,
            query: Option<&'a str>,
            language: Option<&'a str>,
            pattern: Option<&'a str>,
            file_glob: Option<&'a str>,
        }
        match self {
            Self::Ast { query, language, .. } => RulePatternSer {
                kind: "ast",
                query: Some(query),
                language: Some(language),
                pattern: None,
                file_glob: None,
            }
            .serialize(serializer),
            Self::Regex { pattern, file_glob } => RulePatternSer {
                kind: "regex",
                query: None,
                language: None,
                pattern: Some(pattern),
                file_glob: file_glob.as_deref(),
            }
            .serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for RulePattern {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct RulePatternDe {
            kind: String,
            query: Option<String>,
            language: Option<String>,
            pattern: Option<String>,
            file_glob: Option<String>,
        }
        let de = RulePatternDe::deserialize(deserializer)?;
        match de.kind.as_str() {
            "ast" => Ok(Self::Ast {
                query: de.query.unwrap_or_default(),
                language: de.language.unwrap_or_default(),
                constraint: None,
            }),
            "regex" => Ok(Self::Regex {
                pattern: de.pattern.unwrap_or_default(),
                file_glob: de.file_glob,
            }),
            _ => Err(serde::de::Error::custom("unknown RulePattern kind")),
        }
    }
}

/// Numeric constraints that a structural rule can enforce.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AstConstraint {
    /// Maximum span of a single function, measured from its opening
    /// declaration to its closing brace inclusive.
    MaxLines(usize),
    /// Maximum number of method declarations inside a class.
    MaxMethods(usize),
    /// Maximum number of lines in a file. This is the only structural
    /// constraint that does not require parsing, but it is grouped with
    /// the others because it is triggered by the same natural language
    /// shape.
    MaxFileLines(usize),
    /// A free form constraint to be interpreted by an LLM later.
    Custom(String),
}

/// Severity of a rule violation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ViolationSeverity {
    /// Purely informational, does not block anything.
    Info,
    /// Reported to the user but does not block the operation.
    Warning,
    /// Blocks the operation until the violation is addressed.
    Error,
}

impl std::fmt::Display for ViolationSeverity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Info => write!(f, "info"),
            Self::Warning => write!(f, "warning"),
            Self::Error => write!(f, "error"),
        }
    }
}

/// The evaluation strategy that a compiled rule uses.
#[derive(Debug, Clone)]
pub enum RuleMatcher {
    /// Matches each added line against a compiled regular expression.
    Regex(regex::Regex),
    /// Counts added lines in a diff and fails when the count exceeds the
    /// limit. On full content this falls back to a total line count.
    MaxLines(usize),
    /// Counts added method declarations in a diff and fails when the
    /// count exceeds the limit. On full content this falls back to a
    /// total method declaration count.
    MaxMethods(usize),
    /// Parses the file and fails when any single function spans more than
    /// the given number of lines.
    FunctionLineLimit {
        /// Maximum span allowed for a single function.
        max: usize,
    },
    /// Parses the file and fails when any single class declares more than
    /// the given number of methods.
    ClassMethodLimit {
        /// Maximum number of method declarations allowed per class.
        max: usize,
    },
    /// Counts total lines in the file and fails when the count exceeds
    /// the limit. This matcher is only meaningful against full content.
    FileLineLimit {
        /// Maximum number of lines allowed in a file.
        max: usize,
    },
}

impl Serialize for RuleMatcher {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match self {
            RuleMatcher::Regex(re) => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("type", "regex")?;
                map.serialize_entry("pattern", re.as_str())?;
                map.end()
            }
            RuleMatcher::MaxLines(max) => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("type", "max_lines")?;
                map.serialize_entry("value", max)?;
                map.end()
            }
            RuleMatcher::MaxMethods(max) => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("type", "max_methods")?;
                map.serialize_entry("value", max)?;
                map.end()
            }
            RuleMatcher::FunctionLineLimit { max } => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("type", "function_line_limit")?;
                map.serialize_entry("value", max)?;
                map.end()
            }
            RuleMatcher::ClassMethodLimit { max } => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("type", "class_method_limit")?;
                map.serialize_entry("value", max)?;
                map.end()
            }
            RuleMatcher::FileLineLimit { max } => {
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("type", "file_line_limit")?;
                map.serialize_entry("value", max)?;
                map.end()
            }
        }
    }
}

impl<'de> Deserialize<'de> for RuleMatcher {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct MatcherHelper {
            #[serde(rename = "type")]
            matcher_type: String,
            pattern: Option<String>,
            value: Option<usize>,
        }

        let helper = MatcherHelper::deserialize(deserializer)?;

        let require_value = |helper: &MatcherHelper| -> Result<usize, D::Error> {
            helper.value.ok_or_else(|| {
                serde::de::Error::custom(format!(
                    "missing 'value' field for {} matcher",
                    helper.matcher_type
                ))
            })
        };

        match helper.matcher_type.as_str() {
            "regex" => {
                let pattern = helper.pattern.ok_or_else(|| {
                    serde::de::Error::custom("missing 'pattern' field for regex matcher")
                })?;
                let regex = regex::Regex::new(&pattern).map_err(serde::de::Error::custom)?;
                Ok(RuleMatcher::Regex(regex))
            }
            "max_lines" => Ok(RuleMatcher::MaxLines(require_value(&helper)?)),
            "max_methods" => Ok(RuleMatcher::MaxMethods(require_value(&helper)?)),
            "function_line_limit" => Ok(RuleMatcher::FunctionLineLimit {
                max: require_value(&helper)?,
            }),
            "class_method_limit" => Ok(RuleMatcher::ClassMethodLimit {
                max: require_value(&helper)?,
            }),
            "file_line_limit" => Ok(RuleMatcher::FileLineLimit {
                max: require_value(&helper)?,
            }),
            _ => Err(serde::de::Error::custom(format!(
                "unknown matcher type: {}",
                helper.matcher_type
            ))),
        }
    }
}

/// A single rule violation detected during code evaluation.
#[derive(Debug, Clone)]
pub struct Violation {
    /// Identifier of the rule that produced this violation.
    pub rule_id: String,
    /// Severity carried over from the compiled rule.
    pub severity: ViolationSeverity,
    /// Human readable explanation of what was detected.
    pub message: String,
    /// Path of the file where the violation was found.
    pub file_path: String,
    /// One based line number where the violation was found.
    pub line: usize,
    /// Optional fix suggestion copied from the compiled rule.
    pub suggested_fix: Option<String>,
}

/// Compiles natural language rule phrases into executable matchers.
///
/// The compiler caches results keyed on the original phrase, so repeated
/// calls with the same text return the same `CompiledRule` without
/// recompiling the regex or re running the heuristic keyword scan. The
/// cache can be cleared at any time, which is useful when the underlying
/// rule file is edited during a session.
///
/// The compiler does not hold a parser. Parsing happens at evaluation
/// time and the parser is supplied by the caller, which lets the same
/// compiled rule be reused across workspaces with different parser
/// configurations.
#[derive(Debug)]
pub struct RuleCompiler {
    cache: Arc<RwLock<HashMap<String, CompiledRule>>>,
}

impl RuleCompiler {
    /// Creates a new compiler with an empty cache.
    pub fn new() -> Self {
        Self {
            cache: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Compiles a natural language rule into an executable pattern.
    ///
    /// The compiler inspects the phrase for keywords that suggest a
    /// structural constraint. Phrases that mention file lines, function
    /// lines, methods, functions, classes, depth or complexity produce a
    /// structural matcher that parses the file at evaluation time.
    /// Everything else is treated as a textual pattern and compiled into
    /// a regular expression.
    ///
    /// Returns an error when the phrase is empty or when the derived
    /// regex does not compile.
    pub fn compile(
        &self,
        rule_text: &str,
        severity: ViolationSeverity,
    ) -> Result<CompiledRule> {
        if rule_text.trim().is_empty() {
            return Err(IrvinError::validation("rule text cannot be empty"));
        }

        if let Some(cached) = self.get_cached(rule_text) {
            debug!("Using cached compiled rule for: {}", rule_text);
            return Ok(cached);
        }

        info!("Compiling rule: {}", rule_text);

        let pattern = if self.requires_ast(rule_text) {
            self.compile_ast_pattern(rule_text)?
        } else {
            self.compile_regex_pattern(rule_text)?
        };

        let description = self.generate_description(rule_text, &pattern);
        let suggested_fix = self.generate_suggested_fix(rule_text, &pattern);

        let file_glob = match &pattern {
            RulePattern::Regex { file_glob, .. } => file_glob.clone(),
            RulePattern::Ast { .. } => None,
        };

        let matcher = match &pattern {
            RulePattern::Regex { pattern: pat, .. } => {
                let re = regex::Regex::new(pat).map_err(|e| {
                    tracing::warn!("Invalid regex pattern '{}': {}", pat, e);
                    IrvinError::config(format!("Invalid regex pattern: {}", e))
                })?;
                RuleMatcher::Regex(re)
            }
            RulePattern::Ast { constraint, .. } => match constraint {
                Some(AstConstraint::MaxLines(max)) => {
                    RuleMatcher::FunctionLineLimit { max: *max }
                }
                Some(AstConstraint::MaxMethods(max)) => {
                    RuleMatcher::ClassMethodLimit { max: *max }
                }
                Some(AstConstraint::MaxFileLines(max)) => {
                    RuleMatcher::FileLineLimit { max: *max }
                }
                Some(AstConstraint::Custom(_)) | None => RuleMatcher::MaxLines(30),
            },
        };

        let compiled = CompiledRule {
            id: rule_text.to_string(),
            description,
            severity,
            file_glob,
            suggested_fix,
            matcher,
        };

        self.cache_compiled(rule_text, compiled.clone());

        info!("Rule compiled successfully: {}", rule_text);
        Ok(compiled)
    }

    /// Returns true when the phrase should be treated as a structural
    /// constraint rather than as a textual pattern.
    fn requires_ast(&self, rule_text: &str) -> bool {
        let lower = rule_text.to_lowercase();

        lower.contains("líneas")
            || lower.contains("lines")
            || lower.contains("métodos")
            || lower.contains("methods")
            || lower.contains("funciones")
            || lower.contains("functions")
            || lower.contains("clases")
            || lower.contains("classes")
            || lower.contains("profundidad")
            || lower.contains("depth")
            || lower.contains("complejidad")
            || lower.contains("complexity")
    }

    /// Produces a structural pattern for phrases that describe a numeric
    /// limit on code size or shape.
    ///
    /// File level limits are detected before function level limits. A
    /// phrase that mentions both file and lines, such as "file with at
    /// most 500 lines", maps to `MaxFileLines`. A phrase that mentions
    /// only lines, such as "functions under 30 lines", maps to
    /// `MaxLines`, which the caller translates into a per function span
    /// check. Method limits map to `MaxMethods` and are translated into a
    /// per class method count check.
    fn compile_ast_pattern(&self, rule_text: &str) -> Result<RulePattern> {
        let lower = rule_text.to_lowercase();

        let has_lines = lower.contains("líneas") || lower.contains("lines");
        let has_methods = lower.contains("métodos") || lower.contains("methods");
        let has_file = lower.contains("file") || lower.contains("archivo");

        let constraint = if has_file && has_lines {
            Some(AstConstraint::MaxFileLines(
                self.extract_number(rule_text).unwrap_or(500),
            ))
        } else if has_lines {
            Some(AstConstraint::MaxLines(
                self.extract_number(rule_text).unwrap_or(30),
            ))
        } else if has_methods {
            Some(AstConstraint::MaxMethods(
                self.extract_number(rule_text).unwrap_or(10),
            ))
        } else {
            None
        };

        let query = match &constraint {
            Some(AstConstraint::MaxFileLines(_)) => "(source_file) @root".to_string(),
            Some(AstConstraint::MaxLines(_)) => "(function_item) @func".to_string(),
            Some(AstConstraint::MaxMethods(_)) => "(class_declaration) @class".to_string(),
            _ => "(function_item) @func".to_string(),
        };

        let language = if lower.contains("rust") || lower.contains(".rs") {
            "rust".to_string()
        } else if lower.contains("python") || lower.contains(".py") {
            "python".to_string()
        } else {
            "rust".to_string()
        };

        Ok(RulePattern::Ast {
            query,
            language,
            constraint,
        })
    }

    /// Produces a textual pattern for phrases that describe a forbidden or
    /// required identifier.
    ///
    /// When the phrase uses the "no usar" or "don't use" shape, the
    /// following token becomes the forbidden term. When the phrase uses
    /// the "siempre usar" or "always use" shape, the following token
    /// becomes the required term. Note that the compiled regex simply
    /// matches the token; it does not enforce the polarity of the
    /// requirement, so a "siempre usar X" rule produces the same matcher
    /// as "no usar X" and relies on the surrounding workflow to interpret
    /// the description.
    fn compile_regex_pattern(&self, rule_text: &str) -> Result<RulePattern> {
        let lower = rule_text.to_lowercase();

        let regex_str = if lower.contains("no usar") || lower.contains("don't use") {
            let forbidden = self.extract_forbidden_pattern(rule_text);
            format!(r"\b{}\b", regex::escape(&forbidden))
        } else if lower.contains("siempre usar") || lower.contains("always use") {
            let required = self.extract_required_pattern(rule_text);
            format!(r"\b{}\b", regex::escape(&required))
        } else {
            format!(r"\b{}\b", regex::escape(rule_text))
        };

        regex::Regex::new(&regex_str)
            .map_err(|e| IrvinError::validation(format!("Invalid regex: {}", e)))?;

        let file_glob = if lower.contains(".rs") {
            Some("**/*.rs".to_string())
        } else if lower.contains(".py") {
            Some("**/*.py".to_string())
        } else {
            None
        };

        Ok(RulePattern::Regex {
            pattern: regex_str,
            file_glob,
        })
    }

    /// Reads the first integer that appears in the phrase.
    fn extract_number(&self, text: &str) -> Option<usize> {
        let re = regex::Regex::new(r"(\d+)").ok()?;
        re.captures(text)
            .and_then(|caps| caps.get(1))
            .and_then(|m| m.as_str().parse().ok())
    }

    /// Reads the token that follows a forbidden marker such as "no usar"
    /// or "don't use".
    fn extract_forbidden_pattern(&self, text: &str) -> String {
        let lower = text.to_lowercase();

        if let Some(idx) = lower.find("no usar") {
            let after = &text[idx + 7..];
            after
                .trim()
                .split_whitespace()
                .next()
                .unwrap_or("unwrap")
                .to_string()
        } else if let Some(idx) = lower.find("don't use") {
            let after = &text[idx + 9..];
            after
                .trim()
                .split_whitespace()
                .next()
                .unwrap_or("unwrap")
                .to_string()
        } else {
            "unwrap".to_string()
        }
    }

    /// Reads the token that follows a required marker such as "siempre
    /// usar" or "always use".
    fn extract_required_pattern(&self, text: &str) -> String {
        let lower = text.to_lowercase();

        if let Some(idx) = lower.find("siempre usar") {
            let after = &text[idx + 12..];
            after
                .trim()
                .split_whitespace()
                .next()
                .unwrap_or("Result")
                .to_string()
        } else if let Some(idx) = lower.find("always use") {
            let after = &text[idx + 10..];
            after
                .trim()
                .split_whitespace()
                .next()
                .unwrap_or("Result")
                .to_string()
        } else {
            "Result".to_string()
        }
    }

    /// Builds a human readable description for the compiled rule.
    fn generate_description(&self, rule_text: &str, pattern: &RulePattern) -> String {
        match pattern {
            RulePattern::Ast { constraint, .. } => match constraint {
                Some(AstConstraint::MaxLines(n)) => {
                    format!("{} (máximo {} líneas)", rule_text, n)
                }
                Some(AstConstraint::MaxMethods(n)) => {
                    format!("{} (máximo {} métodos)", rule_text, n)
                }
                Some(AstConstraint::MaxFileLines(n)) => {
                    format!("{} (máximo {} líneas de archivo)", rule_text, n)
                }
                _ => rule_text.to_string(),
            },
            RulePattern::Regex { file_glob, .. } => {
                if let Some(glob) = file_glob {
                    format!("{} (archivos {})", rule_text, glob)
                } else {
                    rule_text.to_string()
                }
            }
        }
    }

    /// Produces a suggested fix for the most common rule shapes.
    fn generate_suggested_fix(&self, rule_text: &str, _pattern: &RulePattern) -> Option<String> {
        let lower = rule_text.to_lowercase();

        if lower.contains("unwrap") {
            Some("Replace .unwrap() with ? operator or match expression".to_string())
        } else if lower.contains("expect") {
            Some("Replace .expect() with proper error handling".to_string())
        } else {
            None
        }
    }

    fn get_cached(&self, rule_text: &str) -> Option<CompiledRule> {
        match self.cache.read() {
            Ok(cache) => cache.get(rule_text).cloned(),
            Err(_) => None,
        }
    }

    fn cache_compiled(&self, rule_text: &str, compiled: CompiledRule) {
        if let Ok(mut cache) = self.cache.write() {
            cache.insert(rule_text.to_string(), compiled);
        }
    }

    /// Drops every cached compilation. The next call to `compile` will
    /// rebuild from scratch.
    pub fn clear_cache(&self) {
        if let Ok(mut cache) = self.cache.write() {
            cache.clear();
            info!("Rule compiler cache cleared");
        }
    }
}

impl Default for RuleCompiler {
    fn default() -> Self {
        Self::new()
    }
}

/// Returns true when a function node belongs to a class based on the
/// naming convention the parser uses to qualify method names.
///
/// Python emits methods as `ClassName.method`, Rust emits them as
/// `Type::method` and Go emits them as `Receiver.method`. The prefix
/// with its separator is a stable signal of membership that does not
/// depend on how the parser calculates line spans, which vary across
/// languages and tree-sitter versions.
fn belongs_to_class(function: &irvin_core::CodeNode, class: &irvin_core::CodeNode) -> bool {
    let dot_prefix = format!("{}.", class.name);
    let colon_prefix = format!("{}::", class.name);
    function.name.starts_with(&dot_prefix) || function.name.starts_with(&colon_prefix)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parser() -> UniversalCodeParser {
        UniversalCodeParser::new().expect("parser must initialize")
    }

    fn compile_regex(rule: &str) -> CompiledRule {
        RuleCompiler::new()
            .compile(rule, ViolationSeverity::Error)
            .expect("rule must compile")
    }

    fn compile_rule(rule: &str) -> CompiledRule {
        RuleCompiler::new()
            .compile(rule, ViolationSeverity::Error)
            .expect("rule must compile")
    }

    fn diff_with_added(content: &str) -> String {
        let mut diff = String::from("--- a/example.rs\n+++ b/example.rs\n");
        diff.push_str("@@ -0,0 +1,1 @@\n");
        for line in content.lines() {
            diff.push('+');
            diff.push_str(line);
            diff.push('\n');
        }
        diff
    }

    #[test]
    fn detects_structural_keywords() {
        let c = RuleCompiler::new();
        assert!(c.requires_ast("functions under 30 lines"));
        assert!(c.requires_ast("classes with at most 10 methods"));
        assert!(c.requires_ast("complejidad ciclomática baja"));
        assert!(c.requires_ast("depth limit for nesting"));
        assert!(c.requires_ast("file under 500 lines"));
    }

    #[test]
    fn does_not_classify_textual_rules_as_structural() {
        let c = RuleCompiler::new();
        assert!(!c.requires_ast("no usar unwrap"));
        assert!(!c.requires_ast("avoid println in production"));
        assert!(!c.requires_ast("don't use unsafe"));
    }

    #[test]
    fn extracts_limit_from_structural_phrase() {
        let c = RuleCompiler::new();
        assert_eq!(c.extract_number("30 líneas"), Some(30));
        assert_eq!(c.extract_number("max 10 methods"), Some(10));
        assert_eq!(c.extract_number("no number here"), None);
    }

    #[test]
    fn extracts_forbidden_token_from_spanish_phrase() {
        let c = RuleCompiler::new();
        assert_eq!(c.extract_forbidden_pattern("no usar unwrap"), "unwrap");
    }

    #[test]
    fn extracts_forbidden_token_from_english_phrase() {
        let c = RuleCompiler::new();
        assert_eq!(c.extract_forbidden_pattern("don't use unsafe"), "unsafe");
    }

    #[test]
    fn extracts_required_token_from_spanish_phrase() {
        let c = RuleCompiler::new();
        assert_eq!(c.extract_required_pattern("siempre usar Result"), "Result");
    }

    #[test]
    fn extracts_required_token_from_english_phrase() {
        let c = RuleCompiler::new();
        assert_eq!(c.extract_required_pattern("always use Option"), "Option");
    }

    #[test]
    fn empty_rule_text_is_rejected() {
        let c = RuleCompiler::new();
        assert!(c.compile("", ViolationSeverity::Error).is_err());
        assert!(c.compile("   ", ViolationSeverity::Error).is_err());
    }

    #[test]
    fn compiles_forbidden_identifier_into_regex_matcher() {
        let rule = compile_regex("no usar unwrap");
        match rule.matcher {
            RuleMatcher::Regex(re) => {
                assert!(re.is_match("value.unwrap()"));
                assert!(!re.is_match("value.expect(\"reason\")"));
            }
            other => panic!("expected regex matcher, got {:?}", other),
        }
    }

    #[test]
    fn compiles_line_limit_into_function_line_limit() {
        let rule = compile_rule("functions under 30 lines");
        match rule.matcher {
            RuleMatcher::FunctionLineLimit { max } => assert_eq!(max, 30),
            other => panic!("expected FunctionLineLimit matcher, got {:?}", other),
        }
    }

    #[test]
    fn compiles_method_limit_into_class_method_limit() {
        let rule = compile_rule("classes with at most 10 methods");
        match rule.matcher {
            RuleMatcher::ClassMethodLimit { max } => assert_eq!(max, 10),
            other => panic!("expected ClassMethodLimit matcher, got {:?}", other),
        }
    }

    #[test]
    fn compiles_file_line_limit_into_file_line_matcher() {
        let rule = compile_rule("file under 500 lines");
        match rule.matcher {
            RuleMatcher::FileLineLimit { max } => assert_eq!(max, 500),
            other => panic!("expected FileLineLimit matcher, got {:?}", other),
        }
    }

    #[test]
    fn file_line_limit_detection_takes_priority_over_function_limit() {
        // Regression test: the phrase "file with at most N lines" must
        // map to MaxFileLines, not to the generic MaxLines branch that
        // would otherwise treat it as a function span check.
        let c = RuleCompiler::new();
        let pattern = c
            .compile_ast_pattern("file with at most 500 lines")
            .expect("pattern must compile");
        match pattern {
            RulePattern::Ast {
                constraint: Some(AstConstraint::MaxFileLines(max)),
                ..
            } => assert_eq!(max, 500),
            other => panic!("expected MaxFileLines constraint, got {:?}", other),
        }
    }

    #[test]
    fn file_line_limit_uses_spanish_file_keyword() {
        let c = RuleCompiler::new();
        let pattern = c
            .compile_ast_pattern("archivo con max 800 lines")
            .expect("pattern must compile");
        match pattern {
            RulePattern::Ast {
                constraint: Some(AstConstraint::MaxFileLines(max)),
                ..
            } => assert_eq!(max, 800),
            other => panic!("expected MaxFileLines constraint, got {:?}", other),
        }
    }

    #[test]
    fn file_line_constraint_produces_source_file_query() {
        let c = RuleCompiler::new();
        let pattern = c
            .compile_ast_pattern("file under 500 lines")
            .expect("pattern must compile");
        match pattern {
            RulePattern::Ast { query, .. } => {
                assert_eq!(query, "(source_file) @root");
            }
            other => panic!("expected Ast pattern, got {:?}", other),
        }
    }

    #[test]
    fn plain_line_limit_produces_function_query() {
        let c = RuleCompiler::new();
        let pattern = c
            .compile_ast_pattern("functions under 30 lines")
            .expect("pattern must compile");
        match pattern {
            RulePattern::Ast { query, .. } => {
                assert_eq!(query, "(function_item) @func");
            }
            other => panic!("expected Ast pattern, got {:?}", other),
        }
    }

    #[test]
    fn method_limit_produces_class_query() {
        let c = RuleCompiler::new();
        let pattern = c
            .compile_ast_pattern("classes with at most 10 methods")
            .expect("pattern must compile");
        match pattern {
            RulePattern::Ast { query, .. } => {
                assert_eq!(query, "(class_declaration) @class");
            }
            other => panic!("expected Ast pattern, got {:?}", other),
        }
    }

    #[test]
    fn file_line_limit_defaults_to_500_when_phrase_omits_number() {
        let c = RuleCompiler::new();
        let pattern = c
            .compile_ast_pattern("file too large with many lines")
            .expect("pattern must compile");
        match pattern {
            RulePattern::Ast {
                constraint: Some(AstConstraint::MaxFileLines(max)),
                ..
            } => assert_eq!(max, 500),
            other => panic!("expected MaxFileLines constraint, got {:?}", other),
        }
    }

    #[test]
    fn propagates_file_glob_from_pattern() {
        let rule = compile_regex("no usar unwrap en .rs");
        assert_eq!(rule.file_glob.as_deref(), Some("**/*.rs"));
    }

    #[test]
    fn compiled_rule_ignores_non_matching_files() {
        let rule = compile_regex("no usar unwrap en .rs");
        assert!(rule.applies_to_file("src/main.rs"));
        assert!(!rule.applies_to_file("src/script.py"));
    }

    #[test]
    fn compiled_rule_without_glob_applies_everywhere() {
        let rule = compile_regex("no usar unwrap");
        assert!(rule.applies_to_file("anything.rs"));
        assert!(rule.applies_to_file("anything.py"));
    }

    #[test]
    fn check_content_flags_forbidden_identifier() {
        let rule = compile_regex("no usar unwrap");
        let content = "fn main() {\n    let v = compute().unwrap();\n}\n";
        let violation = rule
            .check_content("src/main.rs", content, &parser())
            .expect("violation expected");
        assert_eq!(violation.line, 2);
        assert_eq!(violation.severity, ViolationSeverity::Error);
        assert!(violation.suggested_fix.is_some());
    }

    #[test]
    fn check_content_reports_one_based_line_numbers() {
        let rule = compile_regex("no usar unwrap");
        let violation = rule
            .check_content("src/main.rs", "unwrap\n", &parser())
            .expect("violation expected");
        assert_eq!(violation.line, 1);
    }

    #[test]
    fn check_content_returns_none_when_rule_does_not_apply() {
        let rule = compile_regex("no usar unwrap en .rs");
        assert!(rule
            .check_content("src/script.py", "unwrap()", &parser())
            .is_none());
    }

    #[test]
    fn check_diff_only_scans_added_lines() {
        let rule = compile_regex("no usar unwrap");
        let removed = "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1,2 +1,2 @@\n-unwrap()\n+let v = compute();\n";
        assert!(rule.check_diff("src/main.rs", removed).is_none());

        let added = "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1,2 +1,2 @@\n-let v = compute();\n+unwrap()\n";
        assert!(rule.check_diff("src/main.rs", added).is_some());
    }

    #[test]
    fn check_diff_enforces_max_lines() {
        let counter_rule = CompiledRule {
            id: "counter".to_string(),
            description: "counter".to_string(),
            severity: ViolationSeverity::Error,
            file_glob: None,
            suggested_fix: None,
            matcher: RuleMatcher::MaxLines(3),
        };
        assert!(counter_rule
            .check_diff("src/main.rs", &diff_with_added("a\nb\nc\n"))
            .is_none());
        assert!(counter_rule
            .check_diff("src/main.rs", &diff_with_added("a\nb\nc\nd\n"))
            .is_some());
    }

    #[test]
    fn check_diff_enforces_max_methods() {
        let counter_rule = CompiledRule {
            id: "counter".to_string(),
            description: "counter".to_string(),
            severity: ViolationSeverity::Error,
            file_glob: None,
            suggested_fix: None,
            matcher: RuleMatcher::MaxMethods(1),
        };
        assert!(counter_rule
            .check_diff("src/main.rs", &diff_with_added("fn one() {}\nfn two() {}\n"))
            .is_some());
        assert!(counter_rule
            .check_diff("src/main.rs", &diff_with_added("fn one() {}\n"))
            .is_none());
    }

    #[test]
    fn check_diff_skips_structural_matchers() {
        let rule = compile_rule("functions under 3 lines");
        let diff = diff_with_added("fn long() {\n    a();\n    b();\n    c();\n}\n");
        // The diff would represent a long function but the structural
        // matcher cannot evaluate it without the full file.
        assert!(rule.check_diff("src/main.rs", &diff).is_none());
    }

    #[test]
    fn function_line_limit_passes_short_functions() {
        let rule = compile_rule("functions under 5 lines");
        let content = "fn short() {\n    let x = 1;\n}\n";
        assert!(rule
            .check_content("test.rs", content, &parser())
            .is_none());
    }

    #[test]
    fn function_line_limit_catches_long_functions() {
        let rule = compile_rule("functions under 5 lines");
        let content = "\
fn short() {\n\
    let x = 1;\n\
}\n\
fn long() {\n\
    let a = 1;\n\
    let b = 2;\n\
    let c = 3;\n\
    let d = 4;\n\
    let e = 5;\n\
}\n";
        let violation = rule
            .check_content("test.rs", content, &parser())
            .expect("violation expected");
        assert_eq!(violation.line, 4);
        assert!(violation.message.contains("long"));
    }

    #[test]
    fn class_method_limit_passes_small_classes() {
        let rule = compile_rule("classes with at most 5 methods");
        let content = "class Tiny:\n    def one(self):\n        pass\n";
        assert!(rule
            .check_content("test.py", content, &parser())
            .is_none());
    }

    #[test]
    fn class_method_limit_catches_large_classes() {
        let rule = compile_rule("classes with at most 2 methods");
        let content = r#"class Big:
    def one(self):
        pass
    def two(self):
        pass
    def three(self):
        pass
"#;
        let violation = rule
            .check_content("test.py", content, &parser())
            .expect("violation expected");
        assert!(violation.message.contains("Big"));
    }

    #[test]
    fn file_line_limit_counts_all_lines() {
        let rule = CompiledRule {
            id: "file_limit".to_string(),
            description: "file limit".to_string(),
            severity: ViolationSeverity::Warning,
            file_glob: None,
            suggested_fix: None,
            matcher: RuleMatcher::FileLineLimit { max: 2 },
        };
        assert!(rule
            .check_content("src/main.rs", "a\nb\n", &parser())
            .is_none());
        assert!(rule
            .check_content("src/main.rs", "a\nb\nc\n", &parser())
            .is_some());
    }

    #[test]
    fn structural_matchers_handle_unparseable_content() {
        let rule = compile_rule("functions under 5 lines");
        // Binary or garbage content makes the parser fail. The rule
        // should fail open and report no violation.
        let content = "\0\0\0\0\0";
        assert!(rule
            .check_content("test.rs", content, &parser())
            .is_none());
    }

    #[test]
    fn cache_returns_the_same_compiled_rule() {
        let c = RuleCompiler::new();
        let first = c
            .compile("no usar unwrap", ViolationSeverity::Error)
            .unwrap();
        let second = c
            .compile("no usar unwrap", ViolationSeverity::Error)
            .unwrap();
        assert_eq!(first.id, second.id);
        assert_eq!(first.description, second.description);
    }

    #[test]
    fn clearing_cache_forces_recompilation() {
        let c = RuleCompiler::new();
        let _ = c
            .compile("no usar unwrap", ViolationSeverity::Error)
            .unwrap();
        c.clear_cache();
        let again = c
            .compile("no usar unwrap", ViolationSeverity::Error)
            .unwrap();
        assert_eq!(again.id, "no usar unwrap");
    }

    #[test]
    fn suggests_fix_for_unwrap_rules() {
        let rule = compile_regex("no usar unwrap");
        let fix = rule.suggested_fix.expect("fix expected");
        assert!(fix.contains("? operator") || fix.contains("match"));
    }

    #[test]
    fn suggests_fix_for_expect_rules() {
        let rule = compile_regex("no usar expect");
        let fix = rule.suggested_fix.expect("fix expected");
        assert!(fix.contains("error handling"));
    }

    #[test]
    fn omits_suggested_fix_for_unrelated_rules() {
        let rule = compile_regex("no usar println en .rs");
        assert!(rule.suggested_fix.is_none());
    }

    #[test]
    fn rule_matcher_round_trips_through_json() {
        for matcher in [
            RuleMatcher::MaxLines(3),
            RuleMatcher::MaxMethods(4),
            RuleMatcher::FunctionLineLimit { max: 50 },
            RuleMatcher::ClassMethodLimit { max: 10 },
            RuleMatcher::FileLineLimit { max: 500 },
        ] {
            let json = serde_json::to_string(&matcher).expect("serialize");
            let back: RuleMatcher = serde_json::from_str(&json).expect("deserialize");
            match (matcher, back) {
                (RuleMatcher::MaxLines(a), RuleMatcher::MaxLines(b)) => assert_eq!(a, b),
                (RuleMatcher::MaxMethods(a), RuleMatcher::MaxMethods(b)) => assert_eq!(a, b),
                (
                    RuleMatcher::FunctionLineLimit { max: a },
                    RuleMatcher::FunctionLineLimit { max: b },
                ) => assert_eq!(a, b),
                (
                    RuleMatcher::ClassMethodLimit { max: a },
                    RuleMatcher::ClassMethodLimit { max: b },
                ) => assert_eq!(a, b),
                (
                    RuleMatcher::FileLineLimit { max: a },
                    RuleMatcher::FileLineLimit { max: b },
                ) => assert_eq!(a, b),
                (a, b) => panic!("mismatched round trip: {:?} vs {:?}", a, b),
            }
        }
    }

    #[test]
    fn regex_pattern_returns_none_for_ast_variant() {
        let pattern = RulePattern::Ast {
            query: "(function_item) @func".to_string(),
            language: "rust".to_string(),
            constraint: None,
        };
        assert!(pattern.regex_pattern().is_none());
    }

    #[test]
    fn regex_pattern_returns_compiled_regex_for_regex_variant() {
        let pattern = RulePattern::Regex {
            pattern: r"\bfoo\b".to_string(),
            file_glob: None,
        };
        let re = pattern.regex_pattern().expect("regex must compile");
        assert!(re.is_match("foo"));
        assert!(!re.is_match("foobar"));
    }

    #[test]
    fn regex_pattern_returns_none_for_invalid_pattern() {
        let pattern = RulePattern::Regex {
            pattern: "[unclosed".to_string(),
            file_glob: None,
        };
        assert!(pattern.regex_pattern().is_none());
    }

    #[test]
    fn rule_pattern_ast_round_trips_through_json() {
        let original = RulePattern::Ast {
            query: "(function_item) @func".to_string(),
            language: "rust".to_string(),
            constraint: None,
        };
        let json = serde_json::to_string(&original).expect("serialize");
        let back: RulePattern = serde_json::from_str(&json).expect("deserialize");
        match back {
            RulePattern::Ast { query, language, .. } => {
                assert_eq!(query, "(function_item) @func");
                assert_eq!(language, "rust");
            }
            _ => panic!("expected Ast variant"),
        }
    }

    #[test]
    fn rule_pattern_regex_round_trips_through_json() {
        let original = RulePattern::Regex {
            pattern: r"\bfoo\b".to_string(),
            file_glob: Some("*.rs".to_string()),
        };
        let json = serde_json::to_string(&original).expect("serialize");
        let back: RulePattern = serde_json::from_str(&json).expect("deserialize");
        match back {
            RulePattern::Regex { pattern, file_glob } => {
                assert_eq!(pattern, r"\bfoo\b");
                assert_eq!(file_glob.as_deref(), Some("*.rs"));
            }
            _ => panic!("expected Regex variant"),
        }
    }

    #[test]
    fn rule_pattern_deserialization_rejects_unknown_kind() {
        let json = r#"{"kind":"banana","pattern":"foo"}"#;
        let result: std::result::Result<RulePattern, _> = serde_json::from_str(json);
        assert!(result.is_err());
    }

    #[test]
    fn compiled_rule_round_trips_through_json() {
        let rule = compile_regex("no usar unwrap en .rs");
        let json = serde_json::to_string(&rule).expect("serialize");
        let back: CompiledRule = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.id, rule.id);
        assert_eq!(back.severity, rule.severity);
        assert_eq!(back.file_glob, rule.file_glob);
    }

    #[test]
    fn rule_matcher_deserialization_requires_value_for_counters() {
        let json = r#"{"type":"max_lines"}"#;
        let result: std::result::Result<RuleMatcher, _> = serde_json::from_str(json);
        assert!(result.is_err());
    }

    #[test]
    fn rule_matcher_deserialization_requires_pattern_for_regex() {
        let json = r#"{"type":"regex"}"#;
        let result: std::result::Result<RuleMatcher, _> = serde_json::from_str(json);
        assert!(result.is_err());
    }

    #[test]
    fn rule_matcher_deserialization_rejects_unknown_type() {
        let json = r#"{"type":"unknown"}"#;
        let result: std::result::Result<RuleMatcher, _> = serde_json::from_str(json);
        assert!(result.is_err());
    }

    #[test]
    fn rule_matcher_deserialization_rejects_invalid_regex() {
        let json = r#"{"type":"regex","pattern":"[unclosed"}"#;
        let result: std::result::Result<RuleMatcher, _> = serde_json::from_str(json);
        assert!(result.is_err());
    }

    #[test]
    fn rule_matcher_deserialization_requires_value_for_function_limit() {
        let json = r#"{"type":"function_line_limit"}"#;
        let result: std::result::Result<RuleMatcher, _> = serde_json::from_str(json);
        assert!(result.is_err());
    }

    #[test]
    fn rule_compiler_default_is_empty_compiler() {
        let c = RuleCompiler::default();
        assert!(c.compile("no usar unwrap", ViolationSeverity::Error).is_ok());
    }

    #[test]
    fn custom_phrase_without_number_uses_default_max_lines() {
        let rule = compile_rule("funciones con muchas líneas");
        match rule.matcher {
            RuleMatcher::FunctionLineLimit { max } => assert_eq!(max, 30),
            other => panic!("expected FunctionLineLimit, got {:?}", other),
        }
    }

    #[test]
    fn methods_phrase_without_number_uses_default_max_methods() {
        let rule = compile_rule("métodos por clase");
        match rule.matcher {
            RuleMatcher::ClassMethodLimit { max } => assert_eq!(max, 10),
            other => panic!("expected ClassMethodLimit, got {:?}", other),
        }
    }

    #[test]
    fn py_extension_produces_py_glob() {
        let rule = compile_regex("no usar print en .py");
        assert_eq!(rule.file_glob.as_deref(), Some("**/*.py"));
    }

    #[test]
    fn generic_phrase_becomes_regex_matching_the_phrase() {
        let rule = compile_regex("TODO");
        match &rule.matcher {
            RuleMatcher::Regex(re) => {
                assert!(re.is_match("// TODO: fix"));
            }
            other => panic!("expected regex matcher, got {:?}", other),
        }
        assert!(rule.file_glob.is_none());
    }

    #[test]
    fn check_content_max_lines_counter_counts_total_lines() {
        let rule = CompiledRule {
            id: "counter".to_string(),
            description: "max lines".to_string(),
            severity: ViolationSeverity::Warning,
            file_glob: None,
            suggested_fix: None,
            matcher: RuleMatcher::MaxLines(3),
        };
        assert!(rule
            .check_content("any.rs", "a\nb\nc\n", &parser())
            .is_none());
        assert!(rule
            .check_content("any.rs", "a\nb\nc\nd\n", &parser())
            .is_some());
    }

    #[test]
    fn check_content_max_methods_counter_counts_total_methods() {
        let rule = CompiledRule {
            id: "counter".to_string(),
            description: "max methods".to_string(),
            severity: ViolationSeverity::Warning,
            file_glob: None,
            suggested_fix: None,
            matcher: RuleMatcher::MaxMethods(2),
        };
        assert!(rule
            .check_content("any.rs", "fn a() {}\nfn b() {}\n", &parser())
            .is_none());
        assert!(rule
            .check_content("any.rs", "fn a() {}\nfn b() {}\nfn c() {}\n", &parser())
            .is_some());
    }

    #[test]
    fn severity_is_preserved_for_every_variant() {
        for severity in [
            ViolationSeverity::Info,
            ViolationSeverity::Warning,
            ViolationSeverity::Error,
        ] {
            let rule = RuleCompiler::new()
                .compile("no usar unwrap", severity)
                .expect("compile");
            assert_eq!(rule.severity, severity);
        }
    }

    #[test]
    fn description_includes_file_lines_limit() {
        let rule = compile_rule("file under 500 lines");
        assert!(rule.description.contains("500"));
    }

    #[test]
    fn description_includes_method_limit() {
        let rule = compile_rule("classes with at most 10 methods");
        assert!(rule.description.contains("10"));
    }

    #[test]
    fn description_includes_file_glob_when_present() {
        let rule = compile_regex("no usar unwrap en .rs");
        assert!(rule.description.contains("*.rs") || rule.description.contains("**/*.rs"));
    }

    #[test]
    fn class_method_limit_detects_span_violation_across_multiple_classes() {
        let rule = compile_rule("classes with at most 2 methods");
        let content = r#"class Small:
    def a(self):
        pass
class Large:
    def a(self):
        pass
    def b(self):
        pass
    def c(self):
        pass
"#;

        // Temporary diagnostic dump. Remove after identifying the
        // mismatch between parser output and class membership.
        let (nodes, _edges) = parser()
            .parse(std::path::Path::new("test.py"), content)
            .expect("parse must succeed");
        eprintln!("=== PARSER OUTPUT ===");
        for n in &nodes {
            eprintln!(
                "type={:?} name={:?} lines={}..{}",
                n.entity_type, n.name, n.line_start, n.line_end
            );
        }
        eprintln!("=== END ===");

        let violation = rule
            .check_content("test.py", content, &parser())
            .expect("violation expected");
        eprintln!("=== VIOLATION MESSAGE ===");
        eprintln!("{}", violation.message);
        eprintln!("=== END ===");

        assert!(violation.message.contains("Large"));
        assert!(!violation.message.contains("Small"));
    }

    #[test]
    fn class_method_limit_ignores_functions_outside_class_bounds() {
        let rule = compile_rule("classes with at most 2 methods");
        let content = r#"class Small:
    def a(self):
        pass


def orphan():
    pass


def another():
    pass
"#;
        assert!(rule
            .check_content("test.py", content, &parser())
            .is_none());
    }

    #[test]
    fn function_line_limit_returns_none_on_parse_failure() {
        let rule = compile_rule("functions under 3 lines");
        // Binary-looking content for a .rs file makes the tree-sitter
        // parser fail or return an empty tree. Either way the rule
        // must fail open.
        let content = "\u{0}\u{1}\u{2}\u{3}";
        assert!(rule
            .check_content("broken.rs", content, &parser())
            .is_none());
    }

    #[test]
    fn py_phrase_produces_python_language_in_ast_pattern() {
        let c = RuleCompiler::new();
        let pattern = c
            .compile_ast_pattern("clases con max 10 methods en .py")
            .expect("compile");
        match pattern {
            RulePattern::Ast { language, .. } => assert_eq!(language, "python"),
            _ => panic!("expected Ast pattern"),
        }
    }

    #[test]
    fn rust_phrase_produces_rust_language_in_ast_pattern() {
        let c = RuleCompiler::new();
        let pattern = c
            .compile_ast_pattern("functions under 30 lines in rust")
            .expect("compile");
        match pattern {
            RulePattern::Ast { language, .. } => assert_eq!(language, "rust"),
            _ => panic!("expected Ast pattern"),
        }
    }

    #[test]
    fn description_for_file_line_limit_mentions_file() {
        let rule = compile_rule("file under 500 lines");
        assert!(rule.description.contains("archivo") || rule.description.contains("500"));
    }

    #[test]
    fn cache_survives_compilation_of_multiple_distinct_rules() {
        let c = RuleCompiler::new();
        let first = c
            .compile("no usar unwrap", ViolationSeverity::Error)
            .unwrap();
        let second = c
            .compile("functions under 30 lines", ViolationSeverity::Warning)
            .unwrap();
        let first_again = c
            .compile("no usar unwrap", ViolationSeverity::Error)
            .unwrap();
        assert_eq!(first.id, first_again.id);
        assert_eq!(first.severity, first_again.severity);
        assert_eq!(second.id, "functions under 30 lines");
        assert_eq!(second.severity, ViolationSeverity::Warning);
    }

    #[test]
    fn check_diff_skips_when_glob_does_not_match() {
        let rule = compile_regex("no usar unwrap en .rs");
        let diff = "--- a/x.py\n+++ b/x.py\n@@ -1,1 +1,1 @@\n-old\n+value.unwrap()\n";
        assert!(rule.check_diff("script.py", diff).is_none());
    }

    #[test]
    fn file_line_limit_passes_when_count_equals_limit() {
        let rule = CompiledRule {
            id: "cap".to_string(),
            description: "cap".to_string(),
            severity: ViolationSeverity::Warning,
            file_glob: None,
            suggested_fix: None,
            matcher: RuleMatcher::FileLineLimit { max: 3 },
        };
        assert!(rule
            .check_content("any.rs", "a\nb\nc\n", &parser())
            .is_none());
    }
}
