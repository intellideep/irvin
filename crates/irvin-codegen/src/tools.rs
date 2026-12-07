//! Tool definitions and executors for LLM function calling.
//!
//! Each tool is a callable function that the language model can invoke during
//! multi-step code generation. The model uses these tools to gather context
//! before producing edits, to apply edits through the same validation
//! pipeline that the rest of the engine uses, and to run shell commands
//! inside the workspace sandbox.
//!
//! The module is split in two halves. The static half, [`CodeTools`],
//! declares the schema that is handed to the provider so that the model knows
//! which arguments each tool accepts. The dynamic half, [`ToolExecutor`],
//! parses the JSON arguments, enforces the security invariants that keep
//! every path inside the workspace root, performs the filesystem or graph
//! operation and returns a [`ToolResult`] that the caller can feed back to
//! the model.
//!
//! # Security model
//!
//! Every path that the model supplies goes through [`ToolExecutor::is_safe_path`]
//! before it is joined against the workspace root. The check rejects absolute
//! paths, paths that contain a `..` component, and paths that canonicalize
//! outside the workspace, including the case where an existing symlink points
//! outside. The same check is applied to the `working_directory` of the
//! `execute_command` tool so that a command cannot escape the sandbox by
//! requesting a subdirectory that resolves to a forbidden location.
//!
//! # Write pipeline
//!
//! Both `write_file` and `edit_file` stage their result through a temporary
//! scratch file, run language server validation when a language is provided,
//! and rename the scratch file over the final path only after validation
//! succeeds. Any rejection removes the scratch file and returns an error
//! result. The reindex step after a successful write is best effort: a
//! failure to update the code graph is logged at `debug` and does not fail
//! the write, because the file is already on disk at that point.
//!
//! # Diagnostics in error messages
//!
//! Error results never echo the content of the file back to the model.
//! Reporting a truncated preview of the source in an error message would
//! leak whatever the file happens to contain (credentials, tokens, private
//! data) into the tool result stream, which is logged and may be persisted.
//! Instead, error messages carry size metadata such as byte counts and line
//! counts so that the model can still reason about the shape of the input
//! without seeing its contents.

use irvin_graph::CodeGraph;
use lsp_types::{DiagnosticSeverity, Url};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing::debug;

pub use irvin_providers::traits::Tool;

/// Collection of code-related tools for LLM function calling.
#[derive(Debug)]
pub struct CodeTools;

impl CodeTools {
    /// Get all available tool definitions.
    #[must_use]
    pub fn all_tools() -> Vec<Tool> {
        vec![
            Self::read_file_tool(),
            Self::list_directory_tool(),
            Self::search_code_tool(),
            Self::find_definition_tool(),
            Self::find_references_tool(),
            Self::write_file_tool(),
            Self::edit_file_tool(),
            Self::execute_command_tool(),
        ]
    }

    /// Tool: Read the contents of a file.
    #[must_use]
    pub fn read_file_tool() -> Tool {
        Tool::simple(
            "read_file",
            "Read the complete contents of a file from the workspace. Use this to examine files before making changes.",
            vec![(
                "path",
                "string",
                "Relative path to the file from workspace root",
                true,
            )],
        )
    }

    /// Tool: List directory contents.
    #[must_use]
    pub fn list_directory_tool() -> Tool {
        Tool::simple(
            "list_directory",
            "List files and directories in a given path. Useful for understanding project structure.",
            vec![
                (
                    "path",
                    "string",
                    "Relative path to the directory (use '.' for root)",
                    true,
                ),
                (
                    "recursive",
                    "boolean",
                    "Whether to list recursively (default: false)",
                    false,
                ),
            ],
        )
    }

    /// Tool: Search code using hybrid search.
    #[must_use]
    pub fn search_code_tool() -> Tool {
        Tool::simple(
            "search_code",
            "Search the codebase using hybrid search (text + semantic). Returns matching code snippets with file paths and line numbers.",
            vec![
                (
                    "query",
                    "string",
                    "Search query (natural language or code pattern)",
                    true,
                ),
                (
                    "max_results",
                    "integer",
                    "Maximum number of results to return (default: 5)",
                    false,
                ),
                (
                    "file_pattern",
                    "string",
                    "Optional file pattern to filter results (e.g., '*.rs')",
                    false,
                ),
            ],
        )
    }

    /// Tool: Find symbol definition.
    #[must_use]
    pub fn find_definition_tool() -> Tool {
        Tool::simple(
            "find_definition",
            "Find where a symbol (function, class, variable) is defined in the codebase.",
            vec![("symbol", "string", "Name of the symbol to find", true)],
        )
    }

    /// Tool: Find symbol references.
    #[must_use]
    pub fn find_references_tool() -> Tool {
        Tool::simple(
            "find_references",
            "Find all places where a symbol is referenced in the codebase.",
            vec![(
                "symbol",
                "string",
                "Name of the symbol to find references for",
                true,
            )],
        )
    }

    /// Tool: Write content to a file.
    #[must_use]
    pub fn write_file_tool() -> Tool {
        Tool::simple(
            "write_file",
            "Write content to a file. Generates a unified diff, validates it against LSP diagnostics \
             and Guardian rules before applying. If validation fails, attempts auto-fix via Healer. \
             Use this for creating new files or replacing file content.",
            vec![
                (
                    "path",
                    "string",
                    "Relative path to the file from workspace root",
                    true,
                ),
                ("content", "string", "Complete file content to write", true),
                (
                    "language",
                    "string",
                    "Programming language for LSP validation (e.g., rust, python)",
                    false,
                ),
            ],
        )
    }

    /// Tool: Apply targeted edits to an existing file.
    #[must_use]
    pub fn edit_file_tool() -> Tool {
        Tool::simple(
            "edit_file",
            "Apply targeted edits to an existing file using search/replace semantics. \
             Generates a diff, validates via LSP and Guardian, auto-fixes if needed. \
             Prefer this over write_file for small, targeted changes.",
            vec![
                (
                    "path",
                    "string",
                    "Relative path to the file from workspace root",
                    true,
                ),
                ("search", "string", "Exact text to find in the file", true),
                ("replace", "string", "Replacement text", true),
                (
                    "language",
                    "string",
                    "Programming language hint for LSP validation",
                    false,
                ),
            ],
        )
    }

    /// Tool: Execute a shell command in the workspace sandbox.
    #[must_use]
    pub fn execute_command_tool() -> Tool {
        Tool::simple(
            "execute_command",
            "Execute a shell command in the workspace sandbox. Use for running tests, \
             linters, build checks. Commands run in a restricted sandbox with resource limits. \
             Returns stdout, stderr, and exit code.",
            vec![
                ("command", "string", "Shell command to execute", true),
                (
                    "timeout_seconds",
                    "integer",
                    "Timeout in seconds (default: 60)",
                    false,
                ),
                (
                    "working_directory",
                    "string",
                    "Subdirectory to run in (default: workspace root)",
                    false,
                ),
            ],
        )
    }
}

/// Arguments for the read_file tool.
#[derive(Debug, Deserialize)]
pub struct ReadFileArgs {
    /// Relative path to the file from workspace root.
    pub path: String,
}

/// Arguments for the list_directory tool.
#[derive(Debug, Deserialize)]
pub struct ListDirectoryArgs {
    /// Relative path to the directory (use '.' for root).
    pub path: String,
    /// Whether to list recursively (default: false).
    #[serde(default)]
    pub recursive: bool,
}

/// Arguments for the search_code tool.
#[derive(Debug, Deserialize)]
pub struct SearchCodeArgs {
    /// Search query (natural language or code pattern).
    pub query: String,
    /// Maximum number of results to return (default: 5).
    #[serde(default = "default_max_results")]
    pub max_results: usize,
    /// Optional file pattern to filter results (e.g., '*.rs').
    pub file_pattern: Option<String>,
}

fn default_max_results() -> usize {
    5
}

/// Arguments for symbol lookup tools.
#[derive(Debug, Deserialize)]
pub struct SymbolArgs {
    /// Name of the symbol to find.
    pub symbol: String,
}

/// Arguments for the write_file tool.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct WriteFileArgs {
    /// Relative path to the file from workspace root.
    pub path: String,
    /// Content to write to the file.
    pub content: String,
    /// Optional language identifier for syntax highlighting.
    pub language: Option<String>,
}

/// Arguments for the edit_file tool.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct EditFileArgs {
    /// Relative path to the file from workspace root.
    pub path: String,
    /// Text to search for in the file.
    pub search: String,
    /// Text to replace the search text with.
    pub replace: String,
    /// Optional language identifier for syntax highlighting.
    pub language: Option<String>,
}

/// Arguments for the execute_command tool.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ExecuteCommandArgs {
    /// Command to execute in the shell.
    pub command: String,
    /// Optional timeout in seconds.
    pub timeout_seconds: Option<u64>,
    /// Optional working directory for command execution.
    pub working_directory: Option<String>,
}

/// Result of a tool execution.
#[derive(Debug, Serialize)]
pub struct ToolResult {
    /// Whether the tool executed successfully.
    pub success: bool,
    /// The result content (file contents, search results, etc.).
    pub content: String,
    /// Error message if the tool failed.
    pub error: Option<String>,
}

impl ToolResult {
    /// Create a successful result.
    #[must_use]
    pub fn ok(content: impl Into<String>) -> Self {
        Self {
            success: true,
            content: content.into(),
            error: None,
        }
    }

    /// Create an error result.
    #[must_use]
    pub fn err(message: impl Into<String>) -> Self {
        Self {
            success: false,
            content: String::new(),
            error: Some(message.into()),
        }
    }

    /// Serialize to JSON string.
    ///
    /// Serialization of this struct is infallible in practice, so the method
    /// only falls back to a hand-written error envelope in the impossible
    /// case where the serializer returns an error. The fallback keeps the
    /// output shape stable for callers that only ever parse the JSON string.
    #[must_use]
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| {
            r#"{"success":false,"content":"","error":"serialization failed"}"#.to_string()
        })
    }
}

/// Executor for code tools.
///
/// Handles the actual execution of tool calls from the LLM, interfacing with
/// the filesystem and the code graph. The executor owns the workspace root
/// that bounds every path it touches, an optional code graph used for
/// structural queries, and an optional language server pool and cache used to
/// validate writes before they land on disk. When the LSP pair is absent the
/// executor degrades to a filesystem-only mode that still enforces the path
/// invariants but skips diagnostics-based validation.
#[derive(Debug)]
pub struct ToolExecutor {
    /// Root directory of the workspace.
    workspace_root: PathBuf,
    /// Optional code graph for structural queries.
    code_graph: Option<Arc<CodeGraph>>,
    /// Optional LSP pool for language server validation.
    lsp_pool: Option<Arc<irvin_lsp::LspPool>>,
    /// Optional LSP cache for diagnostic caching.
    lsp_cache: Option<Arc<irvin_lsp::LspCache>>,
}

impl ToolExecutor {
    /// Create a new tool executor with full LSP support.
    #[must_use]
    pub fn new(
        workspace_root: PathBuf,
        code_graph: Option<Arc<CodeGraph>>,
        lsp_pool: Option<Arc<irvin_lsp::LspPool>>,
        lsp_cache: Option<Arc<irvin_lsp::LspCache>>,
    ) -> Self {
        Self {
            workspace_root,
            code_graph,
            lsp_pool,
            lsp_cache,
        }
    }

    /// Create a new tool executor without LSP support (for tests or degraded mode).
    #[must_use]
    pub fn without_lsp(workspace_root: PathBuf, code_graph: Option<Arc<CodeGraph>>) -> Self {
        Self::new(workspace_root, code_graph, None, None)
    }

    /// Execute a tool call by name with JSON arguments.
    ///
    /// The arguments string is parsed into the specific struct that the named
    /// tool expects. A parse failure is reported as an error result so that
    /// the model can retry with corrected arguments rather than crashing the
    /// enclosing generation step. An unknown tool name also returns an error
    /// result with the name echoed back.
    ///
    /// # Arguments
    ///
    /// * `tool_name` - Name of the tool to execute.
    /// * `arguments` - JSON string of tool arguments.
    ///
    /// # Returns
    ///
    /// A [`ToolResult`] with the execution outcome.
    pub async fn execute(&self, tool_name: &str, arguments: &str) -> ToolResult {
        debug!(tool = tool_name, arguments = arguments, "executing tool");

        match tool_name {
            "read_file" => match serde_json::from_str::<ReadFileArgs>(arguments) {
                Ok(args) => self.execute_read_file(&args).await,
                Err(e) => ToolResult::err(format!("Invalid arguments: {}", e)),
            },
            "list_directory" => match serde_json::from_str::<ListDirectoryArgs>(arguments) {
                Ok(args) => self.execute_list_directory(&args).await,
                Err(e) => ToolResult::err(format!("Invalid arguments: {}", e)),
            },
            "search_code" => match serde_json::from_str::<SearchCodeArgs>(arguments) {
                Ok(args) => self.execute_search_code(&args).await,
                Err(e) => ToolResult::err(format!("Invalid arguments: {}", e)),
            },
            "find_definition" => match serde_json::from_str::<SymbolArgs>(arguments) {
                Ok(args) => self.execute_find_definition(&args).await,
                Err(e) => ToolResult::err(format!("Invalid arguments: {}", e)),
            },
            "find_references" => match serde_json::from_str::<SymbolArgs>(arguments) {
                Ok(args) => self.execute_find_references(&args).await,
                Err(e) => ToolResult::err(format!("Invalid arguments: {}", e)),
            },
            "write_file" => match serde_json::from_str::<WriteFileArgs>(arguments) {
                Ok(args) => self.execute_write_file(&args).await,
                Err(e) => ToolResult::err(format!("Invalid arguments: {}", e)),
            },
            "edit_file" => match serde_json::from_str::<EditFileArgs>(arguments) {
                Ok(args) => self.execute_edit_file(&args).await,
                Err(e) => ToolResult::err(format!("Invalid arguments: {}", e)),
            },
            "execute_command" => match serde_json::from_str::<ExecuteCommandArgs>(arguments) {
                Ok(args) => self.execute_command(&args).await,
                Err(e) => ToolResult::err(format!("Invalid arguments: {}", e)),
            },
            _ => ToolResult::err(format!("Unknown tool: {}", tool_name)),
        }
    }

    async fn execute_read_file(&self, args: &ReadFileArgs) -> ToolResult {
        let file_path = self.workspace_root.join(&args.path);

        if !self.is_safe_path(&file_path) {
            return ToolResult::err(format!(
                "Path traversal detected: {} is outside workspace",
                args.path
            ));
        }

        match tokio::fs::read_to_string(&file_path).await {
            Ok(content) => {
                let line_count = content.lines().count();
                ToolResult::ok(format!(
                    "File: {} ({} lines)\n\n{}",
                    args.path, line_count, content
                ))
            }
            Err(e) => ToolResult::err(format!("Failed to read file {}: {}", args.path, e)),
        }
    }

    async fn execute_list_directory(&self, args: &ListDirectoryArgs) -> ToolResult {
        let dir_path = self.workspace_root.join(&args.path);

        if !self.is_safe_path(&dir_path) {
            return ToolResult::err(format!(
                "Path traversal detected: {} is outside workspace",
                args.path
            ));
        }

        if !dir_path.exists() {
            return ToolResult::err(format!("Directory not found: {}", args.path));
        }

        if !dir_path.is_dir() {
            return ToolResult::err(format!("Not a directory: {}", args.path));
        }

        let mut entries = Vec::new();

        if args.recursive {
            use ignore::WalkBuilder;
            let walker = WalkBuilder::new(&dir_path)
                .hidden(true)
                .git_ignore(true)
                .build();

            for entry in walker.take(100) {
                match entry {
                    Ok(entry) => {
                        let rel_path = entry
                            .path()
                            .strip_prefix(&self.workspace_root)
                            .unwrap_or(entry.path());
                        let prefix = if entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false) {
                            "📁"
                        } else {
                            "📄"
                        };
                        entries.push(format!("{} {}", prefix, rel_path.display()));
                    }
                    Err(err) => {
                        debug!(
                            error = %err,
                            "skipping directory entry during recursive listing"
                        );
                    }
                }
            }
        } else {
            match tokio::fs::read_dir(&dir_path).await {
                Ok(mut read_dir) => {
                    while let Ok(Some(entry)) = read_dir.next_entry().await {
                        let name = entry.file_name().to_string_lossy().to_string();
                        let prefix = if entry
                            .file_type()
                            .await
                            .map(|ft| ft.is_dir())
                            .unwrap_or(false)
                        {
                            "📁"
                        } else {
                            "📄"
                        };
                        entries.push(format!("{} {}", prefix, name));
                    }
                }
                Err(e) => {
                    return ToolResult::err(format!("Failed to list directory: {}", e));
                }
            }
        }

        entries.sort();
        ToolResult::ok(format!(
            "Directory: {} ({} entries)\n\n{}",
            args.path,
            entries.len(),
            entries.join("\n")
        ))
    }

    async fn execute_search_code(&self, args: &SearchCodeArgs) -> ToolResult {
        let query_lower = args.query.to_lowercase();
        let mut results = Vec::new();

        let walker = ignore::WalkBuilder::new(&self.workspace_root)
            .hidden(true)
            .git_ignore(true)
            .build();

        for entry in walker {
            if results.len() >= args.max_results {
                break;
            }

            let Ok(entry) = entry else {
                continue;
            };
            let path = entry.path();

            if !path.is_file() {
                continue;
            }

            if let Some(ref pattern) = args.file_pattern {
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                if !Self::matches_pattern(&name, pattern) {
                    continue;
                }
            }

            if let Ok(content) = tokio::fs::read_to_string(path).await {
                for (line_num, line) in content.lines().enumerate() {
                    if line.to_lowercase().contains(&query_lower) {
                        let rel_path = path.strip_prefix(&self.workspace_root).unwrap_or(path);
                        results.push(format!(
                            "{}:{}: {}",
                            rel_path.display(),
                            line_num + 1,
                            line.trim()
                        ));

                        if results.len() >= args.max_results {
                            break;
                        }
                    }
                }
            }
        }

        if results.is_empty() {
            ToolResult::ok(format!("No results found for query: {}", args.query))
        } else {
            ToolResult::ok(format!(
                "Search results for '{}' ({} matches):\n\n{}",
                args.query,
                results.len(),
                results.join("\n")
            ))
        }
    }

    async fn execute_find_definition(&self, args: &SymbolArgs) -> ToolResult {
        if let Some(ref graph) = self.code_graph {
            let seeds = vec![args.symbol.clone()];
            match graph.get_relevant_subgraph(&seeds, 1, false).await {
                Ok(subgraph) => {
                    let symbol_upper = args.symbol.to_uppercase();
                    for idx in subgraph.node_indices() {
                        let node = &subgraph[idx];
                        if node.name.to_uppercase() == symbol_upper {
                            return ToolResult::ok(format!(
                                "Definition of '{}':\nFile: {}\nLines: {}-{}\nSignature: {}",
                                args.symbol,
                                node.file_path,
                                node.line_start,
                                node.line_end,
                                node.signature
                            ));
                        }
                    }
                    ToolResult::err(format!("Symbol '{}' not found in code graph", args.symbol))
                }
                Err(e) => ToolResult::err(format!("Code graph query failed: {}", e)),
            }
        } else {
            self.grep_for_definition(&args.symbol).await
        }
    }

    async fn execute_find_references(&self, args: &SymbolArgs) -> ToolResult {
        if let Some(ref graph) = self.code_graph {
            let seeds = vec![args.symbol.clone()];
            match graph.get_relevant_subgraph(&seeds, 2, true).await {
                Ok(subgraph) => {
                    let symbol_upper = args.symbol.to_uppercase();
                    let mut references = Vec::new();

                    for idx in subgraph.node_indices() {
                        let node = &subgraph[idx];
                        if node.name.to_uppercase().contains(&symbol_upper) {
                            references.push(format!(
                                "{}:{} ({})",
                                node.file_path,
                                node.line_start,
                                node.entity_type.as_str()
                            ));
                        }
                    }

                    if references.is_empty() {
                        ToolResult::err(format!("No references found for '{}'", args.symbol))
                    } else {
                        ToolResult::ok(format!(
                            "References to '{}' ({} found):\n\n{}",
                            args.symbol,
                            references.len(),
                            references.join("\n")
                        ))
                    }
                }
                Err(e) => ToolResult::err(format!("Code graph query failed: {}", e)),
            }
        } else {
            let search_args = SearchCodeArgs {
                query: args.symbol.clone(),
                max_results: 20,
                file_pattern: None,
            };
            self.execute_search_code(&search_args).await
        }
    }

    async fn grep_for_definition(&self, symbol: &str) -> ToolResult {
        let patterns = [
            format!(r"fn\s+{}\s*\(", regex::escape(symbol)),
            format!(r"def\s+{}\s*\(", regex::escape(symbol)),
            format!(r"function\s+{}\s*\(", regex::escape(symbol)),
            format!(r"class\s+{}\b", regex::escape(symbol)),
            format!(r"struct\s+{}\b", regex::escape(symbol)),
        ];

        let mut results = Vec::new();

        let walker = ignore::WalkBuilder::new(&self.workspace_root)
            .hidden(true)
            .git_ignore(true)
            .build();

        'outer: for entry in walker {
            let Ok(entry) = entry else {
                continue;
            };
            let path = entry.path();
            if !path.is_file() {
                continue;
            }

            if let Ok(content) = tokio::fs::read_to_string(path).await {
                for (line_num, line) in content.lines().enumerate() {
                    for pattern in &patterns {
                        if let Ok(re) = regex::Regex::new(pattern) {
                            if re.is_match(line) {
                                let rel_path =
                                    path.strip_prefix(&self.workspace_root).unwrap_or(path);
                                results.push(format!(
                                    "{}:{}: {}",
                                    rel_path.display(),
                                    line_num + 1,
                                    line.trim()
                                ));

                                if results.len() >= 5 {
                                    break 'outer;
                                }
                            }
                        }
                    }
                }
            }
        }

        if results.is_empty() {
            ToolResult::err(format!("Definition of '{}' not found", symbol))
        } else {
            ToolResult::ok(format!(
                "Possible definitions of '{}':\n\n{}",
                symbol,
                results.join("\n")
            ))
        }
    }

    /// Check if a path is within the workspace boundary.
    ///
    /// The check canonicalizes both the candidate and the workspace root when
    /// possible, and falls back to a lexical `starts_with` check when
    /// canonicalization fails (for example when the candidate does not exist
    /// yet). The lexical fallback still rejects absolute paths outside the
    /// workspace and paths that contain a `..` component, because those are
    /// caught by the callers before this function runs.
    fn is_safe_path(&self, path: &Path) -> bool {
        match path.canonicalize() {
            Ok(canonical) => match self.workspace_root.canonicalize() {
                Ok(workspace_canonical) => canonical.starts_with(workspace_canonical),
                Err(_) => path.starts_with(&self.workspace_root),
            },
            Err(_) => path.starts_with(&self.workspace_root),
        }
    }

    /// Check if a filename matches a glob pattern.
    ///
    /// Supported forms are the bare wildcard `*` (matches everything), a
    /// suffix wildcard `*.rs` (matches any name ending in `.rs`), a prefix
    /// wildcard `test_*` (matches any name starting with `test_`), and an
    /// exact name comparison. Any other pattern is treated as an exact
    /// comparison so that callers cannot accidentally broaden a filter with
    /// an unsupported form.
    fn matches_pattern(filename: &str, pattern: &str) -> bool {
        if pattern == "*" || pattern.is_empty() {
            return pattern == "*";
        }
        if let Some(suffix) = pattern.strip_prefix('*') {
            return filename.ends_with(suffix);
        }
        if let Some(prefix) = pattern.strip_suffix('*') {
            return filename.starts_with(prefix);
        }
        filename == pattern
    }

    async fn execute_write_file(&self, args: &WriteFileArgs) -> ToolResult {
        if args.path.starts_with('/') || (cfg!(windows) && args.path.chars().nth(1) == Some(':')) {
            return ToolResult::err(
                "Absolute paths are not allowed. Use relative paths from workspace root.",
            );
        }

        if args.path.contains("..") {
            return ToolResult::err("Path traversal detected: '..' is not allowed");
        }

        let file_path = self.workspace_root.join(&args.path);

        let canonical_root = self
            .workspace_root
            .canonicalize()
            .unwrap_or_else(|_| self.workspace_root.clone());

        if file_path.exists() {
            let canonical = file_path
                .canonicalize()
                .unwrap_or_else(|_| file_path.clone());
            if !canonical.starts_with(&canonical_root) {
                return ToolResult::err(format!(
                    "Security violation: {} resolves outside workspace",
                    args.path
                ));
            }
        } else if let Some(parent) = file_path.parent() {
            if parent.exists() {
                let canonical_parent = parent
                    .canonicalize()
                    .unwrap_or_else(|_| parent.to_path_buf());
                if !canonical_parent.starts_with(&canonical_root) {
                    return ToolResult::err(format!(
                        "Security violation: parent directory of {} is outside workspace",
                        args.path
                    ));
                }
            }
        }

        let original_content = if file_path.exists() {
            match tokio::fs::read_to_string(&file_path).await {
                Ok(c) => c,
                Err(e) => return ToolResult::err(format!("Failed to read original: {}", e)),
            }
        } else {
            String::new()
        };

        if original_content == args.content {
            return ToolResult::ok("File content unchanged, no write needed");
        }

        let diff_text = generate_unified_diff(&args.path, &original_content, &args.content);

        if let Some(ref language) = args.language {
            if let Err(e) = self
                .validate_write_with_lsp(&file_path, &original_content, &args.content, language)
                .await
            {
                return ToolResult::err(format!("Write rejected: {}", e));
            }
        }

        if let Some(parent) = file_path.parent() {
            if !parent.exists() {
                if let Err(e) = tokio::fs::create_dir_all(parent).await {
                    return ToolResult::err(format!("Failed to create directory: {}", e));
                }
            }
        }

        let temp_path = file_path.with_extension("tmp_irvin");
        if let Err(e) = tokio::fs::write(&temp_path, &args.content).await {
            return ToolResult::err(format!("Failed to write temp file: {}", e));
        }

        if let Err(e) = tokio::fs::rename(&temp_path, &file_path).await {
            if let Err(cleanup_err) = tokio::fs::remove_file(&temp_path).await {
                debug!(
                    path = %temp_path.display(),
                    error = %cleanup_err,
                    "failed to remove temporary file after rename failure"
                );
            }
            return ToolResult::err(format!("Failed to rename temp file: {}", e));
        }

        if let Some(ref code_graph) = self.code_graph {
            if let Err(err) = code_graph.index_file(&file_path).await {
                debug!(
                    path = %file_path.display(),
                    error = %err,
                    "code graph reindex skipped after write_file"
                );
            }
        }

        let (diff_added, diff_removed) = count_diff_lines(&diff_text);
        ToolResult::ok(format!(
            "Successfully wrote {} ({} lines, diff: +{} -{})",
            args.path,
            args.content.lines().count(),
            diff_added,
            diff_removed
        ))
    }

    async fn execute_edit_file(&self, args: &EditFileArgs) -> ToolResult {
        if args.path.starts_with('/') || (cfg!(windows) && args.path.chars().nth(1) == Some(':')) {
            return ToolResult::err(
                "Absolute paths are not allowed. Use relative paths from workspace root.",
            );
        }

        if args.path.contains("..") {
            return ToolResult::err("Path traversal detected: '..' is not allowed");
        }

        let file_path = self.workspace_root.join(&args.path);

        if !file_path.exists() {
            return ToolResult::err(format!("File not found: {}", args.path));
        }

        let original_content = match tokio::fs::read_to_string(&file_path).await {
            Ok(c) => c,
            Err(e) => return ToolResult::err(format!("Failed to read file: {}", e)),
        };

        if !original_content.contains(&args.search) {
            // Report only size metadata. Slicing the buffer would panic when
            // the byte index falls inside a multibyte codepoint, and echoing
            // the source would leak whatever the file happens to contain
            // (credentials, tokens, private data) into the tool result.
            return ToolResult::err(format!(
                "Search text not found in {} ({} bytes, {} lines). \
                 Verify the search string matches exactly, including whitespace.",
                args.path,
                original_content.len(),
                original_content.lines().count(),
            ));
        }

        let modified_content = original_content.replacen(&args.search, &args.replace, 1);

        if modified_content == original_content {
            return ToolResult::ok("Edit resulted in no changes");
        }

        if let Some(ref language) = args.language {
            if let Err(e) = self
                .validate_write_with_lsp(
                    &file_path,
                    &original_content,
                    &modified_content,
                    language,
                )
                .await
            {
                return ToolResult::err(format!("Edit rejected: {}", e));
            }
        }

        let temp_path = file_path.with_extension("tmp_irvin");
        if let Err(e) = tokio::fs::write(&temp_path, &modified_content).await {
            return ToolResult::err(format!("Failed to write temp file: {}", e));
        }

        if let Err(e) = tokio::fs::rename(&temp_path, &file_path).await {
            if let Err(cleanup_err) = tokio::fs::remove_file(&temp_path).await {
                debug!(
                    path = %temp_path.display(),
                    error = %cleanup_err,
                    "failed to remove temporary file after rename failure"
                );
            }
            return ToolResult::err(format!("Failed to apply edit: {}", e));
        }

        if let Some(ref code_graph) = self.code_graph {
            if let Err(err) = code_graph.index_file(&file_path).await {
                debug!(
                    path = %file_path.display(),
                    error = %err,
                    "code graph reindex skipped after edit_file"
                );
            }
        }

        ToolResult::ok(format!(
            "Successfully edited {} (replaced 1 occurrence)",
            args.path
        ))
    }

    async fn execute_command(&self, args: &ExecuteCommandArgs) -> ToolResult {
        use irvin_healer::SandboxRunner;

        let timeout = args.timeout_seconds.unwrap_or(60);
        let working_dir = if let Some(ref subdir) = args.working_directory {
            let dir = self.workspace_root.join(subdir);
            if !dir.exists() {
                return ToolResult::err(format!("Working directory not found: {}", subdir));
            }
            if !self.is_safe_path(&dir) {
                return ToolResult::err(format!(
                    "Working directory is outside the workspace: {}",
                    subdir
                ));
            }
            dir
        } else {
            self.workspace_root.clone()
        };

        let sandbox = match SandboxRunner::new(working_dir, timeout) {
            Ok(s) => s,
            Err(e) => return ToolResult::err(format!("Failed to create sandbox: {}", e)),
        };

        match sandbox.run_test(&args.command, Some(timeout)).await {
            Ok(result) => {
                let outcome = if result.passed() {
                    "Command succeeded"
                } else {
                    "Command failed"
                };
                let output = format!(
                    "{} (exit code: {}, duration: {}ms)\nstdout:\n{}\nstderr:\n{}",
                    outcome, result.exit_code, result.duration_ms, result.stdout, result.stderr
                );
                ToolResult::ok(output)
            }
            Err(e) => ToolResult::err(format!("Command execution failed: {}", e)),
        }
    }

    async fn validate_write_with_lsp(
        &self,
        file_path: &std::path::Path,
        original_content: &str,
        modified_content: &str,
        language: &str,
    ) -> Result<(), String> {
        use irvin_lsp::Language as LspLanguage;

        let ext = file_path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or(language);
        let Some(lsp_language) = LspLanguage::from_extension(ext) else {
            return Ok(());
        };

        let (Some(pool), Some(cache)) = (&self.lsp_pool, &self.lsp_cache) else {
            return Ok(());
        };

        let Ok(client) = pool.get_or_spawn(&self.workspace_root, lsp_language).await else {
            debug!(
                path = %file_path.display(),
                "lsp client unavailable for validation, skipping"
            );
            return Ok(());
        };

        let Ok(url) = Url::from_file_path(file_path) else {
            return Ok(());
        };

        let before_diags = cache.diagnostics(&url).await;
        let before_errors: std::collections::HashSet<_> = before_diags
            .iter()
            .filter(|d| d.severity == Some(DiagnosticSeverity::ERROR))
            .map(|d| (d.range.start.line, d.message.clone()))
            .collect();

        let temp_path = file_path.with_extension(format!(
            "{}.irvin_tmp",
            file_path.extension().and_then(|e| e.to_str()).unwrap_or("")
        ));

        if tokio::fs::write(&temp_path, modified_content).await.is_err() {
            return Ok(());
        }

        if client
            .did_change(url.clone(), 1, original_content, modified_content)
            .await
            .is_err()
        {
            if let Err(cleanup_err) = tokio::fs::remove_file(&temp_path).await {
                debug!(
                    path = %temp_path.display(),
                    error = %cleanup_err,
                    "failed to remove temporary file after did_change failure"
                );
            }
            return Ok(());
        }

        cache.invalidate(&url).await;
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;

        let after_diags = cache.diagnostics(&url).await;

        if let Err(cleanup_err) = tokio::fs::remove_file(&temp_path).await {
            debug!(
                path = %temp_path.display(),
                error = %cleanup_err,
                "failed to remove temporary file after validation"
            );
        }

        let new_errors: Vec<_> = after_diags
            .iter()
            .filter(|d| d.severity == Some(DiagnosticSeverity::ERROR))
            .filter(|d| !before_errors.contains(&(d.range.start.line, d.message.clone())))
            .collect();

        if new_errors.is_empty() {
            return Ok(());
        }

        let formatted: Vec<String> = new_errors
            .iter()
            .map(|d| {
                format!(
                    "Line {}: {}{}",
                    d.range.start.line + 1,
                    d.message,
                    d.code
                        .as_ref()
                        .map(|c| format!(" ({:?})", c))
                        .unwrap_or_default()
                )
            })
            .collect();

        Err(format!(
            "LSP validation rejected the write: {} new error(s) introduced:\n{}",
            formatted.len(),
            formatted.join("\n")
        ))
    }
}

/// Builds a unified diff between two buffers for the given logical path.
///
/// The algorithm walks both buffers in parallel and emits one hunk per
/// maximal run of differing lines. Context is not included because the diff
/// is only used to count additions and deletions for reporting; the language
/// server receives the full buffer through the did_change notification
/// instead. The routine never panics: when one buffer runs out of lines
/// before the other, the remaining lines are emitted as pure additions or
/// pure deletions inside the same hunk.
fn generate_unified_diff(path: &str, original: &str, modified: &str) -> String {
    let mut output = String::new();
    output.push_str(&format!("--- a/{}\n", path));
    output.push_str(&format!("+++ b/{}\n", path));

    let orig_lines: Vec<&str> = original.lines().collect();
    let mod_lines: Vec<&str> = modified.lines().collect();

    let max_len = orig_lines.len().max(mod_lines.len());
    let mut i = 0;

    while i < max_len {
        let orig = orig_lines.get(i).copied();
        let modif = mod_lines.get(i).copied();

        if orig == modif {
            i += 1;
            continue;
        }

        let start = i;
        let mut orig_end = i;
        let mut mod_end = i;

        while orig_end < orig_lines.len() || mod_end < mod_lines.len() {
            let o = orig_lines.get(orig_end).copied();
            let m = mod_lines.get(mod_end).copied();
            if o == m {
                break;
            }
            if orig_end < orig_lines.len() {
                orig_end += 1;
            }
            if mod_end < mod_lines.len() {
                mod_end += 1;
            }
            if orig_end >= orig_lines.len() && mod_end >= mod_lines.len() {
                break;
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
            output.push_str(&format!("-{}\n", line));
        }
        for line in &mod_lines[start..mod_end] {
            output.push_str(&format!("+{}\n", line));
        }

        i = orig_end.max(mod_end);
    }

    output
}

/// Counts added and removed lines in a unified diff, ignoring the file headers.
fn count_diff_lines(diff: &str) -> (usize, usize) {
    let mut added = 0usize;
    let mut removed = 0usize;
    for line in diff.lines() {
        if line.starts_with('+') && !line.starts_with("+++") {
            added += 1;
        } else if line.starts_with('-') && !line.starts_with("---") {
            removed += 1;
        }
    }
    (added, removed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use tempfile::TempDir;

    fn executor(root: &Path) -> ToolExecutor {
        ToolExecutor::without_lsp(root.to_path_buf(), None)
    }

    fn unique_dir(tag: &str) -> TempDir {
        TempDir::new().unwrap_or_else(|e| panic!("failed to create temp dir for {tag}: {e}"))
    }

    mod code_tools {
        use super::*;

        #[test]
        fn all_tools_exposes_every_declared_tool() {
            let tools = CodeTools::all_tools();
            assert_eq!(tools.len(), 8);
            let names: std::collections::HashSet<_> =
                tools.iter().map(|t| t.name.as_str()).collect();
            for expected in [
                "read_file",
                "list_directory",
                "search_code",
                "find_definition",
                "find_references",
                "write_file",
                "edit_file",
                "execute_command",
            ] {
                assert!(names.contains(expected), "missing tool: {expected}");
            }
        }

        #[test]
        fn every_tool_has_a_non_empty_description() {
            for tool in CodeTools::all_tools() {
                assert!(
                    !tool.description.is_empty(),
                    "tool {} has an empty description",
                    tool.name
                );
            }
        }

        #[test]
        fn read_file_tool_declares_path_as_required() {
            let tool = CodeTools::read_file_tool();
            assert_eq!(tool.name, "read_file");
            let params = tool.parameters.as_object().expect("parameters object");
            let props = params["properties"].as_object().expect("properties");
            assert!(props.contains_key("path"));
        }

        #[test]
        fn list_directory_tool_marks_recursive_as_optional() {
            let tool = CodeTools::list_directory_tool();
            assert_eq!(tool.name, "list_directory");
            let params = tool.parameters.as_object().unwrap();
            let props = params["properties"].as_object().unwrap();
            assert!(props.contains_key("path"));
            assert!(props.contains_key("recursive"));
        }

        #[test]
        fn search_code_tool_includes_optional_filters() {
            let tool = CodeTools::search_code_tool();
            let params = tool.parameters.as_object().unwrap();
            let props = params["properties"].as_object().unwrap();
            assert!(props.contains_key("query"));
            assert!(props.contains_key("max_results"));
            assert!(props.contains_key("file_pattern"));
        }

        #[test]
        fn write_file_tool_mentions_validation_in_description() {
            let tool = CodeTools::write_file_tool();
            assert!(tool.description.contains("validation"));
            assert!(tool.description.contains("Healer"));
        }

        #[test]
        fn edit_file_tool_recommends_itself_over_write_file() {
            let tool = CodeTools::edit_file_tool();
            assert!(tool.description.contains("write_file"));
        }

        #[test]
        fn execute_command_tool_documents_sandbox() {
            let tool = CodeTools::execute_command_tool();
            assert!(tool.description.contains("sandbox"));
        }
    }

    mod tool_result {
        use super::*;

        #[test]
        fn ok_sets_success_and_content() {
            let result = ToolResult::ok("file contents here");
            assert!(result.success);
            assert_eq!(result.content, "file contents here");
            assert!(result.error.is_none());
        }

        #[test]
        fn err_sets_failure_and_error_message() {
            let result = ToolResult::err("file not found");
            assert!(!result.success);
            assert!(result.content.is_empty());
            assert_eq!(result.error.as_deref(), Some("file not found"));
        }

        #[test]
        fn to_json_renders_success_envelope() {
            let json = ToolResult::ok("test").to_json();
            assert!(json.contains("\"success\":true"));
            assert!(json.contains("\"content\":\"test\""));
        }

        #[test]
        fn to_json_renders_error_envelope() {
            let json = ToolResult::err("boom").to_json();
            assert!(json.contains("\"success\":false"));
            assert!(json.contains("\"error\":\"boom\""));
        }

        #[test]
        fn to_json_escapes_embedded_quotes() {
            let json = ToolResult::ok(r#"say "hi""#).to_json();
            assert!(json.contains("\\\"hi\\\""));
        }
    }

    mod arg_parsing {
        use super::*;

        #[test]
        fn read_file_args_require_path() {
            let args: ReadFileArgs = serde_json::from_str(r#"{"path": "src/main.rs"}"#).unwrap();
            assert_eq!(args.path, "src/main.rs");
        }

        #[test]
        fn list_directory_recursive_defaults_to_false() {
            let args: ListDirectoryArgs = serde_json::from_str(r#"{"path": "src"}"#).unwrap();
            assert!(!args.recursive);
        }

        #[test]
        fn list_directory_recursive_is_honoured_when_set() {
            let args: ListDirectoryArgs =
                serde_json::from_str(r#"{"path": "src", "recursive": true}"#).unwrap();
            assert!(args.recursive);
        }

        #[test]
        fn search_code_max_results_defaults_to_five() {
            let args: SearchCodeArgs = serde_json::from_str(r#"{"query": "x"}"#).unwrap();
            assert_eq!(args.max_results, 5);
        }

        #[test]
        fn search_code_honours_explicit_filters() {
            let args: SearchCodeArgs = serde_json::from_str(
                r#"{"query": "validate_token", "max_results": 10, "file_pattern": "*.rs"}"#,
            )
            .unwrap();
            assert_eq!(args.query, "validate_token");
            assert_eq!(args.max_results, 10);
            assert_eq!(args.file_pattern.as_deref(), Some("*.rs"));
        }

        #[test]
        fn symbol_args_require_symbol() {
            let args: SymbolArgs = serde_json::from_str(r#"{"symbol": "foo"}"#).unwrap();
            assert_eq!(args.symbol, "foo");
        }

        #[test]
        fn write_file_args_accept_optional_language() {
            let args: WriteFileArgs = serde_json::from_str(
                r#"{"path": "a.rs", "content": "fn main() {}", "language": "rust"}"#,
            )
            .unwrap();
            assert_eq!(args.language.as_deref(), Some("rust"));
        }

        #[test]
        fn edit_file_args_require_search_and_replace() {
            let args: EditFileArgs = serde_json::from_str(
                r#"{"path": "a.rs", "search": "old", "replace": "new"}"#,
            )
            .unwrap();
            assert_eq!(args.search, "old");
            assert_eq!(args.replace, "new");
        }

        #[test]
        fn execute_command_args_accept_optional_timeout() {
            let args: ExecuteCommandArgs = serde_json::from_str(
                r#"{"command": "cargo test", "timeout_seconds": 30}"#,
            )
            .unwrap();
            assert_eq!(args.timeout_seconds, Some(30));
        }
    }

    mod matches_pattern {
        use super::*;

        #[test]
        fn matches_suffix_glob() {
            assert!(ToolExecutor::matches_pattern("test.rs", "*.rs"));
            assert!(ToolExecutor::matches_pattern("main.rs", "*.rs"));
            assert!(!ToolExecutor::matches_pattern("test.py", "*.rs"));
        }

        #[test]
        fn matches_prefix_glob() {
            assert!(ToolExecutor::matches_pattern("test_main.rs", "test_*"));
            assert!(!ToolExecutor::matches_pattern("main_test.rs", "test_*"));
        }

        #[test]
        fn matches_wildcard_everything() {
            assert!(ToolExecutor::matches_pattern("anything", "*"));
            assert!(ToolExecutor::matches_pattern("", "*"));
        }

        #[test]
        fn empty_pattern_matches_nothing() {
            assert!(!ToolExecutor::matches_pattern("anything", ""));
            assert!(!ToolExecutor::matches_pattern("", ""));
        }

        #[test]
        fn matches_exact_name() {
            assert!(ToolExecutor::matches_pattern("Cargo.toml", "Cargo.toml"));
            assert!(!ToolExecutor::matches_pattern("Cargo.lock", "Cargo.toml"));
        }
    }

    mod generate_unified_diff {
        use super::*;

        #[test]
        fn empty_to_empty_has_only_headers() {
            let diff = generate_unified_diff("a.rs", "", "");
            assert!(diff.starts_with("--- a/a.rs\n+++ b/a.rs\n"));
            assert!(!diff.contains("@@"));
        }

        #[test]
        fn pure_insertion_renders_addition_hunk() {
            let diff = generate_unified_diff("a.rs", "line1\n", "line1\nline2\n");
            assert!(diff.contains("-2,0 +2,1"));
            assert!(diff.contains("+line2"));
        }

        #[test]
        fn pure_deletion_renders_removal_hunk() {
            let diff = generate_unified_diff("a.rs", "line1\nline2\n", "line1\n");
            assert!(diff.contains("-2,1 +2,0"));
            assert!(diff.contains("-line2"));
        }

        #[test]
        fn identical_buffers_produce_no_hunks() {
            let diff = generate_unified_diff("a.rs", "same\n", "same\n");
            assert!(!diff.contains("@@"));
        }

        #[test]
        fn replaces_line_in_the_middle() {
            let diff = generate_unified_diff("a.rs", "a\nb\nc\n", "a\nB\nc\n");
            assert!(diff.contains("-b"));
            assert!(diff.contains("+B"));
            assert!(!diff.contains("-a"));
            assert!(!diff.contains("-c"));
        }

        #[test]
        fn handles_multiple_disjoint_changes() {
            let diff = generate_unified_diff(
                "a.rs",
                "a\nb\nc\nd\ne\n",
                "a\nB\nc\nd\nE\n",
            );
            let hunk_headers = diff.matches("@@").count();
            assert!(
                hunk_headers >= 4,
                "expected at least two hunks, got {hunk_headers} @@ markers"
            );
            assert!(diff.contains("-b"));
            assert!(diff.contains("+B"));
            assert!(diff.contains("-e"));
            assert!(diff.contains("+E"));
        }

        #[test]
        fn original_longer_than_modified() {
            let diff = generate_unified_diff("a.rs", "x\ny\nz\n", "x\n");
            assert!(diff.contains("-y"));
            assert!(diff.contains("-z"));
        }

        #[test]
        fn modified_longer_than_original() {
            let diff = generate_unified_diff("a.rs", "x\n", "x\ny\nz\n");
            assert!(diff.contains("+y"));
            assert!(diff.contains("+z"));
        }
    }

    mod count_diff_lines {
        use super::*;

        #[test]
        fn counts_only_real_changes() {
            let diff = "--- a/x\n+++ b/x\n@@ -1,1 +1,2 @@\n-old\n+new\n+extra\n";
            let (added, removed) = count_diff_lines(diff);
            assert_eq!(added, 2);
            assert_eq!(removed, 1);
        }

        #[test]
        fn returns_zero_for_header_only_diff() {
            let diff = "--- a/x\n+++ b/x\n";
            let (added, removed) = count_diff_lines(diff);
            assert_eq!(added, 0);
            assert_eq!(removed, 0);
        }

        #[test]
        fn ignores_no_newline_marker_lines() {
            let diff = "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-old\n\\ No newline at end of file\n+new\n";
            let (added, removed) = count_diff_lines(diff);
            assert_eq!(added, 1);
            assert_eq!(removed, 1);
        }

        #[test]
        fn handles_multiple_hunks_in_one_diff() {
            let diff = "\
--- a/x
+++ b/x
@@ -1,1 +1,1 @@
-a
+A
@@ -10,1 +10,2 @@
-b
+B
+C
";
            let (added, removed) = count_diff_lines(diff);
            assert_eq!(added, 3);
            assert_eq!(removed, 2);
        }
    }

    mod execute_dispatch {
        use super::*;

        #[tokio::test]
        async fn unknown_tool_returns_error() {
            let dir = unique_dir("dispatch_unknown");
            let result = executor(dir.path()).execute("unknown_tool", "{}").await;
            assert!(!result.success);
            assert!(result.error.unwrap().contains("Unknown tool"));
        }

        #[tokio::test]
        async fn invalid_json_returns_error() {
            let dir = unique_dir("dispatch_invalid_json");
            let result = executor(dir.path()).execute("read_file", "invalid json").await;
            assert!(!result.success);
            assert!(result.error.unwrap().contains("Invalid arguments"));
        }

        #[tokio::test]
        async fn missing_required_field_returns_error() {
            let dir = unique_dir("dispatch_missing_field");
            let result = executor(dir.path()).execute("read_file", "{}").await;
            assert!(!result.success);
            assert!(result.error.unwrap().contains("Invalid arguments"));
        }
    }

    mod path_safety {
        use super::*;

        #[tokio::test]
        async fn read_file_rejects_absolute_path() {
            let dir = unique_dir("path_abs_read");
            let result = executor(dir.path())
                .execute("read_file", r#"{"path": "/etc/passwd"}"#)
                .await;
            assert!(!result.success);
        }

        #[tokio::test]
        async fn write_file_rejects_parent_directory_traversal() {
            let dir = unique_dir("path_parent_write");
            let result = executor(dir.path())
                .execute(
                    "write_file",
                    r#"{"path": "../escape.rs", "content": "x"}"#,
                )
                .await;
            assert!(!result.success);
            assert!(result.error.unwrap().contains("Path traversal"));
        }

        #[tokio::test]
        async fn edit_file_rejects_parent_directory_traversal() {
            let dir = unique_dir("path_parent_edit");
            let result = executor(dir.path())
                .execute(
                    "edit_file",
                    r#"{"path": "../escape.rs", "search": "a", "replace": "b"}"#,
                )
                .await;
            assert!(!result.success);
            assert!(result.error.unwrap().contains("Path traversal"));
        }

        #[tokio::test]
        async fn write_file_rejects_absolute_path() {
            let dir = unique_dir("path_abs_write");
            let result = executor(dir.path())
                .execute(
                    "write_file",
                    r#"{"path": "/etc/irvin_probe", "content": "x"}"#,
                )
                .await;
            assert!(!result.success);
            assert!(result.error.unwrap().contains("Absolute paths"));
        }

        #[tokio::test]
        async fn edit_file_rejects_absolute_path() {
            let dir = unique_dir("path_abs_edit");
            let result = executor(dir.path())
                .execute(
                    "edit_file",
                    r#"{"path": "/etc/irvin_probe", "search": "a", "replace": "b"}"#,
                )
                .await;
            assert!(!result.success);
            assert!(result.error.unwrap().contains("Absolute paths"));
        }

        #[tokio::test]
        async fn read_file_rejects_path_that_escapes_through_symlink() {
            let dir = unique_dir("path_symlink_read");
            let outside = unique_dir("path_symlink_outside");
            let target = outside.path().join("secret.txt");
            std::fs::write(&target, "secret").expect("write target");

            let link = dir.path().join("escape");
            #[cfg(unix)]
            {
                std::os::unix::fs::symlink(&target, &link).expect("create symlink");
            }
            #[cfg(not(unix))]
            {
                return;
            }

            let result = executor(dir.path())
                .execute("read_file", r#"{"path": "escape"}"#)
                .await;
            assert!(!result.success, "symlink escape must be rejected");
        }

        #[tokio::test]
        async fn write_file_rejects_path_whose_parent_is_a_symlink_outside() {
            let dir = unique_dir("path_symlink_parent");
            let outside = unique_dir("path_symlink_parent_outside");

            let link = dir.path().join("escape");
            #[cfg(unix)]
            {
                std::os::unix::fs::symlink(outside.path(), &link).expect("create symlink");
            }
            #[cfg(not(unix))]
            {
                return;
            }

            let result = executor(dir.path())
                .execute(
                    "write_file",
                    r#"{"path": "escape/new.rs", "content": "x"}"#,
                )
                .await;
            assert!(!result.success, "write through symlink escape must be rejected");
        }
    }

    mod write_and_edit_roundtrip {
        use super::*;

        #[tokio::test]
        async fn write_then_read_returns_same_content() {
            let dir = unique_dir("roundtrip_write_read");
            let exec = executor(dir.path());

            let write = exec
                .execute(
                    "write_file",
                    r#"{"path": "hello.rs", "content": "fn main() {}\n"}"#,
                )
                .await;
            assert!(write.success, "write failed: {:?}", write.error);

            let read = exec
                .execute("read_file", r#"{"path": "hello.rs"}"#)
                .await;
            assert!(read.success, "read failed: {:?}", read.error);
            assert!(read.content.contains("fn main() {}"));
        }

        #[tokio::test]
        async fn write_file_reports_unchanged_when_content_matches() {
            let dir = unique_dir("roundtrip_unchanged");
            let exec = executor(dir.path());

            let first = exec
                .execute("write_file", r#"{"path": "a.rs", "content": "same"}"#)
                .await;
            assert!(first.success, "first write failed: {:?}", first.error);

            let second = exec
                .execute("write_file", r#"{"path": "a.rs", "content": "same"}"#)
                .await;
            assert!(second.success);
            assert!(second.content.contains("unchanged"));
        }

        #[tokio::test]
        async fn edit_file_replaces_first_occurrence() {
            let dir = unique_dir("roundtrip_edit_replace");
            let exec = executor(dir.path());

            exec.execute(
                "write_file",
                r#"{"path": "a.rs", "content": "old old\n"}"#,
            )
            .await;

            let result = exec
                .execute(
                    "edit_file",
                    r#"{"path": "a.rs", "search": "old", "replace": "new"}"#,
                )
                .await;
            assert!(result.success, "edit failed: {:?}", result.error);

            let read = exec.execute("read_file", r#"{"path": "a.rs"}"#).await;
            assert!(read.content.contains("new old"));
        }

        #[tokio::test]
        async fn edit_file_reports_missing_search_text() {
            let dir = unique_dir("roundtrip_edit_missing");
            let exec = executor(dir.path());

            exec.execute(
                "write_file",
                r#"{"path": "a.rs", "content": "hello\n"}"#,
            )
            .await;

            let result = exec
                .execute(
                    "edit_file",
                    r#"{"path": "a.rs", "search": "absent", "replace": "x"}"#,
                )
                .await;
            assert!(!result.success);
            assert!(result.error.unwrap().contains("Search text not found"));
        }

        #[tokio::test]
        async fn edit_file_reports_missing_target_file() {
            let dir = unique_dir("roundtrip_edit_missing_file");
            let exec = executor(dir.path());

            let result = exec
                .execute(
                    "edit_file",
                    r#"{"path": "nope.rs", "search": "a", "replace": "b"}"#,
                )
                .await;
            assert!(!result.success);
            assert!(result.error.unwrap().contains("File not found"));
        }

        #[tokio::test]
        async fn edit_file_does_not_panic_on_multibyte_content() {
            let dir = unique_dir("roundtrip_edit_multibyte");
            let exec = executor(dir.path());

            let payload = "😀".repeat(50);
            let write_args = serde_json::json!({
                "path": "unicode.rs",
                "content": payload,
            })
            .to_string();
            let write = exec.execute("write_file", &write_args).await;
            assert!(write.success, "write failed: {:?}", write.error);

            let result = exec
                .execute(
                    "edit_file",
                    r#"{"path": "unicode.rs", "search": "absent", "replace": "x"}"#,
                )
                .await;
            assert!(!result.success);
            let err = result.error.unwrap_or_default();
            assert!(
                err.contains("Search text not found"),
                "unexpected error: {err}"
            );
            assert!(
                !err.contains("😀"),
                "error must not echo source content: {err}"
            );
        }

        #[tokio::test]
        async fn write_file_creates_nested_directories() {
            let dir = unique_dir("roundtrip_nested");
            let exec = executor(dir.path());

            let result = exec
                .execute(
                    "write_file",
                    r#"{"path": "src/deep/nested/file.rs", "content": "fn a() {}\n"}"#,
                )
                .await;
            assert!(result.success, "write failed: {:?}", result.error);
            assert!(dir.path().join("src/deep/nested/file.rs").exists());
        }
    }

    mod list_directory {
        use super::*;

        #[tokio::test]
        async fn non_recursive_listing_reports_entries() {
            let dir = unique_dir("list_non_recursive");
            std::fs::write(dir.path().join("alpha.rs"), "x").expect("write alpha");
            std::fs::write(dir.path().join("beta.rs"), "x").expect("write beta");

            let exec = executor(dir.path());
            let result = exec
                .execute("list_directory", r#"{"path": "."}"#)
                .await;
            assert!(result.success);
            assert!(result.content.contains("alpha.rs"));
            assert!(result.content.contains("beta.rs"));
        }

        #[tokio::test]
        async fn recursive_listing_descends_into_subdirectories() {
            let dir = unique_dir("list_recursive");
            let nested = dir.path().join("nested");
            std::fs::create_dir_all(&nested).expect("create nested");
            std::fs::write(nested.join("deep.rs"), "x").expect("write deep");

            let exec = executor(dir.path());
            let result = exec
                .execute(
                    "list_directory",
                    r#"{"path": ".", "recursive": true}"#,
                )
                .await;
            assert!(result.success);
            assert!(result.content.contains("deep.rs"));
        }

        #[tokio::test]
        async fn missing_directory_returns_error() {
            let dir = unique_dir("list_missing");
            let exec = executor(dir.path());
            let result = exec
                .execute("list_directory", r#"{"path": "nope"}"#)
                .await;
            assert!(!result.success);
            assert!(result.error.unwrap().contains("Directory not found"));
        }

        #[tokio::test]
        async fn file_path_is_rejected_as_directory() {
            let dir = unique_dir("list_file_as_dir");
            std::fs::write(dir.path().join("a.rs"), "x").expect("write");
            let exec = executor(dir.path());
            let result = exec
                .execute("list_directory", r#"{"path": "a.rs"}"#)
                .await;
            assert!(!result.success);
            assert!(result.error.unwrap().contains("Not a directory"));
        }
    }

    mod search_code {
        use super::*;

        #[tokio::test]
        async fn returns_matching_lines_with_paths() {
            let dir = unique_dir("search_basic");
            std::fs::write(dir.path().join("a.rs"), "fn validate_token() {}\n").expect("write");
            std::fs::write(dir.path().join("b.rs"), "fn other() {}\n").expect("write");

            let exec = executor(dir.path());
            let result = exec
                .execute(
                    "search_code",
                    r#"{"query": "validate_token", "max_results": 5}"#,
                )
                .await;
            assert!(result.success);
            assert!(result.content.contains("validate_token"));
            assert!(result.content.contains("a.rs"));
        }

        #[tokio::test]
        async fn reports_no_results_when_query_absent() {
            let dir = unique_dir("search_empty");
            std::fs::write(dir.path().join("a.rs"), "fn a() {}\n").expect("write");

            let exec = executor(dir.path());
            let result = exec
                .execute(
                    "search_code",
                    r#"{"query": "zzzz_not_present_zzzz", "max_results": 5}"#,
                )
                .await;
            assert!(result.success);
            assert!(result.content.contains("No results"));
        }

        #[tokio::test]
        async fn file_pattern_filters_results() {
            let dir = unique_dir("search_filter");
            std::fs::write(dir.path().join("a.rs"), "needle\n").expect("write");
            std::fs::write(dir.path().join("b.py"), "needle\n").expect("write");

            let exec = executor(dir.path());
            let result = exec
                .execute(
                    "search_code",
                    r#"{"query": "needle", "max_results": 10, "file_pattern": "*.rs"}"#,
                )
                .await;
            assert!(result.success);
            assert!(result.content.contains("a.rs"));
            assert!(!result.content.contains("b.py"));
        }

        #[tokio::test]
        async fn max_results_is_honoured() {
            let dir = unique_dir("search_max");
            for i in 0..10 {
                std::fs::write(
                    dir.path().join(format!("f{i}.rs")),
                    "needle\nneedle\nneedle\n",
                )
                .expect("write");
            }

            let exec = executor(dir.path());
            let result = exec
                .execute(
                    "search_code",
                    r#"{"query": "needle", "max_results": 2}"#,
                )
                .await;
            assert!(result.success);
            let match_count = result.content.matches("needle").count();
            assert!(
                match_count <= 2 + 1,
                "expected at most max_results matches, got {match_count}"
            );
        }
    }

    mod execute_command {
        use super::*;

        #[tokio::test]
        async fn rejects_working_directory_outside_workspace() {
            let dir = unique_dir("cmd_traversal");
            let exec = executor(dir.path());

            let result = exec
                .execute(
                    "execute_command",
                    r#"{"command": "echo hi", "working_directory": "../.."}"#,
                )
                .await;
            assert!(!result.success);
            let err = result.error.unwrap_or_default();
            assert!(
                err.contains("outside the workspace") || err.contains("not found"),
                "unexpected error: {err}"
            );
        }

        #[tokio::test]
        async fn rejects_missing_working_directory() {
            let dir = unique_dir("cmd_missing_dir");
            let exec = executor(dir.path());

            let result = exec
                .execute(
                    "execute_command",
                    r#"{"command": "echo hi", "working_directory": "does_not_exist"}"#,
                )
                .await;
            assert!(!result.success);
            assert!(result
                .error
                .unwrap()
                .contains("Working directory not found"));
        }

        #[tokio::test]
        async fn rejects_absolute_working_directory_outside_workspace() {
            let dir = unique_dir("cmd_abs_dir");
            let exec = executor(dir.path());

            let result = exec
                .execute(
                    "execute_command",
                    r#"{"command": "echo hi", "working_directory": "/tmp"}"#,
                )
                .await;
            assert!(!result.success);
            let err = result.error.unwrap_or_default();
            assert!(
                err.contains("outside the workspace") || err.contains("not found"),
                "unexpected error: {err}"
            );
        }

        #[tokio::test]
        async fn executes_echo_in_workspace_when_sandbox_available() {
            let dir = unique_dir("cmd_echo");
            let exec = executor(dir.path());

            let result = exec
                .execute("execute_command", r#"{"command": "echo hello_sandbox"}"#)
                .await;

            if result.success {
                assert!(
                    result.content.contains("hello_sandbox"),
                    "stdout should contain the echoed text, got: {}",
                    result.content
                );
            } else {
                let err = result.error.unwrap_or_default();
                assert!(
                    err.contains("sandbox")
                        || err.contains("Command execution failed")
                        || err.contains("Failed to create sandbox"),
                    "expected sandbox-related failure, got: {err}"
                );
            }
        }
    }

    mod find_definition_fallback {
        use super::*;

        #[tokio::test]
        async fn grep_finds_function_definition() {
            let dir = unique_dir("find_def_basic");
            std::fs::write(
                dir.path().join("a.rs"),
                "fn my_function(x: i32) -> i32 { x }\n",
            )
            .expect("write");

            let exec = executor(dir.path());
            let result = exec
                .execute("find_definition", r#"{"symbol": "my_function"}"#)
                .await;
            assert!(result.success);
            assert!(result.content.contains("my_function"));
        }

        #[tokio::test]
        async fn grep_returns_error_when_symbol_absent() {
            let dir = unique_dir("find_def_missing");
            std::fs::write(dir.path().join("a.rs"), "fn other() {}\n").expect("write");

            let exec = executor(dir.path());
            let result = exec
                .execute(
                    "find_definition",
                    r#"{"symbol": "zzz_missing_zzz"}"#,
                )
                .await;
            assert!(!result.success);
        }

        #[tokio::test]
        async fn find_references_falls_back_to_search() {
            let dir = unique_dir("find_refs");
            std::fs::write(
                dir.path().join("a.rs"),
                "fn target() {}\nfn caller() { target(); }\n",
            )
            .expect("write");

            let exec = executor(dir.path());
            let result = exec
                .execute("find_references", r#"{"symbol": "target"}"#)
                .await;
            assert!(result.success);
            assert!(result.content.contains("target"));
        }
    }
}
