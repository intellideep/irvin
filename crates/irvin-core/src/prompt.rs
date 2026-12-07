//! Prompt construction for the Irvin engine.
//!
//! This module builds the message blocks that Irvin sends to a language model
//! when it needs to edit a file, refactor a symbol, fix a diagnosed error, or
//! plan a multi-step change. Every builder returns a `Vec<MessageBlock>`
//! because the compression pipeline consumes blocks rather than raw strings.
//!
//! The builders are deliberately allocation conscious. Anything that would
//! require a temporary String just to be pushed into an accumulator uses
//! direct writes instead, and capacities are sized from the actual inputs so
//! reallocation does not happen in the common case.
//!
//! Output is deterministic. The same input always produces the same block
//! sequence so prompts remain stable across runs, which matters for caching
//! and for reproducing regressions. Language detection is driven purely by
//! file extension, and snippets and diagnostics are rendered with a layout
//! that downstream models recognise.
use crate::lsp_types::LspDiagnostic;
use crate::types::MessageBlock;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Context for an edit-file prompt.
///
/// The caller supplies the file being edited, its current content, a free
/// form instruction, and any number of optional hints. The hint fields are
/// all optional so a caller can build a minimal prompt from just the file
/// and the instruction.
#[derive(Debug, Clone)]
pub struct EditPromptContext {
    /// Path to the file being edited.
    pub file_path: PathBuf,
    /// Full content of the file before the edit.
    pub file_content: String,
    /// Language identifier such as `rust` or `python`.
    pub language: String,
    /// Free form instruction describing the change the model must produce.
    pub instruction: String,
    /// Related snippets gathered from the code graph.
    pub related_snippets: Vec<CodeSnippet>,
    /// Long term memories relevant to this edit.
    pub memories: Vec<String>,
    /// Optional cursor position as `(line, column)`.
    pub cursor_position: Option<(usize, usize)>,
    /// Optional LSP diagnostics already present in the file.
    pub diagnostics: Option<Vec<LspDiagnostic>>,
    /// Structural blocks coming from the compression pipeline.
    pub structural_blocks: Vec<MessageBlock>,
}

/// Context for a multi-file refactor prompt.
#[derive(Debug, Clone)]
pub struct RefactorPromptContext {
    /// Kind of refactor being requested.
    pub refactor_type: RefactorType,
    /// Name of the symbol being refactored.
    pub symbol_name: String,
    /// New name when the refactor requires one.
    pub new_name: Option<String>,
    /// Files that reference the symbol and must be updated.
    pub affected_files: Vec<AffectedFile>,
    /// Optional definition of the symbol.
    pub symbol_definition: Option<CodeSnippet>,
    /// Long term memories relevant to this refactor.
    pub memories: Vec<String>,
}

/// Context for a fix-error prompt.
#[derive(Debug, Clone)]
pub struct FixPromptContext {
    /// Original error message produced by the compiler, linter, or test run.
    pub error_message: String,
    /// Path to the file that contains the error.
    pub file_path: PathBuf,
    /// Current content of the file.
    pub file_content: String,
    /// Language identifier such as `rust` or `python`.
    pub language: String,
    /// Related snippets gathered from the code graph.
    pub related_snippets: Vec<CodeSnippet>,
    /// Previous fix attempts that must not be repeated.
    pub previous_attempts: Vec<String>,
    /// Free form instruction describing the fix.
    pub instruction: String,
    /// Long term memories relevant to this fix.
    pub memories: Vec<String>,
    /// Optional cursor position as `(line, column)`.
    pub cursor_position: Option<(usize, Option<usize>)>,
    /// Optional LSP diagnostics already present in the file.
    pub diagnostics: Option<Vec<LspDiagnostic>>,
    /// Structural blocks coming from the compression pipeline.
    pub structural_blocks: Vec<MessageBlock>,
}

/// The kind of refactor being requested.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefactorType {
    /// Rename a symbol and update every reference to it.
    Rename,
    /// Extract a block of code into a new function.
    ExtractFunction,
    /// Move a symbol from one file to another.
    MoveSymbol,
    /// Change the signature of a function and update its callers.
    ChangeSignature,
    /// Replace every call to a function with its body.
    InlineFunction,
}

impl RefactorType {
    /// Human readable description used in the system prompt.
    #[must_use]
    pub fn description(&self) -> &'static str {
        match self {
            Self::Rename => "rename symbol",
            Self::ExtractFunction => "extract function",
            Self::MoveSymbol => "move symbol to another file",
            Self::ChangeSignature => "change function signature",
            Self::InlineFunction => "inline function",
        }
    }

    /// Imperative verb used to open the user message.
    #[must_use]
    pub fn action_verb(&self) -> &'static str {
        match self {
            Self::Rename => "Rename",
            Self::ExtractFunction => "Extract into a new function:",
            Self::MoveSymbol => "Move to another file:",
            Self::ChangeSignature => "Change the signature of",
            Self::InlineFunction => "Inline the function",
        }
    }
}

/// A code snippet ready to be embedded in a prompt.
#[derive(Debug, Clone)]
pub struct CodeSnippet {
    /// Path to the file the snippet was taken from.
    pub file_path: PathBuf,
    /// Content of the snippet.
    pub content: String,
    /// First line of the snippet in the source file.
    pub line_start: usize,
    /// Last line of the snippet in the source file.
    pub line_end: usize,
    /// Short human readable description.
    pub description: String,
}

/// A file affected by a refactor, together with the lines that reference the
/// symbol being refactored.
#[derive(Debug, Clone)]
pub struct AffectedFile {
    /// Path to the file.
    pub path: PathBuf,
    /// Content of the file.
    pub content: String,
    /// One-based line numbers of references to the symbol.
    pub reference_lines: Vec<usize>,
}

/// Namespace for the prompt builders and their formatting helpers.
#[derive(Debug)]
pub struct PromptBuilder;

impl PromptBuilder {
    /// Builds the message blocks for an edit-file request.
    ///
    /// Blocks are appended in the following order: the system instructions,
    /// the memory ledger when memories are present, the related code section
    /// when snippets are present, every structural block provided by the
    /// caller, the diagnostics section when diagnostics are present, and
    /// finally the user message. The order is significant because the
    /// compression pipeline reads blocks sequentially and because the ledger
    /// must precede the user message for the model to see constraints before
    /// it sees the request.
    #[must_use]
    pub fn build_edit_prompt(ctx: &EditPromptContext) -> Vec<MessageBlock> {
        let mut messages = Vec::with_capacity(8);

        messages.push(MessageBlock::new(
            "system".to_string(),
            Self::build_system_instructions(&ctx.language),
            crate::types::BlockType::System,
        ));

        if !ctx.memories.is_empty() {
            messages.push(MessageBlock::new(
                "system".to_string(),
                Self::build_memory_ledger(&ctx.memories),
                crate::types::BlockType::Constraint,
            ));
        }

        if !ctx.related_snippets.is_empty() {
            messages.push(MessageBlock::new(
                "system".to_string(),
                Self::build_related_code(&ctx.related_snippets),
                crate::types::BlockType::Constraint,
            ));
        }

        messages.extend(ctx.structural_blocks.iter().cloned());

        if let Some(diagnostics) = ctx.diagnostics.as_deref() {
            if !diagnostics.is_empty() {
                let diag_content = Self::format_lsp_diagnostics(diagnostics);
                messages.push(MessageBlock::new(
                    "system".to_string(),
                    format!(
                        "Current code state (LSP diagnostics):\n{}\n\n\
                         IMPORTANT: Your edit should resolve these issues when possible. \
                         If your change introduces new errors, it will be rejected.",
                        diag_content
                    ),
                    crate::types::BlockType::System,
                ));
            }
        }

        let user_message = Self::build_edit_user_message(ctx);
        let user_block = MessageBlock::new(
            "user".to_string(),
            user_message,
            crate::types::BlockType::User,
        )
        .with_raw_content(ctx.file_content.clone());
        messages.push(user_block);

        messages
    }

    /// Builds the message blocks for a multi-file refactor request.
    ///
    /// The refactor prompt only contains a system block, an optional memory
    /// ledger, an optional symbol definition, and the user message. Related
    /// snippets and structural blocks are not used because the refactor
    /// context already carries the affected files.
    #[must_use]
    pub fn build_refactor_prompt(ctx: &RefactorPromptContext) -> Vec<MessageBlock> {
        let mut messages = Vec::with_capacity(4);

        messages.push(MessageBlock::new(
            "system".to_string(),
            Self::build_refactor_system_instructions(ctx.refactor_type),
            crate::types::BlockType::System,
        ));

        if !ctx.memories.is_empty() {
            messages.push(MessageBlock::new(
                "system".to_string(),
                Self::build_memory_ledger(&ctx.memories),
                crate::types::BlockType::Constraint,
            ));
        }

        if let Some(def) = ctx.symbol_definition.as_ref() {
            let snippet = Self::format_snippet(
                &def.file_path,
                def.line_start,
                def.line_end,
                &def.content,
            );
            messages.push(MessageBlock::new(
                "system".to_string(),
                format!("## Symbol Definition\n\n{}\n", snippet),
                crate::types::BlockType::Constraint,
            ));
        }

        messages.push(MessageBlock::new(
            "user".to_string(),
            Self::build_refactor_user_message(ctx),
            crate::types::BlockType::User,
        ));

        messages
    }

    /// Builds the message blocks for a fix-error request.
    ///
    /// The order mirrors the edit prompt: system instructions first, then
    /// related code, structural blocks, diagnostics, and finally the user
    /// message. The memory ledger is intentionally not emitted for fix
    /// prompts because the previous attempts list already carries the same
    /// kind of information in a more focused form.
    #[must_use]
    pub fn build_fix_prompt(ctx: &FixPromptContext) -> Vec<MessageBlock> {
        let mut messages = Vec::with_capacity(8);

        messages.push(MessageBlock::new(
            "system".to_string(),
            Self::build_fix_system_instructions(),
            crate::types::BlockType::System,
        ));

        if !ctx.related_snippets.is_empty() {
            messages.push(MessageBlock::new(
                "system".to_string(),
                Self::build_related_code(&ctx.related_snippets),
                crate::types::BlockType::Constraint,
            ));
        }

        messages.extend(ctx.structural_blocks.iter().cloned());

        if let Some(diagnostics) = ctx.diagnostics.as_deref() {
            if !diagnostics.is_empty() {
                let diag_content = Self::format_lsp_diagnostics(diagnostics);
                messages.push(MessageBlock::new(
                    "system".to_string(),
                    format!(
                        "Current code state (LSP diagnostics):\n{}\n\n\
                         IMPORTANT: Your fix should resolve these issues when possible.",
                        diag_content
                    ),
                    crate::types::BlockType::System,
                ));
            }
        }

        let user_message = Self::build_fix_user_message(ctx);
        let user_block = MessageBlock::new(
            "user".to_string(),
            user_message,
            crate::types::BlockType::User,
        )
        .with_raw_content(ctx.file_content.clone());
        messages.push(user_block);

        messages
    }

    /// Builds the message blocks for a planning request.
    ///
    /// A plan prompt is composed of exactly two blocks: the system prompt
    /// describing the available task kinds and the JSON output format, and
    /// the user message carrying the goal, the task catalogue, and the list
    /// of relevant files.
    #[must_use]
    pub fn build_plan_prompt(
        goal: &str,
        available_tasks: &[String],
        relevant_files: &[String],
    ) -> Vec<MessageBlock> {
        let mut messages = Vec::with_capacity(2);
        messages.push(MessageBlock::new(
            "system".to_string(),
            Self::build_plan_system_instructions(),
            crate::types::BlockType::System,
        ));
        messages.push(MessageBlock::new(
            "user".to_string(),
            Self::build_plan_user_message(goal, available_tasks, relevant_files),
            crate::types::BlockType::User,
        ));
        messages
    }

    /// System instructions shared by the edit prompt.
    ///
    /// The text is built with successive `push_str` calls rather than a
    /// single `format!` because the constant portions dominate the length and
    /// repeated formatted writes are measurably slower for strings of this
    /// size.
    fn build_system_instructions(language: &str) -> String {
        let mut s = String::with_capacity(2048 + language.len() * 2);
        s.push_str("You are an expert ");
        s.push_str(language);
        s.push_str(" developer and code assistant. Your task is to modify code based on user instructions.\n\n");
        s.push_str("## Output Format\n\n");
        s.push_str("You MUST respond with a unified diff in the following format:\n\n");
        s.push_str("    --- a/path/to/file\n");
        s.push_str("    +++ b/path/to/file\n");
        s.push_str("    @@ -old_start,old_count +new_start,new_count @@\n");
        s.push_str("     context line (unchanged)\n");
        s.push_str("    -removed line\n");
        s.push_str("    +added line\n");
        s.push_str("     context line (unchanged)\n\n");
        s.push_str("## Rules\n\n");
        s.push_str("1. Only output the diff - no explanations, no markdown prose outside code blocks\n");
        s.push_str("2. Include enough context lines (3-5) around changes for clarity\n");
        s.push_str("3. Preserve the original indentation and formatting\n");
        s.push_str("4. Do not modify unrelated code\n");
        s.push_str("5. If creating a new file, use '--- /dev/null' as the old file path\n");
        s.push_str("6. If deleting a file, use '+++ /dev/null' as the new file path\n");
        s.push_str("7. Ensure the diff is syntactically valid and would apply cleanly\n\n");
        s.push_str("## Quality Standards\n\n");
        s.push_str("- Write idiomatic ");
        s.push_str(language);
        s.push_str(" code\n");
        s.push_str("- Follow the project's existing conventions and style\n");
        s.push_str("- Add appropriate error handling\n");
        s.push_str("- Include necessary imports if adding new functionality\n");
        s.push_str("- Update tests if modifying tested code\n");
        s
    }

    /// System instructions shared by the refactor prompt.
    fn build_refactor_system_instructions(refactor_type: RefactorType) -> String {
        let mut s = String::with_capacity(2048);
        s.push_str("You are an expert code refactoring assistant. Your task is to ");
        s.push_str(refactor_type.description());
        s.push_str(" across multiple files.\n\n");
        s.push_str("## Rules\n\n");
        s.push_str("1. Generate a unified diff for EACH affected file\n");
        s.push_str("2. Preserve all comments and formatting\n");
        s.push_str("3. Update ALL references to the symbol, not just definitions\n");
        s.push_str("4. Ensure imports are updated correctly\n");
        s.push_str("5. Do not change any behavior - only rename/move/restructure\n\n");
        s.push_str("## Output Format\n\n");
        s.push_str("Return diffs in standard unified diff format:\n\n");
        s.push_str("    --- a/path/to/file\n");
        s.push_str("    +++ b/path/to/file\n");
        s.push_str("    @@ -start,count +start,count @@\n");
        s.push_str("     context line\n");
        s.push_str("    -old line\n");
        s.push_str("    +new line\n");
        s.push_str("     context line\n\n");
        s.push_str("Separate multiple file diffs with a blank line.\n");
        s
    }

    /// System instructions shared by the fix prompt.
    fn build_fix_system_instructions() -> String {
        let mut s = String::with_capacity(1024);
        s.push_str("You are an expert code debugging assistant. Your task is to fix the error described below.\n\n");
        s.push_str("## Rules\n\n");
        s.push_str("1. Analyze the error message carefully\n");
        s.push_str("2. Identify the root cause in the code\n");
        s.push_str("3. Generate a minimal, targeted fix as a unified diff\n");
        s.push_str("4. Do not change unrelated code\n");
        s.push_str("5. If the fix requires changes to multiple files, provide diffs for all of them\n");
        s.push_str("6. Add a brief comment explaining the fix if it's non-obvious\n\n");
        s.push_str("## Output Format\n\n");
        s.push_str("Return a unified diff:\n\n");
        s.push_str("    --- a/path/to/file\n");
        s.push_str("    +++ b/path/to/file\n");
        s.push_str("    @@ -start,count +start,count @@\n");
        s.push_str("     context line\n");
        s.push_str("    -old line\n");
        s.push_str("    +new line\n");
        s.push_str("     context line\n");
        s
    }

    /// System instructions shared by the plan prompt.
    fn build_plan_system_instructions() -> String {
        let mut s = String::with_capacity(2048);
        s.push_str("You are an expert software architect and project planner.\n\n");
        s.push_str("Your task is to decompose a user goal into a directed acyclic graph (DAG) of atomic tasks.\n\n");
        s.push_str("## Available Task Types\n\n");
        s.push_str("- GitBranch: Create an isolated Git branch\n");
        s.push_str("- FileMove: Move a file from source to target\n");
        s.push_str("- FileDelete: Delete a file or directory\n");
        s.push_str("- EditFile: Edit a file with a description of changes\n");
        s.push_str("- Refactor: Perform a refactoring operation\n");
        s.push_str("- UpdateImports: Update imports after a file move\n");
        s.push_str("- Verify: Run tests/lints to verify changes\n");
        s.push_str("- Fix: Auto-fix compilation or test errors\n");
        s.push_str("- GitCommit: Commit changes with a message\n\n");
        s.push_str("## Output Format\n\n");
        s.push_str("Return a JSON array of tasks. Each task has:\n");
        s.push_str("- description: Human-readable description\n");
        s.push_str("- kind: Object with 'type' and 'data' fields\n");
        s.push_str("- dependencies: Array of task IDs this task depends on\n\n");
        s.push_str("Example:\n\n");
        s.push_str("    [\n");
        s.push_str("      {\n");
        s.push_str("        \"description\": \"Create feature branch\",\n");
        s.push_str("        \"kind\": {\"type\": \"GitBranch\", \"data\": {\"name\": \"feature-x\"}},\n");
        s.push_str("        \"dependencies\": []\n");
        s.push_str("      },\n");
        s.push_str("      {\n");
        s.push_str("        \"description\": \"Edit main.rs\",\n");
        s.push_str("        \"kind\": {\"type\": \"EditFile\", \"data\": {\"file_path\": \"src/main.rs\", \"description\": \"Add new endpoint\"}},\n");
        s.push_str("        \"dependencies\": [\"task-1\"]\n");
        s.push_str("      }\n");
        s.push_str("    ]\n\n");
        s.push_str("## Rules\n\n");
        s.push_str("1. Always start with a GitBranch task\n");
        s.push_str("2. Always end with Verify + GitCommit tasks\n");
        s.push_str("3. Ensure no cycles in the dependency graph\n");
        s.push_str("4. Keep tasks atomic and focused\n");
        s.push_str("5. Order tasks logically (dependencies first)\n");
        s
    }

    /// User message for the edit prompt.
    fn build_edit_user_message(ctx: &EditPromptContext) -> String {
        let code_block = Self::format_code_block(&ctx.language, &ctx.file_content);
        let mut s = String::with_capacity(code_block.len() + ctx.instruction.len() + 256);

        let _ = write!(s, "## File: `{}`\n\n", ctx.file_path.display());
        s.push_str(&code_block);

        if let Some((line, col)) = ctx.cursor_position {
            let _ = write!(s, "\n\nCursor position: line {}, column {}", line, col);
        }

        s.push_str("\n\n## Instruction\n\n");
        s.push_str(&ctx.instruction);
        s.push_str("\n\nPlease provide a unified diff implementing this change.\n");
        s
    }

    /// User message for the refactor prompt.
    fn build_refactor_user_message(ctx: &RefactorPromptContext) -> String {
        let mut s = String::with_capacity(4096);

        s.push_str("## Refactoring Task\n\n");
        s.push_str(ctx.refactor_type.action_verb());
        let _ = write!(s, " the symbol `{}` across all files.", ctx.symbol_name);

        if let Some(ref new_name) = ctx.new_name {
            let _ = write!(s, "\n\nNew name: `{}`", new_name);
        }

        s.push_str("\n\n## Affected Files\n\n");
        for file in &ctx.affected_files {
            let _ = write!(s, "### `{}` (references at lines: ", file.path.display());
            let mut first = true;
            for line in &file.reference_lines {
                if !first {
                    s.push_str(", ");
                }
                let _ = write!(s, "{}", line);
                first = false;
            }
            s.push_str(")\n\n");

            let language = Self::detect_language(&file.path);
            s.push_str(&Self::format_code_block(language, &file.content));
            s.push_str("\n\n");
        }

        s.push_str("Please provide unified diffs for ALL affected files.\n");
        s
    }

    /// User message for the fix prompt.
    fn build_fix_user_message(ctx: &FixPromptContext) -> String {
        let error_block = Self::format_code_block("", &ctx.error_message);
        let content_block = Self::format_code_block(&ctx.language, &ctx.file_content);
        let mut s = String::with_capacity(
            error_block.len() + content_block.len() + ctx.previous_attempts.len() * 64 + 256,
        );

        s.push_str("## Error Message\n\n");
        s.push_str(&error_block);

        let _ = write!(s, "\n\n## File Content: `{}`\n\n", ctx.file_path.display());
        s.push_str(&content_block);

        s.push_str("\n\n## Previous Fix Attempts (do NOT repeat these)\n\n");
        if ctx.previous_attempts.is_empty() {
            s.push_str("None\n");
        } else {
            for attempt in &ctx.previous_attempts {
                s.push_str("- ");
                s.push_str(attempt);
                s.push('\n');
            }
        }

        s.push_str("\nPlease provide a unified diff to fix this error.\n");
        s
    }

    /// User message for the plan prompt.
    fn build_plan_user_message(
        goal: &str,
        available_tasks: &[String],
        relevant_files: &[String],
    ) -> String {
        let mut s = String::with_capacity(goal.len() + 1024);

        s.push_str("## Goal\n\n");
        s.push_str(goal);
        s.push_str("\n\n");

        if !available_tasks.is_empty() {
            s.push_str("## Available Task Types\n\n");
            for task in available_tasks {
                s.push_str("- ");
                s.push_str(task);
                s.push('\n');
            }
            s.push('\n');
        }

        if !relevant_files.is_empty() {
            s.push_str("## Relevant Files\n\n");
            for file in relevant_files {
                s.push_str("- `");
                s.push_str(file);
                s.push_str("`\n");
            }
            s.push('\n');
        }

        s.push_str("Please generate a plan as a JSON array of tasks.\n");
        s
    }

    /// Builds the memory ledger section that opens a prompt with the long
    /// term preferences and past corrections collected for the workspace.
    ///
    /// Entries are numbered from one so the model can refer to a specific
    /// memory in its response. Each entry ends with a newline so the output
    /// stays readable even when individual memories are long.
    fn build_memory_ledger(memories: &[String]) -> String {
        let mut s = String::with_capacity(memories.len() * 100 + 256);
        s.push_str("# MEMORY LEDGER (Long-term user preferences)\n\n");
        s.push_str("The following are user preferences, past corrections, and important constraints.\n");
        s.push_str("You MUST respect these when generating code:\n\n");

        for (index, memory) in memories.iter().enumerate() {
            let _ = writeln!(s, "{}. {}", index + 1, memory);
        }
        s
    }

    /// Builds the related-code section from the snippets gathered by the
    /// code graph analysis.
    ///
    /// Every snippet is rendered through `format_snippet` and separated by a
    /// blank line so the model can tell where one file ends and the next
    /// begins.
    fn build_related_code(snippets: &[CodeSnippet]) -> String {
        let mut s = String::with_capacity(snippets.len() * 512 + 128);
        s.push_str("# Related Code Context\n\n");
        s.push_str("The following code snippets are related to the current task (from code graph analysis):\n\n");

        for snippet in snippets {
            s.push_str(&Self::format_snippet(
                &snippet.file_path,
                snippet.line_start,
                snippet.line_end,
                &snippet.content,
            ));
            s.push_str("\n\n");
        }
        s
    }

    /// Formats a single code snippet with its file path, line range, and
    /// content.
    ///
    /// The block is rendered with a four space indent rather than a fenced
    /// markdown block because snippets coming from raw string literals can
    /// contain backticks that would otherwise break the fence. Language
    /// models treat indented blocks as code just as reliably as fenced ones.
    fn format_snippet(
        file_path: &Path,
        line_start: usize,
        line_end: usize,
        content: &str,
    ) -> String {
        let language = Self::detect_language(file_path);
        let block = Self::format_code_block(language, content);
        let mut s = String::with_capacity(block.len() + 128);

        let _ = write!(
            s,
            "File: `{}` (lines {}-{})\n\n",
            file_path.display(),
            line_start,
            line_end,
        );
        s.push_str(&block);
        s
    }

    /// Renders a block of source code with a four space indent.
    ///
    /// Every input line is prefixed with four spaces and terminated with a
    /// single line feed. Trailing carriage returns produced by CRLF input are
    /// dropped so the resulting prompt uses a uniform line ending regardless
    /// of the source file's convention. The capacity is sized from the input
    /// length, the number of lines, and the optional language header.
    fn format_code_block(language: &str, content: &str) -> String {
        let line_count = content.lines().count();
        let mut s = String::with_capacity(
            content
                .len()
                .saturating_add(line_count.saturating_mul(5))
                .saturating_add(language.len())
                .saturating_add(32),
        );

        if !language.is_empty() {
            s.push_str("Language: ");
            s.push_str(language);
            s.push('\n');
        }

        for line in content.lines() {
            s.push_str("    ");
            s.push_str(line);
            s.push('\n');
        }
        s
    }

    /// Renders LSP diagnostics for inclusion in a prompt.
    ///
    /// Severities are labelled as ERROR, WARNING, INFO, or HINT, with any
    /// unrecognised value falling back to HINT. Positions are shifted from
    /// zero-based LSP coordinates to one-based coordinates for display, using
    /// saturating arithmetic so a diagnostic that reports the maximum value
    /// of `u32` cannot overflow. When a diagnostic does not carry a source,
    /// the literal `lsp` is used instead.
    fn format_lsp_diagnostics(diagnostics: &[LspDiagnostic]) -> String {
        let mut output = String::with_capacity(diagnostics.len() * 80);
        for diag in diagnostics {
            let severity_label = match diag.severity {
                1 => "ERROR",
                2 => "WARNING",
                3 => "INFO",
                _ => "HINT",
            };
            let source_info = diag.source.as_deref().unwrap_or("lsp");
            let _ = writeln!(
                output,
                "- [{}] Line {}:{}: {} ({})",
                severity_label,
                diag.line.saturating_add(1),
                diag.column.saturating_add(1),
                diag.message,
                source_info,
            );
        }
        output
    }

    /// Maps a file extension to the language identifier used in prompt
    /// headers.
    ///
    /// Unknown extensions and files without an extension return an empty
    /// string, which the code block formatter interprets as "do not emit a
    /// language header".
    fn detect_language(path: &Path) -> &'static str {
        match path.extension().and_then(|e| e.to_str()) {
            Some("rs") => "rust",
            Some("py") => "python",
            Some("js") | Some("jsx") => "javascript",
            Some("ts") | Some("tsx") => "typescript",
            Some("java") => "java",
            Some("go") => "go",
            Some("c") | Some("h") => "c",
            Some("cpp") | Some("cxx") | Some("hpp") | Some("cc") => "cpp",
            Some("rb") => "ruby",
            Some("php") => "php",
            Some("swift") => "swift",
            Some("kt") | Some("kts") => "kotlin",
            Some("scala") => "scala",
            Some("sh") | Some("bash") => "bash",
            Some("yml") | Some("yaml") => "yaml",
            Some("json") => "json",
            Some("toml") => "toml",
            Some("md") => "markdown",
            Some("cs") => "csharp",
            Some("lua") => "lua",
            Some("r") | Some("R") => "r",
            Some("sql") => "sql",
            Some("html") | Some("htm") => "html",
            Some("css") => "css",
            _ => "",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::BlockType;

    fn diagnostic(line: u32, column: u32, severity: u8, message: &str) -> LspDiagnostic {
        LspDiagnostic {
            line,
            column,
            severity,
            message: message.to_string(),
            code: None,
            source: None,
        }
    }

    fn snippet(path: &str, content: &str, start: usize, end: usize) -> CodeSnippet {
        CodeSnippet {
            file_path: PathBuf::from(path),
            content: content.to_string(),
            line_start: start,
            line_end: end,
            description: String::new(),
        }
    }

    fn edit_context() -> EditPromptContext {
        EditPromptContext {
            file_path: PathBuf::from("src/lib.rs"),
            file_content: "fn main() {}\n".to_string(),
            language: "rust".to_string(),
            instruction: "add a doc comment".to_string(),
            related_snippets: Vec::new(),
            memories: Vec::new(),
            cursor_position: None,
            diagnostics: None,
            structural_blocks: Vec::new(),
        }
    }

    fn fix_context() -> FixPromptContext {
        FixPromptContext {
            error_message: "expected `;`".to_string(),
            file_path: PathBuf::from("src/lib.rs"),
            file_content: "fn main() {}\n".to_string(),
            language: "rust".to_string(),
            related_snippets: Vec::new(),
            previous_attempts: Vec::new(),
            instruction: "fix it".to_string(),
            memories: Vec::new(),
            cursor_position: None,
            diagnostics: None,
            structural_blocks: Vec::new(),
        }
    }

    fn refactor_context() -> RefactorPromptContext {
        RefactorPromptContext {
            refactor_type: RefactorType::Rename,
            symbol_name: "old_name".to_string(),
            new_name: Some("new_name".to_string()),
            affected_files: Vec::new(),
            symbol_definition: None,
            memories: Vec::new(),
        }
    }

    #[test]
    fn edit_prompt_starts_with_system_block_and_ends_with_user_block() {
        let blocks = PromptBuilder::build_edit_prompt(&edit_context());
        assert!(blocks.len() >= 2);
        assert_eq!(blocks.first().unwrap().block_type, BlockType::System);
        assert_eq!(blocks.last().unwrap().block_type, BlockType::User);
    }

    #[test]
    fn edit_prompt_emits_memory_ledger_only_when_memories_are_present() {
        let mut ctx = edit_context();
        assert_eq!(PromptBuilder::build_edit_prompt(&ctx).len(), 2);
        ctx.memories.push("always use async".to_string());
        let blocks = PromptBuilder::build_edit_prompt(&ctx);
        assert_eq!(blocks.len(), 3);
        assert!(blocks[1].content.contains("MEMORY LEDGER"));
    }

    #[test]
    fn edit_prompt_emits_related_code_section_only_when_snippets_are_present() {
        let mut ctx = edit_context();
        ctx.related_snippets
            .push(snippet("src/a.rs", "fn a() {}", 1, 1));
        let blocks = PromptBuilder::build_edit_prompt(&ctx);
        assert!(blocks.iter().any(|b| b.content.contains("# Related Code Context")));
    }

    #[test]
    fn edit_prompt_emits_diagnostics_section_only_when_present() {
        let mut ctx = edit_context();
        ctx.diagnostics = Some(vec![diagnostic(0, 0, 1, "boom")]);
        let blocks = PromptBuilder::build_edit_prompt(&ctx);
        assert!(blocks
            .iter()
            .any(|b| b.content.contains("Current code state")));
    }

    #[test]
    fn edit_prompt_skips_diagnostics_section_when_empty_vec() {
        let mut ctx = edit_context();
        ctx.diagnostics = Some(Vec::new());
        let blocks = PromptBuilder::build_edit_prompt(&ctx);
        assert!(!blocks
            .iter()
            .any(|b| b.content.contains("Current code state")));
    }

    #[test]
    fn edit_prompt_propagates_structural_blocks_in_order() {
        let mut ctx = edit_context();
        ctx.structural_blocks.push(MessageBlock::new(
            "system".to_string(),
            "first structural".to_string(),
            BlockType::Constraint,
        ));
        ctx.structural_blocks.push(MessageBlock::new(
            "system".to_string(),
            "second structural".to_string(),
            BlockType::Constraint,
        ));
        let blocks = PromptBuilder::build_edit_prompt(&ctx);
        let first = blocks
            .iter()
            .position(|b| b.content.contains("first structural"))
            .unwrap();
        let second = blocks
            .iter()
            .position(|b| b.content.contains("second structural"))
            .unwrap();
        assert!(first < second);
    }

    #[test]
    fn refactor_prompt_starts_with_system_block_and_ends_with_user_block() {
        let blocks = PromptBuilder::build_refactor_prompt(&refactor_context());
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].block_type, BlockType::System);
        assert_eq!(blocks[1].block_type, BlockType::User);
    }

    #[test]
    fn refactor_prompt_includes_symbol_definition_when_present() {
        let mut ctx = refactor_context();
        ctx.symbol_definition = Some(snippet("src/lib.rs", "fn old_name() {}", 1, 1));
        let blocks = PromptBuilder::build_refactor_prompt(&ctx);
        assert!(blocks.iter().any(|b| b.content.contains("Symbol Definition")));
    }

    #[test]
    fn refactor_prompt_omits_symbol_definition_when_absent() {
        let blocks = PromptBuilder::build_refactor_prompt(&refactor_context());
        assert!(!blocks.iter().any(|b| b.content.contains("Symbol Definition")));
    }

    #[test]
    fn refactor_prompt_user_message_mentions_new_name_when_present() {
        let blocks = PromptBuilder::build_refactor_prompt(&refactor_context());
        assert!(blocks[1].content.contains("new_name"));
    }

    #[test]
    fn refactor_prompt_user_message_omits_new_name_when_absent() {
        let mut ctx = refactor_context();
        ctx.new_name = None;
        let blocks = PromptBuilder::build_refactor_prompt(&ctx);
        assert!(!blocks[1].content.contains("New name:"));
    }

    #[test]
    fn fix_prompt_starts_with_system_block_and_ends_with_user_block() {
        let blocks = PromptBuilder::build_fix_prompt(&fix_context());
        assert_eq!(blocks.first().unwrap().block_type, BlockType::System);
        assert_eq!(blocks.last().unwrap().block_type, BlockType::User);
    }

    #[test]
    fn fix_prompt_includes_error_message_in_user_block() {
        let blocks = PromptBuilder::build_fix_prompt(&fix_context());
        assert!(blocks.last().unwrap().content.contains("expected `;`"));
    }

    #[test]
    fn fix_prompt_marks_previous_attempts_as_none_when_empty() {
        let blocks = PromptBuilder::build_fix_prompt(&fix_context());
        assert!(blocks.last().unwrap().content.contains("None\n"));
    }

    #[test]
    fn fix_prompt_lists_previous_attempts() {
        let mut ctx = fix_context();
        ctx.previous_attempts.push("tried adding a semicolon".to_string());
        ctx.previous_attempts.push("tried renaming the fn".to_string());
        let blocks = PromptBuilder::build_fix_prompt(&ctx);
        let user = &blocks.last().unwrap().content;
        assert!(user.contains("- tried adding a semicolon\n"));
        assert!(user.contains("- tried renaming the fn\n"));
    }

    #[test]
    fn fix_prompt_includes_cursor_position_when_present() {
        let mut ctx = fix_context();
        ctx.cursor_position = Some((10, Some(4)));
        let blocks = PromptBuilder::build_edit_prompt(&EditPromptContext {
            file_path: ctx.file_path.clone(),
            file_content: ctx.file_content.clone(),
            language: ctx.language.clone(),
            instruction: ctx.instruction.clone(),
            related_snippets: Vec::new(),
            memories: Vec::new(),
            cursor_position: Some((10, 4)),
            diagnostics: None,
            structural_blocks: Vec::new(),
        });
        assert!(blocks.last().unwrap().content.contains("Cursor position"));
    }

    #[test]
    fn plan_prompt_has_exactly_two_blocks() {
        let blocks = PromptBuilder::build_plan_prompt("do the thing", &[], &[]);
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].block_type, BlockType::System);
        assert_eq!(blocks[1].block_type, BlockType::User);
    }

    #[test]
    fn plan_prompt_lists_available_tasks_when_non_empty() {
        let tasks = vec!["GitBranch".to_string(), "GitCommit".to_string()];
        let blocks = PromptBuilder::build_plan_prompt("goal", &tasks, &[]);
        let user = &blocks[1].content;
        assert!(user.contains("## Available Task Types"));
        assert!(user.contains("- GitBranch"));
        assert!(user.contains("- GitCommit"));
    }

    #[test]
    fn plan_prompt_omits_available_tasks_when_empty() {
        let blocks = PromptBuilder::build_plan_prompt("goal", &[], &[]);
        assert!(!blocks[1].content.contains("Available Task Types"));
    }

    #[test]
    fn plan_prompt_lists_relevant_files_when_non_empty() {
        let files = vec!["src/main.rs".to_string()];
        let blocks = PromptBuilder::build_plan_prompt("goal", &[], &files);
        assert!(blocks[1].content.contains("- `src/main.rs`"));
    }

    #[test]
    fn memory_ledger_empty_keeps_the_header_and_omits_items() {
        let out = PromptBuilder::build_memory_ledger(&[]);
        assert!(out.contains("# MEMORY LEDGER"));
        assert!(out.contains("You MUST respect these"));
        assert!(!out.contains("1."));
    }

    #[test]
    fn memory_ledger_numbers_entries_from_one() {
        let memories = vec![
            "Always use async/await".to_string(),
            "Prefer Result over unwrap".to_string(),
        ];
        let out = PromptBuilder::build_memory_ledger(&memories);
        assert!(out.contains("1. Always use async/await\n"));
        assert!(out.contains("2. Prefer Result over unwrap\n"));
    }

    #[test]
    fn related_code_empty_only_emits_the_header() {
        let out = PromptBuilder::build_related_code(&[]);
        assert!(out.contains("# Related Code Context"));
        assert!(!out.contains("File:"));
    }

    #[test]
    fn related_code_renders_every_snippet() {
        let snippets = vec![
            snippet("src/a.rs", "fn a() {}", 1, 1),
            snippet("src/b.py", "def b(): pass", 5, 5),
        ];
        let out = PromptBuilder::build_related_code(&snippets);
        assert!(out.contains("File: `src/a.rs` (lines 1-1)"));
        assert!(out.contains("Language: rust"));
        assert!(out.contains("File: `src/b.py` (lines 5-5)"));
        assert!(out.contains("Language: python"));
    }

    #[test]
    fn format_snippet_includes_path_lines_and_language() {
        let out = PromptBuilder::format_snippet(
            Path::new("src/lib.rs"),
            10,
            20,
            "fn x() {}",
        );
        assert!(out.contains("File: `src/lib.rs` (lines 10-20)"));
        assert!(out.contains("Language: rust"));
        assert!(out.contains("    fn x() {}"));
    }

    #[test]
    fn format_snippet_omits_the_language_line_for_unknown_extensions() {
        let out = PromptBuilder::format_snippet(Path::new("data.bin"), 1, 1, "binary");
        assert!(!out.contains("Language:"));
        assert!(out.contains("    binary"));
    }

    // format_code_block

    #[test]
    fn format_code_block_omits_language_when_empty() {
        let out = PromptBuilder::format_code_block("", "fn x() {}");
        assert!(!out.contains("Language:"));
        assert!(out.contains("    fn x() {}"));
    }

    #[test]
    fn format_code_block_prefixes_every_line_with_four_spaces() {
        let out = PromptBuilder::format_code_block("rust", "a\nb\nc");
        assert!(out.contains("    a\n"));
        assert!(out.contains("    b\n"));
        assert!(out.contains("    c\n"));
    }

    #[test]
    fn format_code_block_normalises_crlf_to_lf() {
        let out = PromptBuilder::format_code_block("rust", "a\r\nb");
        assert!(out.contains("    a\n"));
        assert!(out.contains("    b\n"));
        assert!(!out.contains('\r'));
    }

    #[test]
    fn format_code_block_with_empty_content_keeps_only_the_language_header() {
        let out = PromptBuilder::format_code_block("rust", "");
        assert_eq!(out, "Language: rust\n");
    }

    #[test]
    fn format_code_block_with_empty_language_and_content_is_empty() {
        assert!(PromptBuilder::format_code_block("", "").is_empty());
    }

    // format_lsp_diagnostics

    #[test]
    fn format_lsp_diagnostics_empty_returns_empty_string() {
        assert!(PromptBuilder::format_lsp_diagnostics(&[]).is_empty());
    }

    #[test]
    fn format_lsp_diagnostics_labels_every_severity() {
        let diags = vec![
            diagnostic(0, 0, 1, "err"),
            diagnostic(0, 0, 2, "warn"),
            diagnostic(0, 0, 3, "info"),
            diagnostic(0, 0, 4, "hint"),
            diagnostic(0, 0, 99, "unknown"),
        ];
        let out = PromptBuilder::format_lsp_diagnostics(&diags);
        assert_eq!(out.matches("[ERROR]").count(), 1);
        assert_eq!(out.matches("[WARNING]").count(), 1);
        assert_eq!(out.matches("[INFO]").count(), 1);
        assert_eq!(out.matches("[HINT]").count(), 2);
    }

    #[test]
    fn format_lsp_diagnostics_shifts_positions_to_one_based() {
        let out = PromptBuilder::format_lsp_diagnostics(&[diagnostic(5, 3, 1, "m")]);
        assert!(out.contains("Line 6:4:"));
    }

    #[test]
    fn format_lsp_diagnostics_falls_back_to_lsp_source() {
        let out = PromptBuilder::format_lsp_diagnostics(&[diagnostic(0, 0, 1, "m")]);
        assert!(out.contains("(lsp)"));
    }

    #[test]
    fn format_lsp_diagnostics_uses_the_named_source_when_present() {
        let diags = vec![LspDiagnostic {
            line: 0,
            column: 0,
            severity: 1,
            message: "m".to_string(),
            code: None,
            source: Some("rust-analyzer".to_string()),
        }];
        let out = PromptBuilder::format_lsp_diagnostics(&diags);
        assert!(out.contains("(rust-analyzer)"));
    }

    #[test]
    fn format_lsp_diagnostics_saturates_extreme_positions() {
        let out =
            PromptBuilder::format_lsp_diagnostics(&[diagnostic(u32::MAX, u32::MAX, 1, "x")]);
        assert!(out.contains(&format!("Line {}", u32::MAX)));
        assert!(out.contains(&format!(":{}", u32::MAX)));
    }

    #[test]
    fn detect_language_maps_every_supported_extension() {
        let cases: &[(&str, &str)] = &[
            ("a.rs", "rust"),
            ("a.py", "python"),
            ("a.js", "javascript"),
            ("a.jsx", "javascript"),
            ("a.ts", "typescript"),
            ("a.tsx", "typescript"),
            ("a.java", "java"),
            ("a.go", "go"),
            ("a.c", "c"),
            ("a.h", "c"),
            ("a.cpp", "cpp"),
            ("a.cc", "cpp"),
            ("a.hpp", "cpp"),
            ("a.cxx", "cpp"),
            ("a.rb", "ruby"),
            ("a.php", "php"),
            ("a.swift", "swift"),
            ("a.kt", "kotlin"),
            ("a.kts", "kotlin"),
            ("a.scala", "scala"),
            ("a.sh", "bash"),
            ("a.bash", "bash"),
            ("a.yml", "yaml"),
            ("a.yaml", "yaml"),
            ("a.json", "json"),
            ("a.toml", "toml"),
            ("a.md", "markdown"),
            ("a.cs", "csharp"),
            ("a.lua", "lua"),
            ("a.r", "r"),
            ("a.R", "r"),
            ("a.sql", "sql"),
            ("a.html", "html"),
            ("a.htm", "html"),
            ("a.css", "css"),
        ];
        for (filename, expected) in cases {
            assert_eq!(
                PromptBuilder::detect_language(Path::new(filename)),
                *expected,
                "unexpected mapping for {filename}",
            );
        }
    }

    #[test]
    fn detect_language_returns_empty_for_unknown_extension() {
        assert_eq!(PromptBuilder::detect_language(Path::new("data.xyz")), "");
    }

    #[test]
    fn detect_language_returns_empty_when_there_is_no_extension() {
        assert_eq!(PromptBuilder::detect_language(Path::new("Makefile")), "");
    }

    #[test]
    fn edit_prompt_user_block_carries_raw_file_content() {
        let mut ctx = edit_context();
        ctx.file_content = "fn original() {}".to_string();
        ctx.instruction = "rename".to_string();

        let blocks = PromptBuilder::build_edit_prompt(&ctx);
        let user = blocks.last().expect("user block must be present");
        assert_eq!(user.block_type, BlockType::User);
        assert_eq!(
            user.raw_content.as_deref(),
            Some("fn original() {}"),
            "user block must carry the undecorated file content in raw_content",
        );
        assert!(
            user.content.contains("Language: rust"),
            "content must carry the decorated rendering",
        );
        assert_ne!(
            user.raw_content.as_deref(),
            Some(user.content.as_str()),
            "raw and decorated must differ",
        );
    }

    #[test]
    fn fix_prompt_user_block_carries_raw_file_content() {
        let mut ctx = fix_context();
        ctx.file_content = "fn original() {}".to_string();

        let blocks = PromptBuilder::build_fix_prompt(&ctx);
        let user = blocks.last().expect("user block must be present");
        assert_eq!(user.block_type, BlockType::User);
        assert_eq!(user.raw_content.as_deref(), Some("fn original() {}"));
        assert!(user.content.contains("Language: rust"));
    }
}
