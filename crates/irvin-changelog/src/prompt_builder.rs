//! Prompt construction for LLM-generated change narratives.
//!
//! The prompt builder produces the two message blocks that drive the
//! narrative generation: a system block that fixes the Markdown layout
//! the model must follow and the rules it must respect, and a user
//! block that bundles the structured context of a change record. The
//! builder also exposes a deterministic fallback narrative that is
//! used whenever the language model is unavailable or returns an empty
//! answer, so callers always receive a usable document.

use super::types::ChangeRecord;
use irvin_core::MessageBlock;
use std::fmt::Write as _;

/// Maximum diff lines to include in the LLM prompt context.
const MAX_DIFF_LINES: usize = 200;

/// Maximum number of file diff excerpts attached to the user message.
const MAX_DIFF_FILES: usize = 5;

/// Maximum number of affected nodes and downstream dependencies listed
/// in the user message.
const MAX_IMPACT_ITEMS: usize = 10;

/// System prompt that fixes the Markdown layout and the writing rules.
const SYSTEM_PROMPT: &str = r#"You are a technical documentation specialist. Your task is to write clear, concise change documentation in Markdown format.

## Output Format

Generate a Markdown document with the following sections:

### 1. Summary
A 2-3 sentence executive summary of what was changed and why.

### 2. What Changed
A bullet-point list of the specific modifications made.

### 3. Impact Assessment
Describe the potential impact on the codebase:
- Which modules or components are affected
- Any breaking changes or compatibility concerns
- Dependencies that might need attention

### 4. Technical Details
Key technical decisions or implementation notes.

### 5. Verification Steps
Suggested steps to verify the change works correctly.

## Rules
- Be concise but thorough
- Use technical language appropriate for developers
- Highlight any risks or concerns
- If the change is trivial, keep the document short
- Do NOT include code blocks unless absolutely necessary
- Write in English"#;

/// Builds prompts for LLM-based narrative generation.
#[derive(Debug)]
pub struct PromptBuilder;

impl PromptBuilder {
    /// Build the complete prompt for generating a change narrative.
    ///
    /// The result always contains exactly two blocks. The first is a
    /// system block that carries the output layout and the writing
    /// rules, and the second is a user block that carries the change
    /// context. The order is stable so callers can rely on it when
    /// mapping blocks to provider roles.
    #[must_use]
    pub fn build_narrative_prompt(record: &ChangeRecord) -> Vec<MessageBlock> {
        vec![Self::build_system_message(), Self::build_user_message(record)]
    }

    /// Build the system message that fixes the output format.
    fn build_system_message() -> MessageBlock {
        MessageBlock::new(
            "system".to_string(),
            SYSTEM_PROMPT.to_string(),
            irvin_core::BlockType::System,
        )
    }

    /// Build the user message with all the change context.
    ///
    /// The message is assembled section by section and every section
    /// is emitted only when the underlying data is present, so the
    /// resulting prompt never includes empty headers or dangling
    /// lists. File diffs are limited to the first `MAX_DIFF_FILES`
    /// entries and each diff is truncated to `MAX_DIFF_LINES` lines.
    /// The affected nodes and downstream dependencies are capped at
    /// `MAX_IMPACT_ITEMS` items. A closing instruction reminds the
    /// model to honour the system prompt layout.
    fn build_user_message(record: &ChangeRecord) -> MessageBlock {
        let mut content = String::with_capacity(4096);

        content.push_str("## Change Information\n\n");
        let _ = writeln!(
            content,
            "- **Command**: {} {}",
            record.metadata.command.icon(),
            record.metadata.command.label()
        );
        let _ = writeln!(content, "- **Actor**: {}", record.metadata.actor.label());
        let _ = writeln!(
            content,
            "- **Success**: {}",
            if record.metadata.success {
                "✅ Yes"
            } else {
                "❌ No"
            }
        );
        let _ = writeln!(content, "- **Duration**: {}ms", record.metadata.duration_ms);
        let _ = writeln!(
            content,
            "- **Risk Level**: {} {}",
            record.metadata.risk_level.icon(),
            record.metadata.risk_level
        );

        if let Some(ref goal) = record.metadata.goal {
            let _ = write!(content, "\n## Original Goal\n\n{}\n", goal);
        }

        content.push_str("\n## Files Modified\n\n");
        content.push_str("| File | Lines Added | Lines Removed | Status |\n");
        content.push_str("|------|------------|--------------|--------|\n");
        for fc in &record.file_changes {
            let status = if fc.is_new {
                "🆕 New"
            } else if fc.is_deleted {
                "🗑️ Deleted"
            } else {
                "✏️ Modified"
            };
            let _ = writeln!(
                content,
                "| `{}` | +{} | -{} | {} |",
                fc.path.display(),
                fc.lines_added,
                fc.lines_removed,
                status
            );
        }

        if !record.metadata.symbols_changed.is_empty() {
            content.push_str("\n## Symbols Affected\n\n");
            for sym in &record.metadata.symbols_changed {
                let _ = writeln!(content, "- `{}`", sym);
            }
        }

        let _ = write!(
            content,
            "\n## Impact Analysis\n\n{}\n",
            record.impact_analysis.summary
        );

        if !record.impact_analysis.nodes_affected.is_empty() {
            content.push_str("\n### Affected Code Entities\n\n");
            for node in record
                .impact_analysis
                .nodes_affected
                .iter()
                .take(MAX_IMPACT_ITEMS)
            {
                let _ = writeln!(
                    content,
                    "- **{}** `{}` in `{}`",
                    node.entity_type, node.name, node.file_path
                );
            }
        }

        if !record.impact_analysis.downstream_dependencies.is_empty() {
            content.push_str("\n### Downstream Dependencies\n\n");
            for dep in record
                .impact_analysis
                .downstream_dependencies
                .iter()
                .take(MAX_IMPACT_ITEMS)
            {
                let _ = writeln!(
                    content,
                    "- `{}` in `{}` — {}",
                    dep.dependent_name, dep.file_path, dep.risk_note
                );
            }
        }

        if !record.impact_analysis.public_api_changes.is_empty() {
            content.push_str("\n### ⚠️ Public API Changes\n\n");
            for api in &record.impact_analysis.public_api_changes {
                let _ = writeln!(
                    content,
                    "- **{}** `{}` in `{}`: {}",
                    api.change_type, api.symbol, api.file_path, api.description
                );
            }
        }

        let has_diffs = record
            .file_changes
            .iter()
            .any(|fc| fc.diff_snippet.is_some());
        if has_diffs {
            content.push_str("\n## Diff Excerpts\n\n");
            for fc in record.file_changes.iter().take(MAX_DIFF_FILES) {
                if let Some(ref diff) = fc.diff_snippet {
                    let truncated = Self::truncate_diff(diff, MAX_DIFF_LINES);
                    let _ = write!(
                        content,
                        "### `{}`\n\n```diff\n{}\n```\n\n",
                        fc.path.display(),
                        truncated
                    );
                }
            }
        }

        content.push_str(
            "\n---\n\nPlease generate the change documentation following the format specified in the system instructions.\n",
        );

        MessageBlock::new("user".to_string(), content, irvin_core::BlockType::User)
    }

    /// Build a fallback narrative template when the LLM is unavailable.
    ///
    /// The output mirrors the section order requested by the system
    /// prompt but is fully deterministic and never calls a provider.
    /// The goal section is only emitted when the record carries one,
    /// and the impact section always falls back to the analyzer summary
    /// so the document is never left without an impact statement.
    #[must_use]
    pub fn build_fallback_narrative(record: &ChangeRecord) -> String {
        let mut content = String::with_capacity(2048);

        content.push_str("# Change Summary\n\n");
        let _ = writeln!(
            content,
            "**{} {}** performed by **{}** at {}\n",
            record.metadata.command.icon(),
            record.metadata.command.label(),
            record.metadata.actor.label(),
            record.metadata.timestamp_iso
        );

        let _ = writeln!(
            content,
            "- **Status**: {}",
            if record.metadata.success {
                "✅ Success"
            } else {
                "❌ Failed"
            }
        );
        let _ = writeln!(content, "- **Duration**: {}ms", record.metadata.duration_ms);
        let _ = writeln!(
            content,
            "- **Risk**: {} {}",
            record.metadata.risk_level.icon(),
            record.metadata.risk_level
        );

        if let Some(ref goal) = record.metadata.goal {
            let _ = write!(content, "\n## Goal\n\n{}\n", goal);
        }

        content.push_str("\n## Files Modified\n\n");
        for fc in &record.file_changes {
            let status = if fc.is_new {
                "🆕"
            } else if fc.is_deleted {
                "🗑️"
            } else {
                "✏️"
            };
            let _ = writeln!(
                content,
                "- {} `{}` (+{} -{})",
                status,
                fc.path.display(),
                fc.lines_added,
                fc.lines_removed
            );
        }

        let _ = write!(content, "\n## Impact\n\n{}\n", record.impact_analysis.summary);

        content
    }

    /// Truncate a diff to a maximum number of lines.
    ///
    /// When the diff has at most `max_lines` lines the original string
    /// is returned unchanged, trailing newline included. Otherwise the
    /// first `max_lines` lines are joined with newlines and a message
    /// reports how many lines were dropped. The line count is computed
    /// once and the truncation path never materialises an intermediate
    /// vector of line slices.
    fn truncate_diff(diff: &str, max_lines: usize) -> String {
        let total_lines = diff.lines().count();
        if total_lines <= max_lines {
            return diff.to_string();
        }

        let mut out = String::with_capacity(diff.len());
        for (i, line) in diff.lines().take(max_lines).enumerate() {
            if i > 0 {
                out.push('\n');
            }
            out.push_str(line);
        }
        let _ = write!(
            out,
            "\n... ({} more lines truncated)",
            total_lines - max_lines
        );
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::*;
    use std::path::PathBuf;

    fn base_metadata() -> ChangeMetadata {
        ChangeMetadata {
            change_id: "test-id".to_string(),
            timestamp: 1_700_000_000,
            timestamp_iso: "2023-11-14T22:13:20Z".to_string(),
            actor: ChangeActor::User,
            command: ChangeCommand::Edit,
            exit_code: 0,
            success: true,
            duration_ms: 1500,
            files_changed: vec!["src/main.rs".to_string()],
            symbols_changed: vec!["main".to_string()],
            goal: Some("Add error handling".to_string()),
            spec_id: None,
            risk_level: RiskLevel::Low,
            files_modified_count: 1,
            total_lines_added: 10,
            total_lines_removed: 2,
            is_trivial: false,
        }
    }

    fn modified_file(path: &str) -> FileChange {
        FileChange {
            path: PathBuf::from(path),
            lines_added: 10,
            lines_removed: 2,
            is_new: false,
            is_deleted: false,
            diff_snippet: Some("+new line\n-old line".to_string()),
            symbols_affected: vec!["main".to_string()],
        }
    }

    fn base_record() -> ChangeRecord {
        ChangeRecord {
            metadata: base_metadata(),
            file_changes: vec![modified_file("src/main.rs")],
            impact_analysis: ImpactAnalysis {
                summary: "1 code entity modified.".to_string(),
                ..Default::default()
            },
            narrative: None,
            design_context: None,
            full_diff: None,
        }
    }

    #[test]
    fn narrative_prompt_has_exactly_two_blocks_in_order() {
        let blocks = PromptBuilder::build_narrative_prompt(&base_record());
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].block_type, irvin_core::BlockType::System);
        assert_eq!(blocks[1].block_type, irvin_core::BlockType::User);
    }

    #[test]
    fn system_block_carries_the_fixed_layout() {
        let blocks = PromptBuilder::build_narrative_prompt(&base_record());
        let system = &blocks[0].content;
        for section in [
            "### 1. Summary",
            "### 2. What Changed",
            "### 3. Impact Assessment",
            "### 4. Technical Details",
            "### 5. Verification Steps",
        ] {
            assert!(system.contains(section), "missing section: {section}");
        }
        assert!(system.contains("Do NOT include code blocks"));
    }

    #[test]
    fn user_block_includes_the_goal_when_present() {
        let blocks = PromptBuilder::build_narrative_prompt(&base_record());
        assert!(blocks[1].content.contains("Add error handling"));
        assert!(blocks[1].content.contains("## Original Goal"));
    }

    #[test]
    fn user_block_omits_the_goal_section_when_absent() {
        let mut record = base_record();
        record.metadata.goal = None;
        let blocks = PromptBuilder::build_narrative_prompt(&record);
        assert!(!blocks[1].content.contains("## Original Goal"));
    }

    #[test]
    fn user_block_lists_modified_new_and_deleted_files() {
        let mut record = base_record();
        record.file_changes = vec![
            modified_file("src/a.rs"),
            FileChange {
                path: PathBuf::from("src/b.rs"),
                lines_added: 3,
                lines_removed: 0,
                is_new: true,
                is_deleted: false,
                diff_snippet: None,
                symbols_affected: Vec::new(),
            },
            FileChange {
                path: PathBuf::from("src/c.rs"),
                lines_added: 0,
                lines_removed: 5,
                is_new: false,
                is_deleted: true,
                diff_snippet: None,
                symbols_affected: Vec::new(),
            },
        ];

        let blocks = PromptBuilder::build_narrative_prompt(&record);
        let content = &blocks[1].content;
        assert!(content.contains("✏️ Modified"));
        assert!(content.contains("🆕 New"));
        assert!(content.contains("🗑️ Deleted"));
    }

    #[test]
    fn user_block_omits_the_symbols_section_when_empty() {
        let mut record = base_record();
        record.metadata.symbols_changed.clear();
        let blocks = PromptBuilder::build_narrative_prompt(&record);
        assert!(!blocks[1].content.contains("## Symbols Affected"));
    }

    #[test]
    fn user_block_omits_the_diff_section_when_no_snippet_is_present() {
        let mut record = base_record();
        record.file_changes[0].diff_snippet = None;
        let blocks = PromptBuilder::build_narrative_prompt(&record);
        assert!(!blocks[1].content.contains("## Diff Excerpts"));
    }

    #[test]
    fn user_block_caps_the_affected_nodes_at_ten() {
        let mut record = base_record();
        record.impact_analysis.nodes_affected = (0..25)
            .map(|i| AffectedNode {
                node_id: format!("n{i}"),
                entity_type: "Function".to_string(),
                name: format!("fn_{i}"),
                file_path: "src/lib.rs".to_string(),
                directly_modified: true,
            })
            .collect();

        let blocks = PromptBuilder::build_narrative_prompt(&record);
        let content = &blocks[1].content;
        assert!(content.contains("fn_0"));
        assert!(content.contains("fn_9"));
        assert!(!content.contains("fn_10"));
        assert!(!content.contains("fn_24"));
    }

    #[test]
    fn user_block_lists_public_api_changes_with_a_warning_header() {
        let mut record = base_record();
        record.impact_analysis.public_api_changes = vec![PublicApiChange {
            symbol: "foo".to_string(),
            file_path: "src/lib.rs".to_string(),
            change_type: PublicApiChangeType::Removed,
            description: "Public symbol removed.".to_string(),
        }];

        let blocks = PromptBuilder::build_narrative_prompt(&record);
        let content = &blocks[1].content;
        assert!(content.contains("⚠️ Public API Changes"));
        assert!(content.contains("foo"));
        assert!(content.contains("Public symbol removed."));
    }

    #[test]
    fn fallback_narrative_includes_the_goal_when_present() {
        let narrative = PromptBuilder::build_fallback_narrative(&base_record());
        assert!(narrative.contains("# Change Summary"));
        assert!(narrative.contains("Add error handling"));
        assert!(narrative.contains("src/main.rs"));
        assert!(narrative.contains("✅ Success"));
    }

    #[test]
    fn fallback_narrative_omits_the_goal_section_when_absent() {
        let mut record = base_record();
        record.metadata.goal = None;
        let narrative = PromptBuilder::build_fallback_narrative(&record);
        assert!(!narrative.contains("## Goal"));
    }

    #[test]
    fn fallback_narrative_marks_failed_changes() {
        let mut record = base_record();
        record.metadata.success = false;
        let narrative = PromptBuilder::build_fallback_narrative(&record);
        assert!(narrative.contains("❌ Failed"));
    }

    #[test]
    fn truncate_diff_returns_the_input_when_it_fits() {
        let diff = "line 1\nline 2\nline 3";
        assert_eq!(PromptBuilder::truncate_diff(diff, 10), diff);
    }

    #[test]
    fn truncate_diff_preserves_the_trailing_newline_on_short_input() {
        let diff = "line 1\nline 2\n";
        let result = PromptBuilder::truncate_diff(diff, 10);
        assert_eq!(result, diff);
        assert!(result.ends_with('\n'));
    }

    #[test]
    fn truncate_diff_keeps_the_input_untouched_at_the_exact_limit() {
        let diff = (0..200)
            .map(|i| format!("line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        assert_eq!(PromptBuilder::truncate_diff(&diff, 200), diff);
    }

    #[test]
    fn truncate_diff_keeps_exactly_max_lines_and_reports_the_remainder() {
        let diff = (0..300)
            .map(|i| format!("line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let truncated = PromptBuilder::truncate_diff(&diff, 200);
        assert!(truncated.contains("100 more lines truncated"));
        // The truncated body must contain exactly max_lines data lines
        // plus the trailing truncation notice.
        assert_eq!(truncated.lines().count(), 201);
        assert!(truncated.starts_with("line 0\n"));
        assert!(truncated.contains("line 199"));
        assert!(!truncated.contains("line 200\n"));
    }
}
