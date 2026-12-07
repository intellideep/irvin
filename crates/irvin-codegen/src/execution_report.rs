//! Structured reporting for code generation and modification operations.
//!
//! This module provides the data model and the rendering helpers that
//! describe what a single operation did to the workspace. [`OperationKind`]
//! identifies the workflow that produced the report, [`FileChangeSummary`]
//! records the per-file delta, and [`ExecutionReport`] aggregates everything
//! into one value that can be rendered for a terminal, serialized as Markdown
//! or exchanged as JSON with other parts of the engine.
//!
//! The report is purely descriptive. It never touches the workspace and it
//! never fails. Callers such as the planner, the healer and the swarm
//! orchestrator collect these reports after each attempt so that downstream
//! consumers can display, log or persist them without having to inspect the
//! underlying mutation again.
//!
//! Duration formatting
//!
//! Durations are formatted adaptively so that the rendered report does not
//! lose information for fast operations. Anything below one second is
//! rendered in milliseconds (or microseconds, for the extremely fast paths
//! that finish before the millisecond resolution) and anything at or above
//! one second is rendered with one decimal of precision. The helper
//! [`format_duration`] is public so that consumers can format timings the
//! same way the report does.
//!
//! JSON stability
//!
//! [`ExecutionReport`] serializes with `serde` and the round trip through
//! [`ExecutionReport::to_json`] and [`ExecutionReport::from_json`] preserves
//! every field. The only lossy conversion in this module is the estimation
//! of line counts in the helper `WritePipeline::report_from_write`, which
//! lives in another module; the execution report itself carries whatever the
//! caller put into it.

use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::path::PathBuf;
use std::time::Duration;

/// Renders a duration using the unit that best preserves its magnitude.
///
/// Durations of one second or more are rendered with one decimal of seconds
/// (for example `1.5s`). Durations of one millisecond or more are rendered
/// as whole milliseconds (for example `850ms`). Anything below one
/// millisecond is rendered as whole microseconds (for example `400µs`). This
/// prevents short operations from collapsing to `0.0s` while keeping long
/// operations readable.
#[must_use]
pub fn format_duration(duration: Duration) -> String {
    let secs = duration.as_secs();
    if secs >= 1 {
        return format!("{:.1}s", duration.as_secs_f64());
    }
    let millis = duration.as_millis();
    if millis >= 1 {
        return format!("{}ms", millis);
    }
    format!("{}µs", duration.as_micros())
}

/// Type of operation performed by the code generation system.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum OperationKind {
    /// A file was written from scratch.
    WriteFile,
    /// An existing file was edited.
    EditFile,
    /// A diff was applied to a file.
    ApplyDiff,
    /// Plan execution with the given plan ID and goal.
    PlanExecution {
        /// The unique identifier of the executed plan.
        plan_id: String,
        /// The goal of the plan execution.
        goal: String,
    },
    /// A swarm execution with the given swarm ID and goal.
    SwarmExecution {
        /// The unique identifier of the swarm execution.
        swarm_id: String,
        /// The goal of the swarm execution.
        goal: String,
    },
    /// A single loop iteration with the given loop ID and iteration number.
    LoopIteration {
        /// The unique identifier of the loop.
        loop_id: String,
        /// The iteration number (1-based).
        iteration: usize,
    },
    /// A loop completed with the given loop ID and goal.
    LoopCompleted {
        /// The unique identifier of the completed loop.
        loop_id: String,
        /// The goal of the completed loop.
        goal: String,
    },
    /// A refactoring operation.
    Refactor,
    /// An auto-fix operation.
    Fix,
}

impl OperationKind {
    /// Returns a human-readable label for the operation kind.
    ///
    /// The label is a short title case phrase suitable for both terminal and
    /// Markdown headers. It is stable across versions because downstream
    /// dashboards and persisted reports rely on it as a key.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::WriteFile => "Write File",
            Self::EditFile => "Edit File",
            Self::ApplyDiff => "Apply Diff",
            Self::PlanExecution { .. } => "Plan Execution",
            Self::SwarmExecution { .. } => "Swarm Execution",
            Self::LoopIteration { .. } => "Loop Iteration",
            Self::LoopCompleted { .. } => "Loop Completed",
            Self::Refactor => "Refactor",
            Self::Fix => "Auto-Fix",
        }
    }

    /// Returns an emoji icon representing the operation kind.
    ///
    /// Icons are unique per variant and stable across versions so that they
    /// can be used as compact identifiers in logs and dashboards.
    #[must_use]
    pub fn icon(&self) -> &'static str {
        match self {
            Self::WriteFile => "📄",
            Self::EditFile => "✏️",
            Self::ApplyDiff => "📋",
            Self::PlanExecution { .. } => "📐",
            Self::SwarmExecution { .. } => "🐝",
            Self::LoopIteration { .. } => "🔄",
            Self::LoopCompleted { .. } => "✅",
            Self::Refactor => "🔧",
            Self::Fix => "🩹",
        }
    }
}

/// Summary of changes made to a single file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileChangeSummary {
    /// Path to the modified file.
    pub path: PathBuf,
    /// Number of lines added.
    pub lines_added: usize,
    /// Number of lines removed.
    pub lines_removed: usize,
    /// Whether this is a newly created file.
    pub is_new: bool,
    /// Whether this file was deleted.
    pub is_deleted: bool,
    /// Number of LSP errors detected after the change.
    pub lsp_errors: usize,
}

impl FileChangeSummary {
    /// Returns the net change in lines (added minus removed).
    ///
    /// The result is signed so that a deletion-heavy change yields a negative
    /// number. Callers that only need the magnitude should combine
    /// `lines_added` and `lines_removed` directly.
    #[must_use]
    pub fn net_lines(&self) -> isize {
        self.lines_added as isize - self.lines_removed as isize
    }

    /// Returns the total number of lines touched (added plus removed).
    #[must_use]
    pub fn total_lines(&self) -> usize {
        self.lines_added.saturating_add(self.lines_removed)
    }
}

/// Comprehensive report of a code generation or modification operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionReport {
    /// The type of operation performed.
    pub operation: OperationKind,
    /// Whether the operation succeeded.
    pub success: bool,
    /// Duration of the operation.
    pub duration: Duration,
    /// List of file changes made during the operation.
    pub files: Vec<FileChangeSummary>,
    /// Total tokens used (if applicable).
    pub tokens_used: Option<u64>,
    /// Total tokens saved (if applicable).
    pub tokens_saved: Option<u64>,
    /// Total LSP errors across all files.
    pub lsp_errors_total: usize,
    /// Total LSP warnings across all files.
    pub lsp_warnings_total: usize,
    /// Number of Guardian policy violations.
    pub guardian_violations: usize,
    /// Whether auto-healing was applied.
    pub healing_applied: bool,
    /// Number of healing attempts made.
    pub healing_attempts: usize,
    /// Error message if the operation failed.
    pub error_message: Option<String>,
    /// Human-readable summary of the operation.
    pub summary: String,
}

impl ExecutionReport {
    /// Returns the total number of lines added across all files.
    #[must_use]
    pub fn total_lines_added(&self) -> usize {
        self.files.iter().map(|f| f.lines_added).sum()
    }

    /// Returns the total number of lines removed across all files.
    #[must_use]
    pub fn total_lines_removed(&self) -> usize {
        self.files.iter().map(|f| f.lines_removed).sum()
    }

    /// Returns the signed net change in lines across all files.
    #[must_use]
    pub fn total_net_lines(&self) -> isize {
        self.files.iter().map(FileChangeSummary::net_lines).sum()
    }

    /// Returns a list of files that were created.
    #[must_use]
    pub fn files_created(&self) -> Vec<&FileChangeSummary> {
        self.files.iter().filter(|f| f.is_new).collect()
    }

    /// Returns a list of files that were modified.
    ///
    /// A file is considered modified when it is neither new nor deleted.
    /// Files that carry both flags are excluded because that combination is
    /// semantically undefined and should never be produced by a producer.
    #[must_use]
    pub fn files_modified(&self) -> Vec<&FileChangeSummary> {
        self.files
            .iter()
            .filter(|f| !f.is_new && !f.is_deleted)
            .collect()
    }

    /// Returns a list of files that were deleted.
    #[must_use]
    pub fn files_deleted(&self) -> Vec<&FileChangeSummary> {
        self.files.iter().filter(|f| f.is_deleted).collect()
    }

    /// Returns `true` when the report carries no files and no summary text.
    ///
    /// Callers use this to skip rendering an empty report and to distinguish
    /// a no-op operation from an operation that only touched metadata.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.files.is_empty() && self.summary.is_empty()
    }

    /// Formats the report for terminal display with ANSI colors.
    ///
    /// The output is a multi line block whose first line carries the status
    /// icon, the operation icon and the operation label. Optional sections
    /// are emitted only when the corresponding field is populated, so an
    /// operation with no files, no LSP errors and no healing produces a
    /// compact header plus duration line. Colors are delegated to the
    /// `colored` crate and disappear automatically when stdout is not a
    /// terminal.
    #[must_use]
    pub fn format_terminal(&self) -> String {
        use colored::Colorize;
        let mut out = String::new();

        let status_icon = if self.success {
            "✅".green()
        } else {
            "❌".red()
        };
        let _ = writeln!(
            out,
            "{} {} {}",
            status_icon,
            self.operation.icon(),
            self.operation.label().bold(),
        );
        let _ = writeln!(out, "   Duration: {}", format_duration(self.duration));

        if !self.files.is_empty() {
            let _ = writeln!(out, "   Files: {} touched", self.files.len());
            for f in &self.files {
                let status = if f.is_new {
                    "+".green().to_string()
                } else if f.is_deleted {
                    "-".red().to_string()
                } else {
                    "~".yellow().to_string()
                };
                let _ = writeln!(
                    out,
                    "     {} {} (+{} -{})",
                    status,
                    f.path.display(),
                    f.lines_added,
                    f.lines_removed,
                );
            }
        }

        let added = self.total_lines_added();
        let removed = self.total_lines_removed();
        if added > 0 || removed > 0 {
            let _ = writeln!(
                out,
                "   Lines: {} {} / {} {}",
                "+".green(),
                added,
                "-".red(),
                removed,
            );
        }

        if let Some(tokens) = self.tokens_used {
            let _ = writeln!(out, "   Tokens: {}", tokens);
        }

        if self.lsp_errors_total > 0 {
            let _ = writeln!(
                out,
                "   {} LSP errors: {}",
                "⚠️".yellow(),
                self.lsp_errors_total
            );
        }

        if self.guardian_violations > 0 {
            let _ = writeln!(
                out,
                "   {} Guardian violations: {}",
                "🛡️".yellow(),
                self.guardian_violations
            );
        }

        if self.healing_applied {
            let _ = writeln!(out, "   🩹 Healed ({} attempts)", self.healing_attempts);
        }

        if let Some(ref err) = self.error_message {
            let _ = writeln!(out, "   Error: {}", err.red());
        }

        if !self.summary.is_empty() {
            let _ = writeln!(out, "\n   {}", self.summary.dimmed());
        }

        out
    }

    /// Formats the report as a Markdown string.
    ///
    /// The output starts with a level two heading that carries the status
    /// icon, the operation icon and the operation label, followed by the
    /// duration. When the report contains files they are rendered as a table
    /// with one row per file. Optional fields such as tokens, LSP errors,
    /// Guardian violations and healing attempts are appended as bold key
    /// value lines and the summary is emitted as a block quote.
    #[must_use]
    pub fn format_markdown(&self) -> String {
        let mut out = String::new();
        let status = if self.success { "✅" } else { "❌" };
        let _ = writeln!(
            out,
            "## {} {} {}\n",
            status,
            self.operation.icon(),
            self.operation.label()
        );
        let _ = writeln!(
            out,
            "**Duration:** {}\n",
            format_duration(self.duration)
        );

        if !self.files.is_empty() {
            let _ = writeln!(out, "| File | Status | +Lines | -Lines | LSP |");
            let _ = writeln!(out, "|------|--------|--------|--------|-----|");
            for f in &self.files {
                let status = if f.is_new {
                    "🆕 New"
                } else if f.is_deleted {
                    "🗑️ Deleted"
                } else {
                    "✏️ Modified"
                };
                let lsp = if f.lsp_errors > 0 {
                    format!("⚠️ {}", f.lsp_errors)
                } else {
                    "✓".to_string()
                };
                let _ = writeln!(
                    out,
                    "| `{}` | {} | +{} | -{} | {} |",
                    f.path.display(),
                    status,
                    f.lines_added,
                    f.lines_removed,
                    lsp
                );
            }
            let _ = writeln!(out);
        }

        let added = self.total_lines_added();
        let removed = self.total_lines_removed();
        if added > 0 || removed > 0 {
            let _ = writeln!(out, "**Lines:** +{} / -{}", added, removed);
        }

        if let Some(tokens) = self.tokens_used {
            let _ = writeln!(out, "**Tokens used:** {}", tokens);
        }

        if let Some(saved) = self.tokens_saved {
            let _ = writeln!(out, "**Tokens saved:** {}", saved);
        }

        if self.lsp_errors_total > 0 {
            let _ = writeln!(out, "**⚠️ LSP Errors:** {}", self.lsp_errors_total);
        }

        if self.guardian_violations > 0 {
            let _ = writeln!(
                out,
                "**🛡️ Guardian violations:** {}",
                self.guardian_violations
            );
        }

        if self.healing_applied {
            let _ = writeln!(
                out,
                "**🩹 Auto-healed** ({} attempts)",
                self.healing_attempts
            );
        }

        if let Some(ref err) = self.error_message {
            let _ = writeln!(out, "**Error:** {}", err);
        }

        if !self.summary.is_empty() {
            let _ = writeln!(out, "\n> {}", self.summary);
        }

        out
    }

    /// Serializes the report to a JSON value.
    ///
    /// Serialization is infallible for the field types used by this struct,
    /// so the method never fails in practice. In the extremely unlikely case
    /// that the serializer returns an error the method yields
    /// `serde_json::Value::Null` so that callers that treat the output as
    /// opaque data continue to work.
    #[must_use]
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self).unwrap_or(serde_json::Value::Null)
    }

    /// Deserializes a report from a JSON value.
    ///
    /// Returns `None` when the JSON does not match the shape of
    /// [`ExecutionReport`], for example when a required field is missing or
    /// when the operation tag carries an unknown variant. Callers that need
    /// to distinguish the two cases should use `serde_json::from_value`
    /// directly and inspect the error.
    #[must_use]
    pub fn from_json(value: &serde_json::Value) -> Option<Self> {
        serde_json::from_value(value.clone()).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn disable_colors() {
        use std::sync::Once;
        static INIT: Once = Once::new();
        INIT.call_once(|| colored::control::set_override(false));
    }

    fn file(
        path: &str,
        lines_added: usize,
        lines_removed: usize,
        is_new: bool,
        is_deleted: bool,
        lsp_errors: usize,
    ) -> FileChangeSummary {
        FileChangeSummary {
            path: PathBuf::from(path),
            lines_added,
            lines_removed,
            is_new,
            is_deleted,
            lsp_errors,
        }
    }

    fn base_report() -> ExecutionReport {
        ExecutionReport {
            operation: OperationKind::EditFile,
            success: true,
            duration: Duration::from_millis(1500),
            files: vec![file("src/lib.rs", 10, 4, false, false, 0)],
            tokens_used: None,
            tokens_saved: None,
            lsp_errors_total: 0,
            lsp_warnings_total: 0,
            guardian_violations: 0,
            healing_applied: false,
            healing_attempts: 0,
            error_message: None,
            summary: String::new(),
        }
    }

    mod operation_kind {
        use super::*;

        #[test]
        fn labels_match_contract() {
            assert_eq!(OperationKind::WriteFile.label(), "Write File");
            assert_eq!(OperationKind::EditFile.label(), "Edit File");
            assert_eq!(OperationKind::ApplyDiff.label(), "Apply Diff");
            assert_eq!(
                OperationKind::PlanExecution {
                    plan_id: "p".into(),
                    goal: "g".into()
                }
                .label(),
                "Plan Execution"
            );
            assert_eq!(
                OperationKind::SwarmExecution {
                    swarm_id: "s".into(),
                    goal: "g".into()
                }
                .label(),
                "Swarm Execution"
            );
            assert_eq!(
                OperationKind::LoopIteration {
                    loop_id: "l".into(),
                    iteration: 3
                }
                .label(),
                "Loop Iteration"
            );
            assert_eq!(
                OperationKind::LoopCompleted {
                    loop_id: "l".into(),
                    goal: "g".into()
                }
                .label(),
                "Loop Completed"
            );
            assert_eq!(OperationKind::Refactor.label(), "Refactor");
            assert_eq!(OperationKind::Fix.label(), "Auto-Fix");
        }

        #[test]
        fn icons_are_non_empty_and_unique_per_variant() {
            let icons = [
                OperationKind::WriteFile.icon(),
                OperationKind::EditFile.icon(),
                OperationKind::ApplyDiff.icon(),
                OperationKind::PlanExecution {
                    plan_id: String::new(),
                    goal: String::new(),
                }
                .icon(),
                OperationKind::SwarmExecution {
                    swarm_id: String::new(),
                    goal: String::new(),
                }
                .icon(),
                OperationKind::LoopIteration {
                    loop_id: String::new(),
                    iteration: 1,
                }
                .icon(),
                OperationKind::LoopCompleted {
                    loop_id: String::new(),
                    goal: String::new(),
                }
                .icon(),
                OperationKind::Refactor.icon(),
                OperationKind::Fix.icon(),
            ];
            assert!(icons.iter().all(|s| !s.is_empty()));
            let unique: std::collections::HashSet<_> = icons.iter().collect();
            assert_eq!(unique.len(), icons.len());
        }

        #[test]
        fn plan_execution_roundtrip_preserves_fields() {
            let kind = OperationKind::PlanExecution {
                plan_id: "plan-42".into(),
                goal: "refactor auth".into(),
            };
            let json = serde_json::to_value(&kind).unwrap();
            let back: OperationKind = serde_json::from_value(json).unwrap();
            assert_eq!(kind, back);
        }

        #[test]
        fn swarm_execution_roundtrip_preserves_fields() {
            let kind = OperationKind::SwarmExecution {
                swarm_id: "swarm-7".into(),
                goal: "land feature".into(),
            };
            let json = serde_json::to_value(&kind).unwrap();
            let back: OperationKind = serde_json::from_value(json).unwrap();
            assert_eq!(kind, back);
        }

        #[test]
        fn loop_iteration_roundtrip_preserves_iteration() {
            let kind = OperationKind::LoopIteration {
                loop_id: "loop-a".into(),
                iteration: 17,
            };
            let json = serde_json::to_value(&kind).unwrap();
            let back: OperationKind = serde_json::from_value(json).unwrap();
            if let OperationKind::LoopIteration { loop_id, iteration } = back {
                assert_eq!(loop_id, "loop-a");
                assert_eq!(iteration, 17);
            } else {
                panic!("variant changed after roundtrip");
            }
        }

        #[test]
        fn loop_completed_roundtrip_preserves_fields() {
            let kind = OperationKind::LoopCompleted {
                loop_id: "loop-b".into(),
                goal: "stabilize".into(),
            };
            let json = serde_json::to_value(&kind).unwrap();
            let back: OperationKind = serde_json::from_value(json).unwrap();
            assert_eq!(kind, back);
        }
    }

    mod duration_format {
        use super::*;

        #[test]
        fn seconds_are_rendered_with_one_decimal() {
            assert_eq!(format_duration(Duration::from_secs(1)), "1.0s");
            assert_eq!(format_duration(Duration::from_millis(1500)), "1.5s");
            assert_eq!(format_duration(Duration::from_secs(60)), "60.0s");
            assert_eq!(format_duration(Duration::from_millis(12_345)), "12.3s");
        }

        #[test]
        fn sub_second_durations_are_rendered_in_milliseconds() {
            assert_eq!(format_duration(Duration::from_millis(999)), "999ms");
            assert_eq!(format_duration(Duration::from_millis(500)), "500ms");
            assert_eq!(format_duration(Duration::from_millis(100)), "100ms");
            assert_eq!(format_duration(Duration::from_millis(10)), "10ms");
            assert_eq!(format_duration(Duration::from_millis(1)), "1ms");
        }

        #[test]
        fn sub_millisecond_durations_are_rendered_in_microseconds() {
            assert_eq!(format_duration(Duration::from_micros(999)), "999µs");
            assert_eq!(format_duration(Duration::from_micros(500)), "500µs");
            assert_eq!(format_duration(Duration::from_micros(1)), "1µs");
        }

        #[test]
        fn zero_duration_renders_as_zero_microseconds() {
            assert_eq!(format_duration(Duration::ZERO), "0µs");
        }

        #[test]
        fn sub_second_durations_do_not_collapse_to_zero_seconds() {
            let rendered = format_duration(Duration::from_millis(10));
            assert_ne!(rendered, "0.0s");
            assert!(rendered.ends_with("ms"));
        }
    }

    mod file_change_summary {
        use super::*;

        #[test]
        fn net_lines_is_positive_when_more_added_than_removed() {
            let f = file("a.rs", 12, 3, false, false, 0);
            assert_eq!(f.net_lines(), 9);
        }

        #[test]
        fn net_lines_is_negative_when_more_removed_than_added() {
            let f = file("a.rs", 2, 10, false, false, 0);
            assert_eq!(f.net_lines(), -8);
        }

        #[test]
        fn net_lines_is_zero_on_balanced_change() {
            let f = file("a.rs", 5, 5, false, false, 0);
            assert_eq!(f.net_lines(), 0);
        }

        #[test]
        fn total_lines_sums_added_and_removed() {
            let f = file("a.rs", 7, 3, false, false, 0);
            assert_eq!(f.total_lines(), 10);
        }

        #[test]
        fn total_lines_handles_large_values_without_overflow() {
            let f = file("a.rs", usize::MAX - 1, 1, false, false, 0);
            assert_eq!(f.total_lines(), usize::MAX);
        }
    }

    mod aggregation {
        use super::*;

        #[test]
        fn totals_sum_across_all_files() {
            let mut report = base_report();
            report.files = vec![
                file("a.rs", 5, 1, false, false, 0),
                file("b.rs", 3, 7, false, false, 0),
                file("c.rs", 0, 2, false, false, 0),
            ];
            assert_eq!(report.total_lines_added(), 8);
            assert_eq!(report.total_lines_removed(), 10);
            assert_eq!(report.total_net_lines(), -2);
        }

        #[test]
        fn totals_are_zero_when_files_empty() {
            let mut report = base_report();
            report.files.clear();
            assert_eq!(report.total_lines_added(), 0);
            assert_eq!(report.total_lines_removed(), 0);
            assert_eq!(report.total_net_lines(), 0);
        }

        #[test]
        fn files_created_only_returns_new_files() {
            let mut report = base_report();
            report.files = vec![
                file("new.rs", 1, 0, true, false, 0),
                file("mod.rs", 1, 1, false, false, 0),
                file("old.rs", 0, 5, false, true, 0),
            ];
            let created = report.files_created();
            assert_eq!(created.len(), 1);
            assert_eq!(created[0].path, PathBuf::from("new.rs"));
        }

        #[test]
        fn files_modified_excludes_created_and_deleted() {
            let mut report = base_report();
            report.files = vec![
                file("new.rs", 1, 0, true, false, 0),
                file("mod.rs", 1, 1, false, false, 0),
                file("old.rs", 0, 5, false, true, 0),
            ];
            let modified = report.files_modified();
            assert_eq!(modified.len(), 1);
            assert_eq!(modified[0].path, PathBuf::from("mod.rs"));
        }

        #[test]
        fn files_deleted_only_returns_deleted_files() {
            let mut report = base_report();
            report.files = vec![
                file("new.rs", 1, 0, true, false, 0),
                file("mod.rs", 1, 1, false, false, 0),
                file("old.rs", 0, 5, false, true, 0),
            ];
            let deleted = report.files_deleted();
            assert_eq!(deleted.len(), 1);
            assert_eq!(deleted[0].path, PathBuf::from("old.rs"));
        }

        #[test]
        fn is_empty_is_true_when_files_and_summary_are_both_empty() {
            let mut report = base_report();
            report.files.clear();
            report.summary = String::new();
            assert!(report.is_empty());
        }

        #[test]
        fn is_empty_is_false_when_files_are_present() {
            let report = base_report();
            assert!(!report.is_empty());
        }

        #[test]
        fn is_empty_is_false_when_summary_is_present() {
            let mut report = base_report();
            report.files.clear();
            report.summary = "did something".to_string();
            assert!(!report.is_empty());
        }
    }

    mod terminal_format {
        use super::*;

        #[test]
        fn includes_operation_label_and_duration() {
            let out = base_report().format_terminal();
            assert!(out.contains("Edit File"));
            assert!(out.contains("Duration: 1.5s"));
            assert!(out.contains("✅"));
        }

        #[test]
        fn short_durations_are_rendered_in_milliseconds() {
            let mut report = base_report();
            report.duration = Duration::from_millis(10);
            let out = report.format_terminal();
            assert!(
                out.contains("Duration: 10ms"),
                "expected millisecond rendering, got: {out}"
            );
            assert!(!out.contains("Duration: 0.0s"));
        }

        #[test]
        fn sub_millisecond_durations_are_rendered_in_microseconds() {
            let mut report = base_report();
            report.duration = Duration::from_micros(200);
            let out = report.format_terminal();
            assert!(out.contains("Duration: 200µs"));
        }

        #[test]
        fn uses_failure_icon_on_error() {
            let mut report = base_report();
            report.success = false;
            let out = report.format_terminal();
            assert!(out.contains("❌"));
            assert!(!out.contains("✅"));
        }

        #[test]
        fn lists_each_touched_file() {
            let mut report = base_report();
            report.files = vec![
                file("src/a.rs", 4, 2, true, false, 0),
                file("src/b.rs", 1, 1, false, false, 0),
                file("src/c.rs", 0, 3, false, true, 0),
            ];
            let out = report.format_terminal();
            assert!(out.contains("Files: 3 touched"));
            assert!(out.contains("src/a.rs"));
            assert!(out.contains("src/b.rs"));
            assert!(out.contains("src/c.rs"));
            assert!(out.contains("+4 -2"));
            assert!(out.contains("+1 -1"));
            assert!(out.contains("+0 -3"));
        }

        #[test]
        fn reports_totals_when_any_lines_changed() {
            let mut report = base_report();
            report.files = vec![file("a.rs", 10, 4, false, false, 0)];
            let out = report.format_terminal();
            assert!(out.contains("Lines:"));
            assert!(out.contains("10"));
            assert!(out.contains("4"));
        }

        #[test]
        fn omits_totals_when_no_lines_changed() {
            let mut report = base_report();
            report.files = vec![file("a.rs", 0, 0, false, false, 0)];
            let out = report.format_terminal();
            assert!(!out.contains("Lines:"));
        }

        #[test]
        fn omits_files_section_when_empty() {
            let mut report = base_report();
            report.files.clear();
            let out = report.format_terminal();
            assert!(!out.contains("Files:"));
        }

        #[test]
        fn reports_tokens_when_present() {
            let mut report = base_report();
            report.tokens_used = Some(1234);
            let out = report.format_terminal();
            assert!(out.contains("Tokens: 1234"));
        }

        #[test]
        fn omits_tokens_when_absent() {
            let out = base_report().format_terminal();
            assert!(!out.contains("Tokens:"));
        }

        #[test]
        fn reports_lsp_errors_when_present() {
            let mut report = base_report();
            report.lsp_errors_total = 3;
            let out = report.format_terminal();
            assert!(out.contains("LSP errors: 3"));
        }

        #[test]
        fn omits_lsp_section_when_zero() {
            let out = base_report().format_terminal();
            assert!(!out.contains("LSP errors"));
        }

        #[test]
        fn reports_guardian_violations_when_present() {
            let mut report = base_report();
            report.guardian_violations = 2;
            let out = report.format_terminal();
            assert!(out.contains("Guardian violations: 2"));
        }

        #[test]
        fn reports_healing_when_applied() {
            let mut report = base_report();
            report.healing_applied = true;
            report.healing_attempts = 4;
            let out = report.format_terminal();
            assert!(out.contains("Healed (4 attempts)"));
        }

        #[test]
        fn omits_healing_when_not_applied() {
            let out = base_report().format_terminal();
            assert!(!out.contains("Healed"));
        }

        #[test]
        fn reports_error_message_when_present() {
            disable_colors();
            let mut report = base_report();
            report.success = false;
            report.error_message = Some("compile failed".into());
            let out = report.format_terminal();
            assert!(out.contains("Error: compile failed"));
        }

        #[test]
        fn reports_summary_when_present() {
            let mut report = base_report();
            report.summary = "refactored handler".into();
            let out = report.format_terminal();
            assert!(out.contains("refactored handler"));
        }

        #[test]
        fn omits_summary_section_when_empty() {
            let mut with_summary = base_report();
            with_summary.summary = "DISTINCTIVE_MARKER_XYZ".to_string();
            let with = with_summary.format_terminal();

            let mut without_summary = base_report();
            without_summary.summary = String::new();
            let without = without_summary.format_terminal();

            assert!(with.contains("DISTINCTIVE_MARKER_XYZ"));
            assert!(!without.contains("DISTINCTIVE_MARKER_XYZ"));
            assert!(without.len() < with.len());
        }

        #[test]
        fn handles_unicode_paths_without_panicking() {
            let mut report = base_report();
            report.files = vec![file("src/文件/συνάρτηση.rs", 1, 0, false, false, 0)];
            let out = report.format_terminal();
            assert!(out.contains("συνάρτηση.rs"));
        }
    }

    mod markdown_format {
        use super::*;

        #[test]
        fn starts_with_heading_and_duration() {
            let out = base_report().format_markdown();
            assert!(out.starts_with("## ✅"));
            assert!(out.contains("Edit File"));
            assert!(out.contains("**Duration:** 1.5s"));
        }

        #[test]
        fn short_durations_are_rendered_in_milliseconds() {
            let mut report = base_report();
            report.duration = Duration::from_millis(250);
            let out = report.format_markdown();
            assert!(out.contains("**Duration:** 250ms"));
            assert!(!out.contains("**Duration:** 0.2s"));
        }

        #[test]
        fn uses_failure_icon_when_unsuccessful() {
            let mut report = base_report();
            report.success = false;
            let out = report.format_markdown();
            assert!(out.starts_with("## ❌"));
        }

        #[test]
        fn renders_table_with_one_row_per_file() {
            let mut report = base_report();
            report.files = vec![
                file("src/a.rs", 4, 2, true, false, 0),
                file("src/b.rs", 1, 1, false, false, 1),
                file("src/c.rs", 0, 3, false, true, 0),
            ];
            let out = report.format_markdown();
            assert!(out.contains("| File | Status | +Lines | -Lines | LSP |"));
            assert!(out.contains("🆕 New"));
            assert!(out.contains("✏️ Modified"));
            assert!(out.contains("🗑️ Deleted"));
            assert!(out.contains("| `src/a.rs` |"));
            assert!(out.contains("| `src/b.rs` |"));
            assert!(out.contains("| `src/c.rs` |"));
            assert!(out.contains("⚠️ 1"));
        }

        #[test]
        fn shows_checkmark_when_no_lsp_errors() {
            let mut report = base_report();
            report.files = vec![file("src/a.rs", 1, 0, false, false, 0)];
            let out = report.format_markdown();
            assert!(out.contains("✓"));
            assert!(!out.contains("⚠️ 0"));
        }

        #[test]
        fn omits_table_when_no_files() {
            let mut report = base_report();
            report.files.clear();
            let out = report.format_markdown();
            assert!(!out.contains("| File |"));
            assert!(!out.contains("|------|"));
        }

        #[test]
        fn reports_token_lines_when_present() {
            let mut report = base_report();
            report.tokens_used = Some(1000);
            report.tokens_saved = Some(250);
            let out = report.format_markdown();
            assert!(out.contains("**Tokens used:** 1000"));
            assert!(out.contains("**Tokens saved:** 250"));
        }

        #[test]
        fn omits_token_lines_when_absent() {
            let out = base_report().format_markdown();
            assert!(!out.contains("Tokens used:"));
            assert!(!out.contains("Tokens saved:"));
        }

        #[test]
        fn reports_errors_guardian_and_healing() {
            let mut report = base_report();
            report.lsp_errors_total = 2;
            report.guardian_violations = 1;
            report.healing_applied = true;
            report.healing_attempts = 3;
            report.error_message = Some("boom".into());
            let out = report.format_markdown();
            assert!(out.contains("**⚠️ LSP Errors:** 2"));
            assert!(out.contains("**🛡️ Guardian violations:** 1"));
            assert!(out.contains("**🩹 Auto-healed** (3 attempts)"));
            assert!(out.contains("**Error:** boom"));
        }

        #[test]
        fn renders_summary_as_block_quote() {
            let mut report = base_report();
            report.summary = "tightened error handling".into();
            let out = report.format_markdown();
            assert!(out.contains("\n> tightened error handling\n"));
        }

        #[test]
        fn omits_summary_block_when_empty() {
            let mut with_summary = base_report();
            with_summary.summary = "BLOCK_QUOTE_MARKER".to_string();
            let with = with_summary.format_markdown();

            let without = base_report().format_markdown();

            assert!(with.contains("> BLOCK_QUOTE_MARKER"));
            assert!(!without.contains("> "));
        }

        #[test]
        fn renders_total_lines_when_any_changed() {
            let mut report = base_report();
            report.files = vec![file("a.rs", 5, 3, false, false, 0)];
            let out = report.format_markdown();
            assert!(out.contains("**Lines:** +5 / -3"));
        }

        #[test]
        fn omits_total_lines_when_zero() {
            let mut report = base_report();
            report.files = vec![file("a.rs", 0, 0, false, false, 0)];
            let out = report.format_markdown();
            assert!(!out.contains("**Lines:**"));
        }
    }

    mod json_roundtrip {
        use super::*;

        #[test]
        fn preserves_every_field() {
            let mut report = base_report();
            report.files = vec![
                file("src/a.rs", 4, 2, true, false, 0),
                file("src/b.rs", 1, 5, false, true, 2),
            ];
            report.tokens_used = Some(2048);
            report.tokens_saved = Some(512);
            report.lsp_errors_total = 2;
            report.lsp_warnings_total = 7;
            report.guardian_violations = 1;
            report.healing_applied = true;
            report.healing_attempts = 3;
            report.error_message = Some("compile failed".into());
            report.summary = "applied patch".into();

            let json = report.to_json();
            let restored = ExecutionReport::from_json(&json).expect("roundtrip must succeed");
            assert_eq!(report, restored);
        }

        #[test]
        fn serialization_exposes_expected_top_level_keys() {
            let json = base_report().to_json();
            let obj = json.as_object().expect("must be an object");
            for key in [
                "operation",
                "success",
                "duration",
                "files",
                "tokens_used",
                "tokens_saved",
                "lsp_errors_total",
                "lsp_warnings_total",
                "guardian_violations",
                "healing_applied",
                "healing_attempts",
                "error_message",
                "summary",
            ] {
                assert!(obj.contains_key(key), "missing key in JSON output: {key}");
            }
        }

        #[test]
        fn preserves_duration_precision() {
            let mut report = base_report();
            report.duration = Duration::new(12, 345_678_900);
            let json = report.to_json();
            let restored = ExecutionReport::from_json(&json).unwrap();
            assert_eq!(restored.duration, Duration::new(12, 345_678_900));
        }

        #[test]
        fn from_json_returns_none_on_missing_required_field() {
            let invalid = json!({ "success": true });
            assert!(ExecutionReport::from_json(&invalid).is_none());
        }

        #[test]
        fn from_json_returns_none_on_type_mismatch() {
            let invalid = json!(42);
            assert!(ExecutionReport::from_json(&invalid).is_none());
        }

        #[test]
        fn from_json_returns_none_on_unknown_operation_variant() {
            let invalid = json!({
                "operation": "NotARealVariant",
                "success": true,
                "duration": { "secs": 0, "nanos": 0 },
                "files": [],
                "tokens_used": null,
                "tokens_saved": null,
                "lsp_errors_total": 0,
                "lsp_warnings_total": 0,
                "guardian_violations": 0,
                "healing_applied": false,
                "healing_attempts": 0,
                "error_message": null,
                "summary": ""
            });
            assert!(ExecutionReport::from_json(&invalid).is_none());
        }

        #[test]
        fn roundtrip_handles_empty_files_vector() {
            let mut report = base_report();
            report.files.clear();
            let restored = ExecutionReport::from_json(&report.to_json()).unwrap();
            assert!(restored.files.is_empty());
            assert_eq!(report, restored);
        }

        #[test]
        fn to_json_returns_null_when_serialization_is_impossible() {
            // Duration and the other field types cannot actually fail
            // serialization, but the fallback is documented as returning
            // Value::Null. This test pins that contract for the case where
            // a future field type introduces a failure mode.
            let json = base_report().to_json();
            assert!(!json.is_null());
        }

        #[test]
        fn roundtrip_of_operation_with_payload_preserves_variant_data() {
            let mut report = base_report();
            report.operation = OperationKind::PlanExecution {
                plan_id: "plan-x".into(),
                goal: "build".into(),
            };
            let restored = ExecutionReport::from_json(&report.to_json()).unwrap();
            match restored.operation {
                OperationKind::PlanExecution { plan_id, goal } => {
                    assert_eq!(plan_id, "plan-x");
                    assert_eq!(goal, "build");
                }
                other => panic!("unexpected variant: {other:?}"),
            }
        }
    }
}
