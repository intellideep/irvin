//! Merge engine for combining changes from multiple agents.
//!
//! The merger receives the set of file changes produced by every agent in a
//! swarm run and combines them into a single coherent patch. When two or
//! more agents touch the same file, the engine inspects the line regions
//! described by each unified diff hunk: non-overlapping regions are merged
//! into a combined diff, while overlapping regions are reported as
//! conflicts for the orchestrator to handle.
//!
//! Three resolution strategies are available. `Strict` treats any
//! multi-agent touch as a conflict and is the safest option when the
//! orchestrator wants to review every decision. `LineRegions` performs
//! hunk-level overlap detection and only reports conflicts when two
//! agents actually edit the same lines. `LastWriterWins` discards all
//! but one agent's changes and is useful as a fallback when the
//! orchestrator needs a deterministic resolution regardless of semantic
//! correctness.

use std::collections::HashMap;
use std::path::PathBuf;

use anyhow::Result;
use tracing::{debug, info, warn};

use super::types::{FileChange, MergeConflict, MergeResult};

/// Merge engine for swarm agent outputs.
///
/// The engine is cheap to construct and holds no state beyond the chosen
/// resolution strategy, so callers typically create one per orchestration
/// run rather than sharing a single instance across runs.
#[derive(Debug)]
pub struct Merger {
    strategy: MergeStrategy,
}

/// Strategy for resolving overlapping edits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeStrategy {
    /// Treat any file touched by more than one agent as a conflict.
    Strict,
    /// Merge non-overlapping line regions and report conflicts only when
    /// two agents edit the same lines.
    LineRegions,
    /// Discard all but the change from the agent with the lexicographically
    /// highest ID. Deterministic but ignores semantic correctness.
    LastWriterWins,
}

impl Default for MergeStrategy {
    fn default() -> Self {
        Self::LineRegions
    }
}

impl Merger {
    /// Create a new merger with the default `LineRegions` strategy.
    #[must_use]
    pub fn new() -> Self {
        Self {
            strategy: MergeStrategy::default(),
        }
    }

    /// Create a merger with a specific resolution strategy.
    #[must_use]
    pub fn with_strategy(strategy: MergeStrategy) -> Self {
        Self { strategy }
    }

    /// Merge all file changes produced by the swarm agents.
    ///
    /// Changes are first grouped by file path. Files touched by a single
    /// agent are accepted as-is. Files touched by multiple agents are
    /// resolved according to the configured strategy: `Strict` always
    /// produces a conflict, `LastWriterWins` picks one agent's change,
    /// and `LineRegions` performs hunk-level overlap detection. The
    /// returned `MergeResult` carries both the successfully merged
    /// changes and any conflicts that need human intervention.
    pub fn merge(&self, changes: Vec<FileChange>) -> Result<MergeResult> {
        info!("Merging {} file changes from swarm agents", changes.len());

        let mut by_path: HashMap<PathBuf, Vec<FileChange>> = HashMap::new();
        for change in changes {
            by_path.entry(change.path.clone()).or_default().push(change);
        }

        let mut merged = Vec::new();
        let mut conflicts = Vec::new();

        for (path, file_changes) in by_path {
            if file_changes.len() == 1 {
                merged.push(file_changes.into_iter().next().expect(
                    "file_changes is non-empty because it was inserted by the grouping loop",
                ));
                continue;
            }

            match self.merge_file(&path, file_changes) {
                Ok(merged_change) => {
                    debug!("File {} merged cleanly", path.display());
                    merged.push(merged_change);
                }
                Err(conflict) => {
                    warn!(
                        "File {} has conflict between agents {} and {}",
                        path.display(),
                        conflict.agent_a,
                        conflict.agent_b
                    );
                    conflicts.push(conflict);
                }
            }
        }

        let clean = conflicts.is_empty();
        info!(
            "Merge result: {} merged, {} conflicts",
            merged.len(),
            conflicts.len()
        );

        if clean {
            Ok(MergeResult::clean(merged))
        } else {
            Ok(MergeResult::with_conflicts(merged, conflicts))
        }
    }

    /// Count the number of added and removed lines in a unified diff.
    ///
    /// Lines starting with `+` (excluding the `+++` file header) are
    /// counted as additions, and lines starting with `-` (excluding the
    /// `---` file header) are counted as removals. Context lines and
    /// hunk headers are ignored.
    pub fn count_diff_lines_static(diff: &str) -> (usize, usize) {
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

    /// Attempt to merge changes to a single file from multiple agents.
    fn merge_file(
        &self,
        path: &PathBuf,
        changes: Vec<FileChange>,
    ) -> std::result::Result<FileChange, MergeConflict> {
        debug_assert!(
            changes.len() >= 2,
            "merge_file requires at least two changes for the same file"
        );

        match self.strategy {
            MergeStrategy::Strict => {
                return Err(self.build_conflict(path, &changes));
            }
            MergeStrategy::LastWriterWins => {
                let winner = changes
                    .into_iter()
                    .max_by(|a, b| a.agent_id.cmp(&b.agent_id))
                    .expect("changes is non-empty because len >= 2 was asserted above");
                return Ok(winner);
            }
            MergeStrategy::LineRegions => {}
        }

        let mut all_hunks: Vec<(String, HunkRegion)> = Vec::new();
        for change in &changes {
            for hunk in Self::parse_hunks(&change.diff) {
                all_hunks.push((change.agent_id.clone(), hunk));
            }
        }

        for i in 0..all_hunks.len() {
            for j in (i + 1)..all_hunks.len() {
                let (agent_a, hunk_a) = &all_hunks[i];
                let (agent_b, hunk_b) = &all_hunks[j];

                if agent_a != agent_b && hunk_a.overlaps(hunk_b) {
                    return Err(MergeConflict {
                        file_path: path.clone(),
                        agent_a: agent_a.clone(),
                        agent_b: agent_b.clone(),
                        conflict_lines: hunk_a.overlap_lines(hunk_b),
                        conflict_markers: Self::build_conflict_markers(
                            agent_a, agent_b, &changes,
                        ),
                    });
                }
            }
        }

        let mut combined_diff = String::new();
        combined_diff.push_str(&format!("--- a/{}\n", path.display()));
        combined_diff.push_str(&format!("+++ b/{}\n", path.display()));
        for change in &changes {
            for line in change.diff.lines().skip(2) {
                combined_diff.push_str(line);
                combined_diff.push('\n');
            }
        }

        let total_added: usize = changes.iter().map(|c| c.lines_added).sum();
        let total_removed: usize = changes.iter().map(|c| c.lines_removed).sum();
        let combined_agent = changes
            .iter()
            .map(|c| c.agent_id.as_str())
            .collect::<Vec<_>>()
            .join("+");

        Ok(FileChange {
            path: path.clone(),
            diff: combined_diff,
            agent_id: combined_agent,
            lines_added: total_added,
            lines_removed: total_removed,
            is_creation: false,
        })
    }

    /// Build a generic conflict from a set of changes.
    fn build_conflict(&self, path: &PathBuf, changes: &[FileChange]) -> MergeConflict {
        let agent_a = changes[0].agent_id.clone();
        let agent_b = changes[1].agent_id.clone();
        MergeConflict {
            file_path: path.clone(),
            agent_a: agent_a.clone(),
            agent_b: agent_b.clone(),
            conflict_lines: Vec::new(),
            conflict_markers: Self::build_conflict_markers(&agent_a, &agent_b, changes),
        }
    }

    /// Build git-style conflict markers from two agents' changes.
    ///
    /// The output follows the standard `<<<<<<<` / `=======` / `>>>>>>>`
    /// format used by git, with agent IDs as branch labels so the
    /// orchestrator can identify which side produced which version.
    fn build_conflict_markers(
        agent_a: &str,
        agent_b: &str,
        changes: &[FileChange],
    ) -> String {
        let mut out = String::new();
        out.push_str(&format!("<<<<<<< {}\n", agent_a));
        if let Some(c) = changes.iter().find(|c| c.agent_id == agent_a) {
            out.push_str(&c.diff);
        }
        out.push_str("=======\n");
        if let Some(c) = changes.iter().find(|c| c.agent_id == agent_b) {
            out.push_str(&c.diff);
        }
        out.push_str(&format!(">>>>>>> {}\n", agent_b));
        out
    }

    /// Parse unified diff hunks from a diff string.
    fn parse_hunks(diff: &str) -> Vec<HunkRegion> {
        diff.lines()
            .filter(|line| line.starts_with("@@"))
            .filter_map(Self::parse_hunk_header)
            .collect()
    }

    /// Parse a hunk header line like `@@ -10,5 +10,7 @@`.
    fn parse_hunk_header(line: &str) -> Option<HunkRegion> {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 3 {
            return None;
        }

        // Validate the old range too so malformed headers (e.g. `-10,abc`) are rejected.
        let _old_range = Self::parse_range(parts[1].trim_start_matches('-'))?;
        let new_range = Self::parse_range(parts[2].trim_start_matches('+'))?;
        Some(HunkRegion {
            new_start: new_range.0,
            new_count: new_range.1,
        })
    }

    /// Parse a range string like `10,5` into `(start, count)`.
    ///
    /// A bare number without a comma is treated as a single-line range
    /// with count 1, matching the unified diff convention where `@@ -10
    /// +10 @@` means one line at position 10.
    fn parse_range(s: &str) -> Option<(usize, usize)> {
        let parts: Vec<&str> = s.split(',').collect();
        match parts.len() {
            1 => parts[0].parse().ok().map(|start| (start, 1)),
            2 => {
                let start = parts[0].parse().ok()?;
                let count = parts[1].parse().ok()?;
                Some((start, count))
            }
            _ => None,
        }
    }
}

/// A region in a file described by a unified diff hunk.
///
/// Both old-side and new-side coordinates are stored, but overlap
/// detection operates exclusively on the new-side range because that is
/// the coordinate space the merged file will live in.
#[derive(Debug, Clone, Copy)]
struct HunkRegion {
    new_start: usize,
    new_count: usize,
}

impl HunkRegion {
    /// Check if two hunk regions overlap in the new file.
    fn overlaps(&self, other: &Self) -> bool {
        let self_end = self.new_start + self.new_count;
        let other_end = other.new_start + other.new_count;
        self.new_start < other_end && other.new_start < self_end
    }

    /// Return the list of line numbers where the two regions overlap.
    fn overlap_lines(&self, other: &Self) -> Vec<usize> {
        let start = self.new_start.max(other.new_start);
        let self_end = self.new_start + self.new_count;
        let other_end = other.new_start + other.new_count;
        let end = self_end.min(other_end);

        if start >= end {
            return Vec::new();
        }

        (start..end).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_change(agent: &str, path: &str, diff: &str) -> FileChange {
        let (added, removed) = Merger::count_diff_lines_static(diff);
        FileChange {
            path: PathBuf::from(path),
            diff: diff.to_string(),
            agent_id: agent.to_string(),
            lines_added: added,
            lines_removed: removed,
            is_creation: false,
        }
    }

    fn make_creation_change(agent: &str, path: &str, diff: &str) -> FileChange {
        let (added, removed) = Merger::count_diff_lines_static(diff);
        FileChange {
            path: PathBuf::from(path),
            diff: diff.to_string(),
            agent_id: agent.to_string(),
            lines_added: added,
            lines_removed: removed,
            is_creation: true,
        }
    }

    #[test]
    fn merge_returns_empty_result_for_no_changes() {
        let merger = Merger::new();
        let result = merger.merge(Vec::new()).unwrap();
        assert!(result.clean);
        assert!(result.merged_changes.is_empty());
        assert!(result.conflicts.is_empty());
    }

    #[test]
    fn merge_accepts_single_agent_change_directly() {
        let merger = Merger::new();
        let changes = vec![make_change(
            "agent-1",
            "src/main.rs",
            "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1,2 +1,2 @@\n-old\n+new\n",
        )];
        let result = merger.merge(changes).unwrap();
        assert!(result.clean);
        assert_eq!(result.merged_changes.len(), 1);
        assert_eq!(result.merged_changes[0].agent_id, "agent-1");
    }

    #[test]
    fn merge_handles_two_agents_on_different_files() {
        let merger = Merger::new();
        let changes = vec![
            make_change(
                "agent-1",
                "src/main.rs",
                "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1,1 +1,1 @@\n-old\n+new\n",
            ),
            make_change(
                "agent-2",
                "src/lib.rs",
                "--- a/src/lib.rs\n+++ b/src/lib.rs\n@@ -1,1 +1,1 @@\n-old\n+new\n",
            ),
        ];
        let result = merger.merge(changes).unwrap();
        assert!(result.clean);
        assert_eq!(result.merged_changes.len(), 2);
    }

    #[test]
    fn merge_combines_non_overlapping_hunks_from_two_agents() {
        let merger = Merger::new();
        let changes = vec![
            make_change(
                "agent-1",
                "src/main.rs",
                "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1,1 +1,1 @@\n-old1\n+new1\n",
            ),
            make_change(
                "agent-2",
                "src/main.rs",
                "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -10,1 +10,1 @@\n-old2\n+new2\n",
            ),
        ];
        let result = merger.merge(changes).unwrap();
        assert!(result.clean);
        assert_eq!(result.merged_changes.len(), 1);
        let merged = &result.merged_changes[0];
        assert!(merged.agent_id.contains("agent-1"));
        assert!(merged.agent_id.contains("agent-2"));
        assert_eq!(merged.lines_added, 2);
        assert_eq!(merged.lines_removed, 2);
    }

    #[test]
    fn merge_reports_conflict_for_overlapping_hunks() {
        let merger = Merger::new();
        let changes = vec![
            make_change(
                "agent-1",
                "src/main.rs",
                "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -5,3 +5,3 @@\n-old\n+new1\n",
            ),
            make_change(
                "agent-2",
                "src/main.rs",
                "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -6,3 +6,3 @@\n-old\n+new2\n",
            ),
        ];
        let result = merger.merge(changes).unwrap();
        assert!(!result.clean);
        assert_eq!(result.conflicts.len(), 1);
        assert_eq!(result.conflicts[0].agent_a, "agent-1");
        assert_eq!(result.conflicts[0].agent_b, "agent-2");
        assert!(!result.conflicts[0].conflict_lines.is_empty());
    }

    #[test]
    fn strict_strategy_conflicts_on_any_multi_agent_touch() {
        let merger = Merger::with_strategy(MergeStrategy::Strict);
        let changes = vec![
            make_change(
                "agent-1",
                "src/main.rs",
                "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1,1 +1,1 @@\n-old\n+new1\n",
            ),
            make_change(
                "agent-2",
                "src/main.rs",
                "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -10,1 +10,1 @@\n-old\n+new2\n",
            ),
        ];
        let result = merger.merge(changes).unwrap();
        assert!(!result.clean);
        assert_eq!(result.conflicts.len(), 1);
    }

    #[test]
    fn last_writer_wins_picks_lexicographically_highest_agent() {
        let merger = Merger::with_strategy(MergeStrategy::LastWriterWins);
        let changes = vec![
            make_change(
                "agent-alpha",
                "src/main.rs",
                "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1,1 +1,1 @@\n-old\n+alpha\n",
            ),
            make_change(
                "agent-zeta",
                "src/main.rs",
                "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1,1 +1,1 @@\n-old\n+zeta\n",
            ),
        ];
        let result = merger.merge(changes).unwrap();
        assert!(result.clean);
        assert_eq!(result.merged_changes.len(), 1);
        assert_eq!(result.merged_changes[0].agent_id, "agent-zeta");
        assert!(result.merged_changes[0].diff.contains("+zeta"));
    }

    #[test]
    fn count_diff_lines_ignores_headers_and_context() {
        let diff = "\
--- a/test.rs\n\
+++ b/test.rs\n\
@@ -1,3 +1,3 @@\n\
 context line\n\
-old line\n\
+new line\n\
 another context\n";
        let (added, removed) = Merger::count_diff_lines_static(diff);
        assert_eq!(added, 1);
        assert_eq!(removed, 1);
    }

    #[test]
    fn count_diff_lines_handles_empty_diff() {
        let (added, removed) = Merger::count_diff_lines_static("");
        assert_eq!(added, 0);
        assert_eq!(removed, 0);
    }

    #[test]
    fn count_diff_lines_handles_multiple_hunks() {
        let diff = "\
--- a/test.rs\n\
+++ b/test.rs\n\
@@ -1,2 +1,2 @@\n\
-old1\n\
+new1\n\
@@ -10,2 +10,2 @@\n\
-old2\n\
+new2\n";
        let (added, removed) = Merger::count_diff_lines_static(diff);
        assert_eq!(added, 2);
        assert_eq!(removed, 2);
    }

    #[test]
    fn hunk_region_detects_non_overlapping_ranges() {
        let a = HunkRegion {
            new_start: 1,
            new_count: 3,
        };
        let b = HunkRegion {
            new_start: 10,
            new_count: 3,
        };
        assert!(!a.overlaps(&b));
        assert!(!b.overlaps(&a));
    }

    #[test]
    fn hunk_region_detects_overlapping_ranges() {
        let a = HunkRegion {
            new_start: 1,
            new_count: 3,
        };
        let c = HunkRegion {
            new_start: 2,
            new_count: 3,
        };
        assert!(a.overlaps(&c));
        assert!(c.overlaps(&a));
    }

    #[test]
    fn hunk_region_detects_adjacent_non_overlapping_ranges() {
        let a = HunkRegion {
            new_start: 1,
            new_count: 3,
        };
        let b = HunkRegion {
            new_start: 4,
            new_count: 3,
        };
        assert!(!a.overlaps(&b));
    }

    #[test]
    fn overlap_lines_returns_correct_range() {
        let a = HunkRegion {
            new_start: 1,
            new_count: 5,
        };
        let b = HunkRegion {
            new_start: 3,
            new_count: 5,
        };
        let lines = a.overlap_lines(&b);
        assert_eq!(lines, vec![3, 4, 5]);
    }

    #[test]
    fn overlap_lines_returns_empty_for_non_overlapping() {
        let a = HunkRegion {
            new_start: 1,
            new_count: 3,
        };
        let b = HunkRegion {
            new_start: 10,
            new_count: 3,
        };
        let lines = a.overlap_lines(&b);
        assert!(lines.is_empty());
    }

    #[test]
    fn parse_hunk_header_extracts_all_four_values() {
        let hunk = Merger::parse_hunk_header("@@ -10,5 +10,7 @@");
        assert!(hunk.is_some());
        let h = hunk.unwrap();
        assert_eq!(h.new_start, 10);
        assert_eq!(h.new_count, 7);
    }

    #[test]
    fn parse_hunk_header_handles_trailing_context() {
        let hunk = Merger::parse_hunk_header("@@ -1,3 +1,4 @@ fn main() {");
        assert!(hunk.is_some());
        let h = hunk.unwrap();
        assert_eq!(h.new_start, 1);
        assert_eq!(h.new_count, 4);
    }

    #[test]
    fn parse_hunk_header_returns_none_for_malformed_input() {
        // "@@ -10 +10 @@" is spec-compliant (implicit count of 1), so use genuinely malformed inputs.
        assert!(Merger::parse_hunk_header("@@ -10,abc +10,5 @@").is_none());
        assert!(Merger::parse_hunk_header("@@ invalid @@").is_none());
        assert!(Merger::parse_hunk_header("@@ -10,5 @@").is_none());
        assert!(Merger::parse_hunk_header("not a hunk").is_none());
        assert!(Merger::parse_hunk_header("@@").is_none());
    }

    #[test]
    fn parse_range_handles_single_line() {
        assert_eq!(Merger::parse_range("10"), Some((10, 1)));
    }

    #[test]
    fn parse_range_handles_start_and_count() {
        assert_eq!(Merger::parse_range("10,5"), Some((10, 5)));
    }

    #[test]
    fn parse_range_returns_none_for_invalid_input() {
        assert!(Merger::parse_range("abc").is_none());
        assert!(Merger::parse_range("10,abc").is_none());
        assert!(Merger::parse_range("10,5,3").is_none());
    }

    #[test]
    fn parse_hunks_extracts_multiple_hunks() {
        let diff = "\
--- a/test.rs\n\
+++ b/test.rs\n\
@@ -1,3 +1,3 @@\n\
-old1\n\
+new1\n\
@@ -10,2 +10,2 @@\n\
-old2\n\
+new2\n";
        let hunks = Merger::parse_hunks(diff);
        assert_eq!(hunks.len(), 2);
    }

    #[test]
    fn build_conflict_markers_uses_agent_ids_as_labels() {
        let changes = vec![
            make_change(
                "agent-1",
                "src/main.rs",
                "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1,1 +1,1 @@\n-old\n+new1\n",
            ),
            make_change(
                "agent-2",
                "src/main.rs",
                "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1,1 +1,1 @@\n-old\n+new2\n",
            ),
        ];
        let markers = Merger::build_conflict_markers("agent-1", "agent-2", &changes);
        assert!(markers.contains("<<<<<<< agent-1"));
        assert!(markers.contains(">>>>>>> agent-2"));
        assert!(markers.contains("======="));
        assert!(markers.contains("+new1"));
        assert!(markers.contains("+new2"));
    }

    #[test]
    fn merged_change_preserves_is_creation_flag() {
        let merger = Merger::new();
        let changes = vec![make_creation_change(
            "agent-1",
            "src/new_file.rs",
            "--- /dev/null\n+++ b/src/new_file.rs\n@@ -0,0 +1,3 @@\n+line1\n+line2\n+line3\n",
        )];
        let result = merger.merge(changes).unwrap();
        assert!(result.clean);
        assert_eq!(result.merged_changes.len(), 1);
        assert!(result.merged_changes[0].is_creation);
    }

    #[test]
    fn merged_combined_change_clears_is_creation_flag() {
        let merger = Merger::new();
        let changes = vec![
            make_change(
                "agent-1",
                "src/main.rs",
                "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1,1 +1,1 @@\n-old1\n+new1\n",
            ),
            make_change(
                "agent-2",
                "src/main.rs",
                "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -10,1 +10,1 @@\n-old2\n+new2\n",
            ),
        ];
        let result = merger.merge(changes).unwrap();
        assert!(result.clean);
        assert!(!result.merged_changes[0].is_creation);
    }

    #[test]
    fn merge_handles_three_agents_on_same_file() {
        let merger = Merger::new();
        let changes = vec![
            make_change(
                "agent-1",
                "src/main.rs",
                "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1,1 +1,1 @@\n-old1\n+new1\n",
            ),
            make_change(
                "agent-2",
                "src/main.rs",
                "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -10,1 +10,1 @@\n-old2\n+new2\n",
            ),
            make_change(
                "agent-3",
                "src/main.rs",
                "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -20,1 +20,1 @@\n-old3\n+new3\n",
            ),
        ];
        let result = merger.merge(changes).unwrap();
        assert!(result.clean);
        assert_eq!(result.merged_changes.len(), 1);
        let merged = &result.merged_changes[0];
        assert!(merged.agent_id.contains("agent-1"));
        assert!(merged.agent_id.contains("agent-2"));
        assert!(merged.agent_id.contains("agent-3"));
        assert_eq!(merged.lines_added, 3);
        assert_eq!(merged.lines_removed, 3);
    }

    #[test]
    fn merge_reports_conflict_when_any_pair_overlaps() {
        let merger = Merger::new();
        let changes = vec![
            make_change(
                "agent-1",
                "src/main.rs",
                "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1,1 +1,1 @@\n-old1\n+new1\n",
            ),
            make_change(
                "agent-2",
                "src/main.rs",
                "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -10,1 +10,1 @@\n-old2\n+new2\n",
            ),
            make_change(
                "agent-3",
                "src/main.rs",
                "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -9,3 +9,3 @@\n-old3\n+new3\n",
            ),
        ];
        let result = merger.merge(changes).unwrap();
        assert!(!result.clean);
        assert!(result.conflicts.len() >= 1);
    }

    #[test]
    fn default_strategy_is_line_regions() {
        assert_eq!(MergeStrategy::default(), MergeStrategy::LineRegions);
    }

    #[test]
    fn merger_default_uses_line_regions_strategy() {
        let merger = Merger::new();
        let changes = vec![
            make_change(
                "agent-1",
                "src/main.rs",
                "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -1,1 +1,1 @@\n-old\n+new1\n",
            ),
            make_change(
                "agent-2",
                "src/main.rs",
                "--- a/src/main.rs\n+++ b/src/main.rs\n@@ -10,1 +10,1 @@\n-old\n+new2\n",
            ),
        ];
        let result = merger.merge(changes).unwrap();
        assert!(result.clean);
    }
}
