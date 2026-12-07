//! Index management for the change log.
//!
//! The change index keeps a single Markdown file that lists every change
//! record in reverse chronological order, with links pointing at the
//! directory that holds the full documentation for each change. The
//! subsystem exposes helpers to append a new record, to list the
//! directories that already exist on disk, and to trim the oldest
//! entries when the configured limit is exceeded.

use super::types::ChangeRecord;
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use tokio::fs;
use tracing::{debug, info, warn};

/// Manages the `index.md` file in the change log directory.
///
/// The index is stored as a Markdown table with one row per change and
/// links to the matching directory. The struct keeps the path of the
/// index file and the maximum number of entries that the index is
/// allowed to hold.
#[derive(Debug)]
pub struct ChangeIndex {
    /// Path to the index.md file.
    index_path: PathBuf,
    /// Maximum number of entries to keep.
    max_entries: usize,
}

impl ChangeIndex {
    /// Create a new index manager rooted at the given base directory.
    ///
    /// The index file lives at `<base_dir>/index.md` and `max_entries`
    /// caps the number of rows kept in the table. When the limit is
    /// exceeded the oldest entries are dropped on the next insertion.
    #[must_use]
    pub fn new(base_dir: &Path, max_entries: usize) -> Self {
        Self {
            index_path: base_dir.join("index.md"),
            max_entries,
        }
    }

    /// Add a new entry to the index.
    ///
    /// The method reads the rows that already exist on disk, prepends
    /// the new entry and writes the result back to the index file.
    /// When the number of rows would exceed `max_entries` the oldest
    /// ones are truncated. A limit of zero writes an empty index that
    /// only contains the header, which gives callers a way to disable
    /// the history without removing the file.
    pub async fn add_entry(&self, record: &ChangeRecord, dir_name: &str) -> Result<()> {
        if self.max_entries == 0 {
            self.write_index(&[]).await?;
            info!("Index updated: 0 entries (max: 0)");
            return Ok(());
        }

        let existing_entries = self.read_entries().await?;

        // Build the new entry line.
        let entry = Self::format_entry(record, dir_name);

        // Prepend the new entry and keep at most max_entries rows.
        let take_count = self.max_entries - 1;
        let mut entries = Vec::with_capacity(existing_entries.len().min(take_count) + 1);
        entries.push(entry);
        entries.extend(existing_entries.into_iter().take(take_count));

        self.write_index(&entries).await?;

        info!(
            "Index updated: {} entries (max: {})",
            entries.len(),
            self.max_entries
        );
        Ok(())
    }

    /// Read the existing entries from the index file.
    ///
    /// Returns the raw Markdown table rows in the order in which they
    /// appear in the file, without the header line and without the
    /// separator line. When the file does not exist an empty vector is
    /// returned so callers can treat the missing file as an empty
    /// history.
    async fn read_entries(&self) -> Result<Vec<String>> {
        if !self.index_path.exists() {
            return Ok(Vec::new());
        }

        let content = fs::read_to_string(&self.index_path)
            .await
            .with_context(|| format!("Failed to read index: {:?}", self.index_path))?;

        // Parse entries from the Markdown table.
        let entries: Vec<String> = content
            .lines()
            .filter(|line| {
                if !line.starts_with('|') || line.contains("---") {
                    return false;
                }
                let first_col = line.split('|').nth(1).map(str::trim).unwrap_or("");
                first_col != "Timestamp"
            })
            .map(String::from)
            .collect();

        Ok(entries)
    }

    /// Write the complete index file from the given rows.
    ///
    /// The file always begins with a fixed header that reports the
    /// number of rows and the configured limit, followed by the table
    /// header, the rows themselves and a short footer. The parent
    /// directory is created when it does not exist.
    async fn write_index(&self, entries: &[String]) -> Result<()> {
        let mut content = String::with_capacity(entries.len() * 200 + 500);

        content.push_str("# Irvin Change Log\n\n");
        content.push_str("Automated documentation of all significant changes made by Irvin.\n\n");
        content.push_str(&format!(
            "**Total entries**: {} (max: {})\n\n",
            entries.len(),
            self.max_entries
        ));
        content.push_str("## Change History\n\n");
        content.push_str("| Timestamp | Command | Actor | Files | Risk | Goal |\n");
        content.push_str("|-----------|---------|-------|-------|------|------|\n");

        for entry in entries {
            content.push_str(entry);
            content.push('\n');
        }

        content.push_str("\n---\n\n");
        content.push_str("*Generated automatically by Irvin Change Logger.*\n");

        if let Some(parent) = self.index_path.parent() {
            fs::create_dir_all(parent)
                .await
                .with_context(|| format!("Failed to create directory: {:?}", parent))?;
        }

        fs::write(&self.index_path, content)
            .await
            .with_context(|| format!("Failed to write index: {:?}", self.index_path))?;

        debug!("Index written with {} entries", entries.len());
        Ok(())
    }

    /// Format a single index entry as a Markdown table row.
    ///
    /// The goal is truncated to fifty characters and an ellipsis is
    /// appended only when the original text was longer. Truncation is
    /// performed on Unicode scalar values so multi byte characters are
    /// never split. A missing goal is rendered as a single dash.
    fn format_entry(record: &ChangeRecord, dir_name: &str) -> String {
        let meta = &record.metadata;
        let goal_raw = meta.goal.as_deref().unwrap_or("-");
        let goal_truncated: String = goal_raw.chars().take(50).collect();
        let goal_display = if goal_raw.chars().count() > 50 {
            format!("{}...", goal_truncated)
        } else {
            goal_truncated
        };
        let goal_escaped = goal_display.replace('\\', "\\\\").replace('|', "\\|");

        format!(
            "| [{}]({}/) | {} {} | `{}` | {} | {} {} | {} |",
            meta.timestamp_iso,
            dir_name,
            meta.command.icon(),
            meta.command.label(),
            meta.actor.label(),
            meta.files_modified_count,
            meta.risk_level.icon(),
            meta.risk_level,
            goal_escaped
        )
    }

    /// List the change directories that exist next to the index file.
    ///
    /// The directories are sorted by name in descending order, which
    /// matches the timestamp prefix used by the writer and therefore
    /// yields the newest entry first.
    pub async fn list_entries(&self) -> Result<Vec<String>> {
        let base_dir = self
            .index_path
            .parent()
            .unwrap_or_else(|| Path::new("."));

        if !base_dir.exists() {
            return Ok(Vec::new());
        }

        let mut entries = Vec::new();
        let mut read_dir = fs::read_dir(base_dir)
            .await
            .context("Failed to read change log directory")?;

        while let Some(entry) = read_dir.next_entry().await? {
            let name = entry.file_name().to_string_lossy().to_string();
            if entry.file_type().await?.is_dir() && name != "." && name != ".." {
                entries.push(name);
            }
        }

        // Sort by timestamp prefix in descending order (newest first).
        entries.sort_by(|a, b| b.cmp(a));
        Ok(entries)
    }

    /// Remove the oldest entries so the directory respects the limit.
    ///
    /// The directories that exceed `max_entries` are removed from disk
    /// and their rows are dropped from the index file. The matching
    /// between a removed directory and a table row is done against the
    /// Markdown link `](dir_name/)` rather than a plain substring, so
    /// a directory whose name is a prefix of another one does not
    /// cause the longer entry to be removed by mistake. The function
    /// returns the list of directory names that were deleted.
    pub async fn enforce_limit(&self) -> Result<Vec<String>> {
        let entries = self.list_entries().await?;
        if entries.len() <= self.max_entries {
            return Ok(Vec::new());
        }

        let to_remove = &entries[self.max_entries..];
        let mut removed = Vec::new();

        for dir_name in to_remove {
            let dir_path = self
                .index_path
                .parent()
                .unwrap_or_else(|| Path::new("."))
                .join(dir_name);
            if dir_path.exists() {
                if let Err(e) = fs::remove_dir_all(&dir_path).await {
                    warn!("Failed to remove old entry {:?}: {}", dir_path, e);
                } else {
                    removed.push(dir_name.clone());
                    debug!("Removed old change entry: {}", dir_name);
                }
            }
        }

        if !removed.is_empty() {
            info!(
                "Enforced change log limit: removed {} old entries",
                removed.len()
            );
            // Rebuild the index without the rows that referenced the
            // directories that were just removed. The match is precise
            // so a prefix relationship between two directory names does
            // not drop an unrelated row.
            let remaining_entries = self.read_entries().await?;
            let filtered: Vec<String> = remaining_entries
                .into_iter()
                .filter(|e| {
                    !removed
                        .iter()
                        .any(|r| e.contains(&format!("]({}/)", r)))
                })
                .collect();
            self.write_index(&filtered).await?;
        }

        Ok(removed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::*;
    use tempfile::TempDir;

    fn make_test_record(goal: &str) -> ChangeRecord {
        ChangeRecord {
            metadata: ChangeMetadata {
                change_id: uuid::Uuid::new_v4().to_string(),
                timestamp: 1_700_000_000,
                timestamp_iso: "2023-11-14T22:13:20Z".to_string(),
                actor: ChangeActor::User,
                command: ChangeCommand::Edit,
                exit_code: 0,
                success: true,
                duration_ms: 1000,
                files_changed: vec!["test.rs".to_string()],
                symbols_changed: vec![],
                goal: Some(goal.to_string()),
                spec_id: None,
                risk_level: RiskLevel::Low,
                files_modified_count: 1,
                total_lines_added: 5,
                total_lines_removed: 2,
                is_trivial: true,
            },
            file_changes: vec![],
            impact_analysis: ImpactAnalysis::default(),
            narrative: None,
            design_context: None,
            full_diff: None,
        }
    }

    fn make_record_without_goal() -> ChangeRecord {
        let mut record = make_test_record("placeholder");
        record.metadata.goal = None;
        record
    }

    #[tokio::test]
    async fn add_entry_creates_the_index_file() {
        let tmp = TempDir::new().unwrap();
        let index = ChangeIndex::new(tmp.path(), 100);
        let record = make_test_record("Test goal");

        index.add_entry(&record, "1700000000_test_goal").await.unwrap();

        assert!(tmp.path().join("index.md").exists());
        let content = fs::read_to_string(tmp.path().join("index.md"))
            .await
            .unwrap();
        assert!(content.contains("Test goal"));
        assert!(content.contains("Edit"));
        assert!(content.contains("1700000000_test_goal/"));
    }

    #[tokio::test]
    async fn add_entry_prepends_the_newest_entry() {
        let tmp = TempDir::new().unwrap();
        let index = ChangeIndex::new(tmp.path(), 10);

        index
            .add_entry(&make_test_record("older"), "1700000000_older")
            .await
            .unwrap();
        index
            .add_entry(&make_test_record("newer"), "1700000001_newer")
            .await
            .unwrap();

        let entries = index.read_entries().await.unwrap();
        assert_eq!(entries.len(), 2);
        assert!(entries[0].contains("1700000001_newer"));
        assert!(entries[1].contains("1700000000_older"));
    }

    #[tokio::test]
    async fn add_entry_truncates_old_rows_when_the_limit_is_reached() {
        let tmp = TempDir::new().unwrap();
        let index = ChangeIndex::new(tmp.path(), 3);

        for i in 0..5 {
            let record = make_test_record(&format!("Goal {i}"));
            index
                .add_entry(&record, &format!("170000000{i}_goal_{i}"))
                .await
                .unwrap();
        }

        let entries = index.read_entries().await.unwrap();
        assert_eq!(entries.len(), 3);
        // The three newest are kept and the two oldest are dropped.
        assert!(entries[0].contains("1700000004_goal_4"));
        assert!(entries[1].contains("1700000003_goal_3"));
        assert!(entries[2].contains("1700000002_goal_2"));
    }

    #[tokio::test]
    async fn add_entry_with_a_limit_of_one_keeps_only_the_newest_row() {
        let tmp = TempDir::new().unwrap();
        let index = ChangeIndex::new(tmp.path(), 1);

        index
            .add_entry(&make_test_record("first"), "1700000000_first")
            .await
            .unwrap();
        index
            .add_entry(&make_test_record("second"), "1700000001_second")
            .await
            .unwrap();

        let entries = index.read_entries().await.unwrap();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].contains("1700000001_second"));
    }

    #[tokio::test]
    async fn add_entry_with_a_limit_of_zero_writes_an_empty_index() {
        let tmp = TempDir::new().unwrap();
        let index = ChangeIndex::new(tmp.path(), 0);
        index
            .add_entry(&make_test_record("ignored"), "1700000000_ignored")
            .await
            .unwrap();

        let entries = index.read_entries().await.unwrap();
        assert!(entries.is_empty());
        let content = fs::read_to_string(tmp.path().join("index.md"))
            .await
            .unwrap();
        assert!(content.contains("Total entries**: 0"));
    }

    #[tokio::test]
    async fn read_entries_returns_empty_when_the_file_does_not_exist() {
        let tmp = TempDir::new().unwrap();
        let index = ChangeIndex::new(tmp.path(), 10);
        let entries = index.read_entries().await.unwrap();
        assert!(entries.is_empty());
    }

    #[tokio::test]
    async fn read_entries_skips_the_header_and_the_separator() {
        let tmp = TempDir::new().unwrap();
        let index = ChangeIndex::new(tmp.path(), 10);
        index
            .add_entry(&make_test_record("alpha"), "1700000000_alpha")
            .await
            .unwrap();

        let entries = index.read_entries().await.unwrap();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].starts_with('|'));
        assert!(!entries[0].contains("Timestamp"));
        assert!(!entries[0].contains("---"));
    }

    #[tokio::test]
    async fn list_entries_returns_empty_for_a_missing_directory() {
        let tmp = TempDir::new().unwrap();
        let nested = tmp.path().join("does_not_exist");
        let index = ChangeIndex::new(&nested, 10);
        let entries = index.list_entries().await.unwrap();
        assert!(entries.is_empty());
    }

    #[tokio::test]
    async fn list_entries_sorts_directories_in_descending_order() {
        let tmp = TempDir::new().unwrap();
        let index = ChangeIndex::new(tmp.path(), 10);
        for name in ["1700000001_c", "1700000003_a", "1700000002_b"] {
            fs::create_dir_all(tmp.path().join(name)).await.unwrap();
        }

        let entries = index.list_entries().await.unwrap();
        assert_eq!(
            entries,
            vec![
                "1700000003_a".to_string(),
                "1700000002_b".to_string(),
                "1700000001_c".to_string(),
            ]
        );
    }

    #[tokio::test]
    async fn enforce_limit_is_a_noop_when_the_number_of_directories_fits() {
        let tmp = TempDir::new().unwrap();
        let index = ChangeIndex::new(tmp.path(), 5);
        for name in ["1700000001_a", "1700000002_b"] {
            fs::create_dir_all(tmp.path().join(name)).await.unwrap();
        }

        let removed = index.enforce_limit().await.unwrap();
        assert!(removed.is_empty());
        assert!(tmp.path().join("1700000001_a").exists());
        assert!(tmp.path().join("1700000002_b").exists());
    }

    #[tokio::test]
    async fn enforce_limit_removes_the_oldest_directories_and_their_rows() {
        let tmp = TempDir::new().unwrap();
        let index = ChangeIndex::new(tmp.path(), 3);

        for i in 0..5 {
            let record = make_test_record(&format!("Goal {i}"));
            let dir_name = format!("170000000{i}_goal_{i}");
            index.add_entry(&record, &dir_name).await.unwrap();
            fs::create_dir_all(tmp.path().join(&dir_name))
                .await
                .unwrap();
        }

        let removed = index.enforce_limit().await.unwrap();
        assert_eq!(removed.len(), 2);
        assert!(removed.contains(&"1700000000_goal_0".to_string()));
        assert!(removed.contains(&"1700000001_goal_1".to_string()));

        assert!(!tmp.path().join("1700000000_goal_0").exists());
        assert!(!tmp.path().join("1700000001_goal_1").exists());
        assert!(tmp.path().join("1700000002_goal_2").exists());

        let entries = index.read_entries().await.unwrap();
        assert_eq!(entries.len(), 3);
        assert!(!entries.iter().any(|e| e.contains("1700000000_goal_0/")));
        assert!(!entries.iter().any(|e| e.contains("1700000001_goal_1/")));
    }

    #[tokio::test]
    async fn enforce_limit_does_not_match_directory_prefixes() {
        // The directory "2023_alpha" is a strict prefix of
        // "2023_alpha_extra". The removal must be scoped to the exact
        // Markdown link so the longer entry survives.
        let tmp = TempDir::new().unwrap();
        let index = ChangeIndex::new(tmp.path(), 1);

        index
            .add_entry(&make_test_record("short"), "2023_alpha")
            .await
            .unwrap();
        index
            .add_entry(&make_test_record("long"), "2023_alpha_extra")
            .await
            .unwrap();
        fs::create_dir_all(tmp.path().join("2023_alpha"))
            .await
            .unwrap();
        fs::create_dir_all(tmp.path().join("2023_alpha_extra"))
            .await
            .unwrap();

        let removed = index.enforce_limit().await.unwrap();
        assert_eq!(removed, vec!["2023_alpha".to_string()]);

        let entries = index.read_entries().await.unwrap();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].contains("2023_alpha_extra/"));
        assert!(!entries[0].contains("](2023_alpha/)"));
    }

    #[test]
    fn format_entry_renders_the_expected_columns() {
        let record = make_test_record("Add authentication module");
        let formatted = ChangeIndex::format_entry(&record, "1700000000_add_auth");
        assert!(formatted.starts_with("| [2023-11-14T22:13:20Z]"));
        assert!(formatted.contains("(1700000000_add_auth/)"));
        assert!(formatted.contains("Add authentication module"));
        assert!(formatted.contains("Edit"));
        assert!(formatted.contains("`user`"));
    }

    #[test]
    fn format_entry_truncates_long_goals_with_an_ellipsis() {
        let goal = "x".repeat(80);
        let record = make_test_record(&goal);
        let formatted = ChangeIndex::format_entry(&record, "dir");
        let truncated = "x".repeat(50);
        assert!(formatted.contains(&format!("{}...", truncated)));
        assert!(!formatted.contains(&"x".repeat(51)));
    }

    #[test]
    fn format_entry_does_not_truncate_exactly_fifty_characters() {
        let goal = "y".repeat(50);
        let record = make_test_record(&goal);
        let formatted = ChangeIndex::format_entry(&record, "dir");
        assert!(formatted.contains(&goal));
        assert!(!formatted.contains(&format!("{}...", goal)));
    }

    #[test]
    fn format_entry_truncates_on_unicode_boundaries() {
        // Fifty one multi byte characters. The truncation must land on
        // a character boundary and produce a valid string.
        let goal: String = "ñ".repeat(51);
        let record = make_test_record(&goal);
        let formatted = ChangeIndex::format_entry(&record, "dir");
        assert!(formatted.contains(&format!("{}...", "ñ".repeat(50))));
    }

    #[test]
    fn format_entry_renders_a_dash_when_the_goal_is_missing() {
        let record = make_record_without_goal();
        let formatted = ChangeIndex::format_entry(&record, "dir");
        assert!(formatted.contains("| - |"));
    }

    #[test]
    fn format_entry_does_not_break_the_table_when_goal_contains_pipes() {
        let record = make_test_record("Refactor auth|token module");
        let formatted = ChangeIndex::format_entry(&record, "1700000000_refactor");

        let separator_count = formatted
            .chars()
            .collect::<Vec<_>>()
            .windows(2)
            .filter(|w| w[1] == '|' && w[0] != '\\')
            .count()
            + if formatted.starts_with('|') { 1 } else { 0 };

        assert_eq!(
            separator_count, 7,
            "Markdown table does not have 7 columns (found {separator_count} separators):\n{formatted}"
        );

        assert!(
            formatted.contains(r"\|"),
            "the '|' in the goal was not escaped:\n{formatted}"
        );
    }
}
