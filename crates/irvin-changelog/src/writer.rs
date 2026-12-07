//! File writer for change documentation.
//!
//! The writer persists a `ChangeRecord` as a directory that contains
//! the main narrative, a Markdown diff summary, a Markdown impact
//! analysis, the structured metadata as JSON, and optionally the full
//! unified diff and the design context that the change was linked to.
//! The directory name is derived from the Unix timestamp and the short
//! description of the record so that listings sort naturally by time.

use super::types::ChangeRecord;
use anyhow::{Context, Result};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use tokio::fs;
use tracing::{debug, info};

/// Writes change documentation to disk.
#[derive(Debug)]
pub struct ChangeWriter {
    /// Base directory for change logs.
    base_dir: PathBuf,
}

impl ChangeWriter {
    /// Create a new writer with the given base directory.
    ///
    /// The base directory is created lazily on the first write, so the
    /// constructor never touches the filesystem.
    #[must_use]
    pub fn new(base_dir: PathBuf) -> Self {
        Self { base_dir }
    }

    /// Write a complete change record to disk.
    ///
    /// Each record lives in its own subdirectory of the base directory
    /// named after the Unix timestamp and the short description of the
    /// record. Inside that subdirectory the writer produces the
    /// following files. The `change.md` file holds the narrative that
    /// the language model generated or, when none is present, the
    /// deterministic fallback. The `diff_summary.md` file holds the
    /// table of file changes with their line counts and any diff
    /// excerpts that were captured. The `impact_analysis.md` file holds
    /// the structural analysis computed against the code graph. The
    /// `metadata.json` file holds the structured metadata serialized
    /// with pretty printing. When the record carries a full diff the
    /// writer also emits `full_diff.patch`, and when the record carries
    /// a design context it emits `design_context.md`.
    ///
    /// The four mandatory files are written concurrently so the disk
    /// round trips overlap. All four futures are polled to completion
    /// before the first error is propagated, which keeps the directory
    /// in a consistent state even when one of the writes fails. The
    /// optional files are written afterwards, sequentially, because
    /// they are rare and the extra complexity of fanning them out is
    /// not justified.
    pub async fn write_record(&self, record: &ChangeRecord) -> Result<PathBuf> {
        let uuid_suffix = record
            .metadata
            .change_id
            .chars()
            .filter(|c| c.is_ascii_hexdigit())
            .take(8)
            .collect::<String>();

        let dir_name = format!(
            "{}_{}_{}",
            record.metadata.timestamp,
            record.short_description(),
            uuid_suffix,
        );
        let change_dir = self.base_dir.join(&dir_name);

        fs::create_dir_all(&change_dir)
            .await
            .with_context(|| format!("Failed to create change directory: {:?}", change_dir))?;

        let change_md = self.write_change_md(&change_dir, record);
        let diff_summary = self.write_diff_summary(&change_dir, record);
        let impact_md = self.write_impact_analysis(&change_dir, record);
        let metadata_json = self.write_metadata_json(&change_dir, record);

        let (r1, r2, r3, r4) = tokio::join!(change_md, diff_summary, impact_md, metadata_json);
        r1?;
        r2?;
        r3?;
        r4?;

        if let Some(ref full_diff) = record.full_diff {
            self.write_full_diff(&change_dir, full_diff).await?;
        }

        if let Some(ref design) = record.design_context {
            self.write_design_context(&change_dir, design).await?;
        }

        info!("Change record written to {:?}", change_dir);
        Ok(change_dir)
    }

    /// Write `change.md`, the main narrative document.
    ///
    /// When the record carries a narrative it is written verbatim.
    /// Otherwise the deterministic fallback narrative produced by the
    /// prompt builder is written instead. The function avoids cloning
    /// the narrative by borrowing the string when it is present and
    /// only allocating when the fallback has to be generated.
    async fn write_change_md(&self, dir: &Path, record: &ChangeRecord) -> Result<()> {
        let path = dir.join("change.md");
        if let Some(ref narrative) = record.narrative {
            fs::write(&path, narrative)
                .await
                .with_context(|| format!("Failed to write {:?}", path))?;
        } else {
            let fallback =
                super::prompt_builder::PromptBuilder::build_fallback_narrative(record);
            fs::write(&path, fallback)
                .await
                .with_context(|| format!("Failed to write {:?}", path))?;
        }
        debug!("Written change.md");
        Ok(())
    }

    /// Write `diff_summary.md`, the table of file changes.
    ///
    /// The document begins with the totals for the whole change,
    /// followed by a table with one row per file and a status icon that
    /// distinguishes new, deleted and modified files. Symbols attached
    /// to each file are joined with commas and wrapped in backticks so
    /// they render as inline code. Diff excerpts are appended when at
    /// least one file carries a snippet, each under its own heading and
    /// inside a fenced diff block.
    async fn write_diff_summary(&self, dir: &Path, record: &ChangeRecord) -> Result<()> {
        let path = dir.join("diff_summary.md");
        let mut content = String::with_capacity(2048);

        content.push_str("# Diff Summary\n\n");
        let _ = writeln!(
            content,
            "**Total**: {} file(s) changed, +{} -{} lines\n",
            record.file_changes.len(),
            record.metadata.total_lines_added,
            record.metadata.total_lines_removed
        );

        content.push_str("## File Changes\n\n");
        content.push_str("| File | Status | +Lines | -Lines | Net | Symbols |\n");
        content.push_str("|------|--------|--------|--------|-----|--------|\n");

        for fc in &record.file_changes {
            let status = if fc.is_new {
                "🆕 New"
            } else if fc.is_deleted {
                "🗑️ Deleted"
            } else {
                "✏️ Modified"
            };
            let symbols = if fc.symbols_affected.is_empty() {
                "-".to_string()
            } else {
                fc.symbols_affected
                    .iter()
                    .map(|s| format!("`{}`", s))
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let _ = writeln!(
                content,
                "| `{}` | {} | +{} | -{} | {:+} | {} |",
                fc.path.display(),
                status,
                fc.lines_added,
                fc.lines_removed,
                fc.net_lines(),
                symbols
            );
        }

        let has_snippets = record
            .file_changes
            .iter()
            .any(|fc| fc.diff_snippet.is_some());
        if has_snippets {
            content.push_str("\n## Diff Excerpts\n\n");
            for fc in &record.file_changes {
                if let Some(ref snippet) = fc.diff_snippet {
                    let _ = write!(
                        content,
                        "### `{}`\n\n```diff\n{}\n```\n\n",
                        fc.path.display(),
                        snippet
                    );
                }
            }
        }

        fs::write(&path, content)
            .await
            .with_context(|| format!("Failed to write {:?}", path))?;
        debug!("Written diff_summary.md");
        Ok(())
    }

    /// Write `impact_analysis.md`, the CodeGraph impact report.
    ///
    /// The document always renders the risk level and the analyzer
    /// summary. The affected entities, downstream dependencies and
    /// public API change sections are emitted only when the underlying
    /// collection is not empty, so an empty analysis produces a compact
    /// file without dangling headers. The public API section carries a
    /// warning icon because those changes can break external
    /// consumers.
    async fn write_impact_analysis(&self, dir: &Path, record: &ChangeRecord) -> Result<()> {
        let path = dir.join("impact_analysis.md");
        let analysis = &record.impact_analysis;
        let mut content = String::with_capacity(4096);

        content.push_str("# Impact Analysis\n\n");
        let _ = writeln!(
            content,
            "**Risk Level**: {} {}\n",
            analysis.risk_level.icon(),
            analysis.risk_level
        );
        let _ = write!(content, "## Summary\n\n{}\n\n", analysis.summary);

        if !analysis.nodes_affected.is_empty() {
            content.push_str("## Affected Code Entities\n\n");
            content.push_str("| Entity | Type | File | Direct |\n");
            content.push_str("|--------|------|------|--------|\n");
            for node in &analysis.nodes_affected {
                let _ = writeln!(
                    content,
                    "| `{}` | {} | `{}` | {} |",
                    node.name,
                    node.entity_type,
                    node.file_path,
                    if node.directly_modified { "✅" } else { "—" }
                );
            }
            content.push('\n');
        }

        if !analysis.downstream_dependencies.is_empty() {
            content.push_str("## Downstream Dependencies\n\n");
            content.push_str("These entities depend on modified code and may need review:\n\n");
            content.push_str("| Dependent | File | Relation | Risk Note |\n");
            content.push_str("|-----------|------|----------|----------|\n");
            for dep in &analysis.downstream_dependencies {
                let _ = writeln!(
                    content,
                    "| `{}` | `{}` | {} | {} |",
                    dep.dependent_name, dep.file_path, dep.relation_type, dep.risk_note
                );
            }
            content.push('\n');
        }

        if !analysis.public_api_changes.is_empty() {
            content.push_str("## ⚠️ Public API Changes\n\n");
            content.push_str("These changes may break external consumers:\n\n");
            for api in &analysis.public_api_changes {
                let _ = write!(
                    content,
                    "- **{}** `{}` in `{}`\n  - {}\n",
                    api.change_type, api.symbol, api.file_path, api.description
                );
            }
            content.push('\n');
        }

        fs::write(&path, content)
            .await
            .with_context(|| format!("Failed to write {:?}", path))?;
        debug!("Written impact_analysis.md");
        Ok(())
    }

    /// Write `metadata.json`, the structured metadata.
    ///
    /// The metadata is serialized with pretty printing so the file
    /// remains readable when a human inspects a change directory by
    /// hand. Any serialization failure is surfaced with context
    /// because the metadata is the machine readable counterpart of the
    /// record and a truncated file would silently corrupt downstream
    /// consumers.
    async fn write_metadata_json(&self, dir: &Path, record: &ChangeRecord) -> Result<()> {
        let path = dir.join("metadata.json");
        let json = serde_json::to_string_pretty(&record.metadata)
            .context("Failed to serialize metadata")?;
        fs::write(&path, json)
            .await
            .with_context(|| format!("Failed to write {:?}", path))?;
        debug!("Written metadata.json");
        Ok(())
    }

    /// Write `full_diff.patch`, the complete unified diff.
    async fn write_full_diff(&self, dir: &Path, diff: &str) -> Result<()> {
        let path = dir.join("full_diff.patch");
        fs::write(&path, diff)
            .await
            .with_context(|| format!("Failed to write {:?}", path))?;
        debug!("Written full_diff.patch");
        Ok(())
    }

    /// Write `design_context.md`, the linked spec or design document.
    async fn write_design_context(&self, dir: &Path, design: &str) -> Result<()> {
        let path = dir.join("design_context.md");
        fs::write(&path, design)
            .await
            .with_context(|| format!("Failed to write {:?}", path))?;
        debug!("Written design_context.md");
        Ok(())
    }

    /// Delete a change record directory.
    ///
    /// When the directory does not exist the call is a no-op so callers
    /// that retry a deletion do not have to check the filesystem first.
    /// Errors from the removal itself are propagated with context.
    pub async fn delete_record(&self, dir_name: &str) -> Result<()> {
        let dir = self.base_dir.join(dir_name);
        if dir.exists() {
            fs::remove_dir_all(&dir)
                .await
                .with_context(|| format!("Failed to delete {:?}", dir))?;
            debug!("Deleted change record: {:?}", dir);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::*;
    use tempfile::TempDir;

    fn base_metadata() -> ChangeMetadata {
        ChangeMetadata {
            change_id: "test-uuid".to_string(),
            timestamp: 1_700_000_000,
            timestamp_iso: "2023-11-14T22:13:20Z".to_string(),
            actor: ChangeActor::User,
            command: ChangeCommand::Edit,
            exit_code: 0,
            success: true,
            duration_ms: 1500,
            files_changed: vec!["src/main.rs".to_string()],
            symbols_changed: vec!["main".to_string()],
            goal: Some("Test change".to_string()),
            spec_id: None,
            risk_level: RiskLevel::Low,
            files_modified_count: 1,
            total_lines_added: 5,
            total_lines_removed: 2,
            is_trivial: true,
        }
    }

    fn modified_file(path: &str, added: usize, removed: usize) -> FileChange {
        FileChange {
            path: PathBuf::from(path),
            lines_added: added,
            lines_removed: removed,
            is_new: false,
            is_deleted: false,
            diff_snippet: Some("+new\n-old".to_string()),
            symbols_affected: vec!["main".to_string()],
        }
    }

    fn base_record() -> ChangeRecord {
        ChangeRecord {
            metadata: base_metadata(),
            file_changes: vec![modified_file("src/main.rs", 5, 2)],
            impact_analysis: ImpactAnalysis {
                summary: "Test impact.".to_string(),
                risk_level: RiskLevel::Low,
                ..Default::default()
            },
            narrative: Some("# Test Narrative\n\nThis is a test.".to_string()),
            design_context: None,
            full_diff: None,
        }
    }

    async fn read(dir: &Path, name: &str) -> String {
        fs::read_to_string(dir.join(name)).await.unwrap()
    }

    #[tokio::test]
    async fn write_record_creates_the_directory_and_the_four_mandatory_files() {
        let tmp = TempDir::new().unwrap();
        let writer = ChangeWriter::new(tmp.path().to_path_buf());
        let dir = writer.write_record(&base_record()).await.unwrap();

        assert!(dir.exists());
        assert!(dir.join("change.md").exists());
        assert!(dir.join("diff_summary.md").exists());
        assert!(dir.join("impact_analysis.md").exists());
        assert!(dir.join("metadata.json").exists());
    }

    #[tokio::test]
    async fn directory_name_combines_timestamp_and_short_description() {
        let tmp = TempDir::new().unwrap();
        let writer = ChangeWriter::new(tmp.path().to_path_buf());
        let dir = writer.write_record(&base_record()).await.unwrap();
        let name = dir.file_name().unwrap().to_string_lossy();
        assert!(name.starts_with("1700000000_"));
        assert!(name.contains("Test_change"));
    }

    #[tokio::test]
    async fn change_md_contains_the_record_narrative_verbatim() {
        let tmp = TempDir::new().unwrap();
        let writer = ChangeWriter::new(tmp.path().to_path_buf());
        let dir = writer.write_record(&base_record()).await.unwrap();
        let content = read(&dir, "change.md").await;
        assert_eq!(content, "# Test Narrative\n\nThis is a test.");
    }

    #[tokio::test]
    async fn change_md_falls_back_when_the_narrative_is_missing() {
        let tmp = TempDir::new().unwrap();
        let writer = ChangeWriter::new(tmp.path().to_path_buf());
        let mut record = base_record();
        record.narrative = None;
        let dir = writer.write_record(&record).await.unwrap();
        let content = read(&dir, "change.md").await;
        assert!(content.contains("# Change Summary"));
        assert!(content.contains("Test change"));
    }

    #[tokio::test]
    async fn diff_summary_contains_the_totals_and_the_file_row() {
        let tmp = TempDir::new().unwrap();
        let writer = ChangeWriter::new(tmp.path().to_path_buf());
        let dir = writer.write_record(&base_record()).await.unwrap();
        let content = read(&dir, "diff_summary.md").await;

        assert!(content.contains("**Total**: 1 file(s) changed, +5 -2 lines"));
        assert!(content.contains("| File | Status | +Lines | -Lines | Net | Symbols |"));
        assert!(content.contains("`src/main.rs`"));
        assert!(content.contains("✏️ Modified"));
        assert!(content.contains("+5"));
        assert!(content.contains("-2"));
        assert!(content.contains("+3"));
        assert!(content.contains("`main`"));
    }

    #[tokio::test]
    async fn diff_summary_marks_new_and_deleted_files() {
        let tmp = TempDir::new().unwrap();
        let writer = ChangeWriter::new(tmp.path().to_path_buf());
        let mut record = base_record();
        record.file_changes = vec![
            FileChange {
                path: PathBuf::from("a.rs"),
                lines_added: 3,
                lines_removed: 0,
                is_new: true,
                is_deleted: false,
                diff_snippet: None,
                symbols_affected: Vec::new(),
            },
            FileChange {
                path: PathBuf::from("b.rs"),
                lines_added: 0,
                lines_removed: 4,
                is_new: false,
                is_deleted: true,
                diff_snippet: None,
                symbols_affected: Vec::new(),
            },
        ];

        let dir = writer.write_record(&record).await.unwrap();
        let content = read(&dir, "diff_summary.md").await;
        assert!(content.contains("🆕 New"));
        assert!(content.contains("🗑️ Deleted"));
        assert!(content.contains("| - |"));
    }

    #[tokio::test]
    async fn diff_summary_omits_the_excerpts_section_when_no_snippet_is_present() {
        let tmp = TempDir::new().unwrap();
        let writer = ChangeWriter::new(tmp.path().to_path_buf());
        let mut record = base_record();
        record.file_changes[0].diff_snippet = None;
        let dir = writer.write_record(&record).await.unwrap();
        let content = read(&dir, "diff_summary.md").await;
        assert!(!content.contains("## Diff Excerpts"));
    }

    #[tokio::test]
    async fn impact_analysis_renders_every_section_when_present() {
        let tmp = TempDir::new().unwrap();
        let writer = ChangeWriter::new(tmp.path().to_path_buf());
        let mut record = base_record();
        record.impact_analysis.risk_level = RiskLevel::High;
        record.impact_analysis.nodes_affected = vec![AffectedNode {
            node_id: "n1".to_string(),
            entity_type: "Function".to_string(),
            name: "foo".to_string(),
            file_path: "src/lib.rs".to_string(),
            directly_modified: true,
        }];
        record.impact_analysis.downstream_dependencies = vec![DependencyImpact {
            dependent_name: "caller".to_string(),
            file_path: "src/other.rs".to_string(),
            relation_type: "Calls".to_string(),
            risk_note: "Verify compatibility".to_string(),
        }];
        record.impact_analysis.public_api_changes = vec![PublicApiChange {
            symbol: "foo".to_string(),
            file_path: "src/lib.rs".to_string(),
            change_type: PublicApiChangeType::Removed,
            description: "Removed foo".to_string(),
        }];

        let dir = writer.write_record(&record).await.unwrap();
        let content = read(&dir, "impact_analysis.md").await;

        assert!(content.contains("**Risk Level**: 🟠 High"));
        assert!(content.contains("## Summary"));
        assert!(content.contains("## Affected Code Entities"));
        assert!(content.contains("`foo`"));
        assert!(content.contains("✅"));
        assert!(content.contains("## Downstream Dependencies"));
        assert!(content.contains("Verify compatibility"));
        assert!(content.contains("⚠️ Public API Changes"));
        assert!(content.contains("Removed foo"));
    }

    #[tokio::test]
    async fn impact_analysis_omits_empty_sections() {
        let tmp = TempDir::new().unwrap();
        let writer = ChangeWriter::new(tmp.path().to_path_buf());
        let dir = writer.write_record(&base_record()).await.unwrap();
        let content = read(&dir, "impact_analysis.md").await;

        assert!(!content.contains("## Affected Code Entities"));
        assert!(!content.contains("## Downstream Dependencies"));
        assert!(!content.contains("⚠️ Public API Changes"));
        // The risk header and summary are always present.
        assert!(content.contains("**Risk Level**"));
        assert!(content.contains("Test impact."));
    }

    #[tokio::test]
    async fn metadata_json_deserializes_back_to_the_original_metadata() {
        let tmp = TempDir::new().unwrap();
        let writer = ChangeWriter::new(tmp.path().to_path_buf());
        let dir = writer.write_record(&base_record()).await.unwrap();
        let content = read(&dir, "metadata.json").await;
        let parsed: ChangeMetadata = serde_json::from_str(&content).unwrap();
        assert_eq!(parsed.change_id, "test-uuid");
        assert_eq!(parsed.timestamp, 1_700_000_000);
        assert_eq!(parsed.command, ChangeCommand::Edit);
        assert_eq!(parsed.risk_level, RiskLevel::Low);
    }

    #[tokio::test]
    async fn full_diff_file_is_written_only_when_present() {
        let tmp = TempDir::new().unwrap();
        let writer = ChangeWriter::new(tmp.path().to_path_buf());

        let dir = writer.write_record(&base_record()).await.unwrap();
        assert!(!dir.join("full_diff.patch").exists());

        let mut record = base_record();
        record.full_diff =
            Some("--- a/test\n+++ b/test\n@@ -1 +1 @@\n-old\n+new".to_string());
        let dir = writer.write_record(&record).await.unwrap();
        let content = read(&dir, "full_diff.patch").await;
        assert!(content.contains("@@ -1 +1 @@"));
    }

    #[tokio::test]
    async fn design_context_file_is_written_only_when_present() {
        let tmp = TempDir::new().unwrap();
        let writer = ChangeWriter::new(tmp.path().to_path_buf());

        let dir = writer.write_record(&base_record()).await.unwrap();
        assert!(!dir.join("design_context.md").exists());

        let mut record = base_record();
        record.design_context = Some("# Design\n\nSome context.".to_string());
        let dir = writer.write_record(&record).await.unwrap();
        let content = read(&dir, "design_context.md").await;
        assert_eq!(content, "# Design\n\nSome context.");
    }

    #[tokio::test]
    async fn delete_record_removes_the_directory() {
        let tmp = TempDir::new().unwrap();
        let writer = ChangeWriter::new(tmp.path().to_path_buf());
        let dir = writer.write_record(&base_record()).await.unwrap();
        let name = dir.file_name().unwrap().to_string_lossy().to_string();

        assert!(dir.exists());
        writer.delete_record(&name).await.unwrap();
        assert!(!dir.exists());
    }

    #[tokio::test]
    async fn delete_record_is_a_noop_for_a_missing_directory() {
        let tmp = TempDir::new().unwrap();
        let writer = ChangeWriter::new(tmp.path().to_path_buf());
        // Nothing was written, so the deletion must succeed silently.
        writer.delete_record("does_not_exist").await.unwrap();
    }

    #[tokio::test]
    async fn write_record_rejects_path_traversal_in_dir_name() {
        let mut record = base_record();
        record.metadata.goal = Some("../../../etc/passwd".to_string());
        let tmp = TempDir::new().unwrap();
        let writer = ChangeWriter::new(tmp.path().to_path_buf());
        let dir = writer.write_record(&record).await.unwrap();
        assert!(dir.starts_with(tmp.path()));
        assert!(!dir.to_string_lossy().contains(".."));
    }
}
