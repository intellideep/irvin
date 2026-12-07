//! Changelog tools for Python FFI.
//!
//! Exposes automated change impact analysis and documentation to Python clients.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use pyo3_async_runtimes::tokio::future_into_py;

use crate::ffi::python::exceptions::IrvinBaseError;

/// Provides access to automated changelog entries and impact narratives.
///
/// The changelog system tracks all significant changes made by Irvin, including
/// file modifications, impact analysis, and risk assessments. Each change is
/// documented with metadata and optional LLM-generated narratives.
#[gen_stub_pyclass]
#[pyclass]
pub struct ChangelogTools {
    engine: Arc<irvin_engine::IrvinEngine>,
}

impl std::fmt::Debug for ChangelogTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ChangelogTools")
            .field("workspace", &self.engine.workspace_path())
            .field("status", &self.engine.status().as_str())
            .finish()
    }
}

impl ChangelogTools {
    /// Builds a changelog tool handle backed by the given engine.
    pub fn from_engine(engine: Arc<irvin_engine::IrvinEngine>) -> Self {
        Self { engine }
    }

    fn changes_dir(&self) -> std::path::PathBuf {
        self.engine.workspace_path().join(".irvin").join("changes")
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl ChangelogTools {
    /// Retrieve recent changelog entries from the workspace.
    ///
    /// Returns a list of changelog entries ordered by recency. Each entry contains
    /// metadata about the change including timestamp, command, actor, affected files,
    /// and risk level.
    ///
    /// Args:
    ///     limit: Maximum number of entries to return. Defaults to 10.
    ///
    /// Returns:
    ///     A list of dictionaries, each representing a changelog entry with keys:
    ///     - timestamp: ISO 8601 timestamp of the change
    ///     - command: Type of operation (edit, plan, loop, etc.)
    ///     - actor: Who performed the change (user, ai_assistant, loop_agent, etc.)
    ///     - files_modified: Number of files affected
    ///     - risk_level: Assessed risk (low, medium, high, critical)
    ///     - goal: Brief description of the change objective
    ///
    /// Raises:
    ///     IrvinBaseError: If the changelog index cannot be read or parsed.
    #[pyo3(signature = (limit=None))]
    fn get_entries<'py>(
        &self,
        py: Python<'py>,
        limit: Option<usize>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let changes_dir = self.changes_dir();
        let max_entries = limit.unwrap_or(10);

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                if !changes_dir.exists() {
                    return Ok::<Vec<ChangelogEntry>, PyErr>(Vec::new());
                }

                let index_path = changes_dir.join("index.md");
                if !index_path.exists() {
                    return Ok::<Vec<ChangelogEntry>, PyErr>(Vec::new());
                }

                let content = tokio::fs::read_to_string(&index_path)
                    .await
                    .map_err(|e| {
                        IrvinBaseError::new_err(format!(
                            "Failed to read changelog index: {}",
                            e
                        ))
                    })?;

                let entries = parse_changelog_index(&content, max_entries);
                Ok(entries)
            }));

            match result {
                Ok(fut) => {
                    let entries = fut.await?;
                    Python::with_gil(|py| {
                        let py_list = PyList::empty(py);
                        for entry in entries {
                            let dict = PyDict::new(py);
                            dict.set_item("timestamp", &entry.timestamp)?;
                            dict.set_item("command", &entry.command)?;
                            dict.set_item("actor", &entry.actor)?;
                            dict.set_item("files_modified", entry.files_modified)?;
                            dict.set_item("risk_level", &entry.risk_level)?;
                            dict.set_item("goal", &entry.goal)?;
                            dict.set_item("change_id", &entry.change_id)?;
                            py_list.append(dict)?;
                        }
                        Ok(py_list.into_any().unbind())
                    })
                }
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Generate or retrieve the narrative documentation for a specific change.
    ///
    /// Attempts to load the pre-generated narrative for a change record. If no
    /// narrative exists, falls back to extracting metadata from the change record
    /// and formatting it as markdown.
    ///
    /// Args:
    ///     change_id: The unique identifier or directory name of the change record.
    ///
    /// Returns:
    ///     A markdown-formatted string containing the change narrative or metadata.
    ///
    /// Raises:
    ///     IrvinBaseError: If the change record does not exist or cannot be read.
    fn generate_narrative<'py>(
        &self,
        py: Python<'py>,
        change_id: String,
    ) -> PyResult<Bound<'py, PyAny>> {
        let changes_dir = self.changes_dir();

        future_into_py(py, async move {
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| async move {
                let change_dir = changes_dir.join(&change_id);

                if !change_dir.exists() {
                    return Err(IrvinBaseError::new_err(format!(
                        "Change record '{}' not found",
                        change_id
                    )));
                }

                let narrative_path = change_dir.join("change.md");
                if narrative_path.exists() {
                    let narrative = tokio::fs::read_to_string(&narrative_path)
                        .await
                        .map_err(|e| {
                            IrvinBaseError::new_err(format!(
                                "Failed to read narrative file: {}",
                                e
                            ))
                        })?;
                    return Ok(narrative);
                }

                let metadata_path = change_dir.join("metadata.json");
                if metadata_path.exists() {
                    let content = tokio::fs::read_to_string(&metadata_path)
                        .await
                        .map_err(|e| {
                            IrvinBaseError::new_err(format!(
                                "Failed to read metadata file: {}",
                                e
                            ))
                        })?;

                    let metadata: serde_json::Value =
                        serde_json::from_str(&content).map_err(|e| {
                            IrvinBaseError::new_err(format!(
                                "Failed to parse metadata JSON: {}",
                                e
                            ))
                        })?;

                    let narrative = format_metadata_as_narrative(&change_id, &metadata);
                    return Ok(narrative);
                }

                Err(IrvinBaseError::new_err(format!(
                    "No narrative or metadata found for change '{}'",
                    change_id
                )))
            }));

            match result {
                Ok(fut) => {
                    let narrative = fut.await?;
                    Ok(narrative)
                }
                Err(panic_info) => Err(IrvinBaseError::new_err(format!(
                    "Fatal panic at FFI boundary: {:?}",
                    panic_info
                ))),
            }
        })
    }

    /// Check if changelog tracking is enabled for this workspace.
    ///
    /// Returns:
    ///     True if the changelog directory exists and is accessible.
    fn is_enabled(&self) -> bool {
        self.changes_dir().exists()
    }

    fn __repr__(&self) -> String {
        let status = self.engine.status().as_str();
        let enabled = if self.is_enabled() {
            "enabled"
        } else {
            "disabled"
        };
        format!("ChangelogTools(status={}, {})", status, enabled)
    }
}

#[derive(Debug)]
struct ChangelogEntry {
    timestamp: String,
    command: String,
    actor: String,
    files_modified: usize,
    risk_level: String,
    goal: String,
    change_id: String,
}

fn parse_changelog_index(content: &str, max_entries: usize) -> Vec<ChangelogEntry> {
    let mut entries = Vec::new();

    for line in content.lines() {
        if entries.len() >= max_entries {
            break;
        }

        if !line.starts_with('|') || line.contains("---") || line.contains("Timestamp") {
            continue;
        }

        let columns: Vec<&str> = line
            .split('|')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .collect();

        if columns.len() < 6 {
            continue;
        }

        let timestamp_col = columns[0];
        let change_id = extract_dir_name_from_link(timestamp_col);
        let timestamp = extract_timestamp_from_link(timestamp_col);
        let command = columns[1].to_string();
        let actor = columns[2].trim_matches('`').to_string();
        let files_modified = columns[3].parse::<usize>().unwrap_or(0);
        let risk_level = columns[4].to_string();
        let goal = columns[5].to_string();

        entries.push(ChangelogEntry {
            timestamp,
            command,
            actor,
            files_modified,
            risk_level,
            goal,
            change_id,
        });
    }

    entries
}

fn extract_dir_name_from_link(link_text: &str) -> String {
    // Format: [2026-11-22T07:00:06Z](1795330806_Write_file_.../)
    if let Some(paren_start) = link_text.find('(') {
        if let Some(paren_end) = link_text.find(')') {
            let dir_name = &link_text[paren_start + 1..paren_end];
            return dir_name.trim_end_matches('/').to_string();
        }
    }
    // Fallback
    link_text.to_string()
}

fn extract_timestamp_from_link(link_text: &str) -> String {
    // Format: [2026-11-22T07:00:06Z](...)
    if let Some(bracket_start) = link_text.find('[') {
        if let Some(bracket_end) = link_text.find(']') {
            return link_text[bracket_start + 1..bracket_end].to_string();
        }
    }
    link_text.to_string()
}

fn format_metadata_as_narrative(change_id: &str, metadata: &serde_json::Value) -> String {
    let command = metadata
        .get("command")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");

    let actor = metadata
        .get("actor")
        .map(|v| match v {
            serde_json::Value::String(s) => s.clone(),
            serde_json::Value::Object(obj) => {
                if let Some(iter) = obj.get("iteration").and_then(|v| v.as_u64()) {
                    format!("loop_agent_iter_{}", iter)
                } else if let Some(id) = obj.get("agent_id").and_then(|v| v.as_str()) {
                    format!("swarm_{}", id)
                } else {
                    "unknown".to_string()
                }
            }
            _ => "unknown".to_string(),
        })
        .unwrap_or_else(|| "unknown".to_string());

    let goal = metadata
        .get("goal")
        .and_then(|v| v.as_str())
        .unwrap_or("No goal specified");

    let timestamp = metadata
        .get("timestamp_iso")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown time");

    let success = metadata
        .get("success")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let risk_level = metadata
        .get("risk_level")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");

    let files_count = metadata
        .get("files_modified_count")
        .and_then(|v| v.as_u64())
        .unwrap_or(0);

    format!(
        "# Change Record: {}\n\n\
         **Timestamp**: {}\n\
         **Command**: {}\n\
         **Actor**: {}\n\
         **Status**: {}\n\
         **Risk Level**: {}\n\
         **Files Modified**: {}\n\n\
         ## Goal\n\n\
         {}\n\n\
         *Detailed narrative not available.*",
        change_id,
        timestamp,
        command,
        actor,
        if success { "Success" } else { "Failed" },
        risk_level,
        files_count,
        goal
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_changelog_index_empty() {
        let entries = parse_changelog_index("", 10);
        assert!(entries.is_empty());
    }

    #[test]
    fn test_parse_changelog_index_valid() {
        let content = r#"# Irvin Change Log

Automated documentation of all significant changes made by Irvin.

**Total entries**: 2 (max: 500)

## Change History

| Timestamp | Command | Actor | Files | Risk | Goal |
|-----------|---------|-------|-------|------|------|
| [2026-10-29T10:00:00Z](change_1/) | ✏️ Edit | `user` | 3 | 🟡 Medium | Refactor auth module |
| [2026-10-29T09:30:00Z](change_2/) | 🔁 Loop | `loop_agent_iter_2` | 5 | 🔴 High | Fix test failures |

---
*Generated automatically by Irvin Change Logger.*
"#;

        let entries = parse_changelog_index(content, 10);
        assert_eq!(entries.len(), 2);

        assert_eq!(entries[0].change_id, "2026-10-29T10:00:00Z");
        assert_eq!(entries[0].files_modified, 3);
        assert!(entries[0].goal.contains("Refactor auth module"));

        assert_eq!(entries[1].change_id, "2026-10-29T09:30:00Z");
        assert_eq!(entries[1].files_modified, 5);
    }

    #[test]
    fn test_parse_changelog_index_respects_limit() {
        let content = r#"| [ts1](c1/) | cmd | `actor` | 1 | low | goal1 |
| [ts2](c2/) | cmd | `actor` | 2 | low | goal2 |
| [ts3](c3/) | cmd | `actor` | 3 | low | goal3 |
"#;

        let entries = parse_changelog_index(content, 2);
        assert_eq!(entries.len(), 2);
    }

    #[test]
    fn test_format_metadata_as_narrative_complete() {
        let metadata = serde_json::json!({
            "command": "Edit",
            "actor": "user",
            "goal": "Implement feature X",
            "timestamp_iso": "2026-10-29T10:00:00Z",
            "success": true,
            "risk_level": "Low",
            "files_modified_count": 5
        });

        let narrative = format_metadata_as_narrative("test_change", &metadata);
        assert!(narrative.contains("# Change Record: test_change"));
        assert!(narrative.contains("**Command**: Edit"));
        assert!(narrative.contains("**Status**: Success"));
        assert!(narrative.contains("Implement feature X"));
    }

    #[test]
    fn test_format_metadata_as_narrative_loop_agent() {
        let metadata = serde_json::json!({
            "command": "Loop",
            "actor": {"iteration": 3},
            "goal": "Fix compilation errors",
            "timestamp_iso": "2026-10-29T11:00:00Z",
            "success": false,
            "risk_level": "High",
            "files_modified_count": 2
        });

        let narrative = format_metadata_as_narrative("loop_change", &metadata);
        assert!(narrative.contains("**Actor**: loop_agent_iter_3"));
        assert!(narrative.contains("**Status**: Failed"));
    }

    #[test]
    fn test_format_metadata_as_narrative_swarm_agent() {
        let metadata = serde_json::json!({
            "command": "Swarm",
            "actor": {"agent_id": "agent_123", "role": "backend"},
            "goal": "Parallel refactoring",
            "timestamp_iso": "2026-10-29T12:00:00Z",
            "success": true,
            "risk_level": "Medium",
            "files_modified_count": 10
        });

        let narrative = format_metadata_as_narrative("swarm_change", &metadata);
        assert!(narrative.contains("**Actor**: swarm_agent_123"));
    }

    #[test]
    fn test_format_metadata_as_narrative_missing_fields() {
        let metadata = serde_json::json!({});

        let narrative = format_metadata_as_narrative("empty_change", &metadata);
        assert!(narrative.contains("**Command**: unknown"));
        assert!(narrative.contains("**Actor**: unknown"));
        assert!(narrative.contains("No goal specified"));
    }
}
