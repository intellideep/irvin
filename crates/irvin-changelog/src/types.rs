//! Core data types for the automated change logging system.
//!
//! The module defines the structures that the changelog crate uses to
//! capture a workspace operation, to summarize the files that it touched,
//! to record the structural impact computed against the code graph, and
//! to persist the resulting metadata as JSON. The types are kept free of
//! behaviour so they can be serialized, cloned and compared cheaply, and
//! the few helper methods they expose are limited to presentation
//! concerns such as labels, icons and derived counters.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// Unique identifier for a change record.
pub type ChangeId = String;

/// The command or operation that triggered the change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChangeCommand {
    /// In-place modification to an existing file.
    Edit,
    /// Autonomous plan execution.
    Plan,
    /// Single loop iteration or full loop completion.
    Loop,
    /// Multi-agent swarm orchestration.
    Swarm,
    /// Code refactoring such as rename, extract or move.
    Refactor,
    /// Automatic fix application.
    Fix,
    /// Interactive diff review with selective application.
    Review,
}

impl ChangeCommand {
    /// Human-readable label for display.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Edit => "Edit",
            Self::Plan => "Plan",
            Self::Loop => "Loop",
            Self::Swarm => "Swarm",
            Self::Refactor => "Refactor",
            Self::Fix => "Fix",
            Self::Review => "Review",
        }
    }

    /// Emoji icon for this command type.
    #[must_use]
    pub fn icon(&self) -> &'static str {
        match self {
            Self::Edit => "✏️",
            Self::Plan => "📋",
            Self::Loop => "🔄",
            Self::Swarm => "🐝",
            Self::Refactor => "🔧",
            Self::Fix => "🩹",
            Self::Review => "👁️",
        }
    }
}

impl std::fmt::Display for ChangeCommand {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// The actor that performed the change.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChangeActor {
    /// Direct user action coming from an external editor or a manual command.
    User,
    /// AI-assisted action produced through an LLM-generated diff.
    AiAssistant,
    /// Autonomous loop iteration.
    LoopAgent {
        /// The current iteration number of the loop.
        iteration: usize,
    },
    /// Multi-agent swarm participant.
    SwarmAgent {
        /// Unique identifier for the agent.
        agent_id: String,
        /// Role assigned to the agent, for example planner or coder.
        role: String,
    },
    /// An executor running a predefined plan.
    PlanExecutor {
        /// Unique identifier for the plan being executed.
        plan_id: String,
    },
}

impl ChangeActor {
    /// Short label suitable for metadata and log lines.
    ///
    /// The plan executor label exposes only the first eight characters
    /// of the plan identifier so the label stays bounded regardless of
    /// how long the identifier is. The truncation walks Unicode scalar
    /// values rather than bytes, so a multi byte identifier is never
    /// split in the middle of a codepoint.
    #[must_use]
    pub fn label(&self) -> String {
        match self {
            Self::User => "user".to_string(),
            Self::AiAssistant => "ai_assistant".to_string(),
            Self::LoopAgent { iteration } => format!("loop_agent_iter_{}", iteration),
            Self::SwarmAgent { agent_id, role } => format!("swarm_{}_{}", agent_id, role),
            Self::PlanExecutor { plan_id } => {
                let short: String = plan_id.chars().take(8).collect();
                format!("plan_{}", short)
            }
        }
    }
}

/// A single file change with diff statistics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileChange {
    /// Relative path from project root.
    pub path: PathBuf,
    /// Number of lines added.
    pub lines_added: usize,
    /// Number of lines removed.
    pub lines_removed: usize,
    /// Whether this is a new file.
    pub is_new: bool,
    /// Whether this file was deleted.
    pub is_deleted: bool,
    /// Unified diff content, truncated for storage.
    pub diff_snippet: Option<String>,
    /// Symbols such as functions or classes detected in this file.
    pub symbols_affected: Vec<String>,
}

impl FileChange {
    /// Net line change computed as added minus removed.
    #[must_use]
    pub fn net_lines(&self) -> isize {
        self.lines_added as isize - self.lines_removed as isize
    }

    /// Total lines changed computed as added plus removed.
    #[must_use]
    pub fn total_lines(&self) -> usize {
        self.lines_added + self.lines_removed
    }
}

/// Impact analysis result from CodeGraph inspection.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ImpactAnalysis {
    /// Files directly modified.
    pub files_modified: Vec<PathBuf>,
    /// CodeGraph nodes affected such as functions, classes or imports.
    pub nodes_affected: Vec<AffectedNode>,
    /// Potential downstream dependencies that might be affected.
    pub downstream_dependencies: Vec<DependencyImpact>,
    /// Public API changes that act as breaking change indicators.
    pub public_api_changes: Vec<PublicApiChange>,
    /// Risk level assessment.
    pub risk_level: RiskLevel,
    /// Summary text for human reading.
    pub summary: String,
}

/// A code entity affected by the change.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AffectedNode {
    /// Node identifier from CodeGraph.
    pub node_id: String,
    /// Entity type such as function or class.
    pub entity_type: String,
    /// Symbol name.
    pub name: String,
    /// File path.
    pub file_path: String,
    /// Whether this node was directly modified or merely touched.
    pub directly_modified: bool,
}

/// A downstream dependency that might be affected.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DependencyImpact {
    /// The dependent symbol name.
    pub dependent_name: String,
    /// File containing the dependent.
    pub file_path: String,
    /// Type of dependency such as calls, imports or inherits.
    pub relation_type: String,
    /// Risk description.
    pub risk_note: String,
}

/// A change to a public API surface.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PublicApiChange {
    /// Symbol name.
    pub symbol: String,
    /// File path.
    pub file_path: String,
    /// Type of change.
    pub change_type: PublicApiChangeType,
    /// Description of the change.
    pub description: String,
}

/// Type of public API change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PublicApiChangeType {
    /// Function signature changed, for example parameters or return type.
    SignatureChanged,
    /// Symbol was renamed.
    Renamed,
    /// Symbol was removed.
    Removed,
    /// New public symbol added.
    Added,
}

impl std::fmt::Display for PublicApiChangeType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::SignatureChanged => f.write_str("signature_changed"),
            Self::Renamed => f.write_str("renamed"),
            Self::Removed => f.write_str("removed"),
            Self::Added => f.write_str("added"),
        }
    }
}

/// Risk level assessment for the change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RiskLevel {
    /// Minimal risk with only internal changes and no public API impact.
    #[default]
    Low,
    /// Moderate risk with some dependencies affected and review recommended.
    Medium,
    /// High risk with public API changes and thorough review required.
    High,
    /// Critical risk with breaking changes detected and manual intervention needed.
    Critical,
}

impl RiskLevel {
    /// Emoji indicator.
    #[must_use]
    pub fn icon(&self) -> &'static str {
        match self {
            Self::Low => "🟢",
            Self::Medium => "🟡",
            Self::High => "🟠",
            Self::Critical => "🔴",
        }
    }
}

impl std::fmt::Display for RiskLevel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Low => f.write_str("Low"),
            Self::Medium => f.write_str("Medium"),
            Self::High => f.write_str("High"),
            Self::Critical => f.write_str("Critical"),
        }
    }
}

/// Structured metadata for a change record, persisted as JSON.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChangeMetadata {
    /// Unique change identifier, a UUID v4 in practice.
    pub change_id: ChangeId,
    /// Unix timestamp in seconds.
    pub timestamp: u64,
    /// ISO 8601 formatted timestamp.
    pub timestamp_iso: String,
    /// Who performed the change.
    pub actor: ChangeActor,
    /// What command triggered it.
    pub command: ChangeCommand,
    /// Exit status where zero means success.
    pub exit_code: i32,
    /// Whether the operation succeeded.
    pub success: bool,
    /// Wall-clock duration in milliseconds.
    pub duration_ms: u64,
    /// List of files changed.
    pub files_changed: Vec<String>,
    /// Symbols affected.
    pub symbols_changed: Vec<String>,
    /// Original goal or instruction when applicable.
    pub goal: Option<String>,
    /// Associated spec identifier when the change is linked to a spec.
    pub spec_id: Option<String>,
    /// Risk level assessment.
    pub risk_level: RiskLevel,
    /// Number of files modified.
    pub files_modified_count: usize,
    /// Total lines added across all files.
    pub total_lines_added: usize,
    /// Total lines removed across all files.
    pub total_lines_removed: usize,
    /// Whether this is a trivial change that needs minimal logging.
    pub is_trivial: bool,
}

/// Complete change record with all documentation components.
#[derive(Debug, Clone)]
pub struct ChangeRecord {
    /// Structured metadata.
    pub metadata: ChangeMetadata,
    /// Individual file changes.
    pub file_changes: Vec<FileChange>,
    /// Impact analysis from CodeGraph.
    pub impact_analysis: ImpactAnalysis,
    /// LLM-generated narrative used as the content of change.md.
    pub narrative: Option<String>,
    /// Design context when the change is linked to a spec.
    pub design_context: Option<String>,
    /// Full unified diff, optional and useful for large changes.
    pub full_diff: Option<String>,
}

impl ChangeRecord {
    /// Check whether this change is trivial and needs minimal documentation.
    ///
    /// A change is considered trivial when fewer than three files were
    /// modified, no public API changes were detected, and no downstream
    /// dependencies are affected. The three conditions are combined
    /// with a logical AND so any single condition being false makes the
    /// change non-trivial.
    #[must_use]
    pub fn is_trivial(&self) -> bool {
        self.file_changes.len() < 3
            && self.impact_analysis.public_api_changes.is_empty()
            && self.impact_analysis.downstream_dependencies.is_empty()
    }

    /// Short description used as the suffix of the change folder name.
    ///
    /// The description is derived from the goal when the record carries
    /// one, and from the command label plus the number of files
    /// otherwise. The string is sanitized so that only alphanumerics,
    /// dashes, underscores and spaces survive; every other character
    /// becomes an underscore. The result is then limited to sixty
    /// characters, trimmed of surrounding whitespace and with internal
    /// spaces converted to underscores, which keeps the value safe for
    /// use as a directory name on all supported platforms. The
    /// sanitization, truncation and conversion happen in a single pass
    /// over the input characters.
    #[must_use]
    pub fn short_description(&self) -> String {
        let fallback;
        let base: &str = match self.metadata.goal {
            Some(ref goal) => goal,
            None => {
                fallback = format!(
                    "{} {} files",
                    self.metadata.command.label(),
                    self.file_changes.len()
                );
                &fallback
            }
        };

        let mut sanitized = String::with_capacity(base.len().min(60));
        for c in base.chars().take(60) {
            if c.is_alphanumeric() || c == '-' || c == '_' || c == ' ' {
                sanitized.push(c);
            } else {
                sanitized.push('_');
            }
        }

        sanitized.trim().replace(' ', "_")
    }
}

/// Configuration for the change logger.
#[derive(Debug, Clone)]
pub struct ChangeLoggerConfig {
    /// Whether auto-logging is enabled.
    pub enabled: bool,
    /// Maximum number of change entries before rotation.
    pub max_entries: usize,
    /// Reserved for future use. The changelog is currently written to
    /// `<project_root>/.irvin/changes` regardless of this value.
    pub base_dir: String,
    /// Whether to generate full diff files.
    pub include_full_diff: bool,
    /// Maximum diff snippet length per file in characters.
    pub max_diff_snippet_len: usize,
}

impl Default for ChangeLoggerConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_entries: 500,
            base_dir: "irvin_changes".to_string(),
            include_full_diff: false,
            max_diff_snippet_len: 2000,
        }
    }
}

impl ChangeLoggerConfig {
    /// Load the configuration from environment variables.
    ///
    /// Every field currently falls back to the default value, so this
    /// constructor is equivalent to `Self::default()`. It exists so that
    /// callers expecting an environment-aware entry point can be wired
    /// without touching the call site once the environment parsing is
    /// implemented.
    #[must_use]
    pub fn from_env() -> Self {
        Self::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metadata_with(goal: Option<&str>) -> ChangeMetadata {
        ChangeMetadata {
            change_id: "test-id".to_string(),
            timestamp: 1_700_000_000,
            timestamp_iso: "2023-11-14T22:13:20Z".to_string(),
            actor: ChangeActor::User,
            command: ChangeCommand::Edit,
            exit_code: 0,
            success: true,
            duration_ms: 1500,
            files_changed: Vec::new(),
            symbols_changed: Vec::new(),
            goal: goal.map(str::to_string),
            spec_id: None,
            risk_level: RiskLevel::Low,
            files_modified_count: 0,
            total_lines_added: 0,
            total_lines_removed: 0,
            is_trivial: false,
        }
    }

    fn file_change(path: &str, added: usize, removed: usize) -> FileChange {
        FileChange {
            path: PathBuf::from(path),
            lines_added: added,
            lines_removed: removed,
            is_new: false,
            is_deleted: false,
            diff_snippet: None,
            symbols_affected: Vec::new(),
        }
    }

    fn record_with(goal: Option<&str>, files: Vec<FileChange>) -> ChangeRecord {
        ChangeRecord {
            metadata: metadata_with(goal),
            file_changes: files,
            impact_analysis: ImpactAnalysis::default(),
            narrative: None,
            design_context: None,
            full_diff: None,
        }
    }

    #[test]
    fn every_command_exposes_a_unique_label_and_icon() {
        let all = [
            (ChangeCommand::Edit, "Edit", "✏️"),
            (ChangeCommand::Plan, "Plan", "📋"),
            (ChangeCommand::Loop, "Loop", "🔄"),
            (ChangeCommand::Swarm, "Swarm", "🐝"),
            (ChangeCommand::Refactor, "Refactor", "🔧"),
            (ChangeCommand::Fix, "Fix", "🩹"),
            (ChangeCommand::Review, "Review", "👁️"),
        ];
        for (variant, label, icon) in all {
            assert_eq!(variant.label(), label);
            assert_eq!(variant.icon(), icon);
            assert_eq!(format!("{variant}"), label);
        }
    }

    #[test]
    fn actor_labels_cover_every_variant() {
        assert_eq!(ChangeActor::User.label(), "user");
        assert_eq!(ChangeActor::AiAssistant.label(), "ai_assistant");
        assert_eq!(
            ChangeActor::LoopAgent { iteration: 7 }.label(),
            "loop_agent_iter_7"
        );
        assert_eq!(
            ChangeActor::SwarmAgent {
                agent_id: "a1".to_string(),
                role: "coder".to_string(),
            }
            .label(),
            "swarm_a1_coder"
        );
    }

    #[test]
    fn plan_executor_label_truncates_to_eight_characters() {
        assert_eq!(
            ChangeActor::PlanExecutor {
                plan_id: "abcdefghijkl".to_string(),
            }
            .label(),
            "plan_abcdefgh"
        );
        assert_eq!(
            ChangeActor::PlanExecutor {
                plan_id: "abc".to_string(),
            }
            .label(),
            "plan_abc"
        );
    }

    #[test]
    fn plan_executor_label_handles_multi_byte_identifiers() {
        // The original implementation sliced bytes and would panic on
        // any plan id whose first eight bytes fell inside a codepoint.
        // The label must now return cleanly with a valid UTF-8 string.
        let label = ChangeActor::PlanExecutor {
            plan_id: "áéíóúñç-extra".to_string(),
        }
        .label();
        assert!(label.starts_with("plan_"));
        assert!(label.is_char_boundary(label.len()));
    }

    #[test]
    fn file_change_net_and_total_line_counts() {
        let fc = file_change("test.rs", 10, 3);
        assert_eq!(fc.net_lines(), 7);
        assert_eq!(fc.total_lines(), 13);
    }

    #[test]
    fn file_change_net_lines_can_be_negative() {
        let fc = file_change("test.rs", 1, 9);
        assert_eq!(fc.net_lines(), -8);
        assert_eq!(fc.total_lines(), 10);
    }

    #[test]
    fn every_risk_level_exposes_an_icon_and_a_display() {
        let all = [
            (RiskLevel::Low, "🟢", "Low"),
            (RiskLevel::Medium, "🟡", "Medium"),
            (RiskLevel::High, "🟠", "High"),
            (RiskLevel::Critical, "🔴", "Critical"),
        ];
        for (level, icon, name) in all {
            assert_eq!(level.icon(), icon);
            assert_eq!(format!("{level}"), name);
        }
    }

    #[test]
    fn public_api_change_type_display_is_snake_case() {
        assert_eq!(
            PublicApiChangeType::SignatureChanged.to_string(),
            "signature_changed"
        );
        assert_eq!(PublicApiChangeType::Renamed.to_string(), "renamed");
        assert_eq!(PublicApiChangeType::Removed.to_string(), "removed");
        assert_eq!(PublicApiChangeType::Added.to_string(), "added");
    }

    #[test]
    fn risk_level_default_is_low() {
        assert_eq!(RiskLevel::default(), RiskLevel::Low);
    }

    #[test]
    fn is_trivial_with_a_single_file_and_no_impact() {
        let record = record_with(Some("fix"), vec![file_change("a.rs", 1, 0)]);
        assert!(record.is_trivial());
    }

    #[test]
    fn is_trivial_false_with_three_files() {
        let record = record_with(
            Some("fix"),
            vec![
                file_change("a.rs", 1, 0),
                file_change("b.rs", 1, 0),
                file_change("c.rs", 1, 0),
            ],
        );
        assert!(!record.is_trivial());
    }

    #[test]
    fn is_trivial_false_with_a_public_api_change() {
        let mut record = record_with(Some("fix"), vec![file_change("a.rs", 1, 0)]);
        record.impact_analysis.public_api_changes.push(PublicApiChange {
            symbol: "foo".to_string(),
            file_path: "a.rs".to_string(),
            change_type: PublicApiChangeType::SignatureChanged,
            description: String::new(),
        });
        assert!(!record.is_trivial());
    }

    #[test]
    fn is_trivial_false_with_a_downstream_dependency() {
        let mut record = record_with(Some("fix"), vec![file_change("a.rs", 1, 0)]);
        record.impact_analysis.downstream_dependencies.push(DependencyImpact {
            dependent_name: "caller".to_string(),
            file_path: "b.rs".to_string(),
            relation_type: "calls".to_string(),
            risk_note: String::new(),
        });
        assert!(!record.is_trivial());
    }

    #[test]
    fn short_description_uses_the_goal_when_present() {
        let record = record_with(Some("Add authentication module"), Vec::new());
        assert_eq!(record.short_description(), "Add_authentication_module");
    }

    #[test]
    fn short_description_falls_back_to_command_and_file_count() {
        let record = record_with(None, vec![file_change("a.rs", 1, 0)]);
        assert_eq!(record.short_description(), "Edit_1_files");
    }

    #[test]
    fn short_description_replaces_unsafe_characters_with_underscores() {
        let record = record_with(Some("Fix auth/module: login()"), Vec::new());
        let desc = record.short_description();
        assert!(!desc.contains('/'));
        assert!(!desc.contains(':'));
        assert!(!desc.contains('('));
        assert!(!desc.contains(')'));
    }

    #[test]
    fn short_description_truncates_at_sixty_characters() {
        let long_goal: String = "a".repeat(120);
        let record = record_with(Some(&long_goal), Vec::new());
        assert_eq!(record.short_description().len(), 60);
    }

    #[test]
    fn short_description_collapses_spaces_after_truncation() {
        // Truncation happens before the spaces are converted to
        // underscores, so the final string must never contain a space.
        let record = record_with(Some("word word word word word word word word word word word word"), Vec::new());
        let desc = record.short_description();
        assert!(!desc.contains(' '));
        assert!(desc.len() <= 60);
    }

    #[test]
    fn short_description_preserves_unicode_letters() {
        let record = record_with(Some("Añadir módulo"), Vec::new());
        let desc = record.short_description();
        assert!(desc.contains('ñ'));
        assert!(desc.contains('ó'));
    }

    #[test]
    fn config_defaults_match_the_documented_values() {
        let config = ChangeLoggerConfig::default();
        assert!(config.enabled);
        assert_eq!(config.max_entries, 500);
        assert_eq!(config.base_dir, "irvin_changes");
        assert!(!config.include_full_diff);
        assert_eq!(config.max_diff_snippet_len, 2000);
    }

    #[test]
    fn config_from_env_is_equivalent_to_default() {
        let a = ChangeLoggerConfig::from_env();
        let b = ChangeLoggerConfig::default();
        assert_eq!(a.enabled, b.enabled);
        assert_eq!(a.max_entries, b.max_entries);
        assert_eq!(a.base_dir, b.base_dir);
        assert_eq!(a.include_full_diff, b.include_full_diff);
        assert_eq!(a.max_diff_snippet_len, b.max_diff_snippet_len);
    }

    #[test]
    fn serde_roundtrip_for_command_and_risk_level() {
        let cmd = ChangeCommand::Swarm;
        let json = serde_json::to_string(&cmd).unwrap();
        assert_eq!(json, "\"swarm\"");
        let back: ChangeCommand = serde_json::from_str(&json).unwrap();
        assert_eq!(back, cmd);

        let level = RiskLevel::Critical;
        let json = serde_json::to_string(&level).unwrap();
        assert_eq!(json, "\"critical\"");
        let back: RiskLevel = serde_json::from_str(&json).unwrap();
        assert_eq!(back, level);
    }

    #[test]
    fn serde_roundtrip_for_actor_with_payload() {
        let actor = ChangeActor::SwarmAgent {
            agent_id: "a1".to_string(),
            role: "coder".to_string(),
        };
        let json = serde_json::to_string(&actor).unwrap();
        let back: ChangeActor = serde_json::from_str(&json).unwrap();
        assert_eq!(back, actor);
    }
}
