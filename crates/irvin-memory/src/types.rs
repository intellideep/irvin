//! Core data types for the long-term memory system.
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::path::PathBuf;

/// Unique identifier for a memory entry.
pub type MemoryId = String;

/// Sentinel used by entries created outside an agent scope, such as
/// historian imports or test fixtures.
pub const DEFAULT_AGENT_ID: &str = "default";

/// How a memory was created.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FeedbackKind {
    /// User rejected a change during code review.
    RejectedChange,
    /// User explicitly created a memory note.
    ExplicitNote,
    /// System detected a repeated pattern.
    PatternDetected,
    /// User defined a project rule (Fase 2 - Guardian).
    RuleDefinition,
    /// System detected a rule violation (Fase 2 - Guardian).
    RuleViolation,
    /// Healer successfully fixed an error (Fase 4 - closed-loop).
    HealerFix,
}

impl std::fmt::Display for FeedbackKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::RejectedChange => write!(f, "rejected"),
            Self::ExplicitNote => write!(f, "note"),
            Self::PatternDetected => write!(f, "pattern"),
            Self::RuleDefinition => write!(f, "rule_definition"),
            Self::RuleViolation => write!(f, "rule_violation"),
            Self::HealerFix => write!(f, "healer_fix"),
        }
    }
}

impl std::str::FromStr for FeedbackKind {
    type Err = ();

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "rejected" => Ok(Self::RejectedChange),
            "note" => Ok(Self::ExplicitNote),
            "pattern" => Ok(Self::PatternDetected),
            "rule_definition" => Ok(Self::RuleDefinition),
            "rule_violation" => Ok(Self::RuleViolation),
            "healer_fix" => Ok(Self::HealerFix),
            _ => Err(()),
        }
    }
}

impl FeedbackKind {
    /// Get the emoji icon for this kind.
    #[must_use]
    pub fn icon(&self) -> &'static str {
        match self {
            Self::RejectedChange => "🚫",
            Self::ExplicitNote => "📝",
            Self::PatternDetected => "🔍",
            Self::RuleDefinition => "📏",
            Self::RuleViolation => "⚠️",
            Self::HealerFix => "🩹",
        }
    }

    /// Check if this kind should be injected into LLM prompts.
    #[must_use]
    pub fn should_inject(&self) -> bool {
        matches!(
            self,
            Self::ExplicitNote
                | Self::RuleDefinition
                | Self::HealerFix
                | Self::PatternDetected
        )
    }

    /// Get priority for injection (higher = more important).
    #[must_use]
    pub fn injection_priority(&self) -> u8 {
        match self {
            Self::RuleDefinition => 100,
            Self::HealerFix => 90,
            Self::ExplicitNote => 80,
            Self::PatternDetected => 70,
            Self::RuleViolation => 60,
            Self::RejectedChange => 50,
        }
    }
}

/// Priority level for memory injection into the SSM ledger.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum MemoryPriority {
    /// Rarely injected (historical reference only).
    Low,
    /// Injected when similarity > 0.80.
    Normal,
    /// Always injected when file/symbol context matches.
    High,
    /// Always injected regardless of context.
    Critical,
}

impl Default for MemoryPriority {
    fn default() -> Self {
        Self::Normal
    }
}

impl std::fmt::Display for MemoryPriority {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Low => write!(f, "low"),
            Self::Normal => write!(f, "normal"),
            Self::High => write!(f, "high"),
            Self::Critical => write!(f, "critical"),
        }
    }
}

impl std::str::FromStr for MemoryPriority {
    type Err = ();

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "low" | "l" => Ok(Self::Low),
            "normal" | "n" | "medium" | "m" => Ok(Self::Normal),
            "high" | "h" => Ok(Self::High),
            "critical" | "c" => Ok(Self::Critical),
            _ => Err(()),
        }
    }
}

impl MemoryPriority {
    /// Parse from a SDK string.
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "low" | "l" => Some(Self::Low),
            "normal" | "n" | "medium" | "m" => Some(Self::Normal),
            "high" | "h" => Some(Self::High),
            "critical" | "c" => Some(Self::Critical),
            _ => None,
        }
    }

    /// Minimum cosine similarity for automatic injection.
    #[must_use]
    pub fn similarity_threshold(&self) -> f32 {
        match self {
            Self::Low => 0.90,
            Self::Normal => 0.80,
            Self::High => 0.60,
            Self::Critical => 0.0,
        }
    }
}

/// Scope of relevance for a memory entry.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryScope {
    /// File path patterns (glob-like, e.g., "src/auth/*").
    pub file_patterns: Vec<String>,
    /// Specific file paths this memory applies to.
    pub file_paths: Vec<PathBuf>,
    /// Symbol names (functions, classes) this memory relates to.
    pub symbols: HashSet<String>,
    /// File extensions this memory applies to (e.g., "rs", "py").
    pub extensions: HashSet<String>,
}

impl MemoryScope {
    /// Create a global scope (matches everything).
    #[must_use]
    pub fn global() -> Self {
        Self::default()
    }

    /// Create a scope for a specific file.
    #[must_use]
    pub fn for_file(path: PathBuf) -> Self {
        Self {
            file_paths: vec![path],
            ..Default::default()
        }
    }

    /// Create a scope for specific symbols.
    #[must_use]
    pub fn for_symbols(symbols: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            symbols: symbols.into_iter().map(Into::into).collect(),
            ..Default::default()
        }
    }

    /// Check if this scope matches the given context.
    #[must_use]
    pub fn matches(&self, file_path: Option<&str>, symbols: &[String]) -> bool {
        let is_global = self.file_patterns.is_empty()
            && self.file_paths.is_empty()
            && self.symbols.is_empty()
            && self.extensions.is_empty();

        if is_global {
            return true;
        }

        // Check file path match
        let file_match = if self.file_paths.is_empty() && self.file_patterns.is_empty() {
            true
        } else if let Some(path) = file_path {
            let path_matches = self.file_paths.iter().any(|fp| {
                fp.to_string_lossy() == path
            });
            let pattern_matches = self.file_patterns.iter().any(|pat| {
                Self::glob_match(pat, path)
            });
            path_matches || pattern_matches
        } else {
            false
        };

        // Check symbol match
        let symbol_match = if self.symbols.is_empty() || symbols.is_empty() {
            true
        } else {
            symbols.iter().any(|s| self.symbols.contains(s))
        };

        // Check extension match
        let ext_match = if self.extensions.is_empty() {
            true
        } else if let Some(path) = file_path {
            if let Some(ext) = PathBuf::from(path).extension().and_then(|e| e.to_str()) {
                self.extensions.contains(ext)
            } else {
                false
            }
        } else {
            false
        };

        file_match && symbol_match && ext_match
    }

    /// Simple glob matching (supports `*` wildcard).
    fn glob_match(pattern: &str, text: &str) -> bool {
        if pattern == "*" {
            return true;
        }
        if let Some(suffix) = pattern.strip_prefix('*') {
            return text.ends_with(suffix);
        }
        if let Some(prefix) = pattern.strip_suffix('*') {
            return text.starts_with(prefix);
        }
        text.contains(pattern)
    }
}

/// A single memory entry in the long-term memory system.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryEntry {
    /// Unique identifier.
    pub id: MemoryId,
    /// Natural language description of the memory.
    pub content: String,
    /// How this memory was created.
    pub kind: FeedbackKind,
    /// Priority level for injection.
    pub priority: MemoryPriority,
    /// Scope of relevance.
    pub scope: MemoryScope,
    /// The original diff that was rejected (if applicable).
    pub rejected_diff: Option<String>,
    /// User-provided explanation.
    pub explanation: Option<String>,
    /// Embedding vector (384-dim) for semantic search.
    #[serde(skip)]
    pub embedding: Option<Vec<f32>>,
    /// Timestamp of creation (Unix seconds).
    pub created_at: u64,
    /// Timestamp of last access (Unix seconds).
    pub last_accessed: u64,
    /// Number of times this memory has been retrieved.
    pub access_count: u64,
    /// Whether this memory is active.
    pub active: bool,
    /// Tags for categorization.
    pub tags: Vec<String>,
    /// Agent ID for per-agent isolation.
    pub agent_id: String,
}

impl MemoryEntry {
    /// Create a memory from a rejected change.
    #[must_use]
    pub fn from_rejection(
        content: String,
        agent_id: impl Into<String>,
        file_path: Option<PathBuf>,
        diff: Option<String>,
        explanation: Option<String>,
        symbols: Vec<String>,
    ) -> Self {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let mut scope = MemoryScope::default();
        if let Some(fp) = file_path {
            scope.file_paths.push(fp);
        }
        for sym in symbols {
            scope.symbols.insert(sym);
        }
        Self {
            id: format!("mem_{}", uuid::Uuid::new_v4()),
            content,
            kind: FeedbackKind::RejectedChange,
            priority: MemoryPriority::High,
            scope,
            rejected_diff: diff,
            explanation,
            embedding: None,
            created_at: now,
            last_accessed: now,
            access_count: 0,
            active: true,
            tags: vec!["rejected".to_string()],
            agent_id: agent_id.into(),
        }
    }

    /// Create a memory from an explicit note.
    #[must_use]
    pub fn from_note(
        content: String,
        agent_id: impl Into<String>,
        scope: MemoryScope,
        priority: MemoryPriority,
        tags: Vec<String>,
        explanation: Option<String>,
    ) -> Self {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        Self {
            id: format!("mem_{}", uuid::Uuid::new_v4()),
            content,
            kind: FeedbackKind::ExplicitNote,
            priority,
            scope,
            rejected_diff: None,
            explanation,
            embedding: None,
            created_at: now,
            last_accessed: now,
            access_count: 0,
            active: true,
            tags,
            agent_id: agent_id.into(),
        }
    }

    /// Record an access to this memory.
    pub fn record_access(&mut self) {
        self.last_accessed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        self.access_count += 1;
    }

    /// Age in days since creation.
    #[must_use]
    pub fn age_days(&self) -> u64 {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        now.saturating_sub(self.created_at) / 86400
    }

    /// Days since last access.
    #[must_use]
    pub fn days_since_access(&self) -> u64 {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        now.saturating_sub(self.last_accessed) / 86400
    }

    /// Compute a relevance score for the given context.
    #[must_use]
    pub fn relevance_score(&self, file_path: Option<&str>, symbols: &[String]) -> f32 {
        if !self.active {
            return 0.0;
        }
        // Base scores lowered so that a High entry without scope match stays below 0.8
        let mut score: f32 = match self.priority {
            MemoryPriority::Low => 0.10,
            MemoryPriority::Normal => 0.30,
            MemoryPriority::High => 0.50,
            MemoryPriority::Critical => 0.90,
        };
        if self.scope.matches(file_path, symbols) {
            score += 0.3;
        }
        // Recency bonus (newer = slightly preferred)
        let age_days = self.age_days() as f32;
        let recency = 1.0 / (1.0 + age_days / 30.0);
        score += recency * 0.1;
        // Access frequency bonus (log scale) - raised cap from 2.0 to 5.0 so that
        // entries with very different access counts produce distinguishable scores.
        let freq_bonus = (self.access_count as f32).ln_1p().min(5.0) / 10.0;
        score += freq_bonus;
        score.min(1.0)
    }

    /// Format for display in the terminal.
    #[must_use]
    pub fn format_display(&self) -> String {
        let age = self.age_days();
        let age_str = if age == 0 {
            "today".to_string()
        } else if age == 1 {
            "1 day ago".to_string()
        } else {
            format!("{} days ago", age)
        };

        let scope_str = if self.scope.file_paths.is_empty() && self.scope.symbols.is_empty() {
            "global".to_string()
        } else {
            let mut parts = Vec::new();
            for fp in &self.scope.file_paths {
                parts.push(fp.display().to_string());
            }
            for sym in &self.scope.symbols {
                parts.push(sym.clone());
            }
            parts.join(", ")
        };

        format!(
            "{} [{}] {} ({} ago, accessed {}x)\n   Scope: {}\n   Tags: {}",
            self.kind.icon(),
            self.priority,
            self.content,
            age_str,
            self.access_count,
            scope_str,
            if self.tags.is_empty() {
                "none".to_string()
            } else {
                self.tags.join(", ")
            }
        )
    }

    /// Create a MemoryEntry from a HistorianEntry for unified display.
    #[must_use]
    pub fn from_historian(
        entry: &crate::historian::HistorianEntry,
        agent_id: impl Into<String>,
    ) -> Self {
        let content = format!(
            "{} {} — {}: {}",
            entry.decision_category.icon(),
            entry.date_iso,
            entry.decision_category.label(),
            entry.commit_message
        );
        let mut scope = MemoryScope::default();
        for file in &entry.affected_files {
            scope.file_paths.push(std::path::PathBuf::from(file));
        }
        for symbol in &entry.affected_symbols {
            scope.symbols.insert(symbol.clone());
        }
        Self {
            id: entry.id.clone(),
            content,
            kind: FeedbackKind::ExplicitNote,
            priority: MemoryPriority::High,
            scope,
            rejected_diff: None,
            explanation: Some(entry.reasoning.clone()),
            embedding: None,
            created_at: entry.timestamp,
            last_accessed: entry.timestamp,
            access_count: 0,
            active: true,
            tags: vec!["historian".to_string(), entry.decision_category.to_string()],
            agent_id: agent_id.into(),
        }
    }
}

/// Aggregated statistics about the memory system.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MemoryStats {
    /// Total active memories.
    pub active_count: usize,
    /// Total inactive (deactivated) memories.
    pub inactive_count: usize,
    /// Memories by kind.
    pub by_kind: std::collections::HashMap<String, usize>,
    /// Memories by priority.
    pub by_priority: std::collections::HashMap<String, usize>,
    /// Total accesses across all memories.
    pub total_accesses: u64,
    /// Average age in days.
    pub average_age_days: f64,
    /// Total number of entries.
    pub total_count: usize,
}

impl MemoryStats {
    /// Compute statistics from a list of entries.
    #[must_use]
    pub fn from_entries(entries: &[MemoryEntry]) -> Self {
        let mut stats = Self::default();
        let mut total_age = 0u64;

        for entry in entries {
            if entry.active {
                stats.active_count += 1;
            } else {
                stats.inactive_count += 1;
            }

            *stats
                .by_kind
                .entry(entry.kind.to_string())
                .or_insert(0) += 1;
            *stats
                .by_priority
                .entry(entry.priority.to_string())
                .or_insert(0) += 1;

            stats.total_accesses += entry.access_count;
            total_age += entry.age_days();
        }

        stats.total_count = entries.len();

        if !entries.is_empty() {
            stats.average_age_days = total_age as f64 / entries.len() as f64;
        }

        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_entry_from_rejection_populates_all_fields() {
        let entry = MemoryEntry::from_rejection(
            "Don't change auth function signature".to_string(),
            "agent-1",
            Some(PathBuf::from("src/auth.rs")),
            Some("- fn auth() -> bool\n+ fn auth(user: User) -> bool".to_string()),
            Some("Breaking change to public API".to_string()),
            vec!["auth".to_string()],
        );

        assert_eq!(entry.kind, FeedbackKind::RejectedChange);
        assert_eq!(entry.priority, MemoryPriority::High);
        assert!(entry.active);
        assert_eq!(entry.scope.file_paths.len(), 1);
        assert_eq!(entry.scope.file_paths[0], PathBuf::from("src/auth.rs"));
        assert!(entry.scope.symbols.contains("auth"));
        assert_eq!(entry.agent_id, "agent-1");
        assert!(entry.rejected_diff.is_some());
        assert!(entry.explanation.is_some());
    }

    #[test]
    fn memory_entry_from_note_respects_priority_and_scope() {
        let scope = MemoryScope::for_file(PathBuf::from("src/config.rs"));
        let entry = MemoryEntry::from_note(
            "Always use environment variables for secrets".to_string(),
            "agent-2",
            scope,
            MemoryPriority::Critical,
            vec!["security".to_string()],
            Some("Security best practice".to_string()),
        );

        assert_eq!(entry.kind, FeedbackKind::ExplicitNote);
        assert_eq!(entry.priority, MemoryPriority::Critical);
        assert_eq!(entry.scope.file_paths.len(), 1);
        assert!(entry.tags.contains(&"security".to_string()));
        assert_eq!(entry.agent_id, "agent-2");
    }

    #[test]
    fn memory_scope_global_matches_any_context() {
        let scope = MemoryScope::global();
        assert!(scope.matches(Some("any/file.rs"), &["any_symbol".to_string()]));
        assert!(scope.matches(None, &[]));
        assert!(scope.matches(Some("any/path.py"), &["function".to_string()]));
    }

    #[test]
    fn memory_scope_file_match_respects_exact_paths() {
        let scope = MemoryScope::for_file(PathBuf::from("src/auth.rs"));
        assert!(scope.matches(Some("src/auth.rs"), &[]));
        assert!(!scope.matches(Some("src/db.rs"), &[]));
        assert!(!scope.matches(Some("src/auth.rs.bak"), &[]));
    }

    #[test]
    fn memory_scope_symbol_match_requires_exact_symbol() {
        let scope = MemoryScope::for_symbols(vec!["validate_token", "authenticate"]);
        assert!(scope.matches(None, &["validate_token".to_string()]));
        assert!(scope.matches(None, &["authenticate".to_string()]));
        assert!(!scope.matches(None, &["validate".to_string()]));
        assert!(!scope.matches(None, &["unrelated".to_string()]));
    }

    #[test]
    fn memory_scope_matches_respects_extensions() {
        let mut scope = MemoryScope::default();
        scope.extensions.insert("rs".to_string());

        assert!(scope.matches(Some("src/main.rs"), &[]));
        assert!(!scope.matches(Some("src/main.py"), &[]));
        assert!(!scope.matches(None, &[]));
    }

    #[test]
    fn memory_scope_combines_file_and_symbol_constraints() {
        let mut scope = MemoryScope::default();
        scope.file_paths.push(PathBuf::from("src/auth.rs"));
        scope.symbols.insert("validate".to_string());

        assert!(scope.matches(Some("src/auth.rs"), &["validate".to_string()]));
        assert!(!scope.matches(Some("src/db.rs"), &["validate".to_string()]));
        assert!(!scope.matches(Some("src/auth.rs"), &["other".to_string()]));
    }

    #[test]
    fn memory_priority_ordering_is_strict() {
        assert!(MemoryPriority::Critical > MemoryPriority::High);
        assert!(MemoryPriority::High > MemoryPriority::Normal);
        assert!(MemoryPriority::Normal > MemoryPriority::Low);
        assert!(MemoryPriority::Critical > MemoryPriority::Low);
    }

    #[test]
    fn memory_priority_from_str_handles_aliases() {
        assert_eq!(MemoryPriority::from_str_opt("critical"), Some(MemoryPriority::Critical));
        assert_eq!(MemoryPriority::from_str_opt("c"), Some(MemoryPriority::Critical));
        assert_eq!(MemoryPriority::from_str_opt("HIGH"), Some(MemoryPriority::High));
        assert_eq!(MemoryPriority::from_str_opt("h"), Some(MemoryPriority::High));
        assert_eq!(MemoryPriority::from_str_opt("normal"), Some(MemoryPriority::Normal));
        assert_eq!(MemoryPriority::from_str_opt("medium"), Some(MemoryPriority::Normal));
        assert_eq!(MemoryPriority::from_str_opt("low"), Some(MemoryPriority::Low));
        assert_eq!(MemoryPriority::from_str_opt("invalid"), None);
        assert_eq!(MemoryPriority::from_str_opt(""), None);
    }

    #[test]
    fn relevance_score_rewards_matching_context() {
        let entry = MemoryEntry::from_note(
            "Test memory".to_string(),
            "agent-1",
            MemoryScope::for_file(PathBuf::from("src/auth.rs")),
            MemoryPriority::High,
            vec![],
            None,
        );

        let score_match = entry.relevance_score(Some("src/auth.rs"), &[]);
        let score_no_match = entry.relevance_score(Some("src/db.rs"), &[]);
        assert!(score_match > score_no_match);
        assert!(score_match > 0.7);
        assert!(score_no_match < 0.8);
    }

    #[test]
    fn relevance_score_respects_active_flag() {
        let mut entry = MemoryEntry::from_note(
            "Test".to_string(),
            "agent-1",
            MemoryScope::global(),
            MemoryPriority::Normal,
            vec![],
            None,
        );

        entry.active = false;
        assert_eq!(entry.relevance_score(None, &[]), 0.0);
    }

    #[test]
    fn relevance_score_increases_with_access_count() {
        let mut entry = MemoryEntry::from_note(
            "Test".to_string(),
            "agent-1",
            MemoryScope::global(),
            MemoryPriority::Normal,
            vec![],
            None,
        );

        let score_0 = entry.relevance_score(None, &[]);
        entry.access_count = 10;
        let score_10 = entry.relevance_score(None, &[]);
        entry.access_count = 100;
        let score_100 = entry.relevance_score(None, &[]);

        assert!(score_10 > score_0);
        assert!(score_100 > score_10);
        assert!(score_100 <= 1.0);
    }

    #[test]
    fn record_access_increments_count_and_updates_timestamp() {
        let mut entry = MemoryEntry::from_note(
            "Test".to_string(),
            "agent-1",
            MemoryScope::global(),
            MemoryPriority::Normal,
            vec![],
            None,
        );

        let initial_accessed = entry.last_accessed;
        assert_eq!(entry.access_count, 0);

        std::thread::sleep(std::time::Duration::from_millis(10));
        entry.record_access();
        assert_eq!(entry.access_count, 1);
        assert!(entry.last_accessed >= initial_accessed);

        entry.record_access();
        assert_eq!(entry.access_count, 2);
    }

    #[test]
    fn age_days_computes_correctly() {
        let mut entry = MemoryEntry::from_note(
            "Test".to_string(),
            "agent-1",
            MemoryScope::global(),
            MemoryPriority::Normal,
            vec![],
            None,
        );

        assert_eq!(entry.age_days(), 0);

        entry.created_at -= 86400;
        assert_eq!(entry.age_days(), 1);

        entry.created_at -= 86400 * 6;
        assert_eq!(entry.age_days(), 7);
    }

    #[test]
    fn memory_stats_aggregates_correctly() {
        let entries = vec![
            MemoryEntry::from_note(
                "Note 1".to_string(),
                "agent-1",
                MemoryScope::global(),
                MemoryPriority::High,
                vec![],
                None,
            ),
            MemoryEntry::from_rejection(
                "Rejected".to_string(),
                "agent-2",
                None,
                None,
                None,
                vec![],
            ),
            {
                let mut e = MemoryEntry::from_note(
                    "Note 2".to_string(),
                    "agent-1",
                    MemoryScope::global(),
                    MemoryPriority::Normal,
                    vec![],
                    None,
                );
                e.access_count = 5;
                e
            },
        ];

        let stats = MemoryStats::from_entries(&entries);
        assert_eq!(stats.active_count, 3);
        assert_eq!(stats.inactive_count, 0);
        assert_eq!(stats.total_count, 3);
        assert_eq!(stats.total_accesses, 5);

        assert_eq!(stats.by_kind.get("note"), Some(&2));
        assert_eq!(stats.by_kind.get("rejected"), Some(&1));

        assert_eq!(stats.by_priority.get("high"), Some(&2));
        assert_eq!(stats.by_priority.get("normal"), Some(&1));
    }

    #[test]
    fn memory_stats_handles_empty_list() {
        let entries: Vec<MemoryEntry> = vec![];
        let stats = MemoryStats::from_entries(&entries);
        assert_eq!(stats.total_count, 0);
        assert_eq!(stats.active_count, 0);
        assert_eq!(stats.average_age_days, 0.0);
    }

    #[test]
    fn format_display_includes_all_fields() {
        let entry = MemoryEntry::from_note(
            "Always use async/await".to_string(),
            "agent-1",
            MemoryScope::global(),
            MemoryPriority::Normal,
            vec!["best-practice".to_string()],
            None,
        );

        let display = entry.format_display();
        assert!(display.contains("📝"));
        assert!(display.contains("normal"));
        assert!(display.contains("async/await"));
        assert!(display.contains("best-practice"));
        assert!(display.contains("global"));
    }

    #[test]
    fn format_display_handles_empty_tags() {
        let entry = MemoryEntry::from_note(
            "Simple note".to_string(),
            "agent-1",
            MemoryScope::global(),
            MemoryPriority::Normal,
            vec![],
            None,
        );

        let display = entry.format_display();
        assert!(display.contains("none"));
    }

    #[test]
    fn glob_match_handles_wildcards() {
        assert!(MemoryScope::glob_match("*", "anything"));
        assert!(MemoryScope::glob_match("*.rs", "main.rs"));
        assert!(!MemoryScope::glob_match("*.rs", "main.py"));
        assert!(MemoryScope::glob_match("src/*", "src/main.rs"));
        assert!(!MemoryScope::glob_match("src/*", "lib/main.rs"));
        assert!(MemoryScope::glob_match("test", "test_file.rs"));
        assert!(!MemoryScope::glob_match("test", "other_file.rs"));
    }

    #[test]
    fn feedback_kind_icons_are_unique() {
        let kinds = vec![
            FeedbackKind::RejectedChange,
            FeedbackKind::ExplicitNote,
            FeedbackKind::PatternDetected,
            FeedbackKind::RuleDefinition,
            FeedbackKind::RuleViolation,
            FeedbackKind::HealerFix,
        ];

        let icons: Vec<&str> = kinds.iter().map(|k| k.icon()).collect();
        let unique: HashSet<&str> = icons.iter().copied().collect();
        assert_eq!(icons.len(), unique.len());
    }

    #[test]
    fn feedback_kind_should_inject_filters_correctly() {
        assert!(FeedbackKind::ExplicitNote.should_inject());
        assert!(FeedbackKind::RuleDefinition.should_inject());
        assert!(FeedbackKind::HealerFix.should_inject());
        assert!(FeedbackKind::PatternDetected.should_inject());
        assert!(!FeedbackKind::RejectedChange.should_inject());
        assert!(!FeedbackKind::RuleViolation.should_inject());
    }

    #[test]
    fn feedback_kind_injection_priority_is_ordered() {
        assert!(FeedbackKind::RuleDefinition.injection_priority() > FeedbackKind::HealerFix.injection_priority());
        assert!(FeedbackKind::HealerFix.injection_priority() > FeedbackKind::ExplicitNote.injection_priority());
        assert!(FeedbackKind::ExplicitNote.injection_priority() > FeedbackKind::PatternDetected.injection_priority());
    }

    #[test]
    fn similarity_threshold_decreases_with_priority() {
        assert!(MemoryPriority::Low.similarity_threshold() > MemoryPriority::Normal.similarity_threshold());
        assert!(MemoryPriority::Normal.similarity_threshold() > MemoryPriority::High.similarity_threshold());
        assert!(MemoryPriority::High.similarity_threshold() > MemoryPriority::Critical.similarity_threshold());
        assert_eq!(MemoryPriority::Critical.similarity_threshold(), 0.0);
    }

    #[test]
    fn from_historian_creates_valid_entry() {
        let historian_entry = crate::historian::HistorianEntry {
            id: "hist_test_001".to_string(),
            commit_hash_full: "a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4".to_string(),
            commit_body: "Detailed body of the test commit".to_string(),
            commit_hash: "abc123".to_string(),
            timestamp: 1234567890,
            author: "developer".to_string(),
            commit_message: "Fix bug".to_string(),
            affected_files: vec!["src/main.rs".to_string()],
            affected_symbols: vec!["main".to_string()],
            decision_category: crate::historian::DecisionCategory::BugFix,
            date_iso: "2024-01-01T00:00:00Z".to_string(),
            reasoning: "Fixed critical bug".to_string(),
            indexed_at: 1234567890,
        };

        let entry = MemoryEntry::from_historian(&historian_entry, "agent-1");

        assert_eq!(entry.kind, FeedbackKind::ExplicitNote);
        assert_eq!(entry.priority, MemoryPriority::High);
        assert!(entry.tags.contains(&"historian".to_string()));
        assert_eq!(entry.agent_id, "agent-1");
        assert_eq!(entry.created_at, 1234567890);
        assert!(entry.scope.file_paths.contains(&PathBuf::from("src/main.rs")));
        assert!(entry.scope.symbols.contains("main"));
    }

    #[test]
    fn test_memory_scope_matches_global() {
        let scope = MemoryScope::global();
        assert!(scope.matches(Some("any/file.rs"), &["any_symbol".to_string()]));
        assert!(scope.matches(None, &[]));
    }

    #[test]
    fn test_memory_scope_matches_specific_file() {
        let scope = MemoryScope::for_file(PathBuf::from("src/auth.rs"));

        assert!(scope.matches(Some("src/auth.rs"), &[]));
        assert!(!scope.matches(Some("src/api.rs"), &[]));
        assert!(!scope.matches(None, &[]));
    }

    #[test]
    fn test_memory_scope_matches_symbols() {
        let scope = MemoryScope::for_symbols(vec!["login", "authenticate"]);

        assert!(scope.matches(None, &["login".to_string()]));
        assert!(scope.matches(None, &["authenticate".to_string()]));
        assert!(!scope.matches(None, &["logout".to_string()]));
    }

    #[test]
    fn test_memory_scope_glob_matching() {
        let mut scope = MemoryScope::default();
        scope.file_patterns.push("src/auth/*".to_string());

        assert!(scope.matches(Some("src/auth/login.rs"), &[]));
        assert!(scope.matches(Some("src/auth/register.rs"), &[]));
        assert!(!scope.matches(Some("src/api/users.rs"), &[]));
    }

    #[test]
    fn test_memory_scope_glob_wildcard_patterns() {
        let mut scope = MemoryScope::default();
        scope.file_patterns.push("*.rs".to_string());

        assert!(scope.matches(Some("main.rs"), &[]));
        assert!(scope.matches(Some("lib.rs"), &[]));
        assert!(!scope.matches(Some("main.py"), &[]));
    }

    #[test]
    fn test_memory_scope_extension_matching() {
        let mut scope = MemoryScope::default();
        scope.extensions.insert("rs".to_string());
        scope.extensions.insert("toml".to_string());

        assert!(scope.matches(Some("main.rs"), &[]));
        assert!(scope.matches(Some("Cargo.toml"), &[]));
        assert!(!scope.matches(Some("script.py"), &[]));
    }

    #[test]
    fn test_relevance_score_with_scope_match() {
        let entry = MemoryEntry::from_note(
            "Test memory".to_string(),
            "default",
            MemoryScope::for_file(PathBuf::from("src/auth.rs")),
            MemoryPriority::High,
            vec![],
            None,
        );

        assert!(
            entry.scope.matches(Some("src/auth.rs"), &[]),
            "scope MUST match the file it was constructed with"
        );
        assert!(
            !entry.scope.matches(Some("src/api.rs"), &[]),
            "scope MUST NOT match an unrelated file"
        );

        let score_with_match = entry.relevance_score(Some("src/auth.rs"), &[]);
        let score_without_match = entry.relevance_score(Some("src/api.rs"), &[]);

        let delta = score_with_match - score_without_match;
        assert!(
            delta > 0.25,
            "scope match should boost score by ~0.3; got with_match={:.4}, without_match={:.4}, delta={:.4}",
            score_with_match,
            score_without_match,
            delta
        );
    }

    #[test]
    fn test_relevance_score_priority_weighting() {
        let critical = MemoryEntry::from_note(
            "Critical".to_string(),
            "default",
            MemoryScope::default(),
            MemoryPriority::Critical,
            vec![],
            None,
        );

        let low = MemoryEntry::from_note(
            "Low".to_string(),
            "default",
            MemoryScope::default(),
            MemoryPriority::Low,
            vec![],
            None,
        );

        let score_critical = critical.relevance_score(None, &[]);
        let score_low = low.relevance_score(None, &[]);

        assert!(score_critical > score_low);
    }

    #[test]
    fn test_relevance_score_access_frequency_bonus() {
        let mut entry = MemoryEntry::from_note(
            "Test".to_string(),
            "default",
            MemoryScope::default(),
            MemoryPriority::Normal,
            vec![],
            None,
        );

        let score_zero_access = entry.relevance_score(None, &[]);

        // Simulate multiple accesses
        for _ in 0..10 {
            entry.record_access();
        }

        let score_many_access = entry.relevance_score(None, &[]);

        assert!(score_many_access > score_zero_access);
    }

    #[test]
    fn test_similarity_threshold_by_priority() {
        assert_eq!(MemoryPriority::Critical.similarity_threshold(), 0.0);
        assert_eq!(MemoryPriority::High.similarity_threshold(), 0.60);
        assert_eq!(MemoryPriority::Normal.similarity_threshold(), 0.80);
        assert_eq!(MemoryPriority::Low.similarity_threshold(), 0.90);
    }

    #[test]
    fn test_feedback_kind_icon_display() {
        assert!(!FeedbackKind::RejectedChange.icon().is_empty());
        assert!(!FeedbackKind::ExplicitNote.icon().is_empty());
        assert!(!FeedbackKind::RuleDefinition.icon().is_empty());
    }

    #[test]
    fn test_feedback_kind_injection_priority() {
        assert!(FeedbackKind::RuleDefinition.injection_priority() >
                FeedbackKind::ExplicitNote.injection_priority());
        assert!(FeedbackKind::ExplicitNote.injection_priority() >
                FeedbackKind::RejectedChange.injection_priority());
    }
}
