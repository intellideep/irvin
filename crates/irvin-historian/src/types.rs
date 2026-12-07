//! Core data types for the Project Historian.
//!
//! The historian answers "why does this code look the way it does?" by
//! linking every Git commit to the symbols and files it touched, to the
//! reasoning extracted from the commit message, and to a semantic
//! embedding that lets callers search over the history in natural
//! language.
//!
//! The module defines three pieces. [`HistorianEntry`] is the indexed
//! record for a single commit. [`DecisionCategory`] classifies that
//! commit into a coarse bucket (feature, fix, refactor, and so on) so a
//! caller can filter history by intent without reading the messages.
//! [`HistorianQueryResult`] packages the entries that matched a query
//! together with a chronological narrative ready to be shown to a user
//! or fed back to an LLM.
//!
//! Everything here is pure data plus small, deterministic helpers. No
//! filesystem access, no embedder, no network. The indexer crate is what
//! brings those together; this module is what the indexer produces and
//! what downstream consumers read.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Identifier of a single historian entry.
///
/// Generated as `hist_<uuid v4>` when the entry is created. Opaque to
/// the caller: the only contract is that it is unique within the index
/// and stable for the lifetime of the entry.
pub type HistorianEntryId = String;

/// Marker phrases that signal the start of an explicit "why" clause in
/// a commit message or body.
///
/// All entries are lowercase because the check is performed against a
/// lowercased copy of each line. The list covers the phrasings that show
/// up in practice: structured prefixes like `Why:` and `Rationale:`, and
/// narrative openers like `Because` and `We decided`.
const REASONING_MARKERS: &[&str] = &[
    "why:",
    "reason:",
    "because",
    "motivation:",
    "rationale:",
    "this change",
    "we decided",
    "in order to",
    "to fix",
    "this pr",
    "this commit",
    "needed to",
    "required for",
];

/// A single indexed commit.
///
/// Created by the indexer from a Git log entry. The `reasoning` field is
/// derived at construction time from the message and body; it captures
/// the "why" of the change and is the field that downstream consumers
/// usually want to surface first. The `embedding_text` method returns
/// the text that was embedded for this entry and is exposed so tests
/// and debugging tools can reconstruct it without re-reading the
/// embedder.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HistorianEntry {
    /// Unique identifier, generated at construction time.
    pub id: HistorianEntryId,
    /// Short commit hash, typically the first eight characters.
    pub commit_hash: String,
    /// Full commit hash. Used as the deduplication key during
    /// incremental indexing.
    pub commit_hash_full: String,
    /// First line of the commit message.
    pub commit_message: String,
    /// Body of the commit message. Empty when the commit has only a
    /// subject line, which is the common case for small changes.
    pub commit_body: String,
    /// Author name or email as reported by Git.
    pub author: String,
    /// Commit timestamp in seconds since the Unix epoch.
    pub timestamp: u64,
    /// Human readable form of `timestamp`, formatted as
    /// `%Y-%m-%d %H:%M:%S UTC` for display.
    pub date_iso: String,
    /// Files touched by the commit.
    pub affected_files: Vec<String>,
    /// Symbols (functions, classes, modules) extracted from the commit
    /// message. Populated by the indexer's symbol extractor.
    pub affected_symbols: Vec<String>,
    /// The "why" of the change, extracted from the message and body.
    /// Falls back to the message itself when no explicit reasoning
    /// marker is present.
    pub reasoning: String,
    /// Coarse classification of the commit.
    pub decision_category: DecisionCategory,
    /// When the indexer first recorded this entry, in seconds since the
    /// Unix epoch. Distinct from `timestamp`, which is the commit time.
    pub indexed_at: u64,
}

impl HistorianEntry {
    /// Build a new entry from the raw fields of a Git commit.
    ///
    /// The category and reasoning are derived here, so callers do not
    /// have to precompute them. The display form of the timestamp is
    /// produced immediately. `indexed_at` is stamped with the current
    /// time.
    #[must_use]
    pub fn from_commit(
        commit_hash: String,
        commit_hash_full: String,
        commit_message: String,
        commit_body: String,
        author: String,
        timestamp: u64,
        affected_files: Vec<String>,
        affected_symbols: Vec<String>,
    ) -> Self {
        let decision_category = DecisionCategory::from_message(&commit_message);
        let reasoning = Self::extract_reasoning(&commit_message, &commit_body);
        let date_iso = chrono::DateTime::from_timestamp(timestamp as i64, 0)
            .map(|dt| dt.format("%Y-%m-%d %H:%M:%S UTC").to_string())
            .unwrap_or_else(|| timestamp.to_string());

        Self {
            id: format!("hist_{}", uuid::Uuid::new_v4()),
            commit_hash,
            commit_hash_full,
            commit_message,
            commit_body,
            author,
            timestamp,
            date_iso,
            affected_files,
            affected_symbols,
            reasoning,
            decision_category,
            indexed_at: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs(),
        }
    }

    /// Extract the "why" clause from a commit.
    ///
    /// Checks the body first, then the subject line, for lines that
    /// begin with one of [`REASONING_MARKERS`]. When more than one line
    /// matches they are joined with a space, which handles the common
    /// pattern of a `Why:` line followed by a supporting sentence.
    ///
    /// When no marker is present, falls back to the first few non-empty
    /// lines of the body if the body has more than one line, and to the
    /// subject otherwise. A commit with a one-line body therefore keeps
    /// its subject as its reasoning, which matches the intuition that a
    /// short body rarely carries information the subject lacks.
    fn extract_reasoning(message: &str, body: &str) -> String {
        if let Some(reasoning) = Self::find_marked_lines(body) {
            return reasoning;
        }
        if let Some(reasoning) = Self::find_marked_lines(message) {
            return reasoning;
        }
        if !body.is_empty() && body.lines().count() > 1 {
            return body
                .lines()
                .filter(|line| !line.trim().is_empty())
                .take(5)
                .collect::<Vec<_>>()
                .join(" ");
        }
        message.to_string()
    }

    /// Return the marked lines of `text` joined into a single string,
    /// or `None` when no line begins with a reasoning marker.
    fn find_marked_lines(text: &str) -> Option<String> {
        let marked: Vec<&str> = text
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .filter(|line| {
                let lower = line.to_lowercase();
                REASONING_MARKERS.iter().any(|marker| lower.starts_with(marker))
            })
            .collect();

        if marked.is_empty() {
            None
        } else {
            Some(marked.join(" "))
        }
    }

    /// Text that was embedded when this entry was indexed.
    ///
    /// Combines the subject, the reasoning (when it differs from the
    /// subject) and the extracted symbols and files. The result is what
    /// a semantic query is compared against, so changing its shape means
    /// re-indexing every existing entry.
    #[must_use]
    pub fn embedding_text(&self) -> String {
        let mut parts = Vec::with_capacity(4);
        parts.push(self.commit_message.clone());

        if !self.reasoning.is_empty() && self.reasoning != self.commit_message {
            parts.push(self.reasoning.clone());
        }

        if !self.affected_symbols.is_empty() {
            parts.push(format!("Symbols: {}", self.affected_symbols.join(", ")));
        }

        if !self.affected_files.is_empty() {
            parts.push(format!("Files: {}", self.affected_files.join(", ")));
        }

        parts.join(". ")
    }
}

/// Coarse classification of a commit, inferred from its subject line.
///
/// The classifier recognizes the Conventional Commits prefixes
/// (`feat`, `fix`, `refactor`, `perf`, `sec`, `deps`, `chore`, `docs`,
/// `test`) and falls back to keyword matching on the rest of the
/// message. Keyword matching is tokenized so that `prefix`, `suffix`
/// and `debug` do not accidentally match `fix` or `bug`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecisionCategory {
    /// New feature or capability.
    Feature,
    /// Bug fix or correction.
    BugFix,
    /// Code restructuring without behavior change.
    Refactor,
    /// Performance improvement.
    Performance,
    /// Security hardening or vulnerability fix.
    Security,
    /// Dependency upgrade, migration or removal.
    Dependency,
    /// Build, CI, configuration or chore.
    Config,
    /// Documentation only.
    Docs,
    /// Test addition or correction.
    Test,
    /// Nothing above matched.
    Other,
}

impl DecisionCategory {
    /// Infer the category of a commit from its subject line.
    ///
    /// The Conventional Commits prefix takes precedence when present:
    /// everything before the first `:`, `(`, `!` or whitespace is
    /// treated as the type token and looked up directly. When no
    /// recognized prefix is found the subject is tokenized and the
    /// categories are tried in priority order, most specific first, so
    /// that a message like `chore: update deps` lands on
    /// [`DecisionCategory::Dependency`] rather than
    /// [`DecisionCategory::Config`].
    ///
    /// Comparison is case insensitive throughout.
    #[must_use]
    pub fn from_message(message: &str) -> Self {
        let lower = message.to_lowercase();
        let prefix = Self::conventional_prefix(&lower);
        let tokens: HashSet<&str> = lower
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|s| !s.is_empty())
            .collect();

        if tokens.contains("security")
            || tokens.contains("vulnerability")
            || tokens.contains("vulnerabilities")
            || tokens.contains("cve")
            || prefix == Some("sec")
        {
            return Self::Security;
        }

        if tokens.contains("bug")
            || tokens.contains("bugs")
            || tokens.contains("fix")
            || tokens.contains("fixes")
            || tokens.contains("fixed")
            || prefix == Some("fix")
            || prefix == Some("bugfix")
        {
            return Self::BugFix;
        }

        if tokens.contains("performance")
            || tokens.contains("optimize")
            || tokens.contains("optimizes")
            || tokens.contains("optimized")
            || prefix == Some("perf")
        {
            return Self::Performance;
        }

        if tokens.contains("refactor")
            || tokens.contains("refactors")
            || tokens.contains("refactored")
            || tokens.contains("restructure")
            || prefix == Some("refactor")
        {
            return Self::Refactor;
        }

        if tokens.contains("deps")
            || tokens.contains("dep")
            || tokens.contains("dependency")
            || tokens.contains("dependencies")
            || tokens.contains("upgrade")
            || tokens.contains("upgrades")
            || tokens.contains("upgraded")
            || tokens.contains("migrate")
            || tokens.contains("migrates")
            || tokens.contains("migrated")
            || tokens.contains("bump")
            || tokens.contains("bumps")
            || tokens.contains("bumped")
            || prefix == Some("deps")
            || prefix == Some("dep")
        {
            return Self::Dependency;
        }

        if tokens.contains("test")
            || tokens.contains("tests")
            || tokens.contains("testing")
            || tokens.contains("tested")
            || prefix == Some("test")
        {
            return Self::Test;
        }

        if tokens.contains("docs")
            || tokens.contains("documentation")
            || tokens.contains("readme")
            || prefix == Some("docs")
            || prefix == Some("doc")
        {
            return Self::Docs;
        }

        if tokens.contains("chore")
            || tokens.contains("config")
            || tokens.contains("configuration")
            || tokens.contains("build")
            || prefix == Some("chore")
            || prefix == Some("config")
            || prefix == Some("build")
            || prefix == Some("ci")
        {
            return Self::Config;
        }

        if tokens.contains("add")
            || tokens.contains("adds")
            || tokens.contains("added")
            || tokens.contains("implement")
            || tokens.contains("implements")
            || tokens.contains("implemented")
            || tokens.contains("feature")
            || prefix == Some("feat")
            || prefix == Some("feature")
        {
            return Self::Feature;
        }

        Self::Other
    }

    /// Extract the conventional commit type token from a lowercased
    /// message. Returns `None` when the message begins with a
    /// non-alphanumeric character.
    fn conventional_prefix(lower: &str) -> Option<&str> {
        let end = lower
            .find(|c: char| matches!(c, ':' | '(' | '!' | ' ' | '\t'))
            .unwrap_or(lower.len());
        if end == 0 {
            None
        } else {
            Some(&lower[..end])
        }
    }

    /// Human-readable label for the category.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::Feature => "Feature",
            Self::BugFix => "Bug Fix",
            Self::Refactor => "Refactor",
            Self::Performance => "Performance",
            Self::Security => "Security",
            Self::Dependency => "Dependency",
            Self::Config => "Config",
            Self::Docs => "Documentation",
            Self::Test => "Test",
            Self::Other => "Other",
        }
    }

    /// Single character icon for terminal output and Markdown.
    #[must_use]
    pub fn icon(&self) -> &'static str {
        match self {
            Self::Feature => "✨",
            Self::BugFix => "🐛",
            Self::Refactor => "🔧",
            Self::Performance => "⚡",
            Self::Security => "🔒",
            Self::Dependency => "📦",
            Self::Config => "⚙️",
            Self::Docs => "📝",
            Self::Test => "🧪",
            Self::Other => "📋",
        }
    }
}

impl std::fmt::Display for DecisionCategory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// A single point in a symbol or file timeline.
///
/// A projection of [`HistorianEntry`] onto the fields that matter for
/// chronological display. It drops the embedding, the reasoning body,
/// and the affected paths, which makes it cheap to serialize into a UI
/// that only needs to render a list of events.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimelineEntry {
    /// Short commit hash.
    pub commit_hash: String,
    /// Human readable timestamp.
    pub date: String,
    /// Unix timestamp, used for sorting.
    pub timestamp: u64,
    /// Subject line of the commit.
    pub message: String,
    /// Category inferred from the subject.
    pub category: DecisionCategory,
    /// The "why" clause.
    pub reasoning: String,
    /// Author name or email.
    pub author: String,
}

impl From<&HistorianEntry> for TimelineEntry {
    fn from(entry: &HistorianEntry) -> Self {
        Self {
            commit_hash: entry.commit_hash.clone(),
            date: entry.date_iso.clone(),
            timestamp: entry.timestamp,
            message: entry.commit_message.clone(),
            category: entry.decision_category,
            reasoning: entry.reasoning.clone(),
            author: entry.author.clone(),
        }
    }
}

/// The entries that matched a query, plus a narrative ready to display.
///
/// The `entries` field is sorted oldest first, so a caller that wants to
/// paginate over history can do so without re-sorting. The `narrative`
/// field is the same content rendered as Markdown for a terminal or a
/// chat surface.
#[derive(Debug, Clone)]
pub struct HistorianQueryResult {
    /// The query that produced this result.
    pub query: String,
    /// Matching entries, oldest first.
    pub entries: Vec<HistorianEntry>,
    /// Markdown narrative built from the entries.
    pub narrative: String,
    /// Number of entries in this result. Mirrors `entries.len()` and is
    /// kept separate so callers can read it without touching the vector.
    pub total_found: usize,
}

impl HistorianQueryResult {
    /// Build a result from a query and the entries it matched.
    ///
    /// Entries are sorted oldest first so the narrative reads as a
    /// chronological evolution. An empty input produces a single-line
    /// message rather than an empty narrative, so a caller can display
    /// the result unconditionally.
    #[must_use]
    pub fn build_narrative(query: &str, mut entries: Vec<HistorianEntry>) -> Self {
        entries.sort_by_key(|entry| entry.timestamp);
        let total_found = entries.len();

        if entries.is_empty() {
            let narrative = format!(
                "No historical records found for '{query}'. \
                 The historian has not yet indexed commits affecting this symbol or file."
            );
            return Self {
                query: query.to_string(),
                entries: Vec::new(),
                narrative,
                total_found: 0,
            };
        }

        let subject = Self::describe_subject(query, &entries);
        let mut narrative = String::new();
        narrative.push_str(&format!(
            "Historical evolution of {subject} ({total_found} commits found):\n\n"
        ));

        for (index, entry) in entries.iter().enumerate() {
            narrative.push_str(&format!(
                "{} **{}** — {} `{}` by {}\n",
                entry.decision_category.icon(),
                entry.date_iso,
                entry.decision_category.label(),
                entry.commit_hash,
                entry.author
            ));
            narrative.push_str(&format!("   {}\n", entry.commit_message));

            if !entry.reasoning.is_empty() && entry.reasoning != entry.commit_message {
                narrative.push_str(&format!("   → {}\n", entry.reasoning));
            }

            if !entry.affected_files.is_empty() {
                let preview = entry
                    .affected_files
                    .iter()
                    .take(3)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ");
                narrative.push_str(&format!("   Files: {preview}\n"));
            }

            if index + 1 < entries.len() {
                narrative.push('\n');
            }
        }

        Self {
            query: query.to_string(),
            entries,
            narrative,
            total_found,
        }
    }

    /// Pick the phrase that describes what the query referred to.
    ///
    /// Prefers "the symbol" when any entry matched by symbol, then "the
    /// file" when any entry matched by path, and otherwise quotes the
    /// query verbatim. An empty query maps to a neutral phrase because
    /// there is nothing to name.
    fn describe_subject(query: &str, entries: &[HistorianEntry]) -> String {
        let needle = query.to_lowercase();
        if needle.is_empty() {
            return "the history".to_string();
        }

        let matches_symbol = entries.iter().any(|entry| {
            entry
                .affected_symbols
                .iter()
                .any(|s| s.to_lowercase().contains(&needle))
        });
        if matches_symbol {
            return format!("the symbol '{query}'");
        }

        let matches_file = entries.iter().any(|entry| {
            entry
                .affected_files
                .iter()
                .any(|f| f.to_lowercase().contains(&needle))
        });
        if matches_file {
            return format!("the file '{query}'");
        }

        format!("'{query}'")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry_with_message(message: &str) -> HistorianEntry {
        HistorianEntry::from_commit(
            "abc12345".to_string(),
            "abc12345def67890abc12345def67890abc12345".to_string(),
            message.to_string(),
            String::new(),
            "dev@example.com".to_string(),
            1_700_000_000,
            Vec::new(),
            Vec::new(),
        )
    }

    fn entry_with(
        message: &str,
        body: &str,
        timestamp: u64,
        files: Vec<String>,
        symbols: Vec<String>,
    ) -> HistorianEntry {
        HistorianEntry::from_commit(
            "abc12345".to_string(),
            "abc12345def67890abc12345def67890abc12345".to_string(),
            message.to_string(),
            body.to_string(),
            "dev@example.com".to_string(),
            timestamp,
            files,
            symbols,
        )
    }

    #[test]
    fn conventional_prefix_feat_maps_to_feature() {
        assert_eq!(
            DecisionCategory::from_message("feat: add OAuth2 support"),
            DecisionCategory::Feature
        );
    }

    #[test]
    fn conventional_prefix_fix_maps_to_bugfix() {
        assert_eq!(
            DecisionCategory::from_message("fix: resolve race condition"),
            DecisionCategory::BugFix
        );
    }

    #[test]
    fn conventional_prefix_refactor_maps_to_refactor() {
        assert_eq!(
            DecisionCategory::from_message("refactor: extract auth module"),
            DecisionCategory::Refactor
        );
    }

    #[test]
    fn conventional_prefix_perf_maps_to_performance() {
        assert_eq!(
            DecisionCategory::from_message("perf: optimize query"),
            DecisionCategory::Performance
        );
    }

    #[test]
    fn conventional_prefix_sec_maps_to_security() {
        assert_eq!(
            DecisionCategory::from_message("sec: patch CVE-2024-1234"),
            DecisionCategory::Security
        );
    }

    #[test]
    fn conventional_prefix_deps_maps_to_dependency() {
        assert_eq!(
            DecisionCategory::from_message("deps: bump serde to 1.0"),
            DecisionCategory::Dependency
        );
    }

    #[test]
    fn conventional_prefix_docs_maps_to_docs() {
        assert_eq!(
            DecisionCategory::from_message("docs: update README"),
            DecisionCategory::Docs
        );
    }

    #[test]
    fn conventional_prefix_test_maps_to_test() {
        assert_eq!(
            DecisionCategory::from_message("test: add unit tests"),
            DecisionCategory::Test
        );
    }

    #[test]
    fn conventional_prefix_with_scope_is_recognized() {
        assert_eq!(
            DecisionCategory::from_message("feat(auth): add OAuth2 support"),
            DecisionCategory::Feature
        );
    }

    #[test]
    fn conventional_prefix_with_breaking_bang_is_recognized() {
        assert_eq!(
            DecisionCategory::from_message("feat!: drop legacy auth"),
            DecisionCategory::Feature
        );
    }

    #[test]
    fn chore_with_deps_keyword_resolves_to_dependency() {
        // "chore" alone would be Config. The presence of the "deps"
        // token must win because it is the more specific signal.
        assert_eq!(
            DecisionCategory::from_message("chore: update deps"),
            DecisionCategory::Dependency
        );
    }

    #[test]
    fn chore_alone_resolves_to_config() {
        assert_eq!(
            DecisionCategory::from_message("chore: tidy build scripts"),
            DecisionCategory::Config
        );
    }

    #[test]
    fn keyword_add_resolves_to_feature() {
        assert_eq!(
            DecisionCategory::from_message("add OAuth2 support"),
            DecisionCategory::Feature
        );
    }

    #[test]
    fn keyword_implement_resolves_to_feature() {
        assert_eq!(
            DecisionCategory::from_message("implement token refresh"),
            DecisionCategory::Feature
        );
    }

    #[test]
    fn keyword_bug_resolves_to_bugfix() {
        assert_eq!(
            DecisionCategory::from_message("handle bug in token parser"),
            DecisionCategory::BugFix
        );
    }

    #[test]
    fn keyword_security_resolves_to_security() {
        assert_eq!(
            DecisionCategory::from_message("harden security boundaries"),
            DecisionCategory::Security
        );
    }

    #[test]
    fn keyword_migrate_resolves_to_dependency() {
        assert_eq!(
            DecisionCategory::from_message("migrate to serde 1.0"),
            DecisionCategory::Dependency
        );
    }

    #[test]
    fn keyword_optimize_resolves_to_performance() {
        assert_eq!(
            DecisionCategory::from_message("optimize hot path"),
            DecisionCategory::Performance
        );
    }

    #[test]
    fn keyword_test_resolves_to_test() {
        assert_eq!(
            DecisionCategory::from_message("add missing tests for parser"),
            DecisionCategory::Test
        );
    }

    #[test]
    fn prefix_word_does_not_trigger_bugfix() {
        assert_eq!(
            DecisionCategory::from_message("prefix: unrelated change"),
            DecisionCategory::Other
        );
    }

    #[test]
    fn suffix_word_does_not_trigger_bugfix() {
        assert_eq!(
            DecisionCategory::from_message("suffix: unrelated change"),
            DecisionCategory::Other
        );
    }

    #[test]
    fn debug_word_does_not_trigger_bugfix() {
        assert_eq!(
            DecisionCategory::from_message("debug: log the values"),
            DecisionCategory::Other
        );
    }

    #[test]
    fn latest_word_does_not_trigger_test() {
        // "latest" contains "test" as a substring but not as a token.
        assert_eq!(
            DecisionCategory::from_message("update latest config"),
            DecisionCategory::Config
        );
    }

    #[test]
    fn fixture_word_does_not_trigger_fix() {
        assert_eq!(
            DecisionCategory::from_message("load fixture data"),
            DecisionCategory::Other
        );
    }

    #[test]
    fn empty_message_resolves_to_other() {
        assert_eq!(DecisionCategory::from_message(""), DecisionCategory::Other);
    }

    #[test]
    fn unrelated_message_resolves_to_other() {
        assert_eq!(
            DecisionCategory::from_message("random change"),
            DecisionCategory::Other
        );
    }

    #[test]
    fn matching_is_case_insensitive() {
        assert_eq!(
            DecisionCategory::from_message("FEAT: add OAuth2"),
            DecisionCategory::Feature
        );
        assert_eq!(
            DecisionCategory::from_message("FIX: resolve bug"),
            DecisionCategory::BugFix
        );
        assert_eq!(
            DecisionCategory::from_message("Docs: update readme"),
            DecisionCategory::Docs
        );
    }

    #[test]
    fn leading_punctuation_does_not_break_detection() {
        // The message starts with "!" so no conventional prefix is
        // extracted, but the tokenized fallback still catches "bug".
        assert_eq!(
            DecisionCategory::from_message("! resolve bug in parser"),
            DecisionCategory::BugFix
        );
    }

    #[test]
    fn every_category_has_non_empty_label_and_icon() {
        let categories = [
            DecisionCategory::Feature,
            DecisionCategory::BugFix,
            DecisionCategory::Refactor,
            DecisionCategory::Performance,
            DecisionCategory::Security,
            DecisionCategory::Dependency,
            DecisionCategory::Config,
            DecisionCategory::Docs,
            DecisionCategory::Test,
            DecisionCategory::Other,
        ];
        for category in categories {
            assert!(
                !category.label().is_empty(),
                "category {category:?} has an empty label"
            );
            assert!(
                !category.icon().is_empty(),
                "category {category:?} has an empty icon"
            );
            assert_eq!(category.to_string(), category.label());
        }
    }

    #[test]
    fn category_serializes_as_snake_case() {
        let json = serde_json::to_string(&DecisionCategory::BugFix).unwrap();
        assert_eq!(json, "\"bug_fix\"");
        let json = serde_json::to_string(&DecisionCategory::Performance).unwrap();
        assert_eq!(json, "\"performance\"");
    }

    #[test]
    fn from_commit_populates_every_field() {
        let entry = HistorianEntry::from_commit(
            "abc12345".to_string(),
            "abc12345def67890abc12345def67890abc12345".to_string(),
            "feat: add AuthService".to_string(),
            "Why: needed for OAuth2".to_string(),
            "dev@example.com".to_string(),
            1_700_000_000,
            vec!["src/auth.rs".to_string()],
            vec!["AuthService".to_string()],
        );

        assert!(entry.id.starts_with("hist_"));
        assert_eq!(entry.commit_hash, "abc12345");
        assert_eq!(
            entry.commit_hash_full,
            "abc12345def67890abc12345def67890abc12345"
        );
        assert_eq!(entry.commit_message, "feat: add AuthService");
        assert_eq!(entry.commit_body, "Why: needed for OAuth2");
        assert_eq!(entry.author, "dev@example.com");
        assert_eq!(entry.timestamp, 1_700_000_000);
        assert!(entry.date_iso.starts_with("2023-11-14"));
        assert_eq!(entry.affected_files, vec!["src/auth.rs".to_string()]);
        assert_eq!(entry.affected_symbols, vec!["AuthService".to_string()]);
        assert_eq!(entry.decision_category, DecisionCategory::Feature);
        assert!(entry.indexed_at > 0);
    }

    #[test]
    fn from_commit_generates_unique_ids() {
        let a = entry_with_message("feat: a");
        let b = entry_with_message("feat: b");
        assert_ne!(a.id, b.id);
    }

    #[test]
    fn from_commit_derives_reasoning_from_body_marker() {
        let entry = entry_with(
            "feat: add OAuth2",
            "Why: better security",
            0,
            Vec::new(),
            Vec::new(),
        );
        assert!(entry.reasoning.contains("better security"));
    }

    #[test]
    fn from_commit_falls_back_to_subject_when_no_body() {
        let entry = entry_with("feat: add OAuth2", "", 0, Vec::new(), Vec::new());
        assert_eq!(entry.reasoning, "feat: add OAuth2");
    }

    #[test]
    fn extract_reasoning_uses_body_when_marker_present() {
        let reasoning = HistorianEntry::extract_reasoning(
            "feat: add OAuth2",
            "Why: We need to migrate from JWT to OAuth2 for better security.",
        );
        assert!(reasoning.contains("migrate from JWT to OAuth2"));
    }

    #[test]
    fn extract_reasoning_joins_multiple_marked_lines() {
        let reasoning = HistorianEntry::extract_reasoning(
            "feat: add OAuth2",
            "Why: better security\nThis change simplifies the flow",
        );
        assert!(reasoning.contains("better security"));
        assert!(reasoning.contains("simplifies the flow"));
    }

    #[test]
    fn extract_reasoning_handles_leading_blank_lines() {
        let reasoning = HistorianEntry::extract_reasoning(
            "fix: parser",
            "\n\nBecause the parser rejected valid input",
        );
        assert!(reasoning.contains("parser rejected valid input"));
    }

    #[test]
    fn extract_reasoning_falls_back_to_body_lines_without_markers() {
        let reasoning = HistorianEntry::extract_reasoning(
            "feat: add OAuth2",
            "First detail line\nSecond detail line",
        );
        assert!(reasoning.contains("First detail line"));
        assert!(reasoning.contains("Second detail line"));
    }

    #[test]
    fn extract_reasoning_single_line_body_uses_subject() {
        let reasoning =
            HistorianEntry::extract_reasoning("feat: add OAuth2", "Just one line");
        assert_eq!(reasoning, "feat: add OAuth2");
    }

    #[test]
    fn extract_reasoning_empty_body_uses_subject() {
        let reasoning = HistorianEntry::extract_reasoning("feat: add OAuth2", "");
        assert_eq!(reasoning, "feat: add OAuth2");
    }

    #[test]
    fn extract_reasoning_checks_subject_when_body_has_no_marker() {
        // The body has no marker and only one line, but the subject
        // itself carries the marker. The subject is used because the
        // body did not provide one.
        let reasoning =
            HistorianEntry::extract_reasoning("Why: shorten the flow", "small body");
        assert!(reasoning.contains("shorten the flow"));
    }

    #[test]
    fn extract_reasoning_truncates_body_to_five_lines() {
        let body = (1..=10)
            .map(|n| format!("line {n}"))
            .collect::<Vec<_>>()
            .join("\n");
        let reasoning = HistorianEntry::extract_reasoning("feat: x", &body);
        assert!(reasoning.contains("line 1"));
        assert!(reasoning.contains("line 5"));
        assert!(!reasoning.contains("line 6"));
    }

    #[test]
    fn embedding_text_includes_subject_symbols_and_files() {
        let entry = entry_with(
            "feat: add OAuth2",
            "",
            0,
            vec!["src/auth.rs".to_string()],
            vec!["AuthService".to_string()],
        );
        let text = entry.embedding_text();
        assert!(text.contains("feat: add OAuth2"));
        assert!(text.contains("AuthService"));
        assert!(text.contains("src/auth.rs"));
    }

    #[test]
    fn embedding_text_does_not_duplicate_subject_and_reasoning() {
        let entry = entry_with("feat: add OAuth2", "", 0, Vec::new(), Vec::new());
        let text = entry.embedding_text();
        assert_eq!(text.matches("feat: add OAuth2").count(), 1);
    }

    #[test]
    fn embedding_text_includes_reasoning_when_it_differs_from_subject() {
        let entry = entry_with(
            "feat: add OAuth2",
            "Why: better security",
            0,
            Vec::new(),
            Vec::new(),
        );
        let text = entry.embedding_text();
        assert!(text.contains("better security"));
    }

    #[test]
    fn embedding_text_omits_optional_sections_when_empty() {
        let entry = entry_with("chore: tidy", "", 0, Vec::new(), Vec::new());
        let text = entry.embedding_text();
        assert_eq!(text, "chore: tidy");
    }

    #[test]
    fn timeline_entry_copies_relevant_fields() {
        let entry = entry_with(
            "feat: add OAuth2",
            "Why: better security",
            1_700_000_000,
            Vec::new(),
            vec!["AuthService".to_string()],
        );
        let timeline: TimelineEntry = (&entry).into();

        assert_eq!(timeline.commit_hash, entry.commit_hash);
        assert_eq!(timeline.date, entry.date_iso);
        assert_eq!(timeline.timestamp, entry.timestamp);
        assert_eq!(timeline.message, entry.commit_message);
        assert_eq!(timeline.category, entry.decision_category);
        assert_eq!(timeline.reasoning, entry.reasoning);
        assert_eq!(timeline.author, entry.author);
    }

    #[test]
    fn timeline_entry_serializes_round_trip() {
        let entry = entry_with("fix: null check", "", 0, Vec::new(), Vec::new());
        let timeline: TimelineEntry = (&entry).into();
        let json = serde_json::to_string(&timeline).unwrap();
        let restored: TimelineEntry = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.commit_hash, timeline.commit_hash);
        assert_eq!(restored.category, timeline.category);
    }

    #[test]
    fn build_narrative_handles_empty_input() {
        let result = HistorianQueryResult::build_narrative("AuthService", Vec::new());
        assert_eq!(result.total_found, 0);
        assert!(result.entries.is_empty());
        assert!(result.narrative.contains("No historical records found"));
        assert!(result.narrative.contains("AuthService"));
    }

    #[test]
    fn build_narrative_preserves_query() {
        let result = HistorianQueryResult::build_narrative("my query", Vec::new());
        assert_eq!(result.query, "my query");
    }

    #[test]
    fn build_narrative_sorts_entries_chronologically() {
        let older = entry_with(
            "feat: create AuthService",
            "",
            1_700_000_000,
            Vec::new(),
            vec!["AuthService".to_string()],
        );
        let newer = entry_with(
            "feat: add refresh token",
            "",
            1_710_000_000,
            Vec::new(),
            vec!["AuthService".to_string()],
        );

        let result =
            HistorianQueryResult::build_narrative("AuthService", vec![newer, older]);
        assert_eq!(result.entries[0].commit_hash, "abc12345");
        // Both entries share the test commit_hash. Timestamps are the
        // only distinguishing field, so verify their order.
        assert!(result.entries[0].timestamp <= result.entries[1].timestamp);

        let create_pos = result.narrative.find("create AuthService").unwrap();
        let refresh_pos = result.narrative.find("add refresh token").unwrap();
        assert!(create_pos < refresh_pos);
    }

    #[test]
    fn build_narrative_reports_symbol_subject_when_symbols_match() {
        let entry = entry_with(
            "feat: work",
            "",
            0,
            Vec::new(),
            vec!["AuthService".to_string()],
        );
        let result = HistorianQueryResult::build_narrative("AuthService", vec![entry]);
        assert!(result.narrative.contains("the symbol 'AuthService'"));
    }

    #[test]
    fn build_narrative_reports_file_subject_when_files_match() {
        let entry = entry_with(
            "feat: work",
            "",
            0,
            vec!["src/auth.rs".to_string()],
            Vec::new(),
        );
        let result = HistorianQueryResult::build_narrative("src/auth.rs", vec![entry]);
        assert!(result.narrative.contains("the file 'src/auth.rs'"));
    }

    #[test]
    fn build_narrative_quotes_query_when_neither_symbols_nor_files_match() {
        let entry = entry_with("fix: null pointer", "", 0, Vec::new(), Vec::new());
        let result = HistorianQueryResult::build_narrative("null", vec![entry]);
        assert!(result.narrative.contains("'null'"));
    }

    #[test]
    fn build_narrative_renders_category_icon_and_label() {
        let entry = entry_with("fix: null pointer", "", 0, Vec::new(), Vec::new());
        let result = HistorianQueryResult::build_narrative("null", vec![entry]);
        assert!(result.narrative.contains(DecisionCategory::BugFix.icon()));
        assert!(result.narrative.contains("Bug Fix"));
    }

    #[test]
    fn build_narrative_renders_reasoning_when_distinct_from_subject() {
        let entry = entry_with(
            "fix: null pointer",
            "Why: crashes on empty input",
            0,
            Vec::new(),
            Vec::new(),
        );
        let result = HistorianQueryResult::build_narrative("null", vec![entry]);
        assert!(result.narrative.contains("crashes on empty input"));
    }

    #[test]
    fn build_narrative_renders_up_to_three_files_per_entry() {
        let entry = entry_with(
            "feat: work",
            "",
            0,
            vec![
                "src/a.rs".to_string(),
                "src/b.rs".to_string(),
                "src/c.rs".to_string(),
                "src/d.rs".to_string(),
                "src/e.rs".to_string(),
            ],
            Vec::new(),
        );
        let result = HistorianQueryResult::build_narrative("src", vec![entry]);
        assert!(result.narrative.contains("src/a.rs"));
        assert!(result.narrative.contains("src/b.rs"));
        assert!(result.narrative.contains("src/c.rs"));
        assert!(!result.narrative.contains("src/d.rs"));
        assert!(!result.narrative.contains("src/e.rs"));
    }

    #[test]
    fn build_narrative_omits_files_line_when_no_files() {
        let entry = entry_with("feat: work", "", 0, Vec::new(), Vec::new());
        let result = HistorianQueryResult::build_narrative("work", vec![entry]);
        assert!(!result.narrative.contains("Files:"));
    }

    #[test]
    fn build_narrative_separates_entries_with_blank_lines() {
        let first = entry_with("feat: a", "", 1, Vec::new(), Vec::new());
        let second = entry_with("feat: b", "", 2, Vec::new(), Vec::new());
        let result = HistorianQueryResult::build_narrative("q", vec![first, second]);
        // Two entries, one blank line between them.
        let blank_line_count = result.narrative.matches("\n\n").count();
        assert!(blank_line_count >= 2, "expected at least two blank lines, got {blank_line_count}");
    }

    #[test]
    fn build_narrative_total_found_matches_entries_len() {
        let entries = vec![
            entry_with("feat: a", "", 1, Vec::new(), Vec::new()),
            entry_with("feat: b", "", 2, Vec::new(), Vec::new()),
            entry_with("feat: c", "", 3, Vec::new(), Vec::new()),
        ];
        let result = HistorianQueryResult::build_narrative("q", entries);
        assert_eq!(result.total_found, 3);
        assert_eq!(result.entries.len(), 3);
    }

    #[test]
    fn build_narrative_empty_query_uses_neutral_subject() {
        let entry = entry_with("feat: work", "", 0, Vec::new(), Vec::new());
        let result = HistorianQueryResult::build_narrative("", vec![entry]);
        assert!(result.narrative.contains("the history"));
    }

    #[test]
    fn historian_entry_serializes_round_trip() {
        let entry = entry_with(
            "feat: add OAuth2",
            "Why: better security",
            1_700_000_000,
            vec!["src/auth.rs".to_string()],
            vec!["AuthService".to_string()],
        );
        let json = serde_json::to_string(&entry).unwrap();
        let restored: HistorianEntry = serde_json::from_str(&json).unwrap();

        assert_eq!(restored.id, entry.id);
        assert_eq!(restored.commit_hash, entry.commit_hash);
        assert_eq!(restored.commit_hash_full, entry.commit_hash_full);
        assert_eq!(restored.commit_message, entry.commit_message);
        assert_eq!(restored.commit_body, entry.commit_body);
        assert_eq!(restored.author, entry.author);
        assert_eq!(restored.timestamp, entry.timestamp);
        assert_eq!(restored.date_iso, entry.date_iso);
        assert_eq!(restored.affected_files, entry.affected_files);
        assert_eq!(restored.affected_symbols, entry.affected_symbols);
        assert_eq!(restored.reasoning, entry.reasoning);
        assert_eq!(restored.decision_category, entry.decision_category);
        assert_eq!(restored.indexed_at, entry.indexed_at);
    }

    #[test]
    fn historian_entry_id_is_a_string_alias() {
        // Sanity check that the type alias is usable wherever a string
        // is expected. If this ever changes, downstream code that
        // stores the id as a string stops compiling, which is what we
        // want to detect.
        let entry = entry_with("feat: x", "", 0, Vec::new(), Vec::new());
        let id: String = entry.id.clone();
        assert!(id.starts_with("hist_"));
    }
}
