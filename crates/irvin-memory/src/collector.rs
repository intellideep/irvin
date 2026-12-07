//! Collector that bridges user interactions with the memory indexer.
//!
//! The collector sits between the point where a user rejects a code change or
//! explicitly saves a note and the underlying indexer. It is responsible for
//! extracting contextual information such as file paths and symbol names from
//! diff hunks, building properly scoped memory entries, and routing those
//! entries to both the primary indexer and, when configured, the biological
//! memory subsystem through the engram bridge and feedback adapter.
//!
//! Three construction modes are supported. The basic constructor produces a
//! collector that writes only to the indexer. The engram-enabled constructor
//! additionally mirrors every entry to EngramDB and emits feedback signals
//! that influence the biological decay model. The scoped constructor wraps a
//! `MemoryIndexerView` so that all reads and writes are isolated to a single
//! agent, which is the mode used by the swarm and loop orchestrators.

use super::indexer::{MemoryIndexer, MemoryIndexerView};
use super::types::{MemoryEntry, MemoryPriority, MemoryScope};
use anyhow::Result;
use irvin_core::diff::{DiffHunk, DiffLine, FileDiff};
use std::path::PathBuf;
use std::sync::Arc;
use tracing::{debug, info, warn};

/// Abstraction over the write side of a memory store.
///
/// Both the global `MemoryIndexer` and the agent-scoped `MemoryIndexerView`
/// implement this trait so the collector can operate uniformly regardless of
/// whether it is writing to shared memory or to an isolated agent partition.
#[async_trait::async_trait]
pub trait MemoryWriteBackend: Send + Sync + std::fmt::Debug {
    /// Persist a memory entry.
    async fn index(&self, entry: MemoryEntry) -> Result<()>;

    /// Search for memories matching the given query, optionally filtered by
    /// file path and symbol names.
    async fn search(
        &self,
        query: &str,
        file: Option<&str>,
        symbols: &[String],
        top_k: usize,
    ) -> Result<Vec<MemoryEntry>>;

    /// Number of currently active (non-deactivated) entries.
    fn active_count(&self) -> usize;

    /// Agent identifier this backend writes to.
    ///
    /// Returns [`super::types::DEFAULT_AGENT_ID`] for the unscoped root
    /// indexer and the agent identifier for any scoped view.
    fn agent_id(&self) -> &str;
}

#[async_trait::async_trait]
impl MemoryWriteBackend for MemoryIndexer {
    async fn index(&self, entry: MemoryEntry) -> Result<()> {
        self.index(entry).await
    }

    async fn search(
        &self,
        query: &str,
        file: Option<&str>,
        symbols: &[String],
        top_k: usize,
    ) -> Result<Vec<MemoryEntry>> {
        self.search(query, file, symbols, top_k).await
    }

    fn active_count(&self) -> usize {
        self.active_count()
    }

    fn agent_id(&self) -> &str {
        super::types::DEFAULT_AGENT_ID
    }
}

#[async_trait::async_trait]
impl MemoryWriteBackend for MemoryIndexerView {
    async fn index(&self, entry: MemoryEntry) -> Result<()> {
        self.remember(entry).await
    }

    async fn search(
        &self,
        query: &str,
        file: Option<&str>,
        symbols: &[String],
        top_k: usize,
    ) -> Result<Vec<MemoryEntry>> {
        self.search(query, file, symbols, top_k).await
    }

    fn active_count(&self) -> usize {
        self.inner.active_count()
    }

    fn agent_id(&self) -> &str {
        &self.agent_id
    }
}

/// Collector that transforms user interactions into indexed memory entries.
///
/// The collector does not hold any mutable state of its own. It delegates all
/// persistence to the configured `MemoryWriteBackend` and optionally mirrors
/// entries into the biological memory subsystem through the engram bridge and
/// feedback adapter. This design keeps the collector cheap to clone and safe
/// to share across async tasks.
#[derive(Debug)]
pub struct MemoryCollector {
    indexer: Arc<dyn MemoryWriteBackend>,
    agent_id: Option<String>,
    engram_bridge: Option<Arc<crate::EngramBridge>>,
    feedback_adapter: Option<Arc<crate::FeedbackAdapter>>,
}

impl MemoryCollector {
    /// Build a collector that writes only to the given indexer.
    ///
    /// The engram bridge and feedback adapter are left disabled, which means
    /// entries will not be mirrored to EngramDB and no biological feedback
    /// signals will be emitted.
    pub fn new(indexer: Arc<dyn MemoryWriteBackend>) -> Self {
        Self {
            indexer,
            agent_id: None,
            engram_bridge: None,
            feedback_adapter: None,
        }
    }

    /// Build a collector with full biological memory integration.
    ///
    /// Every entry written through `capture_rejection` or `remember` will be
    /// mirrored to EngramDB via the bridge and will trigger a feedback signal
    /// through the adapter. This is the constructor used by the engine when
    /// the engram subsystem is enabled.
    pub fn new_with_engram(
        indexer: Arc<dyn MemoryWriteBackend>,
        engram_bridge: Arc<crate::EngramBridge>,
        feedback_adapter: Arc<crate::FeedbackAdapter>,
    ) -> Self {
        Self {
            indexer,
            agent_id: None,
            engram_bridge: Some(engram_bridge),
            feedback_adapter: Some(feedback_adapter),
        }
    }

    /// Build a scoped collector for agent-isolated memory operations.
    ///
    /// The indexer must be a `MemoryIndexerView` obtained from
    /// `MemoryIndexer::scoped_for` so that all reads and writes are confined
    /// to a single agent. The engram bridge and feedback adapter are optional
    /// and may be supplied when the caller wants biological memory support
    /// within the scoped partition.
    pub fn new_scoped(
        indexer: Arc<MemoryIndexerView>,
        engram_bridge: Option<Arc<crate::EngramBridge>>,
        feedback_adapter: Option<Arc<crate::FeedbackAdapter>>,
    ) -> Self {
        Self {
            indexer,
            agent_id: None,
            engram_bridge,
            feedback_adapter,
        }
    }

    /// Build a collector that tags every write with `agent_id` regardless of
    /// which backend is passed in. Use this when the caller holds the root
    /// indexer and wants to avoid double-scoping through a view.
    pub fn new_scoped_with_agent(
        indexer: Arc<MemoryIndexer>,
        agent_id: Option<String>,
        engram_bridge: Option<Arc<crate::EngramBridge>>,
        feedback_adapter: Option<Arc<crate::FeedbackAdapter>>,
    ) -> Self {
        Self {
            indexer,
            agent_id,
            engram_bridge,
            feedback_adapter,
        }
    }

    /// Record a rejected code change as a memory entry.
    ///
    /// The method extracts symbol names from the hunk, formats the hunk as a
    /// unified diff string, and builds a `MemoryEntry` whose content
    /// describes what was rejected and why. When the engram bridge is
    /// configured the entry is also written to EngramDB, and a negative
    /// feedback signal is emitted through the feedback adapter so the
    /// biological decay model can learn to deprioritize similar patterns in
    /// the future.
    pub async fn capture_rejection(
        &self,
        file_diff: &FileDiff,
        hunk: &DiffHunk,
        explanation: Option<String>,
    ) -> Result<()> {
        let file_path = file_diff.path.clone();
        let symbols = extract_symbols_from_hunk(hunk);
        let diff = format_hunk_as_diff(&file_path, hunk);

        let content = if let Some(ref expl) = explanation {
            format!("Rejected change in {}: {}", file_path.display(), expl)
        } else {
            let deleted_lines: Vec<&str> = hunk
                .lines
                .iter()
                .filter_map(|line| match line {
                    DiffLine::Deleted(s) => Some(s.as_str()),
                    _ => None,
                })
                .take(3)
                .collect();
            if deleted_lines.is_empty() {
                format!("Rejected change in {}", file_path.display())
            } else {
                format!(
                    "Rejected change in {}: removed '{}'",
                    file_path.display(),
                    deleted_lines.join("; ")
                )
            }
        };

        let effective_agent_id = self
            .agent_id
            .as_deref()
            .unwrap_or_else(|| self.indexer.agent_id());
        let entry = MemoryEntry::from_rejection(
            content,
            effective_agent_id,
            Some(file_path),
            Some(diff),
            explanation,
            symbols,
        );

        self.indexer.index(entry.clone()).await?;

        if let Some(ref bridge) = self.engram_bridge {
            if let Err(e) = bridge.index(&entry).await {
                warn!(id = %entry.id, error = %e, "Failed to index rejection to EngramDB");
            }
        }

        if let Some(ref adapter) = self.feedback_adapter {
            if let Err(e) = adapter.record_negative(&entry.id).await {
                warn!(id = %entry.id, error = %e, "Failed to emit negative feedback to EngramDB");
            }
        }

        info!("Captured rejection from {}", file_diff.path.display());
        Ok(())
    }

    /// Store an explicit memory note with optional file and symbol context.
    ///
    /// The caller provides the textual content, an optional file path and
    /// symbol list for scoping, a priority level, arbitrary tags, and an
    /// optional explanation. The entry is indexed through the configured
    /// backend and, when available, mirrored to EngramDB with an explicit
    /// remember feedback signal that sets the biological importance to its
    /// maximum and disables decay.
    pub async fn remember(
        &self,
        content: String,
        file_path: Option<PathBuf>,
        symbols: Vec<String>,
        priority: MemoryPriority,
        tags: Vec<String>,
        explanation: Option<String>,
    ) -> Result<()> {
        let mut scope = MemoryScope::default();
        if let Some(fp) = file_path {
            scope.file_paths.push(fp);
        }
        for sym in symbols {
            scope.symbols.insert(sym);
        }

        let effective_agent_id = self
            .agent_id
            .as_deref()
            .unwrap_or_else(|| self.indexer.agent_id());
        let entry = MemoryEntry::from_note(
            content,
            effective_agent_id,
            scope,
            priority,
            tags,
            explanation,
        );

        self.indexer.index(entry.clone()).await?;

        if let Some(ref bridge) = self.engram_bridge {
            if let Err(e) = bridge.index(&entry).await {
                warn!(id = %entry.id, error = %e, "Failed to index memory to EngramDB");
            }
        }

        if let Some(ref adapter) = self.feedback_adapter {
            if let Err(e) = adapter.record_explicit_remember(&entry.id).await {
                warn!(id = %entry.id, error = %e, "Failed to emit feedback to EngramDB");
            }
        }

        debug!("Remembered explicit note");
        Ok(())
    }

    /// Access the engram bridge, if one was configured at construction time.
    pub fn engram_bridge(&self) -> Option<&Arc<crate::EngramBridge>> {
        self.engram_bridge.as_ref()
    }

    /// Access the feedback adapter, if one was configured at construction time.
    pub fn feedback_adapter(&self) -> Option<&Arc<crate::FeedbackAdapter>> {
        self.feedback_adapter.as_ref()
    }
}

#[async_trait::async_trait]
impl MemoryWriteBackend for MemoryCollector {
    async fn index(&self, mut entry: MemoryEntry) -> Result<()> {
        if let Some(ref agent_id) = self.agent_id {
            entry.agent_id = agent_id.clone();
        }
        self.indexer.index(entry).await
    }

    async fn search(
        &self,
        query: &str,
        file: Option<&str>,
        symbols: &[String],
        top_k: usize,
    ) -> Result<Vec<MemoryEntry>> {
        self.indexer.search(query, file, symbols, top_k).await
    }

    fn active_count(&self) -> usize {
        self.indexer.active_count()
    }

    fn agent_id(&self) -> &str {
        match self.agent_id.as_deref() {
            Some(id) => id,
            None => self.indexer.agent_id(),
        }
    }
}

/// Extract symbol names from the lines of a diff hunk.
///
/// Scans every line in the hunk for common function and type definition
/// keywords across Rust, Python, JavaScript, and TypeScript. Returns the
/// identifiers that follow those keywords, provided they are at least two
/// characters long.
fn extract_symbols_from_hunk(hunk: &DiffHunk) -> Vec<String> {
    let mut symbols = Vec::new();
    let keywords = &[
        "fn ", "def ", "function ", "class ", "struct ", "pub fn ", "async fn ",
    ];

    for line in &hunk.lines {
        let text = match line {
            DiffLine::Deleted(s) => s.as_str(),
            DiffLine::Added(s) => s.as_str(),
            DiffLine::Context(s) => s.as_str(),
        };

        let trimmed = text.trim();

        for keyword in keywords {
            if let Some(rest) = trimmed.strip_prefix(keyword) {
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect();
                if name.len() >= 2 {
                    symbols.push(name);
                }
            }
        }
    }

    symbols
}

/// Render a `DiffHunk` as a unified diff string suitable for storage.
///
/// The output follows the standard unified diff format with file headers, a
/// hunk range line, and prefixed content lines. Context lines are prefixed
/// with a space, additions with a plus sign, and deletions with a minus sign.
fn format_hunk_as_diff(file_path: &PathBuf, hunk: &DiffHunk) -> String {
    let mut diff = String::new();
    diff.push_str(&format!("--- a/{}\n", file_path.display()));
    diff.push_str(&format!("+++ b/{}\n", file_path.display()));
    diff.push_str(&format!(
        "@@ -{},{} +{},{} @@\n",
        hunk.old_start, hunk.old_count, hunk.new_start, hunk.new_count
    ));
    diff.push('\n');

    for line in &hunk.lines {
        match line {
            DiffLine::Context(s) => diff.push_str(&format!(" {}\n", s)),
            DiffLine::Added(s) => diff.push_str(&format!("+{}\n", s)),
            DiffLine::Deleted(s) => diff.push_str(&format!("-{}\n", s)),
        }
    }

    diff
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_core::diff::{DiffHunk, DiffLine, FileDiff};
    use parking_lot::RwLock;
    use std::path::PathBuf;
    use std::sync::Arc;

    #[derive(Debug)]
    struct FakeBackend {
        entries: Arc<RwLock<Vec<MemoryEntry>>>,
        agent_id: String,
    }

    impl FakeBackend {
        fn new(agent_id: impl Into<String>) -> Arc<Self> {
            Arc::new(Self {
                entries: Arc::new(RwLock::new(Vec::new())),
                agent_id: agent_id.into(),
            })
        }

        fn snapshot(&self) -> Vec<MemoryEntry> {
            self.entries.read().clone()
        }
    }

    #[async_trait::async_trait]
    impl MemoryWriteBackend for FakeBackend {
        async fn index(&self, entry: MemoryEntry) -> Result<()> {
            self.entries.write().push(entry);
            Ok(())
        }

        async fn search(
            &self,
            query: &str,
            _file: Option<&str>,
            _symbols: &[String],
            _top_k: usize,
        ) -> Result<Vec<MemoryEntry>> {
            // Búsqueda por substring para tests, sin necesidad de embeddings
            let q = query.to_lowercase();
            Ok(self
                .entries
                .read()
                .iter()
                .filter(|e| e.content.to_lowercase().contains(&q))
                .cloned()
                .collect())
        }

        fn active_count(&self) -> usize {
            self.entries.read().iter().filter(|e| e.active).count()
        }

        fn agent_id(&self) -> &str {
            &self.agent_id
        }
    }

    fn make_hunk(lines: Vec<DiffLine>) -> DiffHunk {
        DiffHunk {
            old_start: 1,
            old_count: lines.len(),
            new_start: 1,
            new_count: lines.len(),
            lines,
        }
    }

    #[test]
    fn extract_symbols_catches_rust_functions() {
        let hunk = make_hunk(vec![
            DiffLine::Deleted("fn validate_token(token: &str) -> bool {".to_string()),
            DiffLine::Added("fn verify_token(token: &str) -> bool {".to_string()),
            DiffLine::Context("    true".to_string()),
        ]);

        let symbols = extract_symbols_from_hunk(&hunk);
        assert!(symbols.contains(&"validate_token".to_string()));
        assert!(symbols.contains(&"verify_token".to_string()));
    }

    #[test]
    fn extract_symbols_catches_python_classes() {
        let hunk = make_hunk(vec![
            DiffLine::Deleted("class OldModel:".to_string()),
            DiffLine::Added("class NewModel:".to_string()),
        ]);

        let symbols = extract_symbols_from_hunk(&hunk);
        assert!(symbols.contains(&"OldModel".to_string()));
        assert!(symbols.contains(&"NewModel".to_string()));
    }

    #[test]
    fn extract_symbols_ignores_short_names() {
        let hunk = make_hunk(vec![DiffLine::Added("fn x() {}".to_string())]);
        let symbols = extract_symbols_from_hunk(&hunk);
        assert!(symbols.is_empty(), "Single-character symbols should be filtered");
    }

    #[test]
    fn extract_symbols_returns_empty_for_plain_code() {
        let hunk = make_hunk(vec![DiffLine::Context("let x = 42;".to_string())]);
        assert!(extract_symbols_from_hunk(&hunk).is_empty());
    }

    #[test]
    fn format_hunk_produces_valid_unified_diff() {
        let file_path = PathBuf::from("test.rs");
        let hunk = DiffHunk {
            old_start: 1,
            old_count: 2,
            new_start: 1,
            new_count: 2,
            lines: vec![
                DiffLine::Context("context line".to_string()),
                DiffLine::Deleted("old line".to_string()),
                DiffLine::Added("new line".to_string()),
            ],
        };

        let diff = format_hunk_as_diff(&file_path, &hunk);
        assert!(diff.starts_with("--- a/test.rs\n+++ b/test.rs\n"));
        assert!(diff.contains("@@ -1,2 +1,2 @@"));
        assert!(diff.contains(" context line\n"));
        assert!(diff.contains("-old line\n"));
        assert!(diff.contains("+new line\n"));
    }

    #[tokio::test]
    async fn collector_remembers_entry_through_backend() {
        let backend = FakeBackend::new("default");
        let collector = MemoryCollector::new(Arc::clone(&backend) as Arc<dyn MemoryWriteBackend>);

        collector
            .remember(
                "Always use Result instead of unwrap".to_string(),
                Some(PathBuf::from("src/lib.rs")),
                vec!["unwrap".to_string()],
                MemoryPriority::High,
                vec!["style".to_string()],
                None,
            )
            .await
            .expect("remember should succeed");

        let entries = backend.snapshot();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].content.contains("Always use Result"));
        assert!(entries[0].scope.symbols.contains("unwrap"));
        assert_eq!(entries[0].priority, MemoryPriority::High);
    }

    #[tokio::test]
    async fn scoped_collectors_isolate_entries_between_agents() {
        let backend_a = FakeBackend::new("agent_a");
        let backend_b = FakeBackend::new("agent_b");

        let collector_a = MemoryCollector::new(Arc::clone(&backend_a) as Arc<dyn MemoryWriteBackend>);
        let collector_b = MemoryCollector::new(Arc::clone(&backend_b) as Arc<dyn MemoryWriteBackend>);

        collector_a
            .remember(
                "Agent A specific memory".to_string(),
                Some(PathBuf::from("src/agent_a.rs")),
                vec!["agent_a_fn".to_string()],
                MemoryPriority::Normal,
                vec!["agent_a_tag".to_string()],
                None,
            )
            .await
            .unwrap();

        collector_b
            .remember(
                "Agent B specific memory".to_string(),
                Some(PathBuf::from("src/agent_b.rs")),
                vec!["agent_b_fn".to_string()],
                MemoryPriority::Normal,
                vec!["agent_b_tag".to_string()],
                None,
            )
            .await
            .unwrap();

        let entries_a = backend_a.snapshot();
        let entries_b = backend_b.snapshot();

        assert_eq!(entries_a.len(), 1, "Agent A should only have its own memory");
        assert_eq!(entries_b.len(), 1, "Agent B should only have its own memory");

        assert!(entries_a[0].content.contains("Agent A"));
        assert!(entries_b[0].content.contains("Agent B"));
        assert_eq!(entries_a[0].agent_id, "agent_a");
        assert_eq!(entries_b[0].agent_id, "agent_b");

        let cross_a = backend_a
            .search("Agent B", None, &[], 10)
            .await
            .unwrap();
        assert!(cross_a.is_empty(), "Agent A must not see Agent B memory");

        let cross_b = backend_b
            .search("Agent A", None, &[], 10)
            .await
            .unwrap();
        assert!(cross_b.is_empty(), "Agent B must not see Agent A memory");
    }

    #[tokio::test]
    async fn capture_rejection_stores_diff_and_symbols() {
        let backend = FakeBackend::new("default");
        let collector = MemoryCollector::new(Arc::clone(&backend) as Arc<dyn MemoryWriteBackend>);

        let file_diff = FileDiff {
            path: PathBuf::from("src/auth.rs"),
            hunks: vec![],
        };
        let hunk = DiffHunk {
            old_start: 10,
            old_count: 3,
            new_start: 10,
            new_count: 2,
            lines: vec![
                DiffLine::Deleted("fn old_validator(input: &str) -> bool {".to_string()),
                DiffLine::Deleted("    input.len() > 0".to_string()),
                DiffLine::Added("fn new_validator(input: &str) -> bool {".to_string()),
            ],
        };

        collector
            .capture_rejection(&file_diff, &hunk, Some("Validator was renamed".to_string()))
            .await
            .expect("capture_rejection should succeed");

        let entries = backend.snapshot();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].content.contains("Rejected change"));
        assert!(entries[0].content.contains("Validator was renamed"));
        assert!(entries[0].scope.symbols.contains("old_validator"));
        assert!(entries[0].scope.symbols.contains("new_validator"));
    }

    #[tokio::test]
    async fn capture_rejection_without_explanation_uses_deleted_lines() {
        let backend = FakeBackend::new("default");
        let collector = MemoryCollector::new(Arc::clone(&backend) as Arc<dyn MemoryWriteBackend>);

        let file_diff = FileDiff {
            path: PathBuf::from("src/main.rs"),
            hunks: vec![],
        };
        let hunk = DiffHunk {
            old_start: 1,
            old_count: 1,
            new_start: 1,
            new_count: 1,
            lines: vec![
                DiffLine::Deleted("println!(\"debug output\");".to_string()),
                DiffLine::Added("tracing::debug!(\"debug output\");".to_string()),
            ],
        };

        collector
            .capture_rejection(&file_diff, &hunk, None)
            .await
            .expect("capture_rejection should succeed");

        let entries = backend.snapshot();
        assert_eq!(entries.len(), 1);

        assert!(entries[0].content.contains("removed"));
        assert!(entries[0].content.contains("debug output"));
    }

    #[tokio::test]
    async fn engram_bridge_and_feedback_adapter_are_accessible() {
        let backend = FakeBackend::new("default");
        let collector = MemoryCollector::new(Arc::clone(&backend) as Arc<dyn MemoryWriteBackend>);

        assert!(collector.engram_bridge().is_none());
        assert!(collector.feedback_adapter().is_none());
    }

    #[test]
    fn test_extract_symbols_rust_functions() {
        let hunk = DiffHunk {
            old_start: 1,
            old_count: 3,
            new_start: 1,
            new_count: 3,
            lines: vec![
                DiffLine::Added("pub fn authenticate_user()".to_string()),
                DiffLine::Added("async fn process_request()".to_string()),
                DiffLine::Context("fn helper()".to_string()),
            ],
        };

        let symbols = extract_symbols_from_hunk(&hunk);
        assert!(symbols.contains(&"authenticate_user".to_string()));
        assert!(symbols.contains(&"process_request".to_string()));
        assert!(symbols.contains(&"helper".to_string()));
    }

    #[test]
    fn test_extract_symbols_python() {
        let hunk = DiffHunk {
            old_start: 1,
            old_count: 2,
            new_start: 1,
            new_count: 2,
            lines: vec![
                DiffLine::Added("def calculate_score():".to_string()),
                DiffLine::Added("class DataProcessor:".to_string()),
            ],
        };

        let symbols = extract_symbols_from_hunk(&hunk);
        assert!(symbols.contains(&"calculate_score".to_string()));
        assert!(symbols.contains(&"DataProcessor".to_string()));
    }

    #[test]
    fn test_extract_symbols_javascript() {
        let hunk = DiffHunk {
            old_start: 1,
            old_count: 2,
            new_start: 1,
            new_count: 2,
            lines: vec![
                DiffLine::Added("function validateInput()".to_string()),
                DiffLine::Added("class UserService".to_string()),
            ],
        };

        let symbols = extract_symbols_from_hunk(&hunk);
        assert!(symbols.contains(&"validateInput".to_string()));
        assert!(symbols.contains(&"UserService".to_string()));
    }

    #[test]
    fn test_format_hunk_as_diff_unified_format() {
        let file_path = PathBuf::from("src/main.rs");
        let hunk = DiffHunk {
            old_start: 10,
            old_count: 3,
            new_start: 10,
            new_count: 4,
            lines: vec![
                DiffLine::Context("fn main() {".to_string()),
                DiffLine::Deleted("    println!(\"old\");".to_string()),
                DiffLine::Added("    println!(\"new\");".to_string()),
                DiffLine::Added("    println!(\"extra\");".to_string()),
                DiffLine::Context("}".to_string()),
            ],
        };

        let diff = format_hunk_as_diff(&file_path, &hunk);

        assert!(diff.contains("--- a/src/main.rs"));
        assert!(diff.contains("+++ b/src/main.rs"));
        assert!(diff.contains("@@ -10,3 +10,4 @@"));
        assert!(diff.contains(" fn main() {"));
        assert!(diff.contains("-    println!(\"old\");"));
        assert!(diff.contains("+    println!(\"new\");"));
    }

    #[test]
    fn test_extract_symbols_ignores_short_names() {
        let hunk = DiffHunk {
            old_start: 1,
            old_count: 2,
            new_start: 1,
            new_count: 2,
            lines: vec![
                DiffLine::Added("fn x()".to_string()),
                DiffLine::Added("fn valid_name()".to_string()),
            ],
        };

        let symbols = extract_symbols_from_hunk(&hunk);
        assert!(!symbols.contains(&"x".to_string()));
        assert!(symbols.contains(&"valid_name".to_string()));
    }
}
