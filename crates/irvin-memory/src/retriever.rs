//! Memory retriever for injecting memories into the compression ledger.
//!
//! The retriever sits between the memory indexer and the SSM compression
//! pipeline. It searches for relevant memories based on the current context,
//! formats them as constraint blocks, and produces `MessageBlock` entries
//! suitable for injection into the ledger. The retriever can also query the
//! project historian to provide chronological context alongside user preferences.
//!
//! The retriever supports two search modes. The primary mode delegates to the
//! memory indexer's semantic search. When an EngramDB bridge is configured, the
//! retriever can route queries through the biological memory system instead,
//! which provides emotional context and decay-aware recall.

use super::indexer::MemoryIndexer;
use super::types::MemoryEntry;
use anyhow::Result;
use irvin_core::{BlockType, MessageBlock};
use std::sync::Arc;
use tracing::debug;

/// Retriever that finds and formats relevant memories for ledger injection.
///
/// The retriever maintains a reference to the memory indexer and optionally
/// holds an EngramDB bridge. When the bridge is present, search operations
/// route through the biological memory system. Otherwise, queries delegate
/// to the indexer's semantic search implementation.
#[derive(Debug)]
pub struct MemoryRetriever {
    indexer: Arc<MemoryIndexer>,
    #[cfg(feature = "engram")]
    engram_bridge: Option<crate::EngramBridge>,
}

impl MemoryRetriever {
    /// Create a new memory retriever backed by the given indexer.
    ///
    /// The retriever will not have an EngramDB bridge. Search operations
    /// will use the indexer's semantic search implementation.
    #[must_use]
    pub fn new(indexer: Arc<MemoryIndexer>) -> Self {
        Self {
            indexer,
            #[cfg(feature = "engram")]
            engram_bridge: None,
        }
    }

    /// Create a new memory retriever with EngramDB bridge support.
    ///
    /// Search operations will route through the EngramDB bridge when present,
    /// providing emotional context and decay-aware recall.
    #[cfg(feature = "engram")]
    #[must_use]
    pub fn with_engram_bridge(indexer: Arc<MemoryIndexer>, bridge: crate::EngramBridge) -> Self {
        Self {
            indexer,
            engram_bridge: Some(bridge),
        }
    }

    /// Retrieve relevant memories and format them as a ledger `MessageBlock`.
    ///
    /// Searches the indexer for memories matching the given context, file path,
    /// and symbols. Returns a constraint block with `is_ledger = true` suitable
    /// for injection into the compression pipeline, or `None` if no relevant
    /// memories are found.
    ///
    /// The returned block is grouped by priority, with critical memories first,
    /// followed by high, normal, and low priority entries.
    pub async fn get_memory_ledger(
        &self,
        context: &str,
        file_path: Option<&str>,
        symbols: &[String],
        max_memories: usize,
    ) -> Result<Option<MessageBlock>> {
        if self.indexer.active_count() == 0 {
            return Ok(None);
        }

        let memories = self
            .indexer
            .search(context, file_path, symbols, max_memories)
            .await?;

        if memories.is_empty() {
            debug!("No relevant memories found for context");
            return Ok(None);
        }

        let ledger_content = format_memory_ledger(&memories);

        let block = MessageBlock::new(
            "system".to_string(),
            ledger_content,
            BlockType::Constraint,
        )
        .with_metadata("source", "memory_ledger");

        debug!(
            "Created memory ledger with {} memories ({} tokens)",
            memories.len(),
            block.token_count
        );

        Ok(Some(block))
    }

    /// Search for memories matching the given query.
    ///
    /// When an EngramDB bridge is configured, queries route through the
    /// biological memory system. Otherwise, delegates to the indexer's
    /// semantic search implementation.
    pub async fn search(
        &self,
        query: &str,
        file_path: Option<&str>,
        symbols: &[String],
        top_k: usize,
    ) -> Result<Vec<MemoryEntry>> {
        #[cfg(feature = "engram")]
        if let Some(ref bridge) = self.engram_bridge {
            return bridge
                .search(query, file_path, symbols, top_k)
                .await
                .map_err(Into::into);
        }

        self.indexer
            .search(query, file_path, symbols, top_k)
            .await
    }

    /// Search memories and historian entries, merging results.
    ///
    /// Queries the project historian for commit history first, then queries
    /// the memory retriever for user preferences, and merges both result sets.
    /// Historian entries are converted to `MemoryEntry` format for unified display.
    pub async fn search_with_historian(
        &self,
        query: &str,
        file_path: Option<&str>,
        symbols: &[String],
        top_k: usize,
        historian: Option<&Arc<crate::historian::HistorianIndexer>>,
    ) -> Result<Vec<super::types::MemoryEntry>> {
        let mut historian_entries = Vec::new();
        if let Some(hist) = historian {
            historian_entries = hist.search(query, top_k / 2).await?;
        }

        let memory_entries = self.search(query, file_path, symbols, top_k).await?;

        let mut merged = Vec::with_capacity(historian_entries.len() + memory_entries.len());

        for entry in historian_entries {
            let memory_entry =
                super::types::MemoryEntry::from_historian(&entry, super::types::DEFAULT_AGENT_ID);
            merged.push(memory_entry);
        }

        merged.extend(memory_entries);
        merged.truncate(top_k);
        Ok(merged)
    }

    /// Get all active memories from the indexer.
    #[must_use]
    pub fn get_all(&self) -> Vec<MemoryEntry> {
        self.indexer.get_all_active()
    }

    /// Get the total number of active memories in the indexer.
    #[must_use]
    pub fn count(&self) -> usize {
        self.indexer.active_count()
    }

    /// Get a reference to the underlying memory indexer.
    #[must_use]
    pub fn indexer(&self) -> &Arc<MemoryIndexer> {
        &self.indexer
    }
}

/// Format a list of memories into a ledger string for LLM injection.
///
/// Groups memories by priority and formats them with appropriate headers.
/// Critical memories appear first, followed by high, normal, and low priority
/// entries. Each entry includes scope context and explanation when available.
fn format_memory_ledger(memories: &[MemoryEntry]) -> String {
    use std::fmt::Write as _;

    let mut output = String::with_capacity(memories.len() * 128);
    let _ = write!(
        output,
        "# MEMORY LEDGER (Long-term user preferences)\
The following memories represent user preferences, past corrections, \
and important constraints. You MUST respect these when generating code.");

    let mut critical = Vec::new();
    let mut high = Vec::new();
    let mut normal = Vec::new();
    let mut low = Vec::new();

    for entry in memories {
        match entry.priority {
            super::types::MemoryPriority::Critical => critical.push(entry),
            super::types::MemoryPriority::High => high.push(entry),
            super::types::MemoryPriority::Normal => normal.push(entry),
            super::types::MemoryPriority::Low => low.push(entry),
        }
    }

    if !critical.is_empty() {
        output.push_str("## CRITICAL (Always obey)\n");
        for entry in &critical {
            let _ = write!(output, "{}", format_entry(entry));
        }
        output.push('\n');
    }

    if !high.is_empty() {
        output.push_str("## HIGH (Strongly prefer)\n");
        for entry in &high {
            let _ = write!(output, "{}", format_entry(entry));
        }
        output.push('\n');
    }

    if !normal.is_empty() {
        output.push_str("## NORMAL (Consider)\n");
        for entry in &normal {
            let _ = write!(output, "{}", format_entry(entry));
        }
        output.push('\n');
    }

    if !low.is_empty() {
        output.push_str("## LOW (Reference only)\n");
        for entry in &low {
            let _ = write!(output, "{}", format_entry(entry));
        }
    }

    output
}

/// Format a single memory entry for the ledger.
///
/// Includes the memory icon, content, scope context (file paths and symbols),
/// and explanation when available.
fn format_entry(entry: &MemoryEntry) -> String {
    use std::fmt::Write as _;

    let mut line = String::with_capacity(128);
    let _ = write!(line, "- {} {}", entry.kind.icon(), entry.content);

    if !entry.scope.file_paths.is_empty() || !entry.scope.symbols.is_empty() {
        let mut context_parts = Vec::with_capacity(entry.scope.file_paths.len() + entry.scope.symbols.len());
        for fp in &entry.scope.file_paths {
            context_parts.push(fp.display().to_string());
        }
        for sym in &entry.scope.symbols {
            context_parts.push(sym.clone());
        }
        let _ = write!(line, " [{}]", context_parts.join(", "));
    }

    if let Some(ref expl) = entry.explanation {
        let _ = write!(line, " - {}", expl);
    }

    line.push('\n');
    line
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{MemoryPriority, MemoryScope};
    use irvin_inference::SentenceEmbedder;
    use irvin_storage::SqliteBackend;
    use std::path::PathBuf;
    use crate::types::FeedbackKind;

    const DUMMY_DIM: usize = 384;

    fn make_entry(content: &str, priority: MemoryPriority) -> MemoryEntry {
        let mut entry = MemoryEntry::from_note(
            content.to_string(),
            "default",
            MemoryScope::global(),
            priority,
            vec![],
            None,
        );
        entry.embedding = Some(vec![0.1; DUMMY_DIM]);
        entry
    }

    #[test]
    fn format_memory_ledger_empty_still_has_header() {
        let output = format_memory_ledger(&[]);
        assert!(output.contains("MEMORY LEDGER"));
        assert!(output.contains("MUST respect"));
        assert!(output.contains("Long-term user preferences"));
    }

    #[test]
    fn format_memory_ledger_groups_by_priority() {
        let memories = vec![
            make_entry("Always use async/await", MemoryPriority::Critical),
            make_entry("Prefer Result over unwrap", MemoryPriority::High),
            make_entry("Use snake_case", MemoryPriority::Normal),
            make_entry("Prefer tabs over spaces", MemoryPriority::Low),
        ];

        let output = format_memory_ledger(&memories);

        assert!(output.contains("CRITICAL (Always obey)"));
        assert!(output.contains("HIGH (Strongly prefer)"));
        assert!(output.contains("NORMAL (Consider)"));
        assert!(output.contains("LOW (Reference only)"));
        assert!(output.contains("async/await"));
        assert!(output.contains("Result over unwrap"));
        assert!(output.contains("snake_case"));
        assert!(output.contains("tabs over spaces"));

        let critical_pos = output.find("CRITICAL").unwrap();
        let high_pos = output.find("HIGH").unwrap();
        let normal_pos = output.find("NORMAL").unwrap();
        let low_pos = output.find("LOW").unwrap();
        assert!(
            critical_pos < high_pos,
            "Critical should appear before High"
        );
        assert!(
            high_pos < normal_pos,
            "High should appear before Normal"
        );
        assert!(
            normal_pos < low_pos,
            "Normal should appear before Low"
        );
    }

    #[test]
    fn format_entry_with_scope_includes_context() {
        let mut entry = make_entry("Use JWT tokens", MemoryPriority::High);
        entry.scope.file_paths.push(PathBuf::from("src/auth.rs"));
        entry.scope.symbols.insert("authenticate".to_string());
        entry.explanation = Some("Company security policy".to_string());

        let formatted = format_entry(&entry);

        assert!(formatted.contains("JWT tokens"));
        assert!(formatted.contains("src/auth.rs"));
        assert!(formatted.contains("authenticate"));
        assert!(formatted.contains("Company security policy"));
        assert!(formatted.starts_with("- "));
        assert!(formatted.ends_with('\n'));
    }

    #[test]
    fn format_entry_simple_omits_empty_scope() {
        let entry = make_entry("Simple note", MemoryPriority::Normal);
        let formatted = format_entry(&entry);

        assert!(formatted.contains("Simple note"));
        assert!(!formatted.contains("["));
        assert!(!formatted.contains("]"));
        assert!(formatted.starts_with("- "));
        assert!(formatted.ends_with('\n'));
    }

    #[test]
    fn format_entry_with_multiple_files_and_symbols() {
        let mut entry = make_entry("Shared utility", MemoryPriority::Normal);
        entry.scope.file_paths.push(PathBuf::from("src/utils.rs"));
        entry.scope.file_paths.push(PathBuf::from("src/helpers.rs"));
        entry.scope.symbols.insert("helper_fn".to_string());
        entry.scope.symbols.insert("util_fn".to_string());

        let formatted = format_entry(&entry);

        assert!(formatted.contains("src/utils.rs"));
        assert!(formatted.contains("src/helpers.rs"));
        assert!(formatted.contains("helper_fn"));
        assert!(formatted.contains("util_fn"));
        assert!(formatted.contains("["));
        assert!(formatted.contains("]"));
    }

    #[test]
    fn format_entry_with_explanation_appends_dash() {
        let mut entry = make_entry("Prefer explicit returns", MemoryPriority::Normal);
        entry.explanation = Some("Team convention".to_string());

        let formatted = format_entry(&entry);

        assert!(formatted.contains("Prefer explicit returns"));
        assert!(formatted.contains(" - Team convention"));
    }

    #[test]
    fn format_entry_without_explanation_omits_dash() {
        let entry = make_entry("No explanation here", MemoryPriority::Normal);
        let formatted = format_entry(&entry);

        assert!(formatted.contains("No explanation here"));
        assert!(!formatted.contains(" - "));
    }

    #[test]
    fn format_memory_ledger_omits_empty_priority_sections() {
        let memories = vec![
            make_entry("Critical only", MemoryPriority::Critical),
            make_entry("Low only", MemoryPriority::Low),
        ];

        let output = format_memory_ledger(&memories);

        assert!(output.contains("CRITICAL"));
        assert!(output.contains("LOW"));
        assert!(!output.contains("HIGH (Strongly prefer)"));
        assert!(!output.contains("NORMAL (Consider)"));
    }

    #[test]
    fn format_entry_icon_varies_by_kind() {
        use crate::types::FeedbackKind;

        let mut note_entry = make_entry("Note content", MemoryPriority::Normal);
        note_entry.kind = FeedbackKind::ExplicitNote;

        let mut pattern_entry = make_entry("Pattern content", MemoryPriority::Normal);
        pattern_entry.kind = FeedbackKind::PatternDetected;

        let note_formatted = format_entry(&note_entry);
        let pattern_formatted = format_entry(&pattern_entry);

        assert_ne!(note_formatted, pattern_formatted);
        assert!(note_formatted.starts_with("- "));
        assert!(pattern_formatted.starts_with("- "));
    }

    async fn make_indexer() -> Arc<MemoryIndexer> {
        let backend = Arc::new(
            SqliteBackend::new_in_memory().expect("in-memory sqlite backend"),
        );
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        Arc::new(
            MemoryIndexer::with_config(backend, embedder, 100)
                .await
                .expect("indexer creation"),
        )
    }

    #[tokio::test]
    async fn retriever_count_matches_indexer() {
        let indexer = make_indexer().await;
        let retriever = MemoryRetriever::new(Arc::clone(&indexer));

        assert_eq!(retriever.count(), 0);

        let entry = make_entry("Test memory", MemoryPriority::Normal);
        indexer.index(entry).await.expect("index should succeed");

        assert_eq!(retriever.count(), 1);
    }

    #[tokio::test]
    async fn retriever_get_all_returns_active_memories() {
        let indexer = make_indexer().await;
        let retriever = MemoryRetriever::new(Arc::clone(&indexer));

        let entry1 = make_entry("First memory", MemoryPriority::Normal);
        let entry2 = make_entry("Second memory", MemoryPriority::High);

        indexer.index(entry1).await.expect("index should succeed");
        indexer.index(entry2).await.expect("index should succeed");

        let all = retriever.get_all();
        assert_eq!(all.len(), 2);
    }

    #[tokio::test]
    async fn retriever_get_memory_ledger_returns_none_when_empty() {
        let indexer = make_indexer().await;
        let retriever = MemoryRetriever::new(Arc::clone(&indexer));

        let result = retriever
            .get_memory_ledger("any query", None, &[], 10)
            .await
            .expect("should succeed");

        assert!(result.is_none(), "Should return None when no memories");
    }

    #[tokio::test]
    async fn retriever_index_accessor_returns_correct_indexer() {
        let indexer = make_indexer().await;
        let retriever = MemoryRetriever::new(Arc::clone(&indexer));

        let indexer_ref = retriever.indexer();
        assert_eq!(indexer_ref.active_count(), 0);

        let entry = make_entry("Test", MemoryPriority::Normal);
        indexer.index(entry).await.expect("index should succeed");

        assert_eq!(indexer_ref.active_count(), 1);
    }

    #[test]
    fn format_memory_ledger_respects_priority_ordering() {
        let memories = vec![
            make_entry("Low priority first", MemoryPriority::Low),
            make_entry("Critical priority second", MemoryPriority::Critical),
            make_entry("High priority third", MemoryPriority::High),
        ];

        let output = format_memory_ledger(&memories);

        let critical_pos = output.find("Critical priority").unwrap();
        let high_pos = output.find("High priority").unwrap();
        let low_pos = output.find("Low priority").unwrap();

        assert!(
            critical_pos < high_pos,
            "Critical should appear before High in output"
        );
        assert!(
            high_pos < low_pos,
            "High should appear before Low in output"
        );
    }

    #[test]
    fn test_format_memory_ledger_priority_ordering() {
        let memories = vec![
            MemoryEntry {
                id: "1".to_string(),
                content: "Low priority".to_string(),
                kind: FeedbackKind::ExplicitNote,
                priority: MemoryPriority::Low,
                scope: MemoryScope::default(),
                rejected_diff: None,
                explanation: None,
                embedding: None,
                created_at: 0,
                last_accessed: 0,
                access_count: 0,
                active: true,
                tags: vec![],
                agent_id: "default".to_string(),
            },
            MemoryEntry {
                id: "2".to_string(),
                content: "Critical rule".to_string(),
                kind: FeedbackKind::RuleDefinition,
                priority: MemoryPriority::Critical,
                scope: MemoryScope::default(),
                rejected_diff: None,
                explanation: None,
                embedding: None,
                created_at: 0,
                last_accessed: 0,
                access_count: 0,
                active: true,
                tags: vec![],
                agent_id: "default".to_string(),
            },
            MemoryEntry {
                id: "3".to_string(),
                content: "High preference".to_string(),
                kind: FeedbackKind::ExplicitNote,
                priority: MemoryPriority::High,
                scope: MemoryScope::default(),
                rejected_diff: None,
                explanation: None,
                embedding: None,
                created_at: 0,
                last_accessed: 0,
                access_count: 0,
                active: true,
                tags: vec![],
                agent_id: "default".to_string(),
            },
        ];

        let ledger = format_memory_ledger(&memories);

        // Verify ordering: CRITICAL -> HIGH -> NORMAL -> LOW
        let critical_pos = ledger.find("## CRITICAL").unwrap();
        let high_pos = ledger.find("## HIGH").unwrap();
        let low_pos = ledger.find("## LOW").unwrap();

        assert!(critical_pos < high_pos);
        assert!(high_pos < low_pos);

        // Verify content is present
        assert!(ledger.contains("Critical rule"));
        assert!(ledger.contains("High preference"));
        assert!(ledger.contains("Low priority"));
    }

    #[test]
    fn test_format_entry_with_scope_and_explanation() {
        let mut scope = MemoryScope::default();
        scope.file_paths.push(PathBuf::from("src/auth.rs"));
        scope.symbols.insert("login".to_string());

        let entry = MemoryEntry {
            id: "test".to_string(),
            content: "Use bcrypt for passwords".to_string(),
            kind: FeedbackKind::RuleDefinition,
            priority: MemoryPriority::Critical,
            scope,
            rejected_diff: None,
            explanation: Some("Security requirement".to_string()),
            embedding: None,
            created_at: 0,
            last_accessed: 0,
            access_count: 5,
            active: true,
            tags: vec![],
            agent_id: "default".to_string(),
        };

        let formatted = format_entry(&entry);

        assert!(formatted.contains("Use bcrypt for passwords"));
        assert!(formatted.contains("src/auth.rs"));
        assert!(formatted.contains("login"));
        assert!(formatted.contains("Security requirement"));
    }

    #[test]
    fn test_format_entry_without_optional_fields() {
        let entry = MemoryEntry {
            id: "test".to_string(),
            content: "Simple note".to_string(),
            kind: FeedbackKind::ExplicitNote,
            priority: MemoryPriority::Normal,
            scope: MemoryScope::default(),
            rejected_diff: None,
            explanation: None,
            embedding: None,
            created_at: 0,
            last_accessed: 0,
            access_count: 0,
            active: true,
            tags: vec![],
            agent_id: "default".to_string(),
        };

        let formatted = format_entry(&entry);

        assert!(formatted.contains("Simple note"));
        assert!(!formatted.contains("[")); // No scope brackets
        assert!(!formatted.contains(" - ")); // No explanation separator
    }
}
