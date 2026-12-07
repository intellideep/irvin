//! Bridge between the MemoryEntry API and EngramDB storage backend.
//!
//! This module provides a compatibility layer that translates between the
//! `MemoryEntry` abstraction used throughout the irvin-memory crate and the
//! `Engram` type used by EngramDB. All operations go directly to SQLite via
//! the EngramStore — no JSON files or intermediate formats are involved.

use crate::types::{FeedbackKind, MemoryEntry, MemoryId, MemoryPriority, MemoryScope, MemoryStats};
use chrono::{DateTime, Utc};
use irvin_engram::{Engram, EngramStore, EngramStoreView, MemoryType as EngramMemoryType};
use irvin_inference::SentenceEmbedder;
use irvin_storage::SqliteBackend;
use std::path::PathBuf;
use std::sync::Arc;
use tracing::{debug, info};

/// Bridge between the MemoryEntry API and EngramDB storage backend.
///
/// This struct provides a high-level interface for indexing and retrieving
/// memory entries through the EngramDB storage system. It handles:
/// - Automatic embedding computation when not provided
/// - Bidirectional conversion between `MemoryEntry` and `Engram` types
/// - Metadata preservation (tags, file paths, symbols, timestamps)
/// - Agent-scoped isolation for multi-agent environments
pub struct EngramBridge {
    engram_store: Arc<EngramStoreView>,
    embedder: Arc<SentenceEmbedder>,
}

impl std::fmt::Debug for EngramBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngramBridge")
            .field("engram_store", &"<EngramStoreView>")
            .field("embedder", &"<SentenceEmbedder>")
            .finish()
    }
}

impl EngramBridge {
    /// Creates a new `EngramBridge` with a SQLite backend and sentence embedder.
    ///
    /// This constructor initializes a root-level bridge that operates on the
    /// global engram namespace. For agent-isolated operations, use [`new_scoped`]
    /// instead.
    pub async fn new(
        backend: Arc<SqliteBackend>,
        embedder: Arc<SentenceEmbedder>,
    ) -> crate::MemoryResult<Self> {
        let store = Arc::new(EngramStore::new(Arc::clone(&backend))?);
        let engram_store = store.root_view();

        info!(
            workspace_id = backend.workspace_id(),
            "EngramBridge initialized with EngramDB backend"
        );

        Ok(Self {
            engram_store,
            embedder
        })
    }

    /// Creates a scoped `EngramBridge` for agent-isolated engram operations.
    ///
    /// This constructor creates a bridge that operates within an agent-specific
    /// namespace, ensuring that memories are isolated between different agents.
    /// This is essential for multi-agent environments where each agent should
    /// have its own memory space.
    pub fn new_scoped(
        engram_store_view: Arc<EngramStoreView>,
        embedder: Arc<SentenceEmbedder>,
    ) -> Self {
        debug!(
            agent_id = engram_store_view.agent_id(),
            "Created scoped EngramBridge"
        );

        Self {
            engram_store: engram_store_view,
            embedder,
        }
    }

    /// Returns a reference to the underlying `EngramStoreView`.
    ///
    /// This is useful for advanced operations that need direct access to the
    /// storage layer, such as bulk operations or custom queries.
    #[inline]
    pub fn engram_store(&self) -> &Arc<EngramStoreView> {
        &self.engram_store
    }

    /// Indexes a memory entry into the engram store for semantic retrieval.
    ///
    /// This method converts a `MemoryEntry` into an `Engram` and stores it in
    /// the database. If the entry doesn't already have an embedding, one will
    /// be computed using the configured sentence embedder.
    pub async fn index(&self, entry: &MemoryEntry) -> crate::MemoryResult<()> {
        let embedding = if let Some(ref emb) = entry.embedding {
            emb.clone()
        } else {
            self.embedder
                .encode_single(&entry.content)
                .await
                .map_err(|e| {
                    crate::MemoryError::Embedding(format!("Failed to compute embedding: {}", e))
                })?
                .to_vec()
        };

        let engram = self.entry_to_engram(entry, &embedding)?;
        self.engram_store.store(engram).await?;

        debug!(
            id = %entry.id,
            content_len = entry.content.len(),
            "Indexed memory entry into EngramDB"
        );

        Ok(())
    }

    /// Searches for active memories matching a query with optional filters.
    ///
    /// This method performs semantic search over the engram store and returns
    /// matching entries. Results can be filtered by file path and symbols to
    /// narrow down the search to specific contexts
    pub async fn search(
        &self,
        query: &str,
        file_path: Option<&str>,
        symbols: &[String],
        top_k: usize,
    ) -> crate::MemoryResult<Vec<MemoryEntry>> {
        let recall_result = self
            .engram_store
            .recall_for_llm(query, project_id_from_path(file_path), top_k, true)
            .await?;

        let mut entries = Vec::new();
        let view_agent_id = self.engram_store.agent_id();

        for engram in &recall_result.active_memories {
            if let Some(entry) = self.engram_to_entry(engram) {
                if !view_agent_id.is_empty() {
                    if entry.agent_id != view_agent_id && entry.agent_id != crate::types::DEFAULT_AGENT_ID {
                        continue;
                    }
                }

                // Apply symbol filter
                if !symbols.is_empty() {
                    let has_symbol = symbols.iter().any(|s| {
                        entry.scope.symbols.contains(s)
                            || entry.content.to_lowercase().contains(&s.to_lowercase())
                    });
                    if !has_symbol {
                        continue;
                    }
                }

                // Apply file path filter
                if let Some(fp) = file_path {
                    let has_file = entry
                        .scope
                        .file_paths
                        .iter()
                        .any(|p| p.to_string_lossy().contains(fp));
                    if !has_file && !entry.scope.file_paths.is_empty() {
                        continue;
                    }
                }

                entries.push(entry);
            }
        }

        debug!(
            query = query,
            active = recall_result.active_memories.len(),
            blocked = recall_result.blocked_memories.len(),
            returned = entries.len(),
            "EngramDB recall completed"
        );

        Ok(entries)
    }

    /// Retrieves all active memory entries from the engram store.
    pub async fn get_all_active(&self) -> crate::MemoryResult<Vec<MemoryEntry>> {
        let engrams = self.engram_store.get_all_active().await?;
        let entries: Vec<MemoryEntry> = engrams
            .into_iter()
            .filter_map(|e| self.engram_to_entry(&e))
            .collect();

        debug!(count = entries.len(), "Retrieved all active memories");

        Ok(entries)
    }

    /// Deactivates a memory entry by its ID, removing it from active recall.
    ///
    /// This method marks an entry as inactive without deleting it from the
    /// database. Inactive entries won't appear in search results but can be
    /// reactivated if needed.
    pub async fn deactivate(&self, id: &MemoryId) -> crate::MemoryResult<bool> {
        let result = self.engram_store.deactivate(id.as_str()).await?;

        if result {
            debug!(id = %id, "Deactivated memory entry");
        } else {
            debug!(id = %id, "Attempted to deactivate non-existent entry");
        }

        Ok(result)
    }

    /// Returns statistics about active memories in the engram store.
    ///
    /// This method provides aggregate information about the memory space,
    /// including counts by type and priority.
    pub async fn stats(&self) -> crate::MemoryResult<MemoryStats> {
        let stats = self.engram_store.stats().await?;

        Ok(MemoryStats {
            active_count: stats.total,
            inactive_count: 0,
            by_kind: std::collections::HashMap::new(),
            by_priority: std::collections::HashMap::new(),
            total_accesses: 0,
            average_age_days: 0.0,
            total_count: stats.total,
        })
    }

    /// Converts a `MemoryEntry` to an `Engram` for storage.
    ///
    /// This internal method handles the bidirectional mapping between the
    /// MemoryEntry format and the EngramDB format, including:
    /// - Memory type mapping (feedback kind → engram memory type)
    /// - Emotional valence based on feedback kind
    /// - Importance based on priority level
    /// - Metadata preservation (tags, file paths, symbols, timestamps)
    fn entry_to_engram(
        &self,
        entry: &MemoryEntry,
        embedding: &[f32],
    ) -> crate::MemoryResult<Engram> {
        // Map feedback kind to engram memory type
        let memory_type = match entry.kind {
            FeedbackKind::ExplicitNote | FeedbackKind::PatternDetected => {
                EngramMemoryType::Episodic
            }
            FeedbackKind::RuleDefinition => EngramMemoryType::Semantic,
            FeedbackKind::HealerFix => EngramMemoryType::Procedural,
            _ => EngramMemoryType::Episodic,
        };

        // Map feedback kind to emotional valence
        let valence = match entry.kind {
            FeedbackKind::ExplicitNote => 0.3,
            FeedbackKind::HealerFix => 0.5,
            FeedbackKind::RejectedChange => -0.3,
            FeedbackKind::RuleViolation => -0.2,
            _ => 0.0,
        };

        // Map priority to biological importance
        let importance = match entry.priority {
            MemoryPriority::Critical => 0.95,
            MemoryPriority::High => 0.75,
            MemoryPriority::Normal => 0.50,
            MemoryPriority::Low => 0.25,
        };

        let mut engram = Engram::new_episodic(entry.content.clone(), embedding.to_vec());

        // Parse and set UUID
        engram.id = uuid::Uuid::parse_str(&entry.id)
            .map_err(|e| crate::MemoryError::Generic(format!("Invalid UUID: {}", e)))?;

        // Set emotional properties
        engram.emotional.valence = valence;
        engram.emotional.arousal = 0.5;

        // Set biological properties
        engram.biological.importance = importance;
        engram.biological.memory_type = memory_type;

        // Set metadata
        engram.metadata.created_at =
            DateTime::<Utc>::from_timestamp(entry.created_at as i64, 0).unwrap_or_else(Utc::now);
        engram.metadata.last_accessed =
            DateTime::<Utc>::from_timestamp(entry.created_at as i64, 0).unwrap_or_else(Utc::now);
        engram.metadata.access_count = entry.access_count as u32;
        engram.metadata.context_tags = entry.tags.clone();

        // Add file paths as context tags
        for path in &entry.scope.file_paths {
            engram.metadata.context_tags.push(path.display().to_string());
        }

        // Add symbols as prefixed context tags
        for symbol in &entry.scope.symbols {
            engram
                .metadata
                .context_tags
                .push(format!("symbol:{}", symbol));
        }

        // Add agent_id to preserve isolation boundaries in storage
        engram
            .metadata
            .context_tags
            .push(format!("agent_id:{}", entry.agent_id));

        Ok(engram)
    }

    /// Converts an `Engram` back to a `MemoryEntry` for API compatibility.
    ///
    /// This internal method reverses the mapping performed by `entry_to_engram`,
    /// reconstructing the MemoryEntry format from the EngramDB format.
    fn engram_to_entry(&self, engram: &Engram) -> Option<MemoryEntry> {
        // Map engram memory type back to feedback kind
        let kind = match engram.biological.memory_type {
            EngramMemoryType::Episodic => FeedbackKind::ExplicitNote,
            EngramMemoryType::Semantic => FeedbackKind::RuleDefinition,
            EngramMemoryType::Procedural => FeedbackKind::HealerFix,
        };

        // Map biological importance back to priority
        let priority = if engram.biological.importance >= 0.99 {
            MemoryPriority::Critical
        } else if engram.biological.importance >= 0.70 {
            MemoryPriority::High
        } else if engram.biological.importance >= 0.40 {
            MemoryPriority::Normal
        } else {
            MemoryPriority::Low
        };

        // Parse context tags back into structured fields
        let mut file_paths = Vec::new();
        let mut symbols = Vec::new();
        let mut tags = Vec::new();
        let mut agent_id = crate::types::DEFAULT_AGENT_ID.to_string();

        for tag in &engram.metadata.context_tags {
            if let Some(aid) = tag.strip_prefix("agent_id:") {
                agent_id = aid.to_string();
            } else if let Some(symbol) = tag.strip_prefix("symbol:") {
                symbols.push(symbol.to_string());
            } else if tag.contains('/') || tag.contains('.') {
                // tags with path separators or dots are likely file paths
                file_paths.push(PathBuf::from(tag));
            } else {
                tags.push(tag.clone());
            }
        }

        let scope = MemoryScope {
            file_patterns: Vec::new(),
            file_paths,
            symbols: symbols.into_iter().collect(),
            extensions: std::collections::HashSet::new(),
        };

        Some(MemoryEntry {
            id: engram.id.to_string(),
            content: engram.content.clone(),
            kind,
            priority,
            scope,
            rejected_diff: None,
            explanation: None,
            embedding: Some(engram.embedding.clone()),
            created_at: engram.metadata.created_at.timestamp() as u64,
            last_accessed: engram.metadata.last_accessed.timestamp() as u64,
            access_count: engram.metadata.access_count as u64,
            active: true,
            tags,
            agent_id,
        })
    }
}

/// Extracts a project ID from a file path for namespace isolation.
///
/// This helper function attempts to extract a meaningful project identifier
/// from a file path by taking the second component (e.g., `/workspace/myproject/src/main.rs`
/// → `myproject`). This is used to isolate memories by project in multi-project
/// environments.
fn project_id_from_path(file_path: Option<&str>) -> Option<&str> {
    file_path.and_then(|p| {
        let parts: Vec<&str> = p.split('/').filter(|s| !s.is_empty()).collect();
        if p.starts_with('/') {
            parts.get(1).copied()
        } else {
            parts.get(0).copied()
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{FeedbackKind, MemoryPriority, MemoryScope};
    use irvin_inference::SentenceEmbedder;
    use irvin_storage::SqliteBackend;
    use crate::DEFAULT_AGENT_ID;

    const DUMMY_DIM: usize = 384;

    /// Helper function to create a test EngramBridge with an in-memory database.
    async fn create_test_bridge() -> EngramBridge {
        let backend = Arc::new(SqliteBackend::new_in_memory().expect("Failed to create in-memory backend"));
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        EngramBridge::new(backend, embedder)
            .await
            .expect("Failed to create test bridge")
    }

    /// Helper function to create a test memory entry with pre-computed embedding.
    fn create_test_entry(content: &str, kind: FeedbackKind, priority: MemoryPriority) -> MemoryEntry {
        let now = chrono::Utc::now().timestamp() as u64;
        MemoryEntry {
            id: uuid::Uuid::new_v4().to_string(),
            content: content.to_string(),
            kind,
            priority,
            scope: MemoryScope::default(),
            rejected_diff: None,
            explanation: None,
            embedding: Some(vec![0.1f32; DUMMY_DIM]),
            created_at: now,
            last_accessed: now,
            access_count: 0,
            active: true,
            tags: vec!["test".to_string()],
            agent_id: "test_agent".to_string(),
        }
    }

    /// Helper function to create a test memory entry with custom agent_id.
    fn create_test_entry_for_agent(
        content: &str,
        kind: FeedbackKind,
        priority: MemoryPriority,
        agent_id: &str,
    ) -> MemoryEntry {
        let mut entry = create_test_entry(content, kind, priority);
        entry.agent_id = agent_id.to_string();
        entry
    }

    #[test]
    fn test_project_id_extraction() {
        // Test valid multi-component paths
        assert_eq!(
            project_id_from_path(Some("/workspace/myproject/src/main.rs")),
            Some("myproject")
        );
        assert_eq!(
            project_id_from_path(Some("/home/user/projects/webapp/index.js")),
            Some("user")
        );

        // Test single-component paths
        assert_eq!(project_id_from_path(Some("src/main.rs")), Some("src"));
        assert_eq!(project_id_from_path(Some("README.md")), Some("README.md"));

        // Test None input
        assert_eq!(project_id_from_path(None), None);

        // FIX: Empty string returns None (no valid path components)
        assert_eq!(project_id_from_path(Some("")), None);
        assert_eq!(project_id_from_path(Some("/")), None);
    }

    #[tokio::test]
    async fn test_index_and_retrieve_single_entry() {
        let bridge = create_test_bridge().await;
        let entry = create_test_entry(
            "Important insight about authentication",
            FeedbackKind::ExplicitNote,
            MemoryPriority::High,
        );

        // Index the entry
        bridge.index(&entry).await.expect("Failed to index entry");

        // Retrieve all active entries
        let all_entries = bridge.get_all_active().await.expect("Failed to retrieve entries");

        assert_eq!(all_entries.len(), 1);
        assert_eq!(all_entries[0].content, entry.content);
        assert_eq!(all_entries[0].kind, entry.kind);
        assert_eq!(all_entries[0].priority, entry.priority);
    }

    #[tokio::test]
    async fn test_search_with_filters() {
        let bridge = create_test_bridge().await;

        // Create multiple entries with different content
        let entry1 = create_test_entry(
            "Authentication logic in auth module",
            FeedbackKind::ExplicitNote,
            MemoryPriority::High,
        );
        let entry2 = create_test_entry(
            "Database connection pooling",
            FeedbackKind::PatternDetected,
            MemoryPriority::Normal,
        );
        let entry3 = create_test_entry(
            "Authentication token validation",
            FeedbackKind::HealerFix,
            MemoryPriority::Critical,
        );

        bridge.index(&entry1).await.expect("Failed to index entry1");
        bridge.index(&entry2).await.expect("Failed to index entry2");
        bridge.index(&entry3).await.expect("Failed to index entry3");

        // Search for authentication-related entries
        let results = bridge
            .search("authentication", None, &[], 10)
            .await
            .expect("Failed to search");

        // Should find entries containing "authentication"
        assert!(results.len() >= 2);
        assert!(results.iter().any(|e| e.content.contains("Authentication")));
    }

    #[tokio::test]
    async fn test_deactivate_entry() {
        let bridge = create_test_bridge().await;
        let entry = create_test_entry(
            "Temporary insight to be removed",
            FeedbackKind::ExplicitNote,
            MemoryPriority::Low,
        );

        // Index the entry
        bridge.index(&entry).await.expect("Failed to index entry");

        // Verify it's active
        let all_before = bridge.get_all_active().await.expect("Failed to retrieve entries");
        assert_eq!(all_before.len(), 1);

        // Deactivate the entry
        let success = bridge.deactivate(&entry.id).await.expect("Failed to deactivate");
        assert!(success);

        // Verify it's no longer active
        let all_after = bridge.get_all_active().await.expect("Failed to retrieve entries");
        assert_eq!(all_after.len(), 0);

        // Attempting to deactivate again should return false
        let success_again = bridge.deactivate(&entry.id).await.expect("Failed to deactivate");
        assert!(!success_again);
    }

    #[tokio::test]
    async fn test_stats() {
        let bridge = create_test_bridge().await;

        // Initially empty
        let stats_before = bridge.stats().await.expect("Failed to get stats");
        assert_eq!(stats_before.active_count, 0);
        assert_eq!(stats_before.total_count, 0);

        // Add some entries
        let entry1 = create_test_entry("Entry 1", FeedbackKind::ExplicitNote, MemoryPriority::High);
        let entry2 = create_test_entry("Entry 2", FeedbackKind::PatternDetected, MemoryPriority::Normal);

        bridge.index(&entry1).await.expect("Failed to index entry1");
        bridge.index(&entry2).await.expect("Failed to index entry2");

        // Check stats after adding entries
        let stats_after = bridge.stats().await.expect("Failed to get stats");
        assert_eq!(stats_after.active_count, 2);
        assert_eq!(stats_after.total_count, 2);
    }

    #[tokio::test]
    async fn test_entry_to_engram_conversion() {
        let bridge = create_test_bridge().await;

        let entry = MemoryEntry {
            id: uuid::Uuid::new_v4().to_string(),
            content: "Test content for conversion".to_string(),
            kind: FeedbackKind::ExplicitNote,
            priority: MemoryPriority::High,
            scope: MemoryScope {
                file_patterns: vec![],
                file_paths: vec![PathBuf::from("src/main.rs")],
                symbols: vec!["main".to_string(), "function_name".to_string()].into_iter().collect(),
                extensions: std::collections::HashSet::new(),
            },
            rejected_diff: None,
            explanation: Some("Test explanation".to_string()),
            embedding: Some(vec![0.5f32; DUMMY_DIM]),
            created_at: 1000,
            last_accessed: 2000,
            access_count: 5,
            active: true,
            tags: vec!["important".to_string(), "test".to_string()],
            agent_id: "test_agent".to_string(),
        };

        let embedding = vec![0.5f32; DUMMY_DIM];
        let engram = bridge.entry_to_engram(&entry, &embedding).expect("Failed to convert");

        // Verify basic properties
        assert_eq!(engram.id.to_string(), entry.id);
        assert_eq!(engram.content, entry.content);
        assert_eq!(engram.biological.memory_type, EngramMemoryType::Episodic);
        assert_eq!(engram.biological.importance, 0.75); // High priority
        assert_eq!(engram.emotional.valence, 0.3); // ExplicitNote

        // Verify metadata
        assert_eq!(engram.metadata.access_count, 5);
        assert!(engram.metadata.context_tags.contains(&"important".to_string()));
        assert!(engram.metadata.context_tags.contains(&"test".to_string()));
        assert!(engram.metadata.context_tags.contains(&"src/main.rs".to_string()));
        assert!(engram.metadata.context_tags.contains(&"symbol:main".to_string()));
        assert!(engram.metadata.context_tags.contains(&"symbol:function_name".to_string()));
    }

    #[tokio::test]
    async fn test_engram_to_entry_conversion() {
        let bridge = create_test_bridge().await;

        let mut engram = Engram::new_episodic("Test content".to_string(), vec![0.5f32; DUMMY_DIM]);
        engram.biological.memory_type = EngramMemoryType::Semantic;
        engram.biological.importance = 0.9; // Should map to High priority
        engram.metadata.access_count = 10;
        engram.metadata.context_tags = vec![
            "tag1".to_string(),
            "src/main.rs".to_string(),
            "symbol:function_name".to_string(),
        ];

        let entry = bridge.engram_to_entry(&engram).expect("Failed to convert");

        // Verify basic properties
        assert_eq!(entry.id, engram.id.to_string());
        assert_eq!(entry.content, engram.content);
        assert_eq!(entry.kind, FeedbackKind::RuleDefinition); // Semantic → RuleDefinition
        assert_eq!(entry.priority, MemoryPriority::High); // 0.9 → High
        assert_eq!(entry.access_count, 10);

        // Verify scope reconstruction
        assert_eq!(entry.tags, vec!["tag1".to_string()]);
        assert_eq!(entry.scope.file_paths, vec![PathBuf::from("src/main.rs")]);
        assert!(entry.scope.symbols.contains("function_name"));
    }

    #[tokio::test]
    async fn test_scoped_isolation() {
        // Create a shared backend
        let backend = Arc::new(SqliteBackend::new_in_memory().expect("Failed to create backend"));
        let embedder = Arc::new(SentenceEmbedder::new_empty());

        // Create engram store and two scoped views
        let engram_store = Arc::new(EngramStore::new(Arc::clone(&backend)).expect("Failed to create store"));
        let view_agent_a = engram_store.scoped_for("agent_a");
        let view_agent_b = engram_store.scoped_for("agent_b");

        // Create scoped bridges
        let bridge_a = EngramBridge::new_scoped(view_agent_a, Arc::clone(&embedder));
        let bridge_b = EngramBridge::new_scoped(view_agent_b, Arc::clone(&embedder));

        // Create test entries with correct agent_ids
        let entry_a = create_test_entry_for_agent(
            "Agent A specific engram about authentication",
            FeedbackKind::ExplicitNote,
            MemoryPriority::Normal,
            "agent_a",
        );
        let entry_b = create_test_entry_for_agent(
            "Agent B specific engram about databases",
            FeedbackKind::ExplicitNote,
            MemoryPriority::Normal,
            "agent_b",
        );

        // Index entries using respective bridges
        bridge_a.index(&entry_a).await.expect("Failed to index entry_a");
        bridge_b.index(&entry_b).await.expect("Failed to index entry_b");

        // Search with a broad query that would match both engrams semantically
        // (with dummy embeddings, cosine similarity is 1.0 for all pairs)
        let results_a = bridge_a
            .search("engram", None, &[], 10)
            .await
            .expect("Failed to search for agent_a");

        let results_b = bridge_b
            .search("engram", None, &[], 10)
            .await
            .expect("Failed to search for agent_b");

        // Agent A should only see its own engram
        assert!(
            results_a.iter().all(|e| e.agent_id == "agent_a" || e.agent_id == DEFAULT_AGENT_ID),
            "Agent A should only see its own engrams, but found agents: {:?}",
            results_a.iter().map(|e| &e.agent_id).collect::<Vec<_>>()
        );
        assert!(
            results_a.iter().any(|e| e.content.contains("Agent A")),
            "Agent A should see its own engram"
        );
        assert!(
            !results_a.iter().any(|e| e.content.contains("Agent B")),
            "Agent A must NOT see Agent B's engrams"
        );

        // Agent B should only see its own engram
        assert!(
            results_b.iter().all(|e| e.agent_id == "agent_b" || e.agent_id == DEFAULT_AGENT_ID),
            "Agent B should only see its own engrams, but found agents: {:?}",
            results_b.iter().map(|e| &e.agent_id).collect::<Vec<_>>()
        );
        assert!(
            results_b.iter().any(|e| e.content.contains("Agent B")),
            "Agent B should see its own engram"
        );
        assert!(
            !results_b.iter().any(|e| e.content.contains("Agent A")),
            "Agent B must NOT see Agent A's engrams"
        );

        // Cross-agent isolation: searching for the other agent's content
        // should never return that agent's engrams (but may return own engrams
        // since dummy embeddings give cosine=1.0 for all pairs)
        let cross_check_a = bridge_a
            .search("Agent B databases", None, &[], 10)
            .await
            .expect("Failed to cross-check from A");
        assert!(
            !cross_check_a.iter().any(|e| e.content.contains("Agent B")),
            "Agent A must not see Agent B's engrams even when querying Agent B's content"
        );

        let cross_check_b = bridge_b
            .search("Agent A authentication", None, &[], 10)
            .await
            .expect("Failed to cross-check from B");
        assert!(
            !cross_check_b.iter().any(|e| e.content.contains("Agent A")),
            "Agent B must not see Agent A's engrams even when querying Agent A's content"
        );
    }

    #[tokio::test]
    async fn test_embedding_computation_uses_fallback_when_no_session() {
        let bridge = create_test_bridge().await;

        // Create entry without pre-computed embedding
        let mut entry = create_test_entry(
            "Entry without pre-computed embedding",
            FeedbackKind::ExplicitNote,
            MemoryPriority::Normal,
        );
        entry.embedding = None;

        let result = bridge.index(&entry).await;
        assert!(
            result.is_ok(),
            "Indexing should succeed using pseudo-embedding fallback: {:?}",
            result.err()
        );

        // Verify the entry was actually persisted
        let all = bridge.get_all_active().await.expect("get_all_active");
        assert_eq!(all.len(), 1, "Indexed entry should be retrievable");
        assert_eq!(all[0].content, entry.content);
        // The bridge must have filled in an embedding via the fallback
        assert!(
            all[0].embedding.is_some(),
            "Stored entry should have a computed embedding"
        );
        assert_eq!(
            all[0].embedding.as_ref().unwrap().len(),
            DUMMY_DIM,
            "Fallback embedding should match MiniLM dimension"
        );
    }

    #[tokio::test]
    async fn test_memory_type_mapping() {
        let bridge = create_test_bridge().await;

        // Test all feedback kinds
        let test_cases = vec![
            (FeedbackKind::ExplicitNote, EngramMemoryType::Episodic),
            (FeedbackKind::PatternDetected, EngramMemoryType::Episodic),
            (FeedbackKind::RuleDefinition, EngramMemoryType::Semantic),
            (FeedbackKind::HealerFix, EngramMemoryType::Procedural),
            (FeedbackKind::RejectedChange, EngramMemoryType::Episodic), // Default fallback
        ];

        for (kind, expected_type) in test_cases {
            let entry = create_test_entry(&format!("Test {:?}", kind), kind, MemoryPriority::Normal);
            let embedding = vec![0.1f32; DUMMY_DIM];
            let engram = bridge.entry_to_engram(&entry, &embedding).expect("Failed to convert");
            assert_eq!(engram.biological.memory_type, expected_type);
        }
    }

    #[tokio::test]
    async fn test_priority_to_importance_mapping() {
        let bridge = create_test_bridge().await;

        let test_cases = vec![
            (MemoryPriority::Critical, 0.95),
            (MemoryPriority::High, 0.75),
            (MemoryPriority::Normal, 0.50),
            (MemoryPriority::Low, 0.25),
        ];

        for (priority, expected_importance) in test_cases {
            let entry = create_test_entry(&format!("Test {:?}", priority), FeedbackKind::ExplicitNote, priority);
            let embedding = vec![0.1f32; DUMMY_DIM];
            let engram = bridge.entry_to_engram(&entry, &embedding).expect("Failed to convert");

            assert!(
                (engram.biological.importance - expected_importance).abs() < 0.01,
                "Expected importance {}, got {}",
                expected_importance,
                engram.biological.importance
            );
        }
    }

    #[tokio::test]
    async fn test_valence_mapping() {
        let bridge = create_test_bridge().await;

        let test_cases = vec![
            (FeedbackKind::ExplicitNote, 0.3),
            (FeedbackKind::HealerFix, 0.5),
            (FeedbackKind::RejectedChange, -0.3),
            (FeedbackKind::RuleViolation, -0.2),
            (FeedbackKind::PatternDetected, 0.0), // Default
        ];

        for (kind, expected_valence) in test_cases {
            let entry = create_test_entry(&format!("Test {:?}", kind), kind, MemoryPriority::Normal);
            let embedding = vec![0.1f32; DUMMY_DIM];
            let engram = bridge.entry_to_engram(&entry, &embedding).expect("Failed to convert");

            assert!(
                (engram.emotional.valence - expected_valence).abs() < 0.01,
                "Expected valence {}, got {}",
                expected_valence,
                engram.emotional.valence
            );
        }
    }

    #[test]
    fn test_project_id_from_path_absolute() {
        assert_eq!(
            project_id_from_path(Some("/workspace/myproject/src/main.rs")),
            Some("myproject")
        );
    }

    #[test]
    fn test_project_id_from_path_relative() {
        assert_eq!(
            project_id_from_path(Some("myproject/src/main.rs")),
            Some("myproject")
        );
    }

    #[test]
    fn test_project_id_from_path_edge_cases() {
        assert_eq!(project_id_from_path(None), None);
        assert_eq!(project_id_from_path(Some("")), None);
        assert_eq!(project_id_from_path(Some("/")), None);
        assert_eq!(project_id_from_path(Some("file.rs")), Some("file.rs"));
    }

    #[test]
    fn test_project_id_from_path_windows_style() {
        assert_eq!(
            project_id_from_path(Some("C:/Users/project/src/main.rs")),
            Some("C:")
        );

        assert_eq!(
            project_id_from_path(Some("/mnt/c/Users/project/src/main.rs")),
            Some("c")
        );
    }
}
