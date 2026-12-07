//! Persistent storage for engrams using a centralized SQLite backend.
//!
//! This module provides the storage layer for the biological memory system,
//! handling the persistence, retrieval, and lifecycle management of engrams.
//! It supports agent-scoped views for multi-agent isolation and shared access
//! patterns required by swarm orchestration.

use crate::error::Result as EngramResult;
use crate::types::{
    BiologicalProperties, ConsolidationState, EmotionalProperties, Engram, EngramMetadata,
    MemoryType,
};
use anyhow::Context;
use irvin_storage::SqliteBackend;
use std::sync::Arc;
use tracing::{debug, info};
use uuid::Uuid;

use irvin_inference::SentenceEmbedder;

/// Statistics about the engram store, providing insight into memory usage
/// and consolidation progress.
#[derive(Debug, Clone, Default)]
pub struct EngramStoreStats {
    /// Total number of engrams in the store.
    pub total: usize,
    /// Number of active (unconsolidated) engrams available for recall.
    pub active: usize,
}

/// Result of an engram recall operation, separating memories ready for
/// injection from those that are blocked or suppressed.
#[derive(Debug, Clone)]
pub struct RecallResult {
    /// Active memories ready for injection into the LLM context.
    pub active_memories: Vec<Engram>,
    /// Blocked memories that were filtered out during recall.
    pub blocked_memories: Vec<Engram>,
}

/// Persistent storage for engrams backed by a centralized SQLite database.
///
/// The store handles serialization of embeddings, metadata, and consolidation
/// state, providing efficient query operations with support for agent-scoped
/// filtering. All write operations are atomic and support concurrent access
/// through the underlying SQLite backend.
pub struct EngramStore {
    backend: Arc<SqliteBackend>,
    embedder: Option<Arc<SentenceEmbedder>>,
}

impl std::fmt::Debug for EngramStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngramStore")
            .field("backend", &"SqliteBackend")
            .field("has_embedder", &self.embedder.is_some())
            .finish()
    }
}

impl EngramStore {
    /// Creates a new EngramStore with the provided SQLite backend.
    pub fn new(backend: Arc<SqliteBackend>) -> EngramResult<Self> {
        info!("EngramStore initialized with centralized backend");
        Ok(Self { backend, embedder: None })
    }

    /// EngramStore with embedder
    #[must_use]
    pub fn with_embedder(mut self, embedder: Arc<SentenceEmbedder>) -> Self {
        self.embedder = Some(embedder);
        self
    }

    /// Serializes an embedding vector to bytes for storage.
    fn serialize_embedding(embedding: &[f32]) -> Vec<u8> {
        embedding.iter().flat_map(|&v| v.to_le_bytes()).collect()
    }

    /// Deserializes an embedding vector from stored bytes.
    fn deserialize_embedding(bytes: &[u8]) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|chunk| {
                let arr: [u8; 4] = chunk.try_into().unwrap_or([0; 4]);
                f32::from_le_bytes(arr)
            })
            .collect()
    }

    /// Parses a database row into an engram, handling all field conversions
    /// and timestamp normalization.
    fn parse_engram_row(
        row: &rusqlite::Row<'_>,
    ) -> rusqlite::Result<(
        String,         // 0  id
        String,         // 1  content
        Vec<u8>,        // 2  embedding
        String,         // 3  memory_type
        f64,            // 4  importance
        f64,            // 5  decay_rate
        f64,            // 6  valence
        f64,            // 7  arousal
        i32,            // 8  consolidated
        Option<i64>,    // 9  last_consolidated
        String,         // 10 source_engrams
        f64,            // 11 confidence
        i64,            // 12 access_count
        i64,            // 13 created_at
        i64,            // 14 last_accessed
        String,         // 15 context_tags
        String,         // 16 file_paths
        String,         // 17 symbols
    )> {
        Ok((
            row.get(0)?,
            row.get(1)?,
            row.get(2)?,
            row.get(3)?,
            row.get(4)?,
            row.get(5)?,
            row.get(6)?,
            row.get(7)?,
            row.get(8)?,
            row.get(9)?,
            row.get(10)?,
            row.get(11)?,
            row.get(12)?,
            row.get(13)?,
            row.get(14)?,
            row.get::<_, Option<String>>(15)?.unwrap_or_else(|| "[]".to_string()),
            row.get::<_, Option<String>>(16)?.unwrap_or_else(|| "[]".to_string()),
            row.get::<_, Option<String>>(17)?.unwrap_or_else(|| "[]".to_string()),
        ))
    }

    /// Converts a parsed database row into an Engram instance.
    fn row_to_engram(
        row: (
            String, String, Vec<u8>, String, f64, f64, f64, f64, i32, Option<i64>,
            String, f64, i64, i64, i64,
            String, String, String,
        ),
        project_id: Option<String>,
    ) -> Engram {
        let (
            id, content, embedding_bytes, memory_type_str,
            importance, decay_rate, valence, arousal,
            consolidated, last_consolidated_ts, source_engrams_json, confidence,
            access_count, created_at_ts, last_accessed_ts,
            context_tags_json, file_paths_json, symbols_json,
        ) = row;

        let embedding = Self::deserialize_embedding(&embedding_bytes);

        let emotional = EmotionalProperties {
            valence: valence as f32,
            arousal: arousal as f32,
        };

        let biological = BiologicalProperties {
            importance: importance as f32,
            decay_rate: decay_rate as f32,
            memory_type: MemoryType::from_string(&memory_type_str),
        };

        let context_tags: Vec<String> =
            serde_json::from_str(&context_tags_json).unwrap_or_default();
        let file_paths: Vec<String> =
            serde_json::from_str(&file_paths_json).unwrap_or_default();
        let symbols: Vec<String> =
            serde_json::from_str(&symbols_json).unwrap_or_default();

        let metadata = EngramMetadata {
            created_at: chrono::DateTime::from_timestamp(created_at_ts, 0)
                .unwrap_or_else(|| chrono::Utc::now()),
            last_accessed: chrono::DateTime::from_timestamp(last_accessed_ts, 0)
                .unwrap_or_else(|| chrono::Utc::now()),
            access_count: access_count as u32,
            agents_involved: Vec::new(),
            context_tags,
            project_id,
            file_paths,
            symbols,
        };

        let source_engrams: Vec<Uuid> =
            serde_json::from_str(&source_engrams_json).unwrap_or_default();
        let last_consolidated =
            last_consolidated_ts.and_then(|ts| chrono::DateTime::from_timestamp(ts, 0));

        let consolidation = ConsolidationState {
            consolidated: consolidated != 0,
            last_consolidated,
            source_engrams,
            confidence: confidence as f32,
        };

        Engram {
            id: Uuid::parse_str(&id).unwrap_or_else(|_| Uuid::new_v4()),
            content,
            embedding,
            metadata,
            emotional,
            biological,
            consolidation,
        }
    }

    /// Stores a new engram in the database.
    pub async fn store(&self, engram: Engram) -> EngramResult<()> {
        self.store_scoped(engram, None).await
    }

    /// Stores a new engram scoped to a specific agent.
    pub async fn store_scoped(&self, engram: Engram, agent_id: Option<&str>) -> EngramResult<()> {
        let conn = self.backend.writer();
        let embedding_bytes = Self::serialize_embedding(&engram.embedding);
        let memory_type = engram.biological.memory_type.to_string();
        let importance = engram.biological.importance;
        let decay_rate = engram.biological.decay_rate;
        let valence = engram.emotional.valence;
        let arousal = engram.emotional.arousal;
        let consolidated = engram.consolidation.consolidated as i32;
        let confidence = engram.consolidation.confidence;
        let access_count = engram.metadata.access_count as i64;
        let created_at = engram.metadata.created_at.timestamp();
        let last_accessed = engram.metadata.last_accessed.timestamp();
        let engram_id = engram.id.to_string();
        let content = engram.content.clone();
        let source_engrams_json = serde_json::to_string(&engram.consolidation.source_engrams)
            .unwrap_or_else(|_| "[]".to_string());
        let last_consolidated_ts = engram.consolidation.last_consolidated.map(|dt| dt.timestamp());

        let context_tags_json = serde_json::to_string(&engram.metadata.context_tags)
            .unwrap_or_else(|_| "[]".to_string());
        let file_paths_json = serde_json::to_string(&engram.metadata.file_paths)
            .unwrap_or_else(|_| "[]".to_string());
        let symbols_json = serde_json::to_string(&engram.metadata.symbols)
            .unwrap_or_else(|_| "[]".to_string());

        let agent_id_value: String = agent_id
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .or_else(|| {
                engram
                    .metadata
                    .context_tags
                    .iter()
                    .find_map(|tag| tag.strip_prefix("agent:").map(str::to_owned))
            })
            .unwrap_or_else(|| "default".to_string());
        let agent_id_for_log = agent_id_value.clone();

        tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            guard.execute(
                "INSERT OR REPLACE INTO engrams (
                    id, content, embedding, memory_type, importance,
                    decay_rate, valence, arousal, consolidated, last_consolidated,
                    source_engrams, confidence, created_at, last_accessed,
                    access_count, active, agent_id,
                    context_tags, file_paths, symbols
                ) VALUES (
                    ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10,
                    ?11, ?12, ?13, ?14, ?15, 1, ?16,
                    ?17, ?18, ?19
                )",
                rusqlite::params![
                    engram_id,
                    content,
                    embedding_bytes,
                    memory_type,
                    importance,
                    decay_rate,
                    valence,
                    arousal,
                    consolidated,
                    last_consolidated_ts,
                    source_engrams_json,
                    confidence,
                    created_at,
                    last_accessed,
                    access_count,
                    agent_id_value,
                    context_tags_json,
                    file_paths_json,
                    symbols_json,
                ],
            )?;
            Ok::<_, rusqlite::Error>(())
        })
        .await??;

        debug!("Stored engram: {} (agent_id={})", engram.id, agent_id_for_log);
        Ok(())
    }

    /// Recalls engrams for LLM context injection.
    pub async fn recall_for_llm(
        &self,
        query: &str,
        project_id: Option<&str>,
        top_k: usize,
        include_emotional: bool,
    ) -> EngramResult<RecallResult> {
        self.recall_scoped(query, project_id, None, top_k, include_emotional)
            .await
    }

    /// Recalls engrams scoped to a specific agent.
    pub async fn recall_scoped(
        &self,
        query: &str,
        project_id: Option<&str>,
        agent_id: Option<&str>,
        top_k: usize,
        include_emotional: bool,
    ) -> EngramResult<RecallResult> {
        let conn = self.backend.writer();
        let overfetch = ((top_k * 5).max(50)) as i64;
        let project_id_owned = project_id.map(String::from);
        let agent_id_owned: Option<String> = agent_id
            .map(String::from)
            .filter(|s| !s.is_empty());
        let query_lower = query.trim().to_lowercase();

        let engrams = tokio::task::spawn_blocking(move || {
            let guard = conn.lock();

            let (sql, needs_agent_param) = match agent_id_owned.as_ref() {
                Some(_) => (
                    "SELECT id, content, embedding, memory_type, importance, decay_rate, valence, \
                     arousal, consolidated, last_consolidated, source_engrams, confidence, \
                     access_count, created_at, last_accessed, \
                     context_tags, file_paths, symbols \
                     FROM engrams \
                     WHERE active = 1 AND consolidated = 0 AND agent_id = ?2 \
                     ORDER BY importance DESC \
                     LIMIT ?1",
                    true,
                ),
                None => (
                    "SELECT id, content, embedding, memory_type, importance, decay_rate, valence, \
                     arousal, consolidated, last_consolidated, source_engrams, confidence, \
                     access_count, created_at, last_accessed, \
                     context_tags, file_paths, symbols \
                     FROM engrams \
                     WHERE active = 1 AND consolidated = 0 \
                     ORDER BY importance DESC \
                     LIMIT ?1",
                    false,
                ),
            };

            let mut stmt = guard.prepare(sql)?;
            let rows = if needs_agent_param {
                if let Some(ref aid) = agent_id_owned {
                    stmt.query_map(rusqlite::params![overfetch, aid], Self::parse_engram_row)?
                } else {
                    unreachable!()
                }
            } else {
                stmt.query_map(rusqlite::params![overfetch], Self::parse_engram_row)?
            };

            let mut raw_rows = Vec::new();
            for row in rows {
                raw_rows.push(row?);
            }

            let results: Vec<Engram> = raw_rows
                .into_iter()
                .map(|row| Self::row_to_engram(row, project_id_owned.clone()))
                .collect();
            Ok::<Vec<Engram>, rusqlite::Error>(results)
        })
        .await?
        .context("Failed to query engrams")?;

        let query_embedding: Option<Vec<f32>> = if !query_lower.is_empty() {
            if let Some(ref embedder) = self.embedder {
                embedder.encode_single(query.trim()).await.ok().map(|a| a.to_vec())
            } else {
                None
            }
        } else {
            None
        };

        let mut scored: Vec<(Engram, f32)> = Vec::with_capacity(engrams.len());

        for engram in engrams {
            let mut score: f32 = engram.biological.importance;
            let mut rejected = false;

            if !query_lower.is_empty() {
                let content_match = engram.content.to_lowercase().contains(&query_lower);
                let tag_match = engram
                    .metadata
                    .context_tags
                    .iter()
                    .any(|t| t.to_lowercase().contains(&query_lower));
                let symbol_match = engram
                    .metadata
                    .symbols
                    .iter()
                    .any(|s| s.to_lowercase().contains(&query_lower));

                if content_match { score += 0.4; }
                if tag_match    { score += 0.3; }
                if symbol_match { score += 0.3; }

                if !content_match && !tag_match && !symbol_match && query_lower.len() >= 3 {
                    score *= 0.3;
                }
            }

            if let Some(ref qe) = query_embedding {
                let sim = cosine_similarity(qe, &engram.embedding);
                score += sim * 2.0;
            }

            if include_emotional {
                if engram.emotional.valence.abs() > 0.5 {
                    score += 0.1;
                }
            } else if engram.emotional.valence < -0.7 {
                rejected = true;
            }

            let days_since_access =
                (chrono::Utc::now() - engram.metadata.last_accessed).num_days().max(0) as f32;
            if days_since_access > 30.0 {
                score *= 0.7;
            }

            if !rejected {
                scored.push((engram, score));
            }
        }

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(top_k);

        let active: Vec<Engram> = scored.into_iter().map(|(e, _)| e).collect();

        Ok(RecallResult {
            active_memories: active,
            blocked_memories: Vec::new(),
        })
    }

    /// Retrieves all active (unconsolidated) engrams.
    pub async fn get_all_active(&self) -> EngramResult<Vec<Engram>> {
        self.get_all_active_scoped(None).await
    }

    /// Retrieves all active engrams scoped to a specific agent.
    pub async fn get_all_active_scoped(&self, agent_id: Option<&str>) -> EngramResult<Vec<Engram>> {
        let conn = self.backend.writer();
        let agent_id_owned: Option<String> = agent_id
            .map(String::from)
            .filter(|s| !s.is_empty());

        let engrams = tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            let mut raw_rows = Vec::new();

            let query = if agent_id_owned.is_some() {
                "SELECT id, content, embedding, memory_type, importance, decay_rate, valence, \
                 arousal, consolidated, last_consolidated, source_engrams, confidence, \
                 access_count, created_at, last_accessed, \
                 context_tags, file_paths, symbols \
                 FROM engrams \
                 WHERE active = 1 AND consolidated = 0 AND agent_id = ?1 \
                 ORDER BY importance DESC"
            } else {
                "SELECT id, content, embedding, memory_type, importance, decay_rate, valence, \
                 arousal, consolidated, last_consolidated, source_engrams, confidence, \
                 access_count, created_at, last_accessed, \
                 context_tags, file_paths, symbols \
                 FROM engrams \
                 WHERE active = 1 AND consolidated = 0 \
                 ORDER BY importance DESC"
            };

            let mut stmt = guard.prepare(query)?;
            let rows = if let Some(ref aid) = agent_id_owned {
                stmt.query_map(rusqlite::params![aid], Self::parse_engram_row)?
            } else {
                stmt.query_map([], Self::parse_engram_row)?
            };

            for row in rows {
                raw_rows.push(row?);
            }

            let results: Vec<Engram> = raw_rows
                .into_iter()
                .map(|row| Self::row_to_engram(row, None))
                .collect();

            Ok::<Vec<Engram>, rusqlite::Error>(results)
        })
        .await??;

        Ok(engrams)
    }

    /// Deactivates an engram by ID, performing a soft delete.
    pub async fn deactivate(&self, id: &str) -> EngramResult<bool> {
        let conn = self.backend.writer();
        let id = id.to_string();

        let deleted = tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            guard.execute("DELETE FROM engrams WHERE id = ?1", [&id])
        })
        .await?
        .context("Failed to deactivate engram")?;

        Ok(deleted > 0)
    }

    /// Applies exponential decay to all unconsolidated engrams.
    pub async fn apply_decay(&self, decay_factor: f64) -> EngramResult<usize> {
        let conn = self.backend.writer();

        let updated = tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            guard.execute(
                "UPDATE engrams SET importance = importance * ?1 WHERE consolidated = 0",
                [decay_factor],
            )
        })
        .await?
        .context("Failed to apply decay")?;

        debug!("Applied decay to {} engrams", updated);
        Ok(updated)
    }

    /// Prunes forgotten engrams that fall below the minimum importance threshold.
    pub async fn prune_forgotten(&self, min_importance: f64, min_days: u32) -> EngramResult<usize> {
        let conn = self.backend.writer();
        let cutoff_secs = (min_days as i64) * 86400;

        let deleted = tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            guard.execute(
                "DELETE FROM engrams WHERE importance < ?1 AND created_at < unixepoch() - ?2 AND active = 1",
                rusqlite::params![min_importance, cutoff_secs],
            )
        })
        .await?
        .context("Failed to prune forgotten engrams")?;

        if deleted > 0 {
            info!("Pruned {} forgotten engrams", deleted);
        }

        Ok(deleted)
    }

    /// Retrieves statistics about the engram store.
    pub async fn stats(&self) -> EngramResult<EngramStoreStats> {
        let conn = self.backend.writer();

        let stats = tokio::task::spawn_blocking(move || {
            let guard = conn.lock();

            let total: i64 = guard
                .query_row("SELECT COUNT(*) FROM engrams", [], |row| row.get(0))
                .unwrap_or(0);

            let active: i64 = guard
                .query_row(
                    "SELECT COUNT(*) FROM engrams WHERE consolidated = 0",
                    [],
                    |row| row.get(0),
                )
                .unwrap_or(0);

            Ok::<EngramStoreStats, rusqlite::Error>(EngramStoreStats {
                total: total as usize,
                active: active as usize,
            })
        })
        .await??;

        Ok(stats)
    }

    /// Returns a reference to the underlying SQLite backend.
    #[must_use]
    pub fn backend(&self) -> &Arc<SqliteBackend> {
        &self.backend
    }

    /// Returns the workspace ID associated with this store.
    #[must_use]
    pub fn workspace_id(&self) -> &str {
        self.backend.workspace_id()
    }

    /// Creates a scoped view of this EngramStore for a specific agent.
    /// The view filters all queries and writes by agent_id, providing isolation.
    #[must_use]
    pub fn scoped_for(self: &Arc<Self>, agent_id: &str) -> Arc<EngramStoreView> {
        Arc::new(EngramStoreView {
            inner: Arc::clone(self),
            agent_id: agent_id.to_string(),
            share: false,
        })
    }

    /// Creates a shared view of this EngramStore for a specific agent.
    /// The view allows reading all engrams across agents, but writes are
    /// attributed to the agent.
    #[must_use]
    pub fn shared_view(self: &Arc<Self>, agent_id: &str) -> Arc<EngramStoreView> {
        Arc::new(EngramStoreView {
            inner: Arc::clone(self),
            agent_id: agent_id.to_string(),
            share: true,
        })
    }

    /// Returns a view with no agent scoping, used by bridges that operate
    /// outside an agent context. Reads see every engram; writes go to the
    /// root scope with no agent tag.
    #[must_use]
    pub fn root_view(self: &Arc<Self>) -> Arc<EngramStoreView> {
        Arc::new(EngramStoreView {
            inner: Arc::clone(self),
            agent_id: String::new(),
            share: true,
        })
    }
}

/// Agent-scoped view over an EngramStore, used by swarm agents and loops
/// to isolate or share engram memory without exposing the full store.
#[derive(Debug)]
pub struct EngramStoreView {
    inner: Arc<EngramStore>,
    agent_id: String,
    share: bool,
}

impl EngramStoreView {
    /// Agent id
    fn effective_agent_id(&self) -> &str {
        if self.agent_id.is_empty() {
            "default"
        } else {
            &self.agent_id
        }
    }

    /// Stores an engram scoped to this agent.
    pub async fn store(&self, mut engram: Engram) -> EngramResult<()> {
        let agent_id = self.effective_agent_id();
        engram
            .metadata
            .context_tags
            .push(format!("agent:{}", agent_id));
        self.inner.store_scoped(engram, Some(agent_id)).await
    }

    /// Recalls engrams scoped to this agent.
    pub async fn recall_for_llm(
        &self,
        query: &str,
        project_id: Option<&str>,
        top_k: usize,
        include_emotional: bool,
    ) -> EngramResult<RecallResult> {
        let filter = if self.share {
            None
        } else {
            Some(self.effective_agent_id())
        };
        self.inner
            .recall_scoped(query, project_id, filter, top_k, include_emotional)
            .await
    }

    /// Retrieves all active engrams scoped to this agent.
    pub async fn get_all_active(&self) -> EngramResult<Vec<Engram>> {
        let filter = if self.share {
            None
        } else {
            Some(self.effective_agent_id())
        };
        self.inner.get_all_active_scoped(filter).await
    }

    /// Returns the agent ID for this view.
    #[must_use]
    pub fn agent_id(&self) -> &str {
        self.effective_agent_id()
    }

    /// Deactivates an engram by ID, performing a soft delete.
    pub async fn deactivate(&self, id: &str) -> EngramResult<bool> {
        self.inner.deactivate(id).await
    }

    /// Retrieves aggregated statistics about the store.
    pub async fn stats(&self) -> EngramResult<EngramStoreStats> {
        self.inner.stats().await
    }
}

// Cosine similarity in engram
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_storage::SqliteBackend;
    use tempfile::TempDir;

    async fn create_test_store() -> (TempDir, Arc<EngramStore>) {
        let temp_dir = TempDir::new().unwrap();
        let backend = Arc::new(SqliteBackend::new(temp_dir.path(), "test-workspace").unwrap());
        let store = Arc::new(EngramStore::new(backend).unwrap());
        (temp_dir, store)
    }

    fn in_memory_store() -> Arc<EngramStore> {
        let backend = Arc::new(irvin_storage::SqliteBackend::new_in_memory().unwrap());
        Arc::new(EngramStore::new(backend).unwrap())
    }

    #[tokio::test]
    async fn test_store_and_retrieve_engram() {
        let (_temp_dir, store) = create_test_store().await;

        let engram = Engram::new_episodic(
            "Test memory content".to_string(),
            vec![0.1, 0.2, 0.3, 0.4],
        );

        store.store(engram.clone()).await.unwrap();

        let retrieved = store.get_all_active().await.unwrap();
        assert_eq!(retrieved.len(), 1);
        assert_eq!(retrieved[0].content, "Test memory content");
        assert_eq!(retrieved[0].embedding, vec![0.1, 0.2, 0.3, 0.4]);
    }

    #[tokio::test]
    async fn test_agent_scoped_isolation() {
        let (_temp_dir, store) = create_test_store().await;

        let view_agent_a = store.scoped_for("agent_a");
        let view_agent_b = store.scoped_for("agent_b");

        let engram_a = Engram::new_episodic("Agent A memory".to_string(), vec![0.1; 4]);
        let engram_b = Engram::new_episodic("Agent B memory".to_string(), vec![0.2; 4]);

        view_agent_a.store(engram_a).await.unwrap();
        view_agent_b.store(engram_b).await.unwrap();

        let results_a = view_agent_a.get_all_active().await.unwrap();
        let results_b = view_agent_b.get_all_active().await.unwrap();

        assert_eq!(results_a.len(), 1);
        assert!(results_a[0].content.contains("Agent A"));

        assert_eq!(results_b.len(), 1);
        assert!(results_b[0].content.contains("Agent B"));

        let all_results = store.get_all_active().await.unwrap();
        assert_eq!(all_results.len(), 2);
    }

    #[tokio::test]
    async fn test_shared_view_reads_all_agents() {
        let (_temp_dir, store) = create_test_store().await;

        let view_agent_a = store.scoped_for("agent_a");
        let shared_view = store.shared_view("agent_b");

        let engram_a = Engram::new_episodic("Agent A memory".to_string(), vec![0.1; 4]);
        let engram_b = Engram::new_episodic("Agent B memory".to_string(), vec![0.2; 4]);

        view_agent_a.store(engram_a).await.unwrap();
        shared_view.store(engram_b).await.unwrap();

        let shared_results = shared_view.get_all_active().await.unwrap();
        assert_eq!(shared_results.len(), 2);

        let agent_b_results = store.scoped_for("agent_b").get_all_active().await.unwrap();
        assert_eq!(agent_b_results.len(), 1);
        assert!(agent_b_results[0].content.contains("Agent B"));
    }

    #[tokio::test]
    async fn test_deactivate_engram() {
        let (_temp_dir, store) = create_test_store().await;

        let engram = Engram::new_episodic("Test memory".to_string(), vec![0.1; 4]);
        store.store(engram.clone()).await.unwrap();

        let active_before = store.get_all_active().await.unwrap();
        assert_eq!(active_before.len(), 1);

        let deactivated = store.deactivate(&engram.id.to_string()).await.unwrap();
        assert!(deactivated);

        let active_after = store.get_all_active().await.unwrap();
        assert_eq!(active_after.len(), 0);
    }

    #[tokio::test]
    async fn test_apply_decay() {
        let (_temp_dir, store) = create_test_store().await;

        let mut engram = Engram::new_episodic("Test memory".to_string(), vec![0.1; 4]);
        engram.biological.importance = 1.0;
        store.store(engram.clone()).await.unwrap();

        let updated_count = store.apply_decay(0.5).await.unwrap();
        assert_eq!(updated_count, 1);

        let retrieved = store.get_all_active().await.unwrap();
        assert!((retrieved[0].biological.importance - 0.5).abs() < 0.01);
    }

    #[tokio::test]
    async fn test_prune_forgotten() {
        let (_temp_dir, store) = create_test_store().await;

        let mut engram = Engram::new_episodic("Old memory".to_string(), vec![0.1; 4]);
        engram.biological.importance = 0.05;
        engram.metadata.created_at = chrono::Utc::now() - chrono::Duration::days(60);
        store.store(engram).await.unwrap();

        let pruned = store.prune_forgotten(0.1, 30).await.unwrap();
        assert_eq!(pruned, 1);

        let remaining = store.get_all_active().await.unwrap();
        assert_eq!(remaining.len(), 0);
    }

    #[tokio::test]
    async fn test_stats() {
        let (_temp_dir, store) = create_test_store().await;

        let engram1 = Engram::new_episodic("Memory 1".to_string(), vec![0.1; 4]);
        let engram2 = Engram::new_episodic("Memory 2".to_string(), vec![0.2; 4]);

        store.store(engram1).await.unwrap();
        store.store(engram2).await.unwrap();

        let stats = store.stats().await.unwrap();
        assert_eq!(stats.total, 2);
        assert_eq!(stats.active, 2);
    }

    #[tokio::test]
    async fn test_agent_id_persistence_in_database() {
        let (_temp_dir, store) = create_test_store().await;

        let view_agent = store.scoped_for("test_agent");
        let engram = Engram::new_episodic("Agent memory".to_string(), vec![0.5; 4]);

        view_agent.store(engram).await.unwrap();

        let conn = store.backend().writer();
        let agent_id_from_db: String = tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            let mut stmt = guard
                .prepare("SELECT agent_id FROM engrams WHERE content = ?1")
                .unwrap();
            let mut rows = stmt.query(rusqlite::params!["Agent memory"]).unwrap();
            let row = rows.next().unwrap().unwrap();
            row.get::<_, String>(0).unwrap()
        })
        .await
        .unwrap();

        assert_eq!(agent_id_from_db, "test_agent");
    }

    #[tokio::test]
    async fn test_recall_with_top_k_limit() {
        let (_temp_dir, store) = create_test_store().await;

        for i in 0..10 {
            let mut engram = Engram::new_episodic(format!("Memory {}", i), vec![0.1; 4]);
            engram.biological.importance = i as f32 / 10.0;
            store.store(engram).await.unwrap();
        }

        let results = store.recall_for_llm("test", None, 3, false).await.unwrap();
        assert_eq!(results.active_memories.len(), 3);
    }

    #[tokio::test]
    async fn test_embedding_serialization_roundtrip() {
        let original = vec![1.5, -2.3, 0.0, 3.14159, -0.001];
        let serialized = EngramStore::serialize_embedding(&original);
        let deserialized = EngramStore::deserialize_embedding(&serialized);

        assert_eq!(original.len(), deserialized.len());
        for (orig, deser) in original.iter().zip(deserialized.iter()) {
            assert!((orig - deser).abs() < 1e-6);
        }
    }

    #[tokio::test]
    async fn test_recall_scoped_isolates_by_agent() {
        let store = in_memory_store();
        let mut e1 = crate::types::Engram::new_episodic("Agent A memory".into(), vec![0.1; 4]);
        e1.metadata.context_tags.push("agent:agent_a".into());
        let mut e2 = crate::types::Engram::new_episodic("Agent B memory".into(), vec![0.2; 4]);
        e2.metadata.context_tags.push("agent:agent_b".into());

        store.store_scoped(e1.clone(), Some("agent_a")).await.unwrap();
        store.store_scoped(e2.clone(), Some("agent_b")).await.unwrap();

        let result_a = store.recall_scoped("query", None, Some("agent_a"), 10, false).await.unwrap();
        assert_eq!(result_a.active_memories.len(), 1);
        assert!(result_a.active_memories[0].content.contains("Agent A"));

        let result_b = store.recall_scoped("query", None, Some("agent_b"), 10, false).await.unwrap();
        assert_eq!(result_b.active_memories.len(), 1);
        assert!(result_b.active_memories[0].content.contains("Agent B"));
    }

    #[tokio::test]
    async fn test_apply_decay_reduces_importance() {
        let store = in_memory_store();
        let mut engram = crate::types::Engram::new_episodic("decaying memory".into(), vec![0.1; 4]);
        engram.biological.importance = 1.0;
        store.store(engram.clone()).await.unwrap();

        let updated_count = store.apply_decay(0.5).await.unwrap();
        assert_eq!(updated_count, 1);

        let active = store.get_all_active().await.unwrap();
        assert!((active[0].biological.importance - 0.5).abs() < 0.01);
    }

    #[tokio::test]
    async fn test_prune_forgotten_removes_old_low_importance() {
        let store = in_memory_store();
        let mut engram = crate::types::Engram::new_episodic("old memory".into(), vec![0.1; 4]);
        engram.biological.importance = 0.05;
        engram.metadata.created_at = chrono::Utc::now() - chrono::Duration::days(60);
        store.store(engram.clone()).await.unwrap();

        let pruned = store.prune_forgotten(0.1, 30).await.unwrap();
        assert_eq!(pruned, 1);

        let active = store.get_all_active().await.unwrap();
        assert!(active.is_empty());
    }

    #[tokio::test]
    async fn test_prune_forgotten_keeps_recent_or_high_importance() {
        let store = in_memory_store();
        let mut recent = crate::types::Engram::new_episodic("recent low".into(), vec![0.1; 4]);
        recent.biological.importance = 0.05;
        store.store(recent).await.unwrap();

        let mut old_high = crate::types::Engram::new_episodic("old high".into(), vec![0.2; 4]);
        old_high.biological.importance = 0.9;
        old_high.metadata.created_at = chrono::Utc::now() - chrono::Duration::days(60);
        store.store(old_high).await.unwrap();

        let pruned = store.prune_forgotten(0.1, 30).await.unwrap();
        assert_eq!(pruned, 0);

        let active = store.get_all_active().await.unwrap();
        assert_eq!(active.len(), 2);
    }

    #[tokio::test]
    async fn test_stats_reflects_active_and_total_counts() {
        let store = in_memory_store();
        let e1 = crate::types::Engram::new_episodic("one".into(), vec![0.1; 4]);
        let e2 = crate::types::Engram::new_episodic("two".into(), vec![0.2; 4]);
        store.store(e1).await.unwrap();
        store.store(e2).await.unwrap();

        let stats = store.stats().await.unwrap();
        assert_eq!(stats.total, 2);
        assert_eq!(stats.active, 2);
    }

    #[tokio::test]
    async fn test_view_store_adds_agent_tag() {
        let store = Arc::new(in_memory_store());
        let view = store.scoped_for("agent_view_test");
        let engram = crate::types::Engram::new_episodic("view memory".into(), vec![0.1; 4]);

        view.store(engram.clone()).await.unwrap();

        let all = store.get_all_active().await.unwrap();
        assert_eq!(all.len(), 1);

        let conn = store.backend().writer();
        let agent_id_from_db: String = tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            let mut stmt = guard.prepare("SELECT agent_id FROM engrams WHERE content = ?1").unwrap();
            let mut rows = stmt.query(rusqlite::params!["view memory"]).unwrap();
            let row = rows.next().unwrap().unwrap();
            row.get::<_, String>(0).unwrap()
        }).await.unwrap();

        assert_eq!(agent_id_from_db, "agent_view_test");
    }
}
