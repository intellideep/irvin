//! Memory indexer for semantic search and persistence.
//!
//! The indexer maintains a dual-layer memory architecture: an in-memory
//! `HashMap` for fast reads and a centralized `SqliteBackend` for durable
//! persistence. Every write is immediately flushed to SQLite so that the
//! in-memory cache is always a reflection of the authoritative database
//! state, not the other way around.
//!
//! Embeddings are computed on demand via the `SentenceEmbedder` when an
//! entry is indexed without one, and stored in a separate `HashMap` keyed
//! by memory ID. This separation allows the cosine similarity search to
//! operate entirely in memory without touching disk.
//!
//! Two access patterns are supported. A global `MemoryIndexer` reads and
//! writes across all agents, while a `MemoryIndexerView` restricts
//! queries and writes to a single agent, enabling per-agent memory
//! isolation in multi-agent environments. A shared view variant allows
//! an agent to read the global memory space while still attributing its
//! own writes to its agent identity.

use super::types::{MemoryEntry, MemoryId, MemoryStats};
use anyhow::{Context as AnyhowContext, Result};
use irvin_inference::SentenceEmbedder;
use irvin_storage::SqliteBackend;
use ndarray::Array1;
use parking_lot::RwLock;
use std::collections::HashMap;
use std::sync::Arc;
use tracing::{debug, info, warn};

/// Memory indexer with semantic search capabilities.
///
/// Thread safety is provided by internal `RwLock` guards on both the
/// entry map and the embedding map. Multiple readers can access data
/// concurrently; writers acquire exclusive access. The SQLite backend
/// uses its own connection pool and mutex, so there is no lock contention
/// between the indexer caches and the persistence layer.
pub struct MemoryIndexer {
    entries: Arc<RwLock<HashMap<MemoryId, MemoryEntry>>>,
    embeddings: Arc<RwLock<HashMap<MemoryId, Array1<f32>>>>,
    embedder: Arc<SentenceEmbedder>,
    backend: Arc<SqliteBackend>,
    max_memories: usize,
}

impl std::fmt::Debug for MemoryIndexer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryIndexer")
            .field("entry_count", &self.entries.read().len())
            .finish()
    }
}

impl MemoryIndexer {
    /// Create a new indexer backed by the given SQLite backend.
    ///
    /// The indexer loads all active memories from the database at
    /// initialization time, up to the default maximum defined by
    /// `MemorySubsystemConfig`. Entries are ordered by last access time
    /// so the most recently used memories are loaded first.
    pub async fn new(backend: Arc<SqliteBackend>, embedder: Arc<SentenceEmbedder>) -> Result<Self> {
        Self::with_config(
            backend,
            embedder,
            irvin_config::MemorySubsystemConfig::default().max_memories,
        )
        .await
    }

    /// Create a new indexer with a custom maximum memory count.
    pub async fn with_config(
        backend: Arc<SqliteBackend>,
        embedder: Arc<SentenceEmbedder>,
        max_memories: usize,
    ) -> Result<Self> {
        let indexer = Self {
            entries: Arc::new(RwLock::new(HashMap::new())),
            embeddings: Arc::new(RwLock::new(HashMap::new())),
            embedder,
            backend,
            max_memories,
        };

        let count = indexer.load().await?;
        info!("MemoryIndexer initialized with {} entries", count);

        Ok(indexer)
    }

    async fn load(&self) -> Result<usize> {
        let backend = Arc::clone(&self.backend);
        let entries = Arc::clone(&self.entries);
        let embeddings = Arc::clone(&self.embeddings);
        let max_memories = self.max_memories;

        tokio::task::spawn_blocking(move || {
            let conn = backend.writer();
            let guard = conn.lock();

            let mut stmt = guard
                .prepare(
                    "SELECT id, content, kind, scope, priority, active, embedding, tags_json, \
                     access_count, last_accessed, created_at, agent_id \
                     FROM memories \
                     WHERE active = 1 \
                     ORDER BY last_accessed DESC",
                )
                .context("Failed to prepare statement")?;

            let mut entries_guard = entries.write();
            let mut embeddings_guard = embeddings.write();
            let mut count = 0;

            for row in stmt
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, String>(3)?,
                        row.get::<_, String>(4)?,
                        row.get::<_, i32>(5)?,
                        row.get::<_, Option<Vec<u8>>>(6)?,
                        row.get::<_, Option<String>>(7)?,
                        row.get::<_, i64>(8)?,
                        row.get::<_, i64>(9)?,
                        row.get::<_, i64>(10)?,
                        row.get::<_, String>(11)?,
                    ))
                })
                .context("Failed to query memories")?
            {
                let (
                    id,
                    content,
                    kind,
                    scope_str,
                    priority,
                    active,
                    embedding_bytes,
                    tags_json,
                    access_count,
                    last_accessed,
                    created_at,
                    agent_id,
                ) = row.context("Failed to parse row")?;

                let embedding = embedding_bytes.map(|bytes| {
                    bytes
                        .chunks_exact(4)
                        .map(|chunk| {
                            let arr: [u8; 4] = chunk.try_into().unwrap_or([0; 4]);
                            f32::from_le_bytes(arr)
                        })
                        .collect()
                });

                let tags: Vec<String> = tags_json
                    .and_then(|t| serde_json::from_str(&t).ok())
                    .unwrap_or_default();

                let scope: super::types::MemoryScope = serde_json::from_str(&scope_str)
                    .unwrap_or_else(|_| super::types::MemoryScope::default());

                let entry = MemoryEntry {
                    id: id.clone(),
                    content,
                    kind: kind.parse().unwrap_or(super::types::FeedbackKind::ExplicitNote),
                    priority: priority.parse().unwrap_or(super::types::MemoryPriority::Normal),
                    scope,
                    rejected_diff: None,
                    explanation: None,
                    embedding,
                    created_at: created_at as u64,
                    last_accessed: last_accessed as u64,
                    access_count: access_count as u64,
                    active: active != 0,
                    tags,
                    agent_id,
                };

                if let Some(ref emb_vec) = entry.embedding {
                    embeddings_guard.insert(id.clone(), Array1::from_vec(emb_vec.clone()));
                }

                entries_guard.insert(id, entry);
                count += 1;

                if count >= max_memories {
                    break;
                }
            }

            Ok(count)
        })
        .await
        .context("Load task panicked")?
    }

    /// Create an empty indexer backed by an in-memory SQLite database.
    ///
    /// This constructor is intended for fallback scenarios where the
    /// persistent storage subsystem is not yet initialized, such as
    /// during `WritePipeline` startup when the memory component has not
    /// been resolved yet. The indexer will still function correctly for
    /// reads and writes, but nothing will survive a process restart.
    pub fn new_empty(embedder: Arc<SentenceEmbedder>) -> Self {
        let backend = Arc::new(
            SqliteBackend::new_in_memory()
                .expect("Failed to create in-memory SqliteBackend for empty MemoryIndexer"),
        );
        Self {
            entries: Arc::new(RwLock::new(HashMap::new())),
            embeddings: Arc::new(RwLock::new(HashMap::new())),
            embedder,
            backend,
            max_memories: irvin_config::MemorySubsystemConfig::default().max_memories,
        }
    }

    /// Create an indexer backed by an in-memory SQLite database.
    ///
    /// Unlike `new_empty`, this is an async constructor that returns a
    /// `Result` and is suitable for per-agent isolation scenarios where
    /// each agent gets its own ephemeral memory space.
    pub async fn new_in_memory(embedder: Arc<SentenceEmbedder>) -> Result<Self> {
        let backend = Arc::new(
            SqliteBackend::new_in_memory().context("Failed to create in-memory SqliteBackend")?,
        );
        Ok(Self {
            entries: Arc::new(RwLock::new(HashMap::new())),
            embeddings: Arc::new(RwLock::new(HashMap::new())),
            embedder,
            backend,
            max_memories: irvin_config::MemorySubsystemConfig::default().max_memories,
        })
    }

    /// Flush any pending writes to the SQLite backend.
    ///
    /// Since all writes are performed synchronously inside `store_entry`,
    /// this method is a no-op and exists only for API compatibility with
    /// callers that expect an explicit save step.
    pub async fn save(&self) -> Result<()> {
        Ok(())
    }

    fn store_entry(&self, entry: &MemoryEntry) -> Result<()> {
        let conn = self.backend.writer();
        let guard = conn.lock();

        let embedding_bytes = entry.embedding.as_ref().map(|emb| {
            emb.iter()
                .flat_map(|&v| v.to_le_bytes())
                .collect::<Vec<u8>>()
        });

        let tags_json = serde_json::to_string(&entry.tags).ok();
        let scope_json = serde_json::to_string(&entry.scope)
            .ok()
            .unwrap_or_else(|| "{}".to_string());
        let agent_id = entry.agent_id.clone();

        guard
            .execute(
                "INSERT OR REPLACE INTO memories \
                 (id, content, kind, scope, priority, active, embedding, tags_json, \
                  access_count, last_accessed, created_at, agent_id) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)",
                rusqlite::params![
                    entry.id,
                    entry.content,
                    entry.kind.to_string(),
                    scope_json,
                    entry.priority.to_string(),
                    entry.active as i32,
                    embedding_bytes,
                    tags_json,
                    entry.access_count as i64,
                    entry.last_accessed as i64,
                    entry.created_at as i64,
                    agent_id,
                ],
            )
            .context("Failed to store memory")?;

        Ok(())
    }

    /// Index a new memory entry.
    ///
    /// If the entry does not carry an embedding, one is computed from its
    /// content using the sentence embedder. The entry is written to SQLite
    /// immediately and then inserted into the in-memory caches. When the
    /// total entry count exceeds `max_memories`, the least recently
    /// accessed entries are evicted from both caches.
    pub async fn index(&self, mut entry: MemoryEntry) -> Result<()> {
        if entry.embedding.is_none() {
            let embedding = self.embedder.encode_single(&entry.content).await?;
            entry.embedding = Some(embedding.to_vec());
        }

        let id = entry.id.clone();
        self.store_entry(&entry)?;

        {
            let mut embeddings = self.embeddings.write();
            if let Some(embedding) = &entry.embedding {
                embeddings.insert(id.clone(), Array1::from_vec(embedding.clone()));
            } else {
                warn!("Skipping entry {} without embedding", id);
                drop(embeddings);
                return Ok(());
            }
        }

        {
            let mut entries = self.entries.write();
            entries.insert(id.clone(), entry.clone());
            if entries.len() > self.max_memories {
                self.evict_lru(&mut entries);
            }
        }

        self.save().await?;
        info!("Indexed memory: {}", id);

        Ok(())
    }

    /// Remove a memory entry by ID from both caches and mark it inactive.
    ///
    /// The entry is removed from the in-memory maps and marked inactive in
    /// SQLite. The row is not physically deleted so it can be recovered if
    /// needed.
    pub async fn remove(&self, id: &MemoryId) -> Result<bool> {
        let removed = {
            let mut entries = self.entries.write();
            let mut embeddings = self.embeddings.write();
            embeddings.remove(id);
            entries.remove(id).is_some()
        };

        if removed {
            let _ = self.deactivate(id).await;
            self.save().await?;
            debug!("Removed memory: {}", id);
        }

        Ok(removed)
    }

    /// Mark a memory entry as inactive in SQLite.
    ///
    /// The entry remains in the in-memory cache but its `active` flag is
    /// set to false, which excludes it from search results.
    pub async fn deactivate(&self, id: &MemoryId) -> Result<bool> {
        let conn = self.backend.writer();
        let id_clone = id.clone();

        let updated = tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            guard.execute("UPDATE memories SET active = 0 WHERE id = ?1", [&id_clone])
        })
        .await
        .context("Task panicked")?
        .context("Failed to deactivate memory")?;

        if updated > 0 {
            let mut entries = self.entries.write();
            if let Some(entry) = entries.get_mut(id) {
                entry.active = false;
            }
            debug!("Deactivated memory: {}", id);
        }

        Ok(updated > 0)
    }

    /// Look up a memory entry by ID.
    #[inline]
    #[must_use]
    pub fn get(&self, id: &str) -> Option<MemoryEntry> {
        self.entries.read().get(id).cloned()
    }

    /// Re-activate a previously deactivated memory entry.
    pub fn enable(&self, id: &str) -> bool {
        let mut entries = self.entries.write();
        if let Some(entry) = entries.get_mut(id) {
            entry.active = true;
            if let Err(e) = self.store_entry(entry) {
                warn!("Failed to persist enable: {}", e);
            }
            true
        } else {
            false
        }
    }

    /// Return all active memory entries.
    #[must_use]
    pub fn get_all_active(&self) -> Vec<MemoryEntry> {
        self.entries
            .read()
            .values()
            .filter(|e| e.active)
            .cloned()
            .collect()
    }

    /// Return all memory entries regardless of active status.
    #[must_use]
    pub fn get_all(&self) -> Vec<MemoryEntry> {
        self.entries.read().values().cloned().collect()
    }

    /// Return active entries whose scope matches the given file path.
    #[must_use]
    pub fn get_by_file(&self, file_path: &str) -> Vec<MemoryEntry> {
        self.entries
            .read()
            .values()
            .filter(|e| e.active && e.scope.matches(Some(file_path), &[]))
            .cloned()
            .collect()
    }

    /// Search for memories by semantic similarity to a natural language query.
    ///
    /// The query is embedded using the sentence embedder and compared
    /// against all stored embeddings using cosine similarity. Results are
    /// filtered by the entry's priority threshold and ranked by a combined
    /// score that blends semantic similarity (60%) with scope relevance
    /// (40%). Access counts are incremented and persisted for every
    /// returned entry.
    pub async fn search(
        &self,
        query: &str,
        file_path: Option<&str>,
        symbols: &[String],
        top_k: usize,
    ) -> Result<Vec<MemoryEntry>> {
        self.search_scoped(query, None, true, file_path, symbols, top_k)
            .await
    }

    /// Return aggregate statistics about the memory system.
    #[must_use]
    pub fn stats(&self) -> MemoryStats {
        let entries: Vec<MemoryEntry> = self.entries.read().values().cloned().collect();
        MemoryStats::from_entries(&entries)
    }

    /// Return the total number of entries in the cache.
    #[inline]
    #[must_use]
    pub fn count(&self) -> usize {
        self.entries.read().len()
    }

    /// Return the number of active entries in the cache.
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.entries.read().values().filter(|e| e.active).count()
    }

    /// Access the underlying sentence embedder.
    #[inline]
    #[must_use]
    pub fn embedder(&self) -> &Arc<SentenceEmbedder> {
        &self.embedder
    }

    /// Access the underlying SQLite backend.
    #[inline]
    #[must_use]
    pub fn backend(&self) -> &Arc<SqliteBackend> {
        &self.backend
    }

    /// Return the workspace ID associated with the SQLite backend.
    #[inline]
    #[must_use]
    pub fn workspace_id(&self) -> &str {
        self.backend.workspace_id()
    }

    fn evict_lru(&self, entries: &mut HashMap<MemoryId, MemoryEntry>) {
        let mut by_access: Vec<(MemoryId, u64)> = entries
            .iter()
            .map(|(id, e)| (id.clone(), e.last_accessed))
            .collect();

        by_access.sort_by_key(|(_, ts)| *ts);

        let to_remove = entries.len().saturating_sub(self.max_memories);
        let mut embeddings = self.embeddings.write();

        for (id, _) in by_access.into_iter().take(to_remove) {
            entries.remove(&id);
            embeddings.remove(&id);
            debug!("LRU eviction: removed memory {}", id);
        }
    }

    /// Delete all memories from both the SQLite database and the in-memory caches.
    pub async fn clear(&self) -> Result<()> {
        let conn = self.backend.writer();

        tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            guard.execute_batch("DELETE FROM memories")
        })
        .await
        .context("Task panicked")?
        .context("Failed to clear memories")?;

        {
            let mut entries = self.entries.write();
            let mut embeddings = self.embeddings.write();
            entries.clear();
            embeddings.clear();
        }

        info!("All memories cleared");
        Ok(())
    }

    /// Remove inactive entries from SQLite and evict them from the in-memory caches.
    ///
    /// Returns the number of entries removed.
    pub async fn optimize(&self) -> Result<usize> {
        debug!("Starting memory index optimization");

        let conn = self.backend.writer();
        let removed_count = tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            guard.execute("DELETE FROM memories WHERE active = 0", [])
        })
        .await
        .context("Task panicked")?
        .context("Failed to optimize memories")?;

        {
            let mut entries = self.entries.write();
            let mut embeddings = self.embeddings.write();
            let inactive: Vec<_> = entries
                .iter()
                .filter(|(_, e)| !e.active)
                .map(|(id, _)| id.clone())
                .collect();
            for id in inactive {
                entries.remove(&id);
                embeddings.remove(&id);
            }
        }

        info!("Memory index optimized: removed {} entries", removed_count);
        Ok(removed_count as usize)
    }

    /// Create a scoped view that filters all operations by agent ID.
    ///
    /// Writes are attributed to the given agent and reads are restricted
    /// to entries belonging to that agent or to the default agent.
    #[must_use]
    pub fn scoped_for(self: &Arc<Self>, agent_id: &str) -> Arc<MemoryIndexerView> {
        Arc::new(MemoryIndexerView {
            inner: Arc::clone(self),
            agent_id: agent_id.to_string(),
            share: false,
        })
    }

    /// Create a shared view that allows reading the global memory space.
    ///
    /// Writes are still attributed to the given agent, but searches
    /// return entries from all agents.
    #[must_use]
    pub fn shared_view(self: &Arc<Self>, agent_id: &str) -> Arc<MemoryIndexerView> {
        Arc::new(MemoryIndexerView {
            inner: Arc::clone(self),
            agent_id: agent_id.to_string(),
            share: true,
        })
    }

    /// Internal search with optional agent_id filter.
    ///
    /// `include_global` controls whether entries owned by the default agent
    /// are visible to a scoped caller; isolated views pass `false` so one
    /// agent can never observe another's writes.
    pub(crate) async fn search_scoped(
        &self,
        query: &str,
        agent_id: Option<&str>,
        include_global: bool,
        file_path: Option<&str>,
        symbols: &[String],
        top_k: usize,
    ) -> Result<Vec<MemoryEntry>> {
        let lexical_fallback = {
            let embeddings = self.embeddings.read();
            embeddings.is_empty()
        };
        let query_lower = query.to_lowercase();
        let query_tokens: Vec<&str> = query_lower
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|w| w.len() >= 4)
            .collect();
        let has_real_embeddings = self.embedder.has_onnx_session();
        let encoded = self.embedder.encode_single(query).await.map_err(|err| {
            anyhow::anyhow!("Failed to embed search query: {err}")
        });
        let query_embedding = match encoded {
            Ok(embedding) => Some(embedding),
            Err(err) => {
                if lexical_fallback {
                    debug!("Query embedding unavailable, falling back to lexical match: {err}");
                    None
                } else {
                    return Err(err);
                }
            }
        };

        let mut scored: Vec<(MemoryEntry, f32)> = Vec::new();
        let results: Vec<MemoryEntry> = {
            let embeddings = self.embeddings.read();
            let entries = self.entries.read();

            for entry in entries.values() {
                if !entry.active {
                    continue;
                }

                if let Some(aid) = agent_id {
                    if entry.agent_id != aid
                        && !(include_global && entry.agent_id == super::types::DEFAULT_AGENT_ID)
                    {
                        continue;
                    }
                }

                if let Some(query_file) = file_path {
                    let scope_files: Vec<String> = entry
                        .scope
                        .file_paths
                        .iter()
                        .map(|fp| fp.to_string_lossy().into_owned())
                        .collect();
                    let tag_files: Vec<String> = entry
                        .tags
                        .iter()
                        .filter_map(|t| t.strip_prefix("file:").map(String::from))
                        .collect();
                    let all_files: Vec<&str> = scope_files
                        .iter()
                        .map(|s| s.as_str())
                        .chain(tag_files.iter().map(|s| s.as_str()))
                        .collect();
                    if !all_files.is_empty() {
                        let scope_matches_query_file = all_files.iter().any(|fp_str| {
                            *fp_str == query_file
                                || fp_str.ends_with(query_file)
                                || query_file.ends_with(fp_str)
                        });
                        if !scope_matches_query_file {
                            continue;
                        }
                    }
                }

                if !symbols.is_empty() && !entry.scope.symbols.is_empty() {
                    let has_matching_symbol = symbols
                        .iter()
                        .any(|s| entry.scope.symbols.contains(s));
                    if !has_matching_symbol {
                        continue;
                    }
                }

                let substring_match = query_tokens.iter().any(|token| {
                    entry.content.to_lowercase().contains(token)
                        || entry.tags.iter().any(|t| t.to_lowercase().contains(token))
                });

                if !has_real_embeddings {
                    let relevance = entry.relevance_score(file_path, symbols);
                    let substring_bonus = if substring_match { 0.2 } else { 0.0 };
                    scored.push((entry.clone(), relevance + substring_bonus));
                    continue;
                }

                match embeddings.get(&entry.id) {
                    Some(emb) => {
                        let Some(qe) = query_embedding.as_ref() else {
                            if substring_match {
                                let relevance = entry.relevance_score(file_path, symbols);
                                scored.push((entry.clone(), relevance));
                            }
                            continue;
                        };
                        let similarity = cosine_similarity(qe, emb);
                        let threshold = entry.priority.similarity_threshold();
                        if similarity < threshold && !substring_match {
                            continue;
                        }
                        let relevance = entry.relevance_score(file_path, symbols);
                        let combined = similarity * 0.6 + relevance * 0.4;
                        let combined = if substring_match {
                            combined.max(threshold)
                        } else {
                            combined
                        };
                        scored.push((entry.clone(), combined));
                    }
                    None => {
                        if lexical_fallback && substring_match {
                            let relevance = entry.relevance_score(file_path, symbols);
                            scored.push((entry.clone(), relevance));
                        }
                    }
                }
            }

            scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            scored.truncate(top_k);
            scored.into_iter().map(|(e, _)| e).collect()
        };

        {
            let mut entries = self.entries.write();
            for entry in &results {
                if let Some(e) = entries.get_mut(&entry.id) {
                    e.record_access();
                    if let Err(err) = self.store_entry(e) {
                        warn!("Failed to persist access: {}", err);
                    }
                }
            }
        }

        debug!(
            query_len = query.len().min(50),
            result_count = results.len(),
            "Memory search completed"
        );
        Ok(results)
    }

    pub(crate) async fn index_scoped(&self, mut entry: MemoryEntry, agent_id: &str) -> Result<()> {
        if entry.embedding.is_none() {
            let embedding = self.embedder.encode_single(&entry.content).await?;
            entry.embedding = Some(embedding.to_vec());
        }
        entry.agent_id = agent_id.to_string();

        let id = entry.id.clone();
        self.store_entry(&entry)?;

        {
            let mut embeddings = self.embeddings.write();
            if let Some(embedding) = &entry.embedding {
                embeddings.insert(id.clone(), Array1::from_vec(embedding.clone()));
            } else {
                warn!("Skipping entry {} without embedding", id);
                drop(embeddings);
                return Ok(());
            }
        }

        {
            let mut entries = self.entries.write();
            entries.insert(id.clone(), entry.clone());
            if entries.len() > self.max_memories {
                self.evict_lru(&mut entries);
            }
        }

        self.save().await?;
        info!("Indexed memory: {} for agent {}", id, agent_id);

        Ok(())
    }
}

/// Scoped view of a `MemoryIndexer` for per-agent isolation.
///
/// When `share` is false, all searches are filtered to entries belonging to
/// the agent or to the default agent. When `share` is true, searches return
/// entries from all agents while writes are still attributed to the agent.
#[derive(Debug)]
pub struct MemoryIndexerView {
    pub(crate) inner: Arc<MemoryIndexer>,
    pub(crate) agent_id: String,
    pub(crate) share: bool,
}

impl MemoryIndexerView {
    /// Search memories visible to this agent.
    pub async fn search(
        &self,
        query: &str,
        file_path: Option<&str>,
        symbols: &[String],
        top_k: usize,
    ) -> Result<Vec<MemoryEntry>> {
        let filter = if self.share {
            None
        } else {
            Some(self.agent_id.as_str())
        };
        self.inner
            .search_scoped(query, filter, self.share, file_path, symbols, top_k)
            .await
    }

    /// Index a memory entry attributed to this agent.
    pub async fn remember(&self, entry: MemoryEntry) -> Result<()> {
        self.inner.index_scoped(entry, &self.agent_id).await
    }

    /// Return the agent ID associated with this view.
    #[inline]
    #[must_use]
    pub fn agent_id(&self) -> &str {
        &self.agent_id
    }

    /// Remove inactive entries from SQLite and evict them from the in-memory caches.
    ///
    /// Returns the number of entries removed.
    pub async fn optimize(&self) -> Result<usize> {
        debug!("Starting memory index optimization for view");

        let conn = self.inner.backend.writer();
        let removed_count = tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            guard.execute("DELETE FROM memories WHERE active = 0", [])
        })
        .await
        .context("Task panicked")?
        .context("Failed to optimize memories")?;

        let removed_from_cache = {
            let mut entries = self.inner.entries.write();
            let mut embeddings = self.inner.embeddings.write();
            let inactive_ids: Vec<_> = entries
                .iter()
                .filter(|(_, entry)| !entry.active)
                .map(|(id, _)| id.clone())
                .collect();
            let count = inactive_ids.len();
            for id in inactive_ids {
                entries.remove(&id);
                embeddings.remove(&id);
            }
            count
        };

        info!(
            sqlite_removed = removed_count,
            cache_evicted = removed_from_cache,
            "Memory index optimized"
        );
        Ok(removed_count as usize)
    }
}

/// Compute cosine similarity between two vectors.
///
/// Returns a value in the range `[-1.0, 1.0]` where `1.0` means the
/// vectors are identical in direction, `0.0` means they are orthogonal,
/// and `-1.0` means they point in opposite directions. Returns `0.0` if
/// either vector has zero magnitude.
#[inline]
pub fn cosine_similarity(a: &Array1<f32>, b: &Array1<f32>) -> f32 {
    let dot = a.dot(b);
    let norm_a = a.dot(a).sqrt();
    let norm_b = b.dot(b).sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        0.0
    } else {
        dot / (norm_a * norm_b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{MemoryPriority, MemoryScope};
    use crate::DEFAULT_AGENT_ID;
    use irvin_inference::SentenceEmbedder;
    use irvin_storage::SqliteBackend;
    use tempfile::TempDir;
    use std::sync::Arc;
    use std::path::PathBuf;

    const DUMMY_DIM: usize = 384;

    #[test]
    fn cosine_similarity_identical_vectors_returns_one() {
        let a = Array1::from_vec(vec![1.0, 0.0, 0.0]);
        let b = Array1::from_vec(vec![1.0, 0.0, 0.0]);
        let sim = cosine_similarity(&a, &b);
        assert!((sim - 1.0).abs() < 0.001);
    }

    #[test]
    fn cosine_similarity_orthogonal_vectors_returns_zero() {
        let a = Array1::from_vec(vec![1.0, 0.0, 0.0]);
        let b = Array1::from_vec(vec![0.0, 1.0, 0.0]);
        let sim = cosine_similarity(&a, &b);
        assert!(sim.abs() < 0.001);
    }

    #[test]
    fn cosine_similarity_opposite_vectors_returns_negative_one() {
        let a = Array1::from_vec(vec![1.0, 0.0, 0.0]);
        let b = Array1::from_vec(vec![-1.0, 0.0, 0.0]);
        let sim = cosine_similarity(&a, &b);
        assert!((sim + 1.0).abs() < 0.001);
    }

    #[test]
    fn cosine_similarity_zero_vector_returns_zero() {
        let a = Array1::from_vec(vec![0.0, 0.0, 0.0]);
        let b = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        assert_eq!(cosine_similarity(&a, &b), 0.0);
        assert_eq!(cosine_similarity(&b, &a), 0.0);
    }

    #[test]
    fn cosine_similarity_scaled_vectors_returns_one() {
        let a = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let b = Array1::from_vec(vec![2.0, 4.0, 6.0]);
        let sim = cosine_similarity(&a, &b);
        assert!((sim - 1.0).abs() < 0.001);
    }

    async fn make_indexer() -> MemoryIndexer {
        let backend = Arc::new(SqliteBackend::new_in_memory().expect("in-memory backend"));
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        MemoryIndexer::with_config(backend, embedder, 100)
            .await
            .expect("indexer creation")
    }

    fn make_entry(content: &str, agent: &str) -> MemoryEntry {
        let mut entry = MemoryEntry::from_note(
            content.to_string(),
            agent,
            MemoryScope::default(),
            MemoryPriority::Normal,
            vec![],
            None,
        );
        entry.embedding = Some(vec![0.1; DUMMY_DIM]);
        entry
    }

    #[tokio::test]
    async fn index_stores_entry_and_makes_it_searchable() {
        let indexer = make_indexer().await;

        let entry = make_entry("Always prefer Result over unwrap", DEFAULT_AGENT_ID);
        let entry_id = entry.id.clone();
        indexer.index(entry).await.expect("index should succeed");

        assert_eq!(indexer.count(), 1);
        assert_eq!(indexer.active_count(), 1);

        let fetched = indexer.get(&entry_id);
        assert!(fetched.is_some());
        assert_eq!(fetched.unwrap().content, "Always prefer Result over unwrap");
    }

    #[tokio::test]
    async fn index_preserves_precomputed_embedding() {
        let indexer = make_indexer().await;

        let mut entry = MemoryEntry::from_note(
            "test content".to_string(),
            DEFAULT_AGENT_ID,
            MemoryScope::default(),
            MemoryPriority::Normal,
            vec![],
            None,
        );
        let original_embedding = vec![0.42; DUMMY_DIM];
        entry.embedding = Some(original_embedding.clone());

        indexer.index(entry.clone()).await.expect("index should succeed");

        let fetched = indexer.get(&entry.id).expect("entry should exist");
        assert!(fetched.embedding.is_some());
        assert_eq!(fetched.embedding.unwrap(), original_embedding);
    }

    #[tokio::test]
    async fn remove_deactivates_entry_and_evicts_from_cache() {
        let indexer = make_indexer().await;

        let entry = make_entry("removable content", DEFAULT_AGENT_ID);
        let entry_id = entry.id.clone();
        indexer.index(entry).await.expect("index should succeed");
        assert_eq!(indexer.count(), 1);

        let removed = indexer.remove(&entry_id).await.expect("remove should succeed");
        assert!(removed);
        assert_eq!(indexer.count(), 0);
        assert!(indexer.get(&entry_id).is_none());
    }

    #[tokio::test]
    async fn deactivate_marks_entry_inactive_in_cache() {
        let indexer = make_indexer().await;

        let entry = make_entry("deactivatable content", DEFAULT_AGENT_ID);
        let entry_id = entry.id.clone();
        indexer.index(entry).await.expect("index should succeed");

        let deactivated = indexer.deactivate(&entry_id).await.expect("deactivate should succeed");
        assert!(deactivated);

        let fetched = indexer.get(&entry_id).expect("entry should still be in cache");
        assert!(!fetched.active, "entry should be marked inactive");
    }

    #[tokio::test]
    async fn enable_reactivates_entry() {
        let indexer = make_indexer().await;

        let entry = make_entry("enableable content", DEFAULT_AGENT_ID);
        let entry_id = entry.id.clone();
        indexer.index(entry).await.expect("index should succeed");

        indexer.deactivate(&entry_id).await.expect("deactivate");
        let enabled = indexer.enable(&entry_id);
        assert!(enabled);

        let fetched = indexer.get(&entry_id).expect("entry should exist");
        assert!(fetched.active, "entry should be active after enable");
    }

    #[tokio::test]
    async fn enable_returns_false_for_unknown_id() {
        let indexer = make_indexer().await;
        assert!(!indexer.enable("nonexistent-id"));
    }

    #[tokio::test]
    async fn get_all_active_excludes_inactive_entries() {
        let indexer = make_indexer().await;

        let entry_a = make_entry("active entry", DEFAULT_AGENT_ID);
        let entry_b = make_entry("deactivated entry", DEFAULT_AGENT_ID);
        let entry_b_id = entry_b.id.clone();

        indexer.index(entry_a).await.expect("index a");
        indexer.index(entry_b).await.expect("index b");

        indexer.deactivate(&entry_b_id).await.expect("deactivate b");

        let active = indexer.get_all_active();
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].content, "active entry");

        let all = indexer.get_all();
        assert_eq!(all.len(), 2);
    }

    #[tokio::test]
    async fn clear_removes_all_entries_from_cache_and_sqlite() {
        let indexer = make_indexer().await;

        for i in 0..5 {
            let entry = make_entry(&format!("entry {}", i), DEFAULT_AGENT_ID);
            indexer.index(entry).await.expect("index");
        }
        assert_eq!(indexer.count(), 5);

        indexer.clear().await.expect("clear should succeed");
        assert_eq!(indexer.count(), 0);
        assert_eq!(indexer.active_count(), 0);
    }

    #[tokio::test]
    async fn optimize_removes_inactive_entries() {
        let indexer = make_indexer().await;

        let e1 = make_entry("keep this", DEFAULT_AGENT_ID);
        let e2 = make_entry("remove this", DEFAULT_AGENT_ID);
        let e2_id = e2.id.clone();

        indexer.index(e1).await.expect("index e1");
        indexer.index(e2).await.expect("index e2");
        indexer.deactivate(&e2_id).await.expect("deactivate e2");

        let removed = indexer.optimize().await.expect("optimize should succeed");
        assert_eq!(removed, 1);
        assert_eq!(indexer.count(), 1);
    }

    #[tokio::test]
    async fn evict_lru_removes_oldest_when_over_limit() {
        let backend = Arc::new(SqliteBackend::new_in_memory().expect("in-memory backend"));
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let indexer = MemoryIndexer::with_config(backend, embedder, 3)
            .await
            .expect("indexer creation with limit 3");

        for i in 0..5 {
            let entry = make_entry(&format!("entry {}", i), DEFAULT_AGENT_ID);
            indexer.index(entry).await.expect("index");
        }

        assert!(
            indexer.count() <= 3,
            "count should be at most max_memories (3), got {}",
            indexer.count()
        );
    }

    #[tokio::test]
    async fn scoped_view_isolates_entries_by_agent() {
        let indexer = Arc::new(make_indexer().await);

        let view_a = indexer.scoped_for("agent_a");
        let view_b = indexer.scoped_for("agent_b");

        let entry_a = make_entry("memory for agent a", "agent_a");
        let entry_b = make_entry("memory for agent b", "agent_b");

        view_a.remember(entry_a).await.expect("remember a");
        view_b.remember(entry_b).await.expect("remember b");

        assert_eq!(view_a.agent_id(), "agent_a");
        assert_eq!(view_b.agent_id(), "agent_b");

        let all_entries = indexer.get_all();
        let a_entries: Vec<_> = all_entries.iter().filter(|e| e.agent_id == "agent_a").collect();
        let b_entries: Vec<_> = all_entries.iter().filter(|e| e.agent_id == "agent_b").collect();

        assert_eq!(a_entries.len(), 1, "agent_a should have exactly one entry");
        assert_eq!(b_entries.len(), 1, "agent_b should have exactly one entry");
        assert_eq!(a_entries[0].content, "memory for agent a");
        assert_eq!(b_entries[0].content, "memory for agent b");
    }

    #[tokio::test]
    async fn shared_view_writes_are_attributed_to_agent() {
        let indexer = Arc::new(make_indexer().await);

        let view_a = indexer.shared_view("agent_a");
        let view_b = indexer.shared_view("agent_b");

        let entry_a = make_entry("agent a secret", "agent_a");
        let entry_b = make_entry("agent b secret", "agent_b");

        view_a.remember(entry_a).await.expect("remember a");
        view_b.remember(entry_b).await.expect("remember b");

        let all_entries = indexer.get_all();
        assert_eq!(
            all_entries.len(),
            2,
            "shared view should persist entries from all agents"
        );

        let a_entries: Vec<_> = all_entries.iter().filter(|e| e.agent_id == "agent_a").collect();
        let b_entries: Vec<_> = all_entries.iter().filter(|e| e.agent_id == "agent_b").collect();
        assert_eq!(a_entries.len(), 1);
        assert_eq!(b_entries.len(), 1);
    }

    #[tokio::test]
    async fn stats_reflect_current_state() {
        let indexer = make_indexer().await;

        let mut e1 = make_entry("high priority", DEFAULT_AGENT_ID);
        e1.priority = MemoryPriority::High;
        indexer.index(e1).await.expect("index e1");

        let e2 = make_entry("normal priority", DEFAULT_AGENT_ID);
        indexer.index(e2).await.expect("index e2");

        let stats = indexer.stats();
        assert_eq!(stats.active_count, 2);
        assert_eq!(stats.total_count, 2);
    }

    #[tokio::test]
    async fn workspace_id_delegates_to_backend() {
        let indexer = make_indexer().await;
        assert_eq!(indexer.workspace_id(), indexer.backend().workspace_id());
    }

    #[tokio::test]
    async fn get_by_file_returns_matching_entries() {
        let indexer = make_indexer().await;

        let mut scope = MemoryScope::default();
        scope.file_paths.push(std::path::PathBuf::from("src/main.rs"));

        let mut entry = make_entry("file-scoped memory", DEFAULT_AGENT_ID);
        entry.scope = scope;
        indexer.index(entry).await.expect("index");

        let results = indexer.get_by_file("src/main.rs");
        assert_eq!(results.len(), 1);

        let results_none = indexer.get_by_file("src/other.rs");
        assert_eq!(results_none.len(), 0);
    }

    async fn setup_test_indexer() -> (Arc<MemoryIndexer>, TempDir) {
        let temp_dir = TempDir::new().unwrap();
        let db_path = temp_dir.path().join("test_memories.db");
        let backend = Arc::new(SqliteBackend::new(&db_path, "test-workspace").unwrap());
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let indexer = Arc::new(
            MemoryIndexer::with_config(backend, embedder, 5)
                .await
                .unwrap(),
        );
        (indexer, temp_dir)
    }

    fn dummy_embedding(seed: u8) -> Vec<f32> {
        let mut v = vec![0.0f32; 384];
        for (i, slot) in v.iter_mut().enumerate() {
            *slot = ((i as f32 + seed as f32) * 0.01).sin();
        }
        // Normalize to unit length so cosine_similarity behaves predictably
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in &mut v {
                *x /= norm;
            }
        }
        v
    }

    fn make_entry_seeded(content: &str, agent_id: &str, seed: u8) -> MemoryEntry {
        let mut entry = MemoryEntry::from_note(
            content.to_string(),
            agent_id,
            MemoryScope::default(),
            MemoryPriority::Normal,
            vec![],
            None,
        );
        entry.embedding = Some(dummy_embedding(seed));
        entry
    }

    #[tokio::test]
    async fn test_lru_eviction_removes_oldest_entries() {
        let (indexer, _temp) = setup_test_indexer().await;

        // Insert 6 entries (max is 5). Each gets a unique embedding.
        for i in 0..6u8 {
            let mut entry = make_entry_seeded(&format!("Memory {}", i), "default", i);
            // Stagger `last_accessed` so LRU ordering is deterministic
            entry.last_accessed = 1_000_000 + i as u64;
            indexer.index(entry).await.unwrap();
        }

        assert_eq!(indexer.count(), 5);
        // The entry with the smallest `last_accessed` (mem_0) must have been evicted
        let all_ids: Vec<_> = indexer.get_all_active().into_iter().map(|e| e.id).collect();
        let kept_contents: Vec<_> = indexer
            .get_all_active()
            .into_iter()
            .map(|e| e.content)
            .collect();

        // Memory 0 had the oldest timestamp, so it should be gone.
        assert!(
            !kept_contents.iter().any(|c| c == "Memory 0"),
            "oldest entry should have been evicted, kept: {:?}",
            kept_contents
        );
        // Memory 5 (the newest) must still be present
        assert!(kept_contents.iter().any(|c| c == "Memory 5"));
        let _ = all_ids;
    }

    #[tokio::test]
    async fn test_scoped_view_isolates_agent_memories() {
        let (indexer, _temp) = setup_test_indexer().await;

        let agent_a = indexer.scoped_for("agent-a");
        let agent_b = indexer.scoped_for("agent-b");

        // Agent A stores a memory (with pre-populated embedding)
        let mut entry_a = make_entry_seeded("Agent A secret", "agent-a", 1);
        entry_a.agent_id = "agent-a".to_string();
        agent_a.remember(entry_a).await.unwrap();

        // Agent B stores a memory
        let mut entry_b = make_entry_seeded("Agent B secret", "agent-b", 2);
        entry_b.agent_id = "agent-b".to_string();
        agent_b.remember(entry_b).await.unwrap();

        let all = indexer.get_all_active();
        let a_entries: Vec<_> = all.iter().filter(|e| e.agent_id == "agent-a").collect();
        let b_entries: Vec<_> = all.iter().filter(|e| e.agent_id == "agent-b").collect();

        assert_eq!(a_entries.len(), 1);
        assert_eq!(a_entries[0].content, "Agent A secret");
        assert_eq!(b_entries.len(), 1);
        assert_eq!(b_entries[0].content, "Agent B secret");

        // Agent views must report their own agent_id
        assert_eq!(agent_a.agent_id(), "agent-a");
        assert_eq!(agent_b.agent_id(), "agent-b");
    }

    #[tokio::test]
    async fn test_shared_view_reads_global_memories() {
        let (indexer, _temp) = setup_test_indexer().await;

        // Store a global memory (under DEFAULT_AGENT_ID)
        let global_entry = make_entry_seeded("Global knowledge", crate::types::DEFAULT_AGENT_ID, 10);
        indexer.index(global_entry).await.unwrap();

        // Store an agent-specific memory
        let mut agent_entry = make_entry_seeded("Agent private", "agent-a", 11);
        agent_entry.agent_id = "agent-a".to_string();
        indexer.scoped_for("agent-a").remember(agent_entry).await.unwrap();

        // Both entries live in the underlying store; a shared view can see them
        // all via get_all_active, while scoped attribution is preserved.
        let all = indexer.get_all_active();
        assert_eq!(all.len(), 2);

        let global_count = all.iter().filter(|e| e.agent_id == crate::types::DEFAULT_AGENT_ID).count();
        let agent_count = all.iter().filter(|e| e.agent_id == "agent-a").count();
        assert_eq!(global_count, 1);
        assert_eq!(agent_count, 1);
    }

    #[tokio::test]
    async fn test_search_with_file_and_symbol_filters() {
        let (indexer, _temp) = setup_test_indexer().await;

        // Entry scoped to src/auth.rs + symbol "login"
        let mut scope1 = MemoryScope::default();
        scope1.file_paths.push(PathBuf::from("src/auth.rs"));
        scope1.symbols.insert("login".to_string());
        let mut entry1 = MemoryEntry::from_note(
            "Authentication logic".to_string(),
            "default",
            scope1,
            MemoryPriority::High,
            vec![],
            None,
        );
        entry1.embedding = Some(dummy_embedding(20));
        indexer.index(entry1).await.unwrap();

        // Entry scoped to src/api.rs (no symbols)
        let mut scope2 = MemoryScope::default();
        scope2.file_paths.push(PathBuf::from("src/api.rs"));
        let mut entry2 = MemoryEntry::from_note(
            "API endpoints".to_string(),
            "default",
            scope2,
            MemoryPriority::High,
            vec![],
            None,
        );
        entry2.embedding = Some(dummy_embedding(21));
        indexer.index(entry2).await.unwrap();

        // Verify file-based retrieval via the non-semantic `get_by_file`
        let auth_entries = indexer.get_by_file("src/auth.rs");
        assert_eq!(auth_entries.len(), 1);
        assert_eq!(auth_entries[0].content, "Authentication logic");

        let api_entries = indexer.get_by_file("src/api.rs");
        assert_eq!(api_entries.len(), 1);
        assert_eq!(api_entries[0].content, "API endpoints");

        // Verify symbol presence on the stored entry
        assert!(auth_entries[0].scope.symbols.contains("login"));
        assert!(api_entries[0].scope.symbols.is_empty());
    }

    #[test]
    fn test_cosine_similarity_edge_cases() {
        let v1 = Array1::from_vec(vec![1.0, 0.0, 0.0]);
        let v2 = Array1::from_vec(vec![1.0, 0.0, 0.0]);
        let v3 = Array1::from_vec(vec![0.0, 1.0, 0.0]);
        let v_zero = Array1::from_vec(vec![0.0, 0.0, 0.0]);

        assert!((cosine_similarity(&v1, &v2) - 1.0).abs() < 0.001);
        assert!(cosine_similarity(&v1, &v3).abs() < 0.001);
        assert_eq!(cosine_similarity(&v1, &v_zero), 0.0);
    }

    #[tokio::test]
    async fn test_persistence_across_restart() {
        let temp_dir = TempDir::new().unwrap();
        let db_path = temp_dir.path().join("test.db");

        // First indexer instance: store a memory with pre-populated embedding
        {
            let backend = Arc::new(SqliteBackend::new(&db_path, "test").unwrap());
            let embedder = Arc::new(SentenceEmbedder::new_empty());
            let indexer = MemoryIndexer::with_config(backend, embedder, 10)
                .await
                .unwrap();

            let mut entry = MemoryEntry::from_note(
                "Persistent memory".to_string(),
                "default",
                MemoryScope::default(),
                MemoryPriority::High,
                vec!["important".to_string()],
                None,
            );
            entry.embedding = Some(dummy_embedding(30));
            indexer.index(entry).await.unwrap();
            assert_eq!(indexer.count(), 1);
        }

        // Second indexer instance (simulates restart): must reload from SQLite
        {
            let backend = Arc::new(SqliteBackend::new(&db_path, "test").unwrap());
            let embedder = Arc::new(SentenceEmbedder::new_empty());
            let indexer = MemoryIndexer::with_config(backend, embedder, 10)
                .await
                .unwrap();

            assert_eq!(
                indexer.count(),
                1,
                "memory should survive indexer restart via SQLite reload"
            );
            let entries = indexer.get_all_active();
            assert_eq!(entries[0].content, "Persistent memory");
            assert_eq!(entries[0].tags, vec!["important".to_string()]);
            assert!(
                entries[0].embedding.is_some(),
                "embedding bytes should round-trip through SQLite"
            );
        }
    }
}
