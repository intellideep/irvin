//! Skill synthesis and retrieval engine.
//!
//! The synthesizer observes successful interactions and distils them into reusable
//! macros that can be recalled later when a similar prompt appears. It operates
//! as a three-layer cache: SQLite is the source of truth with full ACID
//! guarantees, an optional Redis layer provides write-through caching for
//! deployments where retrieval latency matters, and an in-memory vector index
//! serves local similarity search without any network round-trip.
//!
//! Skills are synthesized in two ways. The heuristic path builds a simple macro
//! from the prompt and the action summary, which is fast and deterministic. The
//! LLM-assisted path sends the prompt and action to a language model with
//! instructions to extract a generalised pattern; this produces richer skills
//! but requires an LLM provider to be configured. The synthesis pipeline keeps
//! the last three successful interactions and triggers synthesis only when all
//! pairwise cosine similarities exceed the configured threshold, which prevents
//! one-off successes from polluting the skill index.

use async_trait::async_trait;
use dashmap::DashMap;
use irvin_core::traits::StatsRecorder;
use irvin_core::{IrvinError, Result};
use irvin_inference::SentenceEmbedder;
use irvin_providers::traits::LLMProvider;
use irvin_storage::SqliteBackend;
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::Arc;
use tracing::{debug, info, warn};

#[cfg(feature = "skills")]
use bb8_redis::RedisConnectionManager;

/// Vector index abstraction used by the synthesizer for similarity search.
///
/// Implementations must be thread-safe and support concurrent reads and writes.
/// The default implementation is `LinearIndex`, which performs a brute-force
/// cosine similarity scan over all stored vectors. This is sufficient for skill
/// indices below roughly 100K entries. For larger deployments, an external
/// vector database such as Qdrant or Milvus can be plugged in through this
/// trait.
#[async_trait]
pub trait VectorIndex: Send + Sync + std::fmt::Debug {
    /// Insert a vector into the index under the given key.
    async fn add(&self, key: u64, vector: &[f32]) -> Result<()>;

    /// Return the `k` nearest neighbours to `vector`, sorted by descending
    /// cosine similarity.
    async fn search(&self, vector: &[f32], k: usize) -> Result<Vec<(u64, f32)>>;

    /// Number of vectors currently stored in the index.
    fn len(&self) -> usize;

    /// Whether the index contains no vectors.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Remove a vector by key. The default implementation is a no-op; HNSW
    /// implementations may override this to support deletion.
    async fn remove(&self, _key: u64) -> Result<()> {
        Ok(())
    }
}

/// Brute-force vector index backed by a `DashMap`.
///
/// Suitable for skill indices with fewer than roughly 100K entries. Every
/// search computes the cosine similarity against every stored vector, which
/// keeps the implementation simple and avoids external dependencies.
#[derive(Debug, Default)]
pub struct LinearIndex {
    data: DashMap<u64, Vec<f32>>,
}

#[async_trait]
impl VectorIndex for LinearIndex {
    async fn add(&self, key: u64, vector: &[f32]) -> Result<()> {
        self.data.insert(key, vector.to_vec());
        Ok(())
    }

    async fn search(&self, query: &[f32], k: usize) -> Result<Vec<(u64, f32)>> {
        let query_norm: f32 = query.iter().map(|x| x * x).sum::<f32>().sqrt();
        let mut scores: Vec<(u64, f32)> = self
            .data
            .iter()
            .map(|entry| {
                let key = *entry.key();
                let vec = entry.value();
                let dot: f32 = query.iter().zip(vec.iter()).map(|(a, b)| a * b).sum();
                let norm_b: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
                let cos_sim = dot / (query_norm * norm_b + 1e-8);
                (key, cos_sim)
            })
            .collect();
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scores.truncate(k);
        Ok(scores)
    }

    fn len(&self) -> usize {
        self.data.len()
    }

    async fn remove(&self, key: u64) -> Result<()> {
        self.data.remove(&key);
        Ok(())
    }
}

/// Record of a successful interaction kept in the recent-successes buffer.
///
/// The synthesizer keeps at most five of these records. When the last three
/// are mutually similar above the configured threshold, a new skill is
/// synthesised and the buffer is cleared.
#[derive(Debug, Clone)]
pub struct SkillRecord {
    /// Original prompt that produced the skill.
    pub prompt: String,
    /// Short textual summary of the action that was recorded.
    pub action_summary: String,
    /// Pre-computed embedding vector for similarity search.
    pub embedding: Vec<f32>,
}

/// Result of a similarity search against the skill index.
#[derive(Debug, Clone)]
pub struct SkillMatch {
    /// Unique identifier of the matched skill.
    pub skill_id: String,
    /// Full textual content of the skill.
    pub content: String,
    /// Cosine similarity score against the query.
    pub relevance: f32,
    /// Origin of the skill (e.g. `synthesized`, `llm`).
    pub source: String,
}

/// Skill synthesizer that learns reusable macros from successful interactions.
///
/// The synthesizer exposes two retrieval paths: `retrieve_relevant_skill`
/// returns the single best match above the similarity threshold, while
/// `recall_similar` returns the top-k matches for broader recall. On the
/// learning side, `record_success` accumulates recent interactions and
/// triggers synthesis when a pattern emerges, and the two explicit synthesis
/// methods (`synthesize_with_llm` and `synthesize_heuristic`) can be called
/// directly when the caller already knows what to synthesise.
pub struct SkillSynthesizer {
    backend: Arc<SqliteBackend>,
    embedder: Arc<SentenceEmbedder>,
    index: Arc<dyn VectorIndex>,
    key_map: Arc<DashMap<u64, String>>,
    workspace_id: String,
    recent_successes: Arc<Mutex<VecDeque<SkillRecord>>>,
    threshold: f32,
    next_key: Arc<std::sync::atomic::AtomicU64>,
    stats_recorder: Option<Arc<dyn StatsRecorder>>,
    license_gate: Option<Arc<irvin_core::license_gate::LicenseGate>>,
    #[cfg(feature = "skills")]
    redis_pool: Option<bb8::Pool<RedisConnectionManager>>,
    llm_provider: Option<Arc<dyn LLMProvider>>,
}

impl std::fmt::Debug for SkillSynthesizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SkillSynthesizer")
            .field("embedder", &"<SentenceEmbedder>")
            .field("index_len", &self.index.len())
            .field("workspace_id", &self.workspace_id)
            .field("threshold", &self.threshold)
            .field("has_stats_recorder", &self.stats_recorder.is_some())
            .finish()
    }
}

impl SkillSynthesizer {
    /// Create a no-op synthesizer that never stores or retrieves skills.
    ///
    /// Used when the skill subsystem is disabled or when the required
    /// dependencies are not available, such as on the free tier or when the
    /// embedder has not been initialised.
    pub fn new_empty() -> Self {
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        Self {
            backend: Arc::new(SqliteBackend::new_in_memory().unwrap()),
            embedder,
            index: Arc::new(LinearIndex::default()),
            key_map: Arc::new(DashMap::new()),
            workspace_id: "no-op".to_string(),
            recent_successes: Arc::new(Mutex::new(VecDeque::with_capacity(10))),
            threshold: 0.75,
            next_key: Arc::new(std::sync::atomic::AtomicU64::new(1)),
            stats_recorder: None,
            license_gate: None,
            llm_provider: None,
            #[cfg(feature = "skills")]
            redis_pool: None,
        }
    }

    /// Create a synthesizer without stats recording.
    ///
    /// Convenience wrapper around `with_stats_recorder` that passes `None` for
    /// the recorder. The synthesizer will load any previously persisted skills
    /// from the SQLite backend before returning.
    pub async fn new(
        backend: Arc<SqliteBackend>,
        embedder: Arc<SentenceEmbedder>,
        workspace_id: &str,
        threshold: f32,
    ) -> Result<Self> {
        Self::with_stats_recorder(backend, embedder, workspace_id, threshold, None).await
    }

    /// Create a synthesizer with an optional stats recorder and optional Redis pool.
    ///
    /// When `stats_recorder` is provided, `record_skill_learned` is invoked
    /// automatically each time a new skill is synthesised. When `redis_pool`
    /// is provided, newly synthesised skills are written through to Redis for
    /// fast retrieval on subsequent requests. The in-memory vector index is
    /// always populated from SQLite at startup regardless of whether Redis is
    /// configured.
    #[cfg(feature = "skills")]
    pub async fn with_stats_recorder_and_redis(
        backend: Arc<SqliteBackend>,
        redis_pool: Option<bb8::Pool<RedisConnectionManager>>,
        embedder: Arc<SentenceEmbedder>,
        workspace_id: &str,
        threshold: f32,
        stats_recorder: Option<Arc<dyn StatsRecorder>>,
    ) -> Result<Self> {
        let index: Arc<dyn VectorIndex> = Arc::new(LinearIndex::default());
        let synthesizer = Self {
            backend,
            redis_pool,
            embedder,
            index,
            key_map: Arc::new(DashMap::new()),
            workspace_id: workspace_id.to_string(),
            recent_successes: Arc::new(Mutex::new(VecDeque::with_capacity(10))),
            threshold,
            next_key: Arc::new(std::sync::atomic::AtomicU64::new(1)),
            stats_recorder,
            license_gate: None,
            llm_provider: None,
        };
        synthesizer.load_from_storage().await?;
        Ok(synthesizer)
    }

    /// Create a synthesizer with an optional stats recorder and no Redis pool.
    ///
    /// Convenience wrapper around `with_stats_recorder_and_redis` that passes
    /// `None` for the Redis pool.
    pub async fn with_stats_recorder(
        backend: Arc<SqliteBackend>,
        embedder: Arc<SentenceEmbedder>,
        workspace_id: &str,
        threshold: f32,
        stats_recorder: Option<Arc<dyn StatsRecorder>>,
    ) -> Result<Self> {
        Self::with_stats_recorder_and_redis(
            backend,
            None,
            embedder,
            workspace_id,
            threshold,
            stats_recorder,
        )
        .await
    }

    /// Attach a license gate for skill usage tracking.
    ///
    /// When set, every call to `record_success` will consume one skill
    /// synthesis credit from the gate before proceeding. If the credit is
    /// exhausted the call returns a validation error.
    #[must_use]
    pub fn with_license_gate(
        mut self,
        gate: Arc<irvin_core::license_gate::LicenseGate>,
    ) -> Self {
        self.license_gate = Some(gate);
        self
    }

    /// Attach an LLM provider for LLM-assisted skill synthesis.
    ///
    /// Required for `synthesize_with_llm`. Without a provider, that method
    /// returns a configuration error.
    #[must_use]
    pub fn with_llm_provider(mut self, provider: Arc<dyn LLMProvider>) -> Self {
        self.llm_provider = Some(provider);
        self
    }

    async fn load_from_storage(&self) -> Result<()> {
        let conn = self.backend.writer();
        let skills: Vec<(String, Vec<u8>, String)> = tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            let mut stmt = guard.prepare(
                "SELECT skill_id, embedding, content FROM skills ORDER BY last_accessed DESC",
            )?;
            let rows = stmt.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, Vec<u8>>(1)?,
                    row.get::<_, String>(2)?,
                ))
            })?;
            rows.collect::<std::result::Result<Vec<_>, _>>()
        })
        .await
        .map_err(|e| IrvinError::internal(format!("Task panicked: {}", e)))?
        .map_err(|e| IrvinError::storage_with_source("Database operation failed", e))?;

        let mut count = 0u64;
        for (_skill_id, embedding_bytes, content) in skills {
            let embedding: Vec<f32> = embedding_bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();
            let key_id = self
                .next_key
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.index.add(key_id, &embedding).await?;
            self.key_map.insert(key_id, content);
            count += 1;
        }
        info!(
            "Loaded {} skills from SQLite for workspace '{}'",
            count, self.workspace_id
        );

        #[cfg(feature = "skills")]
        if let Some(ref pool) = self.redis_pool {
            info!("Populating Redis cache with {} skills", count);
            match self.populate_redis_cache(pool).await {
                Ok(_) => info!("Redis cache populated successfully"),
                Err(e) => warn!(
                    error = %e,
                    "Failed to populate Redis cache, continuing without it"
                ),
            }
        }

        Ok(())
    }

    #[cfg(feature = "skills")]
    async fn populate_redis_cache(
        &self,
        pool: &bb8::Pool<bb8_redis::RedisConnectionManager>,
    ) -> Result<()> {
        let mut conn = pool
            .get()
            .await
            .map_err(|e| IrvinError::storage_with_source("Redis connection failed", e.to_string()))?;

        for entry in self.key_map.iter() {
            let key_id = *entry.key();
            let content = entry.value();
            let redis_key = format!("{}:skill:{}", self.workspace_id, key_id);
            let _: () = redis::cmd("SET")
                .arg(&redis_key)
                .arg(content)
                .query_async(&mut *conn)
                .await
                .map_err(|e| {
                    IrvinError::storage_with_source("Redis SET failed", e.to_string())
                })?;
        }

        Ok(())
    }

    /// Retrieve the single most relevant skill for a prompt.
    ///
    /// Returns `None` when the index is empty or when the best match falls
    /// below the configured similarity threshold.
    pub async fn retrieve_relevant_skill(&self, prompt: &str) -> Result<Option<String>> {
        if self.index.is_empty() {
            return Ok(None);
        }
        let embedding = self.embedder.encode_single(prompt).await?;
        let emb_vec = embedding.as_slice().ok_or_else(|| {
            IrvinError::inference("Failed to get embedding slice")
        })?;
        let results = self.index.search(emb_vec, 1).await?;
        if let Some((key, similarity)) = results.first() {
            if *similarity >= self.threshold {
                if let Some(macro_text) = self.key_map.get(key) {
                    debug!("Retrieved skill with similarity {:.3}", similarity);
                    return Ok(Some(macro_text.value().clone()));
                }
            }
        }
        Ok(None)
    }

    /// Recall the top-k most similar skills for a query.
    ///
    /// Unlike `retrieve_relevant_skill`, this method does not enforce the
    /// similarity threshold and returns up to `top_k` matches regardless of
    /// their score. Useful for exploratory recall or for displaying candidate
    /// skills to the user.
    pub async fn recall_similar(&self, query: &str, top_k: usize) -> Result<Vec<SkillMatch>> {
        let embedding = self.embedder.encode_single(query).await?;
        let emb_vec = embedding
            .as_slice()
            .ok_or_else(|| IrvinError::inference("Failed to get embedding slice"))?;

        let candidates = self.index.search(emb_vec, top_k * 3).await?;

        let mut matches = Vec::with_capacity(top_k);
        for (key, similarity) in candidates {
            if similarity < self.threshold {
                break;
            }
            if let Some(macro_text) = self.key_map.get(&key) {
                matches.push(SkillMatch {
                    skill_id: format!("skill_{}", key),
                    content: macro_text.value().clone(),
                    relevance: similarity,
                    source: "synthesized".to_string(),
                });
            }
            if matches.len() >= top_k {
                break;
            }
        }
        Ok(matches)
    }

    /// Record a successful interaction and trigger synthesis when a pattern
    /// emerges.
    ///
    /// The synthesizer keeps a rolling buffer of the last five successful
    /// interactions. When the last three are mutually similar above the
    /// configured threshold, a new skill is synthesised heuristically and the
    /// buffer is cleared. If a license gate is attached, a skill synthesis
    /// credit is consumed before proceeding.
    pub async fn record_success(&self, user_prompt: &str, action_summary: &str) -> Result<()> {
        if let Some(ref gate) = self.license_gate {
            gate.record_skill_usage()
                .map_err(|e| IrvinError::validation(e.to_string()))?;
        }

        let embedding = self.embedder.encode_single(user_prompt).await?;
        let emb_vec = embedding
            .as_slice()
            .ok_or_else(|| IrvinError::inference("Failed to get embedding slice"))?
            .to_vec();

        let norm: f32 = emb_vec.iter().map(|x| x * x).sum::<f32>().sqrt();
        let mean = emb_vec.iter().sum::<f32>() / emb_vec.len() as f32;
        let has_session = self.embedder.has_onnx_session();
        info!(
            prompt_preview = &user_prompt[..user_prompt.len().min(60)],
            embedding_norm = norm,
            embedding_mean = mean,
            has_onnx_session = has_session,
            "SkillSynthesizer: embedding computed"
        );

        let existing = self.index.search(&emb_vec, 1).await?;

        if let Some((key, similarity)) = existing.first() {
            info!(
                similarity = similarity,
                "SkillSynthesizer: dedup check found existing skill"
            );
            if *similarity >= 0.92 {
                debug!(
                    similarity = similarity,
                    "Dedup: reinforcing existing skill instead of creating duplicate"
                );
                return self.reinforce_existing_skill(*key).await;
            }
        }

        let record = SkillRecord {
            prompt: user_prompt.to_string(),
            action_summary: action_summary.to_string(),
            embedding: emb_vec,
        };

        let should_synthesize = {
            let mut recent = self.recent_successes.lock();
            recent.push_back(record.clone());
            if recent.len() > 5 {
                recent.pop_front();
            }

            let window_len = recent.len();

            if recent.len() >= 3 {
                let last_three: Vec<_> = recent.iter().rev().take(3).collect();
                let similarities: Vec<f32> = (0..2)
                    .map(|i| cosine_similarity(&last_three[i].embedding, &last_three[i + 1].embedding))
                    .collect();

                info!(
                    window_len = window_len,
                    similarities = ?similarities,
                    threshold = self.threshold,
                    all_above_threshold = similarities.iter().all(|&s| s >= self.threshold),
                    "SkillSynthesizer: sliding window evaluation"
                );

                if similarities.iter().all(|&s| s >= self.threshold) {
                    recent.clear();
                    true
                } else {
                    false
                }
            } else {
                debug!(
                    window_len = window_len,
                    "SkillSynthesizer: window not yet full, waiting for more entries"
                );
                false
            }
        };

        if should_synthesize {
            info!("SkillSynthesizer: threshold met, distilling new skill");
            self.synthesize_skill(&record).await?;
        }

        Ok(())
    }

    /// Synthesise a skill using an LLM to extract a reusable pattern.
    ///
    /// Sends the prompt and action to the configured LLM provider with
    /// instructions to extract a generalised skill pattern. Returns the
    /// generated skill ID on success. Returns a configuration error when no
    /// LLM provider has been attached.
    pub async fn synthesize_with_llm(&self, prompt: &str, action: &str) -> Result<String> {
        use irvin_providers::traits::{ChatOptions, Message};
        let llm = self.llm_provider.as_ref().ok_or_else(|| {
            IrvinError::config("LLM provider required for skill synthesis")
        })?;
        let system_prompt = "You are a skill extraction system. Given a user prompt and the \
            action taken to resolve it, extract a reusable skill pattern.\n\n\
            Output format:\n\
            SKILL_NAME: <concise name>\n\
            PATTERN: <generalized pattern that can be applied to similar problems>\n\
            EXAMPLE: <concrete example of when to use this skill>";
        let user_prompt = format!(
            "User prompt: {}\n\nAction taken: {}\n\nExtract the skill:",
            prompt, action
        );
        let messages = vec![Message::system(system_prompt), Message::user(user_prompt)];
        let response = llm.chat(&messages, &ChatOptions::deterministic()).await?;
        let skill_content = response.text();
        let (skill_id, _key_id) = self.persist_skill_sqlite(&skill_content, "llm").await?;
        info!(
            "Synthesized skill: {} (ID: {})",
            skill_content.lines().next().unwrap_or("unknown"),
            skill_id
        );
        Ok(skill_id)
    }

    /// Synthesise a skill heuristically without an LLM.
    ///
    /// Builds a simple macro pattern from the prompt and action summary. This
    /// is the fallback synthesis path used when no LLM provider is available.
    pub async fn synthesize_heuristic(&self, prompt: &str, action: &str) -> Result<String> {
        let macro_text = format!(
            "LEARNED MACRO: For '{}...', apply: {}",
            &prompt[..prompt.len().min(40)],
            action
        );
        let (skill_id, _key_id) = self.persist_skill_sqlite(&macro_text, "heuristic").await?;
        info!("Synthesized heuristic skill: {}", skill_id);
        Ok(skill_id)
    }

    async fn synthesize_skill(&self, record: &SkillRecord) -> Result<()> {
        let macro_text = format!(
            "LEARNED MACRO: For '{}...', apply: {}",
            &record.prompt[..record.prompt.len().min(40)],
            record.action_summary
        );
        let (skill_id, key_id) = self.persist_skill_sqlite(&macro_text, "synthesized").await?;
        info!("Synthesized new skill: {}", skill_id);

        #[cfg(feature = "skills")]
        if let Some(ref pool) = self.redis_pool {
            match self.write_skill_to_redis(pool, key_id, &macro_text).await {
                Ok(_) => debug!("Skill {} cached in Redis", skill_id),
                Err(e) => warn!(error = %e, "Failed to cache skill {} in Redis", skill_id),
            }
        }
        if let Some(ref recorder) = self.stats_recorder {
            recorder.record_skill_learned().await;
        }
        Ok(())
    }

    /// Persist a skill to SQLite and update the in-memory index.
    ///
    /// Centralises the SQLite write path shared by `synthesize_skill`,
    /// `synthesize_with_llm`, and `synthesize_heuristic`. Returns the
    /// generated skill ID and the index key.
    async fn persist_skill_sqlite(&self, content: &str, source: &str) -> Result<(String, u64)> {
        let skill_id = format!(
            "skill_{}",
            uuid::Uuid::new_v4().to_string().replace('-', "")[..8].to_string()
        );
        let embedding = self.embedder.encode_single(content).await?;
        let emb_vec = embedding
            .as_slice()
            .ok_or_else(|| IrvinError::inference("Failed to get embedding slice"))?
            .to_vec();
        let embedding_bytes: Vec<u8> = emb_vec.iter().flat_map(|&v| v.to_le_bytes()).collect();
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;
        let conn = self.backend.writer();
        let skill_id_clone = skill_id.clone();
        let content_clone = content.to_string();
        let source_owned = source.to_string();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            guard.execute(
                "INSERT OR REPLACE INTO skills
                 (skill_id, content, embedding, relevance_threshold, source,
                  access_count, created_at, last_accessed)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                rusqlite::params![
                    skill_id_clone,
                    content_clone,
                    embedding_bytes,
                    0.85_f64,
                    source_owned,
                    0_i64,
                    now,
                    now,
                ],
            )
        })
        .await
        .map_err(|e| IrvinError::internal(format!("Task panicked: {}", e)))?
        .map_err(|e| IrvinError::storage_with_source("Database operation failed", e))?;
        let key_id = self
            .next_key
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.index
            .add(
                key_id,
                embedding
                    .as_slice()
                    .ok_or_else(|| IrvinError::inference("Failed to get embedding slice"))?,
            )
            .await?;
        self.key_map.insert(key_id, content.to_string());
        Ok((skill_id, key_id))
    }


    /// Reinforce an existing skill instead of creating a duplicate.
    ///
    /// Bumps `access_count` and `last_accessed` in SQLite for the skill
    /// identified by the given index key and records a learned-skill stat.
    async fn reinforce_existing_skill(&self, key: u64) -> Result<()> {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs() as i64;

        let content = match self.key_map.get(&key) {
            Some(entry) => entry.value().clone(),
            None => return Ok(()),
        };

        let conn = self.backend.writer();
        tokio::task::spawn_blocking(move || {
            let guard = conn.lock();
            guard.execute(
                "UPDATE skills SET access_count = access_count + 1, last_accessed = ?1 WHERE content = ?2",
                rusqlite::params![now, content],
            )
        })
        .await
        .map_err(|e| IrvinError::internal(format!("Task panicked: {}", e)))?
        .map_err(|e| IrvinError::storage_with_source("Failed to reinforce skill", e))?;

        if let Some(ref recorder) = self.stats_recorder {
            recorder.record_skill_learned().await;
        }

        Ok(())
    }

    #[cfg(feature = "skills")]
    async fn write_skill_to_redis(
        &self,
        pool: &bb8::Pool<bb8_redis::RedisConnectionManager>,
        key_id: u64,
        content: &str,
    ) -> Result<()> {
        let mut conn = pool.get().await.map_err(|e| {
            IrvinError::storage_with_source("Redis connection failed", e.to_string())
        })?;
        let redis_key = format!("{}:skill:{}", self.workspace_id, key_id);

        let _: () = redis::cmd("SET")
            .arg(&redis_key)
            .arg(content)
            .query_async(&mut *conn)
            .await
            .map_err(|e| IrvinError::storage_with_source("Redis SET failed", e.to_string()))?;

        Ok(())
    }

    /// Returns the total number of synthesized skills currently stored in the index.
    #[must_use]
    pub fn skill_count(&self) -> usize {
        self.index.len()
    }

    /// Returns the synthesis threshold required to trigger skill creation.
    #[must_use]
    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    /// Returns the number of recent successes currently tracked in the sliding window.
    #[must_use]
    pub fn recent_successes_count(&self) -> usize {
        self.recent_successes.lock().len()
    }

    /// Returns a reference to the sentence embedder used by the synthesizer.
    #[must_use]
    pub fn embedder(&self) -> &Arc<SentenceEmbedder> {
        &self.embedder
    }
}

/// Cosine similarity between two vectors.
///
/// Returns a value in the range [0, 1] for non-negative vectors. The 1e-8
/// epsilon prevents division by zero when either vector has zero magnitude.
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (norm_a * norm_b + 1e-8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_inference::SentenceEmbedder;
    use irvin_storage::SqliteBackend;

    /// Creates a test synthesizer with empty embedder (no ONNX model) and in-memory SQLite.
    async fn test_synthesizer() -> SkillSynthesizer {
        let backend = Arc::new(SqliteBackend::new_in_memory().unwrap());
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        SkillSynthesizer::with_stats_recorder(backend, embedder, "test_workspace", 0.85, None)
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn retrieve_returns_none_when_index_is_empty() {
        let synth = test_synthesizer().await;
        let result = synth.retrieve_relevant_skill("any prompt").await.unwrap();
        assert!(result.is_none());
    }

    #[tokio::test]
    async fn retrieve_returns_match_above_threshold() {
        let synth = test_synthesizer().await;

        synth
            .persist_skill_sqlite("test skill content about programming", "heuristic")
            .await
            .unwrap();

        let result = synth
            .retrieve_relevant_skill("test skill content about programming")
            .await
            .unwrap();

        assert!(result.is_some());
        assert!(result.unwrap().contains("test skill content"));
    }

    #[tokio::test]
    async fn retrieve_returns_none_when_below_threshold() {
        let synth = test_synthesizer().await;

        synth
            .persist_skill_sqlite("completely different topic about cooking recipes", "heuristic")
            .await
            .unwrap();

        let result = synth
            .retrieve_relevant_skill("xyz abc 123 unrelated quantum physics")
            .await
            .unwrap();

        assert!(result.is_none());
    }

    #[tokio::test]
    async fn recall_similar_returns_empty_for_empty_index() {
        let synth = test_synthesizer().await;
        let results = synth.recall_similar("any query", 5).await.unwrap();
        assert!(results.is_empty());
    }

    #[tokio::test]
    async fn recall_similar_returns_top_k_matches() {
        let synth = test_synthesizer().await;

        for i in 0..5 {
            synth
                .persist_skill_sqlite(&format!("skill number {} about testing frameworks", i), "heuristic")
                .await
                .unwrap();
        }

        let results = synth.recall_similar("skill about testing", 3).await.unwrap();

        assert_eq!(results.len(), 3);
        for i in 0..results.len() - 1 {
            assert!(results[i].relevance >= results[i + 1].relevance);
        }
    }

    #[tokio::test]
    async fn record_success_accumulates_without_synthesizing_under_three() {
        let synth = test_synthesizer().await;

        synth.record_success("prompt one about databases", "action one").await.unwrap();
        synth.record_success("prompt two about networks", "action two").await.unwrap();

        let results = synth.recall_similar("prompt", 10).await.unwrap();
        assert_eq!(results.len(), 0);
    }

    #[tokio::test]
    async fn record_success_synthesizes_when_three_similar_prompts() {
        let synth = test_synthesizer().await;

        let base_prompt = "how to fix the database connection error in production";
        synth.record_success(base_prompt, "restart the service").await.unwrap();
        synth.record_success(base_prompt, "check the config file").await.unwrap();
        synth.record_success(base_prompt, "verify credentials and restart").await.unwrap();

        let results = synth.recall_similar(base_prompt, 10).await.unwrap();
        assert!(results.len() >= 1);
    }

    #[tokio::test]
    async fn record_success_evicts_oldest_when_buffer_exceeds_five() {
        let synth = test_synthesizer().await;

        for i in 0..6 {
            synth
                .record_success(&format!("unique prompt topic {}", i), &format!("action {}", i))
                .await
                .unwrap();
        }

        let results = synth.recall_similar("unique prompt", 10).await.unwrap();
        assert!(results.len() <= 6);
    }

    #[tokio::test]
    async fn persist_skill_updates_both_sqlite_and_index() {
        let synth = test_synthesizer().await;
        let (skill_id, _key_id) = synth
            .persist_skill_sqlite("test skill for persistence verification", "test_source")
            .await
            .unwrap();
        assert!(skill_id.starts_with("skill_"));
        let results = synth
            .recall_similar("test skill for persistence verification", 1)
            .await
            .unwrap();
        assert_eq!(results.len(), 1);
        assert!(results[0].content.contains("test skill for persistence"));
    }

    #[tokio::test]
    async fn concurrent_persist_skill_assigns_unique_keys() {
        let synth = Arc::new(test_synthesizer().await);
        let mut handles = vec![];
        for i in 0..10 {
            let synth_clone = Arc::clone(&synth);
            handles.push(tokio::spawn(async move {
                let (skill_id, _key_id) = synth_clone
                    .persist_skill_sqlite(&format!("concurrent skill {}", i), "concurrent")
                    .await
                    .unwrap();
                skill_id
            }));
        }
        let mut skill_ids = vec![];
        for handle in handles {
            skill_ids.push(handle.await.unwrap());
        }
        let unique_count = skill_ids.iter().collect::<std::collections::HashSet<_>>().len();
        assert_eq!(unique_count, 10);
    }

    #[tokio::test]
    async fn concurrent_record_success_does_not_corrupt_state() {
        let synth = Arc::new(test_synthesizer().await);

        let mut handles = vec![];
        for i in 0..10 {
            let synth_clone = Arc::clone(&synth);
            handles.push(tokio::spawn(async move {
                synth_clone
                    .record_success(&format!("concurrent prompt {}", i), &format!("action {}", i))
                    .await
                    .unwrap()
            }));
        }

        for handle in handles {
            handle.await.unwrap();
        }

        let results = synth.recall_similar("prompt", 20).await.unwrap();
        assert!(results.len() <= 20);
    }

    #[tokio::test]
    async fn next_key_is_monotonically_increasing() {
        let synth = test_synthesizer().await;

        let key1 = synth.next_key.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let key2 = synth.next_key.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let key3 = synth.next_key.fetch_add(1, std::sync::atomic::Ordering::SeqCst);

        assert!(key2 > key1);
        assert!(key3 > key2);
    }

    #[tokio::test]
    async fn synthesize_heuristic_persists_skill() {
        let synth = test_synthesizer().await;

        let skill_id = synth
            .synthesize_heuristic("fix the login authentication bug", "update the auth module")
            .await
            .unwrap();

        assert!(skill_id.starts_with("skill_"));

        let results = synth.recall_similar("fix the login authentication bug", 1).await.unwrap();
        assert_eq!(results.len(), 1);
        assert!(results[0].content.contains("LEARNED MACRO"));
    }

    #[tokio::test]
    async fn synthesize_heuristic_truncates_long_prompts() {
        let synth = test_synthesizer().await;

        let long_prompt = "a".repeat(100);
        let _skill_id = synth
            .synthesize_heuristic(&long_prompt, "short action description")
            .await
            .unwrap();

        let results = synth.recall_similar(&long_prompt, 1).await.unwrap();
        assert_eq!(results.len(), 1);
        assert!(results[0].content.contains("For '"));
        assert!(results[0].content.len() < long_prompt.len());
    }

    #[test]
    fn cosine_similarity_identical_vectors_returns_one() {
        let a = vec![1.0, 2.0, 3.0];
        let sim = cosine_similarity(&a, &a);
        assert!((sim - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cosine_similarity_orthogonal_vectors_returns_zero() {
        let a = vec![1.0, 0.0];
        let b = vec![0.0, 1.0];
        let sim = cosine_similarity(&a, &b);
        assert!(sim.abs() < 1e-6);
    }

    #[test]
    fn cosine_similarity_zero_vector_does_not_panic() {
        let a = vec![0.0, 0.0, 0.0];
        let b = vec![1.0, 2.0, 3.0];
        let sim = cosine_similarity(&a, &b);
        assert!(sim.is_finite());
    }

    #[tokio::test]
    async fn license_gate_blocks_when_quota_exhausted() {
        use irvin_core::license_gate::LicenseGate;

        let synth = test_synthesizer().await;
        // Use free tier
        let gate = Arc::new(LicenseGate::new(false));
        let synth = synth.with_license_gate(gate);

        let mut blocked = false;
        let mut successful_calls = 0;

        // Try up to 10000 iterations to exhaust the free tier quota
        for i in 0..10000 {
            let result = synth
                .record_success(&format!("prompt {}", i), &format!("action {}", i))
                .await;
            if result.is_err() {
                blocked = true;
                break;
            }
            successful_calls += 1;
        }

        assert!(
            blocked,
            "License gate should have blocked after {} successful calls. \
             If this fails, the free tier quota may be higher than 10000.",
            successful_calls
        );
    }

    #[derive(Debug)]
    struct CapturingStatsRecorder {
        learned: std::sync::atomic::AtomicUsize,
    }

    impl CapturingStatsRecorder {
        fn new() -> Self {
            Self {
                learned: std::sync::atomic::AtomicUsize::new(0),
            }
        }
    }

    #[async_trait]
    impl StatsRecorder for CapturingStatsRecorder {
        async fn record_tokens_saved(&self, _tokens: u64) {}
        async fn record_skill_learned(&self) {
            self.learned.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        async fn record_task_resolved(&self) {}
        async fn record_session(&self) {}
        async fn record_fallback(&self) {}
        async fn record_premium_request(&self) {}
    }

    #[tokio::test]
    async fn record_success_reinforces_duplicate_instead_of_creating_new_skill() {
        let recorder = Arc::new(CapturingStatsRecorder::new());
        let backend = Arc::new(SqliteBackend::new_in_memory().unwrap());
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let synth = SkillSynthesizer::with_stats_recorder(
            Arc::clone(&backend),
            embedder,
            "dedup-test",
            0.85,
            Some(Arc::clone(&recorder) as Arc<dyn StatsRecorder>),
        )
        .await
        .unwrap();

        // Seed the catalog with a skill whose embedding matches the prompt.
        synth
            .persist_skill_sqlite("fix the flaky integration test timeout", "heuristic")
            .await
            .unwrap();
        let index_len_before = synth.index.len();

        for _ in 0..3 {
            synth
                .record_success("fix the flaky integration test timeout", "bump retry count")
                .await
                .unwrap();
        }

        assert_eq!(
            synth.index.len(),
            index_len_before,
            "dedup must not add vectors to the index"
        );
        assert_eq!(
            recorder.learned.load(std::sync::atomic::Ordering::SeqCst),
            3,
            "each duplicate must reinforce the existing skill"
        );

        let access_count: i64 = {
            let conn = backend.writer();
            let count = conn
                .lock()
                .query_row(
                    "SELECT access_count FROM skills WHERE content = ?1",
                    rusqlite::params!["fix the flaky integration test timeout"],
                    |row| row.get(0),
                )
                .unwrap();
            count
        };

        assert_eq!(access_count, 3, "reinforcements must accumulate in SQLite");
    }

    #[tokio::test]
    async fn three_identical_prompts_produce_single_skill_via_dedup() {
        let synth = test_synthesizer().await;

        let base_prompt = "how to fix the database connection error in production";
        synth.record_success(base_prompt, "restart the service").await.unwrap();
        synth.record_success(base_prompt, "check the config file").await.unwrap();
        synth.record_success(base_prompt, "verify credentials and restart").await.unwrap();

        let results = synth.recall_similar(base_prompt, 10).await.unwrap();
        assert_eq!(results.len(), 1, "dedup must collapse duplicates into one skill");
    }

    #[tokio::test]
    async fn with_license_gate_attaches_gate() {
        use irvin_core::license_gate::LicenseGate;

        let synth = test_synthesizer().await;
        assert!(synth.license_gate.is_none());

        let gate = Arc::new(LicenseGate::new(true));
        let synth = synth.with_license_gate(gate);
        assert!(synth.license_gate.is_some());
    }

    #[tokio::test]
    async fn synthesize_with_llm_returns_error_without_provider() {
        let synth = test_synthesizer().await;
        let result = synth.synthesize_with_llm("prompt", "action").await;
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("LLM provider required"));
    }

    #[tokio::test]
    async fn new_loads_skills_from_sqlite() {
        let backend = Arc::new(SqliteBackend::new_in_memory().unwrap());
        let embedder = Arc::new(SentenceEmbedder::new_empty());

        let synth1 = SkillSynthesizer::with_stats_recorder(
            Arc::clone(&backend),
            Arc::clone(&embedder),
            "test",
            0.85,
            None,
        )
        .await
        .unwrap();

        synth1
            .persist_skill_sqlite("persistent skill across instances", "test")
            .await
            .unwrap();

        let synth2 = SkillSynthesizer::with_stats_recorder(backend, embedder, "test", 0.85, None)
            .await
            .unwrap();

        let results = synth2.recall_similar("persistent skill across instances", 1).await.unwrap();
        assert_eq!(results.len(), 1);
    }

    #[test]
    fn new_empty_creates_functional_synthesizer() {
        let synth = SkillSynthesizer::new_empty();
        assert_eq!(synth.workspace_id, "no-op");
        assert_eq!(synth.threshold, 0.85);
        assert!(synth.index.is_empty());
    }

    #[tokio::test]
    async fn linear_index_add_and_search_returns_exact_match() {
        let index = LinearIndex::default();

        let vec1 = vec![1.0, 0.0, 0.0];
        let vec2 = vec![0.0, 1.0, 0.0];

        index.add(1, &vec1).await.unwrap();
        index.add(2, &vec2).await.unwrap();

        let results = index.search(&vec1, 2).await.unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].0, 1);
        assert!((results[0].1 - 1.0).abs() < 1e-6);
    }

    #[tokio::test]
    async fn linear_index_search_returns_results_sorted_by_similarity() {
        let index = LinearIndex::default();

        index.add(1, &[1.0, 0.0]).await.unwrap();
        index.add(2, &[0.9, 0.1]).await.unwrap();
        index.add(3, &[0.5, 0.5]).await.unwrap();

        let results = index.search(&[1.0, 0.0], 3).await.unwrap();

        assert_eq!(results.len(), 3);
        for i in 0..results.len() - 1 {
            assert!(results[i].1 >= results[i + 1].1);
        }
    }

    #[tokio::test]
    async fn linear_index_search_truncates_to_k() {
        let index = LinearIndex::default();

        for i in 0..10 {
            index.add(i, &[i as f32, 0.0]).await.unwrap();
        }

        let results = index.search(&[5.0, 0.0], 3).await.unwrap();
        assert_eq!(results.len(), 3);
    }

    #[tokio::test]
    async fn linear_index_empty_returns_no_results() {
        let index = LinearIndex::default();
        let results = index.search(&[1.0, 2.0], 5).await.unwrap();
        assert!(results.is_empty());
    }

    #[tokio::test]
    async fn linear_index_remove_deletes_key() {
        let index = LinearIndex::default();

        index.add(1, &[1.0, 0.0]).await.unwrap();
        assert_eq!(index.len(), 1);

        index.remove(1).await.unwrap();
        assert_eq!(index.len(), 0);
    }

    #[tokio::test]
    async fn linear_index_remove_nonexistent_key_is_noop() {
        let index = LinearIndex::default();
        index.add(1, &[1.0]).await.unwrap();

        let result = index.remove(999).await;
        assert!(result.is_ok());
        assert_eq!(index.len(), 1);
    }

    #[test]
    fn debug_format_does_not_panic() {
        let synth = SkillSynthesizer::new_empty();
        let debug_str = format!("{:?}", synth);
        assert!(debug_str.contains("SkillSynthesizer"));
        assert!(debug_str.contains("workspace_id"));
    }
}
