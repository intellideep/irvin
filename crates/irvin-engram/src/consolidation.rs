//! Memory consolidation engine for the Irvin biological memory system.
//!
//! This module implements the sleep cycle that transforms raw episodic
//! memories into abstract semantic knowledge. The consolidation engine
//! scans recent episodic entries, clusters them based on semantic
//! similarity using cosine distance, and generates unified semantic
//! summaries. When the llm-summary feature is enabled, a language model
//! is invoked to produce high-quality, abstract pattern descriptions;
//! otherwise, the engine falls back to an extractive or concatenation
//! strategy.
//!
//! Beyond clustering, the engine manages the biological lifecycle of
//! memories. It reinforces emotionally significant entries by boosting
//! their importance and slowing their decay rate. It applies
//! Ebbinghaus-style decay to older memories, gradually reducing their
//! importance over time. Finally, it prunes memories that fall below
//! the minimum importance threshold and have not been accessed recently,
//! keeping the memory store efficient and biologically plausible.
//!
//! The primary entry point is the ConsolidationEngine, which is
//! configured via ConsolidationConfig. The engine operates on an
//! EngramStore and can be scoped to a specific agent identifier,
//! ensuring that consolidation cycles respect agent isolation
//! boundaries when running in a multi-agent swarm. A
//! ConsolidationReport is returned after each cycle, detailing the
//! number of memories processed, created, decayed, and pruned.
use crate::error::{EngramError, Result};
use crate::store::EngramStore;
use crate::types::{Engram, MemoryType};
use chrono::{Duration, Utc};
use std::sync::Arc;
use uuid::Uuid;

use tracing::{debug, info};
#[cfg(any(feature = "llm-summary", test))]
use tracing::warn;

#[cfg(feature = "llm-summary")]
use irvin_providers::traits::{ChatOptions, LLMProvider, Message as LlmMessage, Role};

/// Configuration for the memory consolidation cycle.
///
/// The consolidation engine periodically scans episodic memories and groups
/// them into semantic memories based on similarity. This structure controls
/// the thresholds and limits for that process, including how old memories
/// can be before they are considered for consolidation, how similar they
/// must be to form a cluster, and when to prune forgotten memories.
#[derive(Debug, Clone)]
pub struct ConsolidationConfig {
    /// Minimum number of memories required to form a semantic cluster.
    pub min_cluster_size: usize,
    /// Cosine similarity threshold above which two memories are considered
    /// similar enough to be clustered together.
    pub similarity_threshold: f32,
    /// Maximum age in hours for an episodic memory to be considered during
    /// a consolidation cycle.
    pub max_age_hours: u64,
    /// Minimum importance a memory must have to avoid being pruned.
    pub min_importance_threshold: f32,
    /// Maximum number of days since a memory was last accessed before it
    /// becomes eligible for pruning.
    pub max_days_since_access: i64,
    /// Absolute valence threshold above which a memory is considered
    /// emotionally significant and receives an importance boost.
    pub emotional_valence_threshold: f32,
    /// Amount by which the importance of an emotionally significant
    /// memory is increased during reinforcement.
    pub emotional_importance_boost: f32,
    /// Whether to apply Ebbinghaus-style decay to memories during the
    /// consolidation cycle.
    pub apply_decay: bool,
    /// Whether to prune memories that fall below the importance and
    /// recency thresholds.
    pub enable_pruning: bool,
    /// Expected interval in hours between automatic consolidation cycles.
    pub cycle_interval_hours: u64,

    #[cfg(feature = "llm-summary")]
    /// Maximum number of tokens to generate when asking the LLM to
    /// summarize a cluster of memories.
    pub llm_summary_max_tokens: usize,
    #[cfg(feature = "llm-summary")]
    /// Temperature used for the LLM summary generation.
    pub llm_summary_temperature: f32,
    #[cfg(feature = "llm-summary")]
    /// Timeout in milliseconds for the LLM summary request.
    pub llm_summary_timeout_ms: u64,
    #[cfg(feature = "llm-summary")]
    /// Whether to fall back to a simple concatenation of memories if the
    /// LLM summary generation fails or times out.
    pub fallback_to_concatenation: bool,
}

impl Default for ConsolidationConfig {
    fn default() -> Self {
        Self {
            min_cluster_size: 3,
            similarity_threshold: 0.75,
            max_age_hours: 48,
            min_importance_threshold: 0.1,
            max_days_since_access: 30,
            emotional_valence_threshold: 0.5,
            emotional_importance_boost: 0.1,
            apply_decay: true,
            enable_pruning: true,
            cycle_interval_hours: 6,
            #[cfg(feature = "llm-summary")]
            llm_summary_max_tokens: 256,
            #[cfg(feature = "llm-summary")]
            llm_summary_temperature: 0.2,
            #[cfg(feature = "llm-summary")]
            llm_summary_timeout_ms: 10_000,
            #[cfg(feature = "llm-summary")]
            fallback_to_concatenation: true,
        }
    }
}

/// Summary of a completed consolidation cycle.
///
/// Contains counters for the various operations performed during the cycle,
/// such as how many episodic memories were processed, how many semantic
/// memories were created, and how many were decayed or pruned.
#[derive(Debug, Clone)]
pub struct ConsolidationReport {
    /// Number of episodic memories scanned and evaluated during this cycle.
    pub episodic_processed: usize,
    /// Number of new semantic memories created from clustered episodic memories.
    pub semantic_created: usize,
    /// Number of existing memories that had their decay rate increased.
    pub decayed: usize,
    /// Number of low-importance memories that were pruned from the store.
    pub pruned: usize,
    /// Number of emotionally significant memories that received an importance boost.
    pub emotional_reinforced: usize,
    /// Total wall-clock time the consolidation cycle took to complete, in milliseconds.
    pub duration_ms: u64,
    /// Exact UTC timestamp when the consolidation cycle finished.
    pub completed_at: chrono::DateTime<Utc>,
}

/// Internal representation of a group of similar memories that will be
/// consolidated into a single semantic memory.
#[derive(Debug, Clone)]
struct MemoryCluster {
    /// Representative engram (centroid)
    pub centroid: Engram,
    /// All engrams in this cluster
    pub members: Vec<Engram>,
}

/// Engine responsible for the periodic consolidation of episodic memories
/// into semantic memories.
///
/// The engine scans the store for recent episodic memories, clusters them
/// by cosine similarity, and generates abstract semantic summaries. It also
/// applies decay to existing memories and prunes those that are no longer
/// relevant. When the llm-summary feature is enabled, it can optionally
/// use a language model to generate higher quality summaries.
#[derive(Debug)]
pub struct ConsolidationEngine {
    store: Arc<EngramStore>,
    config: ConsolidationConfig,
    #[cfg(feature = "llm-summary")]
    llm_provider: Option<Arc<dyn LLMProvider>>,
}

impl ConsolidationEngine {
    /// Creates a new consolidation engine with an optional LLM provider for
   /// generating high-quality semantic summaries.
    #[cfg(feature = "llm-summary")]
    pub fn new(
        store: Arc<EngramStore>,
        config: ConsolidationConfig,
        llm_provider: Option<Arc<dyn LLMProvider>>,
    ) -> Self {
        Self {
            store,
            config,
            llm_provider,
        }
    }

    /// Creates a new consolidation engine that relies on extractive or
    /// concatenation fallbacks for semantic summaries.
    #[cfg(not(feature = "llm-summary"))]
    pub fn new(store: Arc<EngramStore>, config: ConsolidationConfig) -> Self {
        Self { store, config }
    }

    /// Runs a full consolidation cycle across all active memories in the store.
    pub async fn sleep_cycle(&self) -> Result<ConsolidationReport> {
        self.sleep_cycle_for_agent(None).await
    }

    /// Runs a consolidation cycle scoped to a specific agent identifier,
    /// ensuring that memory isolation boundaries are respected.
    pub async fn sleep_cycle_for_agent(&self, agent_id: Option<&str>) -> Result<ConsolidationReport> {
        let start = std::time::Instant::now();
        info!(agent_id = ?agent_id, "Starting consolidation cycle");

        let episodic_memories = self.scan_episodic_memories(agent_id).await?;
        let episodic_count = episodic_memories.len();

        if episodic_count == 0 {
            info!(agent_id = ?agent_id, "No episodic memories to consolidate");
            return Ok(ConsolidationReport {
                episodic_processed: 0,
                semantic_created: 0,
                decayed: 0,
                pruned: 0,
                emotional_reinforced: 0,
                duration_ms: start.elapsed().as_millis() as u64,
                completed_at: Utc::now(),
            });
        }

        debug!(count = episodic_count, agent_id = ?agent_id, "Found episodic memories for consolidation");

        let clusters = self.cluster_memories(&episodic_memories).await?;
        debug!(cluster_count = clusters.len(), "Created memory clusters");

        let semantic_created = self.create_semantic_memories(&clusters).await?;
        info!(created = semantic_created, "Created semantic memories");

        let emotional_reinforced = self.reinforce_emotional_memories(&episodic_memories).await?;
        debug!(reinforced = emotional_reinforced, "Reinforced emotional memories");

        let memories_decayed = if self.config.apply_decay {
            self.apply_decay(agent_id).await?
        } else {
            0
        };
        debug!(decayed = memories_decayed, "Applied decay to memories");

        let memories_pruned = if self.config.enable_pruning {
            self.prune_memories(agent_id).await?
        } else {
            0
        };
        debug!(pruned = memories_pruned, "Pruned low-importance memories");

        let duration_ms = start.elapsed().as_millis() as u64;
        info!(
            agent_id = ?agent_id,
            episodic_processed = episodic_count,
            semantic_created = semantic_created,
            decayed = memories_decayed,
            pruned = memories_pruned,
            emotional_reinforced = emotional_reinforced,
            duration_ms = duration_ms,
            "Consolidation cycle completed"
        );

        Ok(ConsolidationReport {
            episodic_processed: episodic_count,
            semantic_created,
            decayed: memories_decayed,
            pruned: memories_pruned,
            emotional_reinforced,
            duration_ms,
            completed_at: Utc::now(),
        })
    }

    async fn scan_episodic_memories(&self, agent_id: Option<&str>) -> Result<Vec<Engram>> {
        let cutoff_time = Utc::now() - Duration::hours(self.config.max_age_hours as i64);
        let all_memories = match agent_id {
            Some(aid) => self.store.get_all_active_scoped(Some(aid)).await?,
            None => self.store.get_all_active().await?,
        };

        let episodic: Vec<Engram> = all_memories
            .into_iter()
            .filter(|e| {
                e.biological.memory_type == MemoryType::Episodic
                    && !e.consolidation.consolidated
                    && e.metadata.created_at > cutoff_time
            })
            .collect();

        Ok(episodic)
    }

    async fn cluster_memories(&self, memories: &[Engram]) -> Result<Vec<MemoryCluster>> {
        if memories.is_empty() {
            return Ok(vec![]);
        }

        let mut clusters: Vec<MemoryCluster> = Vec::new();
        let mut assigned: std::collections::HashSet<Uuid> = std::collections::HashSet::new();

        for memory in memories {
            if assigned.contains(&memory.id) {
                continue;
            }

            let mut cluster_members = vec![memory.clone()];

            for other in memories {
                if assigned.contains(&other.id) || other.id == memory.id {
                    continue;
                }

                let similarity = cosine_similarity(&memory.embedding, &other.embedding);
                if similarity >= self.config.similarity_threshold {
                    cluster_members.push(other.clone());
                    assigned.insert(other.id);
                }
            }

            if cluster_members.len() >= self.config.min_cluster_size {
                clusters.push(MemoryCluster {
                    centroid: memory.clone(),
                    members: cluster_members,
                });
                assigned.insert(memory.id);
            }
        }

        Ok(clusters)
    }

    async fn create_semantic_memories(&self, clusters: &[MemoryCluster]) -> Result<usize> {
        let mut created = 0;

        for cluster in clusters {
            if cluster.members.len() < self.config.min_cluster_size {
                continue;
            }

            let summary = self.generate_semantic_summary(&cluster.members).await?;
            let semantic = Engram::new_semantic(
                summary,
                cluster.centroid.embedding.clone(),
                cluster.members.iter().map(|e| e.id).collect(),
            );

            self.store.store(semantic.clone()).await?;

            for member in &cluster.members {
                let mut updated = member.clone();
                updated.consolidation.consolidated = true;
                updated.consolidation.last_consolidated = Some(Utc::now());
                updated.consolidation.source_engrams = vec![semantic.id];
                self.store.store(updated).await?;
            }

            created += 1;
            debug!(
                semantic_id = %semantic.id,
                source_count = cluster.members.len(),
                "Created semantic memory from cluster"
            );
        }

        Ok(created)
    }

    async fn generate_semantic_summary(&self, memories: &[Engram]) -> Result<String> {
        if memories.is_empty() {
            return Err(EngramError::Consolidation(
                "Cannot generate summary from empty cluster".to_string(),
            ));
        }

        let mut contents: Vec<String> = memories.iter().map(|m| m.content.clone()).collect();
        contents.sort();
        contents.dedup();

        if contents.len() == 1 {
            return Ok(contents[0].clone());
        }

        #[cfg(feature = "llm-summary")]
        {
            let start = std::time::Instant::now();
            if let Some(ref provider) = self.llm_provider {
                match self.summarize_with_llm(provider, &contents, memories).await {
                    Ok(summary) => {
                        info!(
                            memories = contents.len(),
                            summary_len = summary.len(),
                            "Engram semantic summary generated via LLM"
                        );
                        return Ok(summary);
                    }
                    Err(e) => {
                        warn!(error = %e, "LLM summary failed, falling back");
                    }
                }
            }

            if self.config.fallback_to_concatenation {
                let summary = self.extractive_summary(&contents);
                irvin_telemetry::metrics::record_engram_summary("fallback", start.elapsed());
                return Ok(summary);
            }
        }

        #[cfg(feature = "llm-summary")]
        irvin_telemetry::metrics::record_engram_summary("fallback", std::time::Instant::now().elapsed());

        Ok(format!(
            "Pattern detected across {} similar memories: {}",
            contents.len(),
            contents.join(" | ")
        ))
    }

    async fn reinforce_emotional_memories(&self, memories: &[Engram]) -> Result<usize> {
        let mut reinforced = 0;

        for memory in memories {
            if memory.emotional.valence.abs() >= self.config.emotional_valence_threshold {
                let mut updated = memory.clone();
                updated.biological.importance = (updated.biological.importance
                    + self.config.emotional_importance_boost)
                    .min(1.0);
                updated.biological.decay_rate *= 0.90;
                self.store.store(updated).await?;
                reinforced += 1;
                debug!(
                    engram_id = %memory.id,
                    valence = memory.emotional.valence,
                    "Reinforced emotional memory"
                );
            }
        }

        Ok(reinforced)
    }

    #[cfg(feature = "llm-summary")]
    async fn summarize_with_llm(
        &self,
        provider: &Arc<dyn LLMProvider>,
        contents: &[String],
        memories: &[Engram],
    ) -> Result<String> {
        let start = std::time::Instant::now();
        let (system_prompt, user_prompt) = Self::build_summary_prompts(contents, memories);

        let messages = vec![
            LlmMessage { role: Role::System, content: system_prompt, name: None, tool_calls: None, tool_call_id: None },
            LlmMessage { role: Role::User, content: user_prompt, name: None, tool_calls: None, tool_call_id: None },
        ];

        let options = ChatOptions {
            temperature: self.config.llm_summary_temperature,
            max_tokens: Some(self.config.llm_summary_max_tokens),
            ..Default::default()
        };

        let timeout = std::time::Duration::from_millis(self.config.llm_summary_timeout_ms);
        let response = tokio::time::timeout(timeout, provider.chat(&messages, &options)).await;
        let latency = start.elapsed();

        match response {
            Ok(Ok(resp)) => {
                let text = resp.text().trim().to_string();
                if text.is_empty() {
                    irvin_telemetry::metrics::record_engram_summary("error", latency);
                    return Err(EngramError::Consolidation("LLM returned empty summary".to_string()));
                }
                irvin_telemetry::metrics::record_engram_summary("success", latency);
                Ok(text)
            }
            Ok(Err(e)) => {
                irvin_telemetry::metrics::record_engram_summary("error", latency);
                Err(EngramError::Consolidation(format!("LLM provider error: {}", e)))
            }
            Err(_) => {
                irvin_telemetry::metrics::record_engram_summary("timeout", latency);
                Err(EngramError::Consolidation(format!("LLM summary timed out after {}ms", self.config.llm_summary_timeout_ms)))
            }
        }
    }

    #[cfg(feature = "llm-summary")]
    fn build_summary_prompts(contents: &[String], memories: &[Engram]) -> (String, String) {
        use irvin_core::{CharacterBasedCounter, TokenCounter};
        use std::collections::HashSet;

        let counter = CharacterBasedCounter;
        let memory_types: Vec<String> = memories
            .iter()
            .map(|m| format!("{:?}", m.biological.memory_type))
            .collect::<HashSet<_>>()
            .into_iter()
            .collect();

        let tags: Vec<String> = memories
            .iter()
            .flat_map(|m| m.metadata.context_tags.iter().cloned())
            .collect::<HashSet<_>>()
            .into_iter()
            .take(10)
            .collect();

        let system_prompt = String::from(
            "You are a memory consolidation engine. Synthesize the following related memories \
            into a single, abstract, reusable pattern description. \
            Output a single sentence or short paragraph of at most 100 words. \
            Describe the abstract pattern rather than individual events. \
            Be specific by including symbol names, file paths, or concepts. \
            Do not start with phrases like 'This memory' or 'This pattern'. \
            Write in the same language as the majority of the provided memories."
        );

        let mut user_prompt = String::with_capacity(2048);
        user_prompt.push_str(&format!("Memory types: {}\n", memory_types.join(", ")));

        if !tags.is_empty() {
            user_prompt.push_str(&format!("Context tags: {}\n", tags.join(", ")));
        }

        user_prompt.push_str(&format!("\nMemories ({} items):\n", contents.len()));

        let max_input_tokens = 2000;
        let mut current_tokens = counter.count(&user_prompt);
        let mut included_count = 0;

        for (i, content) in contents.iter().enumerate() {
            let formatted = format!("{}. {}\n", i + 1, content);
            let added_tokens = counter.count(&formatted);

            if current_tokens + added_tokens > max_input_tokens {
                break;
            }

            user_prompt.push_str(&formatted);
            current_tokens += added_tokens;
            included_count += 1;
        }

        if included_count < contents.len() {
            user_prompt.push_str(&format!(
                "... ({} more memories omitted for context limits)\n",
                contents.len() - included_count
            ));
        }

        user_prompt.push_str("\nRespond with ONLY the synthesized pattern description. No preamble.");

        (system_prompt, user_prompt)
    }

    #[cfg(feature = "llm-summary")]
    fn extractive_summary(&self, contents: &[String]) -> String {
        use std::collections::HashMap;

        if contents.len() <= 2 {
            return contents.join(". ");
        }

        let mut term_freq: HashMap<String, usize> = HashMap::new();
        for content in contents {
            for word in content.split_whitespace() {
                let w = word.to_lowercase();
                if w.len() >= 3 {
                    *term_freq.entry(w).or_insert(0) += 1;
                }
            }
        }

        let mut scored: Vec<(usize, &String)> = contents
            .iter()
            .map(|c| {
                let score: usize = c
                    .split_whitespace()
                    .filter(|w| w.len() >= 3)
                    .filter_map(|w| term_freq.get(&w.to_lowercase()))
                    .sum();
                (score, c)
            })
            .collect();

        scored.sort_by(|a, b| b.0.cmp(&a.0));

        let top: Vec<&str> = scored.iter().take(2).map(|(_, c)| c.as_str()).collect();
        format!(
            "Consolidated from {} memories: {}",
            contents.len(),
            top.join(". ")
        )
    }

    async fn apply_decay(&self, agent_id: Option<&str>) -> Result<usize> {
        let all_memories = match agent_id {
            Some(aid) => self.store.get_all_active_scoped(Some(aid)).await?,
            None => self.store.get_all_active().await?,
        };

        let mut decayed = 0;
        for memory in all_memories {
            if memory.biological.decay_rate > 0.0 {
                let mut updated = memory.clone();
                updated.biological.decay_rate = (updated.biological.decay_rate * 1.05).min(1.0);
                updated.biological.importance = (updated.biological.importance * 0.99).max(0.0);
                self.store.store(updated).await?;
                decayed += 1;
            }
        }

        Ok(decayed)
    }

    async fn prune_memories(&self, agent_id: Option<&str>) -> Result<usize> {
        let cutoff_time = Utc::now() - Duration::days(self.config.max_days_since_access);
        let all_memories = match agent_id {
            Some(aid) => self.store.get_all_active_scoped(Some(aid)).await?,
            None => self.store.get_all_active().await?,
        };

        let mut pruned = 0;
        for memory in all_memories {
            if memory.biological.importance < self.config.min_importance_threshold
                && memory.metadata.last_accessed < cutoff_time
            {
                self.store.deactivate(&memory.id.to_string()).await?;
                pruned += 1;
                debug!(
                    engram_id = %memory.id,
                    importance = memory.biological.importance,
                    days_since_access = (Utc::now().timestamp() - memory.metadata.last_accessed.timestamp()) / 86400,
                    "Pruned low-importance memory"
                );
            }
        }

        Ok(pruned)
    }

    /// Returns a reference to the current consolidation configuration.
    pub fn config(&self) -> &ConsolidationConfig {
        &self.config
    }

    /// Replaces the current consolidation configuration with a new one.
    pub fn set_config(&mut self, config: ConsolidationConfig) {
        self.config = config;
    }
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let dot_product: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

    if norm_a == 0.0 || norm_b == 0.0 {
        0.0
    } else {
        dot_product / (norm_a * norm_b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{BiologicalProperties, ConsolidationState, EmotionalProperties, EngramMetadata};

    fn in_memory_store() -> Arc<EngramStore> {
        let backend = Arc::new(irvin_storage::SqliteBackend::new_in_memory().unwrap());
        Arc::new(EngramStore::new(backend).unwrap())
    }

    #[cfg(feature = "llm-summary")]
        fn make_engine(store: Arc<EngramStore>, config: ConsolidationConfig) -> ConsolidationEngine {
            ConsolidationEngine::new(store, config, None)
        }

    #[cfg(not(feature = "llm-summary"))]
    fn make_engine(store: Arc<EngramStore>, config: ConsolidationConfig) -> ConsolidationEngine {
        ConsolidationEngine::new(store, config)
    }


    fn create_test_episodic(content: &str, embedding: Vec<f32>) -> Engram {
        Engram {
            id: Uuid::new_v4(),
            content: content.to_string(),
            embedding,
            metadata: EngramMetadata {
                created_at: Utc::now() - Duration::hours(1),
                last_accessed: Utc::now(),
                access_count: 0,
                agents_involved: vec![],
                context_tags: vec![],
                project_id: None,
                file_paths: vec![],
                symbols: vec![],
            },
            emotional: EmotionalProperties {
                valence: 0.0,
                arousal: 0.5,
            },
            biological: BiologicalProperties {
                importance: 0.5,
                decay_rate: 0.5,
                memory_type: MemoryType::Episodic,
            },
            consolidation: ConsolidationState {
                consolidated: false,
                last_consolidated: None,
                source_engrams: vec![],
                confidence: 0.5,
            },
        }
    }

    #[tokio::test]
    async fn test_consolidation_empty() {
        let store = in_memory_store();
        let config = ConsolidationConfig::default();
        let engine = make_engine(store, config);

        let report = engine.sleep_cycle().await.unwrap();
        assert_eq!(report.episodic_processed, 0);
        assert_eq!(report.semantic_created, 0);
    }

    #[tokio::test]
    async fn test_consolidation_with_similar_memories() {
        let store = in_memory_store();
        let e1 = create_test_episodic("User prefers Rust", vec![0.1, 0.2, 0.3]);
        let e2 = create_test_episodic("User likes Rust programming", vec![0.1, 0.2, 0.3]);
        let e3 = create_test_episodic("User enjoys Rust language", vec![0.1, 0.2, 0.3]);

        store.store(e1).await.unwrap();
        store.store(e2).await.unwrap();
        store.store(e3).await.unwrap();

        let config = ConsolidationConfig {
            min_cluster_size: 3,
            similarity_threshold: 0.9,
            ..Default::default()
        };
        let engine = make_engine(store.clone(), config);

        let report = engine.sleep_cycle().await.unwrap();
        assert_eq!(report.episodic_processed, 3);
        assert_eq!(report.semantic_created, 1);
    }

    #[test]
    fn test_cosine_similarity() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        assert_eq!(cosine_similarity(&a, &b), 1.0);

        let a = vec![1.0, 0.0, 0.0];
        let b = vec![0.0, 1.0, 0.0];
        assert_eq!(cosine_similarity(&a, &b), 0.0);

        let a = vec![1.0, 0.0, 0.0];
        let b = vec![-1.0, 0.0, 0.0];
        assert_eq!(cosine_similarity(&a, &b), -1.0);
    }

    #[tokio::test]
    async fn test_emotional_reinforcement() {
        let store = in_memory_store();
        let mut emotional = create_test_episodic("Very happy moment", vec![0.1, 0.2, 0.3]);
        emotional.emotional.valence = 0.8;
        store.store(emotional.clone()).await.unwrap();

        let config = ConsolidationConfig {
            emotional_valence_threshold: 0.5,
            emotional_importance_boost: 0.2,
            ..Default::default()
        };
        let engine = make_engine(store.clone(), config);

        let reinforced = engine
            .reinforce_emotional_memories(&[emotional.clone()])
            .await
            .unwrap();
        assert_eq!(reinforced, 1);

        let all_engrams = store.get_all_active().await.unwrap();
        let updated = all_engrams.into_iter().find(|e| e.id == emotional.id).unwrap();
        assert!(updated.biological.importance > 0.5);
        assert!(updated.biological.decay_rate < 0.5);
    }

        #[tokio::test]
        async fn test_sleep_cycle_per_agent_isolates() {
            let store = in_memory_store();
            let config = ConsolidationConfig {
                max_age_hours: 24,
                min_cluster_size: 2,
                similarity_threshold: 0.9,
                ..Default::default()
            };
            let engine = make_engine(store.clone(), config);

            let agent1_id = "agent_a1";
            let agent2_id = "agent_a2";
            let shared_embedding = vec![0.1, 0.2, 0.3];

            let mut engram_a1_1 = create_test_episodic("Agent A1 memory one", shared_embedding.clone());
            engram_a1_1.metadata.context_tags.push(format!("agent:{}", agent1_id));

            let mut engram_a1_2 = create_test_episodic("Agent A1 memory two", shared_embedding.clone());
            engram_a1_2.metadata.context_tags.push(format!("agent:{}", agent1_id));

            let mut engram_a2 = create_test_episodic("Agent A2 memory", vec![0.9, 0.8, 0.7]);
            engram_a2.metadata.context_tags.push(format!("agent:{}", agent2_id));

            store.store(engram_a1_1.clone()).await.unwrap();
            store.store(engram_a1_2.clone()).await.unwrap();
            store.store(engram_a2.clone()).await.unwrap();

            let report = engine.sleep_cycle_for_agent(Some(agent1_id)).await.unwrap();
            let active_engrams = store.get_all_active().await.unwrap();

            let a1_1_still_active = active_engrams.iter().any(|e| e.id == engram_a1_1.id);
            let a1_2_still_active = active_engrams.iter().any(|e| e.id == engram_a1_2.id);
            let a2_still_active = active_engrams.iter().any(|e| e.id == engram_a2.id);

            assert!(!a1_1_still_active, "Agent A1 memory 1 should be consolidated (not active)");
            assert!(!a1_2_still_active, "Agent A1 memory 2 should be consolidated (not active)");
            assert!(a2_still_active, "Agent A2 memory should NOT be consolidated (still active)");

            assert_eq!(report.semantic_created, 1);
            assert_eq!(report.episodic_processed, 2);
        }

        #[test]
        fn test_cosine_similarity_with_zero_vectors() {
            let a = vec![0.0, 0.0, 0.0];
            let b = vec![1.0, 2.0, 3.0];
            assert_eq!(cosine_similarity(&a, &b), 0.0);
        }

        #[test]
        fn test_cosine_similarity_with_different_lengths() {
            let a = vec![1.0, 0.0];
            let b = vec![1.0, 0.0, 0.0];
            assert_eq!(cosine_similarity(&a, &b), 0.0);
        }

        #[cfg(feature = "llm-summary")]
        #[tokio::test]
        async fn test_extractive_summary_returns_single_content() {
            let store = in_memory_store();
            let config = ConsolidationConfig::default();
            let engine = make_engine(store, config);

            let contents = vec!["identical content".to_string()];

            let summary = engine.extractive_summary(&contents);
            assert_eq!(summary, "identical content");
        }

        #[cfg(feature = "llm-summary")]
        #[tokio::test]
        async fn test_extractive_summary_picks_most_frequent_terms() {
            let store = in_memory_store();
            let config = ConsolidationConfig::default();
            let engine = make_engine(store, config);

            let contents = vec![
                "rust is great for systems programming".to_string(),
                "rust provides memory safety without garbage collection".to_string(),
                "systems programming in rust is highly performant".to_string(),
            ];

            let summary = engine.extractive_summary(&contents);
            assert!(summary.contains("rust"));
            assert!(summary.contains("systems"));
        }

        #[tokio::test]
        async fn test_prune_memories_respects_max_days_threshold() {
            let store = in_memory_store();
            let mut config = ConsolidationConfig::default();
            config.max_days_since_access = 10;
            config.min_importance_threshold = 0.5;
            let engine = make_engine(store.clone(), config);

            let mut old_low = create_test_episodic("old low importance", vec![0.1; 3]);
            old_low.biological.importance = 0.1;
            old_low.metadata.last_accessed = Utc::now() - Duration::days(20);
            store.store(old_low.clone()).await.unwrap();

            let mut recent_low = create_test_episodic("recent low importance", vec![0.2; 3]);
            recent_low.biological.importance = 0.1;
            recent_low.metadata.last_accessed = Utc::now() - Duration::days(2);
            store.store(recent_low.clone()).await.unwrap();

            let pruned = engine.prune_memories(None).await.unwrap();
            assert_eq!(pruned, 1);

            let remaining = store.get_all_active().await.unwrap();
            assert_eq!(remaining.len(), 1);
            assert_eq!(remaining[0].content, "recent low importance");
        }
}

#[cfg(test)]
mod coverage_tests {
    use super::*;
    use crate::types::{BiologicalProperties, ConsolidationState, EmotionalProperties, EngramMetadata, MemoryType};
    use chrono::{Duration, Utc};
    use uuid::Uuid;

    fn in_memory_store() -> Arc<EngramStore> {
        let backend = Arc::new(irvin_storage::SqliteBackend::new_in_memory().unwrap());
        Arc::new(EngramStore::new(backend).unwrap())
    }

    #[cfg(feature = "llm-summary")]
    fn make_engine(store: Arc<EngramStore>, config: ConsolidationConfig) -> ConsolidationEngine {
        ConsolidationEngine::new(store, config, None)
    }

    #[cfg(not(feature = "llm-summary"))]
    fn make_engine(store: Arc<EngramStore>, config: ConsolidationConfig) -> ConsolidationEngine {
        ConsolidationEngine::new(store, config)
    }

    fn create_test_episodic(content: &str, embedding: Vec<f32>) -> Engram {
        Engram {
            id: Uuid::new_v4(),
            content: content.to_string(),
            embedding,
            metadata: EngramMetadata {
                created_at: Utc::now() - Duration::hours(1),
                last_accessed: Utc::now(),
                access_count: 0,
                agents_involved: vec![],
                context_tags: vec![],
                project_id: None,
                file_paths: vec![],
                symbols: vec![],
            },
            emotional: EmotionalProperties {
                valence: 0.0,
                arousal: 0.5,
            },
            biological: BiologicalProperties {
                importance: 0.5,
                decay_rate: 0.5,
                memory_type: MemoryType::Episodic,
            },
            consolidation: ConsolidationState {
                consolidated: false,
                last_consolidated: None,
                source_engrams: vec![],
                confidence: 0.5,
            },
        }
    }

    #[tokio::test]
    async fn test_scan_episodic_memories_filters_by_age() {
        let store = in_memory_store();
        let config = ConsolidationConfig {
            max_age_hours: 24,
            ..Default::default()
        };
        let engine = make_engine(store.clone(), config);

        let mut old_memory = create_test_episodic("old memory", vec![0.1, 0.2, 0.3]);
        old_memory.metadata.created_at = Utc::now() - Duration::hours(48);
        store.store(old_memory).await.unwrap();

        let recent_memory = create_test_episodic("recent memory", vec![0.4, 0.5, 0.6]);
        store.store(recent_memory).await.unwrap();

        let scanned = engine.scan_episodic_memories(None).await.unwrap();
        assert_eq!(scanned.len(), 1);
        assert_eq!(scanned[0].content, "recent memory");
    }

    #[tokio::test]
    async fn test_cluster_memories_respects_threshold() {
        let store = in_memory_store();
        let config = ConsolidationConfig {
            similarity_threshold: 0.95,
            min_cluster_size: 2,
            ..Default::default()
        };
        let engine = make_engine(store.clone(), config);

        let m1 = create_test_episodic("similar 1", vec![0.1, 0.2, 0.3]);
        let m2 = create_test_episodic("similar 2", vec![0.1, 0.2, 0.3]);
        let m3 = create_test_episodic("different", vec![0.9, 0.8, 0.7]);

        store.store(m1).await.unwrap();
        store.store(m2).await.unwrap();
        store.store(m3).await.unwrap();

        let memories = store.get_all_active().await.unwrap();
        let clusters = engine.cluster_memories(&memories).await.unwrap();

        assert_eq!(clusters.len(), 1);
        assert_eq!(clusters[0].members.len(), 2);
    }

    #[tokio::test]
    async fn test_apply_decay_updates_importance() {
        let store = in_memory_store();
        let config = ConsolidationConfig::default();
        let engine = make_engine(store.clone(), config);

        let mut memory = create_test_episodic("test", vec![0.1, 0.2, 0.3]);
        memory.biological.importance = 1.0;
        memory.biological.decay_rate = 0.5;
        store.store(memory.clone()).await.unwrap();

        let decayed_count = engine.apply_decay(None).await.unwrap();
        assert_eq!(decayed_count, 1);

        let updated = store.get_all_active().await.unwrap();
        assert!(updated[0].biological.importance < 1.0);
        assert!(updated[0].biological.decay_rate > 0.5);
    }

    #[tokio::test]
    async fn test_prune_memories_removes_low_importance() {
        let store = in_memory_store();
        let config = ConsolidationConfig {
            min_importance_threshold: 0.5,
            max_days_since_access: 10,
            ..Default::default()
        };
        let engine = make_engine(store.clone(), config);

        let mut low_importance = create_test_episodic("low", vec![0.1, 0.2, 0.3]);
        low_importance.biological.importance = 0.1;
        low_importance.metadata.last_accessed = Utc::now() - Duration::days(15);
        store.store(low_importance).await.unwrap();

        let mut high_importance = create_test_episodic("high", vec![0.4, 0.5, 0.6]);
        high_importance.biological.importance = 0.9;
        store.store(high_importance).await.unwrap();

        let pruned = engine.prune_memories(None).await.unwrap();
        assert_eq!(pruned, 1);

        let remaining = store.get_all_active().await.unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].content, "high");
    }

    #[tokio::test]
    async fn test_reinforce_emotional_memories_boosts_importance() {
        let store = in_memory_store();
        let config = ConsolidationConfig {
            emotional_valence_threshold: 0.5,
            emotional_importance_boost: 0.2,
            ..Default::default()
        };
        let engine = make_engine(store.clone(), config);

        let mut emotional = create_test_episodic("emotional", vec![0.1, 0.2, 0.3]);
        emotional.emotional.valence = 0.8;
        emotional.biological.importance = 0.5;
        store.store(emotional.clone()).await.unwrap();

        let mut neutral = create_test_episodic("neutral", vec![0.4, 0.5, 0.6]);
        neutral.emotional.valence = 0.1;
        store.store(neutral).await.unwrap();

        let reinforced = engine.reinforce_emotional_memories(&[emotional.clone()]).await.unwrap();
        assert_eq!(reinforced, 1);

        let updated = store.get_all_active().await.unwrap();
        let emotional_updated = updated.iter().find(|e| e.content == "emotional").unwrap();
        assert!(emotional_updated.biological.importance > 0.5);
    }
}
