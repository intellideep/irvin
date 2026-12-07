//! LLM-friendly recall API for retrieving memories with emotional context.
//!
//! This module provides the primary interface for language models to retrieve
//! memories from the engram store. Instead of returning raw vector data, it
//! formats memories as natural language prompts enriched with emotional context,
//! confidence scores, and relevance metadata. The recall process filters
//! candidates based on configurable thresholds for confidence, importance, and
//! age, ensuring that only the most pertinent and recent memories are presented
//! to the model.
use crate::error::Result;
use crate::store::EngramStore;
use crate::types::{Engram, MemoryType};
use chrono::{Duration, Utc};
use std::sync::Arc;
use tracing::{debug, info};

/// Configuration for the recall API, defining the thresholds and limits
/// used to filter and format memories for language model consumption.
#[derive(Debug, Clone)]
pub struct RecallConfig {
    /// Minimum confidence threshold for including memories, ranging from 0.0 to 1.0.
    pub min_confidence: f32,
    /// Minimum importance threshold, ranging from 0.0 to 1.0.
    pub min_importance: f32,
    /// Maximum age in days for memories to be considered relevant.
    pub max_age_days: i64,
    /// Whether to include emotional context in the generated prompt.
    pub include_emotional_context: bool,
    /// Whether to include access metadata in the generated prompt.
    pub include_access_metadata: bool,
    /// Maximum number of memories to return in a single recall operation.
    pub max_memories: usize,
    /// Confidence threshold below which memories are marked as blocked.
    pub blocked_threshold: f32,
}

impl Default for RecallConfig {
    fn default() -> Self {
        Self {
            min_confidence: 0.5,
            min_importance: 0.3,
            max_age_days: 90,
            include_emotional_context: true,
            include_access_metadata: true,
            max_memories: 10,
            blocked_threshold: 0.2,
        }
    }
}

/// Result of a recall operation, containing the filtered memories and the
/// formatted prompt ready for language model consumption.
#[derive(Debug, Clone)]
pub struct RecallResult {
    /// Memories that passed all filters and are included in the prompt.
    pub active_memories: Vec<Engram>,
    /// Memories that were filtered out due to low confidence, age, or importance.
    pub blocked_memories: Vec<Engram>,
    /// Formatted plain text prompt ready for LLM consumption.
    pub formatted_prompt: String,
    /// Total number of memories considered before filtering.
    pub total_considered: usize,
    /// Query that was used for the recall operation.
    pub query: String,
}

/// Recall API for retrieving memories with LLM-friendly formatting.
/// Uses an Arc reference to the EngramStore to ensure safe asynchronous usage.
#[derive(Debug)]
pub struct RecallAPI {
    store: Arc<EngramStore>,
    config: RecallConfig,
}

impl RecallAPI {
    /// Creates a new recall API with the default configuration.
    pub fn new(store: Arc<EngramStore>) -> Self {
        Self {
            store,
            config: RecallConfig::default(),
        }
    }

    /// Creates a new recall API with a custom configuration.
    pub fn with_config(store: Arc<EngramStore>, config: RecallConfig) -> Self {
        Self { store, config }
    }

    /// Recalls memories for LLM consumption, filtering them based on the
    /// configured thresholds and formatting them into a natural language prompt.
    pub async fn recall_for_llm(
        &self,
        query: &str,
        project_id: Option<&str>,
        top_k: usize,
        include_emotional: bool,
    ) -> Result<RecallResult> {
        info!(
            query = query,
            project_id = ?project_id,
            top_k = top_k,
            "Recalling memories for LLM"
        );

        let candidates = self.store.get_all_active().await?;
        debug!(count = candidates.len(), "Retrieved candidate memories");

        let (active, blocked) = self.filter_memories(&candidates, query).await?;
        debug!(
            active = active.len(),
            blocked = blocked.len(),
            "Filtered memories"
        );

        let formatted_prompt = self.format_prompt_for_llm(&active, include_emotional);

        info!(
            active_memories = active.len(),
            blocked_memories = blocked.len(),
            prompt_length = formatted_prompt.len(),
            "Recall completed"
        );

        Ok(RecallResult {
            active_memories: active,
            blocked_memories: blocked,
            formatted_prompt,
            total_considered: candidates.len(),
            query: query.to_string(),
        })
    }

    /// Filters memories based on confidence, importance, and age constraints.
    async fn filter_memories(
        &self,
        candidates: &[Engram],
        _query: &str,
    ) -> Result<(Vec<Engram>, Vec<Engram>)> {
        let cutoff_time = Utc::now() - Duration::days(self.config.max_age_days);

        let mut active = Vec::new();
        let mut blocked = Vec::new();

        for memory in candidates {
            if memory.consolidation.confidence < self.config.min_confidence {
                blocked.push(memory.clone());
                continue;
            }

            if memory.biological.importance < self.config.min_importance {
                blocked.push(memory.clone());
                continue;
            }

            if memory.metadata.created_at < cutoff_time {
                    blocked.push(memory.clone());
                    continue;
                }

            if active.len() >= self.config.max_memories {
                blocked.push(memory.clone());
                continue;
            }
            active.push(memory.clone());
        }

        Ok((active, blocked))
    }

    /// Formats memories as a plain text prompt for LLM consumption, avoiding
    /// markdown syntax to ensure compatibility across all model parsers.
    fn format_prompt_for_llm(&self, memories: &[Engram], include_emotional: bool) -> String {
        if memories.is_empty() {
            return String::from("No relevant memories found.");
        }

        let mut prompt = String::with_capacity(memories.len() * 256);
        prompt.push_str("Memory Context\n\n");
        prompt.push_str("The following memories are relevant to the current context:\n\n");

        for (i, memory) in memories.iter().enumerate() {
            let confidence_pct = (memory.consolidation.confidence * 100.0) as u32;
            let memory_type = match memory.biological.memory_type {
                MemoryType::Episodic => "Episodic",
                MemoryType::Semantic => "Semantic",
                MemoryType::Procedural => "Procedural",
            };

            prompt.push_str(&format!(
                "Memory {} ({} - {}% confidence)\n\n",
                i + 1,
                memory_type,
                confidence_pct
            ));

            prompt.push_str(&format!("{}\n\n", memory.content));

            if include_emotional && self.config.include_emotional_context {
                let valence_desc = match memory.emotional.valence {
                    v if v > 0.5 => "positive",
                    v if v < -0.5 => "negative",
                    _ => "neutral",
                };

                let arousal_desc = match memory.emotional.arousal {
                    a if a > 0.7 => "high",
                    a if a < 0.3 => "low",
                    _ => "moderate",
                };

                prompt.push_str(&format!(
                    "Emotional context: {} valence, {} arousal\n\n",
                    valence_desc, arousal_desc
                ));
            }

            if self.config.include_access_metadata {
                let days_since_access =
                    (Utc::now().timestamp() - memory.metadata.last_accessed.timestamp()) / 86400;

                let recency_warning = if days_since_access > 7 {
                    " (warning: not accessed recently)"
                } else {
                    ""
                };

                prompt.push_str(&format!(
                    "Last accessed: {} days ago{}\n",
                    days_since_access, recency_warning
                ));

                prompt.push_str(&format!(
                    "Access count: {} times\n\n",
                    memory.metadata.access_count
                ));
            }

            prompt.push_str("---\n\n");
        }

        prompt.push_str(
            "Use these memories to inform your response, but verify their relevance to the current context.\n",
        );

        prompt
    }

    /// Returns a reference to the current configuration.
    pub fn config(&self) -> &RecallConfig {
        &self.config
    }

    /// Replaces the current configuration with a new one.
    pub fn set_config(&mut self, config: RecallConfig) {
        self.config = config;
    }
}

/// Builder for creating custom recall configurations with validated bounds.
#[derive(Debug)]
pub struct RecallConfigBuilder {
    config: RecallConfig,
}

impl RecallConfigBuilder {
    /// Creates a new builder pre-populated with the default configuration.
    pub fn new() -> Self {
        Self {
            config: RecallConfig::default(),
        }
    }

    /// Sets the minimum confidence threshold, clamped between 0.0 and 1.0.
    pub fn min_confidence(mut self, value: f32) -> Self {
        self.config.min_confidence = value.clamp(0.0, 1.0);
        self
    }

    /// Sets the minimum importance threshold, clamped between 0.0 and 1.0.
    pub fn min_importance(mut self, value: f32) -> Self {
        self.config.min_importance = value.clamp(0.0, 1.0);
        self
    }

    /// Sets the maximum age in days, ensuring it is at least 1.
    pub fn max_age_days(mut self, value: i64) -> Self {
        self.config.max_age_days = value.max(1);
        self
    }

    /// Enables or disables emotional context in the generated prompts.
    pub fn include_emotional_context(mut self, value: bool) -> Self {
        self.config.include_emotional_context = value;
        self
    }

    /// Enables or disables access metadata in the generated prompts.
    pub fn include_access_metadata(mut self, value: bool) -> Self {
        self.config.include_access_metadata = value;
        self
    }

    /// Sets the maximum number of memories to return, ensuring it is at least 1.
    pub fn max_memories(mut self, value: usize) -> Self {
        self.config.max_memories = value.max(1);
        self
    }

    /// Sets the blocked threshold, clamped between 0.0 and 1.0.
    pub fn blocked_threshold(mut self, value: f32) -> Self {
        self.config.blocked_threshold = value.clamp(0.0, 1.0);
        self
    }

    /// Builds and returns the finalized configuration.
    pub fn build(self) -> RecallConfig {
        self.config
    }
}

impl Default for RecallConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{
        BiologicalProperties, ConsolidationState, EmotionalProperties, EngramMetadata,
    };

    fn in_memory_store() -> Arc<EngramStore> {
        let backend = Arc::new(irvin_storage::SqliteBackend::new_in_memory().unwrap());
        Arc::new(EngramStore::new(backend).unwrap())
    }

    fn create_test_memory(confidence: f32, importance: f32, days_old: i64) -> Engram {
        Engram {
            id: uuid::Uuid::new_v4(),
            content: "Test memory".to_string(),
            embedding: vec![0.1, 0.2, 0.3],
            metadata: EngramMetadata {
                created_at: Utc::now() - Duration::days(days_old),
                last_accessed: Utc::now() - Duration::days(1),
                access_count: 5,
                agents_involved: vec!["agent_1".to_string()],
                context_tags: vec!["test".to_string()],
                project_id: Some("project_123".to_string()),
                file_paths: vec![],
                symbols: vec![],
            },
            emotional: EmotionalProperties {
                valence: 0.3,
                arousal: 0.5,
            },
            biological: BiologicalProperties {
                importance,
                decay_rate: 0.5,
                memory_type: MemoryType::Episodic,
            },
            consolidation: ConsolidationState {
                consolidated: false,
                last_consolidated: None,
                source_engrams: vec![],
                confidence,
            },
        }
    }

    #[tokio::test]
    async fn test_recall_empty() {
        let store = in_memory_store();
        let recall = RecallAPI::new(store);

        let result = recall
            .recall_for_llm("test query", None, 5, true)
            .await
            .unwrap();

        assert_eq!(result.active_memories.len(), 0);
        assert_eq!(result.blocked_memories.len(), 0);
    }

    #[tokio::test]
    async fn test_recall_with_memories() {
        let store = in_memory_store();

        let m1 = create_test_memory(0.9, 0.8, 1);
        let m2 = create_test_memory(0.7, 0.6, 5);
        let m3 = create_test_memory(0.3, 0.4, 10);

        store.store(m1).await.unwrap();
        store.store(m2).await.unwrap();
        store.store(m3).await.unwrap();

        let recall = RecallAPI::new(store);
        let result = recall
            .recall_for_llm("test query", None, 5, true)
            .await
            .unwrap();

        assert_eq!(result.active_memories.len(), 2);
        assert_eq!(result.blocked_memories.len(), 1);
    }

    #[tokio::test]
    async fn test_recall_filters_old_memories() {
        let store = in_memory_store();

        let recent = create_test_memory(0.9, 0.8, 10);
        let old = create_test_memory(0.9, 0.8, 100);

        store.store(recent).await.unwrap();
        store.store(old).await.unwrap();

        let config = RecallConfig {
            max_age_days: 30,
            ..Default::default()
        };

        let recall = RecallAPI::with_config(store, config);
        let result = recall
            .recall_for_llm("test query", None, 5, true)
            .await
            .unwrap();

        assert_eq!(result.active_memories.len(), 1);
        assert_eq!(result.blocked_memories.len(), 1);
    }

    #[test]
    fn test_format_prompt_empty() {
        let store = in_memory_store();
        let recall = RecallAPI::new(store);

        let prompt = recall.format_prompt_for_llm(&[], true);

        assert_eq!(prompt, "No relevant memories found.");
    }

    #[test]
    fn test_format_prompt_with_memories() {
        let store = in_memory_store();
        let recall = RecallAPI::new(store);

        let m1 = create_test_memory(0.9, 0.8, 1);
        let memories = vec![m1];

        let prompt = recall.format_prompt_for_llm(&memories, true);

        assert!(prompt.contains("Memory Context"));
        assert!(prompt.contains("Memory 1"));
        assert!(prompt.contains("Episodic"));
        assert!(prompt.contains("90% confidence"));
        assert!(prompt.contains("Emotional context"));
        assert!(!prompt.contains('*'));
        assert!(!prompt.contains('#'));
    }

    #[test]
    fn test_recall_config_builder() {
        let config = RecallConfigBuilder::new()
            .min_confidence(0.7)
            .min_importance(0.5)
            .max_age_days(60)
            .include_emotional_context(false)
            .max_memories(20)
            .build();

        assert_eq!(config.min_confidence, 0.7);
        assert_eq!(config.min_importance, 0.5);
        assert_eq!(config.max_age_days, 60);
        assert!(!config.include_emotional_context);
        assert_eq!(config.max_memories, 20);
    }

    #[test]
    fn test_recall_config_clamping() {
        let config = RecallConfigBuilder::new()
            .min_confidence(1.5)
            .min_importance(-0.5)
            .max_age_days(0)
            .build();

        assert_eq!(config.min_confidence, 1.0);
        assert_eq!(config.min_importance, 0.0);
        assert_eq!(config.max_age_days, 1);
    }

    #[test]
    fn test_format_prompt_omits_emotional_context_when_disabled() {
        let store = in_memory_store();
        let mut config = RecallConfig::default();
        config.include_emotional_context = false;
        let recall = RecallAPI::with_config(store, config);

        let mut m1 = create_test_memory(0.9, 0.8, 1);
        m1.emotional.valence = 0.9;
        let prompt = recall.format_prompt_for_llm(&[m1], true);

        assert!(!prompt.contains("Emotional context"));
        assert!(prompt.contains("Memory 1"));
    }

    #[test]
    fn test_format_prompt_omits_access_metadata_when_disabled() {
        let store = in_memory_store();
        let mut config = RecallConfig::default();
        config.include_access_metadata = false;
        let recall = RecallAPI::with_config(store, config);

        let m1 = create_test_memory(0.9, 0.8, 1);
        let prompt = recall.format_prompt_for_llm(&[m1], false);

        assert!(!prompt.contains("Last accessed"));
        assert!(!prompt.contains("Access count"));
    }

    #[test]
    fn test_recall_config_builder_clamps_all_fields() {
        let config = RecallConfigBuilder::new()
            .min_confidence(5.0)
            .min_importance(-2.0)
            .max_age_days(-10)
            .max_memories(0)
            .blocked_threshold(2.0)
            .build();

        assert_eq!(config.min_confidence, 1.0);
        assert_eq!(config.min_importance, 0.0);
        assert_eq!(config.max_age_days, 1);
        assert_eq!(config.max_memories, 1);
        assert_eq!(config.blocked_threshold, 1.0);
    }

    #[tokio::test]
    async fn test_recall_respects_max_memories_limit() {
        let store = in_memory_store();
        for _i in 0..15 {
            let m = create_test_memory(0.9, 0.8, 1);
            store.store(m).await.unwrap();
        }

        let mut config = RecallConfig::default();
        config.max_memories = 5;
        let recall = RecallAPI::with_config(store, config);

        let result = recall.recall_for_llm("test", None, 10, false).await.unwrap();
        assert_eq!(result.active_memories.len(), 5);
        assert_eq!(result.blocked_memories.len(), 10);
    }
}
