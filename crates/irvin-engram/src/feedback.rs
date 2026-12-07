//! Biological feedback loop for engram reinforcement and decay.
//!
//! This module implements the core learning mechanism of the biological
//! memory system. Every interaction with the language model generates
//! feedback signals that modify the biological properties of engrams,
//! including their importance, emotional valence, and decay rate.
//! Positive feedback strengthens a memory, negative feedback weakens it,
//! and ignored memories experience accelerated decay. Explicit commands
//! to remember or forget a memory will mark it as permanent or flag it
//! for deletion.
use crate::error::{EngramError, Result};
use crate::store::EngramStore;
use crate::types::{Engram, FeedbackSignal};
use std::sync::Arc;
use tracing::{debug, info, warn};
use uuid::Uuid;

/// Configuration for the feedback loop that dictates how much each
/// signal type alters the biological and emotional properties of an engram.
#[derive(Debug, Clone)]
pub struct FeedbackConfig {
    /// Importance boost applied on positive feedback.
    pub positive_importance_boost: f32,
    /// Valence boost applied on positive feedback.
    pub positive_valence_boost: f32,
    /// Decay rate multiplier applied on positive feedback.
    pub positive_decay_multiplier: f32,
    /// Importance reduction applied on negative feedback.
    pub negative_importance_reduction: f32,
    /// Valence reduction applied on negative feedback.
    pub negative_valence_reduction: f32,
    /// Decay rate multiplier applied on negative feedback.
    pub negative_decay_multiplier: f32,
    /// Decay rate multiplier applied when a memory is ignored.
    pub ignored_decay_multiplier: f32,
    /// Maximum allowed importance value.
    pub max_importance: f32,
    /// Minimum allowed importance value.
    pub min_importance: f32,
    /// Maximum allowed valence value.
    pub max_valence: f32,
    /// Minimum allowed valence value.
    pub min_valence: f32,
}

impl Default for FeedbackConfig {
    fn default() -> Self {
        Self {
            positive_importance_boost: 0.1,
            positive_valence_boost: 0.05,
            positive_decay_multiplier: 0.95,
            negative_importance_reduction: 0.2,
            negative_valence_reduction: 0.1,
            negative_decay_multiplier: 1.10,
            ignored_decay_multiplier: 1.05,
            max_importance: 1.0,
            min_importance: 0.0,
            max_valence: 1.0,
            min_valence: -1.0,
        }
    }
}

/// Feedback loop that modifies engram properties based on user interactions.
#[derive(Debug)]
pub struct FeedbackLoop {
    store: Arc<EngramStore>,
    config: FeedbackConfig,
}

impl FeedbackLoop {
    /// Creates a new feedback loop with the default configuration.
    pub fn new(store: Arc<EngramStore>) -> Self {
        Self {
            store,
            config: FeedbackConfig::default(),
        }
    }

    /// Creates a new feedback loop with a custom configuration.
    pub fn with_config(store: Arc<EngramStore>, config: FeedbackConfig) -> Self {
        Self { store, config }
    }

    /// Applies a feedback signal to a specific engram and persists the changes.
    pub async fn apply_feedback(
        &self,
        engram_id: Uuid,
        signal: FeedbackSignal,
    ) -> Result<Engram> {
        let mut engram = self
            .store
            .get_all_active()
            .await?
            .into_iter()
            .find(|e| e.id == engram_id)
            .ok_or(EngramError::NotFound(engram_id))?;

        self.apply_signal_to_engram(&mut engram, signal);
        self.store.store(engram.clone()).await?;

        info!(
            engram_id = %engram_id,
            signal = ?signal,
            importance = engram.biological.importance,
            valence = engram.emotional.valence,
            decay_rate = engram.biological.decay_rate,
            "Applied feedback to engram"
        );

        Ok(engram)
    }

    /// Applies a feedback signal to multiple engrams in a batch.
    pub async fn apply_feedback_batch(
        &self,
        engram_ids: &[Uuid],
        signal: FeedbackSignal,
    ) -> Result<usize> {
        let mut updated = 0;

        for &engram_id in engram_ids {
            match self.apply_feedback(engram_id, signal).await {
                Ok(_) => updated += 1,
                Err(e) => {
                    warn!(engram_id = %engram_id, error = %e, "Failed to apply feedback");
                }
            }
        }

        info!(
            signal = ?signal,
            total = engram_ids.len(),
            updated = updated,
            "Applied batch feedback"
        );

        Ok(updated)
    }

    /// Modifies the engram properties in memory according to the given signal.
    fn apply_signal_to_engram(&self, engram: &mut Engram, signal: FeedbackSignal) {
        match signal {
            FeedbackSignal::Positive => {
                engram.biological.importance = (engram.biological.importance
                    + self.config.positive_importance_boost)
                    .min(self.config.max_importance);
                engram.emotional.valence = (engram.emotional.valence
                    + self.config.positive_valence_boost)
                    .min(self.config.max_valence);
                engram.biological.decay_rate *= self.config.positive_decay_multiplier;

                debug!(
                    engram_id = %engram.id,
                    importance = engram.biological.importance,
                    valence = engram.emotional.valence,
                    decay_rate = engram.biological.decay_rate,
                    "Positive feedback applied"
                );
            }
            FeedbackSignal::Negative => {
                engram.biological.importance = (engram.biological.importance
                    - self.config.negative_importance_reduction)
                    .max(self.config.min_importance);
                engram.emotional.valence = (engram.emotional.valence
                    - self.config.negative_valence_reduction)
                    .max(self.config.min_valence);
                engram.biological.decay_rate *= self.config.negative_decay_multiplier;

                debug!(
                    engram_id = %engram.id,
                    importance = engram.biological.importance,
                    valence = engram.emotional.valence,
                    decay_rate = engram.biological.decay_rate,
                    "Negative feedback applied"
                );
            }
            FeedbackSignal::Ignored => {
                engram.biological.decay_rate *= self.config.ignored_decay_multiplier;

                debug!(
                    engram_id = %engram.id,
                    decay_rate = engram.biological.decay_rate,
                    "Ignored feedback applied (decay increased)"
                );
            }
            FeedbackSignal::ExplicitRemember => {
                engram.biological.importance = self.config.max_importance;
                engram.biological.decay_rate = 0.0;

                info!(
                    engram_id = %engram.id,
                    "Memory marked as permanent (explicit remember)"
                );
            }
            FeedbackSignal::ExplicitForget => {
                engram.biological.importance = self.config.min_importance;
                engram.biological.decay_rate = 1.0;

                info!(
                    engram_id = %engram.id,
                    "Memory marked for deletion (explicit forget)"
                );
            }
        }

        engram.metadata.access_count += 1;
        engram.metadata.last_accessed = chrono::Utc::now();
    }

    /// Returns a reference to the current feedback configuration.
    pub fn config(&self) -> &FeedbackConfig {
        &self.config
    }

    /// Replaces the current feedback configuration with a new one.
    pub fn set_config(&mut self, config: FeedbackConfig) {
        self.config = config;
    }
}

/// Builder for creating custom feedback configurations with validated bounds.
#[derive(Debug)]
pub struct FeedbackConfigBuilder {
    config: FeedbackConfig,
}

impl FeedbackConfigBuilder {
    /// Creates a new builder pre-populated with the default configuration.
    pub fn new() -> Self {
        Self {
            config: FeedbackConfig::default(),
        }
    }

    /// Sets the positive importance boost, clamped between 0.0 and 0.5.
    pub fn positive_importance_boost(mut self, value: f32) -> Self {
        self.config.positive_importance_boost = value.clamp(0.0, 0.5);
        self
    }

    /// Sets the positive valence boost, clamped between 0.0 and 0.2.
    pub fn positive_valence_boost(mut self, value: f32) -> Self {
        self.config.positive_valence_boost = value.clamp(0.0, 0.2);
        self
    }

    /// Sets the positive decay multiplier, clamped between 0.90 and 0.99.
    pub fn positive_decay_multiplier(mut self, value: f32) -> Self {
        self.config.positive_decay_multiplier = value.clamp(0.90, 0.99);
        self
    }

    /// Sets the negative importance reduction, clamped between 0.1 and 0.5.
    pub fn negative_importance_reduction(mut self, value: f32) -> Self {
        self.config.negative_importance_reduction = value.clamp(0.1, 0.5);
        self
    }

    /// Sets the negative valence reduction, clamped between 0.1 and 0.3.
    pub fn negative_valence_reduction(mut self, value: f32) -> Self {
        self.config.negative_valence_reduction = value.clamp(0.1, 0.3);
        self
    }

    /// Sets the negative decay multiplier, clamped between 1.05 and 1.20.
    pub fn negative_decay_multiplier(mut self, value: f32) -> Self {
        self.config.negative_decay_multiplier = value.clamp(1.05, 1.20);
        self
    }

    /// Sets the ignored decay multiplier, clamped between 1.01 and 1.10.
    pub fn ignored_decay_multiplier(mut self, value: f32) -> Self {
        self.config.ignored_decay_multiplier = value.clamp(1.01, 1.10);
        self
    }

    /// Builds and returns the finalized configuration.
    pub fn build(self) -> FeedbackConfig {
        self.config
    }
}

impl Default for FeedbackConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{BiologicalProperties, EmotionalProperties, EngramMetadata, MemoryType};

    fn in_memory_store() -> Arc<EngramStore> {
        let backend = Arc::new(irvin_storage::SqliteBackend::new_in_memory().unwrap());
        Arc::new(EngramStore::new(backend).unwrap())
    }

    fn create_test_engram() -> Engram {
        Engram {
            id: Uuid::new_v4(),
            content: "Test memory".to_string(),
            embedding: vec![0.1, 0.2, 0.3],
            metadata: EngramMetadata {
                created_at: chrono::Utc::now(),
                last_accessed: chrono::Utc::now(),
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
            consolidation: crate::types::ConsolidationState {
                consolidated: false,
                last_consolidated: None,
                source_engrams: vec![],
                confidence: 0.5,
            },
        }
    }

    #[tokio::test]
    async fn test_positive_feedback() {
        let store = in_memory_store();
        let engram = create_test_engram();
        store.store(engram.clone()).await.unwrap();

        let feedback = FeedbackLoop::new(store.clone());
        let updated = feedback
            .apply_feedback(engram.id, FeedbackSignal::Positive)
            .await
            .unwrap();

        assert!(updated.biological.importance > 0.5);
        assert!(updated.emotional.valence > 0.0);
        assert!(updated.biological.decay_rate < 0.5);
    }

    #[tokio::test]
    async fn test_negative_feedback() {
        let store = in_memory_store();
        let engram = create_test_engram();
        store.store(engram.clone()).await.unwrap();

        let feedback = FeedbackLoop::new(store.clone());
        let updated = feedback
            .apply_feedback(engram.id, FeedbackSignal::Negative)
            .await
            .unwrap();

        assert!(updated.biological.importance < 0.5);
        assert!(updated.emotional.valence < 0.0);
        assert!(updated.biological.decay_rate > 0.5);
    }

    #[tokio::test]
    async fn test_explicit_remember() {
        let store = in_memory_store();
        let engram = create_test_engram();
        store.store(engram.clone()).await.unwrap();

        let feedback = FeedbackLoop::new(store.clone());
        let updated = feedback
            .apply_feedback(engram.id, FeedbackSignal::ExplicitRemember)
            .await
            .unwrap();

        assert_eq!(updated.biological.importance, 1.0);
        assert_eq!(updated.biological.decay_rate, 0.0);
    }

    #[tokio::test]
    async fn test_explicit_forget() {
        let store = in_memory_store();
        let engram = create_test_engram();
        store.store(engram.clone()).await.unwrap();

        let feedback = FeedbackLoop::new(store.clone());
        let updated = feedback
            .apply_feedback(engram.id, FeedbackSignal::ExplicitForget)
            .await
            .unwrap();

        assert_eq!(updated.biological.importance, 0.0);
        assert_eq!(updated.biological.decay_rate, 1.0);
    }

    #[tokio::test]
    async fn test_batch_feedback() {
        let store = in_memory_store();
        let engram1 = create_test_engram();
        let engram2 = create_test_engram();
        store.store(engram1.clone()).await.unwrap();
        store.store(engram2.clone()).await.unwrap();

        let feedback = FeedbackLoop::new(store.clone());
        let updated = feedback
            .apply_feedback_batch(&[engram1.id, engram2.id], FeedbackSignal::Positive)
            .await
            .unwrap();

        assert_eq!(updated, 2);
    }

    #[test]
    fn test_config_builder() {
        let config = FeedbackConfigBuilder::new()
            .positive_importance_boost(0.2)
            .positive_valence_boost(0.1)
            .positive_decay_multiplier(0.90)
            .negative_importance_reduction(0.3)
            .build();

        assert_eq!(config.positive_importance_boost, 0.2);
        assert_eq!(config.positive_valence_boost, 0.1);
        assert_eq!(config.positive_decay_multiplier, 0.90);
        assert_eq!(config.negative_importance_reduction, 0.3);
    }

    #[test]
    fn test_config_clamping() {
        let config = FeedbackConfigBuilder::new()
            .positive_importance_boost(1.0)
            .positive_decay_multiplier(0.5)
            .build();

        assert_eq!(config.positive_importance_boost, 0.5);
        assert_eq!(config.positive_decay_multiplier, 0.90);
    }

    #[tokio::test]
    async fn test_apply_feedback_batch_continues_on_missing_engram() {
        let store = in_memory_store();
        let engram1 = create_test_engram();
        store.store(engram1.clone()).await.unwrap();

        let missing_id = uuid::Uuid::new_v4();
        let feedback = FeedbackLoop::new(store.clone());

        let updated = feedback
            .apply_feedback_batch(&[engram1.id, missing_id], FeedbackSignal::Positive)
            .await
            .unwrap();

        assert_eq!(updated, 1);

        let all = store.get_all_active().await.unwrap();
        let updated_engram = all.iter().find(|e| e.id == engram1.id).unwrap();
        assert!(updated_engram.biological.importance > 0.5);
    }

    #[test]
    fn test_feedback_config_builder_clamps_positive_boost() {
        let config = FeedbackConfigBuilder::new()
            .positive_importance_boost(10.0)
            .positive_valence_boost(10.0)
            .positive_decay_multiplier(0.1)
            .build();

        assert_eq!(config.positive_importance_boost, 0.5);
        assert_eq!(config.positive_valence_boost, 0.2);
        assert_eq!(config.positive_decay_multiplier, 0.90);
    }

    #[test]
    fn test_feedback_config_builder_clamps_negative_reduction() {
        let config = FeedbackConfigBuilder::new()
            .negative_importance_reduction(-5.0)
            .negative_valence_reduction(-5.0)
            .negative_decay_multiplier(50.0)
            .build();

        assert_eq!(config.negative_importance_reduction, 0.1);
        assert_eq!(config.negative_valence_reduction, 0.1);
        assert_eq!(config.negative_decay_multiplier, 1.20);
    }

    #[tokio::test]
    async fn test_explicit_forget_sets_decay_to_maximum() {
        let store = in_memory_store();
        let engram = create_test_engram();
        store.store(engram.clone()).await.unwrap();

        let feedback = FeedbackLoop::new(store.clone());
        let updated = feedback
            .apply_feedback(engram.id, FeedbackSignal::ExplicitForget)
            .await
            .unwrap();

        assert_eq!(updated.biological.importance, 0.0);
        assert_eq!(updated.biological.decay_rate, 1.0);
    }
}
