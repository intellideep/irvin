//! Ebbinghaus forgetting curve implementation for memory decay.
//!
//! This module implements the Ebbinghaus forgetting curve, which models how memories fade over
//! time if not accessed or reinforced. The forgetting curve is defined as R = e^(-t/S), where
//! R is memory retention from 0.0 to 1.0, t is time elapsed since last access in hours, and S
//! is memory strength or stability.
//!
//! Different memory types have different stability characteristics. Episodic memories decay
//! fastest, semantic memories are more stable, and procedural memories are very stable.
//! Emotional memories with high valence also have increased stability. The module provides
//! methods to calculate current retention, determine when memories should be pruned, and
//! predict when memories will fall below the pruning threshold.

use crate::types::Engram;
use chrono::Utc;
use std::f32::consts::E;

/// Configuration for the Ebbinghaus decay model.
///
/// This structure defines the parameters that control how quickly memories decay over time.
/// Different memory types and emotional states can have different decay rates through the
/// strength multipliers.
#[derive(Debug, Clone)]
pub struct DecayConfig {
    /// Base memory strength for new memories. Higher values mean slower decay.
    pub base_strength: f32,
    /// Multiplier applied to semantic memories. Semantic memories are more stable than
    /// episodic memories.
    pub semantic_strength_multiplier: f32,
    /// Multiplier applied to procedural memories. Procedural memories are very stable.
    pub procedural_strength_multiplier: f32,
    /// Multiplier applied to emotional memories with high absolute valence. Emotional
    /// memories tend to be more memorable.
    pub emotional_strength_multiplier: f32,
    /// Minimum retention threshold. Memories with retention below this value are candidates
    /// for pruning.
    pub min_retention_threshold: f32,
    /// Time unit for decay calculations in hours. This scales the time parameter in the
    /// forgetting curve formula.
    pub time_unit_hours: f32,
}

impl Default for DecayConfig {
    fn default() -> Self {
        Self {
            base_strength: 1.0,
            semantic_strength_multiplier: 3.0,
            procedural_strength_multiplier: 5.0,
            emotional_strength_multiplier: 2.0,
            min_retention_threshold: 0.1,
            time_unit_hours: 1.0,
        }
    }
}

/// Ebbinghaus forgetting curve implementation.
///
/// This structure provides methods to calculate memory retention over time, determine memory
/// strength based on engram properties, and predict when memories should be pruned.
#[derive(Debug)]
pub struct EbbinghausDecay {
    config: DecayConfig,
}

impl EbbinghausDecay {
    /// Create a new Ebbinghaus decay model with the specified configuration.
    pub fn new(config: DecayConfig) -> Self {
        Self { config }
    }

    /// Calculate memory retention after a given time elapsed.
    ///
    /// The retention is calculated using the Ebbinghaus forgetting curve formula:
    /// R = e^(-t/S), where t is the time elapsed and S is the memory strength.
    ///
    /// Returns a retention value between 0.0 and 1.0. If strength is zero or negative,
    /// returns 0.0 immediately.
    pub fn calculate_retention(&self, hours_elapsed: f32, strength: f32) -> f32 {
        if strength <= 0.0 {
            return 0.0;
        }

        let t = hours_elapsed / self.config.time_unit_hours;
        let retention = E.powf(-t / strength);

        retention.clamp(0.0, 1.0)
    }

    /// Calculate memory strength based on engram properties.
    ///
    /// The strength is determined by starting with the base strength and applying multipliers
    /// based on memory type, emotional valence, importance, and access count. Semantic and
    /// procedural memories have higher strength multipliers than episodic memories. Memories
    /// with high emotional valence also receive a strength boost. Higher importance and more
    /// frequent access increase the strength.
    ///
    /// Returns the calculated memory strength, with a minimum value of 0.1.
    pub fn calculate_strength(&self, engram: &Engram) -> f32 {
        let mut strength = self.config.base_strength;

        match engram.biological.memory_type {
            crate::types::MemoryType::Episodic => {
                // Episodic memories use base strength
            }
            crate::types::MemoryType::Semantic => {
                strength *= self.config.semantic_strength_multiplier;
            }
            crate::types::MemoryType::Procedural => {
                strength *= self.config.procedural_strength_multiplier;
            }
        }

        if engram.emotional.valence.abs() > 0.5 {
            strength *= self.config.emotional_strength_multiplier;
        }

        strength *= 1.0 + engram.biological.importance;

        let access_boost = (engram.metadata.access_count as f32).ln_1p() * 0.1;
        strength *= 1.0 + access_boost;

        strength.max(0.1)
    }

    /// Calculate current retention for an engram.
    ///
    /// Computes the time elapsed since the engram was last accessed and uses the engram's
    /// calculated strength to determine current retention using the forgetting curve.
    ///
    /// Returns a retention value between 0.0 and 1.0.
    pub fn current_retention(&self, engram: &Engram) -> f32 {
        let hours_elapsed = (Utc::now() - engram.metadata.last_accessed)
            .num_hours()
            .max(0) as f32;

        let strength = self.calculate_strength(engram);
        self.calculate_retention(hours_elapsed, strength)
    }

    /// Check if an engram should be pruned based on its current retention.
    ///
    /// An engram should be pruned if its current retention falls below the configured
    /// minimum retention threshold.
    ///
    /// Returns true if the engram should be pruned, false otherwise.
    pub fn should_prune(&self, engram: &Engram) -> bool {
        let retention = self.current_retention(engram);
        retention < self.config.min_retention_threshold
    }

    /// Predict when an engram will fall below the pruning threshold.
    ///
    /// Calculates the time in hours until the engram's retention will drop below the
    /// minimum retention threshold, based on its current strength. This is useful for
    /// scheduling maintenance operations or predicting memory loss.
    ///
    /// Returns the hours until pruning, or None if the calculation results in NaN or
    /// infinity (which can happen with invalid strength values).
    pub fn predict_prune_time(&self, engram: &Engram) -> Option<f32> {
        let strength = self.calculate_strength(engram);

        if strength <= 0.0 {
            return Some(0.0);
        }

        // Solve: min_retention = e^(-t/S)
        // t = -S * ln(min_retention)
        let t = -strength * self.config.min_retention_threshold.ln();

        if t.is_nan() || t.is_infinite() {
            return None;
        }

        Some(t * self.config.time_unit_hours)
    }

    /// Get a reference to the current configuration.
    pub fn config(&self) -> &DecayConfig {
        &self.config
    }

    /// Update the configuration.
    pub fn set_config(&mut self, config: DecayConfig) {
        self.config = config;
    }
}

/// Builder for creating custom decay configurations.
///
/// This builder provides a fluent interface for constructing DecayConfig instances with
/// custom parameters. All setter methods apply appropriate clamping to ensure valid values.
#[derive(Debug)]
pub struct DecayConfigBuilder {
    config: DecayConfig,
}

impl DecayConfigBuilder {
    /// Create a new builder with default configuration.
    pub fn new() -> Self {
        Self {
            config: DecayConfig::default(),
        }
    }

    /// Set the base memory strength. Values below 0.1 are clamped to 0.1.
    pub fn base_strength(mut self, value: f32) -> Self {
        self.config.base_strength = value.max(0.1);
        self
    }

    /// Set the semantic strength multiplier. Values below 1.0 are clamped to 1.0.
    pub fn semantic_strength_multiplier(mut self, value: f32) -> Self {
        self.config.semantic_strength_multiplier = value.max(1.0);
        self
    }

    /// Set the procedural strength multiplier. Values below 1.0 are clamped to 1.0.
    pub fn procedural_strength_multiplier(mut self, value: f32) -> Self {
        self.config.procedural_strength_multiplier = value.max(1.0);
        self
    }

    /// Set the emotional strength multiplier. Values below 1.0 are clamped to 1.0.
    pub fn emotional_strength_multiplier(mut self, value: f32) -> Self {
        self.config.emotional_strength_multiplier = value.max(1.0);
        self
    }

    /// Set the minimum retention threshold. Values are clamped to the range 0.0 to 1.0.
    pub fn min_retention_threshold(mut self, value: f32) -> Self {
        self.config.min_retention_threshold = value.clamp(0.0, 1.0);
        self
    }

    /// Set the time unit in hours. Values below 0.1 are clamped to 0.1.
    pub fn time_unit_hours(mut self, value: f32) -> Self {
        self.config.time_unit_hours = value.max(0.1);
        self
    }

    /// Build the configuration.
    pub fn build(self) -> DecayConfig {
        self.config
    }
}

impl Default for DecayConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{
        BiologicalProperties, ConsolidationState, EmotionalProperties, EngramMetadata, MemoryType,
    };
    use chrono::{Duration, Utc};

    fn create_test_engram(
        memory_type: MemoryType,
        valence: f32,
        importance: f32,
        days_old: i64,
    ) -> Engram {
        Engram {
            id: uuid::Uuid::new_v4(),
            content: "Test memory".to_string(),
            embedding: vec![0.1, 0.2, 0.3],
            metadata: EngramMetadata {
                created_at: Utc::now() - Duration::days(days_old),
                last_accessed: Utc::now() - Duration::days(days_old),
                access_count: 0,
                agents_involved: vec![],
                context_tags: vec![],
                project_id: None,
                file_paths: vec![],
                symbols: vec![],
            },
            emotional: EmotionalProperties {
                valence,
                arousal: 0.5,
            },
            biological: BiologicalProperties {
                importance,
                decay_rate: 0.5,
                memory_type,
            },
            consolidation: ConsolidationState {
                consolidated: false,
                last_consolidated: None,
                source_engrams: vec![],
                confidence: 0.5,
            },
        }
    }

    #[test]
    fn test_calculate_retention() {
        let decay = EbbinghausDecay::new(DecayConfig::default());

        // At t=0, retention should be 1.0
        let retention = decay.calculate_retention(0.0, 1.0);
        assert_eq!(retention, 1.0);

        // At t=strength, retention should be approximately 0.37 (1/e)
        let retention = decay.calculate_retention(1.0, 1.0);
        assert!((retention - 0.37).abs() < 0.01);

        // At t=2*strength, retention should be approximately 0.14 (1/e^2)
        let retention = decay.calculate_retention(2.0, 1.0);
        assert!((retention - 0.14).abs() < 0.01);
    }

    #[test]
    fn test_calculate_retention_zero_strength() {
        let decay = EbbinghausDecay::new(DecayConfig::default());
        let retention = decay.calculate_retention(1.0, 0.0);
        assert_eq!(retention, 0.0);
    }

    #[test]
    fn test_calculate_retention_negative_strength() {
        let decay = EbbinghausDecay::new(DecayConfig::default());
        let retention = decay.calculate_retention(1.0, -1.0);
        assert_eq!(retention, 0.0);
    }

    #[test]
    fn test_calculate_strength_episodic() {
        let decay = EbbinghausDecay::new(DecayConfig::default());
        let engram = create_test_engram(MemoryType::Episodic, 0.0, 0.5, 0);

        let strength = decay.calculate_strength(&engram);
        assert!(strength > 0.0);
        assert!(strength < 2.0);
    }

    #[test]
    fn test_calculate_strength_semantic() {
        let decay = EbbinghausDecay::new(DecayConfig::default());
        let engram = create_test_engram(MemoryType::Semantic, 0.0, 0.5, 0);

        let strength = decay.calculate_strength(&engram);
        assert!(strength > 2.0);
    }

    #[test]
    fn test_calculate_strength_procedural() {
        let decay = EbbinghausDecay::new(DecayConfig::default());
        let engram = create_test_engram(MemoryType::Procedural, 0.0, 0.5, 0);

        let strength = decay.calculate_strength(&engram);
        assert!(strength > 4.0);
    }

    #[test]
    fn test_calculate_strength_emotional() {
        let decay = EbbinghausDecay::new(DecayConfig::default());
        let neutral = create_test_engram(MemoryType::Episodic, 0.0, 0.5, 0);
        let emotional = create_test_engram(MemoryType::Episodic, 0.8, 0.5, 0);

        let neutral_strength = decay.calculate_strength(&neutral);
        let emotional_strength = decay.calculate_strength(&emotional);

        assert!(emotional_strength > neutral_strength);
    }

    #[test]
    fn test_calculate_strength_negative_emotional() {
        let decay = EbbinghausDecay::new(DecayConfig::default());
        let neutral = create_test_engram(MemoryType::Episodic, 0.0, 0.5, 0);
        let emotional = create_test_engram(MemoryType::Episodic, -0.8, 0.5, 0);

        let neutral_strength = decay.calculate_strength(&neutral);
        let emotional_strength = decay.calculate_strength(&emotional);

        assert!(emotional_strength > neutral_strength);
    }

    #[test]
    fn test_current_retention() {
        let decay = EbbinghausDecay::new(DecayConfig::default());
        let recent = create_test_engram(MemoryType::Episodic, 0.0, 0.5, 1);
        let old = create_test_engram(MemoryType::Episodic, 0.0, 0.5, 30);

        let recent_retention = decay.current_retention(&recent);
        let old_retention = decay.current_retention(&old);

        assert!(recent_retention > old_retention);
    }

    #[test]
    fn test_should_prune() {
        let config = DecayConfig {
            min_retention_threshold: 0.1,
            ..Default::default()
        };
        let decay = EbbinghausDecay::new(config);

        let recent = create_test_engram(MemoryType::Episodic, 0.0, 0.5, 0);
        let very_old = create_test_engram(MemoryType::Episodic, 0.0, 0.1, 365);

        assert!(!decay.should_prune(&recent));
        assert!(decay.should_prune(&very_old));
    }

    #[test]
        fn test_predict_prune_time_zero_strength() {
            let decay = EbbinghausDecay::new(DecayConfig::default());
            let engram = create_test_engram(MemoryType::Episodic, 0.0, -1.0, 0);
            let prune_time = decay.predict_prune_time(&engram);
            assert!(prune_time.is_some());
            assert!((prune_time.unwrap() - 0.23025851).abs() < 0.01);
        }

    #[test]
    fn test_decay_config_builder() {
        let config = DecayConfigBuilder::new()
            .base_strength(2.0)
            .semantic_strength_multiplier(4.0)
            .procedural_strength_multiplier(6.0)
            .emotional_strength_multiplier(3.0)
            .min_retention_threshold(0.2)
            .time_unit_hours(2.0)
            .build();

        assert_eq!(config.base_strength, 2.0);
        assert_eq!(config.semantic_strength_multiplier, 4.0);
        assert_eq!(config.procedural_strength_multiplier, 6.0);
        assert_eq!(config.emotional_strength_multiplier, 3.0);
        assert_eq!(config.min_retention_threshold, 0.2);
        assert_eq!(config.time_unit_hours, 2.0);
    }

    #[test]
    fn test_decay_config_clamping() {
        let config = DecayConfigBuilder::new()
            .base_strength(0.0)
            .min_retention_threshold(1.5)
            .time_unit_hours(0.0)
            .build();

        assert_eq!(config.base_strength, 0.1);
        assert_eq!(config.min_retention_threshold, 1.0);
        assert_eq!(config.time_unit_hours, 0.1);
    }

    #[test]
    fn test_decay_config_builder_defaults() {
        let config = DecayConfigBuilder::default().build();
        let default_config = DecayConfig::default();

        assert_eq!(config.base_strength, default_config.base_strength);
        assert_eq!(
            config.semantic_strength_multiplier,
            default_config.semantic_strength_multiplier
        );
        assert_eq!(
            config.procedural_strength_multiplier,
            default_config.procedural_strength_multiplier
        );
        assert_eq!(
            config.emotional_strength_multiplier,
            default_config.emotional_strength_multiplier
        );
        assert_eq!(
            config.min_retention_threshold,
            default_config.min_retention_threshold
        );
        assert_eq!(config.time_unit_hours, default_config.time_unit_hours);
    }

    #[test]
    fn test_set_config() {
        let mut decay = EbbinghausDecay::new(DecayConfig::default());
        let new_config = DecayConfig {
            base_strength: 2.0,
            ..Default::default()
        };

        decay.set_config(new_config.clone());
        assert_eq!(decay.config().base_strength, 2.0);
    }
}
