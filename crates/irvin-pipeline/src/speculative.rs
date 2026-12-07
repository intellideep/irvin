//! Speculative pruning with parallel mask evaluation.
//!
//! This module implements a speculative compression strategy that generates multiple
//! candidate masks with varying temperatures, evaluates them concurrently using semantic
//! integrity verification, and selects the optimal mask based on a composite score
//! balancing integrity preservation against compression ratio.
//!
//! The algorithm operates in four phases: first, it obtains base probabilities from
//! the policy model; then it generates k candidate masks by sampling from temperature-scaled
//! probability distributions; third, it applies hard constraints ensuring critical blocks,
//! lineage-protected symbols, and recent messages are always preserved; finally, it evaluates
//! all candidates concurrently and selects the one with the highest integrity score while
//! penalizing excessive token retention.

use crate::mask::SymbolLineageTracker;
use crate::verifier::IntegrityVerifierWrapper;
use irvin_core::{BlockType, IrvinError, MessageBlock, Result};
use irvin_inference::OnnxEngine;
use ndarray::Array2;
use rand::Rng;
use std::collections::HashSet;
use std::sync::Arc;
use tracing::{debug, info};

/// Configuration for speculative pruning behavior.
///
/// Controls how many candidate masks are generated, how temperature scaling is applied,
/// and what penalty is imposed for excessive token retention. Higher temperatures produce
/// more aggressive compression, while lower temperatures preserve more content.
#[derive(Debug, Clone)]
pub struct SpeculativeConfig {
    /// Number of candidate masks to generate and evaluate concurrently
    pub k_candidates: usize,
    /// Base temperature for sigmoid scaling of policy probabilities
    pub base_temperature: f32,
    /// Temperature increment applied per candidate index
    pub temperature_step: f32,
    /// Base tau threshold for policy decisions (unused in current implementation)
    pub base_tau: f32,
    /// Penalty coefficient subtracted from integrity score when retention exceeds 60%
    pub ratio_penalty: f32,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            k_candidates: 3,
            base_temperature: 0.5,
            temperature_step: 0.5,
            base_tau: 0.45,
            ratio_penalty: 0.15,
        }
    }
}

/// Speculative pruner that evaluates multiple compression masks in parallel.
///
/// Uses the ONNX inference engine to obtain base policy probabilities, then generates
/// multiple candidate masks by sampling from temperature-scaled distributions. Each
/// candidate is evaluated using the semantic integrity verifier, and the mask with
/// the highest composite score is selected.
#[derive(Debug)]
pub struct SpeculativePruner {
    engine: Arc<OnnxEngine>,
    verifier: Arc<IntegrityVerifierWrapper>,
    config: SpeculativeConfig,
}

impl SpeculativePruner {
    /// Creates a new speculative pruner with the specified configuration.
    ///
    /// The pruner requires an ONNX inference engine for policy prediction and an
    /// integrity verifier for evaluating candidate masks. The configuration controls
    /// how many candidates are generated and how aggressively temperature scaling
    /// is applied.
    #[must_use]
    pub fn new(
        engine: Arc<OnnxEngine>,
        verifier: Arc<IntegrityVerifierWrapper>,
        config: SpeculativeConfig,
    ) -> Self {
        info!(
            "SpeculativePruner initialized: k={}, temp={:.2}, step={:.2}",
            config.k_candidates, config.base_temperature, config.temperature_step
        );
        Self {
            engine,
            verifier,
            config,
        }
    }

    /// Generates candidate masks and selects the best one based on integrity scoring.
    ///
    /// The algorithm proceeds in four phases: (1) obtain base probabilities from the
    /// policy model, (2) generate k candidate masks with varying temperatures, (3) apply
    /// hard rules ensuring critical blocks and lineage-protected symbols are preserved,
    /// and (4) evaluate all candidates concurrently and select the highest-scoring mask.
    ///
    /// Returns a tuple containing the best mask and its integrity score. If the narrative
    /// is empty, returns an empty mask with perfect integrity.
    pub async fn select_best_mask(
        &self,
        states: &Array2<f32>,
        narrative: &[MessageBlock],
        ledger: &[MessageBlock],
        ledger_symbols: &HashSet<String>,
    ) -> Result<(Vec<f32>, f32)> {
        if narrative.is_empty() {
            return Ok((Vec::new(), 1.0));
        }

        let policy = self.engine.policy()?;
        let base_probs = policy.predict(states).await?;
        let base_probs_vec: Vec<f32> = base_probs.iter().copied().collect();

        let candidates = self.generate_candidates(&base_probs_vec, narrative, ledger_symbols);
        debug!("Generated {} candidate masks", candidates.len());

        let evaluations = self.evaluate_concurrent(&candidates, narrative, ledger).await?;

        let (best_idx, best_score, best_integrity) = evaluations
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(idx, (_, score, integrity))| (idx, *score, *integrity))
            .unwrap_or((0, 0.0, 0.0));

        debug!(
            "Speculative selection: candidate={}, score={:.3}, integrity={:.3}",
            best_idx, best_score, best_integrity
        );

        Ok((candidates[best_idx].clone(), best_integrity))
    }

    fn generate_candidates(
        &self,
        base_probs: &[f32],
        narrative: &[MessageBlock],
        ledger_symbols: &HashSet<String>,
    ) -> Vec<Vec<f32>> {
        let mut candidates = Vec::with_capacity(self.config.k_candidates);
        let mut rng = rand::thread_rng();

        for i in 0..self.config.k_candidates {
            let temperature = self.config.base_temperature + (i as f32 * self.config.temperature_step);
            let inv_temp = 1.0 / temperature;

            let scaled_probs: Vec<f32> = base_probs
                .iter()
                .map(|&p| {
                    let logit = (p / (1.0 - p + 1e-8)).ln();
                    let scaled = logit * inv_temp;
                    1.0 / (1.0 + (-scaled).exp())
                })
                .collect();

            let mut mask: Vec<f32> = scaled_probs
                .iter()
                .map(|&p| if rng.gen::<f32>() < p { 1.0 } else { 0.0 })
                .collect();

            self.apply_hard_rules(&mut mask, narrative);

            SymbolLineageTracker::apply_lineage_override(
                &mut mask,
                narrative,
                "code",
                ledger_symbols,
            );

            candidates.push(mask);
        }

        candidates
    }

    fn apply_hard_rules(&self, mask: &mut [f32], narrative: &[MessageBlock]) {
        let n = narrative.len();

        for (i, block) in narrative.iter().enumerate() {
            if matches!(
                block.block_type,
                BlockType::System | BlockType::Constraint | BlockType::ToolCall
            ) {
                mask[i] = 1.0;
            }

            if matches!(block.block_type, BlockType::ToolOutput | BlockType::Error) {
                mask[i] = 1.0;
            }
        }

        if n >= 3 {
            for i in (n - 3)..n {
                mask[i] = 1.0;
            }
        } else {
            for m in mask.iter_mut() {
                *m = 1.0;
            }
        }

        if mask.iter().all(|&m| m < 0.5) {
            if let Some(last) = mask.last_mut() {
                *last = 1.0;
            }
        }
    }

    async fn evaluate_concurrent(
        &self,
        candidates: &[Vec<f32>],
        narrative: &[MessageBlock],
        ledger: &[MessageBlock],
    ) -> Result<Vec<(Vec<f32>, f32, f32)>> {
        let mut handles = Vec::with_capacity(candidates.len());

        for mask in candidates {
            let mask_clone = mask.clone();
            let narrative_clone = narrative.to_vec();
            let ledger_clone = ledger.to_vec();
            let verifier = Arc::clone(&self.verifier);
            let ratio_penalty = self.config.ratio_penalty;

            let handle = tokio::spawn(async move {
                Self::evaluate_single(
                    &mask_clone,
                    &narrative_clone,
                    &ledger_clone,
                    &verifier,
                    ratio_penalty,
                )
                .await
            });
            handles.push((mask.clone(), handle));
        }

        let mut results = Vec::with_capacity(handles.len());
        for (mask, handle) in handles {
            match handle.await {
                Ok(Ok((integrity, score))) => {
                    results.push((mask, score, integrity));
                }
                Ok(Err(e)) => {
                    debug!("Verifier failed for candidate: {}", e);
                    results.push((mask, 0.0, 0.0));
                }
                Err(e) => {
                    return Err(IrvinError::internal(format!(
                        "Task join error in speculative evaluation: {}",
                        e
                    )));
                }
            }
        }

        Ok(results)
    }

    async fn evaluate_single(
        mask: &[f32],
        narrative: &[MessageBlock],
        ledger: &[MessageBlock],
        verifier: &IntegrityVerifierWrapper,
        ratio_penalty: f32,
    ) -> Result<(f32, f32)> {
        let compressed_narrative: Vec<MessageBlock> = narrative
            .iter()
            .zip(mask.iter())
            .filter(|(_, &m)| m > 0.5)
            .map(|(b, _)| b.clone())
            .collect();
        let mut final_context = ledger.to_vec();
        final_context.extend(compressed_narrative);
        let mut original_context = ledger.to_vec();
        original_context.extend(narrative.iter().cloned());

        let integrity = verifier.verify(&original_context, &final_context).await?;

        if integrity <= 0.0 || integrity.is_nan() {
            return Err(IrvinError::internal("Verifier failed: invalid integrity score"));
        }

        let ratio = if narrative.is_empty() {
            1.0
        } else {
            final_context.len() as f32 / original_context.len() as f32
        };
        let score = integrity - if ratio > 0.6 { ratio_penalty } else { 0.0 };
        Ok((integrity, score))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_core::BlockType;

    fn make_block(content: &str, block_type: BlockType) -> MessageBlock {
        MessageBlock::new("test".into(), content.into(), block_type)
    }

    fn make_pruner() -> SpeculativePruner {
        let engine = Arc::new(irvin_inference::OnnxEngine::new_empty());
        let verifier = Arc::new(IntegrityVerifierWrapper::new_for_testing());
        SpeculativePruner::new(engine, verifier, SpeculativeConfig::default())
    }

    #[test]
    fn config_defaults_are_sensible() {
        let config = SpeculativeConfig::default();
        assert_eq!(config.k_candidates, 3);
        assert!((config.base_temperature - 0.5).abs() < 0.01);
        assert!((config.temperature_step - 0.5).abs() < 0.01);
        assert!((config.base_tau - 0.45).abs() < 0.01);
        assert!((config.ratio_penalty - 0.15).abs() < 0.01);
    }

    #[test]
    fn apply_hard_rules_preserves_system_blocks() {
        let pruner = make_pruner();
        let narrative = vec![
            make_block("system prompt", BlockType::System),
            make_block("user message", BlockType::User),
            make_block("constraint", BlockType::Constraint),
        ];
        let mut mask = vec![0.0; 3];
        pruner.apply_hard_rules(&mut mask, &narrative);

        assert_eq!(mask[0], 1.0, "System blocks must be preserved");
        assert_eq!(mask[2], 1.0, "Constraint blocks must be preserved");
    }

    #[test]
    fn apply_hard_rules_preserves_tool_calls() {
        let pruner = make_pruner();
        let narrative = vec![
            make_block("tool call", BlockType::ToolCall),
            make_block("tool output", BlockType::ToolOutput),
            make_block("error", BlockType::Error),
        ];
        let mut mask = vec![0.0; 3];
        pruner.apply_hard_rules(&mut mask, &narrative);

        assert_eq!(mask[0], 1.0, "ToolCall must be preserved");
        assert_eq!(mask[1], 1.0, "ToolOutput must be preserved");
        assert_eq!(mask[2], 1.0, "Error blocks must be preserved");
    }

    #[test]
    fn apply_hard_rules_preserves_last_three_messages() {
        let pruner = make_pruner();
        let narrative: Vec<MessageBlock> = (0..5)
            .map(|i| make_block(&format!("msg {}", i), BlockType::User))
            .collect();
        let mut mask = vec![0.0; 5];
        pruner.apply_hard_rules(&mut mask, &narrative);

        assert_eq!(mask[0], 0.0, "Old messages can be dropped");
        assert_eq!(mask[1], 0.0);
        assert_eq!(mask[2], 1.0, "Third-to-last must be preserved");
        assert_eq!(mask[3], 1.0, "Second-to-last must be preserved");
        assert_eq!(mask[4], 1.0, "Last message must be preserved");
    }

    #[test]
    fn apply_hard_rules_preserves_all_when_few_messages() {
        let pruner = make_pruner();
        let narrative = vec![
            make_block("msg 1", BlockType::User),
            make_block("msg 2", BlockType::Assistant),
        ];
        let mut mask = vec![0.0; 2];
        pruner.apply_hard_rules(&mut mask, &narrative);

        assert_eq!(mask[0], 1.0);
        assert_eq!(mask[1], 1.0);
    }

    #[test]
    fn apply_hard_rules_never_produces_empty_mask() {
        let pruner = make_pruner();
        let narrative: Vec<MessageBlock> = (0..5)
            .map(|i| make_block(&format!("msg {}", i), BlockType::User))
            .collect();
        let mut mask = vec![0.0; 5];
        pruner.apply_hard_rules(&mut mask, &narrative);

        assert!(
            mask.iter().any(|&m| m >= 0.5),
            "Mask must never be completely empty after hard rules"
        );
    }

    #[test]
    fn select_best_mask_returns_empty_for_empty_narrative() {
        let pruner = make_pruner();
        let rt = tokio::runtime::Runtime::new().unwrap();
        let result = rt.block_on(async {
            pruner
                .select_best_mask(
                    &Array2::zeros((0, 517)),
                    &[],
                    &[],
                    &HashSet::new(),
                )
                .await
        });
        let (mask, integrity) = result.unwrap();
        assert!(mask.is_empty());
        assert!((integrity - 1.0).abs() < f32::EPSILON);
    }

    #[test]
    fn generate_candidates_produces_correct_count() {
        let config = SpeculativeConfig {
            k_candidates: 5,
            ..Default::default()
        };
        let engine = Arc::new(irvin_inference::OnnxEngine::new_empty());
        let verifier = Arc::new(IntegrityVerifierWrapper::new_for_testing());
        let pruner = SpeculativePruner::new(engine, verifier, config);

        let base_probs = vec![0.5; 4];
        let narrative: Vec<MessageBlock> = (0..4)
            .map(|i| make_block(&format!("msg {}", i), BlockType::User))
            .collect();
        let candidates = pruner.generate_candidates(&base_probs, &narrative, &HashSet::new());
        assert_eq!(candidates.len(), 5);
    }

    #[test]
    fn generate_candidates_respects_hard_rules() {
        let config = SpeculativeConfig {
            k_candidates: 3,
            ..Default::default()
        };
        let engine = Arc::new(irvin_inference::OnnxEngine::new_empty());
        let verifier = Arc::new(IntegrityVerifierWrapper::new_for_testing());
        let pruner = SpeculativePruner::new(engine, verifier, config);

        let base_probs = vec![0.1; 3];
        let narrative = vec![
            make_block("system", BlockType::System),
            make_block("user", BlockType::User),
            make_block("constraint", BlockType::Constraint),
        ];
        let candidates = pruner.generate_candidates(&base_probs, &narrative, &HashSet::new());
        for (i, mask) in candidates.iter().enumerate() {
            assert_eq!(mask[0], 1.0, "candidate {} must preserve system block", i);
            assert_eq!(mask[2], 1.0, "candidate {} must preserve constraint", i);
        }
    }

    #[tokio::test]
    async fn evaluate_single_handles_verifier_failure() {
        let verifier = IntegrityVerifierWrapper::new_failing_for_testing();

        let mask = vec![1.0, 1.0];
        let narrative = vec![
            MessageBlock::new("user".into(), "hello".into(), BlockType::User),
            MessageBlock::new("user".into(), "world".into(), BlockType::User),
        ];
        let ledger = vec![];

        let result = SpeculativePruner::evaluate_single(
            &mask, &narrative, &ledger, &verifier, 0.15,
        ).await;

        assert!(
            result.is_ok(),
            "evaluate_single should handle degraded verifier via cosine fallback, got: {:?}",
            result.err()
        );
        let (integrity, score) = result.unwrap();
        assert!(
            (0.0..=1.0).contains(&integrity),
            "fallback integrity must be in [0,1], got {integrity}"
        );
        assert!(
            score <= integrity,
            "score must be <= integrity (ratio_penalty applied), got score={score}, integrity={integrity}"
        );
    }
}
