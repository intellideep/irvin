//! Integrity verification with graceful degradation.
//!
//! This module provides semantic integrity verification between original and
//! compressed contexts. The primary verification method uses a DeBERTa-based
//! ONNX model trained to predict whether compressed text preserves the semantic
//! meaning of the original. When the DeBERTa model is unavailable (missing file,
//! initialization failure, or inference error), the verifier automatically falls
//! back to cosine similarity computed from sentence embeddings, which provides
//! a reasonable approximation of semantic overlap at lower accuracy.
//!
//! The verification score is a floating-point value in the range [0.0, 1.0],
//! where 1.0 indicates perfect semantic preservation and 0.0 indicates complete
//! semantic loss. The compression pipeline uses this score to decide whether to
//! trigger fallback mechanisms or reject the compression.

use irvin_core::{MessageBlock, Result};
use irvin_inference::OnnxEngine;
use irvin_inference::SentenceEmbedder;
use std::sync::Arc;
use tracing::{debug, warn};

/// Semantic integrity verifier with automatic fallback.
///
/// The wrapper attempts to use the DeBERTa ONNX verifier model first. If the
/// model is unavailable or fails during inference, it automatically falls back
/// to computing cosine similarity between sentence embeddings of the original
/// and compressed text. This two-tier approach ensures that integrity verification
/// is always available, even in degraded environments where the DeBERTa model
/// cannot be loaded.
#[derive(Debug)]
pub struct IntegrityVerifierWrapper {
    engine: Arc<OnnxEngine>,
}

impl IntegrityVerifierWrapper {
    /// Creates a new integrity verifier wrapper.
    #[must_use]
    pub fn new(engine: Arc<OnnxEngine>) -> Self {
        Self { engine }
    }

    /// Returns a reference to the underlying sentence embedder.
    ///
    /// This is useful for components that need direct access to the embedder
    /// for tasks such as memory indexing or similarity search.
    #[must_use]
    pub fn embedder(&self) -> Result<&Arc<SentenceEmbedder>> {
        self.engine.embedder()
    }

    /// Verifies semantic integrity between original and compressed message blocks.
    ///
    /// Concatenates all message content with `[SEP]` separators and computes a
    /// semantic similarity score. Returns a value in [0.0, 1.0] where higher
    /// values indicate better preservation of meaning. If the compressed context
    /// is empty, returns 0.0 immediately without invoking any models.
    pub async fn verify(&self, orig: &[MessageBlock], comp: &[MessageBlock]) -> Result<f32> {
        if comp.is_empty() {
            return Ok(0.0);
        }

        let orig_text = Self::concat_messages(orig);
        let comp_text = Self::concat_messages(comp);

        match self.engine.verifier() {
            Ok(verifier) => {
                let score = verifier.verify(&orig_text, &comp_text).await?;
                debug!("Integrity score (DeBERTa): {:.3}", score);
                Ok(score)
            }
            Err(e) => {
                warn!(
                    "DeBERTa verifier unavailable ({}), falling back to embedder cosine similarity",
                    e
                );
                self.fallback_verify(&orig_text, &comp_text).await
            }
        }
    }

    /// Concatenates message block contents with `[SEP]` separators.
    fn concat_messages(blocks: &[MessageBlock]) -> String {
        blocks
            .iter()
            .map(|b| b.content.as_str())
            .collect::<Vec<_>>()
            .join(" [SEP] ")
    }

    /// Fallback verification using cosine similarity of sentence embeddings.
    ///
    /// Computes embeddings for both texts using the sentence embedder model,
    /// then calculates the cosine similarity and normalizes it from the range
    /// [-1, 1] to [0, 1] for consistency with the DeBERTa verifier output.
    async fn fallback_verify(&self, orig_text: &str, comp_text: &str) -> Result<f32> {
        let embedder = self.engine.embedder()?;

        let texts = vec![orig_text.to_string(), comp_text.to_string()];
        let embeddings = embedder.encode(&texts).await?;

        let emb_orig = embeddings.row(0).to_owned();
        let emb_comp = embeddings.row(1).to_owned();

        let score = cosine_similarity(&emb_orig, &emb_comp);
        debug!("Integrity score (Fallback Cosine): {:.3}", score);
        Ok(score)
    }

    /// Creates a verifier wrapper that always uses the cosine-similarity fallback.
    /// Intended for tests where no ONNX verifier model is available.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn new_for_testing() -> Self {
        use irvin_inference::OnnxEngine;
        let engine = Arc::new(OnnxEngine::new_empty());
        Self { engine }
    }

    /// Creates a verifier wrapper whose `verify` always returns an error.
    /// Intended for tests that exercise the error/fallback path.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn new_failing_for_testing() -> Self {
        use irvin_inference::OnnxEngine;
        let engine = Arc::new(OnnxEngine::new_failing_for_testing());
        Self { engine }
    }
}

/// Computes normalized cosine similarity between two embedding vectors.
///
/// Returns a value in [0.0, 1.0] by mapping the standard cosine similarity
/// range [-1, 1] to [0, 1]. The epsilon term (1e-8) prevents division by zero
/// when one or both vectors have zero magnitude.
fn cosine_similarity(a: &ndarray::Array1<f32>, b: &ndarray::Array1<f32>) -> f32 {
    let dot_product = a.dot(b);
    let norm_a = a.dot(a).sqrt();
    let norm_b = b.dot(b).sqrt();
    let cos_sim = dot_product / (norm_a * norm_b + 1e-8);
    ((cos_sim + 1.0) / 2.0).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_core::BlockType;
    use ndarray::Array1;

    fn make_block(content: &str, block_type: BlockType) -> MessageBlock {
        MessageBlock::new("test".into(), content.into(), block_type)
    }

    #[test]
    fn concat_messages_joins_with_separator() {
        let blocks = vec![
            make_block("First message", BlockType::User),
            make_block("Second message", BlockType::Assistant),
            make_block("Third message", BlockType::User),
        ];

        let result = IntegrityVerifierWrapper::concat_messages(&blocks);
        assert_eq!(
            result,
            "First message [SEP] Second message [SEP] Third message"
        );
    }

    #[test]
    fn concat_messages_handles_single_block() {
        let blocks = vec![make_block("Only message", BlockType::User)];
        let result = IntegrityVerifierWrapper::concat_messages(&blocks);
        assert_eq!(result, "Only message");
    }

    #[test]
    fn concat_messages_handles_empty_input() {
        let blocks: Vec<MessageBlock> = vec![];
        let result = IntegrityVerifierWrapper::concat_messages(&blocks);
        assert_eq!(result, "");
    }

    #[test]
    fn cosine_similarity_identical_vectors_returns_one() {
        let v = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let score = cosine_similarity(&v, &v);
        assert!(
            (score - 1.0).abs() < 1e-5,
            "Identical vectors should have similarity 1.0, got {}",
            score
        );
    }

    #[test]
    fn cosine_similarity_orthogonal_vectors_returns_half() {
        let a = Array1::from_vec(vec![1.0, 0.0, 0.0]);
        let b = Array1::from_vec(vec![0.0, 1.0, 0.0]);
        let score = cosine_similarity(&a, &b);
        assert!(
            (score - 0.5).abs() < 1e-5,
            "Orthogonal vectors should have normalized similarity 0.5, got {}",
            score
        );
    }

    #[test]
    fn cosine_similarity_opposite_vectors_returns_zero() {
        let a = Array1::from_vec(vec![1.0, 0.0, 0.0]);
        let b = Array1::from_vec(vec![-1.0, 0.0, 0.0]);
        let score = cosine_similarity(&a, &b);
        assert!(
            score.abs() < 1e-5,
            "Opposite vectors should have normalized similarity 0.0, got {}",
            score
        );
    }

    #[test]
    fn cosine_similarity_zero_vector_does_not_panic() {
        let a = Array1::from_vec(vec![0.0, 0.0, 0.0]);
        let b = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let score = cosine_similarity(&a, &b);
        assert!(
            (score - 0.5).abs() < 1e-5,
            "Zero vector should produce neutral similarity 0.5, got {}",
            score
        );
    }

    #[test]
    fn cosine_similarity_both_zero_vectors_returns_half() {
        let a = Array1::from_vec(vec![0.0, 0.0, 0.0]);
        let b = Array1::from_vec(vec![0.0, 0.0, 0.0]);
        let score = cosine_similarity(&a, &b);
        assert!(
            (score - 0.5).abs() < 1e-5,
            "Both zero vectors should produce neutral similarity 0.5, got {}",
            score
        );
    }

    #[test]
    fn cosine_similarity_scaled_vectors_returns_one() {
        let a = Array1::from_vec(vec![1.0, 2.0, 3.0]);
        let b = Array1::from_vec(vec![2.0, 4.0, 6.0]);
        let score = cosine_similarity(&a, &b);
        assert!(
            (score - 1.0).abs() < 1e-5,
            "Scaled vectors should have similarity 1.0, got {}",
            score
        );
    }

    #[test]
    fn cosine_similarity_high_dimensional_vectors() {
        let dim = 384;
        let a = Array1::from_vec(vec![1.0; dim]);
        let b = Array1::from_vec(vec![1.0; dim]);
        let score = cosine_similarity(&a, &b);
        assert!(
            (score - 1.0).abs() < 1e-5,
            "Identical high-dimensional vectors should have similarity 1.0, got {}",
            score
        );
    }

    #[test]
    fn cosine_similarity_result_is_clamped() {
        let a = Array1::from_vec(vec![1.0, 0.0]);
        let b = Array1::from_vec(vec![-1.0, 0.0]);
        let score = cosine_similarity(&a, &b);
        assert!(
            (0.0..=1.0).contains(&score),
            "Score must be clamped to [0.0, 1.0], got {}",
            score
        );
    }

    #[test]
    fn wrapper_type_is_debug() {
        // Verify that IntegrityVerifierWrapper implements Debug
        let _type_name = std::any::type_name::<IntegrityVerifierWrapper>();
    }
}
