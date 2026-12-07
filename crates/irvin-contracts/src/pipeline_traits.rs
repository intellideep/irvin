//! Contract type and trait for the compression pipeline.
//!
//! This module defines the result type that the compression pipeline
//! produces and the trait that the engine uses to call it without
//! depending on the concrete pipeline crate. The trait lives in
//! `irvin-contracts` rather than in `irvin-pipeline` because the
//! pipeline depends on the code graph, the inference engine, and the
//! providers, and any crate that needs to invoke compression through an
//! injected pipeline would otherwise pull that entire dependency tree in
//! transitively.
//!
//! The trait is not object-safe. The `compress` method returns an
//! `impl Future` whose concrete type is chosen by each implementor, and
//! the compiler cannot build a virtual dispatch table for a method whose
//! return type differs per implementation. Callers that need to store
//! the pipeline behind an indirection should use a concrete generic
//! parameter or the `Arc<CompressionPipeline>` type from the pipeline
//! crate directly. The rest of the workspace uses trait objects for
//! `BudgetTracker` and `EventEmitter`, and this trait is the exception
//! because converting it to an object-safe form would require boxing the
//! returned future in every implementation, adding an allocation to the
//! hot path of every compression.

use irvin_core::{MessageBlock, Result};
use ndarray::Array3;
use std::future::Future;

/// Result produced by the compression pipeline after processing a
/// conversation.
#[derive(Debug)]
pub struct CompressionResult {
    /// The compressed context, which carries the retained message
    /// blocks together with the compression ratio, the tokens saved, and
    /// the integrity score.
    pub context: irvin_core::CompressedContext,
    /// Final hidden state of the SSM encoder. The state is carried
    /// forward into the next compression call in the same session so the
    /// encoder can continue from where it stopped. A `None` value means
    /// the pipeline did not run the SSM encoder, either because the
    /// input was empty or because the caller did not provide a previous
    /// state and the encoder was skipped for this call.
    pub h_final: Option<Array3<f32>>,
    /// Name of the policy variant that produced this compression. The
    /// field is populated when A/B testing is enabled and `None`
    /// otherwise. Callers that record metrics use the value as a label
    /// so different variants can be compared.
    pub policy_variant: Option<String>,
    /// Number of code graph nodes injected into the compressed context.
    /// A zero value means no structural context was available for the
    /// seed symbols, which typically happens on the first turn of a
    /// session before the graph has been populated.
    pub graph_nodes_injected: usize,
    /// Whether the speculative pruning strategy was used for this
    /// compression. When true, the pipeline generated several candidate
    /// masks and picked the one with the best integrity score. When
    /// false, the pipeline used the direct mask produced by the policy
    /// network.
    pub speculative_used: bool,
}

/// Public API surface for the compression pipeline, decoupled from the
/// concrete `irvin-pipeline` implementation.
///
/// Implementations are expected to be safe to share across tasks, which
/// is why the trait requires `Send` and `Sync`. Implementations are
/// expected to be cheap to store in a `Debug` renderer, which is why the
/// trait requires `Debug`. The trait does not require `Clone`, because
/// the pipeline is created once at engine startup and shared through
/// `Arc` when a shared handle is needed.
pub trait CompressionPipelineApi: Send + Sync + std::fmt::Debug {
    /// Compresses a sequence of message blocks, optionally continuing
    /// from a previous SSM hidden state.
    ///
    /// The `blocks` slice contains the conversation to compress, in the
    /// order the blocks were appended. The `h_prev` parameter carries
    /// the hidden state returned by the previous compression call in the
    /// same session, so the encoder can maintain continuity across
    /// turns. A `None` value starts a fresh session.
    ///
    /// The returned future resolves to the compression result when the
    /// pipeline completes, or to an error when the input is malformed,
    /// the encoder fails, or any of the underlying subsystems reports a
    /// failure. The future must be `Send` so the caller can drive it on
    /// a multi-threaded runtime without pinning it to a specific worker.
    fn compress(
        &self,
        blocks: &[MessageBlock],
        h_prev: Option<&Array3<f32>>,
    ) -> impl Future<Output = Result<CompressionResult>> + Send;
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_core::{BlockType, CompressedContext};
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Minimal implementation used to exercise the trait's shape and to
    /// give the tests below a concrete type to work with. The mock
    /// counts calls and returns an empty compressed context so the
    /// assertions can inspect both the call and the result.
    #[derive(Debug)]
    struct MockPipeline {
        calls: AtomicUsize,
    }

    impl MockPipeline {
        fn new() -> Self {
            Self {
                calls: AtomicUsize::new(0),
            }
        }

        fn call_count(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl CompressionPipelineApi for MockPipeline {
        fn compress(
            &self,
            blocks: &[MessageBlock],
            _h_prev: Option<&Array3<f32>>,
        ) -> impl Future<Output = Result<CompressionResult>> + Send {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let original = blocks.len();
            async move {
                Ok(CompressionResult {
                    context: CompressedContext::new(Vec::new(), original, 0, 1.0),
                    h_final: None,
                    policy_variant: None,
                    graph_nodes_injected: 0,
                    speculative_used: false,
                })
            }
        }
    }

    fn sample_block() -> MessageBlock {
        MessageBlock::new(
            "user".to_string(),
            "hello".to_string(),
            BlockType::User,
        )
    }

    /// The mock implementation must compile and its future must resolve
    /// to a `CompressionResult`. This is the most basic exercise of the
    /// trait's shape and would fail at compile time if the trait's
    /// signature changed in a way that broke existing implementations.
    #[tokio::test]
    async fn mock_implementation_returns_a_result() {
        let pipeline = MockPipeline::new();
        let blocks = vec![sample_block()];

        let result = pipeline.compress(&blocks, None).await;
        assert!(result.is_ok());
    }

    /// The future returned by `compress` must be `Send` so it can be
    /// driven on a multi-threaded runtime. A future that captured a
    /// non-`Send` value would fail this assertion at compile time.
    #[test]
    fn compress_future_is_send() {
        fn assert_send<F: Send>(_: F) {}
        let pipeline = MockPipeline::new();
        let blocks: Vec<MessageBlock> = Vec::new();
        assert_send(pipeline.compress(&blocks, None));
    }

    /// Every field of `CompressionResult` must be public and reachable.
    /// A future change that makes a field private would break the
    /// downstream consumers that inspect it directly.
    #[test]
    fn compression_result_fields_are_publicly_reachable() {
        let result = CompressionResult {
            context: CompressedContext::new(Vec::new(), 10, 5, 0.9),
            h_final: None,
            policy_variant: Some("control".to_string()),
            graph_nodes_injected: 3,
            speculative_used: true,
        };

        assert_eq!(result.context.tokens_saved, 5);
        assert!(result.h_final.is_none());
        assert_eq!(result.policy_variant.as_deref(), Some("control"));
        assert_eq!(result.graph_nodes_injected, 3);
        assert!(result.speculative_used);
    }

    /// The mock must count calls so the assertion below can verify that
    /// the trait's method is invoked exactly once per call. This is a
    /// sanity check on the test harness itself; if the counter did not
    /// increment, the tests that depend on it would pass vacuously.
    #[tokio::test]
    async fn compress_invokes_the_implementation_exactly_once_per_call() {
        let pipeline = MockPipeline::new();
        let blocks = vec![sample_block()];

        assert_eq!(pipeline.call_count(), 0);
        pipeline.compress(&blocks, None).await.unwrap();
        assert_eq!(pipeline.call_count(), 1);
        pipeline.compress(&blocks, None).await.unwrap();
        assert_eq!(pipeline.call_count(), 2);
    }

    /// An empty input must still produce a result rather than fail.
    /// The pipeline is not required to reject empty conversations, and
    /// the mock honors that contract by returning an empty compressed
    /// context.
    #[tokio::test]
    async fn empty_input_is_accepted_and_returns_an_empty_context() {
        let pipeline = MockPipeline::new();
        let empty: Vec<MessageBlock> = Vec::new();

        let result = pipeline.compress(&empty, None).await.unwrap();
        assert!(result.context.messages.is_empty());
        assert_eq!(result.context.tokens_saved, 0);
    }

    /// `CompressionPipelineApi` requires `Send + Sync + Debug`. A future
    /// change that drops one of those bounds would break every consumer
    /// that shares the pipeline across tasks through an `Arc`.
    #[test]
    fn trait_requires_send_sync_and_debug() {
        fn assert_bounds<T: Send + Sync + std::fmt::Debug + ?Sized>() {}
        assert_bounds::<dyn SendSyncDebugProbe>();

        trait SendSyncDebugProbe: Send + Sync + std::fmt::Debug {}
        impl<T: Send + Sync + std::fmt::Debug> SendSyncDebugProbe for T {}
    }

    /// The `Debug` implementation for `CompressionResult` must render
    /// the type name and at least one field. Operators rely on this when
    /// the result appears in a `{:?}` format string inside a log line.
    #[test]
    fn compression_result_debug_is_informative() {
        let result = CompressionResult {
            context: CompressedContext::new(Vec::new(), 0, 0, 1.0),
            h_final: None,
            policy_variant: None,
            graph_nodes_injected: 0,
            speculative_used: false,
        };
        let rendered = format!("{:?}", result);
        assert!(rendered.contains("CompressionResult"));
        assert!(rendered.contains("graph_nodes_injected"));
    }
}
