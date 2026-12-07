//! SSM-aware LLM provider wrapper for recurrent context compression.
//!
//! This module provides a decorator pattern that wraps an [`LLMProvider`] and
//! applies SSM-based compression to chat messages before forwarding them to the
//! inner provider. The wrapper maintains hidden state across calls via
//! [`AgentState`], enabling recurrent context compression where each call
//! benefits from the compressed representation of previous interactions.
//!
//! Architecture:
//!
//! ```text
//! User Code → SsmAwareProvider → CompressionPipeline → Inner LLMProvider
//!                    ↓                    ↓
//!              AgentState          CompressedContext
//!              (ssm_hidden)        (MessageBlocks)
//! ```

use std::sync::Arc;

use async_trait::async_trait;
use irvin_core::{BlockType, MessageBlock};
use irvin_providers::traits::{
    ChatOptions, ChatResponse, ChatStream, LLMProvider, Message, ModelInfo, ProviderError,
    ProviderResult, Role,
};
use tracing::{debug, warn};

use crate::state::AgentState;

/// A wrapper around an [`LLMProvider`] that applies SSM compression to messages.
///
/// When a [`CompressionPipeline`](irvin_pipeline::CompressionPipeline) is
/// available in the agent state, this provider compresses all chat messages
/// using the SSM pipeline before forwarding them to the inner provider. The
/// hidden state is updated after each compression to enable recurrent context
/// accumulation
#[derive(Debug)]
pub struct SsmAwareProvider {
    inner: Arc<dyn LLMProvider>,
    state: Arc<AgentState>,
}

impl SsmAwareProvider {
    /// Create a new SSM-aware provider wrapper.
    #[must_use]
    pub fn new(inner: Arc<dyn LLMProvider>, state: Arc<AgentState>) -> Self {
        Self { inner, state }
    }

    /// Convert provider [`Message`]s to core [`MessageBlock`]s for compression.
    fn messages_to_blocks(messages: &[Message]) -> Vec<MessageBlock> {
        messages
            .iter()
            .map(|m| {
                let block_type = match m.role {
                    Role::System => BlockType::System,
                    Role::User => BlockType::User,
                    Role::Assistant => BlockType::Assistant,
                    Role::Tool => BlockType::ToolOutput,
                };
                MessageBlock::new(m.role.to_string(), m.content.clone(), block_type)
            })
            .collect()
    }

    /// Convert compressed [`MessageBlock`]s back to provider [`Message`]s.
    ///
    /// Note: This conversion loses some information:
    /// - `ToolCall` blocks become `Assistant` messages (tool call structure is lost)
    /// - `Error` blocks become `System` messages
    /// - `Constraint` blocks become `System` messages
    fn blocks_to_messages(blocks: Vec<MessageBlock>) -> Vec<Message> {
        blocks
            .into_iter()
            .map(|b| {
                let role = match b.block_type {
                    BlockType::System | BlockType::Constraint | BlockType::Error => Role::System,
                    BlockType::User => Role::User,
                    BlockType::Assistant | BlockType::ToolCall => Role::Assistant,
                    BlockType::ToolOutput => Role::Tool,
                };
                Message {
                    role,
                    content: b.content,
                    name: None,
                    tool_call_id: None,
                    tool_calls: None,
                }
            })
            .collect()
    }
}

#[async_trait]
impl LLMProvider for SsmAwareProvider {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn active_model(&self) -> String {
        self.inner.active_model()
    }

    fn set_active_model(&mut self, _model: &str) -> ProviderResult<()> {
        // Model changes not allowed through wrapper - the inner provider's
        // model should be configured at construction time
        Err(ProviderError::Config {
            message: "Cannot change model through SsmAwareProvider wrapper. \
                      Configure the model on the inner provider before wrapping."
                .to_string(),
        })
    }

    async fn available_models(&self) -> Vec<ModelInfo> {
        self.inner.available_models().await
    }

    async fn chat(&self, messages: &[Message], options: &ChatOptions) -> ProviderResult<ChatResponse> {
        // Check if compression pipeline is available
        let pipeline = match self.state.compression_pipeline.as_ref() {
            Some(p) => Arc::clone(p),
            None => {
                debug!(
                    agent_id = %self.state.agent_id,
                    "No compression pipeline available, forwarding messages directly"
                );
                return self.inner.chat(messages, options).await;
            }
        };

        // Convert Messages to MessageBlocks for compression
        let blocks = Self::messages_to_blocks(messages);
        let original_count = blocks.len();

        // Get previous hidden state (if any)
        let h_prev = { self.state.ssm_hidden.lock().clone() };
        let has_previous_state = h_prev.is_some();

        debug!(
            agent_id = %self.state.agent_id,
            message_count = original_count,
            has_previous_state,
            "Compressing messages with SSM pipeline"
        );

        // Compress messages with SSM pipeline
        let result = pipeline
            .compress(&blocks, h_prev.as_ref())
            .await
            .map_err(|e| {
                warn!(
                    agent_id = %self.state.agent_id,
                    error = %e,
                    "SSM compression failed, forwarding original messages"
                );
                ProviderError::Internal(format!("SSM compression failed: {}", e))
            })?;

        // Update hidden state if compression produced a new state
        if let Some(h_final) = result.h_final {
            *self.state.ssm_hidden.lock() = Some(h_final);
            debug!(
                agent_id = %self.state.agent_id,
                "Updated SSM hidden state"
            );
        }

        // Convert compressed MessageBlocks back to Messages
        let compressed = Self::blocks_to_messages(result.context.messages);
        let compressed_count = compressed.len();

        debug!(
            agent_id = %self.state.agent_id,
            original_count,
            compressed_count,
            compression_ratio = result.context.compression_ratio,
            tokens_saved = result.context.tokens_saved,
            "SSM compression complete, forwarding to inner provider"
        );

        // Forward compressed messages to inner provider
        self.inner.chat(&compressed, options).await
    }

    async fn chat_stream(&self, messages: &[Message], options: &ChatOptions) -> ProviderResult<ChatStream> {
        // Streaming + SSM compression not supported in v1
        // Fall back to inner provider without compression
        debug!(
            agent_id = %self.state.agent_id,
            "chat_stream called, forwarding without SSM compression (not supported in v1)"
        );
        self.inner.chat_stream(messages, options).await
    }

    fn count_tokens(&self, text: &str) -> ProviderResult<usize> {
        self.inner.count_tokens(text)
    }

    fn max_context_tokens(&self) -> usize {
        self.inner.max_context_tokens()
    }

    async fn health_check(&self) -> ProviderResult<bool> {
        self.inner.health_check().await
    }

    fn pricing(&self) -> (f64, f64) {
        self.inner.pricing()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;
    use irvin_inference::SentenceEmbedder;
    use irvin_memory::MemoryIndexer;
    use irvin_storage::SqliteBackend;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Mock LLM provider that tracks calls and returns predictable responses
    struct MockProvider {
        call_count: AtomicUsize,
        response_text: String,
        last_messages: std::sync::Mutex<Vec<Message>>,
    }

    impl MockProvider {
        fn new(response_text: String) -> Self {
            Self {
                call_count: AtomicUsize::new(0),
                response_text,
                last_messages: std::sync::Mutex::new(Vec::new()),
            }
        }

        fn call_count(&self) -> usize {
            self.call_count.load(Ordering::SeqCst)
        }

        fn last_messages(&self) -> Vec<Message> {
            self.last_messages.lock().unwrap().clone()
        }
    }

    impl std::fmt::Debug for MockProvider {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("MockProvider")
                .field("call_count", &self.call_count())
                .field("response_text", &self.response_text)
                .finish()
        }
    }

    #[async_trait]
    impl LLMProvider for MockProvider {
        fn name(&self) -> &str {
            "mock-provider"
        }

        fn active_model(&self) -> String {
            "mock-model-v1".to_string()
        }

        fn set_active_model(&mut self, _model: &str) -> ProviderResult<()> {
            Ok(())
        }

        async fn available_models(&self) -> Vec<ModelInfo> {
            vec![]
        }

        async fn chat(&self, messages: &[Message], _options: &ChatOptions) -> ProviderResult<ChatResponse> {
            self.call_count.fetch_add(1, Ordering::SeqCst);
            *self.last_messages.lock().unwrap() = messages.to_vec();

            let last_content = messages
                .last()
                .map(|m| m.content.clone())
                .unwrap_or_default();

            Ok(ChatResponse {
                message: Message::assistant(format!("{} - {}", self.response_text, last_content)),
                usage: Default::default(),
                model: "mock-model-v1".to_string(),
                finish_reason: Some("stop".to_string()),
                latency: std::time::Duration::from_millis(10),
                metadata: Default::default(),
                reasoning_content: None,
            })
        }

        async fn chat_stream(
            &self,
            _messages: &[Message],
            _options: &ChatOptions,
        ) -> ProviderResult<ChatStream> {
            unimplemented!("Streaming not needed for these tests")
        }

        fn count_tokens(&self, text: &str) -> ProviderResult<usize> {
            Ok(text.len() / 4)
        }

        fn max_context_tokens(&self) -> usize {
            4096
        }

        async fn health_check(&self) -> ProviderResult<bool> {
            Ok(true)
        }

        fn pricing(&self) -> (f64, f64) {
            (0.0, 0.0)
        }
    }

    /// Helper to create a test AgentState without compression pipeline
    async fn create_test_state_without_pipeline(agent_id: &str) -> Arc<AgentState> {
        let backend = Arc::new(
            SqliteBackend::new_in_memory().expect("Failed to create in-memory SQLite backend"),
        );
        let embedder = Arc::new(SentenceEmbedder::new_empty());
        let memory_root = Arc::new(
            MemoryIndexer::new(backend, embedder)
                .await
                .expect("Failed to create MemoryIndexer"),
        );

        Arc::new(AgentState::new(
            agent_id.to_string(),
            memory_root,
            None, // No engram store
            None, // No compression pipeline
            true,
            true,
            true,
        ))
    }

    #[tokio::test]
    async fn test_wrapper_forwards_messages_without_pipeline() {
        let mock = Arc::new(MockProvider::new("OK".to_string()));
        let state = create_test_state_without_pipeline("test-agent-1").await;
        let wrapper = SsmAwareProvider::new(mock.clone(), state.clone());

        let messages = vec![
            Message::user("Hello"),
            Message::assistant("Hi there"),
            Message::user("How are you?"),
        ];
        let opts = ChatOptions::default();

        let resp = wrapper.chat(&messages, &opts).await.unwrap();

        // Should call inner provider exactly once
        assert_eq!(mock.call_count(), 1);

        // Should receive the same messages (no compression)
        let received = mock.last_messages();
        assert_eq!(received.len(), 3);
        assert_eq!(received[0].content, "Hello");
        assert_eq!(received[1].content, "Hi there");
        assert_eq!(received[2].content, "How are you?");

        // Response should contain the last message
        assert!(resp.message.content.contains("How are you?"));

        // Hidden state should remain None
        assert!(
            state.ssm_hidden.lock().is_none(),
            "Hidden state should remain None without pipeline"
        );
    }

    #[tokio::test]
    async fn test_wrapper_preserves_roles_without_pipeline() {
        let mock = Arc::new(MockProvider::new("ROLE_TEST".to_string()));
        let state = create_test_state_without_pipeline("test-agent-2").await;
        let wrapper = SsmAwareProvider::new(mock.clone(), state);

        let messages = vec![
            Message::system("You are helpful"),
            Message::user("Question"),
            Message::assistant("Answer"),
            Message::tool_result("tool-123", "Tool output"),
        ];

        wrapper.chat(&messages, &ChatOptions::default()).await.unwrap();

        let received = mock.last_messages();
        assert_eq!(received.len(), 4);
        assert_eq!(received[0].role, Role::System);
        assert_eq!(received[1].role, Role::User);
        assert_eq!(received[2].role, Role::Assistant);
        assert_eq!(received[3].role, Role::Tool);
    }

    #[tokio::test]
    async fn test_messages_to_blocks_conversion() {
        let messages = vec![
            Message::system("System prompt"),
            Message::user("User message"),
            Message::assistant("Assistant response"),
            Message::tool_result("tool-id", "Tool result"),
        ];

        let blocks = SsmAwareProvider::messages_to_blocks(&messages);

        assert_eq!(blocks.len(), 4);
        assert_eq!(blocks[0].block_type, BlockType::System);
        assert_eq!(blocks[0].content, "System prompt");
        assert_eq!(blocks[1].block_type, BlockType::User);
        assert_eq!(blocks[1].content, "User message");
        assert_eq!(blocks[2].block_type, BlockType::Assistant);
        assert_eq!(blocks[2].content, "Assistant response");
        assert_eq!(blocks[3].block_type, BlockType::ToolOutput);
        assert_eq!(blocks[3].content, "Tool result");
    }

    #[tokio::test]
    async fn test_blocks_to_messages_conversion() {
        let blocks = vec![
            MessageBlock::new("system".to_string(), "System".to_string(), BlockType::System),
            MessageBlock::new("user".to_string(), "User".to_string(), BlockType::User),
            MessageBlock::new("assistant".to_string(), "Assistant".to_string(), BlockType::Assistant),
            MessageBlock::new("tool".to_string(), "Tool".to_string(), BlockType::ToolOutput),
            MessageBlock::new("constraint".to_string(), "Constraint".to_string(), BlockType::Constraint),
            MessageBlock::new("error".to_string(), "Error".to_string(), BlockType::Error),
        ];

        let messages = SsmAwareProvider::blocks_to_messages(blocks);

        assert_eq!(messages.len(), 6);
        assert_eq!(messages[0].role, Role::System);
        assert_eq!(messages[1].role, Role::User);
        assert_eq!(messages[2].role, Role::Assistant);
        assert_eq!(messages[3].role, Role::Tool);
        assert_eq!(messages[4].role, Role::System); // Constraint → System
        assert_eq!(messages[5].role, Role::System); // Error → System
    }

    #[tokio::test]
    async fn test_set_active_model_returns_error() {
        let mock = Arc::new(MockProvider::new("TEST".to_string()));
        let state = create_test_state_without_pipeline("test-agent-3").await;
        let mut wrapper = SsmAwareProvider::new(mock, state);

        let result = wrapper.set_active_model("new-model");
        assert!(result.is_err());

        if let Err(ProviderError::Config { message }) = result {
            assert!(message.contains("Cannot change model"));
        } else {
            panic!("Expected Config error");
        }
    }

    #[tokio::test]
    async fn test_delegates_to_inner_provider() {
        let mock = Arc::new(MockProvider::new("DELEGATED".to_string()));
        let state = create_test_state_without_pipeline("test-agent-4").await;
        let wrapper = SsmAwareProvider::new(mock.clone(), state);

        // Test name delegation
        assert_eq!(wrapper.name(), "mock-provider");

        // Test active_model delegation
        assert_eq!(wrapper.active_model(), "mock-model-v1");

        // Test available_models delegation
        assert_eq!(wrapper.available_models().await.len(), 0);

        // Test count_tokens delegation
        assert_eq!(wrapper.count_tokens("test").unwrap(), 1);

        // Test max_context_tokens delegation
        assert_eq!(wrapper.max_context_tokens(), 4096);

        // Test health_check delegation
        assert!(wrapper.health_check().await.unwrap());

        // Test pricing delegation
        assert_eq!(wrapper.pricing(), (0.0, 0.0));
    }

    #[tokio::test]
    async fn test_multiple_calls_without_pipeline() {
        let mock = Arc::new(MockProvider::new("MULTI".to_string()));
        let state = create_test_state_without_pipeline("test-agent-5").await;
        let wrapper = SsmAwareProvider::new(mock.clone(), state.clone());

        // First call
        wrapper
            .chat(&[Message::user("First")], &ChatOptions::default())
            .await
            .unwrap();
        assert_eq!(mock.call_count(), 1);

        // Second call
        wrapper
            .chat(&[Message::user("Second")], &ChatOptions::default())
            .await
            .unwrap();
        assert_eq!(mock.call_count(), 2);

        // Third call
        wrapper
            .chat(&[Message::user("Third")], &ChatOptions::default())
            .await
            .unwrap();
        assert_eq!(mock.call_count(), 3);

        // Hidden state should still be None
        assert!(state.ssm_hidden.lock().is_none());
    }

    // Note: Testing with actual compression pipeline requires a full
    // CompressionPipeline setup with ONNX models, which is beyond the
    // scope of unit tests. Integration tests should cover that path.
    // The key behaviors tested here are:
    // 1. Fallback when no pipeline exists
    // 2. Message/Block conversion correctness
    // 3. Delegation to inner provider
    // 4. Error handling
}
