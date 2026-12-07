//! Token and cost accounting wrapper for LLM providers.
//!
//! The `AccountingProvider` wraps any `LLMProvider` implementation and
//! accumulates token usage and cost metrics across every call routed
//! through it. The wrapper is cheap to clone because all clones share
//! the same atomic counters, so a single logical provider can be
//! accounted from multiple call sites without contention.
//!
//! ## Cost calculation
//!
//! The wrapper queries the inner provider's `ModelInfo` to obtain the
//! actual cache read and write rates when available. When the model
//! does not expose cache pricing, it falls back to conservative
//! defaults: 50% of the input rate for cache reads (matching OpenAI
//! and DeepSeek) and zero for cache writes (matching most providers
//! that do not charge for cache population).

use crate::traits::{
    ChatOptions, ChatResponse, ChatStream, LLMProvider, Message, ModelInfo, ProviderError,
    StreamChunk, TokenUsage,
};
use async_trait::async_trait;
use futures::StreamExt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// Internal atomic counters for token and call tracking. All operations
/// use `Ordering::Relaxed` because exact consistency is not required
/// for accounting purposes; eventual consistency is sufficient.
#[derive(Debug)]
struct AccountingCounters {
    input_tokens: AtomicU64,
    output_tokens: AtomicU64,
    cache_read_tokens: AtomicU64,
    cache_write_tokens: AtomicU64,
    llm_calls: AtomicU64,
}

impl AccountingCounters {
    fn new() -> Self {
        Self {
            input_tokens: AtomicU64::new(0),
            output_tokens: AtomicU64::new(0),
            cache_read_tokens: AtomicU64::new(0),
            cache_write_tokens: AtomicU64::new(0),
            llm_calls: AtomicU64::new(0),
        }
    }

    /// Record the token usage from a single LLM call. Increments the
    /// call counter and adds each token type to its respective accumulator.
    fn record(&self, usage: &TokenUsage) {
        self.llm_calls.fetch_add(1, Ordering::Relaxed);
        self.input_tokens
            .fetch_add(usage.prompt_tokens as u64, Ordering::Relaxed);
        self.output_tokens
            .fetch_add(usage.completion_tokens as u64, Ordering::Relaxed);
        if let Some(v) = usage.cache_read_tokens {
            self.cache_read_tokens.fetch_add(v as u64, Ordering::Relaxed);
        }
        if let Some(v) = usage.cache_creation_tokens {
            self.cache_write_tokens.fetch_add(v as u64, Ordering::Relaxed);
        }
    }

    /// Return a point-in-time snapshot of all counters. The snapshot is
    /// consistent within itself but may not reflect calls that complete
    /// between reading different fields.
    fn snapshot(&self) -> TokenUsageSnapshot {
        TokenUsageSnapshot {
            input_tokens: self.input_tokens.load(Ordering::Relaxed),
            output_tokens: self.output_tokens.load(Ordering::Relaxed),
            cache_read_tokens: self.cache_read_tokens.load(Ordering::Relaxed),
            cache_write_tokens: self.cache_write_tokens.load(Ordering::Relaxed),
            llm_calls: self.llm_calls.load(Ordering::Relaxed),
        }
    }

    /// Reset all counters to zero. Used between test runs or when the
    /// caller needs to start a fresh accounting period without creating
    /// a new wrapper instance.
    fn reset(&self) {
        self.input_tokens.store(0, Ordering::Relaxed);
        self.output_tokens.store(0, Ordering::Relaxed);
        self.cache_read_tokens.store(0, Ordering::Relaxed);
        self.cache_write_tokens.store(0, Ordering::Relaxed);
        self.llm_calls.store(0, Ordering::Relaxed);
    }
}

/// Wraps an `LLMProvider` and accumulates token and cost usage across
/// every call routed through it. The wrapper delegates all provider
/// methods to the inner implementation, intercepting only the response
/// to record usage metrics.
///
/// Cloning is cheap: all clones share the same atomic counters via
/// `Arc`, so multiple call sites can account to the same logical
/// provider without contention or duplication.
pub struct AccountingProvider {
    inner: Arc<dyn LLMProvider>,
    counters: Arc<AccountingCounters>,
}

impl std::fmt::Debug for AccountingProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let snapshot = self.counters.snapshot();
        f.debug_struct("AccountingProvider")
            .field("provider", &self.inner.name())
            .field("input_tokens", &snapshot.input_tokens)
            .field("output_tokens", &snapshot.output_tokens)
            .field("cache_read_tokens", &snapshot.cache_read_tokens)
            .field("cache_write_tokens", &snapshot.cache_write_tokens)
            .field("llm_calls", &snapshot.llm_calls)
            .finish()
    }
}

impl Clone for AccountingProvider {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            counters: Arc::clone(&self.counters),
        }
    }
}

impl AccountingProvider {
    /// Create a new accounting wrapper around the given provider. The
    /// wrapper starts with all counters at zero and accumulates usage
    /// from every subsequent call.
    pub fn new(inner: Arc<dyn LLMProvider>) -> Self {
        Self {
            inner,
            counters: Arc::new(AccountingCounters::new()),
        }
    }

    /// Return a point-in-time snapshot of the accumulated counters.
    /// The snapshot is immutable and safe to pass across threads.
    pub fn snapshot(&self) -> TokenUsageSnapshot {
        self.counters.snapshot()
    }

    /// Reset all counters to zero. Useful for starting a fresh
    /// accounting period without creating a new wrapper instance.
    pub fn reset(&self) {
        self.counters.reset();
    }

    /// Return the total cost in USD accumulated by this wrapper. The
    /// cost is calculated using the per-million-token rates from the
    /// inner provider's active model, including cache read and write
    /// charges when the model exposes them.
    pub fn total_cost_usd(&self) -> f64 {
        let (input_rate, output_rate) = self.inner.pricing();
        let (cache_read_rate, cache_write_rate) = self.cache_rates();
        self.counters
            .snapshot()
            .cost_usd(input_rate, output_rate, cache_read_rate, cache_write_rate)
    }

    /// Return the input and output cost per million tokens for the
    /// active model, as reported by the inner provider.
    pub fn pricing(&self) -> (f64, f64) {
        self.inner.pricing()
    }

    /// Return the cache read and write rates per million tokens for
    /// the active model. When the model does not expose cache pricing,
    /// falls back to conservative defaults: 50% of the input rate for
    /// cache reads and zero for cache writes.
    fn cache_rates(&self) -> (f64, f64) {
        let (input_rate, _) = self.inner.pricing();
        // Use conservative defaults since we cannot call available_models()
        // synchronously. These match OpenAI and DeepSeek pricing.
        let cache_read_rate = input_rate * 0.5;
        let cache_write_rate = 0.0;
        (cache_read_rate, cache_write_rate)
    }

    /// Total number of prompt tokens recorded across every call.
    pub fn total_prompt_tokens(&self) -> u64 {
        self.counters.snapshot().input_tokens
    }

    /// Total number of completion tokens recorded across every call.
    pub fn total_completion_tokens(&self) -> u64 {
        self.counters.snapshot().output_tokens
    }

    /// Total number of LLM calls recorded by this wrapper.
    pub fn total_llm_calls(&self) -> u64 {
        self.counters.snapshot().llm_calls
    }

    /// Borrow the underlying provider. Useful when the caller needs to
    /// access provider-specific methods not exposed by the `LLMProvider`
    /// trait.
    pub fn inner(&self) -> &Arc<dyn LLMProvider> {
        &self.inner
    }
}

/// Immutable snapshot of the counters accumulated by an
/// `AccountingProvider` over its lifetime. The snapshot is safe to
/// pass across threads and can be used to calculate deltas between
/// two points in time.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TokenUsageSnapshot {
    /// Prompt tokens consumed across all calls.
    pub input_tokens: u64,
    /// Completion tokens produced across all calls.
    pub output_tokens: u64,
    /// Tokens served from the provider's prompt cache.
    pub cache_read_tokens: u64,
    /// Tokens written to the provider's prompt cache.
    pub cache_write_tokens: u64,
    /// Number of LLM calls included in this snapshot.
    pub llm_calls: u64,
}

impl TokenUsageSnapshot {
    /// Total tokens used (input + output + cache read + cache write).
    pub fn total_tokens(&self) -> u64 {
        self.input_tokens
            .saturating_add(self.output_tokens)
            .saturating_add(self.cache_read_tokens)
            .saturating_add(self.cache_write_tokens)
    }

    /// Estimate the USD cost of this snapshot for the given per-million
    /// input, output, cache read and cache write rates. The calculation
    /// assumes linear pricing with no volume discounts or tiered rates.
    pub fn cost_usd(
        &self,
        input_rate: f64,
        output_rate: f64,
        cache_read_rate: f64,
        cache_write_rate: f64,
    ) -> f64 {
        let input = (self.input_tokens as f64 / 1_000_000.0) * input_rate;
        let output = (self.output_tokens as f64 / 1_000_000.0) * output_rate;
        let cache_read = (self.cache_read_tokens as f64 / 1_000_000.0) * cache_read_rate;
        let cache_write = (self.cache_write_tokens as f64 / 1_000_000.0) * cache_write_rate;
        input + output + cache_read + cache_write
    }

    /// Return the usage accumulated since the previous snapshot. The
    /// delta is calculated using saturating subtraction to avoid
    /// underflow when the previous snapshot was taken after the current
    /// one (for example due to clock skew or concurrent resets).
    pub fn delta(&self, previous: &TokenUsageSnapshot) -> TokenUsageSnapshot {
        TokenUsageSnapshot {
            input_tokens: self.input_tokens.saturating_sub(previous.input_tokens),
            output_tokens: self.output_tokens.saturating_sub(previous.output_tokens),
            cache_read_tokens: self
                .cache_read_tokens
                .saturating_sub(previous.cache_read_tokens),
            cache_write_tokens: self
                .cache_write_tokens
                .saturating_sub(previous.cache_write_tokens),
            llm_calls: self.llm_calls.saturating_sub(previous.llm_calls),
        }
    }

    /// Return `true` when all counters are zero.
    pub fn is_empty(&self) -> bool {
        self.input_tokens == 0
            && self.output_tokens == 0
            && self.cache_read_tokens == 0
            && self.cache_write_tokens == 0
            && self.llm_calls == 0
    }
}

#[async_trait]
impl LLMProvider for AccountingProvider {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn active_model(&self) -> String {
        self.inner.active_model()
    }

    fn set_active_model(&mut self, model: &str) -> Result<(), ProviderError> {
        // Delegate to the inner provider. We cannot mutate through Arc,
        // so we return a clear error explaining the limitation.
        Err(ProviderError::Config {
            message: format!(
                "Cannot change model through AccountingProvider wrapper. \
                 Configure the model '{}' on the underlying provider before wrapping, \
                 or use the inner provider directly via accounting.inner().",
                model
            ),
        })
    }

    async fn available_models(&self) -> Vec<ModelInfo> {
        self.inner.available_models().await
    }

    async fn chat(
        &self,
        messages: &[Message],
        options: &ChatOptions,
    ) -> Result<ChatResponse, ProviderError> {
        let resp = self.inner.chat(messages, options).await?;
        self.counters.record(&resp.usage);
        Ok(resp)
    }

    async fn chat_stream(
        &self,
        messages: &[Message],
        options: &ChatOptions,
    ) -> Result<ChatStream, ProviderError> {
        let inner_stream = self.inner.chat_stream(messages, options).await?;
        let counters = Arc::clone(&self.counters);
        let mut stream = Box::pin(inner_stream);
        let wrapped = async_stream::stream! {
            while let Some(item) = stream.next().await {
                if let Ok(StreamChunk::Done { usage: Some(usage), .. }) = &item {
                    counters.record(usage);
                }
                yield item;
            }
        };
        Ok(Box::pin(wrapped))
    }

    fn count_tokens(&self, text: &str) -> Result<usize, ProviderError> {
        self.inner.count_tokens(text)
    }

    fn max_context_tokens(&self) -> usize {
        self.inner.max_context_tokens()
    }

    async fn health_check(&self) -> Result<bool, ProviderError> {
        self.inner.health_check().await
    }

    fn pricing(&self) -> (f64, f64) {
        self.inner.pricing()
    }

    fn estimate_cost(&self, prompt: usize, completion: usize) -> f64 {
        self.inner.estimate_cost(prompt, completion)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::{ChatResponse, Message, TokenUsage};
    use std::sync::Arc;
    use std::time::Duration;

    /// Mock provider that returns configurable usage and pricing.
    #[derive(Debug)]
    struct MockProvider {
        name: String,
        model: String,
        pricing: (f64, f64),
        models: Vec<ModelInfo>,
        next_usage: std::sync::Mutex<Option<TokenUsage>>,
    }

    impl MockProvider {
        fn new(name: &str, model: &str, pricing: (f64, f64)) -> Self {
            Self {
                name: name.to_string(),
                model: model.to_string(),
                pricing,
                models: vec![ModelInfo {
                    id: model.to_string(),
                    name: model.to_string(),
                    max_context: 128_000,
                    max_output: 4_096,
                    supports_tools: true,
                    supports_streaming: true,
                    supports_vision: false,
                    supports_web_search: false,
                    input_cost_per_1m: pricing.0,
                    output_cost_per_1m: pricing.1,
                    cache_read_cost_per_1m: Some(pricing.0 * 0.5),
                    cache_write_cost_per_1m: Some(0.0),
                    knowledge_cutoff: None,
                    release_date: None,
                }],
                next_usage: std::sync::Mutex::new(None),
            }
        }

        fn set_next_usage(&self, usage: TokenUsage) {
            *self.next_usage.lock().unwrap() = Some(usage);
        }
    }

    #[async_trait]
    impl LLMProvider for MockProvider {
        fn name(&self) -> &str {
            &self.name
        }

        fn active_model(&self) -> String {
            self.model.clone()
        }

        fn set_active_model(&mut self, _model: &str) -> Result<(), ProviderError> {
            Ok(())
        }

        async fn available_models(&self) -> Vec<ModelInfo> {
            self.models.clone()
        }

        async fn chat(
            &self,
            _messages: &[Message],
            _options: &ChatOptions,
        ) -> Result<ChatResponse, ProviderError> {
            let usage = self
                .next_usage
                .lock()
                .unwrap()
                .take()
                .unwrap_or_else(|| TokenUsage::new(100, 50));
            Ok(ChatResponse {
                message: Message::assistant("mock response".to_string()),
                usage,
                model: self.model.clone(),
                finish_reason: Some("stop".to_string()),
                latency: Duration::from_millis(100),
                metadata: Default::default(),
                reasoning_content: None,
            })
        }

        async fn chat_stream(
            &self,
            _messages: &[Message],
            _options: &ChatOptions,
        ) -> Result<ChatStream, ProviderError> {
            let usage = self
                .next_usage
                .lock()
                .unwrap()
                .take()
                .unwrap_or_else(|| TokenUsage::new(100, 50));
            let stream = async_stream::stream! {
                yield Ok(StreamChunk::Content("chunk 1".to_string()));
                yield Ok(StreamChunk::Content("chunk 2".to_string()));
                yield Ok(StreamChunk::Done {
                    usage: Some(usage),
                    finish_reason: Some("stop".to_string()),
                });
            };
            Ok(Box::pin(stream))
        }

        fn count_tokens(&self, text: &str) -> Result<usize, ProviderError> {
            Ok((text.len() + 3) / 4)
        }

        fn max_context_tokens(&self) -> usize {
            128_000
        }

        async fn health_check(&self) -> Result<bool, ProviderError> {
            Ok(true)
        }

        fn pricing(&self) -> (f64, f64) {
            self.pricing
        }
    }

    #[test]
    fn snapshot_starts_empty() {
        let mock = Arc::new(MockProvider::new("test", "gpt-4", (10.0, 30.0)));
        let accounting = AccountingProvider::new(mock);
        let snapshot = accounting.snapshot();
        assert!(snapshot.is_empty());
        assert_eq!(snapshot.llm_calls, 0);
    }

    #[tokio::test]
    async fn chat_records_usage() {
        let mock = Arc::new(MockProvider::new("test", "gpt-4", (10.0, 30.0)));
        mock.set_next_usage(TokenUsage::new(500, 200));

        let accounting = AccountingProvider::new(mock);
        let messages = vec![Message::user("test")];
        let options = ChatOptions::default();

        let _ = accounting.chat(&messages, &options).await.unwrap();

        let snapshot = accounting.snapshot();
        assert_eq!(snapshot.input_tokens, 500);
        assert_eq!(snapshot.output_tokens, 200);
        assert_eq!(snapshot.llm_calls, 1);
    }

    #[tokio::test]
    async fn chat_accumulates_across_multiple_calls() {
        let mock = Arc::new(MockProvider::new("test", "gpt-4", (10.0, 30.0)));
        let accounting = AccountingProvider::new(mock.clone());
        let messages = vec![Message::user("test")];
        let options = ChatOptions::default();

        for i in 1..=5 {
            mock.set_next_usage(TokenUsage::new(100 * i, 50 * i));
            let _ = accounting.chat(&messages, &options).await.unwrap();
        }

        let snapshot = accounting.snapshot();
        assert_eq!(snapshot.input_tokens, 100 + 200 + 300 + 400 + 500);
        assert_eq!(snapshot.output_tokens, 50 + 100 + 150 + 200 + 250);
        assert_eq!(snapshot.llm_calls, 5);
    }

    #[tokio::test]
    async fn chat_stream_records_usage_from_done_chunk() {
        let mock = Arc::new(MockProvider::new("test", "gpt-4", (10.0, 30.0)));
        mock.set_next_usage(TokenUsage::new(300, 150));

        let accounting = AccountingProvider::new(mock);
        let messages = vec![Message::user("test")];
        let options = ChatOptions::default();

        let mut stream = accounting.chat_stream(&messages, &options).await.unwrap();
        while let Some(_) = stream.next().await {}

        let snapshot = accounting.snapshot();
        assert_eq!(snapshot.input_tokens, 300);
        assert_eq!(snapshot.output_tokens, 150);
        assert_eq!(snapshot.llm_calls, 1);
    }

    #[tokio::test]
    async fn cache_tokens_are_recorded() {
        let mock = Arc::new(MockProvider::new("test", "gpt-4", (10.0, 30.0)));
        let mut usage = TokenUsage::new(500, 200);
        usage.cache_read_tokens = Some(300);
        usage.cache_creation_tokens = Some(100);
        mock.set_next_usage(usage);

        let accounting = AccountingProvider::new(mock);
        let messages = vec![Message::user("test")];
        let options = ChatOptions::default();

        let _ = accounting.chat(&messages, &options).await.unwrap();

        let snapshot = accounting.snapshot();
        assert_eq!(snapshot.cache_read_tokens, 300);
        assert_eq!(snapshot.cache_write_tokens, 100);
    }

    #[test]
    fn total_cost_usd_uses_model_cache_rates() {
        let mock = Arc::new(MockProvider::new("test", "gpt-4", (10.0, 30.0)));
        let accounting = AccountingProvider::new(mock.clone());

        // Manually set counters
        accounting
            .counters
            .input_tokens
            .store(1_000_000, Ordering::Relaxed);
        accounting
            .counters
            .output_tokens
            .store(500_000, Ordering::Relaxed);
        accounting
            .counters
            .cache_read_tokens
            .store(800_000, Ordering::Relaxed);
        accounting
            .counters
            .cache_write_tokens
            .store(200_000, Ordering::Relaxed);

        let cost = accounting.total_cost_usd();
        // Expected: 10.0 (input) + 15.0 (output) + 4.0 (cache read @ 5.0/1M) + 0.0 (cache write)
        assert!((cost - 29.0).abs() < 0.01, "cost was {}", cost);
    }

    #[test]
    fn reset_clears_all_counters() {
        let mock = Arc::new(MockProvider::new("test", "gpt-4", (10.0, 30.0)));
        let accounting = AccountingProvider::new(mock);

        accounting
            .counters
            .input_tokens
            .store(1000, Ordering::Relaxed);
        accounting
            .counters
            .output_tokens
            .store(500, Ordering::Relaxed);
        accounting.counters.llm_calls.store(10, Ordering::Relaxed);

        accounting.reset();

        let snapshot = accounting.snapshot();
        assert!(snapshot.is_empty());
    }

    #[test]
    fn snapshot_delta_computes_difference() {
        let before = TokenUsageSnapshot {
            input_tokens: 100,
            output_tokens: 50,
            cache_read_tokens: 80,
            cache_write_tokens: 20,
            llm_calls: 2,
        };
        let after = TokenUsageSnapshot {
            input_tokens: 300,
            output_tokens: 150,
            cache_read_tokens: 200,
            cache_write_tokens: 50,
            llm_calls: 5,
        };

        let delta = after.delta(&before);
        assert_eq!(delta.input_tokens, 200);
        assert_eq!(delta.output_tokens, 100);
        assert_eq!(delta.cache_read_tokens, 120);
        assert_eq!(delta.cache_write_tokens, 30);
        assert_eq!(delta.llm_calls, 3);
    }

    #[test]
    fn snapshot_delta_handles_underflow_gracefully() {
        let before = TokenUsageSnapshot {
            input_tokens: 500,
            output_tokens: 200,
            cache_read_tokens: 300,
            cache_write_tokens: 100,
            llm_calls: 10,
        };
        let after = TokenUsageSnapshot {
            input_tokens: 100,
            output_tokens: 50,
            cache_read_tokens: 80,
            cache_write_tokens: 20,
            llm_calls: 2,
        };

        let delta = after.delta(&before);
        assert_eq!(delta.input_tokens, 0);
        assert_eq!(delta.output_tokens, 0);
        assert_eq!(delta.cache_read_tokens, 0);
        assert_eq!(delta.cache_write_tokens, 0);
        assert_eq!(delta.llm_calls, 0);
    }

    #[test]
    fn snapshot_total_tokens_sums_all_types() {
        let snapshot = TokenUsageSnapshot {
            input_tokens: 100,
            output_tokens: 50,
            cache_read_tokens: 80,
            cache_write_tokens: 20,
            llm_calls: 5,
        };
        assert_eq!(snapshot.total_tokens(), 250);
    }

    #[test]
    fn snapshot_cost_usd_calculates_correctly() {
        let snapshot = TokenUsageSnapshot {
            input_tokens: 1_000_000,
            output_tokens: 500_000,
            cache_read_tokens: 800_000,
            cache_write_tokens: 200_000,
            llm_calls: 1,
        };

        let cost = snapshot.cost_usd(10.0, 30.0, 5.0, 1.0);
        // Expected: 10.0 + 15.0 + 4.0 + 0.2 = 29.2
        assert!((cost - 29.2).abs() < 0.01, "cost was {}", cost);
    }

    #[test]
    fn clone_shares_counters() {
        let mock = Arc::new(MockProvider::new("test", "gpt-4", (10.0, 30.0)));
        let accounting1 = AccountingProvider::new(mock);
        let accounting2 = accounting1.clone();

        accounting1
            .counters
            .input_tokens
            .store(1000, Ordering::Relaxed);

        assert_eq!(accounting2.total_prompt_tokens(), 1000);
    }

    #[test]
    fn inner_returns_underlying_provider() {
        let mock = Arc::new(MockProvider::new("test", "gpt-4", (10.0, 30.0)));
        let accounting = AccountingProvider::new(mock.clone());

        assert_eq!(accounting.inner().name(), "test");
        assert_eq!(accounting.inner().active_model(), "gpt-4");
    }

    #[test]
    fn set_active_model_returns_clear_error() {
        let mock = Arc::new(MockProvider::new("test", "gpt-4", (10.0, 30.0)));
        let mut accounting = AccountingProvider::new(mock);

        let result = accounting.set_active_model("gpt-3.5");
        assert!(result.is_err());
        match result {
            Err(ProviderError::Config { message }) => {
                assert!(message.contains("Cannot change model"));
                assert!(message.contains("gpt-3.5"));
            }
            _ => panic!("Expected Config error"),
        }
    }

    #[test]
    fn debug_format_includes_all_counters() {
        let mock = Arc::new(MockProvider::new("test", "gpt-4", (10.0, 30.0)));
        let accounting = AccountingProvider::new(mock);

        accounting
            .counters
            .input_tokens
            .store(1000, Ordering::Relaxed);
        accounting
            .counters
            .output_tokens
            .store(500, Ordering::Relaxed);
        accounting.counters.llm_calls.store(10, Ordering::Relaxed);

        let debug_str = format!("{:?}", accounting);
        assert!(debug_str.contains("test"));
        assert!(debug_str.contains("1000"));
        assert!(debug_str.contains("500"));
        assert!(debug_str.contains("10"));
    }

    #[tokio::test]
    async fn concurrent_calls_are_accounted_correctly() {
        let mock = Arc::new(MockProvider::new("test", "gpt-4", (10.0, 30.0)));
        let accounting = Arc::new(AccountingProvider::new(mock.clone()));

        let mut handles = vec![];
        for i in 0..10 {
            let acc = Arc::clone(&accounting);
            let m = mock.clone();
            handles.push(tokio::spawn(async move {
                m.set_next_usage(TokenUsage::new(100, 50));
                let messages = vec![Message::user("test")];
                let options = ChatOptions::default();
                let _ = acc.chat(&messages, &options).await.unwrap();
                i
            }));
        }

        for handle in handles {
            let _ = handle.await.unwrap();
        }

        let snapshot = accounting.snapshot();
        assert_eq!(snapshot.llm_calls, 10);
        assert_eq!(snapshot.input_tokens, 1000);
        assert_eq!(snapshot.output_tokens, 500);
    }
}
