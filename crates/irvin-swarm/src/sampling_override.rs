//! Sampling override provider wrapper for LLM calls.
//!
//! This module provides the `SamplingOverrideProvider` struct, which wraps an inner
//! `LLMProvider` and injects per-agent sampling configurations (such as `top_p`, `max_tokens`,
//! stop sequences, penalties, seeds, thinking budgets, and prompt caching flags) into each
//! chat and stream request dynamically.

use std::sync::Arc;
use async_trait::async_trait;
use irvin_providers::traits::{
    ChatOptions, ChatResponse, ChatStream, LLMProvider, Message,
    ModelInfo, ProviderError, ProviderResult,
};

/// Wrapper that applies per-agent sampling overrides to every chat() call.
/// The inner provider handles the actual HTTP transport; this layer only
/// mutates the ChatOptions before forwarding.
pub struct SamplingOverrideProvider {
    inner: Arc<dyn LLMProvider>,
    top_p: Option<f32>,
    max_tokens: Option<usize>,
    stop: Vec<String>,
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    seed: Option<u64>,
    thinking_budget_tokens: Option<usize>,
    enable_prompt_caching: bool,
}

impl std::fmt::Debug for SamplingOverrideProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SamplingOverrideProvider")
            .field("inner", &self.inner.name())
            .field("top_p", &self.top_p)
            .field("max_tokens", &self.max_tokens)
            .field("stop_count", &self.stop.len())
            .field("seed", &self.seed)
            .finish()
    }
}

impl SamplingOverrideProvider {
    /// Creates a new sampling override provider that wraps an inner LLM provider
    /// and applies per-agent sampling parameters from the swarm agent specification.
    #[must_use]
    pub fn new(inner: Arc<dyn LLMProvider>, spec: &crate::types::SwarmAgentSpec) -> Self {
        Self {
            inner,
            top_p: spec.top_p,
            max_tokens: spec.max_tokens,
            stop: spec.stop.clone(),
            frequency_penalty: spec.frequency_penalty,
            presence_penalty: spec.presence_penalty,
            seed: spec.seed,
            thinking_budget_tokens: spec.thinking_budget_tokens,
            enable_prompt_caching: spec.enable_prompt_caching,
        }
    }

    /// Returns true if this wrapper has any overrides to apply.
    #[must_use]
    pub fn has_overrides(&self) -> bool {
        self.top_p.is_some()
            || self.max_tokens.is_some()
            || !self.stop.is_empty()
            || self.frequency_penalty.is_some()
            || self.presence_penalty.is_some()
            || self.seed.is_some()
            || self.thinking_budget_tokens.is_some()
            || self.enable_prompt_caching
    }

    /// Consume the wrapper and return the inner provider.
    /// Used when no overrides are active to avoid unnecessary wrapping.
    #[must_use]
    pub fn into_inner(self) -> Arc<dyn LLMProvider> {
        self.inner
    }

    fn apply_overrides(&self, opts: &ChatOptions) -> ChatOptions {
        let mut merged = opts.clone();
        if let Some(top_p) = self.top_p {
            merged.top_p = top_p;
        }
        if let Some(max_tokens) = self.max_tokens {
            merged.max_tokens = Some(max_tokens);
        }
        if !self.stop.is_empty() {
            merged.stop = self.stop.clone();
        }
        if let Some(fp) = self.frequency_penalty {
            merged.frequency_penalty = fp;
        }
        if let Some(pp) = self.presence_penalty {
            merged.presence_penalty = pp;
        }
        if self.seed.is_some() {
            merged.seed = self.seed;
        }
        if let Some(tb) = self.thinking_budget_tokens {
            merged.thinking_budget_tokens = Some(tb);
        }
        if self.enable_prompt_caching {
            merged.enable_prompt_caching = true;
        }
        merged
    }
}

#[async_trait]
impl LLMProvider for SamplingOverrideProvider {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn active_model(&self) -> String {
        self.inner.active_model()
    }

    fn set_active_model(&mut self, _model: &str) -> ProviderResult<()> {
        Err(ProviderError::Config {
            message: "Cannot change model through SamplingOverrideProvider".to_string(),
        })
    }

    async fn available_models(&self) -> Vec<ModelInfo> {
        self.inner.available_models().await
    }

    async fn chat(
        &self,
        messages: &[Message],
        options: &ChatOptions,
    ) -> ProviderResult<ChatResponse> {
        let merged = self.apply_overrides(options);
        self.inner.chat(messages, &merged).await
    }

    async fn chat_stream(
        &self,
        messages: &[Message],
        options: &ChatOptions,
    ) -> ProviderResult<ChatStream> {
        let merged = self.apply_overrides(options);
        self.inner.chat_stream(messages, &merged).await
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
