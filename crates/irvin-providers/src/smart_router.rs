//! Intelligent provider router that selects the best LLM backend for each
//! request based on task complexity, cost, latency, capability and user
//! feedback. The router wraps the `MultiProviderRegistry` and implements the
//! `LLMProvider` trait so callers can treat it as a single provider that
//! internally dispatches to the optimal backend.
//!
//! Routing pipeline:
//!
//! Each request flows through five stages. First, the instruction is
//! classified into one of four complexity tiers by the
//! `ComplexityClassifier`. Second, providers that would exceed the daily
//! budget are filtered out. Third, the remaining candidates are scored
//! across five dimensions (cost, latency, capability, priority and
//! reliability) and ranked. Fourth, the user's historical preference for
//! the given complexity tier can override the ranking. Fifth, the selected
//! provider is invoked and the observed latency is fed back into the
//! tracker so subsequent decisions benefit from real measurements.
//!
//! Cache-aware cost estimation:
//!
//! The router accounts for prompt caching when estimating the cost of a
//! call. Most modern providers (Anthropic, OpenAI, DeepSeek) apply a
//! discount to tokens that hit the prompt cache, typically 50–90 % off the
//! input rate. The estimator assumes a conservative 30 % cache-hit ratio
//! on the input tokens when no historical data is available, and uses the
//! per-model `cache_read_cost_per_1m` and `cache_write_cost_per_1m` fields
//! exposed by the catalog.

use crate::complexity::{ComplexityClassifier, TaskComplexity};
use crate::feedback::FeedbackCollector;
use crate::registry::MultiProviderRegistry;
use crate::traits::{
    ChatOptions, ChatResponse, ChatStream, LLMProvider, Message, ModelInfo, ProviderError,
};
use dashmap::DashMap;
use parking_lot::RwLock;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};

/// Verdict produced by the judge LLM when the router is configured to
/// evaluate response quality after the fact. The judge is optional and
/// intended for experimentation; the core routing decision does not depend
/// on it.
#[derive(Debug)]
pub struct JudgeVerdict {
    /// Whether the response passed the quality threshold.
    pub passed: bool,
    /// Numeric quality score in the 0.0–1.0 range.
    pub score: f64,
    /// Human-readable explanation of the verdict.
    pub reason: String,
}

/// Sliding-window latency tracker for a single provider. The window is
/// bounded by `max_samples` so memory usage stays predictable even for
/// long-running processes. When the window is empty the tracker falls back
/// to the configured default latency so scoring never divides by zero.
struct ProviderLatencyRecord {
    samples: Vec<Duration>,
    last_updated: Instant,
    max_samples: usize,
    default_latency: Duration,
    p95_default_latency: Duration,
}

impl ProviderLatencyRecord {
    fn new(config: &irvin_config::ProvidersSubsystemConfig) -> Self {
        Self {
            samples: Vec::with_capacity(config.smart_router_latency_capacity),
            last_updated: Instant::now(),
            max_samples: config.smart_router_latency_capacity,
            default_latency: config.smart_router_default_latency(),
            p95_default_latency: config.smart_router_p95_latency(),
        }
    }

    fn record(&mut self, latency: Duration) {
        self.samples.push(latency);
        if self.samples.len() > self.max_samples {
            let drain_count = self.samples.len() - self.max_samples;
            self.samples.drain(0..drain_count);
        }
        self.last_updated = Instant::now();
    }

    fn average(&self) -> Duration {
        if self.samples.is_empty() {
            return self.default_latency;
        }
        let sum: Duration = self.samples.iter().sum();
        sum / self.samples.len() as u32
    }

    fn p95(&self) -> Duration {
        if self.samples.is_empty() {
            return self.p95_default_latency;
        }
        let mut sorted = self.samples.clone();
        sorted.sort();
        let idx = ((sorted.len() as f64 - 1.0) * 0.95).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }
}

/// Outcome of the provider selection process. The struct carries both the
/// identity of the chosen provider and the rationale so callers can log or
/// surface the decision to end users.
#[derive(Debug)]
pub struct RoutingDecision {
    /// Name of the selected provider.
    pub provider_name: String,
    /// Human-readable explanation of why this provider was chosen.
    pub reason: String,
    /// Estimated cost in USD for the expected token usage, including any
    /// cache discounts that apply to the provider's pricing model.
    pub estimated_cost: f64,
    /// Estimated latency based on the sliding-window average observed for
    /// this provider, or the configured default when no samples exist yet.
    pub estimated_latency: Duration,
}

/// Intelligent LLM provider router. Implements `LLMProvider` so it can be
/// used as a drop-in replacement for any concrete provider. Internally it
/// dispatches each request to the backend that scores highest on a
/// weighted combination of cost, latency, capability, priority and
/// reliability.
pub struct SmartRouter {
    registry: Arc<MultiProviderRegistry>,
    complexity_classifier: Arc<ComplexityClassifier>,
    latency_tracker: DashMap<String, RwLock<ProviderLatencyRecord>>,
    feedback_collector: Arc<FeedbackCollector>,
    provider_priorities: RwLock<HashMap<String, u32>>,
    judge_enabled: bool,
    judge_provider: Option<Arc<dyn LLMProvider>>,
    config: Arc<irvin_config::ProvidersSubsystemConfig>,
    last_provider: RwLock<Option<String>>,
}

impl std::fmt::Debug for SmartRouter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SmartRouter").finish_non_exhaustive()
    }
}

impl SmartRouter {
    /// Build a router backed by the default subsystem configuration. The
    /// cost ceiling, latency capacity and priority table all come from
    /// `ProvidersSubsystemConfig::default()`.
    pub fn new(
        registry: Arc<MultiProviderRegistry>,
        complexity_classifier: Arc<ComplexityClassifier>,
    ) -> Self {
        Self::with_config(
            registry,
            complexity_classifier,
            Arc::new(irvin_config::ProvidersSubsystemConfig::default()),
        )
    }

    /// Build a router with an explicit subsystem configuration. This is the
    /// entry point the engine uses at startup so operators can tune the
    /// cost ceiling and latency window without recompiling.
    pub fn with_config(
        registry: Arc<MultiProviderRegistry>,
        complexity_classifier: Arc<ComplexityClassifier>,
        config: Arc<irvin_config::ProvidersSubsystemConfig>,
    ) -> Self {
        let mut priorities = HashMap::new();
        priorities.insert("anthropic".to_string(), 10);
        priorities.insert("openai".to_string(), 20);
        priorities.insert("deepseek".to_string(), 30);
        priorities.insert("openrouter".to_string(), 40);
        priorities.insert("qwen".to_string(), 50);
        priorities.insert("ollama".to_string(), 60);

        info!(
            "SmartRouter initialized with {} priority mappings",
            priorities.len()
        );

        Self {
            registry,
            complexity_classifier,
            latency_tracker: DashMap::new(),
            feedback_collector: Arc::new(FeedbackCollector::new()),
            provider_priorities: RwLock::new(priorities),
            judge_enabled: false,
            judge_provider: None,
            config,
            last_provider: RwLock::new(None),
        }
    }

    /// Attach a judge LLM provider for post-hoc response quality
    /// evaluation. The judge is consulted only when the caller explicitly
    /// opts in; it does not affect the routing decision itself.
    pub fn with_judge(mut self, judge_provider: Arc<dyn LLMProvider>) -> Self {
        self.judge_enabled = true;
        self.judge_provider = Some(judge_provider);
        self
    }

    /// Attach an external feedback collector so routing decisions can learn
    /// from cross-provider usage patterns collected elsewhere in the
    /// application.
    pub fn with_feedback_collector(mut self, feedback_collector: Arc<FeedbackCollector>) -> Self {
        self.feedback_collector = feedback_collector;
        self
    }

    /// Override the priority for a specific provider. Lower values are
    /// tried first when two providers score identically on every other
    /// dimension.
    pub fn set_provider_priority(&self, provider: &str, priority: u32) {
        self.provider_priorities
            .write()
            .insert(provider.to_string(), priority);
        debug!("Provider '{}' priority set to {}", provider, priority);
    }

    /// Select the optimal provider for the given instruction. The method
    /// classifies the instruction, filters providers by budget, scores the
    /// survivors and returns the winner together with the rationale.
    pub async fn select_provider_for(
        &self,
        instruction: &str,
        complexity: TaskComplexity,
    ) -> Result<RoutingDecision, ProviderError> {
        debug!("Prompt classified as {:?}", complexity);

        let available = self.available_providers().await;
        if available.is_empty() {
            return Err(ProviderError::NotConfigured {
                provider: "all".to_string(),
                message: "No providers are available".to_string(),
            });
        }

        let estimated_input = Self::estimate_input_tokens(instruction);
        let estimated_output = Self::estimate_output_tokens(&complexity);
        let estimated_cache_read = (estimated_input as f64 * Self::DEFAULT_CACHE_HIT_RATIO) as usize;

        let mut budget_ok = Vec::new();
        for name in &available {
            let cost = self.registry.get_cost_for_provider(name);
            let within_budget = match cost {
                Some(c) => {
                    let est = c.estimate_cost(
                        estimated_input,
                        estimated_output,
                        Some(estimated_cache_read),
                        None,
                    );
                    self.registry.has_budget_remaining(est).await
                }
                None => true,
            };
            if within_budget {
                budget_ok.push(name);
            }
        }

        let candidates: Vec<&String> = if budget_ok.is_empty() {
            warn!("All providers over budget, falling back to any available");
            available.iter().collect()
        } else {
            budget_ok
        };

        if candidates.is_empty() {
            return Err(ProviderError::NotConfigured {
                provider: "all".to_string(),
                message: "No providers available or within budget".to_string(),
            });
        }

        let preferred = self.feedback_collector.get_provider_preference(complexity);
        if let Some(ref pref) = preferred {
            if candidates.contains(&pref) {
                debug!(
                    "Using user-preferred provider '{}' for {:?}",
                    pref, complexity
                );
                let latency = self.average_latency(pref);
                let cost = self.estimate_call_cost(pref, estimated_input, estimated_output, estimated_cache_read);
                return Ok(RoutingDecision {
                    provider_name: pref.clone(),
                    reason: format!("user preference for {:?}", complexity),
                    estimated_cost: cost,
                    estimated_latency: latency,
                });
            }
        }

        let scored: Vec<(&String, f64)> = candidates
            .iter()
            .map(|name| {
                let score = self.score_provider(name, &complexity);
                (*name, score)
            })
            .collect();

        let mut best: Vec<(&String, f64)> = scored.clone();
        best.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let (winner, winner_score) = best.first().ok_or_else(|| {
            ProviderError::NotConfigured {
                provider: "all".to_string(),
                message: "Scoring produced no candidates".to_string(),
            }
        })?;

        let cost = self.estimate_call_cost(
            winner,
            estimated_input,
            estimated_output,
            estimated_cache_read,
        );
        let latency = self.average_latency(winner);

        info!(
            provider = %winner,
            score = %winner_score,
            complexity = ?complexity,
            est_cost = %cost,
            est_latency_ms = %latency.as_millis(),
            "SmartRouter selected provider"
        );

        Ok(RoutingDecision {
            provider_name: winner.to_string(),
            reason: format!(
                "scored {:.2} for {:?} (cost, latency, capability)",
                winner_score, complexity
            ),
            estimated_cost: cost,
            estimated_latency: latency,
        })
    }

    fn score_provider(&self, name: &str, complexity: &TaskComplexity) -> f64 {
        let mut score: f64 = 100.0;

        let cost_factor = self.cost_score(name);
        score += cost_factor * 20.0;

        let latency_factor = self.latency_score(name);
        score += latency_factor * 25.0;

        let capability_factor = self.capability_score(name, complexity);
        score += capability_factor * 30.0;

        let priority_factor = self.priority_score(name);
        score += priority_factor * 15.0;

        let reliability_factor = self.reliability_score(name);
        score += reliability_factor * 10.0;

        score
    }

    fn cost_score(&self, name: &str) -> f64 {
        let cost = self.estimate_call_cost(name, 1000, 500, 300);

        if cost == 0.0 {
            return 1.0;
        }

        let max_expected = self.config.smart_router_cost_ceiling_usd;
        let normalized = (cost / max_expected).min(1.0);
        1.0 - normalized
    }

    fn latency_score(&self, name: &str) -> f64 {
        if let Some(tracker) = self.latency_tracker.get(name) {
            let record = tracker.read();
            if record.samples.is_empty() {
                return 0.5;
            }
        } else {
            return 0.5;
        }

        let avg = self.average_latency(name);
        let p95 = self.p95_latency(name);

        if avg.is_zero() {
            return 0.5;
        }

        let avg_secs = avg.as_secs_f64();
        let p95_secs = p95.as_secs_f64();

        let avg_score = if avg_secs < 1.0 {
            1.0
        } else if avg_secs < 3.0 {
            0.7
        } else if avg_secs < 5.0 {
            0.4
        } else {
            0.1
        };

        let tail_score = if p95_secs < 2.0 {
            1.0
        } else if p95_secs < 5.0 {
            0.6
        } else {
            0.2
        };

        (avg_score + tail_score) / 2.0
    }

    fn capability_score(&self, name: &str, complexity: &TaskComplexity) -> f64 {
        let models = self.registry_models(name);

        let has_tools = models.iter().any(|m| m.supports_tools);
        let has_vision = models.iter().any(|m| m.supports_vision);
        let max_ctx = models.iter().map(|m| m.max_context).max().unwrap_or(4096);

        match complexity {
            TaskComplexity::Simple => 1.0,
            TaskComplexity::Moderate => {
                let tool_score = if has_tools { 1.0 } else { 0.3 };
                let ctx_score = if max_ctx >= 32_000 { 1.0 } else { 0.5 };
                (tool_score + ctx_score) / 2.0
            }
            TaskComplexity::Complex => {
                let tool_score = if has_tools { 1.0 } else { 0.1 };
                let ctx_score = if max_ctx >= 128_000 { 1.0 } else { 0.4 };
                tool_score * 0.6 + ctx_score * 0.4
            }
            TaskComplexity::Critical => {
                let tool_score = if has_tools { 1.0 } else { 0.05 };
                let ctx_score = if max_ctx >= 128_000 { 1.0 } else { 0.3 };
                let vision_score = if has_vision { 1.0 } else { 0.5 };
                tool_score * 0.4 + ctx_score * 0.3 + vision_score * 0.3
            }
        }
    }

    fn priority_score(&self, name: &str) -> f64 {
        let priorities = self.provider_priorities.read();
        let max_priority = priorities.values().max().copied().unwrap_or(100) as f64;
        let priority = priorities.get(name).copied().unwrap_or(max_priority as u32);
        (1.0 - (priority as f64 / max_priority.max(1.0))).max(0.0)
    }

    fn reliability_score(&self, name: &str) -> f64 {
        if let Some(tracker) = self.latency_tracker.get(name) {
            let record = tracker.read();
            if record.samples.is_empty() {
                return 0.5;
            }
            let recent = &record.samples[record.samples.len().saturating_sub(10)..];
            let fast = recent.iter().filter(|d| d.as_secs() < 10).count();
            fast as f64 / recent.len().max(1) as f64
        } else {
            0.5
        }
    }

    async fn available_providers(&self) -> Vec<String> {
        let all = self.registry.list_providers();
        let mut available = Vec::new();
        for name in &all {
            if self.registry.is_provider_available(name).await {
                available.push(name.clone());
            }
        }
        available
    }

    fn registry_models(&self, name: &str) -> Vec<ModelInfo> {
        self.registry
            .get_registered(name)
            .map(|r| r.models.clone())
            .unwrap_or_default()
    }

    fn average_latency(&self, name: &str) -> Duration {
        self.latency_tracker
            .get(name)
            .map(|t| t.read().average())
            .unwrap_or_else(|| self.config.smart_router_default_latency())
    }

    fn p95_latency(&self, name: &str) -> Duration {
        self.latency_tracker
            .get(name)
            .map(|t| t.read().p95())
            .unwrap_or_else(|| self.config.smart_router_p95_latency())
    }

    /// Record an observed latency sample for the given provider. The sample
    /// is appended to the sliding window and evicts the oldest entry when
    /// the window is full.
    pub fn record_latency(&self, provider: &str, latency: Duration) {
        let entry = self
            .latency_tracker
            .entry(provider.to_string())
            .or_insert_with(|| RwLock::new(ProviderLatencyRecord::new(&self.config)));
        entry.write().record(latency);
    }

    async fn route_chat(
        &self,
        messages: &[Message],
        options: &ChatOptions,
    ) -> Result<(ChatResponse, String), ProviderError> {
        let instruction = messages
            .last()
            .map(|m| m.content.as_str())
            .unwrap_or("");

        let complexity = self.complexity_classifier.classify(instruction).await;
        let decision = self.select_provider_for(instruction, complexity).await?;

        let provider = self.registry.get_provider(&decision.provider_name).ok_or_else(|| {
            ProviderError::NotConfigured {
                provider: decision.provider_name.clone(),
                message: "Provider disappeared during routing".to_string(),
            }
        })?;

        let start = Instant::now();
        let response = provider.chat(messages, options).await?;
        let elapsed = start.elapsed();

        self.record_latency(&decision.provider_name, elapsed);
        *self.last_provider.write() = Some(decision.provider_name.clone());
        irvin_telemetry::metrics::record_llm_call(
            &decision.provider_name,
            "success",
            elapsed.as_millis() as f64,
        );

        if let Some(cache_tokens) = response.usage.cache_read_tokens {
            irvin_telemetry::metrics::record_cache_hit(
                &decision.provider_name,
                cache_tokens as u64,
            );
        }
        if let Some(cache_tokens) = response.usage.cache_creation_tokens {
            irvin_telemetry::metrics::record_cache_write(
                &decision.provider_name,
                cache_tokens as u64,
            );
        }

        if options.web_search.is_some() || options.enable_web_search {
            let web_calls = response
                .metadata
                .get("web_search_calls")
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(1);
            let web_cost = response
                .metadata
                .get("web_search_cost")
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or(0.0);
            irvin_telemetry::metrics::record_web_search(
                &decision.provider_name,
                web_calls,
                web_cost,
            );
        }

        self.feedback_collector.record_feedback(
            instruction,
            complexity,
            &decision.provider_name,
            true,
        );

        Ok((response, decision.provider_name))
    }

    /// Conservative cache-hit ratio used when the router has not yet
    /// observed real cache behaviour for a provider. The value matches the
    /// typical hit rate reported by Anthropic and OpenAI for long-context
    /// prompts with stable system sections.
    const DEFAULT_CACHE_HIT_RATIO: f64 = 0.30;

    /// Estimate the number of input tokens an instruction will consume. The
    /// heuristic counts characters and divides by four, which is the
    /// conventional approximation for English text across the major
    /// tokenisers.
    fn estimate_input_tokens(instruction: &str) -> usize {
        (instruction.len() + 3) / 4
    }

    /// Estimate the number of output tokens based on the complexity tier.
    /// The values are deliberately generous so the budget check does not
    /// reject a call that would actually fit.
    fn estimate_output_tokens(complexity: &TaskComplexity) -> usize {
        match complexity {
            TaskComplexity::Simple => 200,
            TaskComplexity::Moderate => 500,
            TaskComplexity::Complex => 2000,
            TaskComplexity::Critical => 4000,
        }
    }

    /// Compute the expected cost of a call to `provider` given the
    /// estimated token counts, including any cache-read discount the
    /// provider's pricing model exposes.
    fn estimate_call_cost(
        &self,
        provider: &str,
        input_tokens: usize,
        output_tokens: usize,
        cache_read_tokens: usize,
    ) -> f64 {
        self.registry
            .get_cost_for_provider(provider)
            .map(|c| {
                c.estimate_cost(
                    input_tokens,
                    output_tokens,
                    Some(cache_read_tokens),
                    None,
                )
            })
            .unwrap_or(0.0)
    }
}

#[async_trait::async_trait]
impl LLMProvider for SmartRouter {
    fn name(&self) -> &str {
        "smart-router"
    }

    fn active_model(&self) -> String {
        "auto-selected".to_string()
    }

    fn set_active_model(&mut self, _model: &str) -> Result<(), ProviderError> {
        Ok(())
    }

    async fn available_models(&self) -> Vec<ModelInfo> {
        vec![ModelInfo {
            id: "auto-selected".to_string(),
            name: "Auto-selected by Smart Router".to_string(),
            max_context: 1_048_576,
            max_output: 128_000,
            supports_tools: true,
            supports_streaming: true,
            supports_vision: true,
            supports_web_search: false,
            input_cost_per_1m: 0.0,
            output_cost_per_1m: 0.0,
            cache_read_cost_per_1m: None,
            cache_write_cost_per_1m: None,
            knowledge_cutoff: None,
            release_date: None,
        }]
    }

    async fn chat(
        &self,
        messages: &[Message],
        options: &ChatOptions,
    ) -> Result<ChatResponse, ProviderError> {
        let (response, provider_name) = self.route_chat(messages, options).await?;
        debug!(
            provider = %provider_name,
            tokens = %response.usage.total_tokens,
            "SmartRouter chat completed"
        );
        Ok(response)
    }

    async fn chat_stream(
        &self,
        messages: &[Message],
        options: &ChatOptions,
    ) -> Result<ChatStream, ProviderError> {
        let instruction = messages
            .last()
            .map(|m| m.content.as_str())
            .unwrap_or("");

        let complexity = self.complexity_classifier.classify(instruction).await;
        let decision = self.select_provider_for(instruction, complexity).await?;

        let provider = self.registry.get_provider(&decision.provider_name).ok_or_else(|| {
            ProviderError::NotConfigured {
                provider: decision.provider_name.clone(),
                message: "Provider disappeared during routing".to_string(),
            }
        })?;

        info!(
            provider = %decision.provider_name,
            reason = %decision.reason,
            "SmartRouter routing stream request"
        );

        provider.chat_stream(messages, options).await
    }

    fn count_tokens(&self, text: &str) -> Result<usize, ProviderError> {
        Ok((text.len() + 3) / 4)
    }

    fn max_context_tokens(&self) -> usize {
        1_048_576
    }

    async fn health_check(&self) -> Result<bool, ProviderError> {
        let available = self.available_providers().await;
        Ok(!available.is_empty())
    }

    fn pricing(&self) -> (f64, f64) {
        let last = self.last_provider.read().clone();
        if let Some(name) = last.as_ref() {
            if let Some(registered) = self.registry.get_registered(name) {
                if let Some(model) = registered.models.first() {
                    let cache_read_rate = model
                        .cache_read_cost_per_1m
                        .unwrap_or(model.input_cost_per_1m * 0.5);
                    let cache_write_rate = model.input_cost_per_1m * 0.1;
                    return (
                        model.input_cost_per_1m + cache_read_rate + cache_write_rate,
                        model.output_cost_per_1m,
                    );
                }
            }
        }

        let providers = self.registry.list_providers();
        if providers.is_empty() {
            return (0.0, 0.0);
        }
        let mut sum_in = 0.0;
        let mut sum_out = 0.0;
        let mut count: u32 = 0;
        for name in &providers {
            if let Some(registered) = self.registry.get_registered(name) {
                if let Some(model) = registered.models.first() {
                    let cache_read_rate = model
                        .cache_read_cost_per_1m
                        .unwrap_or(model.input_cost_per_1m * 0.5);
                    let cache_write_rate = model.input_cost_per_1m * 0.1;
                    sum_in += model.input_cost_per_1m + cache_read_rate + cache_write_rate;
                    sum_out += model.output_cost_per_1m;
                    count += 1;
                }
            }
        }
        if count == 0 {
            (0.0, 0.0)
        } else {
            (sum_in / count as f64, sum_out / count as f64)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use irvin_config::ProvidersSubsystemConfig;
    use crate::catalog::{AuthConfig, ModelDefinition, ProtocolKind, ProviderDefinition, ProviderCatalog};
    use crate::config::ProviderConfig;
    use crate::feedback::FeedbackCollector;
    use crate::traits::{Message, ChatOptions, ChatResponse, ChatStream, ModelInfo, ProviderResult};

    fn default_config() -> ProvidersSubsystemConfig {
        ProvidersSubsystemConfig::default()
    }

    #[test]
    fn provider_latency_record_returns_default_when_empty() {
        let config = default_config();
        let record = ProviderLatencyRecord::new(&config);
        assert_eq!(record.average(), config.smart_router_default_latency());
        assert_eq!(record.p95(), config.smart_router_p95_latency());
    }

    #[test]
    fn provider_latency_record_averages_samples() {
        let config = default_config();
        let mut record = ProviderLatencyRecord::new(&config);
        record.record(Duration::from_millis(100));
        record.record(Duration::from_millis(200));
        record.record(Duration::from_millis(300));
        assert_eq!(record.average(), Duration::from_millis(200));
    }

    #[test]
    fn provider_latency_record_evicts_oldest_when_full() {
        let mut config = default_config();
        config.smart_router_latency_capacity = 100;
        let mut record = ProviderLatencyRecord::new(&config);
        for i in 0..150 {
            record.record(Duration::from_millis(i));
        }
        assert_eq!(record.samples.len(), 100);
        assert_eq!(record.samples[0], Duration::from_millis(50));
    }

    #[test]
    fn provider_latency_record_p95_returns_last_sample_for_small_window() {
        let config = default_config();
        let mut record = ProviderLatencyRecord::new(&config);
        for i in 1..=20 {
            record.record(Duration::from_millis(i * 10));
        }
        let p95 = record.p95();
        assert_eq!(p95, Duration::from_millis(190));
    }

    #[test]
    fn cost_score_returns_one_for_free_provider() {
        let router = SmartRouter::new(
            Arc::new(MultiProviderRegistry::default()),
            Arc::new(ComplexityClassifier::default()),
        );
        let score = router.cost_score("ollama");
        assert!(
            (score - 1.0).abs() < f64::EPSILON,
            "free provider must score 1.0, got {}",
            score
        );
    }

    #[test]
    fn priority_score_ranks_anthropic_above_ollama() {
        let router = SmartRouter::new(
            Arc::new(MultiProviderRegistry::default()),
            Arc::new(ComplexityClassifier::default()),
        );
        let high = router.priority_score("anthropic");
        let low = router.priority_score("ollama");
        assert!(
            high > low,
            "anthropic (priority 10) must outrank ollama (priority 60): high={}, low={}",
            high,
            low
        );
    }

    #[test]
    fn priority_score_returns_zero_for_unknown_provider() {
        let router = SmartRouter::new(
            Arc::new(MultiProviderRegistry::default()),
            Arc::new(ComplexityClassifier::default()),
        );
        let score = router.priority_score("nonexistent");
        assert!(
            (score - 0.0).abs() < f64::EPSILON,
            "unknown provider must score 0.0, got {}",
            score
        );
    }

    #[test]
    fn reliability_score_returns_half_when_no_samples() {
        let router = SmartRouter::new(
            Arc::new(MultiProviderRegistry::default()),
            Arc::new(ComplexityClassifier::default()),
        );
        let score = router.reliability_score("anthropic");
        assert!(
            (score - 0.5).abs() < f64::EPSILON,
            "provider with no samples must score 0.5, got {}",
            score
        );
    }

    #[test]
    fn estimate_input_tokens_uses_four_chars_per_token() {
        let tokens = SmartRouter::estimate_input_tokens("hello world, this is a test");
        assert_eq!(tokens, 7);
    }

    #[test]
    fn estimate_output_tokens_grows_with_complexity() {
        let simple = SmartRouter::estimate_output_tokens(&TaskComplexity::Simple);
        let critical = SmartRouter::estimate_output_tokens(&TaskComplexity::Critical);
        assert!(critical > simple);
    }

    #[test]
    fn estimate_call_cost_returns_zero_for_unknown_provider() {
        let router = SmartRouter::new(
            Arc::new(MultiProviderRegistry::default()),
            Arc::new(ComplexityClassifier::default()),
        );
        let cost = router.estimate_call_cost("nonexistent", 1000, 500, 300);
        assert!(
            (cost - 0.0).abs() < f64::EPSILON,
            "unknown provider must cost 0.0, got {}",
            cost
        );
    }

    #[test]
    fn default_cache_hit_ratio_is_conservative() {
        assert!(
            (SmartRouter::DEFAULT_CACHE_HIT_RATIO - 0.30).abs() < f64::EPSILON,
            "default cache hit ratio must be 0.30"
        );
    }

    #[test]
    fn routing_decision_fields_are_public_and_named() {
        let decision = RoutingDecision {
            provider_name: "openai".to_string(),
            reason: "test".to_string(),
            estimated_cost: 0.01,
            estimated_latency: Duration::from_millis(500),
        };
        assert_eq!(decision.provider_name, "openai");
        assert_eq!(decision.estimated_cost, 0.01);
        assert_eq!(decision.estimated_latency, Duration::from_millis(500));
    }

    #[test]
    fn capability_score_returns_one_for_simple_tasks() {
        let router = SmartRouter::new(
            Arc::new(MultiProviderRegistry::default()),
            Arc::new(ComplexityClassifier::default()),
        );
        let score = router.capability_score("any", &TaskComplexity::Simple);
        assert!(
            (score - 1.0).abs() < f64::EPSILON,
            "simple tasks must score 1.0 regardless of provider, got {}",
            score
        );
    }

    #[test]
    fn latency_score_returns_half_when_average_is_zero() {
        let router = SmartRouter::new(
            Arc::new(MultiProviderRegistry::default()),
            Arc::new(ComplexityClassifier::default()),
        );
        let score = router.latency_score("unknown");
        assert!(
            (score - 0.5).abs() < f64::EPSILON,
            "unknown provider must score 0.5 on latency, got {}",
            score
        );
    }

    fn mock_provider_def(
        id: &str,
        input_cost: f64,
        output_cost: f64,
        max_ctx: usize,
        supports_tools: bool,
        supports_vision: bool,
    ) -> ProviderDefinition {
        ProviderDefinition {
            id: id.to_string(),
            name: id.to_string(),
            protocol: ProtocolKind::OpenAiCompatible,
            enabled: true,
            priority: 100,
            base_url: "http://127.0.0.1:1".to_string(),
            base_url_env: None,
            endpoint_path: "/v1/chat".to_string(),
            stream_endpoint_path: None,
            list_models_endpoint: None,
            auth: AuthConfig::None,
            default_headers: Default::default(),
            chat_overrides: Default::default(),
            models: vec![ModelDefinition {
                id: format!("{}-model", id),
                name: format!("{} Model", id),
                aliases: vec![],
                max_context: max_ctx,
                max_output: 4096,
                supports_tools,
                supports_streaming: true,
                supports_vision,
                supports_web_search: false,
                input_cost_per_1m: input_cost,
                output_cost_per_1m: output_cost,
                cache_read_cost_per_1m: None,
                cache_write_cost_per_1m: None,
                knowledge_cutoff: None,
                release_date: None,
                deprecated: None,
            }],
            dynamic_models: None,
            custom_method: None,
            custom_body_template: None,
            custom_content_type: None,
            custom_headers: vec![],
            custom_timeout_secs: None,
            custom_stream_default: None,
            custom_content_path: None,
            custom_stream_content_path: None,
            custom_raw_text_sse: false,
        }
    }

    async fn build_test_registry(providers: Vec<ProviderDefinition>) -> Arc<MultiProviderRegistry> {
        let catalog = Arc::new(ProviderCatalog::from_definitions(providers).unwrap());
        let config = ProviderConfig::default();
        Arc::new(MultiProviderRegistry::with_catalog(config, catalog).await.unwrap())
    }

    #[derive(Debug)]
    struct DummyProvider;

    #[async_trait::async_trait]
    impl LLMProvider for DummyProvider {
        fn name(&self) -> &str { "dummy" }
        fn active_model(&self) -> String { "dummy-model".into() }
        fn set_active_model(&mut self, _: &str) -> ProviderResult<()> { Ok(()) }
        async fn available_models(&self) -> Vec<ModelInfo> { vec![] }
        async fn chat(&self, _: &[Message], _: &ChatOptions) -> ProviderResult<ChatResponse> { unimplemented!() }
        async fn chat_stream(&self, _: &[Message], _: &ChatOptions) -> ProviderResult<ChatStream> { unimplemented!() }
        fn count_tokens(&self, _: &str) -> ProviderResult<usize> { Ok(0) }
        fn max_context_tokens(&self) -> usize { 0 }
        async fn health_check(&self) -> ProviderResult<bool> { Ok(true) }
    }

    #[tokio::test]
    async fn cost_score_decreases_as_cost_approaches_ceiling() {
        let registry = build_test_registry(vec![
            mock_provider_def("cheap", 0.5, 1.5, 32_000, true, false),
            mock_provider_def("expensive", 30.0, 60.0, 128_000, true, false),
        ]).await;
        let router = SmartRouter::new(registry, Arc::new(ComplexityClassifier::default()));

        let cheap_score = router.cost_score("cheap");
        let expensive_score = router.cost_score("expensive");

        assert!(cheap_score > expensive_score, "cheap ({}) should beat expensive ({})", cheap_score, expensive_score);
        assert!(expensive_score >= 0.0, "score must not be negative");
    }

    #[tokio::test]
    async fn latency_score_rewards_fast_and_stable_providers() {
        let registry = build_test_registry(vec![
            mock_provider_def("fast", 1.0, 1.0, 8_000, false, false),
            mock_provider_def("slow", 1.0, 1.0, 8_000, false, false),
        ]).await;
        let router = SmartRouter::new(registry, Arc::new(ComplexityClassifier::default()));

        // Fast provider: avg < 1s, p95 < 2s
        for _ in 0..20 {
            router.record_latency("fast", Duration::from_millis(500));
        }
        // Slow provider: avg > 5s, p95 > 5s
        for _ in 0..20 {
            router.record_latency("slow", Duration::from_millis(6000));
        }

        let fast_score = router.latency_score("fast");
        let slow_score = router.latency_score("slow");

        assert!(fast_score > slow_score, "fast ({}) should beat slow ({})", fast_score, slow_score);
    }

    #[tokio::test]
    async fn capability_score_rewards_tools_and_context_for_complex_tasks() {
        let registry = build_test_registry(vec![
            mock_provider_def("small", 1.0, 2.0, 8_000, false, false),
            mock_provider_def("capable", 1.0, 2.0, 200_000, true, true),
        ]).await;
        let router = SmartRouter::new(registry, Arc::new(ComplexityClassifier::default()));

        let small_complex = router.capability_score("small", &TaskComplexity::Complex);
        let capable_complex = router.capability_score("capable", &TaskComplexity::Complex);
        assert!(capable_complex > small_complex, "capable model must win on Complex tasks");

        let small_critical = router.capability_score("small", &TaskComplexity::Critical);
        let capable_critical = router.capability_score("capable", &TaskComplexity::Critical);
        assert!(capable_critical > small_critical, "capable model must win on Critical tasks");
    }

    #[tokio::test]
    async fn capability_score_values_vision_for_critical_tasks() {
        let registry = build_test_registry(vec![
            mock_provider_def("no_vision", 1.0, 2.0, 200_000, true, false),
            mock_provider_def("with_vision", 1.0, 2.0, 200_000, true, true),
        ]).await;
        let router = SmartRouter::new(registry, Arc::new(ComplexityClassifier::default()));

        let no_v_score = router.capability_score("no_vision", &TaskComplexity::Critical);
        let w_v_score = router.capability_score("with_vision", &TaskComplexity::Critical);
        assert!(w_v_score > no_v_score, "vision should provide a boost for Critical complexity");
    }

    #[tokio::test]
    async fn reliability_score_penalties_slow_responses() {
        let registry = build_test_registry(vec![
            mock_provider_def("reliable", 1.0, 1.0, 8_000, false, false),
            mock_provider_def("flaky", 1.0, 1.0, 8_000, false, false),
        ]).await;
        let router = SmartRouter::new(registry, Arc::new(ComplexityClassifier::default()));

        // Reliable: all under 10s
        for _ in 0..10 {
            router.record_latency("reliable", Duration::from_secs(2));
        }
        // Flaky: mostly over 10s
        for _ in 0..10 {
            router.record_latency("flaky", Duration::from_secs(15));
        }

        let reliable_score = router.reliability_score("reliable");
        let flaky_score = router.reliability_score("flaky");

        assert!((reliable_score - 1.0).abs() < f64::EPSILON, "reliable should score 1.0");
        assert!((flaky_score - 0.0).abs() < f64::EPSILON, "flaky should score 0.0");
    }

    #[tokio::test]
    async fn score_provider_combines_all_dimensions() {
        let registry = build_test_registry(vec![
            mock_provider_def("solo", 1.0, 2.0, 32_000, true, false),
        ]).await;
        let router = SmartRouter::new(registry, Arc::new(ComplexityClassifier::default()));

        let score = router.score_provider("solo", &TaskComplexity::Moderate);
        // Base is 100.0 + weighted factors. Must be strictly greater than 100.
        assert!(score > 100.0, "score {} should exceed base 100", score);
    }

    #[tokio::test]
    async fn record_latency_creates_tracker_and_stores_sample() {
        let registry = Arc::new(MultiProviderRegistry::default());
        let router = SmartRouter::new(registry, Arc::new(ComplexityClassifier::default()));

        assert!(router.latency_tracker.get("new_provider").is_none());
        router.record_latency("new_provider", Duration::from_millis(123));

        let tracker = router.latency_tracker.get("new_provider").unwrap();
        let record = tracker.read();
        assert_eq!(record.samples.len(), 1);
        assert_eq!(record.samples[0], Duration::from_millis(123));
    }

    #[test]
    fn set_provider_priority_overrides_default() {
        let router = SmartRouter::new(
            Arc::new(MultiProviderRegistry::default()),
            Arc::new(ComplexityClassifier::default()),
        );

        let default_score = router.priority_score("ollama"); // default priority 60
        router.set_provider_priority("ollama", 1); // highest priority

        let new_score = router.priority_score("ollama");
        assert!(new_score > default_score, "new priority should yield higher score");
    }

    #[test]
    fn with_judge_enables_judge_flag() {
        let router = SmartRouter::new(
            Arc::new(MultiProviderRegistry::default()),
            Arc::new(ComplexityClassifier::default()),
        );
        assert!(!router.judge_enabled);
        assert!(router.judge_provider.is_none());

        let router = router.with_judge(Arc::new(DummyProvider));
        assert!(router.judge_enabled);
        assert!(router.judge_provider.is_some());
    }

    #[tokio::test]
    async fn select_provider_for_errors_when_no_providers_available() {
        let registry = Arc::new(MultiProviderRegistry::default());
        let router = SmartRouter::new(registry, Arc::new(ComplexityClassifier::default()));

        let result = router.select_provider_for("do something", TaskComplexity::Simple).await;
        assert!(result.is_err());
        match result.unwrap_err() {
            ProviderError::NotConfigured { provider, .. } => assert_eq!(provider, "all"),
            other => panic!("Expected NotConfigured, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn select_provider_for_falls_back_when_all_over_budget() {
        let registry = build_test_registry(vec![
            mock_provider_def("expensive", 50.0, 100.0, 128_000, true, false),
        ]).await;
        // Set an impossibly low budget
        registry.set_daily_budget(0.000_000_001).await;

        let router = SmartRouter::new(registry, Arc::new(ComplexityClassifier::default()));

        // Should fallback to "any available" instead of erroring out
        let decision = router.select_provider_for("do something", TaskComplexity::Moderate).await;
        assert!(decision.is_ok(), "fallback should still pick a provider");
        assert_eq!(decision.unwrap().provider_name, "expensive");
    }

    #[tokio::test]
    async fn select_provider_for_uses_feedback_preference() {
        let registry = build_test_registry(vec![
            mock_provider_def("alpha", 1.0, 2.0, 32_000, true, false),
            mock_provider_def("beta", 5.0, 10.0, 32_000, true, false),
        ]).await;

        let feedback = Arc::new(FeedbackCollector::with_thresholds(3, 3, 0.7, 100));
        // Make "beta" the preferred provider for Simple tasks
        for _ in 0..5 {
            feedback.record_feedback("fix typo", TaskComplexity::Simple, "beta", true);
        }

        let router = SmartRouter::new(registry, Arc::new(ComplexityClassifier::default()))
            .with_feedback_collector(feedback);

        let decision = router.select_provider_for("fix typo", TaskComplexity::Simple).await.unwrap();
        assert_eq!(decision.provider_name, "beta");
        assert!(decision.reason.contains("user preference"));
    }

    #[tokio::test]
    async fn select_provider_for_picks_highest_score() {
        // "alpha" is cheaper, has larger context, and higher priority than "beta"
        let mut alpha = mock_provider_def("alpha", 0.1, 0.2, 128_000, true, true);
        alpha.priority = 10;
        let mut beta = mock_provider_def("beta", 10.0, 20.0, 8_000, false, false);
        beta.priority = 90;

        let registry = build_test_registry(vec![alpha, beta]).await;
        let router = SmartRouter::new(registry, Arc::new(ComplexityClassifier::default()));

        let decision = router.select_provider_for("complex task", TaskComplexity::Complex).await.unwrap();
        assert_eq!(decision.provider_name, "alpha");
    }

    #[tokio::test]
    async fn pricing_returns_average_when_no_last_provider() {
        let registry = build_test_registry(vec![
            mock_provider_def("p1", 10.0, 20.0, 8_000, false, false),
            mock_provider_def("p2", 30.0, 40.0, 8_000, false, false),
        ]).await;
        let router = SmartRouter::new(registry, Arc::new(ComplexityClassifier::default()));

        let (in_cost, out_cost) = router.pricing();
        // The pricing function adds cache_read_rate (50% of input) and cache_write_rate (10% of input)
        // p1: 10 + 5 + 1 = 16
        // p2: 30 + 15 + 3 = 48
        // Average: (16 + 48) / 2 = 32
        assert!((in_cost - 32.0).abs() < f64::EPSILON, "expected 32.0, got {}", in_cost);

        // p1 out: 20, p2 out: 40. Average: 30
        assert!((out_cost - 30.0).abs() < f64::EPSILON, "expected 30.0, got {}", out_cost);
    }

    #[tokio::test]
    async fn pricing_returns_zero_for_empty_registry() {
        let registry = Arc::new(MultiProviderRegistry::default());
        let router = SmartRouter::new(registry, Arc::new(ComplexityClassifier::default()));

        let (in_cost, out_cost) = router.pricing();
        assert_eq!(in_cost, 0.0);
        assert_eq!(out_cost, 0.0);
    }

    #[tokio::test]
    async fn health_check_returns_false_when_empty() {
        let registry = Arc::new(MultiProviderRegistry::default());
        let router = SmartRouter::new(registry, Arc::new(ComplexityClassifier::default()));

        let healthy = router.health_check().await.unwrap();
        assert!(!healthy);
    }

    #[tokio::test]
    async fn health_check_returns_true_when_providers_exist() {
        let registry = build_test_registry(vec![
            mock_provider_def("p1", 1.0, 1.0, 8_000, false, false),
        ]).await;
        let router = SmartRouter::new(registry, Arc::new(ComplexityClassifier::default()));

        let healthy = router.health_check().await.unwrap();
        assert!(healthy);
    }
}
