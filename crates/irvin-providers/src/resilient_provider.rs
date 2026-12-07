//! Resilience wrapper that adds circuit-breaker protection and automatic retry
//! with exponential backoff to any LLM provider. The wrapper intercepts every
//! call, checks the circuit state, and on failure decides whether to retry
//! based on the error type and the configured retry policy.
//!
//! The circuit breaker prevents cascading failures when a provider is
//! experiencing sustained issues: after a configurable number of failures
//! within a time window, the circuit opens and all subsequent calls fail
//! fast without hitting the provider. After a cooldown period, the circuit
//! enters half-open state and allows a limited number of probe calls to
//! test whether the provider has recovered.
//!
//! Retry logic uses exponential backoff with jitter to avoid thundering herd
//! problems when multiple clients retry simultaneously. The base delay
//! doubles with each attempt up to a configurable maximum, and a random
//! jitter factor is added to spread retries over time.

use crate::traits::{
    ChatOptions, ChatResponse, ChatStream, LLMProvider, Message, ModelInfo, ProviderError,
};
use async_trait::async_trait;
use irvin_core::circuit_breaker::{CircuitBreaker, CircuitBreakerError};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::time::sleep;
use tracing::{info, warn};

/// Configuration for automatic retry with exponential backoff and jitter.
/// The retry policy determines which errors are retryable, how long to wait
/// between attempts, and when to give up and propagate the error to the caller.
#[derive(Debug, Clone)]
pub struct RetryConfig {
    /// Maximum number of retry attempts before giving up. A value of 3 means
    /// the operation will be tried up to 4 times total (1 initial + 3 retries).
    pub max_retries: u32,
    /// Base delay before the first retry attempt. Subsequent delays are
    /// calculated as `base_delay * 2^attempt` with jitter applied.
    pub base_delay: Duration,
    /// Maximum delay cap for exponential backoff. Even if the calculated
    /// delay exceeds this value, it will be clamped to `max_delay`.
    pub max_delay: Duration,
    /// Jitter factor (0.0–1.0) applied to each delay to avoid thundering herd.
    /// A value of 0.1 means up to 10% random variation is added to the delay.
    pub jitter: f64,
    /// Conditions under which a retry should be attempted. Only errors matching
    /// one of these conditions will trigger a retry; all other errors fail fast.
    pub retry_on: Vec<RetryCondition>,
}

/// Conditions that trigger a retry attempt. Each variant represents a class
/// of errors that are typically transient and worth retrying after a delay.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetryCondition {
    /// Retry when the provider returns a rate-limit error (HTTP 429).
    RateLimit,
    /// Retry when the provider returns a 5xx server error.
    ServerError,
    /// Retry when the network connection times out.
    NetworkTimeout,
    /// Retry when the connection is reset by the peer.
    ConnectionReset,
}

impl Default for RetryConfig {
    fn default() -> Self {
        Self::from_config(&irvin_config::ProvidersSubsystemConfig::default())
    }
}

impl RetryConfig {
    /// Derives a retry policy from the providers subsystem settings. This
    /// is the recommended way to construct a `RetryConfig` as it ensures
    /// consistency with the rest of the engine configuration.
    #[must_use]
    pub fn from_config(config: &irvin_config::ProvidersSubsystemConfig) -> Self {
        Self {
            max_retries: config.retry_max_retries,
            base_delay: config.retry_base_delay(),
            max_delay: config.retry_max_delay(),
            jitter: config.retry_jitter,
            retry_on: vec![
                RetryCondition::RateLimit,
                RetryCondition::ServerError,
                RetryCondition::NetworkTimeout,
                RetryCondition::ConnectionReset,
            ],
        }
    }

    /// Determine whether the given error is retryable under this policy.
    /// Returns `Some(delay)` with the recommended wait time if the error
    /// should be retried, or `None` if the error should be propagated
    /// immediately to the caller.
    fn should_retry(&self, error: &ProviderError) -> Option<Duration> {
        match error {
            ProviderError::RateLimit { retry_after, .. } => {
                if self.retry_on.contains(&RetryCondition::RateLimit) {
                    Some(retry_after.unwrap_or(self.base_delay))
                } else {
                    None
                }
            }
            ProviderError::ServerError { status_code, .. } => {
                // Only retry 5xx errors, not 4xx
                if *status_code >= 500 && self.retry_on.contains(&RetryCondition::ServerError) {
                    Some(self.base_delay)
                } else {
                    None
                }
            }
            ProviderError::Network { retryable, message } => {
                if !retryable {
                    return None;
                }

                let is_timeout = message.contains("timeout") || message.contains("timed out");
                let is_reset = message.contains("connection reset")
                    || message.contains("connection refused");

                if is_timeout && self.retry_on.contains(&RetryCondition::NetworkTimeout) {
                    Some(self.base_delay)
                } else if is_reset && self.retry_on.contains(&RetryCondition::ConnectionReset) {
                    Some(self.base_delay)
                } else if *retryable {
                    // Generic retryable network error
                    Some(self.base_delay)
                } else {
                    None
                }
            }
            ProviderError::Timeout { .. } => {
                if self.retry_on.contains(&RetryCondition::NetworkTimeout) {
                    Some(self.base_delay)
                } else {
                    None
                }
            }
            // Auth, config, model errors are never retryable
            _ => None,
        }
    }

    /// Calculate the delay before the next retry attempt using exponential
    /// backoff with jitter.
    fn backoff_delay(&self, attempt: u32) -> Duration {
        let exp_delay = self
            .base_delay
            .checked_mul(2u32.saturating_pow(attempt))
            .unwrap_or(self.max_delay);
        let capped = exp_delay.min(self.max_delay);

        let effective_jitter = self.jitter.min(0.1);
        let jitter_range = capped.as_millis() as f64 * effective_jitter;
        let jitter_ms = (rand::random::<f64>() * jitter_range) as u64;

        capped + Duration::from_millis(jitter_ms)
    }
}

/// Wraps an LLM provider with circuit-breaker protection and automatic retry
/// logic. All calls to the underlying provider are intercepted, checked
/// against the circuit state, and retried on transient failures according
/// to the configured retry policy.
///
/// The wrapper is cheap to clone (all heavy state is behind `Arc`) and is
/// safe to share across threads. It implements `LLMProvider` so it can be
/// used as a drop-in replacement for the wrapped provider.
pub struct ResilientLlmProvider {
    inner: Arc<dyn LLMProvider>,
    cb: Arc<CircuitBreaker>,
    retry_config: RetryConfig,
    provider_name: String,
    total_retries: std::sync::atomic::AtomicU64,
    total_failures: std::sync::atomic::AtomicU64,
}

impl std::fmt::Debug for ResilientLlmProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResilientLlmProvider")
            .field("provider_name", &self.provider_name)
            .field("circuit_breaker", &self.cb.config().name)
            .field(
                "total_retries",
                &self.total_retries.load(std::sync::atomic::Ordering::Relaxed),
            )
            .field(
                "total_failures",
                &self.total_failures.load(std::sync::atomic::Ordering::Relaxed),
            )
            .finish_non_exhaustive()
    }
}

impl ResilientLlmProvider {
    /// Create a new resilient wrapper around the given provider with circuit
    /// breaker protection. Uses the default retry policy from
    /// `ProvidersSubsystemConfig`.
    pub fn new(inner: Arc<dyn LLMProvider>, cb: Arc<CircuitBreaker>) -> Self {
        let provider_name = inner.name().to_string();
        Self {
            inner,
            cb,
            retry_config: RetryConfig::default(),
            provider_name,
            total_retries: std::sync::atomic::AtomicU64::new(0),
            total_failures: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Builds a resilient wrapper using the given circuit breaker and
    /// subsystem retry settings. This is the preferred constructor when
    /// you have access to the engine configuration.
    pub fn with_config(
        inner: Arc<dyn LLMProvider>,
        cb: Arc<CircuitBreaker>,
        config: &irvin_config::ProvidersSubsystemConfig,
    ) -> Self {
        let provider_name = inner.name().to_string();
        Self {
            inner,
            cb,
            retry_config: RetryConfig::from_config(config),
            provider_name,
            total_retries: std::sync::atomic::AtomicU64::new(0),
            total_failures: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Override the default retry configuration. Useful for testing or
    /// when a specific provider needs different retry behavior.
    #[must_use]
    pub fn with_retry_config(mut self, config: RetryConfig) -> Self {
        self.retry_config = config;
        self
    }

    /// Return (total_retries, total_failures) counters for observability.
    /// These counters are monotonically increasing and never reset.
    #[must_use]
    pub fn stats(&self) -> (u64, u64) {
        (
            self.total_retries.load(std::sync::atomic::Ordering::Relaxed),
            self.total_failures.load(std::sync::atomic::Ordering::Relaxed),
        )
    }

    /// Execute an operation with circuit-breaker protection and automatic
    /// retry. The operation is wrapped in a closure that returns a boxed
    /// future, allowing it to be cloned and retried without re-executing
    /// side effects.
    async fn execute_with_resilience<F, T>(
        &self,
        operation_name: &str,
        operation: F,
    ) -> Result<T, ProviderError>
    where
        F: Fn() -> futures::future::BoxFuture<'static, Result<T, ProviderError>>,
    {
        let mut last_error = None;

        for attempt in 0..=self.retry_config.max_retries {
            let cb_state = self.cb.state().await;
            if matches!(
                cb_state,
                irvin_core::circuit_breaker::CircuitBreakerState::Open
            ) {
                warn!(
                    provider = %self.provider_name,
                    operation = %operation_name,
                    "Circuit breaker open, failing fast"
                );
                return Err(ProviderError::Network {
                    message: format!(
                        "Circuit breaker '{}' is open for provider '{}'",
                        self.cb.config().name,
                        self.provider_name
                    ),
                    retryable: false,
                });
            }

            let cb_result = self
                .cb
                .call(|| {
                    let op = operation();
                    async move { op.await }
                })
                .await;

            match cb_result {
                Ok(value) => {
                    if attempt > 0 {
                        info!(
                            provider = %self.provider_name,
                            operation = %operation_name,
                            attempt = attempt,
                            "Succeeded after retry"
                        );
                    }
                    return Ok(value);
                }
                Err(cb_err) => {
                    let provider_err = self.map_cb_error(cb_err, operation_name);

                    if let Some(retry_after) = self.retry_config.should_retry(&provider_err) {
                        if attempt < self.retry_config.max_retries {
                            let delay = self.retry_config.backoff_delay(attempt);
                            let actual_delay = retry_after.max(delay);

                            self.total_retries
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

                            warn!(
                                provider = %self.provider_name,
                                operation = %operation_name,
                                attempt = attempt + 1,
                                max = self.retry_config.max_retries,
                                delay_ms = actual_delay.as_millis() as u64,
                                error = %provider_err,
                                "Retrying after backoff"
                            );

                            sleep(actual_delay).await;
                            last_error = Some(provider_err);
                            continue;
                        }
                    }

                    self.total_failures
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

                    irvin_telemetry::metrics::record_llm_call(
                        &self.provider_name,
                        "error",
                        0.0,
                    );

                    return Err(provider_err);
                }
            }
        }

        self.total_failures
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

        Err(last_error.unwrap_or_else(|| {
            ProviderError::Internal("All retries exhausted".to_string())
        }))
    }

    /// Map a circuit breaker error to a provider error with appropriate
    /// classification. The mapping preserves as much context as possible
    /// to help callers decide how to handle the error.
    fn map_cb_error(&self, err: CircuitBreakerError, operation: &str) -> ProviderError {
        match err {
            CircuitBreakerError::Open { name } => ProviderError::Network {
                message: format!("Circuit '{}' is open ({})", name, operation),
                retryable: false,
            },
            CircuitBreakerError::HalfOpenMaxAttempts { name } => ProviderError::Network {
                message: format!("Circuit '{}' half-open limit reached ({})", name, operation),
                retryable: false,
            },
            CircuitBreakerError::ExecutionFailed(inner_err) => {
                // Try to recover the original ProviderError without losing
                // structured information such as the `retryable` flag.
                if let Some(provider_err) = inner_err.downcast_ref::<ProviderError>() {
                    return provider_err.clone();
                }

                // Try to extract structured error information from the inner error
                let err_str = inner_err.to_string();

                // Check for HTTP status codes in the error message
                if let Some(status_code) = extract_http_status(&err_str) {
                    match status_code {
                        429 => ProviderError::RateLimit {
                            message: format!("Rate limited by {}: {}", self.provider_name, err_str),
                            retry_after: extract_retry_after(&err_str),
                        },
                        500..=599 => ProviderError::ServerError {
                            status_code,
                            message: format!("Server error from {}: {}", self.provider_name, err_str),
                        },
                        _ => ProviderError::Network {
                            message: format!("HTTP {} from {}: {}", status_code, self.provider_name, err_str),
                            retryable: status_code >= 500,
                        },
                    }
                } else if err_str.contains("timeout") || err_str.contains("timed out") {
                    ProviderError::Timeout {
                        timeout: Duration::from_secs(30), // Default timeout
                    }
                } else {
                    ProviderError::Internal(format!(
                        "{} failed for {}: {}",
                        operation, self.provider_name, err_str
                    ))
                }
            }
            CircuitBreakerError::StateStoreError(msg) => ProviderError::Network {
                message: format!("Circuit breaker state store error: {}", msg),
                retryable: true,
            },
            CircuitBreakerError::SerializationError(msg) => {
                ProviderError::Internal(format!("Serialization error: {}", msg))
            }
        }
    }
}

/// Extract HTTP status code from an error message if present.
/// Looks for patterns like "HTTP 429", "status 503", "code: 500".
fn extract_http_status(err_str: &str) -> Option<u16> {
    let lower = err_str.to_lowercase();
    let patterns = [
        "http ", "http/", "status ", "status: ", "statuscode: ",
        "code: ", "code ", "error ", "error: ",
    ];
    for pattern in patterns {
        if let Some(pos) = lower.find(pattern) {
            let start = pos + pattern.len();
            let rest = &lower[start..];
            let rest = rest.trim_start();
            if let Some(end) = rest.find(|c: char| !c.is_ascii_digit()) {
                if let Ok(code) = rest[..end].parse::<u16>() {
                    if (100..600).contains(&code) {
                        return Some(code);
                    }
                }
            } else if let Ok(code) = rest.parse::<u16>() {
                if (100..600).contains(&code) {
                    return Some(code);
                }
            }
        }
    }
    None
}

/// Extract Retry-After value from an error message if present.
/// Looks for patterns like "retry after 30", "Retry-After: 60".
fn extract_retry_after(err_str: &str) -> Option<Duration> {
    let lower = err_str.to_lowercase();
    let patterns = [
        "retry after ", "retry after: ", "retry-after: ",
        "retry_after: ", "retry_after ", "retry in ",
    ];
    for pattern in patterns {
        if let Some(pos) = lower.find(pattern) {
            let start = pos + pattern.len();
            let rest = &lower[start..];
            let rest = rest.trim_start();
            if let Some(end) = rest.find(|c: char| !c.is_ascii_digit()) {
                if let Ok(secs) = rest[..end].parse::<u64>() {
                    return Some(Duration::from_secs(secs));
                }
            } else if let Ok(secs) = rest.parse::<u64>() {
                return Some(Duration::from_secs(secs));
            }
        }
    }
    None
}

#[async_trait]
impl LLMProvider for ResilientLlmProvider {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn active_model(&self) -> String {
        self.inner.active_model()
    }

    fn set_active_model(&mut self, model: &str) -> Result<(), ProviderError> {
        // Delegate to the inner provider. We need interior mutability here
        // because LLMProvider requires &mut self but we only have Arc<dyn LLMProvider>.
        // This is a known limitation; model switching should be done at
        // configuration time when possible.
        warn!(
            provider = %self.provider_name,
            model = %model,
            "set_active_model called on ResilientLlmProvider; this requires interior mutability and may not work as expected"
        );
        // We cannot call set_active_model on Arc<dyn LLMProvider> because it requires &mut self.
        // Return an error explaining the limitation.
        Err(ProviderError::Config {
            message: format!(
                "Cannot change model through ResilientLlmProvider wrapper. \
                 Configure the model '{}' when creating the underlying provider, \
                 or use the provider directly without the resilience wrapper.",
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
        let inner = Arc::clone(&self.inner);
        let messages_owned = messages.to_vec();
        let options_owned = options.clone();

        self.execute_with_resilience("chat", move || {
            let inner = Arc::clone(&inner);
            let messages = messages_owned.clone();
            let options = options_owned.clone();
            Box::pin(async move {
                let start = Instant::now();
                let result = inner.chat(&messages, &options).await;
                let elapsed = start.elapsed();

                if result.is_ok() {
                    irvin_telemetry::metrics::record_llm_call(
                        inner.name(),
                        "success",
                        elapsed.as_millis() as f64,
                    );
                }

                result
            })
        })
        .await
    }

    async fn chat_stream(
        &self,
        messages: &[Message],
        options: &ChatOptions,
    ) -> Result<ChatStream, ProviderError> {
        let inner = Arc::clone(&self.inner);
        let messages_owned = messages.to_vec();
        let options_owned = options.clone();

        self.execute_with_resilience("chat_stream", move || {
            let inner = Arc::clone(&inner);
            let messages = messages_owned.clone();
            let options = options_owned.clone();
            Box::pin(async move {
                let start = Instant::now();
                let result = inner.chat_stream(&messages, &options).await;
                let elapsed = start.elapsed();

                if result.is_ok() {
                    irvin_telemetry::metrics::record_llm_call(
                        inner.name(),
                        "success",
                        elapsed.as_millis() as f64,
                    );
                }

                result
            })
        })
        .await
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

    fn estimate_cost(&self, prompt_tokens: usize, completion_tokens: usize) -> f64 {
        self.inner.estimate_cost(prompt_tokens, completion_tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::Message;
    use irvin_core::circuit_breaker::{CircuitBreakerConfig, CircuitBreakerState, NoopMetricsSink};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    /// Mock provider that can be configured to fail a certain number of times
    /// before succeeding, allowing us to test retry logic deterministically.
    #[derive(Debug)]
    struct MockProvider {
        name: String,
        fail_count: AtomicUsize,
        max_failures: usize,
    }

    impl MockProvider {
        fn new(name: &str, max_failures: usize) -> Self {
            Self {
                name: name.to_string(),
                fail_count: AtomicUsize::new(0),
                max_failures,
            }
        }

        fn failure_count(&self) -> usize {
            self.fail_count.load(Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl LLMProvider for MockProvider {
        fn name(&self) -> &str {
            &self.name
        }

        fn active_model(&self) -> String {
            "mock-model".to_string()
        }

        fn set_active_model(&mut self, _model: &str) -> Result<(), ProviderError> {
            Ok(())
        }

        async fn available_models(&self) -> Vec<ModelInfo> {
            vec![]
        }

        async fn chat(
            &self,
            _messages: &[Message],
            _options: &ChatOptions,
        ) -> Result<ChatResponse, ProviderError> {
            let count = self.fail_count.fetch_add(1, Ordering::SeqCst);
            if count < self.max_failures {
                Err(ProviderError::Network {
                    message: format!("Simulated failure {}", count + 1),
                    retryable: true,
                })
            } else {
                Ok(ChatResponse {
                    message: Message::assistant("success".to_string()),
                    usage: Default::default(),
                    model: String::new(),
                    finish_reason: None,
                    latency: std::time::Duration::ZERO,
                    metadata: Default::default(),
                    reasoning_content: None,
                })
            }
        }

        async fn chat_stream(
            &self,
            messages: &[Message],
            options: &ChatOptions,
        ) -> Result<ChatStream, ProviderError> {
            // For simplicity, just call chat and wrap in a stream
            let response = self.chat(messages, options).await?;
            Ok(Box::pin(futures::stream::once(async move {
                Ok(crate::traits::StreamChunk::Content(response.message.content))
            })))
        }

        fn count_tokens(&self, text: &str) -> Result<usize, ProviderError> {
            Ok(text.len() / 4)
        }

        fn max_context_tokens(&self) -> usize {
            4096
        }

        async fn health_check(&self) -> Result<bool, ProviderError> {
            Ok(true)
        }
    }

    async fn create_test_circuit_breaker(name: &str) -> Arc<CircuitBreaker> {
        let config = CircuitBreakerConfig {
            name: name.to_string(),
            failure_threshold: 3,
            timeout_window: Duration::from_secs(60),
            retry_timeout: Duration::from_secs(30),
            half_open_max_attempts: 1,
        };
        Arc::new(
            CircuitBreaker::with_metrics(config, None, Arc::new(NoopMetricsSink))
                .await
                .unwrap(),
        )
    }

    fn create_test_circuit_breaker_blocking(name: &str) -> Arc<CircuitBreaker> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(create_test_circuit_breaker(name))
    }

    #[test]
    fn retry_config_default_matches_subsystem_config() {
        let config = RetryConfig::default();
        assert_eq!(config.max_retries, 3);
        assert_eq!(config.base_delay, Duration::from_millis(500));
        assert_eq!(config.max_delay, Duration::from_secs(30));
        assert!((config.jitter - 0.15).abs() < f64::EPSILON);
        assert_eq!(config.retry_on.len(), 4);
    }

    #[test]
    fn retry_config_should_retry_rate_limit() {
        let config = RetryConfig::default();
        let error = ProviderError::RateLimit {
            message: "rate limited".to_string(),
            retry_after: Some(Duration::from_secs(10)),
        };
        assert_eq!(config.should_retry(&error), Some(Duration::from_secs(10)));
    }

    #[test]
    fn retry_config_should_retry_server_error_5xx() {
        let config = RetryConfig::default();
        let error = ProviderError::ServerError {
            status_code: 503,
            message: "service unavailable".to_string(),
        };
        assert!(config.should_retry(&error).is_some());
    }

    #[test]
    fn retry_config_should_not_retry_client_error_4xx() {
        let config = RetryConfig::default();
        let error = ProviderError::ServerError {
            status_code: 400,
            message: "bad request".to_string(),
        };
        assert!(config.should_retry(&error).is_none());
    }

    #[test]
    fn retry_config_should_not_retry_auth_error() {
        let config = RetryConfig::default();
        let error = ProviderError::Auth {
            message: "invalid key".to_string(),
            status_code: Some(401),
        };
        assert!(config.should_retry(&error).is_none());
    }

    #[test]
    fn retry_config_should_retry_network_timeout() {
        let config = RetryConfig::default();
        let error = ProviderError::Network {
            message: "connection timeout after 30s".to_string(),
            retryable: true,
        };
        assert!(config.should_retry(&error).is_some());
    }

    #[test]
    fn retry_config_should_not_retry_non_retryable_network_error() {
        let config = RetryConfig::default();
        let error = ProviderError::Network {
            message: "DNS resolution failed".to_string(),
            retryable: false,
        };
        assert!(config.should_retry(&error).is_none());
    }

    #[test]
    fn backoff_delay_increases_exponentially() {
        let config = RetryConfig::default();
        let d0 = config.backoff_delay(0);
        let d1 = config.backoff_delay(1);
        let d2 = config.backoff_delay(2);

        // Allow for jitter (up to 15% variation)
        assert!(d1.as_millis() > d0.as_millis() * 180 / 100);
        assert!(d2.as_millis() > d1.as_millis() * 180 / 100);
    }

    #[test]
    fn backoff_delay_capped_at_max_delay() {
        let config = RetryConfig::default();
        let d10 = config.backoff_delay(10);
        let d20 = config.backoff_delay(20);

        // Both should be close to max_delay (within jitter range)
        let max_with_jitter = config.max_delay.as_millis() as u64
            + (config.max_delay.as_millis() as f64 * config.jitter) as u64;
        assert!(d10.as_millis() as u64 <= max_with_jitter);
        assert!(d20.as_millis() as u64 <= max_with_jitter);
    }

    #[test]
    fn extract_http_status_finds_codes() {
        assert_eq!(extract_http_status("HTTP 429 Too Many Requests"), Some(429));
        assert_eq!(extract_http_status("status 503"), Some(503));
        assert_eq!(extract_http_status("error code: 500"), Some(500));
        assert_eq!(extract_http_status("no status here"), None);
    }

    #[test]
    fn extract_retry_after_finds_values() {
        assert_eq!(
            extract_retry_after("retry after 30 seconds"),
            Some(Duration::from_secs(30))
        );
        assert_eq!(
            extract_retry_after("Retry-After: 60"),
            Some(Duration::from_secs(60))
        );
        assert_eq!(extract_retry_after("no retry info"), None);
    }

    #[tokio::test]
    async fn resilient_provider_retries_on_transient_failure() {
        let mock = Arc::new(MockProvider::new("test-provider", 2));
        let cb = create_test_circuit_breaker("test-cb").await;
        let resilient = ResilientLlmProvider::new(mock.clone(), cb)
            .with_retry_config(RetryConfig {
                max_retries: 3,
                base_delay: Duration::from_millis(10),
                max_delay: Duration::from_millis(100),
                jitter: 0.0,
                retry_on: vec![RetryCondition::NetworkTimeout],
            });

        let messages = vec![Message::user("test")];
        let options = ChatOptions::default();
        let result = resilient.chat(&messages, &options).await;

        assert!(result.is_ok());
        assert_eq!(mock.failure_count(), 3); // 2 failures + 1 success
        let (retries, failures) = resilient.stats();
        assert_eq!(retries, 2);
        assert_eq!(failures, 0);
    }

    #[tokio::test]
    async fn resilient_provider_gives_up_after_max_retries() {
        let mock = Arc::new(MockProvider::new("test-provider", 10));
        let cb = create_test_circuit_breaker("test-cb").await;
        let resilient = ResilientLlmProvider::new(mock.clone(), cb)
            .with_retry_config(RetryConfig {
                max_retries: 2,
                base_delay: Duration::from_millis(10),
                max_delay: Duration::from_millis(100),
                jitter: 0.0,
                retry_on: vec![RetryCondition::NetworkTimeout],
            });

        let messages = vec![Message::user("test")];
        let options = ChatOptions::default();
        let result = resilient.chat(&messages, &options).await;

        assert!(result.is_err());
        assert_eq!(mock.failure_count(), 3); // 1 initial + 2 retries
        let (retries, failures) = resilient.stats();
        assert_eq!(retries, 2);
        assert_eq!(failures, 1);
    }

    #[tokio::test]
    async fn resilient_provider_does_not_retry_non_retryable_errors() {
        #[derive(Debug)]
        struct AlwaysFailProvider;

        #[async_trait]
        impl LLMProvider for AlwaysFailProvider {
            fn name(&self) -> &str {
                "always-fail"
            }
            fn active_model(&self) -> String {
                "model".to_string()
            }
            fn set_active_model(&mut self, _: &str) -> Result<(), ProviderError> {
                Ok(())
            }
            async fn available_models(&self) -> Vec<ModelInfo> {
                vec![]
            }
            async fn chat(
                &self,
                _: &[Message],
                _: &ChatOptions,
            ) -> Result<ChatResponse, ProviderError> {
                Err(ProviderError::Auth {
                    message: "invalid key".to_string(),
                    status_code: Some(401),
                })
            }
            async fn chat_stream(
                &self,
                _: &[Message],
                _: &ChatOptions,
            ) -> Result<ChatStream, ProviderError> {
                Err(ProviderError::Auth {
                    message: "invalid key".to_string(),
                    status_code: Some(401),
                })
            }
            fn count_tokens(&self, _: &str) -> Result<usize, ProviderError> {
                Ok(0)
            }
            fn max_context_tokens(&self) -> usize {
                0
            }
            async fn health_check(&self) -> Result<bool, ProviderError> {
                Ok(true)
            }
        }

        let provider = Arc::new(AlwaysFailProvider);
        let cb = create_test_circuit_breaker("test-cb").await;
        let resilient = ResilientLlmProvider::new(provider, cb)
            .with_retry_config(RetryConfig {
                max_retries: 5,
                base_delay: Duration::from_millis(10),
                max_delay: Duration::from_millis(100),
                jitter: 0.0,
                retry_on: vec![RetryCondition::NetworkTimeout],
            });

        let messages = vec![Message::user("test")];
        let options = ChatOptions::default();
        let start = Instant::now();
        let result = resilient.chat(&messages, &options).await;
        let elapsed = start.elapsed();

        assert!(result.is_err());
        // Should fail immediately without retrying (auth errors are not retryable)
        assert!(elapsed < Duration::from_millis(50));
        let (retries, failures) = resilient.stats();
        assert_eq!(retries, 0);
        assert_eq!(failures, 1);
    }

    #[tokio::test]
    async fn resilient_provider_fails_fast_when_circuit_open() {
        let mock = Arc::new(MockProvider::new("test-provider", 0));
        let cb = create_test_circuit_breaker("test-cb").await;

        // Force circuit to open by recording failures
        for _ in 0..5 {
            let _ = cb
                .call(|| async {
                    Err::<(), _>(std::io::Error::new(std::io::ErrorKind::Other, "fail"))
                })
                .await;
        }

        assert_eq!(cb.state().await, CircuitBreakerState::Open);

        let resilient = ResilientLlmProvider::new(mock.clone(), cb);
        let messages = vec![Message::user("test")];
        let options = ChatOptions::default();
        let result = resilient.chat(&messages, &options).await;

        assert!(result.is_err());
        assert_eq!(mock.failure_count(), 0); // Should not call provider at all
    }

    #[test]
    fn resilient_provider_set_active_model_returns_error() {
        let mock = Arc::new(MockProvider::new("test-provider", 0));
        let cb = create_test_circuit_breaker_blocking("test-cb");
        let mut resilient = ResilientLlmProvider::new(mock, cb);

        let result = resilient.set_active_model("new-model");
        assert!(result.is_err());
        match result {
            Err(ProviderError::Config { message }) => {
                assert!(message.contains("Cannot change model"));
            }
            _ => panic!("Expected Config error"),
        }
    }

    #[test]
    fn resilient_provider_delegates_simple_methods() {
        let mock = Arc::new(MockProvider::new("test-provider", 0));
        let cb = create_test_circuit_breaker_blocking("test-cb");
        let resilient = ResilientLlmProvider::new(mock, cb);

        assert_eq!(resilient.name(), "test-provider");
        assert_eq!(resilient.active_model(), "mock-model");
        assert_eq!(resilient.max_context_tokens(), 4096);
        assert_eq!(resilient.count_tokens("hello world").unwrap(), 2);
    }

    #[test]
    fn retry_config_should_retry_timeout_variant() {
        let config = RetryConfig::default();
        let error = ProviderError::Timeout {
            timeout: Duration::from_secs(30),
        };
        assert!(
            config.should_retry(&error).is_some(),
            "ProviderError::Timeout must be retryable under default config"
        );
    }

    #[test]
    fn retry_config_should_not_retry_timeout_when_filtered_out() {
        let config = RetryConfig {
            max_retries: 3,
            base_delay: Duration::from_millis(100),
            max_delay: Duration::from_secs(5),
            jitter: 0.0,
            retry_on: vec![RetryCondition::RateLimit],
        };
        let error = ProviderError::Timeout {
            timeout: Duration::from_secs(30),
        };
        assert!(
            config.should_retry(&error).is_none(),
            "Timeout must not retry when NetworkTimeout is not in retry_on"
        );
    }

    #[test]
    fn retry_config_should_retry_connection_reset() {
        let config = RetryConfig::default();
        let error = ProviderError::Network {
            message: "connection reset by peer".to_string(),
            retryable: true,
        };
        assert!(
            config.should_retry(&error).is_some(),
            "connection reset must trigger retry under default config"
        );
    }

    #[test]
    fn retry_config_should_retry_connection_refused() {
        let config = RetryConfig::default();
        let error = ProviderError::Network {
            message: "connection refused".to_string(),
            retryable: true,
        };
        assert!(config.should_retry(&error).is_some());
    }

    #[test]
    fn retry_config_should_retry_generic_retryable_network() {
        let config = RetryConfig::default();
        let error = ProviderError::Network {
            message: "TLS handshake failed".to_string(),
            retryable: true,
        };
        assert!(
            config.should_retry(&error).is_some(),
            "generic retryable network errors must retry"
        );
    }

    #[test]
    fn retry_config_should_not_retry_model_not_found() {
        let config = RetryConfig::default();
        let error = ProviderError::ModelNotFound {
            model: "gpt-99".to_string(),
            message: "no such model".to_string(),
        };
        assert!(config.should_retry(&error).is_none());
    }

    #[test]
    fn retry_config_should_not_retry_invalid_response() {
        let config = RetryConfig::default();
        let error = ProviderError::InvalidResponse {
            message: "malformed JSON".to_string(),
        };
        assert!(config.should_retry(&error).is_none());
    }

    #[test]
    fn retry_config_should_not_retry_config_error() {
        let config = RetryConfig::default();
        let error = ProviderError::Config {
            message: "missing base url".to_string(),
        };
        assert!(config.should_retry(&error).is_none());
    }

    #[test]
    fn retry_config_should_not_retry_context_length_exceeded() {
        let config = RetryConfig::default();
        let error = ProviderError::ContextLengthExceeded {
            used: 200_000,
            max: 128_000,
        };
        assert!(config.should_retry(&error).is_none());
    }

    #[test]
    fn retry_config_empty_retry_on_rejects_specific_conditions() {
        let config = RetryConfig {
            max_retries: 5,
            base_delay: Duration::from_millis(100),
            max_delay: Duration::from_secs(5),
            jitter: 0.0,
            retry_on: vec![],
        };
        let must_reject: Vec<ProviderError> = vec![
            ProviderError::RateLimit { message: "".into(), retry_after: None },
            ProviderError::ServerError { status_code: 503, message: "".into() },
            ProviderError::Timeout { timeout: Duration::from_secs(1) },
        ];
        for err in &must_reject {
            assert!(
                config.should_retry(err).is_none(),
                "empty retry_on must reject {:?}, but it was accepted",
                err
            );
        }
    }

    #[test]
    fn retry_config_generic_retryable_network_always_retries_regardless_of_retry_on() {
        let config = RetryConfig {
            max_retries: 5,
            base_delay: Duration::from_millis(100),
            max_delay: Duration::from_secs(5),
            jitter: 0.0,
            retry_on: vec![],
        };
        let err = ProviderError::Network {
            message: "some transient failure".into(),
            retryable: true,
        };
        assert!(
            config.should_retry(&err).is_some(),
            "generic retryable Network errors must always retry as a safety net"
        );
    }

    #[test]
    fn retry_config_non_retryable_network_never_retries_even_with_full_retry_on() {
        let config = RetryConfig::default();
        let err = ProviderError::Network {
            message: "permanent DNS failure".into(),
            retryable: false,
        };
        assert!(config.should_retry(&err).is_none());
    }

    #[test]
    fn retry_config_rate_limit_uses_base_delay_when_no_hint() {
        let config = RetryConfig {
            max_retries: 3,
            base_delay: Duration::from_millis(250),
            max_delay: Duration::from_secs(5),
            jitter: 0.0,
            retry_on: vec![RetryCondition::RateLimit],
        };
        let error = ProviderError::RateLimit {
            message: "slow down".into(),
            retry_after: None,
        };
        assert_eq!(config.should_retry(&error), Some(Duration::from_millis(250)));
    }

    #[test]
    fn backoff_delay_with_zero_jitter_is_deterministic() {
        let config = RetryConfig {
            max_retries: 5,
            base_delay: Duration::from_millis(100),
            max_delay: Duration::from_secs(10),
            jitter: 0.0,
            retry_on: vec![],
        };
        // 100 * 2^0 = 100ms
        assert_eq!(config.backoff_delay(0), Duration::from_millis(100));
        // 100 * 2^1 = 200ms
        assert_eq!(config.backoff_delay(1), Duration::from_millis(200));
        // 100 * 2^2 = 400ms
        assert_eq!(config.backoff_delay(2), Duration::from_millis(400));
        // 100 * 2^3 = 800ms
        assert_eq!(config.backoff_delay(3), Duration::from_millis(800));
    }

    #[test]
    fn backoff_delay_zero_jitter_caps_exactly_at_max() {
        let config = RetryConfig {
            max_retries: 20,
            base_delay: Duration::from_secs(1),
            max_delay: Duration::from_secs(5),
            jitter: 0.0,
            retry_on: vec![],
        };
        assert_eq!(config.backoff_delay(20), Duration::from_secs(5));
        assert_eq!(config.backoff_delay(100), Duration::from_secs(5));
    }

    #[test]
    fn backoff_delay_repeated_calls_with_zero_jitter_are_identical() {
        let config = RetryConfig {
            max_retries: 3,
            base_delay: Duration::from_millis(100),
            max_delay: Duration::from_secs(10),
            jitter: 0.0,
            retry_on: vec![],
        };
        let a = config.backoff_delay(2);
        let b = config.backoff_delay(2);
        let c = config.backoff_delay(2);
        assert_eq!(a, b);
        assert_eq!(b, c);
    }

    #[test]
    fn extract_http_status_returns_none_for_empty_string() {
        assert_eq!(extract_http_status(""), None);
    }

    #[test]
    fn extract_http_status_returns_none_for_out_of_range_codes() {
        assert_eq!(extract_http_status("HTTP 9999"), None);
        assert_eq!(extract_http_status("status 99"), None);
        assert_eq!(extract_http_status("error 0"), None);
    }

    #[test]
    fn extract_http_status_is_case_insensitive() {
        assert_eq!(extract_http_status("HTTP 429"), Some(429));
        assert_eq!(extract_http_status("http 429"), Some(429));
        assert_eq!(extract_http_status("STATUS 503"), Some(503));
        assert_eq!(extract_http_status("Status: 500"), Some(500));
    }

    #[test]
    fn extract_http_status_finds_code_at_end_of_string() {
        assert_eq!(extract_http_status("error 500"), Some(500));
    }

    #[test]
    fn extract_retry_after_finds_retry_in_pattern() {
        assert_eq!(
            extract_retry_after("please retry in 45 seconds"),
            Some(Duration::from_secs(45))
        );
    }

    #[test]
    fn extract_retry_after_finds_underscore_variant() {
        assert_eq!(
            extract_retry_after("retry_after 12"),
            Some(Duration::from_secs(12))
        );
        assert_eq!(
            extract_retry_after("retry_after: 7"),
            Some(Duration::from_secs(7))
        );
    }

    #[test]
    fn extract_retry_after_returns_none_for_empty() {
        assert_eq!(extract_retry_after(""), None);
    }

    #[test]
    fn extract_retry_after_returns_none_for_no_digits() {
        assert_eq!(extract_retry_after("retry after some time"), None);
    }

    #[tokio::test]
    async fn map_cb_error_open_maps_to_non_retryable_network() {
        let mock = Arc::new(MockProvider::new("test", 0));
        let cb = create_test_circuit_breaker("map-test").await;
        let resilient = ResilientLlmProvider::new(mock, cb);

        let err = CircuitBreakerError::Open {
            name: "test-cb".to_string(),
        };
        let mapped = resilient.map_cb_error(err, "chat");
        match mapped {
            ProviderError::Network { message, retryable } => {
                assert!(!retryable, "Open circuit must not be retryable");
                assert!(message.contains("open"), "message: {}", message);
            }
            other => panic!("expected Network, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn map_cb_error_half_open_maps_to_non_retryable_network() {
        let mock = Arc::new(MockProvider::new("test", 0));
        let cb = create_test_circuit_breaker("map-test").await;
        let resilient = ResilientLlmProvider::new(mock, cb);

        let err = CircuitBreakerError::HalfOpenMaxAttempts {
            name: "test-cb".to_string(),
        };
        let mapped = resilient.map_cb_error(err, "chat");
        match mapped {
            ProviderError::Network { retryable, .. } => {
                assert!(!retryable);
            }
            other => panic!("expected Network, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn map_cb_error_execution_failed_recovers_provider_error() {
        let mock = Arc::new(MockProvider::new("test", 0));
        let cb = create_test_circuit_breaker("map-test").await;
        let resilient = ResilientLlmProvider::new(mock, cb);

        let original = ProviderError::Auth {
            message: "bad key".into(),
            status_code: Some(401),
        };
        let boxed: Box<dyn std::error::Error + Send + Sync> = Box::new(original.clone());
        let err = CircuitBreakerError::ExecutionFailed(boxed);

        let mapped = resilient.map_cb_error(err, "chat");
        match mapped {
            ProviderError::Auth { message, status_code } => {
                assert_eq!(message, "bad key");
                assert_eq!(status_code, Some(401));
            }
            other => panic!("expected Auth to be recovered, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn map_cb_error_execution_failed_extracts_429_from_string() {
        let mock = Arc::new(MockProvider::new("test", 0));
        let cb = create_test_circuit_breaker("map-test").await;
        let resilient = ResilientLlmProvider::new(mock, cb);

        let inner: Box<dyn std::error::Error + Send + Sync> =
            Box::from("HTTP 429 Too Many Requests retry after 15");
        let err = CircuitBreakerError::ExecutionFailed(inner);

        let mapped = resilient.map_cb_error(err, "chat");
        match mapped {
            ProviderError::RateLimit { retry_after, .. } => {
                assert_eq!(retry_after, Some(Duration::from_secs(15)));
            }
            other => panic!("expected RateLimit, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn map_cb_error_execution_failed_extracts_5xx_from_string() {
        let mock = Arc::new(MockProvider::new("test", 0));
        let cb = create_test_circuit_breaker("map-test").await;
        let resilient = ResilientLlmProvider::new(mock, cb);

        let inner: Box<dyn std::error::Error + Send + Sync> =
            Box::from("HTTP 503 Service Unavailable");
        let err = CircuitBreakerError::ExecutionFailed(inner);

        let mapped = resilient.map_cb_error(err, "chat");
        match mapped {
            ProviderError::ServerError { status_code, .. } => {
                assert_eq!(status_code, 503);
            }
            other => panic!("expected ServerError, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn map_cb_error_execution_failed_detects_timeout_in_string() {
        let mock = Arc::new(MockProvider::new("test", 0));
        let cb = create_test_circuit_breaker("map-test").await;
        let resilient = ResilientLlmProvider::new(mock, cb);

        let inner: Box<dyn std::error::Error + Send + Sync> =
            Box::from("request timed out after 30 seconds");
        let err = CircuitBreakerError::ExecutionFailed(inner);

        let mapped = resilient.map_cb_error(err, "chat");
        assert!(
            matches!(mapped, ProviderError::Timeout { .. }),
            "expected Timeout, got {:?}",
            mapped
        );
    }

    #[tokio::test]
    async fn map_cb_error_execution_failed_falls_back_to_internal() {
        let mock = Arc::new(MockProvider::new("test", 0));
        let cb = create_test_circuit_breaker("map-test").await;
        let resilient = ResilientLlmProvider::new(mock, cb);

        let inner: Box<dyn std::error::Error + Send + Sync> =
            Box::from("completely unrecognizable failure with no known pattern");
        let err = CircuitBreakerError::ExecutionFailed(inner);

        let mapped = resilient.map_cb_error(err, "chat");
        assert!(
            matches!(mapped, ProviderError::Internal(_)),
            "expected Internal, got {:?}",
            mapped
        );
    }

    #[tokio::test]
    async fn map_cb_error_state_store_is_retryable_network() {
        let mock = Arc::new(MockProvider::new("test", 0));
        let cb = create_test_circuit_breaker("map-test").await;
        let resilient = ResilientLlmProvider::new(mock, cb);

        let err = CircuitBreakerError::StateStoreError("redis connection lost".to_string());
        let mapped = resilient.map_cb_error(err, "chat");
        match mapped {
            ProviderError::Network { message, retryable } => {
                assert!(retryable, "state store errors should be retryable");
                assert!(message.contains("redis"));
            }
            other => panic!("expected Network, got {:?}", other),
        }
    }

    #[tokio::test]
    async fn map_cb_error_serialization_maps_to_internal() {
        let mock = Arc::new(MockProvider::new("test", 0));
        let cb = create_test_circuit_breaker("map-test").await;
        let resilient = ResilientLlmProvider::new(mock, cb);

        let err = CircuitBreakerError::SerializationError("invalid utf8".to_string());
        let mapped = resilient.map_cb_error(err, "chat");
        assert!(matches!(mapped, ProviderError::Internal(_)));
    }

    #[tokio::test]
    async fn with_config_uses_subsystem_retry_settings() {
        let mock = Arc::new(MockProvider::new("test", 0));
        let cb = create_test_circuit_breaker("cfg-test").await;

        let mut subsys = irvin_config::ProvidersSubsystemConfig::default();
        subsys.retry_max_retries = 7;

        let resilient = ResilientLlmProvider::with_config(mock, cb, &subsys);
        assert_eq!(resilient.retry_config.max_retries, 7);
    }

    #[tokio::test]
    async fn stats_start_at_zero() {
        let mock = Arc::new(MockProvider::new("test", 0));
        let cb = create_test_circuit_breaker("stats-test").await;
        let resilient = ResilientLlmProvider::new(mock, cb);

        let (retries, failures) = resilient.stats();
        assert_eq!(retries, 0);
        assert_eq!(failures, 0);
    }

    #[tokio::test]
    async fn resilient_provider_retries_chat_stream_on_transient_failure() {
        let mock = Arc::new(MockProvider::new("stream-test", 2));
        let cb = create_test_circuit_breaker("stream-cb").await;
        let resilient = ResilientLlmProvider::new(mock.clone(), cb)
            .with_retry_config(RetryConfig {
                max_retries: 3,
                base_delay: Duration::from_millis(10),
                max_delay: Duration::from_millis(100),
                jitter: 0.0,
                retry_on: vec![RetryCondition::NetworkTimeout],
            });

        let messages = vec![Message::user("stream test")];
        let options = ChatOptions::default();
        let result = resilient.chat_stream(&messages, &options).await;

        assert!(result.is_ok(), "chat_stream should succeed after retries");
        assert_eq!(mock.failure_count(), 3);
    }

    #[tokio::test]
    async fn resilient_provider_delegates_available_models() {
        let mock = Arc::new(MockProvider::new("test", 0));
        let cb = create_test_circuit_breaker("delegate-test").await;
        let resilient = ResilientLlmProvider::new(mock, cb);

        let models = resilient.available_models().await;
        assert!(models.is_empty());
    }

    #[tokio::test]
    async fn resilient_provider_delegates_health_check() {
        let mock = Arc::new(MockProvider::new("test", 0));
        let cb = create_test_circuit_breaker("delegate-test").await;
        let resilient = ResilientLlmProvider::new(mock, cb);

        let healthy = resilient.health_check().await.unwrap();
        assert!(healthy);
    }

    #[test]
    fn resilient_provider_delegates_pricing() {
        let mock = Arc::new(MockProvider::new("test", 0));
        let cb = create_test_circuit_breaker_blocking("delegate-test");
        let resilient = ResilientLlmProvider::new(mock, cb);

        let (input, output) = resilient.pricing();
        assert_eq!(input, 0.0);
        assert_eq!(output, 0.0);
    }

    #[test]
    fn resilient_provider_delegates_estimate_cost() {
        let mock = Arc::new(MockProvider::new("test", 0));
        let cb = create_test_circuit_breaker_blocking("delegate-test");
        let resilient = ResilientLlmProvider::new(mock, cb);

        let cost = resilient.estimate_cost(1000, 500);
        assert_eq!(cost, 0.0);
    }

    #[tokio::test]
    async fn resilient_provider_respects_provider_retry_after_hint() {
        #[derive(Debug)]
        struct RateLimitedProvider {
            calls: AtomicUsize,
        }

        #[async_trait]
        impl LLMProvider for RateLimitedProvider {
            fn name(&self) -> &str { "rate-limited" }
            fn active_model(&self) -> String { "model".into() }
            fn set_active_model(&mut self, _: &str) -> Result<(), ProviderError> { Ok(()) }
            async fn available_models(&self) -> Vec<ModelInfo> { vec![] }
            async fn chat(
                &self,
                _: &[Message],
                _: &ChatOptions,
            ) -> Result<ChatResponse, ProviderError> {
                let n = self.calls.fetch_add(1, Ordering::SeqCst);
                if n < 1 {
                    Err(ProviderError::RateLimit {
                        message: "slow down".into(),
                        retry_after: Some(Duration::from_millis(50)),
                    })
                } else {
                    Ok(ChatResponse {
                        message: Message::assistant("ok"),
                        usage: Default::default(),
                        model: String::new(),
                        finish_reason: None,
                        latency: Duration::ZERO,
                        metadata: Default::default(),
                        reasoning_content: None,
                    })
                }
            }
            async fn chat_stream(
                &self,
                _: &[Message],
                _: &ChatOptions,
            ) -> Result<ChatStream, ProviderError> {
                unimplemented!()
            }
            fn count_tokens(&self, _: &str) -> Result<usize, ProviderError> { Ok(0) }
            fn max_context_tokens(&self) -> usize { 0 }
            async fn health_check(&self) -> Result<bool, ProviderError> { Ok(true) }
        }

        let provider = Arc::new(RateLimitedProvider {
            calls: AtomicUsize::new(0),
        });
        let cb = create_test_circuit_breaker("retry-after-test").await;
        let resilient = ResilientLlmProvider::new(provider, cb)
            .with_retry_config(RetryConfig {
                max_retries: 3,
                base_delay: Duration::from_millis(1),
                max_delay: Duration::from_millis(10),
                jitter: 0.0,
                retry_on: vec![RetryCondition::RateLimit],
            });

        let start = Instant::now();
        let result = resilient.chat(&[Message::user("hi")], &ChatOptions::default()).await;
        let elapsed = start.elapsed();

        assert!(result.is_ok());
        assert!(
            elapsed >= Duration::from_millis(40),
            "should have waited at least ~50ms for retry_after, but only waited {:?}",
            elapsed
        );
    }
}
