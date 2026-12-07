//! Factory for constructing a complete suite of circuit breakers.
//!
//! This module centralizes the creation of every circuit breaker used by the
//! engine into a single [`CircuitBreakerSuite`] instance. The suite contains
//! four independent breakers, one for Redis reads, one for Redis writes, one
//! for LLM API calls, and one for LSP server spawning. All four share the same
//! [`CircuitStateStore`] backend so that their state survives process restarts
//! when Redis is available, and falls back to an in-memory store when it is not.

#[cfg(feature = "circuit-breaker")]
use irvin_core::circuit_breaker::{CircuitBreaker, CircuitBreakerConfig, CircuitStateStore};
#[cfg(feature = "circuit-breaker")]
use redis::aio::ConnectionManager;
use std::sync::Arc;
#[cfg(feature = "circuit-breaker")]
use std::time::Duration;
use tracing::info;

/// Complete suite of circuit breakers used by the engine.
///
/// The four breakers are intentionally independent because they protect very
/// different failure domains. A Redis read failure should not trip the LLM
/// breaker, and a slow LSP spawn should not affect Redis writes. Sharing a
/// single breaker would either make the system too conservative or too
/// permissive depending on which subsystem is failing.
///
/// All four breakers share the same [`CircuitStateStore`] so that their
/// open/closed/half-open state is persisted consistently across the suite.
#[derive(Debug, Clone)]
pub struct CircuitBreakerSuite {
    /// Breaker for Redis read operations (GET, MGET, EXISTS, TTL, etc.).
    ///
    /// Configured with a higher failure threshold than the write breaker
    /// because reads are idempotent and can tolerate more transient errors
    /// before the system should stop trying.
    pub redis_read: Arc<CircuitBreaker>,
    /// Breaker for Redis write operations (SET, DEL, EXPIRE, HSET, etc.).
    ///
    /// Configured with a lower failure threshold and a longer retry timeout
    /// than the read breaker because writes are not idempotent and a failed
    /// write may indicate a more serious backend problem.
    pub redis_write: Arc<CircuitBreaker>,
    /// Breaker for LLM API calls across every provider.
    ///
    /// Protects the engine from upstream provider outages and rate limits.
    /// When this breaker trips, the [`irvin_providers::ResilientLlmProvider`]
    /// wrapper fails fast instead of waiting for a timeout on every request.
    pub llm: Arc<CircuitBreaker>,
    /// Breaker for LSP server spawning and initialization.
    ///
    /// Prevents the engine from exhausting system resources by repeatedly
    /// trying to spawn an LSP server that keeps crashing. When this breaker
    /// trips, the LSP subsystem is disabled for the rest of the engine
    /// lifetime and the code falls back to regex-based parsing.
    pub lsp: Arc<CircuitBreaker>,
}

#[cfg(feature = "circuit-breaker")]
impl CircuitBreakerSuite {
    /// Build the suite from a live Redis connection.
    ///
    /// This is the most convenient constructor: it wraps the
    /// [`ConnectionManager`] in a [`crate::RedisCircuitStateStore`] and passes
    /// a [`irvin_core::circuit_breaker::NoopMetricsSink`] as the metrics sink.
    /// Use [`CircuitBreakerSuite::new_with_store`] when you need to inject a
    /// real metrics sink or a different state store.
    pub async fn new(redis_conn: ConnectionManager) -> anyhow::Result<Self> {
        let state_store: Arc<dyn CircuitStateStore> =
            Arc::new(crate::RedisCircuitStateStore::new(redis_conn));
        Self::new_with_store(
            state_store,
            Arc::new(irvin_core::circuit_breaker::NoopMetricsSink),
        )
        .await
    }

    /// Build the suite from a pre-constructed state store and metrics sink.
    ///
    /// Use this constructor when the engine has already decided which state
    /// store to use (Redis or in-memory) and which metrics sink to wire up.
    pub async fn new_with_store(
        state_store: Arc<dyn CircuitStateStore>,
        metrics_sink: Arc<dyn irvin_core::circuit_breaker::CircuitBreakerMetricsSink>,
    ) -> anyhow::Result<Self> {
        let redis_read = Arc::new(
            CircuitBreaker::with_metrics(
                Self::config("redis_read", 5, 30, 60),
                Some(Arc::clone(&state_store)),
                Arc::clone(&metrics_sink),
            )
            .await?,
        );
        let redis_write = Arc::new(
            CircuitBreaker::with_metrics(
                Self::config("redis_write", 3, 30, 120),
                Some(Arc::clone(&state_store)),
                Arc::clone(&metrics_sink),
            )
            .await?,
        );
        let llm = Arc::new(
            CircuitBreaker::with_metrics(
                Self::config("llm", 3, 60, 120),
                Some(Arc::clone(&state_store)),
                Arc::clone(&metrics_sink),
            )
            .await?,
        );
        let lsp = Arc::new(
            CircuitBreaker::with_metrics(
                Self::config("lsp", 5, 30, 60),
                Some(state_store),
                metrics_sink,
            )
            .await?,
        );

        info!("CircuitBreakerSuite initialized: redis_read, redis_write, llm, lsp");

        Ok(Self {
            redis_read,
            redis_write,
            llm,
            lsp,
        })
    }

    /// Build a [`CircuitBreakerConfig`] with the given parameters.
    ///
    /// The half-open max attempts is hardcoded to 1 because allowing more
    /// would defeat the purpose of the half-open state: a single successful
    /// probe is enough to prove the backend has recovered.
    fn config(
        name: &str,
        threshold: u32,
        window_secs: u64,
        retry_secs: u64,
    ) -> CircuitBreakerConfig {
        CircuitBreakerConfig {
            name: name.to_string(),
            failure_threshold: threshold,
            timeout_window: Duration::from_secs(window_secs),
            retry_timeout: Duration::from_secs(retry_secs),
            half_open_max_attempts: 1,
        }
    }

    /// Build the suite from a user-provided [`irvin_config::CircuitBreakerSubsystemConfig`].
    ///
    /// This is the constructor used by the engine during normal initialization.
    /// It reads the failure thresholds, timeout windows, retry intervals and
    /// half-open max attempts from the config struct, which in turn comes from
    /// the `.irvin.json` workspace file or the `IRVIN_SUBSYSTEMS_CONFIG`
    /// environment variable.
    pub async fn with_config(
        state_store: Arc<dyn CircuitStateStore>,
        metrics_sink: Arc<dyn irvin_core::circuit_breaker::CircuitBreakerMetricsSink>,
        config: Arc<irvin_config::CircuitBreakerSubsystemConfig>,
    ) -> anyhow::Result<Self> {
        let redis_read = Arc::new(
            CircuitBreaker::with_metrics(
                Self::config_from_entry("redis_read", &config.redis_read),
                Some(Arc::clone(&state_store)),
                Arc::clone(&metrics_sink),
            )
            .await?,
        );
        let redis_write = Arc::new(
            CircuitBreaker::with_metrics(
                Self::config_from_entry("redis_write", &config.redis_write),
                Some(Arc::clone(&state_store)),
                Arc::clone(&metrics_sink),
            )
            .await?,
        );
        let llm = Arc::new(
            CircuitBreaker::with_metrics(
                Self::config_from_entry("llm", &config.llm),
                Some(Arc::clone(&state_store)),
                Arc::clone(&metrics_sink),
            )
            .await?,
        );
        let lsp = Arc::new(
            CircuitBreaker::with_metrics(
                Self::config_from_entry("lsp", &config.lsp),
                Some(state_store),
                metrics_sink,
            )
            .await?,
        );

        info!("CircuitBreakerSuite initialized from SubsystemsConfig");

        Ok(Self {
            redis_read,
            redis_write,
            llm,
            lsp,
        })
    }

    /// Convert an [`irvin_config::CircuitBreakerEntryConfig`] into a
    /// [`CircuitBreakerConfig`].
    ///
    /// The entry config stores durations as seconds for serialization
    /// convenience; this helper converts them back into [`Duration`] values
    /// and passes through every other field verbatim.
    fn config_from_entry(
        name: &str,
        e: &irvin_config::CircuitBreakerEntryConfig,
    ) -> CircuitBreakerConfig {
        CircuitBreakerConfig {
            name: name.to_string(),
            failure_threshold: e.failure_threshold,
            timeout_window: e.timeout_window(),
            retry_timeout: e.retry_timeout(),
            half_open_max_attempts: e.half_open_max_attempts,
        }
    }
}

#[cfg(all(test, feature = "circuit-breaker"))]
mod tests {
    use super::*;
    use irvin_core::circuit_breaker::{CircuitBreakerState, NoopMetricsSink};

    /// Build a suite backed by an in-memory state store and a noop metrics
    /// sink. Every test gets its own instance so there is no cross-test state
    /// contamination.
    async fn make_suite() -> CircuitBreakerSuite {
        let state_store: Arc<dyn CircuitStateStore> =
            Arc::new(crate::InMemoryCircuitStateStore::new());
        let metrics_sink: Arc<dyn irvin_core::circuit_breaker::CircuitBreakerMetricsSink> =
            Arc::new(NoopMetricsSink);
        CircuitBreakerSuite::new_with_store(state_store, metrics_sink)
            .await
            .expect("suite construction must succeed")
    }

    #[tokio::test]
    async fn new_with_store_creates_four_breakers() {
        let suite = make_suite().await;

        assert_eq!(suite.redis_read.config().name, "redis_read");
        assert_eq!(suite.redis_write.config().name, "redis_write");
        assert_eq!(suite.llm.config().name, "llm");
        assert_eq!(suite.lsp.config().name, "lsp");
    }

    #[tokio::test]
    async fn new_with_store_uses_hardcoded_defaults() {
        let suite = make_suite().await;

        // redis_read: threshold=5, window=30s, retry=60s
        assert_eq!(suite.redis_read.config().failure_threshold, 5);
        assert_eq!(suite.redis_read.config().timeout_window, Duration::from_secs(30));
        assert_eq!(suite.redis_read.config().retry_timeout, Duration::from_secs(60));

        // redis_write: threshold=3, window=30s, retry=120s
        assert_eq!(suite.redis_write.config().failure_threshold, 3);
        assert_eq!(suite.redis_write.config().timeout_window, Duration::from_secs(30));
        assert_eq!(suite.redis_write.config().retry_timeout, Duration::from_secs(120));

        // llm: threshold=3, window=60s, retry=120s
        assert_eq!(suite.llm.config().failure_threshold, 3);
        assert_eq!(suite.llm.config().timeout_window, Duration::from_secs(60));
        assert_eq!(suite.llm.config().retry_timeout, Duration::from_secs(120));

        // lsp: threshold=5, window=30s, retry=60s
        assert_eq!(suite.lsp.config().failure_threshold, 5);
        assert_eq!(suite.lsp.config().timeout_window, Duration::from_secs(30));
        assert_eq!(suite.lsp.config().retry_timeout, Duration::from_secs(60));
    }

    #[tokio::test]
    async fn all_breakers_start_closed() {
        let suite = make_suite().await;

        assert_eq!(suite.redis_read.state().await, CircuitBreakerState::Closed);
        assert_eq!(suite.redis_write.state().await, CircuitBreakerState::Closed);
        assert_eq!(suite.llm.state().await, CircuitBreakerState::Closed);
        assert_eq!(suite.lsp.state().await, CircuitBreakerState::Closed);
    }

    #[tokio::test]
    async fn all_breakers_share_half_open_max_attempts() {
        let suite = make_suite().await;

        // Every breaker uses half_open_max_attempts=1 because a single
        // successful probe is enough to prove the backend has recovered.
        assert_eq!(suite.redis_read.config().half_open_max_attempts, 1);
        assert_eq!(suite.redis_write.config().half_open_max_attempts, 1);
        assert_eq!(suite.llm.config().half_open_max_attempts, 1);
        assert_eq!(suite.lsp.config().half_open_max_attempts, 1);
    }

    #[tokio::test]
    async fn with_config_overrides_hardcoded_defaults() {
        let state_store: Arc<dyn CircuitStateStore> =
            Arc::new(crate::InMemoryCircuitStateStore::new());
        let metrics_sink: Arc<dyn irvin_core::circuit_breaker::CircuitBreakerMetricsSink> =
            Arc::new(NoopMetricsSink);

        let mut config = irvin_config::CircuitBreakerSubsystemConfig::default();
        config.redis_read.failure_threshold = 10;
        config.redis_read.timeout_window_secs = 120;
        config.redis_read.retry_timeout_secs = 300;
        config.redis_read.half_open_max_attempts = 3;

        config.llm.failure_threshold = 7;
        config.llm.timeout_window_secs = 90;
        config.llm.retry_timeout_secs = 180;
        config.llm.half_open_max_attempts = 2;

        let suite = CircuitBreakerSuite::with_config(state_store, metrics_sink, Arc::new(config))
            .await
            .expect("suite construction must succeed");

        // redis_read uses the overridden values
        assert_eq!(suite.redis_read.config().failure_threshold, 10);
        assert_eq!(suite.redis_read.config().timeout_window, Duration::from_secs(120));
        assert_eq!(suite.redis_read.config().retry_timeout, Duration::from_secs(300));
        assert_eq!(suite.redis_read.config().half_open_max_attempts, 3);

        // llm uses the overridden values
        assert_eq!(suite.llm.config().failure_threshold, 7);
        assert_eq!(suite.llm.config().timeout_window, Duration::from_secs(90));
        assert_eq!(suite.llm.config().retry_timeout, Duration::from_secs(180));
        assert_eq!(suite.llm.config().half_open_max_attempts, 2);

        // redis_write and lsp still use their defaults because we did not
        // override them in the config
        assert_eq!(suite.redis_write.config().failure_threshold, 3);
        assert_eq!(suite.lsp.config().failure_threshold, 5);
    }

    #[tokio::test]
    async fn config_helper_builds_correct_struct() {
        let cfg = CircuitBreakerSuite::config("test_breaker", 7, 45, 90);

        assert_eq!(cfg.name, "test_breaker");
        assert_eq!(cfg.failure_threshold, 7);
        assert_eq!(cfg.timeout_window, Duration::from_secs(45));
        assert_eq!(cfg.retry_timeout, Duration::from_secs(90));
        assert_eq!(cfg.half_open_max_attempts, 1);
    }

    #[tokio::test]
    async fn config_from_entry_converts_seconds_to_duration() {
        let entry = irvin_config::CircuitBreakerEntryConfig {
            failure_threshold: 12,
            timeout_window_secs: 60,
            retry_timeout_secs: 180,
            half_open_max_attempts: 5,
        };

        let cfg = CircuitBreakerSuite::config_from_entry("converted_breaker", &entry);

        assert_eq!(cfg.name, "converted_breaker");
        assert_eq!(cfg.failure_threshold, 12);
        assert_eq!(cfg.timeout_window, Duration::from_secs(60));
        assert_eq!(cfg.retry_timeout, Duration::from_secs(180));
        assert_eq!(cfg.half_open_max_attempts, 5);
    }

    #[tokio::test]
    async fn breakers_are_independent() {
        let suite = make_suite().await;

        // Trip the redis_read breaker by forcing 5 failures (its threshold)
        for _ in 0..5 {
            let _ = suite
                .redis_read
                .call(|| async { Err::<(), _>(std::io::Error::new(std::io::ErrorKind::Other, "fail")) })
                .await;
        }

        // redis_read should now be open
        assert_eq!(suite.redis_read.state().await, CircuitBreakerState::Open);

        // The other three breakers should still be closed because they have
        // not seen any failures
        assert_eq!(suite.redis_write.state().await, CircuitBreakerState::Closed);
        assert_eq!(suite.llm.state().await, CircuitBreakerState::Closed);
        assert_eq!(suite.lsp.state().await, CircuitBreakerState::Closed);
    }

    #[tokio::test]
    async fn suite_is_clone_safe() {
        let suite = make_suite().await;
        let cloned = suite.clone();

        // Both instances should point to the same underlying breakers
        assert!(Arc::ptr_eq(&suite.redis_read, &cloned.redis_read));
        assert!(Arc::ptr_eq(&suite.redis_write, &cloned.redis_write));
        assert!(Arc::ptr_eq(&suite.llm, &cloned.llm));
        assert!(Arc::ptr_eq(&suite.lsp, &cloned.lsp));
    }

    #[tokio::test]
    async fn suite_is_debug_safe() {
        let suite = make_suite().await;
        let debug_str = format!("{:?}", suite);

        assert!(debug_str.contains("CircuitBreakerSuite"));
        assert!(debug_str.contains("redis_read"));
        assert!(debug_str.contains("redis_write"));
        assert!(debug_str.contains("llm"));
        assert!(debug_str.contains("lsp"));
    }
}
