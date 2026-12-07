//! Fault tolerance primitive that prevents the engine from hammering a
//! subsystem that is currently failing.
//!
//! A circuit breaker wraps a fallible operation and tracks how many times
//! that operation has failed inside a rolling window. Once the failure count
//! crosses the configured threshold, the breaker opens and every subsequent
//! call fails immediately without invoking the underlying operation. After
//! the retry timeout elapses, the breaker moves to a half open state where a
//! small number of probes are allowed through. If a probe succeeds the
//! breaker closes and normal operation resumes. If a probe fails the breaker
//! reopens and the cycle repeats.
//!
//! The state lives in memory and can optionally be mirrored to a shared
//! store so that several engine instances observe the same circuit. The
//! store is abstracted behind [`CircuitStateStore`] so the core does not
//! depend on Redis or any other backend. Metrics are emitted through the
//! [`CircuitBreakerMetricsSink`] trait, which follows the same dependency
//! inversion pattern and lets the engine wire a Prometheus exporter without
//! creating a cycle.
//!
//! All public methods are safe to call concurrently. State transitions are
//! serialized through an async mutex so that two concurrent failures cannot
//! open the circuit twice or emit duplicate transition events.
use std::future::Future;
use std::sync::Arc;
use std::time::{Duration, Instant};
use thiserror::Error;
use tokio::sync::Mutex;
use tracing::warn;

/// Receives circuit breaker lifecycle events for observability.
///
/// Implementations forward transitions and gauge values to whatever metrics
/// backend the engine has configured, typically Prometheus. The trait exists
/// so that `irvin-core` can emit observability events without depending on
/// `irvin-telemetry`, which would create a dependency cycle.
///
/// Implementations are called from inside the state mutex, so they must not
/// perform long blocking work. Anything that needs to hit the network should
/// buffer events and flush them from a separate task.
pub trait CircuitBreakerMetricsSink: Send + Sync + std::fmt::Debug {
    /// Records that a circuit moved from one state to another.
    fn record_transition(&self, circuit: &str, from: &str, to: &str);
    /// Records the current state of a circuit as a numeric gauge.
    fn set_state(&self, circuit: &str, value: f64);
}

/// Metrics sink that discards every observation.
///
/// It is the default used by callers that construct a circuit breaker
/// without a telemetry backend, for example in tests or in embedded
/// deployments.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopMetricsSink;

impl CircuitBreakerMetricsSink for NoopMetricsSink {
    fn record_transition(&self, _circuit: &str, _from: &str, _to: &str) {}
    fn set_state(&self, _circuit: &str, _value: f64) {}
}

/// The three states a circuit breaker can be in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum CircuitBreakerState {
    /// Normal operation. Failures accumulate until the threshold is hit.
    Closed,
    /// The circuit is rejecting every call until the retry timeout passes.
    Open,
    /// A limited number of probes are being allowed through to test whether
    /// the underlying subsystem has recovered.
    HalfOpen,
}

impl Default for CircuitBreakerState {
    fn default() -> Self {
        Self::Closed
    }
}

impl CircuitBreakerState {
    /// Returns the lowercase label used in logs and metrics.
    #[must_use]
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Closed => "closed",
            Self::Open => "open",
            Self::HalfOpen => "half_open",
        }
    }

    /// Returns the numeric value used for the Prometheus gauge.
    ///
    /// The mapping is zero for closed, one half for half open, and one for
    /// open, so dashboards can chart the circuit state on a single axis.
    #[must_use]
    pub fn as_gauge_value(&self) -> f64 {
        match self {
            Self::Closed => 0.0,
            Self::HalfOpen => 0.5,
            Self::Open => 1.0,
        }
    }
}

impl std::fmt::Display for CircuitBreakerState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Configuration for one circuit breaker instance.
#[derive(Debug, Clone)]
pub struct CircuitBreakerConfig {
    /// Name used in logs and metrics. Should be unique per breaker.
    pub name: String,
    /// Number of consecutive failures that open the circuit.
    pub failure_threshold: u32,
    /// Window after the last failure during which failures are still
    /// counted. Once the window passes with no new failures, the counter
    /// resets to zero.
    pub timeout_window: Duration,
    /// Time the circuit stays open before allowing a half open probe.
    pub retry_timeout: Duration,
    /// Maximum number of concurrent probes allowed in the half open state.
    pub half_open_max_attempts: u32,
}

/// Errors returned by the circuit breaker and its state store.
#[derive(Debug, Error)]
pub enum CircuitBreakerError {
    /// The circuit is open and rejected the call without running the
    /// operation.
    #[error("Circuit breaker '{name}' is open")]
    Open {
        /// Name of the breaker that rejected the call.
        name: String,
    },
    /// The circuit is half open and the maximum number of concurrent
    /// probes has been reached.
    #[error("Circuit breaker '{name}' half-open limit reached")]
    HalfOpenMaxAttempts {
        /// Name of the breaker that hit the probe limit.
        name: String,
    },
    /// The operation ran and returned an error.
    #[error("Operation failed: {0}")]
    ExecutionFailed(Box<dyn std::error::Error + Send + Sync>),
    /// The state store rejected a read or a write.
    #[error("State store error: {0}")]
    StateStoreError(String),
    /// A persisted state could not be serialized or deserialized.
    #[error("Serialization error: {0}")]
    SerializationError(String),
}

/// Persists circuit state so multiple engine instances share the same view.
///
/// The trait exists so the core does not depend on Redis or any other
/// specific backend. The engine wires an implementation at initialization
/// time and the breaker only sees the trait object.
#[async_trait::async_trait]
pub trait CircuitStateStore: Send + Sync {
    /// Reads the persisted state for the given circuit, if any.
    async fn get_state(&self, name: &str) -> Result<Option<String>, CircuitBreakerError>;
    /// Writes the persisted state for the given circuit with a time to live.
    async fn set_state(
        &self,
        name: &str,
        state: &str,
        ttl_secs: u64,
    ) -> Result<(), CircuitBreakerError>;
}

/// Mutable state kept under the async mutex.
#[derive(Debug)]
struct StateHolder {
    state: CircuitBreakerState,
    failure_count: u32,
    last_failure_time: Option<Instant>,
    last_state_change: Instant,
    half_open_attempts: u32,
}

impl StateHolder {
    fn new() -> Self {
        Self {
            state: CircuitBreakerState::Closed,
            failure_count: 0,
            last_failure_time: None,
            last_state_change: Instant::now(),
            half_open_attempts: 0,
        }
    }
}

/// Wraps a fallible operation with circuit breaker protection.
///
/// Cloning shares the same internal state through `Arc`, so a clone is a
/// handle to the same circuit and not an independent breaker. That is
/// intentional: the engine stores one breaker per subsystem and hands out
/// clones to every component that needs to call through it.
pub struct CircuitBreaker {
    config: Arc<CircuitBreakerConfig>,
    state: Arc<Mutex<StateHolder>>,
    state_store: Option<Arc<dyn CircuitStateStore>>,
    metrics_sink: Arc<dyn CircuitBreakerMetricsSink>,
}

impl std::fmt::Debug for CircuitBreaker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CircuitBreaker")
            .field("name", &self.config.name)
            .finish()
    }
}

impl Clone for CircuitBreaker {
    fn clone(&self) -> Self {
        Self {
            config: Arc::clone(&self.config),
            state: Arc::clone(&self.state),
            state_store: self.state_store.clone(),
            metrics_sink: Arc::clone(&self.metrics_sink),
        }
    }
}

impl CircuitBreaker {
    /// Creates a breaker with the no-op metrics sink.
    ///
    /// Use this for tests and for deployments that do not export metrics.
    pub async fn new(
        config: CircuitBreakerConfig,
        state_store: Option<Arc<dyn CircuitStateStore>>,
    ) -> Result<Self, CircuitBreakerError> {
        Self::with_metrics(config, state_store, Arc::new(NoopMetricsSink)).await
    }

    /// Creates a breaker with a custom metrics sink.
    ///
    /// If a state store is provided, the breaker attempts to synchronize
    /// its initial state from the store before returning. Synchronization
    /// failures are logged but do not abort construction, since a circuit
    /// that starts fresh in the closed state is a safe default.
    pub async fn with_metrics(
        config: CircuitBreakerConfig,
        state_store: Option<Arc<dyn CircuitStateStore>>,
        metrics_sink: Arc<dyn CircuitBreakerMetricsSink>,
    ) -> Result<Self, CircuitBreakerError> {
        let breaker = Self {
            config: Arc::new(config),
            state: Arc::new(Mutex::new(StateHolder::new())),
            state_store,
            metrics_sink,
        };

        if let Err(e) = breaker.sync_from_store().await {
            warn!(
                name = %breaker.config.name,
                error = %e,
                "Failed to sync circuit breaker state from store"
            );
        }

        Ok(breaker)
    }

    /// Runs the given operation through the circuit breaker.
    ///
    /// The state check, the rolling window refresh, and the reservation of
    /// a half open slot all happen inside a single lock acquisition so that
    /// concurrent callers cannot observe an inconsistent state. The
    /// operation itself runs outside the lock so a slow call does not block
    /// other callers from being rejected or admitted.
    ///
    /// Returns the operation result on success, or a `CircuitBreakerError`
    /// when the circuit rejects the call or the operation itself fails.
    pub async fn call<F, Fut, T, E>(&self, operation: F) -> Result<T, CircuitBreakerError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<T, E>>,
        E: std::error::Error + Send + Sync + 'static,
    {
        let admission = {
            let mut state = self.state.lock().await;
            self.check_and_update_state(&mut state).await;

            match state.state {
                CircuitBreakerState::Open => {
                    return Err(CircuitBreakerError::Open {
                        name: self.config.name.clone(),
                    });
                }
                CircuitBreakerState::HalfOpen => {
                    if state.half_open_attempts >= self.config.half_open_max_attempts {
                        return Err(CircuitBreakerError::HalfOpenMaxAttempts {
                            name: self.config.name.clone(),
                        });
                    }
                    state.half_open_attempts += 1;
                    CircuitBreakerState::HalfOpen
                }
                CircuitBreakerState::Closed => CircuitBreakerState::Closed,
            }
        };

        let result = operation().await;

        match result {
            Ok(value) => {
                self.on_success(admission).await;
                Ok(value)
            }
            Err(error) => {
                self.on_failure(admission).await;
                Err(CircuitBreakerError::ExecutionFailed(Box::new(error)))
            }
        }
    }

    /// Returns the current state of the circuit.
    #[must_use]
    pub async fn state(&self) -> CircuitBreakerState {
        self.state.lock().await.state
    }

    /// Returns the configuration this breaker was built with.
    #[must_use]
    pub fn config(&self) -> &CircuitBreakerConfig {
        &self.config
    }

    /// Refreshes time-based state before an admission decision.
    ///
    /// When the circuit is open and the retry timeout has elapsed, it moves
    /// to half open and resets the probe counter. When the circuit is
    /// closed and the failure window has passed with no new failures, the
    /// failure counter resets to zero.
    async fn check_and_update_state(&self, state: &mut StateHolder) {
        if state.state == CircuitBreakerState::Open {
            if state.last_state_change.elapsed() >= self.config.retry_timeout {
                let old_state = state.state;
                state.state = CircuitBreakerState::HalfOpen;
                state.half_open_attempts = 0;
                state.last_state_change = Instant::now();

                self.metrics_sink.record_transition(
                    &self.config.name,
                    old_state.as_str(),
                    state.state.as_str(),
                );
                self.metrics_sink
                    .set_state(&self.config.name, state.state.as_gauge_value());

                self.persist_state_to_store(state).await;
            }
        } else if state.state == CircuitBreakerState::Closed {
            if let Some(last_failure) = state.last_failure_time {
                if last_failure.elapsed() > self.config.timeout_window && state.failure_count > 0
                {
                    state.failure_count = 0;
                }
            }
        }
    }

    /// Records a successful call.
    ///
    /// A success in the half open state closes the circuit. A success in
    /// the closed state clears any partial failure count. The transition
    /// guard ensures that a concurrent probe which already closed the
    /// circuit does not emit a duplicate transition event.
    async fn on_success(&self, previous_state: CircuitBreakerState) {
        let mut state = self.state.lock().await;

        if previous_state == CircuitBreakerState::HalfOpen {
            if state.state != CircuitBreakerState::HalfOpen {
                // Another probe already closed the circuit while this call
                // was running. Nothing to do.
                return;
            }

            let old_state = state.state;
            state.state = CircuitBreakerState::Closed;
            state.failure_count = 0;
            state.half_open_attempts = 0;
            state.last_state_change = Instant::now();

            self.metrics_sink.record_transition(
                &self.config.name,
                old_state.as_str(),
                state.state.as_str(),
            );
            self.metrics_sink
                .set_state(&self.config.name, state.state.as_gauge_value());

            self.persist_state_to_store(&state).await;
        } else if state.failure_count > 0 {
            state.failure_count = 0;
        }
    }

    /// Records a failed call.
    ///
    /// A failure in the closed state increments the counter and opens the
    /// circuit once the threshold is reached. A failure in the half open
    /// state reopens the circuit immediately. The transition guards ensure
    /// that concurrent failures cannot emit duplicate transitions or
    /// increment the counter after the circuit has already moved on.
    async fn on_failure(&self, previous_state: CircuitBreakerState) {
        let mut state = self.state.lock().await;
        let now = Instant::now();

        if previous_state == CircuitBreakerState::Closed {
            // A concurrent failure may have already opened the circuit.
            // Only track the failure while we are still closed.
            if state.state != CircuitBreakerState::Closed {
                return;
            }

            state.failure_count += 1;
            state.last_failure_time = Some(now);

            if state.failure_count >= self.config.failure_threshold {
                let old_state = state.state;
                state.state = CircuitBreakerState::Open;
                state.last_state_change = now;

                self.metrics_sink.record_transition(
                    &self.config.name,
                    old_state.as_str(),
                    state.state.as_str(),
                );
                self.metrics_sink
                    .set_state(&self.config.name, state.state.as_gauge_value());

                self.persist_state_to_store(&state).await;
            }
        } else if previous_state == CircuitBreakerState::HalfOpen {
            // A concurrent probe may have already reopened the circuit.
            if state.state != CircuitBreakerState::HalfOpen {
                return;
            }

            let old_state = state.state;
            state.state = CircuitBreakerState::Open;
            state.last_state_change = now;
            state.half_open_attempts = 0;

            self.metrics_sink.record_transition(
                &self.config.name,
                old_state.as_str(),
                state.state.as_str(),
            );
            self.metrics_sink
                .set_state(&self.config.name, state.state.as_gauge_value());

            self.persist_state_to_store(&state).await;
        }
    }

    /// Restores the persisted state from the store if one is configured.
    ///
    /// Read or decode failures are ignored so that a corrupt entry cannot
    /// prevent the breaker from being constructed. The breaker simply
    /// starts in the closed state, which is the safe default.
    async fn sync_from_store(&self) -> Result<(), CircuitBreakerError> {
        let store = match &self.state_store {
            Some(s) => s,
            None => return Ok(()),
        };

        if let Ok(Some(json)) = store.get_state(&self.config.name).await {
            if let Ok(persisted) = serde_json::from_str::<PersistedState>(&json) {
                let mut state = self.state.lock().await;
                state.state = persisted.state;
                state.failure_count = persisted.failure_count;
            }
        }
        Ok(())
    }

    /// Writes the current state to the store if one is configured.
    ///
    /// The time to live is the retry timeout plus ten seconds, which
    /// guarantees the entry stays valid for at least one full open cycle.
    /// Write failures are ignored because the in-memory state is
    /// authoritative; the store is only a coordination aid for multiple
    /// instances.
    async fn persist_state_to_store(&self, state: &StateHolder) {
        let store = match &self.state_store {
            Some(s) => s,
            None => return,
        };

        let persisted = PersistedState {
            state: state.state,
            failure_count: state.failure_count,
            timestamp_seconds: state.last_state_change.elapsed().as_secs(),
        };

        if let Ok(json) = serde_json::to_string(&persisted) {
            let _ = store
                .set_state(
                    &self.config.name,
                    &json,
                    self.config.retry_timeout.as_secs() + 10,
                )
                .await;
        }
    }
}

/// Serializable snapshot of the circuit state persisted to the store.
///
/// The timestamp field records how many seconds have passed since the last
/// state change at the moment of persistence. It is informational only and
/// is not consulted when the state is restored, because the in-memory
/// `Instant` values cannot be reconstructed across processes.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct PersistedState {
    state: CircuitBreakerState,
    failure_count: u32,
    timestamp_seconds: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Mutex as StdMutex;

    fn test_config(name: &str) -> CircuitBreakerConfig {
        CircuitBreakerConfig {
            name: name.to_string(),
            failure_threshold: 3,
            timeout_window: Duration::from_millis(50),
            retry_timeout: Duration::from_millis(80),
            half_open_max_attempts: 1,
        }
    }

    /// Metrics sink that records every transition and gauge update.
    #[derive(Debug, Default)]
    struct CountingSink {
        transitions: StdMutex<Vec<(String, String, String)>>,
        gauges: StdMutex<Vec<(String, f64)>>,
    }

    impl CountingSink {
        fn transition_count(&self) -> usize {
            self.transitions.lock().unwrap().len()
        }

        fn transitions(&self) -> Vec<(String, String, String)> {
            self.transitions.lock().unwrap().clone()
        }
    }

    impl CircuitBreakerMetricsSink for CountingSink {
        fn record_transition(&self, circuit: &str, from: &str, to: &str) {
            self.transitions
                .lock()
                .unwrap()
                .push((circuit.to_string(), from.to_string(), to.to_string()));
        }

        fn set_state(&self, circuit: &str, value: f64) {
            self.gauges
                .lock()
                .unwrap()
                .push((circuit.to_string(), value));
        }
    }

    /// Store backed by an in-memory map for tests.
    #[derive(Debug, Default)]
    struct MockStore {
        data: StdMutex<HashMap<String, String>>,
        writes: AtomicU32,
    }

    #[async_trait::async_trait]
    impl CircuitStateStore for MockStore {
        async fn get_state(&self, name: &str) -> Result<Option<String>, CircuitBreakerError> {
            Ok(self.data.lock().unwrap().get(name).cloned())
        }

        async fn set_state(
            &self,
            name: &str,
            state: &str,
            _ttl_secs: u64,
        ) -> Result<(), CircuitBreakerError> {
            self.writes.fetch_add(1, Ordering::SeqCst);
            self.data
                .lock()
                .unwrap()
                .insert(name.to_string(), state.to_string());
            Ok(())
        }
    }

    fn ok_op() -> impl Future<Output = Result<u32, io::Error>> {
        async { Ok(42) }
    }

    fn err_op() -> impl Future<Output = Result<u32, io::Error>> {
        async { Err(io::Error::new(io::ErrorKind::Other, "boom")) }
    }

    #[test]
    fn state_default_is_closed() {
        assert_eq!(CircuitBreakerState::default(), CircuitBreakerState::Closed);
    }

    #[test]
    fn state_as_str_labels_every_variant() {
        assert_eq!(CircuitBreakerState::Closed.as_str(), "closed");
        assert_eq!(CircuitBreakerState::Open.as_str(), "open");
        assert_eq!(CircuitBreakerState::HalfOpen.as_str(), "half_open");
    }

    #[test]
    fn state_display_matches_as_str() {
        for state in [
            CircuitBreakerState::Closed,
            CircuitBreakerState::Open,
            CircuitBreakerState::HalfOpen,
        ] {
            assert_eq!(state.to_string(), state.as_str());
        }
    }

    #[test]
    fn state_gauge_values_are_ordered_from_closed_to_open() {
        assert_eq!(CircuitBreakerState::Closed.as_gauge_value(), 0.0);
        assert_eq!(CircuitBreakerState::HalfOpen.as_gauge_value(), 0.5);
        assert_eq!(CircuitBreakerState::Open.as_gauge_value(), 1.0);
    }

    #[test]
    fn state_serde_roundtrip_preserves_every_variant() {
        for state in [
            CircuitBreakerState::Closed,
            CircuitBreakerState::Open,
            CircuitBreakerState::HalfOpen,
        ] {
            let encoded = serde_json::to_string(&state).unwrap();
            let decoded: CircuitBreakerState = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, state);
        }
    }

    #[tokio::test]
    async fn new_breaker_starts_closed() {
        let breaker = CircuitBreaker::new(test_config("test"), None).await.unwrap();
        assert_eq!(breaker.state().await, CircuitBreakerState::Closed);
        assert_eq!(breaker.config().name, "test");
    }

    #[tokio::test]
    async fn closed_breaker_runs_the_operation_and_returns_its_value() {
        let breaker = CircuitBreaker::new(test_config("test"), None).await.unwrap();
        let value = breaker.call(ok_op).await.unwrap();
        assert_eq!(value, 42);
        assert_eq!(breaker.state().await, CircuitBreakerState::Closed);
    }

    #[tokio::test]
    async fn closed_breaker_propagates_operation_errors() {
        let breaker = CircuitBreaker::new(test_config("test"), None).await.unwrap();
        let err = breaker.call(err_op).await.unwrap_err();
        match err {
            CircuitBreakerError::ExecutionFailed(inner) => {
                assert!(inner.to_string().contains("boom"));
            }
            other => panic!("unexpected error: {other:?}"),
        }
    }

    // Opening the circuit

    #[tokio::test]
    async fn consecutive_failures_open_the_circuit_at_the_threshold() {
        let breaker = CircuitBreaker::new(test_config("test"), None).await.unwrap();

        for _ in 0..2 {
            let _ = breaker.call(err_op).await;
            assert_eq!(breaker.state().await, CircuitBreakerState::Closed);
        }

        let _ = breaker.call(err_op).await;
        assert_eq!(breaker.state().await, CircuitBreakerState::Open);
    }

    #[tokio::test]
    async fn open_breaker_rejects_calls_without_running_the_operation() {
        let counter = Arc::new(AtomicU32::new(0));
        let breaker = CircuitBreaker::new(test_config("test"), None).await.unwrap();

        for _ in 0..3 {
            let _ = breaker.call(err_op).await;
        }
        assert_eq!(breaker.state().await, CircuitBreakerState::Open);

        let counter_clone = Arc::clone(&counter);
        let result = breaker
            .call(move || {
                let counter = Arc::clone(&counter_clone);
                async move {
                    counter.fetch_add(1, Ordering::SeqCst);
                    Ok::<_, io::Error>(())
                }
            })
            .await;

        assert!(matches!(result, Err(CircuitBreakerError::Open { .. })));
        assert_eq!(
            counter.load(Ordering::SeqCst),
            0,
            "the operation must not run while the circuit is open"
        );
    }

    #[tokio::test]
    async fn success_below_threshold_resets_the_failure_counter() {
        let breaker = CircuitBreaker::new(test_config("test"), None).await.unwrap();
        let _ = breaker.call(err_op).await;
        let _ = breaker.call(err_op).await;
        let _ = breaker.call(ok_op).await;
        assert_eq!(breaker.state().await, CircuitBreakerState::Closed);
        // Two more failures should not open the circuit because the counter
        // was reset by the success.
        let _ = breaker.call(err_op).await;
        let _ = breaker.call(err_op).await;
        assert_eq!(breaker.state().await, CircuitBreakerState::Closed);
    }

    #[tokio::test]
    async fn retry_timeout_moves_the_circuit_to_half_open() {
        let breaker = CircuitBreaker::new(test_config("test"), None).await.unwrap();
        for _ in 0..3 {
            let _ = breaker.call(err_op).await;
        }
        assert_eq!(breaker.state().await, CircuitBreakerState::Open);

        tokio::time::sleep(Duration::from_millis(120)).await;
        // Trigger the transition via a call. The call itself will be admitted
        // in the half open state and the operation will succeed.
        let _ = breaker.call(ok_op).await;
        assert_eq!(breaker.state().await, CircuitBreakerState::Closed);
    }

    #[tokio::test]
    async fn successful_probe_in_half_open_closes_the_circuit() {
        let breaker = CircuitBreaker::new(test_config("test"), None).await.unwrap();
        for _ in 0..3 {
            let _ = breaker.call(err_op).await;
        }
        tokio::time::sleep(Duration::from_millis(120)).await;

        let value = breaker.call(ok_op).await.unwrap();
        assert_eq!(value, 42);
        assert_eq!(breaker.state().await, CircuitBreakerState::Closed);
    }

    #[tokio::test]
    async fn failed_probe_in_half_open_reopens_the_circuit() {
        let breaker = CircuitBreaker::new(test_config("test"), None).await.unwrap();
        for _ in 0..3 {
            let _ = breaker.call(err_op).await;
        }
        tokio::time::sleep(Duration::from_millis(120)).await;

        let _ = breaker.call(err_op).await;
        assert_eq!(breaker.state().await, CircuitBreakerState::Open);
    }

    #[tokio::test]
    async fn half_open_max_attempts_rejects_excess_probes() {
        let mut config = test_config("test");
        config.half_open_max_attempts = 1;
        let breaker = Arc::new(CircuitBreaker::new(config, None).await.unwrap());

        for _ in 0..3 {
            let _ = breaker.call(err_op).await;
        }
        tokio::time::sleep(Duration::from_millis(120)).await;

        // Two concurrent probes: the first one is admitted and the second
        // is rejected because the limit has already been reserved.
        let gate = Arc::new(tokio::sync::Barrier::new(2));
        let b1 = Arc::clone(&breaker);
        let g1 = Arc::clone(&gate);
        let task1 = tokio::spawn(async move {
            g1.wait().await;
            b1.call(|| async {
                tokio::time::sleep(Duration::from_millis(20)).await;
                Ok::<_, io::Error>(())
            })
            .await
        });
        let b2 = Arc::clone(&breaker);
        let g2 = Arc::clone(&gate);
        let task2 = tokio::spawn(async move {
            g2.wait().await;
            b2.call(|| async {
                tokio::time::sleep(Duration::from_millis(20)).await;
                Ok::<_, io::Error>(())
            })
            .await
        });

        let r1 = task1.await.unwrap();
        let r2 = task2.await.unwrap();
        let rejected = [r1, r2]
            .iter()
            .filter(|r| matches!(r, Err(CircuitBreakerError::HalfOpenMaxAttempts { .. })))
            .count();
        assert_eq!(rejected, 1, "exactly one probe must be rejected");
    }

    #[tokio::test]
    async fn metrics_sink_receives_a_closed_to_open_transition() {
        let sink = Arc::new(CountingSink::default());
        let breaker = CircuitBreaker::with_metrics(
            test_config("test"),
            None,
            Arc::clone(&sink) as Arc<dyn CircuitBreakerMetricsSink>,
        )
        .await
        .unwrap();

        for _ in 0..3 {
            let _ = breaker.call(err_op).await;
        }

        let transitions = sink.transitions();
        assert_eq!(transitions.len(), 1);
        assert_eq!(transitions[0].0, "test");
        assert_eq!(transitions[0].1, "closed");
        assert_eq!(transitions[0].2, "open");
    }

    #[tokio::test]
    async fn metrics_sink_receives_the_open_gauge_when_the_circuit_opens() {
        let sink = Arc::new(CountingSink::default());
        let breaker = CircuitBreaker::with_metrics(
            test_config("test"),
            None,
            Arc::clone(&sink) as Arc<dyn CircuitBreakerMetricsSink>,
        )
        .await
        .unwrap();

        for _ in 0..3 {
            let _ = breaker.call(err_op).await;
        }

        let gauges = sink.gauges.lock().unwrap();
        assert!(gauges.iter().any(|(_, value)| (*value - 1.0).abs() < f64::EPSILON));
    }

    #[tokio::test]
    async fn metrics_sink_receives_the_full_transition_sequence() {
        let sink = Arc::new(CountingSink::default());
        let breaker = CircuitBreaker::with_metrics(
            test_config("test"),
            None,
            Arc::clone(&sink) as Arc<dyn CircuitBreakerMetricsSink>,
        )
        .await
        .unwrap();

        for _ in 0..3 {
            let _ = breaker.call(err_op).await;
        }
        tokio::time::sleep(Duration::from_millis(120)).await;
        let _ = breaker.call(ok_op).await;

        let transitions = sink.transitions();
        assert_eq!(transitions.len(), 3, "transitions: {transitions:?}");
        assert_eq!(transitions[0], ("test".into(), "closed".into(), "open".into()));
        assert_eq!(transitions[1], ("test".into(), "open".into(), "half_open".into()));
        assert_eq!(transitions[2], ("test".into(), "half_open".into(), "closed".into()));
    }

    #[tokio::test]
    async fn concurrent_failures_emit_a_single_closed_to_open_transition() {
        let sink = Arc::new(CountingSink::default());
        let mut config = test_config("test");
        config.failure_threshold = 1;
        let breaker = Arc::new(
            CircuitBreaker::with_metrics(
                config,
                None,
                Arc::clone(&sink) as Arc<dyn CircuitBreakerMetricsSink>,
            )
            .await
            .unwrap(),
        );

        let mut handles = Vec::new();
        for _ in 0..10 {
            let breaker = Arc::clone(&breaker);
            handles.push(tokio::spawn(async move {
                let _ = breaker.call(err_op).await;
            }));
        }
        for handle in handles {
            handle.await.unwrap();
        }

        assert_eq!(
            sink.transition_count(),
            1,
            "the transition must be emitted exactly once even under concurrent failures"
        );
        assert_eq!(breaker.state().await, CircuitBreakerState::Open);
    }

    #[tokio::test]
    async fn concurrent_probes_emit_a_single_half_open_to_closed_transition() {
        let sink = Arc::new(CountingSink::default());
        let mut config = test_config("test");
        config.failure_threshold = 1;
        config.half_open_max_attempts = 10;
        let breaker = Arc::new(
            CircuitBreaker::with_metrics(
                config,
                None,
                Arc::clone(&sink) as Arc<dyn CircuitBreakerMetricsSink>,
            )
            .await
            .unwrap(),
        );

        let _ = breaker.call(err_op).await;
        tokio::time::sleep(Duration::from_millis(120)).await;

        let mut handles = Vec::new();
        for _ in 0..10 {
            let breaker = Arc::clone(&breaker);
            handles.push(tokio::spawn(async move {
                let _ = breaker.call(ok_op).await;
            }));
        }
        for handle in handles {
            handle.await.unwrap();
        }

        // One closed-to-open, then one open-to-half-open, then one
        // half-open-to-closed. Anything more is a duplicate.
        let transitions = sink.transitions();
        let half_open_to_closed = transitions
            .iter()
            .filter(|(_, from, to)| from == "half_open" && to == "closed")
            .count();
        assert_eq!(
            half_open_to_closed, 1,
            "the transition must be emitted exactly once even under concurrent probes"
        );
    }

    #[tokio::test]
    async fn state_store_receives_the_open_state_when_the_circuit_opens() {
        let store = Arc::new(MockStore::default());
        let breaker = CircuitBreaker::new(
            test_config("test"),
            Some(Arc::clone(&store) as Arc<dyn CircuitStateStore>),
        )
        .await
        .unwrap();

        for _ in 0..3 {
            let _ = breaker.call(err_op).await;
        }

        assert!(
            store.writes.load(Ordering::SeqCst) > 0,
            "the store must receive at least one write"
        );
        let stored = store.data.lock().unwrap().get("test").cloned();
        assert!(stored.is_some());
        assert!(stored.unwrap().contains("\"Open\""));
    }

    #[tokio::test]
    async fn breaker_restores_state_from_the_store() {
        let store = Arc::new(MockStore::default());
        // Pre-seed the store with an open state.
        let persisted = PersistedState {
            state: CircuitBreakerState::Open,
            failure_count: 5,
            timestamp_seconds: 0,
        };
        let json = serde_json::to_string(&persisted).unwrap();
        store
            .data
            .lock()
            .unwrap()
            .insert("test".to_string(), json);

        let breaker = CircuitBreaker::new(
            test_config("test"),
            Some(Arc::clone(&store) as Arc<dyn CircuitStateStore>),
        )
        .await
        .unwrap();

        assert_eq!(breaker.state().await, CircuitBreakerState::Open);
    }

    #[tokio::test]
    async fn breaker_starts_closed_when_the_store_contains_corrupt_data() {
        let store = Arc::new(MockStore::default());
        store
            .data
            .lock()
            .unwrap()
            .insert("test".to_string(), "not valid json".to_string());

        let breaker = CircuitBreaker::new(
            test_config("test"),
            Some(Arc::clone(&store) as Arc<dyn CircuitStateStore>),
        )
        .await
        .unwrap();

        assert_eq!(breaker.state().await, CircuitBreakerState::Closed);
    }

    #[tokio::test]
    async fn clones_share_the_same_underlying_state() {
        let breaker = CircuitBreaker::new(test_config("test"), None).await.unwrap();
        let cloned = breaker.clone();

        for _ in 0..3 {
            let _ = breaker.call(err_op).await;
        }

        assert_eq!(cloned.state().await, CircuitBreakerState::Open);
    }
}
