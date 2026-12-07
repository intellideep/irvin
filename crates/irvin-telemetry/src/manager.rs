//! Centralised entry point that wires together the tracing subsystem, the
//! Prometheus-aware health server and the optional circuit-breaker registry.
//!
//! A `TelemetryManager` is typically constructed once per process and kept
//! alive for the whole lifetime of the engine. Calling `start` installs the
//! global tracing subscriber (honouring the OTLP endpoint when the feature is
//! compiled in) and binds the health server to the configured port. Calling
//! `stop` tears both components down in reverse order so that the final log
//! lines are still captured by the subscriber before it is shut down.
//!
//! The manager also owns the map of circuit breakers that the `/health`
//! endpoint reads on every probe. When the `circuit-breaker` feature is
//! disabled this map is compiled away entirely, so the binary stays minimal on
//! platforms that do not ship the resilient storage stack.

use crate::health_server::{AppState, HealthServer};
use crate::tracing::{init_tracing, shutdown_tracing};
#[cfg(feature = "circuit-breaker")]
use irvin_core::circuit_breaker::CircuitBreaker;
use irvin_core::Result;
#[cfg(feature = "circuit-breaker")]
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::RwLock;
use tracing::info;

/// Orchestrates tracing, the health server and the circuit-breaker registry
/// for a single process.
///
/// The manager is cheap to construct and safe to keep around as an
/// `Arc<TelemetryManager>` across the engine: every field is either a plain
/// value or wrapped in a lock, so clones are not meaningful and the struct
/// deliberately does not implement `Clone`.
#[derive(Debug)]
pub struct TelemetryManager {
    port: u16,
    service_name: String,
    otlp_endpoint: Option<String>,
    health_server: Arc<RwLock<Option<HealthServer>>>,
    /// Circuit breakers exposed through the `/health` endpoint.
    ///
    /// The field is only compiled when the `circuit-breaker` feature is
    /// enabled. A `parking_lot::RwLock` is intentionally used here instead of
    /// `tokio::sync::RwLock` because the critical section is just a `HashMap`
    /// clone and holding a Tokio lock across a synchronous builder call was
    /// forcing callers into `block_on`, which is unsafe from inside an
    /// already-running runtime.
    #[cfg(feature = "circuit-breaker")]
    circuit_breakers: Arc<parking_lot::RwLock<Option<HashMap<String, Arc<CircuitBreaker>>>>>,
}

impl TelemetryManager {
    /// Build a new manager that will bind the health server to `port` and
    /// advertise `service_name` to the tracing subscriber.
    ///
    /// Passing `None` for `otlp_endpoint` disables OTLP export; the manager
    /// still installs the local JSON subscriber. Passing `0` for `port` asks
    /// the operating system to allocate an ephemeral port, which is handy for
    /// integration tests.
    #[must_use]
    pub fn new(port: u16, service_name: &str, otlp_endpoint: Option<&str>) -> Self {
        Self {
            port,
            service_name: service_name.to_string(),
            otlp_endpoint: otlp_endpoint.map(String::from),
            health_server: Arc::new(RwLock::new(None)),
            #[cfg(feature = "circuit-breaker")]
            circuit_breakers: Arc::new(parking_lot::RwLock::new(None)),
        }
    }

    /// Attach a pre-built circuit-breaker map at construction time.
    ///
    /// The method consumes and returns `self` so it can be chained with
    /// `new`. The underlying lock is a synchronous `parking_lot::RwLock`,
    /// therefore no executor is required and the call is safe from any
    /// context, including the middle of an engine builder chain.
    #[cfg(feature = "circuit-breaker")]
    #[must_use]
    pub fn with_circuit_breakers(
        self,
        cbs: Option<HashMap<String, Arc<CircuitBreaker>>>,
    ) -> Self {
        *self.circuit_breakers.write() = cbs;
        self
    }

    /// Replace the circuit-breaker map after the manager has been built.
    ///
    /// This variant is async so that callers that already hold the value
    /// across an await point can keep their code linear. The function itself
    /// does not await anything internally: the `async` keyword only affects
    /// the call-site ergonomics.
    #[cfg(feature = "circuit-breaker")]
    pub async fn set_circuit_breakers(
        &self,
        cbs: Option<HashMap<String, Arc<CircuitBreaker>>>,
    ) {
        *self.circuit_breakers.write() = cbs;
    }

    /// Install the tracing subscriber, spawn the health server and remember
    /// it for later shutdown.
    ///
    /// If `start` is invoked while a previous server is still registered, the
    /// old one is gracefully shut down after the new one has been swapped in,
    /// so probes never see a window where no listener is bound. Tracing is
    /// initialised before the server so that any log line produced during
    /// `HealthServer::start` is already captured.
    pub async fn start(&self) -> Result<()> {
        init_tracing(&self.service_name, self.otlp_endpoint.as_deref())?;

        #[cfg(feature = "circuit-breaker")]
        let cbs = self.circuit_breakers.read().clone();

        let state = AppState {
            #[cfg(feature = "circuit-breaker")]
            circuit_breakers: cbs,
        };

        let server = HealthServer::start(self.port, state).await?;

        let old_server = {
            let mut guard = self.health_server.write().await;
            guard.replace(server)
        };

        if let Some(old) = old_server {
            old.shutdown().await;
        }

        info!("Telemetry manager started on port {}", self.port);
        Ok(())
    }

    /// Shut the health server down and uninstall the tracing subscriber.
    ///
    /// The call is idempotent: invoking `stop` twice, or invoking it without
    /// a prior `start`, is a safe no-op. This matches the expectations of the
    /// engine shutdown path, which may run during a panic unwind where the
    /// telemetry stack might never have been fully initialised.
    pub async fn stop(&self) {
        let server = {
            let mut guard = self.health_server.write().await;
            guard.take()
        };

        if let Some(server) = server {
            server.shutdown().await;
        }

        shutdown_tracing();
        info!("Telemetry manager stopped");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[cfg(feature = "circuit-breaker")]
    use irvin_core::circuit_breaker::{
        CircuitBreaker, CircuitBreakerConfig, CircuitBreakerState, NoopMetricsSink,
    };

    async fn bind_manager_on_ephemeral_port(
        service: &str,
    ) -> (TelemetryManager, u16) {
        let manager = TelemetryManager::new(0, service, None);
        manager.start().await.expect("manager must start");
        // Give the Axum accept loop a moment to bind the listener.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let port = {
            let guard = manager.health_server.read().await;
            guard
                .as_ref()
                .expect("server must be registered after start")
                .addr()
                .port()
        };
        (manager, port)
    }

    #[tokio::test]
    async fn telemetry_manager_starts_and_stops_cleanly() {
        let (manager, port) = bind_manager_on_ephemeral_port("test-lifecycle").await;
        assert_ne!(port, 0, "OS must assign a real port when 0 is requested");

        let client = reqwest::Client::new();
        let resp = client
            .get(format!("http://127.0.0.1:{}/health", port))
            .send()
            .await
            .expect("GET /health must succeed while the manager is up");
        assert_eq!(resp.status(), 200);

        manager.stop().await;
    }

    #[tokio::test]
    async fn stop_is_safe_without_a_previous_start() {
        let manager = TelemetryManager::new(0, "test-stop-noop", None);
        // No start: stop must still complete without panic or error.
        manager.stop().await;
    }

    #[tokio::test]
    async fn stop_is_idempotent_when_called_twice() {
        let (manager, _port) = bind_manager_on_ephemeral_port("test-double-stop").await;
        manager.stop().await;
        manager.stop().await;
    }

    #[tokio::test]
    async fn start_replaces_an_existing_server_without_orphan_tasks() {
        let manager = TelemetryManager::new(0, "test-double-start", None);

        manager.start().await.expect("first start must succeed");
        let first_port = {
            let guard = manager.health_server.read().await;
            guard.as_ref().unwrap().addr().port()
        };

        // A second start must shut the first server down and register the new one.
        manager.start().await.expect("second start must succeed");
        let second_port = {
            let guard = manager.health_server.read().await;
            guard.as_ref().unwrap().addr().port()
        };

        assert_ne!(
            first_port, second_port,
            "each start must allocate a fresh ephemeral port"
        );

        // The original port should be released: rebinding to it must succeed.
        tokio::time::sleep(Duration::from_millis(50)).await;
        let rebound = tokio::net::TcpListener::bind(("127.0.0.1", first_port))
            .await
            .expect("original port must be reusable after shutdown");
        drop(rebound);

        manager.stop().await;
    }

    #[cfg(feature = "circuit-breaker")]
    fn breaker_config(name: &str) -> CircuitBreakerConfig {
        CircuitBreakerConfig {
            name: name.to_string(),
            failure_threshold: 2,
            timeout_window: Duration::from_secs(60),
            retry_timeout: Duration::from_secs(600),
            half_open_max_attempts: 1,
        }
    }

    #[cfg(feature = "circuit-breaker")]
    async fn build_closed_breaker(name: &str) -> Arc<CircuitBreaker> {
        Arc::new(
            CircuitBreaker::with_metrics(
                breaker_config(name),
                None,
                Arc::new(NoopMetricsSink),
            )
            .await
            .expect("circuit breaker must build"),
        )
    }

    #[cfg(feature = "circuit-breaker")]
    async fn trip_breaker(cb: &Arc<CircuitBreaker>) {
        for _ in 0..2 {
            let _ = cb
                .call(|| async {
                    Err::<(), _>(std::io::Error::new(
                        std::io::ErrorKind::Other,
                        "boom",
                    ))
                })
                .await;
        }
        assert_eq!(cb.state().await, CircuitBreakerState::Open);
    }

    #[cfg(feature = "circuit-breaker")]
    #[tokio::test]
    async fn with_circuit_breakers_attaches_map_at_construction_time() {
        let mut cbs = HashMap::new();
        cbs.insert(
            "redis_read".to_string(),
            build_closed_breaker("redis_read").await,
        );

        let manager = TelemetryManager::new(0, "test-with-cb", None)
            .with_circuit_breakers(Some(cbs));

        let snapshot = {
            let guard = manager.circuit_breakers.read();
            guard.as_ref().map(|m| m.len())
        };
        assert_eq!(snapshot, Some(1), "circuit breakers must be attached");
    }

    #[cfg(feature = "circuit-breaker")]
    #[tokio::test]
    async fn set_circuit_breakers_replaces_the_map_after_construction() {
        let manager = TelemetryManager::new(0, "test-set-cb", None);

        let mut cbs = HashMap::new();
        cbs.insert(
            "llm".to_string(),
            build_closed_breaker("llm").await,
        );
        manager.set_circuit_breakers(Some(cbs)).await;

        let count = {
            let guard = manager.circuit_breakers.read();
            guard.as_ref().map(|m| m.len()).unwrap_or(0)
        };
        assert_eq!(count, 1, "set_circuit_breakers must register the map");

        manager.set_circuit_breakers(None).await;
        let empty = manager.circuit_breakers.read().is_none();
        assert!(empty, "passing None must clear the map");
    }

    #[cfg(feature = "circuit-breaker")]
    #[tokio::test]
    async fn health_endpoint_reflects_closed_breakers_as_ok() {
        let mut cbs = HashMap::new();
        cbs.insert(
            "redis_read".to_string(),
            build_closed_breaker("redis_read").await,
        );

        let manager = TelemetryManager::new(0, "test-health-ok", None)
            .with_circuit_breakers(Some(cbs));
        manager.start().await.unwrap();

        let port = {
            let guard = manager.health_server.read().await;
            guard.as_ref().unwrap().addr().port()
        };

        let client = reqwest::Client::new();
        let resp = client
            .get(format!("http://127.0.0.1:{}/health", port))
            .send()
            .await
            .unwrap();
        let body: serde_json::Value = resp.json().await.unwrap();

        assert_eq!(body["status"], "ok");
        assert_eq!(body["circuit_breakers"]["redis_read"], "closed");

        manager.stop().await;
    }

    #[cfg(feature = "circuit-breaker")]
    #[tokio::test]
    async fn health_endpoint_reports_degraded_when_any_breaker_is_open() {
        let broken = build_closed_breaker("redis_write").await;
        trip_breaker(&broken).await;

        let mut cbs = HashMap::new();
        cbs.insert("redis_write".to_string(), broken);

        let manager = TelemetryManager::new(0, "test-health-degraded", None)
            .with_circuit_breakers(Some(cbs));
        manager.start().await.unwrap();

        let port = {
            let guard = manager.health_server.read().await;
            guard.as_ref().unwrap().addr().port()
        };

        let client = reqwest::Client::new();
        let resp = client
            .get(format!("http://127.0.0.1:{}/health", port))
            .send()
            .await
            .unwrap();
        let body: serde_json::Value = resp.json().await.unwrap();

        assert_eq!(body["status"], "degraded");
        assert_eq!(body["circuit_breakers"]["redis_write"], "open");

        manager.stop().await;
    }

    #[tokio::test]
    async fn test_telemetry_manager_lifecycle() {
        let manager = TelemetryManager::new(0, "test-service", None);

        manager.start().await.expect("Failed to start manager");

        let guard = manager.health_server.read().await;
        assert!(guard.is_some());
        let addr = guard.as_ref().unwrap().addr();
        drop(guard);

        let client = reqwest::Client::new();
        let res = client.get(format!("http://{}/health", addr)).send().await.unwrap();
        assert!(res.status().is_success());

        manager.stop().await;

        let guard = manager.health_server.read().await;
        assert!(guard.is_none());
    }

    #[cfg(feature = "circuit-breaker")]
    #[tokio::test]
    async fn test_telemetry_manager_with_circuit_breakers() {
        let manager = TelemetryManager::new(0, "test-service-cb", None)
            .with_circuit_breakers(None);

        manager.set_circuit_breakers(None).await;
        manager.start().await.expect("Failed to start manager with CBs");
        manager.stop().await;
    }

    #[cfg(test)]
    mod additional_tests {
        use super::*;

        #[tokio::test]
        async fn start_with_invalid_otlp_endpoint_still_succeeds_gracefully() {
            let mgr = TelemetryManager::new(0, "test-svc", Some("not-a-valid-url"));
            let result = mgr.start().await;
            assert!(result.is_ok());
            mgr.stop().await;
        }

        #[tokio::test]
        async fn start_fails_when_port_is_already_bound() {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();

            let mgr = TelemetryManager::new(port, "test-svc", None);
            let result = mgr.start().await;
            assert!(result.is_err());
        }

        #[cfg(feature = "circuit-breaker")]
        #[tokio::test]
        async fn with_circuit_breakers_and_set_circuit_breakers_roundtrip() {
            use irvin_core::circuit_breaker::{CircuitBreaker, CircuitBreakerConfig};

            let config = CircuitBreakerConfig {
                name: "svc-a".to_string(),
                failure_threshold: 2,
                timeout_window: Duration::from_secs(60),
                retry_timeout: Duration::from_secs(600),
                half_open_max_attempts: 1,
            };
            let cb = Arc::new(CircuitBreaker::new(config, None).await.unwrap());
            let mut map = HashMap::new();
            map.insert("svc-a".to_string(), cb.clone());

            let mgr = TelemetryManager::new(0, "test", None)
                .with_circuit_breakers(Some(map));

            {
                let guard = mgr.circuit_breakers.read();
                assert!(guard.is_some());
                assert!(guard.as_ref().unwrap().contains_key("svc-a"));
            }

            mgr.set_circuit_breakers(None).await;
            {
                let guard = mgr.circuit_breakers.read();
                assert!(guard.is_none());
            }
        }

        #[tokio::test]
        async fn stop_without_start_is_safe() {
            let mgr = TelemetryManager::new(0, "test", None);
            mgr.stop().await; // no panic
        }

        #[tokio::test]
        async fn multiple_start_calls_replace_previous_server() {
            let mgr = TelemetryManager::new(0, "svc", None);
            mgr.start().await.unwrap();
            let addr1 = mgr.health_server.read().await.as_ref().unwrap().addr();

            mgr.start().await.unwrap();
            let addr2 = mgr.health_server.read().await.as_ref().unwrap().addr();

            assert_ne!(addr1.port(), addr2.port());
            mgr.stop().await;
        }
    }

    #[cfg(test)]
    mod additional_manager_tests {
        use super::*;
        use std::time::Duration;

        #[tokio::test]
        async fn test_telemetry_manager_new_defaults() {
            let mgr = TelemetryManager::new(9090, "my-svc", Some("http://localhost:4317"));
            assert!(mgr.health_server.read().await.is_none());
        }

        #[tokio::test]
        async fn test_telemetry_manager_new_without_otlp() {
            let mgr = TelemetryManager::new(9091, "my-svc", None);
            assert!(mgr.otlp_endpoint.is_none());
        }

        #[cfg(feature = "circuit-breaker")]
        #[tokio::test]
        async fn test_set_circuit_breakers_replaces_state() {
            use irvin_core::circuit_breaker::CircuitBreakerConfig;
            let mgr = TelemetryManager::new(0, "svc", None);

            assert!(mgr.circuit_breakers.read().is_none());

            let config = CircuitBreakerConfig {
                name: "svc-a".to_string(),
                failure_threshold: 5,
                timeout_window: Duration::from_secs(60),
                retry_timeout: Duration::from_secs(30),
                half_open_max_attempts: 2,
            };

            let cb = Arc::new(CircuitBreaker::new(config, None).await.unwrap());

            let mut map = HashMap::new();
            map.insert("svc-a".to_string(), cb);
            mgr.set_circuit_breakers(Some(map)).await;
            assert!(mgr.circuit_breakers.read().is_some());

            mgr.set_circuit_breakers(None).await;
            assert!(mgr.circuit_breakers.read().is_none());
        }

        #[cfg(feature = "circuit-breaker")]
        #[test]
        fn test_with_circuit_breakers_builder_pattern() {
            let mgr = TelemetryManager::new(0, "svc", None).with_circuit_breakers(None);
            assert!(mgr.circuit_breakers.read().is_none());
        }

        #[tokio::test]
        async fn test_stop_without_start_is_safe() {
            let mgr = TelemetryManager::new(0, "svc", None);
            mgr.stop().await;
        }
    }
}
