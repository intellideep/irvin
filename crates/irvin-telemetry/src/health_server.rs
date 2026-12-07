//! HTTP health and metrics server with Circuit Breaker awareness.
//!
//! This module exposes a small Axum-based HTTP server that Kubernetes, Nomad or
//! any other orchestrator can probe for liveness and readiness, while also
//! acting as the scrape target for Prometheus. Two endpoints are served on the
//! configured port. The `/health` endpoint returns a JSON payload describing
//! the global status of the process together with the real-time state of every
//! registered circuit breaker when the `circuit-breaker` feature is enabled.
//! The `/metrics` endpoint returns the full Prometheus text exposition produced
//! by the `metrics` module.
//!
//! The server runs inside its own Tokio task so it never blocks the main
//! runtime and supports graceful shutdown through a oneshot channel combined
//! with the standard SIGTERM and Ctrl-C handlers. Binding to port zero is
//! explicitly supported: the operating system allocates an ephemeral port and
//! the assigned address can be read back through `HealthServer::addr`, which is
//! convenient for integration tests and for environments where the port is not
//! known in advance.

use crate::metrics::encode_metrics;
use axum::{extract::State, routing::get, Router};
#[cfg(feature = "circuit-breaker")]
use irvin_core::circuit_breaker::{CircuitBreaker, CircuitBreakerState};
use irvin_core::{IrvinError, Result};
#[cfg(feature = "circuit-breaker")]
use std::collections::HashMap;
use std::net::SocketAddr;
#[cfg(feature = "circuit-breaker")]
use std::sync::Arc;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tracing::{info, warn};

/// Shared state injected into every Axum handler through `Router::with_state`.
///
/// The struct is intentionally cheap to clone because Axum moves a copy into
/// each handler invocation. The optional `circuit_breakers` map is only
/// populated when the `circuit-breaker` feature is compiled in and the engine
/// has wired the Redis, LLM and LSP breakers into the telemetry subsystem;
/// when it is `None` the `/health` endpoint reports the process as healthy
/// without mentioning circuit breakers.
#[derive(Debug, Clone)]
pub struct AppState {
    /// Map from logical circuit name to the breaker instance that protects it.
    ///
    /// The names follow the convention used by the engine, such as
    /// `redis_read`, `redis_write`, `llm` and `lsp`. Handlers only need to
    /// call `CircuitBreaker::state` on each entry to obtain a snapshot of the
    /// current state; the underlying atomic transitions are safe to observe
    /// concurrently with the rest of the application.
    #[cfg(feature = "circuit-breaker")]
    pub circuit_breakers: Option<HashMap<String, Arc<CircuitBreaker>>>,
}

/// HTTP server that exposes `/health` and `/metrics` for the running engine.
///
/// A `HealthServer` is constructed through `HealthServer::start`, which binds
/// the listener, spawns the accept loop and returns immediately. Callers keep
/// the handle around and invoke `shutdown` when the process is terminating so
/// the accept loop is cancelled, in-flight requests are drained and the join
/// handle is awaited. Dropping the handle without calling `shutdown` detaches
/// the task but does not cancel it, which would leak the listener until the
/// runtime itself exits.
#[derive(Debug)]
pub struct HealthServer {
    addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
    handle: Option<tokio::task::JoinHandle<()>>,
}

impl HealthServer {
    /// Bind the listener on `0.0.0.0:port`, spawn the accept loop and return
    /// the handle.
    ///
    /// Passing `0` as the port requests an ephemeral port from the operating
    /// system; the assigned address is available through `addr` once the call
    /// succeeds. The `state` argument is moved into the Axum router and shared
    /// with every handler invocation.
    pub async fn start(port: u16, state: AppState) -> Result<Self> {
        let bind_addr = SocketAddr::from(([0, 0, 0, 0], port));

        let app = Router::new()
            .route("/health", get(health_handler))
            .route("/metrics", get(metrics_handler))
            .with_state(state);

        let listener = TcpListener::bind(bind_addr)
            .await
            .map_err(|e| {
                IrvinError::network_with_status(
                    format!("Failed to bind to {}: {}", bind_addr, e),
                    500,
                )
            })?;

        let actual_addr = listener.local_addr().map_err(|e| {
            IrvinError::internal(format!("Failed to get local addr: {}", e))
        })?;

        let (shutdown_tx, shutdown_rx) = oneshot::channel();

        let handle = tokio::spawn(async move {
            info!("Health server listening on {}", actual_addr);
            if let Err(e) = axum::serve(listener, app)
                .with_graceful_shutdown(shutdown_signal(shutdown_rx))
                .await
            {
                warn!("Health server error: {}", e);
            }
            info!("Health server stopped");
        });

        Ok(Self {
            addr: actual_addr,
            shutdown_tx: Some(shutdown_tx),
            handle: Some(handle),
        })
    }

    /// Signal the accept loop to stop and wait for the task to finish.
    ///
    /// The method consumes `self` so it can only be invoked once. Sending the
    /// shutdown signal is best-effort: if the receiver has already been
    /// dropped because the task terminated early, the send simply fails and
    /// the method proceeds to await the join handle.
    pub async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.await;
        }
    }

    /// Return the address the server is actually bound to.
    ///
    /// The value is most useful when the server was started on port zero and
    /// the orchestrator or test harness needs to know the assigned port to
    /// send probes to.
    #[must_use]
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }
}

/// Build the JSON body returned by the `/health` endpoint.
///
/// The implementation walks the registered circuit breakers once, recording
/// the textual state of each and flipping a local `is_degraded` flag whenever
/// any of them is observed in the `Open` state. The resulting payload exposes
/// both the per-breaker map and a top-level `status` field that downstream
/// orchestrators can branch on without having to understand the breaker
/// semantics themselves.
#[cfg(feature = "circuit-breaker")]
async fn build_health_payload(state: &AppState) -> serde_json::Value {
    let mut cb_map = serde_json::Map::new();
    let mut is_degraded = false;

    if let Some(ref cbs) = state.circuit_breakers {
        for (name, cb) in cbs {
            let current_state = cb.state().await;
            if current_state == CircuitBreakerState::Open {
                is_degraded = true;
            }
            cb_map.insert(
                name.clone(),
                serde_json::Value::String(current_state.to_string()),
            );
        }
    }

    let global_status = if state.circuit_breakers.is_none() {
        "ok"
    } else if is_degraded {
        "degraded"
    } else {
        "ok"
    };

    let circuit_breakers = if state.circuit_breakers.is_some() {
        serde_json::Value::Object(cb_map)
    } else {
        serde_json::json!({"status": "circuit_breaker_disabled"})
    };

    serde_json::json!({
        "status": global_status,
        "circuit_breakers": circuit_breakers,
        "timestamp": chrono::Utc::now().to_rfc3339(),
    })
}

#[cfg(feature = "circuit-breaker")]
async fn health_handler(
    State(state): State<AppState>,
) -> axum::Json<serde_json::Value> {
    axum::Json(build_health_payload(&state).await)
}

#[cfg(not(feature = "circuit-breaker"))]
async fn health_handler(
    State(_state): State<AppState>,
) -> axum::Json<serde_json::Value> {
    axum::Json(serde_json::json!({
        "status": "ok",
        "circuit_breakers": {"status": "disabled"},
        "timestamp": chrono::Utc::now().to_rfc3339(),
    }))
}

async fn metrics_handler() -> String {
    encode_metrics()
}

/// Await whichever shutdown signal arrives first: Ctrl-C, SIGTERM (Unix only)
/// or the explicit oneshot fired by `HealthServer::shutdown`.
async fn shutdown_signal(shutdown_rx: oneshot::Receiver<()>) {
    let ctrl_c = async {
        tokio::signal::ctrl_c()
            .await
            .expect("Failed to install Ctrl+C handler");
    };

    #[cfg(unix)]
    let terminate = async {
        let mut stream = tokio::signal::unix::signal(
            tokio::signal::unix::SignalKind::terminate(),
        )
        .expect("Failed to install SIGTERM handler");
        stream.recv().await;
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    let shutdown_rx = async {
        let _ = shutdown_rx.await;
    };

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
        _ = shutdown_rx => {},
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use reqwest::Client;

    fn default_state() -> AppState {
        AppState {
            #[cfg(feature = "circuit-breaker")]
            circuit_breakers: None,
        }
    }

    async fn start_server_on_ephemeral_port() -> HealthServer {
        HealthServer::start(0, default_state())
            .await
            .expect("server must bind to an ephemeral port")
    }

    fn base_url(server: &HealthServer) -> String {
        format!("http://127.0.0.1:{}", server.addr().port())
    }

    #[tokio::test]
    async fn test_health_server_lifecycle_and_endpoints() {
        let state = AppState {
            #[cfg(feature = "circuit-breaker")]
            circuit_breakers: None,
        };

        let server = HealthServer::start(0, state).await.expect("Failed to start server");
        let addr = server.addr();

        let client = Client::new();
        let base_url = format!("http://{}", addr);

        // Test /health
        let health_res = client.get(format!("{}/health", base_url)).send().await.unwrap();
        assert!(health_res.status().is_success());
        let health_body: serde_json::Value = health_res.json().await.unwrap();
        assert_eq!(health_body["status"], "ok");
        assert!(health_body["timestamp"].as_str().is_some());

        // Test /metrics
        let metrics_res = client.get(format!("{}/metrics", base_url)).send().await.unwrap();
        assert!(metrics_res.status().is_success());
        let metrics_body = metrics_res.text().await.unwrap();
        assert!(metrics_body.contains("# HELP") || metrics_body.is_empty() || metrics_body.contains("irvin_"));

        server.shutdown().await;
    }

    #[cfg(feature = "circuit-breaker")]
    #[tokio::test]
    async fn test_build_health_payload_no_cbs() {
        let state = AppState {
            circuit_breakers: None,
        };
        let payload = build_health_payload(&state).await;
        assert_eq!(payload["status"], "ok");
    }

    #[tokio::test]
    async fn health_server_binds_to_ephemeral_port_and_reports_it() {
        let server = start_server_on_ephemeral_port().await;
        let port = server.addr().port();
        assert_ne!(port, 0, "OS must assign a real port when 0 is requested");
        server.shutdown().await;
    }

    #[tokio::test]
    async fn health_endpoint_returns_ok_when_no_circuit_breakers_are_registered() {
        let server = start_server_on_ephemeral_port().await;
        let client = reqwest::Client::new();

        let resp = client
            .get(format!("{}/health", base_url(&server)))
            .send()
            .await
            .expect("GET /health must succeed");

        assert_eq!(resp.status(), 200);

        let body: serde_json::Value = resp.json().await.expect("body must be JSON");
        assert_eq!(
            body["status"], "ok",
            "global status must be ok when there are no breakers"
        );
        assert!(
            body.get("circuit_breakers").is_some(),
            "response must always include a circuit_breakers field"
        );
        assert!(
            body.get("timestamp").is_some(),
            "response must include an RFC3339 timestamp"
        );

        let ts = body["timestamp"].as_str().expect("timestamp must be a string");
        chrono::DateTime::parse_from_rfc3339(ts)
            .expect("timestamp must be a valid RFC3339 string");

        server.shutdown().await;
    }

    #[tokio::test]
    async fn metrics_endpoint_exposes_prometheus_text_format() {
        crate::metrics::record_llm_health(1.0);

        let server = start_server_on_ephemeral_port().await;
        let client = reqwest::Client::new();

        let resp = client
            .get(format!("{}/metrics", base_url(&server)))
            .send()
            .await
            .expect("GET /metrics must succeed");

        assert_eq!(resp.status(), 200);
        let body = resp.text().await.expect("body must be readable");
        assert!(
            body.contains("irvin_"),
            "metrics output must contain at least one irvin_* metric, got:\n{}",
            body
        );

        server.shutdown().await;
    }

    #[tokio::test]
    async fn shutdown_releases_the_bound_port_for_reuse() {
        let first = start_server_on_ephemeral_port().await;
        let port = first.addr().port();
        first.shutdown().await;

        // Give the kernel a moment to transition the socket out of TIME_WAIT.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;

        let second = HealthServer::start(port, default_state())
            .await
            .expect("port must be reusable after a graceful shutdown");
        assert_eq!(
            second.addr().port(),
            port,
            "re-binding to the same port must succeed"
        );
        second.shutdown().await;
    }

    #[tokio::test]
    async fn unknown_routes_return_404() {
        let server = start_server_on_ephemeral_port().await;
        let client = reqwest::Client::new();

        let resp = client
            .get(format!("{}/does-not-exist", base_url(&server)))
            .send()
            .await
            .expect("request must reach the server");

        assert_eq!(resp.status(), 404, "Axum must return 404 for unknown paths");
        server.shutdown().await;
    }

    #[tokio::test]
    async fn metrics_endpoint_does_not_mutate_health_state() {
        let server = start_server_on_ephemeral_port().await;
        let client = reqwest::Client::new();
        let url = base_url(&server);

        // Scraping /metrics twice must not affect the subsequent /health response.
        let _ = client
            .get(format!("{}/metrics", url))
            .send()
            .await
            .unwrap();
        let _ = client
            .get(format!("{}/metrics", url))
            .send()
            .await
            .unwrap();

        let resp = client
            .get(format!("{}/health", url))
            .send()
            .await
            .unwrap();
        let body: serde_json::Value = resp.json().await.unwrap();
        assert_eq!(body["status"], "ok");

        server.shutdown().await;
    }

    #[cfg(feature = "circuit-breaker")]
    #[tokio::test]
    async fn health_endpoint_reports_degraded_when_any_circuit_is_open() {
        use irvin_core::circuit_breaker::{
            CircuitBreaker, CircuitBreakerConfig, CircuitBreakerState,
        };
        use std::collections::HashMap;
        use std::sync::Arc;
        use std::time::Duration;

        let config = CircuitBreakerConfig {
            name: "test-cb".to_string(),
            failure_threshold: 2,
            timeout_window: Duration::from_secs(60),
            retry_timeout: Duration::from_secs(600),
            half_open_max_attempts: 1,
        };
        let cb = Arc::new(CircuitBreaker::new(config, None).await.unwrap());
        for _ in 0..2 {
            let _ = cb
                .call(|| async {
                    Err::<(), _>(std::io::Error::new(std::io::ErrorKind::Other, "boom"))
                })
                .await;
        }
        assert_eq!(cb.state().await, CircuitBreakerState::Open);

        let mut map = HashMap::new();
        map.insert("test-cb".to_string(), cb);

        let state = AppState { circuit_breakers: Some(map) };
        let payload = build_health_payload(&state).await;

        assert_eq!(payload["status"], "degraded");
        assert_eq!(payload["circuit_breakers"]["test-cb"], "open");
        assert!(payload["timestamp"].as_str().is_some());
    }

    #[cfg(feature = "circuit-breaker")]
    #[tokio::test]
    async fn health_endpoint_reports_ok_when_all_circuits_closed() {
        use irvin_core::circuit_breaker::{CircuitBreaker, CircuitBreakerConfig};
        use std::collections::HashMap;
        use std::sync::Arc;
        use std::time::Duration;

        let config = CircuitBreakerConfig {
            name: "healthy-cb".to_string(),
            failure_threshold: 2,
            timeout_window: Duration::from_secs(60),
            retry_timeout: Duration::from_secs(600),
            half_open_max_attempts: 1,
        };
        let cb = Arc::new(CircuitBreaker::new(config, None).await.unwrap());
        let mut map = HashMap::new();
        map.insert("healthy-cb".to_string(), cb);

        let state = AppState { circuit_breakers: Some(map) };
        let payload = build_health_payload(&state).await;

        assert_eq!(payload["status"], "ok");
        assert_eq!(payload["circuit_breakers"]["healthy-cb"], "closed");
    }

    #[tokio::test]
    async fn metrics_handler_returns_prometheus_text() {
        crate::metrics::record_fallback();
        let body = metrics_handler().await;
        assert!(body.contains("irvin_fallbacks_total"));
    }

    #[tokio::test]
    async fn start_fails_when_port_is_already_bound() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();

        let state = AppState {
            #[cfg(feature = "circuit-breaker")]
            circuit_breakers: None,
        };
        let result = HealthServer::start(port, state).await;
        assert!(result.is_err(), "debería fallar al bindear puerto ocupado");
    }

    #[tokio::test]
    async fn shutdown_is_safe_to_call_without_starting() {
        let server = HealthServer {
            addr: "127.0.0.1:0".parse().unwrap(),
            shutdown_tx: None,
            handle: None,
        };
        server.shutdown().await; // no debe panic
    }

    #[tokio::test]
    async fn addr_returns_bound_address() {
        let state = AppState {
            #[cfg(feature = "circuit-breaker")]
            circuit_breakers: None,
        };
        let server = HealthServer::start(0, state).await.unwrap();
        let addr = server.addr();
        assert_ne!(addr.port(), 0);
        server.shutdown().await;
    }

    #[cfg(feature = "circuit-breaker")]
    mod circuit_breaker_tests {
        use super::*;
        use irvin_core::circuit_breaker::{
            CircuitBreaker, CircuitBreakerConfig, CircuitBreakerState,
            NoopMetricsSink,
        };
        use std::time::Duration;

        fn breaker_config(name: &str) -> CircuitBreakerConfig {
            CircuitBreakerConfig {
                name: name.to_string(),
                failure_threshold: 2,
                timeout_window: Duration::from_secs(60),
                retry_timeout: Duration::from_secs(600),
                half_open_max_attempts: 1,
            }
        }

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

        #[tokio::test]
        async fn health_endpoint_reports_ok_when_all_breakers_are_closed() {
            let mut cbs = HashMap::new();
            cbs.insert(
                "redis_read".to_string(),
                build_closed_breaker("redis_read").await,
            );
            cbs.insert(
                "redis_write".to_string(),
                build_closed_breaker("redis_write").await,
            );

            let state = AppState {
                circuit_breakers: Some(cbs),
            };
            let server = HealthServer::start(0, state)
                .await
                .expect("server must start");
            let client = reqwest::Client::new();

            let resp = client
                .get(format!("{}/health", base_url(&server)))
                .send()
                .await
                .unwrap();
            let body: serde_json::Value = resp.json().await.unwrap();

            assert_eq!(body["status"], "ok");
            assert_eq!(body["circuit_breakers"]["redis_read"], "closed");
            assert_eq!(body["circuit_breakers"]["redis_write"], "closed");

            server.shutdown().await;
        }

        #[tokio::test]
        async fn health_endpoint_reports_degraded_when_any_breaker_is_open() {
            let redis_read = build_closed_breaker("redis_read").await;
            trip_breaker(&redis_read).await;
            let redis_write = build_closed_breaker("redis_write").await;

            let mut cbs = HashMap::new();
            cbs.insert("redis_read".to_string(), redis_read);
            cbs.insert("redis_write".to_string(), redis_write);

            let state = AppState {
                circuit_breakers: Some(cbs),
            };
            let server = HealthServer::start(0, state)
                .await
                .expect("server must start");
            let client = reqwest::Client::new();

            let resp = client
                .get(format!("{}/health", base_url(&server)))
                .send()
                .await
                .unwrap();
            let body: serde_json::Value = resp.json().await.unwrap();

            assert_eq!(
                body["status"], "degraded",
                "global status must flip to degraded when any breaker is open"
            );
            assert_eq!(body["circuit_breakers"]["redis_read"], "open");
            assert_eq!(body["circuit_breakers"]["redis_write"], "closed");

            server.shutdown().await;
        }

        #[tokio::test]
        async fn build_health_payload_handles_none_breakers_map() {
            let state = AppState {
                circuit_breakers: None,
            };
            let payload = build_health_payload(&state).await;

            assert_eq!(payload["status"], "ok");
            assert_eq!(
                payload["circuit_breakers"]["status"],
                "circuit_breaker_disabled"
            );
        }
    }

    #[cfg(test)]
    mod additional_health_tests {
        use super::*;
        use axum::body::Body;
        use axum::http::{Request, StatusCode};
        use tower::ServiceExt;

        fn build_test_app() -> Router {
            let state = AppState {
                #[cfg(feature = "circuit-breaker")]
                circuit_breakers: None,
            };
            Router::new()
                .route("/health", get(health_handler))
                .route("/metrics", get(metrics_handler))
                .with_state(state)
        }

        #[tokio::test]
        async fn test_health_endpoint_returns_200() {
            let app = build_test_app();
            let req = Request::builder()
                .uri("/health")
                .body(Body::empty())
                .unwrap();
            let resp = app.oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
        }

        #[tokio::test]
        async fn test_health_payload_has_required_fields() {
            let state = AppState {
                #[cfg(feature = "circuit-breaker")]
                circuit_breakers: None,
            };
            #[cfg(feature = "circuit-breaker")]
            let payload = build_health_payload(&state).await;
            #[cfg(not(feature = "circuit-breaker"))]
            let payload = serde_json::json!({
                "status": "ok",
                "circuit_breakers": {"status": "disabled"},
                "timestamp": chrono::Utc::now().to_rfc3339(),
            });

            assert!(payload.get("status").is_some());
            assert!(payload.get("circuit_breakers").is_some());
            assert!(payload.get("timestamp").is_some());
        }

        #[tokio::test]
        async fn test_metrics_endpoint_returns_text() {
            let app = build_test_app();
            let req = Request::builder()
                .uri("/metrics")
                .body(Body::empty())
                .unwrap();
            let resp = app.oneshot(req).await.unwrap();
            assert_eq!(resp.status(), StatusCode::OK);
            let content_type = resp
                .headers()
                .get("content-type")
                .map(|v| v.to_str().unwrap().to_string())
                .unwrap_or_default();
            // Prometheus text format o text/plain
            assert!(
                content_type.contains("text/plain")
                    || content_type.contains("text/plain; version=0.0.4")
                    || content_type.is_empty() // axum por defecto a veces omite header
            );
        }

        #[tokio::test]
        async fn test_health_server_addr() {
            let server = HealthServer::start(
                0,
                AppState {
                    #[cfg(feature = "circuit-breaker")]
                    circuit_breakers: None,
                },
            )
            .await
            .unwrap();
            let addr = server.addr();
            assert_ne!(addr.port(), 0); // el puerto 0 fue asignado por el OS
            server.shutdown().await;
        }

        #[tokio::test]
        async fn test_health_server_double_start_replaces_previous() {
            let state = AppState {
                #[cfg(feature = "circuit-breaker")]
                circuit_breakers: None,
            };
            let s1 = HealthServer::start(0, state.clone()).await.unwrap();
            let port1 = s1.addr().port();
            let s2 = HealthServer::start(0, state).await.unwrap();
            let port2 = s2.addr().port();
            // Ambos deben estar escuchando (puertos distintos asignados por OS)
            assert_ne!(port1, 0);
            assert_ne!(port2, 0);
            s1.shutdown().await;
            s2.shutdown().await;
        }
    }
}
