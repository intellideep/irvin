//! Enterprise observability and telemetry for the Irvin SDK.
//!
//! This crate centralises the three observability concerns that the rest of the
//! engine delegates to a single subsystem: an HTTP server that exposes health
//! and metrics endpoints, a Prometheus registry that every subsystem writes to
//! through lock-free recording functions, and an OpenTelemetry tracing stack
//! that can optionally export spans to a remote collector. The three pieces
//! are intentionally decoupled at the module level so that a deployment that
//! only needs local JSON logs can disable the OTLP feature entirely and still
//! get the health server and the Prometheus metrics for free.
//!
//! The `health_server` module owns the Axum-based HTTP listener that
//! Kubernetes, Nomad or any other orchestrator probes for liveness and
//! readiness. When the `circuit-breaker` feature is enabled, the `/health`
//! endpoint reports the real-time state of every registered circuit breaker
//! and flips its top-level status to `degraded` as soon as any of them opens,
//! which lets operators route traffic away from a partially-failing engine
//! without waiting for a synthetic health check to fail. The `/metrics`
//! endpoint serves the full Prometheus text exposition produced by the
//! `metrics` module.
//!
//! The `metrics` module is the single owner of every Prometheus counter,
//! histogram and gauge emitted by the engine. Recording functions are
//! lock-free, do not allocate on the hot path and are safe to call from any
//! thread or Tokio task. The module also exposes the `PrometheusStorageMetrics`
//! and, when the `circuit-breaker` feature is enabled, the
//! `PrometheusCircuitBreakerMetrics` adapters that bridge the
//! dependency-inverted traits defined in `irvin_core` to the concrete
//! Prometheus metrics, so the storage and circuit-breaker crates never take a
//! direct dependency on Prometheus.
//!
//! The `tracing` module installs the global tracing subscriber. It always
//! configures a JSON-formatted local subscriber filtered by `RUST_LOG` and,
//! when the `otlp` feature is enabled and a valid endpoint is provided,
//! layers an OpenTelemetry exporter on top. The design follows graceful
//! degradation: if the collector is unreachable or the exporter fails to
//! build, the module silently falls back to local JSON logging without
//! propagating an error, because observability must never prevent the engine
//! from starting. The `TelemetryManager` in the `manager` module wires all
//! three pieces together into a single entry point that the SDK constructs
//! once per process and tears down during shutdown.

pub mod health_server;
pub mod manager;
pub mod metrics;
pub mod tracing;

#[cfg(feature = "otlp")]
pub mod otlp_exporter;

pub use health_server::HealthServer;
pub use manager::TelemetryManager;

pub use metrics::{
    encode_metrics, record_cache_hit, record_cache_write, record_compression, record_fallback,
    record_web_search, PrometheusStorageMetrics,
};

pub use tracing::{init_tracing, shutdown_tracing};

#[cfg(feature = "otlp")]
pub use otlp_exporter::{OtlpConfig, OtlpExporter, OtlpProtocol};

/// Version of the crate, taken from `Cargo.toml` at compile time.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_not_empty() {
        assert!(
            !VERSION.is_empty(),
            "VERSION must be populated from CARGO_PKG_VERSION"
        );
        assert!(
            VERSION.contains('.'),
            "VERSION must look like a semver string, got: {}",
            VERSION
        );
    }

    #[test]
    fn encode_metrics_emits_prometheus_text_format() {
        metrics::record_compression(10.0, 100, 0.5, 0.9, "lib_test_variant", 5);
        let output = encode_metrics();

        assert!(
            output.contains("# HELP"),
            "output must contain Prometheus HELP headers"
        );
        assert!(
            output.contains("# TYPE"),
            "output must contain Prometheus TYPE headers"
        );
        assert!(
            output.contains("irvin_"),
            "output must contain at least one irvin_* metric"
        );
    }

    #[test]
    fn record_compression_populates_all_six_metrics() {
        metrics::record_compression(
            15.5,
            1500,
            0.65,
            0.92,
            "lib_test_control",
            12,
        );

        let output = encode_metrics();
        assert!(output.contains("irvin_compression_requests_total"));
        assert!(output.contains("irvin_compression_latency_ms"));
        assert!(output.contains("irvin_tokens_saved_total"));
        assert!(output.contains("irvin_compression_ratio"));
        assert!(output.contains("irvin_integrity_score"));
        assert!(output.contains("irvin_graph_nodes_injected"));
        assert!(output.contains("lib_test_control"));
    }

    #[test]
    fn record_fallback_uses_default_reason_label() {
        metrics::record_fallback();
        let output = encode_metrics();
        assert!(output.contains("irvin_fallbacks_total"));
        assert!(output.contains("low_integrity"));
    }

    #[test]
    fn record_fallback_with_reason_stores_custom_label() {
        metrics::record_fallback_with_reason("timeout");
        let output = encode_metrics();
        assert!(
            output.contains("timeout"),
            "custom reason label must survive into the exposition output"
        );
    }

    #[test]
    fn record_web_search_tracks_calls_and_cost_separately() {
        metrics::record_web_search("lib_test_provider", 3, 0.015);
        let output = encode_metrics();
        assert!(output.contains("irvin_web_search_calls_total"));
        assert!(output.contains("irvin_web_search_cost_total"));
        assert!(output.contains("lib_test_provider"));
    }

    #[test]
    fn cache_metrics_are_independent() {
        metrics::record_cache_hit("lib_test_cache", 500);
        metrics::record_cache_write("lib_test_cache", 1200);

        let output = encode_metrics();
        assert!(output.contains("irvin_cache_hit_tokens_total"));
        assert!(output.contains("irvin_cache_write_tokens_total"));
        assert!(output.contains("lib_test_cache"));
    }

    #[test]
    fn prometheus_storage_metrics_default_matches_new() {
        let a = PrometheusStorageMetrics::new();
        let b = PrometheusStorageMetrics::default();
        assert_eq!(
            std::mem::size_of_val(&a),
            std::mem::size_of_val(&b),
            "PrometheusStorageMetrics must be a zero-sized type"
        );
    }

    #[test]
    fn prometheus_storage_metrics_delegates_to_statics() {
        use irvin_core::traits::StorageMetricsSink;
        let adapter = PrometheusStorageMetrics::new();

        adapter.set_reader_active(5);
        adapter.set_writer_queue_depth(12);
        adapter.observe_batch_size(25);
        adapter.increment_dropped_events();

        let output = encode_metrics();
        assert!(output.contains("irvin_sqlite_reader_active"));
        assert!(output.contains("irvin_sqlite_writer_queue_depth"));
        assert!(output.contains("irvin_stats_batch_size"));
        assert!(output.contains("irvin_stats_dropped_events"));
    }

    #[test]
    fn init_and_shutdown_tracing_are_safe_to_call() {
        // init_tracing with no OTLP endpoint must succeed and install the
        // JSON subscriber. Calling it twice is a no-op because
        // set_global_default only succeeds on the first call per process.
        let first = init_tracing("lib-test-service", None);
        assert!(
            first.is_ok(),
            "init_tracing must succeed even when called with no endpoint"
        );

        let second = init_tracing("lib-test-service-2", None);
        assert!(
            second.is_ok(),
            "init_tracing must be safe to call multiple times"
        );

        // shutdown_tracing must be idempotent and safe even when no OTLP
        // exporter was ever initialised.
        shutdown_tracing();
        shutdown_tracing();
    }

    #[cfg(feature = "otlp")]
    mod otlp_tests {
        use super::*;

        #[test]
        fn otlp_config_default_uses_grpc_and_localhost() {
            let config = OtlpConfig::default();
            assert_eq!(config.endpoint, "http://localhost:4317");
            assert_eq!(config.protocol, OtlpProtocol::Grpc);
            assert_eq!(config.service_name, "irvin-sdk");
        }

        #[test]
        fn otlp_exporter_degrades_gracefully_on_invalid_endpoint() {
            let config = OtlpConfig {
                endpoint: "not-a-valid-url".to_string(),
                protocol: OtlpProtocol::Grpc,
                service_name: "lib-test".to_string(),
                ..Default::default()
            };
            let mut exporter = OtlpExporter::new(config);
            let result = exporter.init();
            assert!(
                result.is_ok(),
                "init must not propagate errors for unreachable collectors"
            );
            assert!(
                !result.unwrap(),
                "init must return false when the collector is unreachable"
            );
            assert!(
                exporter.provider().is_none(),
                "provider must remain None after failed init"
            );
        }
    }

    #[tokio::test]
    async fn telemetry_manager_lifecycle_completes_without_panic() {
        let manager = TelemetryManager::new(0, "lib-test-lifecycle", None);
        manager.start().await.expect("manager must start");
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        manager.stop().await;
    }
}
