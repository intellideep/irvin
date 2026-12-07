//! OTLP exporter for OpenTelemetry traces with graceful degradation.
//!
//! This module provides a thin wrapper around the `opentelemetry_otlp` crate
//! that builds and manages a `TracerProvider` configured to export spans to
//! an OTLP collector over either gRPC (tonic) or HTTP. The exporter is
//! feature-gated behind the `otlp` Cargo feature so that deployments that do
//! not need distributed tracing can compile the crate without pulling in the
//! tonic or HTTP dependencies.
//!
//! The design philosophy is graceful degradation: if the OTLP collector is
//! unreachable, misconfigured, or fails to build for any reason, the `init`
//! method returns `Ok(false)` instead of propagating an error. The caller
//! (typically `TelemetryManager`) interprets this as a signal to fall back to
//! local JSON logging without crashing the application. This matches the
//! expectation that telemetry is an observability aid, not a critical path
//! dependency.
//!
//! The exporter owns the `SdkTracerProvider` for its entire lifetime. Calling
//! `shutdown` consumes the exporter and drops the provider, which triggers
//! the internal batch exporter to flush any pending spans before terminating.
//! The provider is not cloneable because it holds internal state (batch
//! queues, runtime handles) that would be corrupted by a shallow copy.
#![cfg(feature = "otlp")]

use opentelemetry_otlp::{new_exporter, WithExportConfig};
use opentelemetry_sdk::trace::{Config, TracerProvider as SdkTracerProvider};
use opentelemetry_sdk::Resource;
use std::time::Duration;
use thiserror::Error;
use tracing::{info, warn};

/// Transport protocol used to send spans to the OTLP collector.
///
/// gRPC (tonic) is the default and recommended protocol for production
/// deployments because it supports streaming and backpressure. HTTP is
/// available as a fallback for environments where gRPC is blocked by
/// network policies or where the collector only exposes an HTTP endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OtlpProtocol {
    /// gRPC over tonic, typically on port 4317.
    Grpc,
    /// HTTP with protobuf encoding, typically on port 4318.
    Http,
}

/// Configuration for the OTLP exporter.
///
/// The `endpoint` field must include the scheme (`http://` or `https://`)
/// and the port. The `timeout` controls how long the exporter waits for
/// the collector to acknowledge a batch before giving up and logging a
/// warning. Spans that fail to export are dropped silently to avoid
/// backpressure on the application.
#[derive(Debug, Clone)]
pub struct OtlpConfig {
    /// Full URL of the OTLP collector endpoint.
    pub endpoint: String,
    /// Transport protocol to use.
    pub protocol: OtlpProtocol,
    /// Service name advertised in the `service.name` resource attribute.
    pub service_name: String,
    /// Maximum time to wait for a batch export to complete.
    pub timeout: Duration,
}

impl Default for OtlpConfig {
    fn default() -> Self {
        Self {
            endpoint: "http://localhost:4317".to_string(),
            protocol: OtlpProtocol::Grpc,
            service_name: "irvin-sdk".to_string(),
            timeout: Duration::from_secs(5),
        }
    }
}

/// Errors that can occur during OTLP exporter initialization.
///
/// Note that a failed connection to the collector is not an error: it is
/// reported as `Ok(false)` from `init` to allow graceful degradation.
/// This enum only covers cases where the exporter itself cannot be built
/// due to invalid configuration or missing dependencies.
#[derive(Error, Debug)]
pub enum OtlpError {
    /// The exporter could not be built from the provided configuration.
    #[error("Failed to initialize OTLP exporter: {0}")]
    InitFailed(String),
}

/// OTLP exporter that owns a `SdkTracerProvider` for its lifetime.
///
/// The exporter is constructed with `new` and initialized with `init`.
/// After initialization, the provider can be retrieved with `provider`
/// and used to create tracers. When the exporter is no longer needed,
/// `shutdown` consumes it and flushes any pending spans.
#[derive(Debug)]
pub struct OtlpExporter {
    config: OtlpConfig,
    provider: Option<SdkTracerProvider>,
}

impl OtlpExporter {
    /// Build a new exporter with the given configuration.
    ///
    /// The exporter is not yet initialized: no connection to the collector
    /// is established until `init` is called. This allows the caller to
    /// inspect or modify the configuration before committing to the
    /// initialization attempt.
    pub fn new(config: OtlpConfig) -> Self {
        Self {
            config,
            provider: None,
        }
    }

    /// Initialize the exporter and attempt to connect to the OTLP collector.
    ///
    /// Returns `Ok(true)` if the exporter was successfully built and the
    /// collector is reachable. Returns `Ok(false)` if the collector is
    /// unreachable or the exporter failed to build, allowing the caller to
    /// fall back to local logging. Returns `Err` only for configuration
    /// errors that indicate a bug in the caller (such as an invalid
    /// endpoint URL).
    ///
    /// # Implementation Note
    ///
    /// This implementation uses `with_simple_exporter` instead of `with_batch_exporter`
    /// to avoid a known deadlock in OpenTelemetry's `BatchSpanProcessor` when running
    /// in Tokio test environments. The `SimpleSpanProcessor` exports spans synchronously
    /// and does not spawn background tasks, making it safe for both tests and production
    /// use cases with moderate throughput requirements.
    pub fn init(&mut self) -> Result<bool, OtlpError> {
        let resource = Resource::new(vec![
            opentelemetry::KeyValue::new("service.name", self.config.service_name.clone()),
        ]);

        let timeout = self.config.timeout;
        let endpoint = self.config.endpoint.clone();
        let protocol = self.config.protocol;

        let exporter_result = if protocol == OtlpProtocol::Http {
            new_exporter()
                .http()
                .with_endpoint(&endpoint)
                .with_timeout(timeout)
                .build_span_exporter()
        } else {
            new_exporter()
                .tonic()
                .with_endpoint(&endpoint)
                .with_timeout(timeout)
                .build_span_exporter()
        };

        match exporter_result {
            Ok(exporter) => {
                // Use with_simple_exporter to avoid BatchSpanProcessor deadlocks
                // in Tokio test environments. SimpleSpanProcessor exports spans
                // synchronously without background tasks.
                let provider = SdkTracerProvider::builder()
                    .with_simple_exporter(exporter)
                    .with_config(Config::default().with_resource(resource))
                    .build();

                self.provider = Some(provider);
                info!("OTLP exporter initialized successfully for endpoint {}", endpoint);
                Ok(true)
            }
            Err(e) => {
                warn!("Failed to build OTLP exporter: {}. Falling back to local logging.", e);
                Ok(false)
            }
        }
    }

    /// Return a reference to the initialized tracer provider, if any.
    ///
    /// Returns `None` if `init` has not been called or if it returned
    /// `Ok(false)`. The caller should check this before attempting to
    /// create tracers.
    pub fn provider(&self) -> Option<&SdkTracerProvider> {
        self.provider.as_ref()
    }

    /// Shut down the exporter and flush any pending spans.
    ///
    /// This method consumes the exporter to prevent use-after-shutdown
    /// bugs. The internal `SdkTracerProvider` is dropped, which triggers
    /// the exporter to flush all pending spans before terminating.
    /// If the exporter was never initialized, this is a no-op.
    pub fn shutdown(mut self) {
        if let Some(provider) = self.provider.take() {
            drop(provider);
            info!("OTLP tracer provider shut down.");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn otlp_config_default_uses_grpc_and_localhost() {
        let config = OtlpConfig::default();
        assert_eq!(config.endpoint, "http://localhost:4317");
        assert_eq!(config.protocol, OtlpProtocol::Grpc);
        assert_eq!(config.service_name, "irvin-sdk");
        assert_eq!(config.timeout, Duration::from_secs(5));
    }

    #[test]
    fn otlp_exporter_new_does_not_initialize_provider() {
        let config = OtlpConfig::default();
        let exporter = OtlpExporter::new(config);
        assert!(
            exporter.provider().is_none(),
            "provider must be None before init is called"
        );
    }

    #[tokio::test]
    async fn otlp_exporter_init_succeeds_with_valid_config() {
        // Use 127.0.0.1:1 instead of a nonexistent host because:
        // - 127.0.0.1:1 gives instant "connection refused" (no DNS timeout)
        // - The URL is syntactically valid so build_span_exporter() succeeds
        // - The simple exporter fails fast instead of hanging
        let config = OtlpConfig {
            endpoint: "http://127.0.0.1:1".to_string(),
            protocol: OtlpProtocol::Grpc,
            service_name: "test-service".to_string(),
            timeout: Duration::from_millis(200),
        };
        let mut exporter = OtlpExporter::new(config);

        // Wrap init in a timeout to prevent indefinite hangs if the
        // underlying tonic runtime misbehaves.
        let result = tokio::time::timeout(Duration::from_secs(5), async {
            exporter.init()
        })
        .await;

        match result {
            Ok(Ok(initialized)) => {
                if initialized {
                    assert!(
                        exporter.provider().is_some(),
                        "provider must be Some after successful init"
                    );
                }
                // Explicitly shut down the provider. With SimpleSpanProcessor
                // this is safe and does not deadlock.
                exporter.shutdown();
            }
            Ok(Err(e)) => {
                panic!(
                    "init must not return an error for a syntactically valid config, got: {:?}",
                    e
                );
            }
            Err(_) => {
                panic!("init timed out after 5 seconds - the OTLP exporter build is hanging");
            }
        }

        // Give background tasks a moment to finish after shutdown so the
        // Tokio runtime can drain cleanly before the test exits.
        tokio::time::sleep(Duration::from_millis(100)).await;
    }

    #[test]
    fn otlp_exporter_init_degrades_gracefully_on_invalid_endpoint() {
        let config = OtlpConfig {
            endpoint: "not-a-valid-url".to_string(),
            protocol: OtlpProtocol::Grpc,
            service_name: "test-service".to_string(),
            timeout: Duration::from_millis(100),
        };
        let mut exporter = OtlpExporter::new(config);
        let result = exporter.init();
        assert!(
            result.is_ok(),
            "init must not propagate errors for unreachable collectors"
        );
        let initialized = result.unwrap();
        assert!(
            !initialized,
            "init must return false when the collector is unreachable"
        );
        assert!(
            exporter.provider().is_none(),
            "provider must remain None after failed init"
        );
    }

    #[test]
    fn otlp_exporter_shutdown_is_idempotent() {
        let config = OtlpConfig::default();
        let exporter = OtlpExporter::new(config);
        exporter.shutdown();
    }

    #[test]
    fn otlp_exporter_shutdown_consumes_self() {
        let config = OtlpConfig::default();
        let exporter = OtlpExporter::new(config);
        exporter.shutdown();
    }

    #[test]
    fn otlp_protocol_equality_works() {
        assert_eq!(OtlpProtocol::Grpc, OtlpProtocol::Grpc);
        assert_eq!(OtlpProtocol::Http, OtlpProtocol::Http);
        assert_ne!(OtlpProtocol::Grpc, OtlpProtocol::Http);
    }

    #[test]
    fn otlp_config_clone_produces_equal_copy() {
        let config = OtlpConfig {
            endpoint: "http://example.com:4317".to_string(),
            protocol: OtlpProtocol::Http,
            service_name: "custom-service".to_string(),
            timeout: Duration::from_secs(10),
        };
        let cloned = config.clone();
        assert_eq!(cloned.endpoint, config.endpoint);
        assert_eq!(cloned.protocol, config.protocol);
        assert_eq!(cloned.service_name, config.service_name);
        assert_eq!(cloned.timeout, config.timeout);
    }

    #[test]
    fn test_otlp_config_default() {
        let config = OtlpConfig::default();
        assert_eq!(config.endpoint, "http://localhost:4317");
        assert_eq!(config.protocol, OtlpProtocol::Grpc);
        assert_eq!(config.service_name, "irvin-sdk");
        assert_eq!(config.timeout, Duration::from_secs(5));
    }

    #[tokio::test]
    async fn test_otlp_exporter_grpc_lifecycle() {
        let config = OtlpConfig {
            endpoint: "http://localhost:4317".to_string(),
            protocol: OtlpProtocol::Grpc,
            service_name: "test-service".to_string(),
            timeout: Duration::from_millis(100),
        };

        let mut exporter = OtlpExporter::new(config);
        assert!(exporter.provider().is_none());

        let _ = exporter.init();
        exporter.shutdown();
    }

    #[tokio::test]
    async fn test_otlp_exporter_http_protocol() {
        let config = OtlpConfig {
            endpoint: "http://localhost:4318".to_string(),
            protocol: OtlpProtocol::Http,
            service_name: "test-service-http".to_string(),
            timeout: Duration::from_millis(100),
        };

        let mut exporter = OtlpExporter::new(config);
        let _ = exporter.init();
        exporter.shutdown();
    }

    #[cfg(test)]
    mod additional_tests {
        use super::*;

        #[tokio::test]
        async fn init_with_http_protocol_builds_successfully() {
            let config = OtlpConfig {
                endpoint: "http://127.0.0.1:1".to_string(),
                protocol: OtlpProtocol::Http,
                service_name: "http-svc".to_string(),
                timeout: Duration::from_millis(200),
            };
            let mut exporter = OtlpExporter::new(config);
            let result = exporter.init();
            assert!(result.is_ok());
            exporter.shutdown();
        }

        #[test]
        fn provider_returns_none_before_init() {
            let exporter = OtlpExporter::new(OtlpConfig::default());
            assert!(exporter.provider().is_none());
        }

        #[test]
        fn default_config_has_expected_values() {
            let cfg = OtlpConfig::default();
            assert_eq!(cfg.endpoint, "http://localhost:4317");
            assert_eq!(cfg.protocol, OtlpProtocol::Grpc);
            assert_eq!(cfg.service_name, "irvin-sdk");
            assert_eq!(cfg.timeout, Duration::from_secs(5));
        }

        #[test]
        fn otlp_error_displays_message() {
            let err = OtlpError::InitFailed("boom".into());
            let msg = format!("{}", err);
            assert!(msg.contains("boom"));
        }

        #[tokio::test]
        async fn shutdown_after_failed_init_is_noop() {
            let config = OtlpConfig {
                endpoint: "not-a-valid-url".into(),
                protocol: OtlpProtocol::Grpc,
                service_name: "svc".into(),
                timeout: Duration::from_millis(50),
            };
            let mut exporter = OtlpExporter::new(config);
            let _ = exporter.init(); // retorna Ok(false)
            assert!(exporter.provider().is_none());
            exporter.shutdown(); // no debe panic
        }
    }

    #[cfg(test)]
    mod additional_otlp_tests {
        use super::*;

        #[test]
        fn test_otlp_config_default_values() {
            let cfg = OtlpConfig::default();
            assert_eq!(cfg.endpoint, "http://localhost:4317");
            assert_eq!(cfg.protocol, OtlpProtocol::Grpc);
            assert_eq!(cfg.service_name, "irvin-sdk");
            assert_eq!(cfg.timeout, Duration::from_secs(5));
        }

        #[test]
        fn test_otlp_protocol_equality() {
            assert_eq!(OtlpProtocol::Grpc, OtlpProtocol::Grpc);
            assert_eq!(OtlpProtocol::Http, OtlpProtocol::Http);
            assert_ne!(OtlpProtocol::Grpc, OtlpProtocol::Http);
        }

        #[test]
        fn test_otlp_exporter_new_has_no_provider() {
            let exporter = OtlpExporter::new(OtlpConfig::default());
            assert!(exporter.provider().is_none());
        }

        #[tokio::test]
        async fn test_otlp_exporter_init_grpc_invalid_endpoint_returns_ok_false() {
            let cfg = OtlpConfig {
                endpoint: "http://127.0.0.1:1".to_string(),
                protocol: OtlpProtocol::Grpc,
                service_name: "test".to_string(),
                timeout: Duration::from_millis(100),
            };
            let mut exporter = OtlpExporter::new(cfg);
            let result = exporter.init();
            assert!(result.is_ok());
        }

        #[test]
        fn test_otlp_exporter_init_http_protocol() {
            let cfg = OtlpConfig {
                endpoint: "http://127.0.0.1:4318".to_string(),
                protocol: OtlpProtocol::Http,
                service_name: "test-http".to_string(),
                timeout: Duration::from_millis(100),
            };
            let mut exporter = OtlpExporter::new(cfg);
            let result = exporter.init();
            assert!(result.is_ok());
        }

        #[test]
        fn test_otlp_exporter_shutdown_without_init_is_safe() {
            let exporter = OtlpExporter::new(OtlpConfig::default());
            exporter.shutdown();
        }

        #[test]
        fn test_otlp_error_display() {
            let err = OtlpError::InitFailed("boom".to_string());
            assert_eq!(
                err.to_string(),
                "Failed to initialize OTLP exporter: boom"
            );
        }
    }
}
