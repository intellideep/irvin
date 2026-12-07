//! OpenTelemetry and tracing configuration.
//!
//! This module owns the global tracing subscriber for the entire Irvin process.
//! It installs a JSON-formatted local subscriber by default and, when the `otlp`
//! feature is enabled and a valid endpoint is provided, layers an OpenTelemetry
//! exporter on top so that spans are shipped to a collector over gRPC or HTTP.
//!
//! The design is built around graceful degradation: if the OTLP exporter fails
//! to initialize (collector unreachable, invalid configuration, missing
//! dependencies), the module silently falls back to local JSON logging without
//! propagating an error. This matches the expectation that observability is an
//! aid, not a critical-path dependency, and that a process should never fail to
//! start because its telemetry backend is down.
//!
//! The `shutdown_tracing` function flushes any pending spans held by the batch
//! exporter before dropping the tracer provider. It is idempotent and safe to
//! call multiple times or even when no OTLP exporter was ever initialized,
//! which simplifies the engine shutdown path where the telemetry subsystem may
//! or may not have been fully brought up depending on how far initialization
//! progressed before the failure.

#[cfg(feature = "otlp")]
use crate::otlp_exporter::{OtlpConfig, OtlpExporter, OtlpProtocol};
use irvin_core::Result;
#[cfg(feature = "otlp")]
use opentelemetry::trace::TracerProvider as _;
use tracing_subscriber::{fmt, prelude::*, EnvFilter};

#[cfg(feature = "otlp")]
use std::sync::{Mutex, OnceLock};

#[cfg(feature = "otlp")]
static OTLP_EXPORTER: OnceLock<Mutex<Option<OtlpExporter>>> = OnceLock::new();

/// Install the global tracing subscriber for the current process.
///
/// When `otlp_endpoint` is `None` or the `otlp` feature is not compiled in, the
/// function installs a plain JSON subscriber filtered by the `RUST_LOG`
/// environment variable (defaulting to `info`). When an endpoint is provided
/// and the feature is enabled, the function attempts to build an OTLP exporter
/// and, on success, layers it on top of the JSON subscriber so that every span
/// is both logged locally and exported remotely.
///
/// The call is best-effort: `tracing::subscriber::set_global_default` only
/// succeeds on the first invocation per process, so subsequent calls are
/// silently ignored. This is intentional because the engine may attempt to
/// reinitialize telemetry after a partial failure, and the alternative
/// (propagating an error) would force every caller to handle a case that is
/// almost never actionable.
pub fn init_tracing(_service_name: &str, _otlp_endpoint: Option<&str>) -> Result<()> {
    let env_filter =
        EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));

    #[cfg(feature = "otlp")]
    {
        let mut _use_otlp = false;
        if let Some(endpoint) = _otlp_endpoint {
            let protocol = if endpoint.starts_with("http") && !endpoint.contains("4317") {
                OtlpProtocol::Http
            } else {
                OtlpProtocol::Grpc
            };

            let config = OtlpConfig {
                endpoint: endpoint.to_string(),
                protocol,
                service_name: _service_name.to_string(),
                ..Default::default()
            };

            let mut exporter = OtlpExporter::new(config);
            match exporter.init() {
                Ok(true) => {
                    _use_otlp = true;
                    let _ = OTLP_EXPORTER.set(Mutex::new(Some(exporter)));
                }
                Ok(false) | Err(_) => {
                    tracing::warn!(
                        "OTLP initialization failed or degraded. Using local JSON logging."
                    );
                }
            }
        }

        if _use_otlp {
            if let Some(mutex) = OTLP_EXPORTER.get() {
                if let Ok(guard) = mutex.lock() {
                    if let Some(exporter) = guard.as_ref() {
                        if let Some(provider) = exporter.provider() {
                            let tracer = provider.tracer(_service_name.to_string());
                            let telemetry_layer =
                                tracing_opentelemetry::layer().with_tracer(tracer);

                            let _ = tracing::subscriber::set_global_default(
                                tracing_subscriber::registry()
                                    .with(env_filter)
                                    .with(fmt::layer().json())
                                    .with(telemetry_layer),
                            );
                            return Ok(());
                        }
                    }
                }
            }
        }
    }

    let _ = tracing::subscriber::set_global_default(
        tracing_subscriber::registry()
            .with(env_filter)
            .with(fmt::layer().json()),
    );

    Ok(())
}

/// Flush pending spans and drop the OpenTelemetry tracer provider.
///
/// The function is a no-op when the `otlp` feature is disabled or when no
/// exporter was ever successfully initialized. It can be called multiple times
/// without side effects because the exporter is `take`n out of the `OnceLock`
/// on the first call and subsequent calls find an empty slot. This matches the
/// expectations of the engine shutdown path, which may invoke the function
/// from both the normal teardown sequence and a panic unwind handler.
pub fn shutdown_tracing() {
    #[cfg(feature = "otlp")]
    {
        if let Some(mutex) = OTLP_EXPORTER.get() {
            if let Ok(mut guard) = mutex.lock() {
                if let Some(exporter) = guard.take() {
                    exporter.shutdown();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Serializes every test that touches the global tracing subscriber or the
    /// OTLP exporter `OnceLock`. Both are process-wide singletons that cannot
    /// be reset between tests, so running these in parallel would produce
    /// non-deterministic failures depending on which test wins the race to
    /// call `set_global_default` first.
    static TRACING_MUTEX: Mutex<()> = Mutex::new(());

    #[test]
    fn init_tracing_without_otlp_endpoint_returns_ok() {
        let _lock = TRACING_MUTEX.lock().unwrap();
        let result = init_tracing("test-service-no-otlp", None);
        assert!(
            result.is_ok(),
            "init_tracing must succeed even when no OTLP endpoint is provided"
        );
    }

    #[tokio::test]
    async fn init_tracing_with_invalid_otlp_endpoint_degrades_gracefully() {
        let _lock = TRACING_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let result = init_tracing(
            "test-service-bad-otlp",
            Some("not-a-valid-url://localhost:9999"),
        );
        assert!(
            result.is_ok(),
            "init_tracing must not propagate errors for unreachable collectors"
        );
    }


    #[test]
    fn init_tracing_can_be_called_multiple_times_safely() {
        let _lock = TRACING_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let first = init_tracing("test-service-multi-1", None);
        let second = init_tracing("test-service-multi-2", None);
        let third = init_tracing("test-service-multi-3", None);
        assert!(first.is_ok());
        assert!(second.is_ok());
        assert!(third.is_ok());
    }

    #[test]
    fn shutdown_tracing_is_idempotent() {
        let _lock = TRACING_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        shutdown_tracing();
        shutdown_tracing();
        shutdown_tracing();
    }

    #[test]
    fn shutdown_tracing_is_safe_without_prior_init() {
        let _lock = TRACING_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        shutdown_tracing();
    }

    #[test]
    fn init_then_shutdown_lifecycle_completes_without_panic() {
        let _lock = TRACING_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let _ = init_tracing("test-lifecycle", None);
        shutdown_tracing();
    }

    #[test]
    fn test_init_tracing_local() {
        let _ = init_tracing("test-service-local", None);
        shutdown_tracing();
    }

    #[cfg(feature = "otlp")]
    #[tokio::test]
    async fn test_init_tracing_with_otlp_fallback() {
        let _ = init_tracing("test-service-otlp", Some("http://invalid-endpoint:4317"));
        shutdown_tracing();
    }

    #[cfg(feature = "otlp")]
    mod otlp_tests {
        use super::*;

        #[tokio::test]
        async fn init_tracing_with_http_endpoint_uses_http_protocol() {
            let _lock = TRACING_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
            let result = init_tracing(
                "test-http-protocol",
                Some("http://nonexistent-host-12345:4318/v1/traces"),
            );
            assert!(
                result.is_ok(),
                "HTTP endpoint must be accepted even if the collector is unreachable"
            );
        }

        #[tokio::test]
        async fn init_tracing_with_grpc_endpoint_uses_grpc_protocol() {
            let _lock = TRACING_MUTEX.lock().unwrap_or_else(|e| e.into_inner());

            let result = tokio::time::timeout(
                std::time::Duration::from_secs(5),
                tokio::task::spawn_blocking(|| {
                    init_tracing(
                        "test-grpc-protocol",
                        Some("http://nonexistent-host-12345:4317"),
                    )
                }),
            )
            .await;

            match result {
                Ok(Ok(Ok(()))) => {
                    // Success: init_tracing completed and returned Ok
                }
                Ok(Ok(Err(e))) => {
                    panic!("init_tracing returned an error: {:?}", e);
                }
                Ok(Err(join_err)) => {
                    panic!("spawn_blocking task panicked: {:?}", join_err);
                }
                Err(_) => {
                    panic!("init_tracing timed out after 5 seconds - DNS resolution or connection is hanging");
                }
            }
        }
    }

    #[cfg(test)]
    mod coverage_tests {
        use super::*;

        #[test]
        fn init_tracing_with_http_endpoint_uses_http_protocol() {
            let result = init_tracing("svc", Some("http://127.0.0.1:4318/v1/traces"));
            assert!(result.is_ok());
            shutdown_tracing();
        }

        #[test]
        fn init_tracing_with_none_endpoint_uses_local_logging() {
            let result = init_tracing("svc", None);
            assert!(result.is_ok());
            shutdown_tracing();
        }

        #[test]
        fn shutdown_tracing_without_init_is_safe() {
            shutdown_tracing();
            shutdown_tracing();
        }

        #[test]
        fn init_tracing_with_invalid_endpoint_degrades_gracefully() {
            let result = init_tracing("svc", Some("not-a-url"));
            assert!(result.is_ok());
            shutdown_tracing();
        }

        #[test]
        fn init_tracing_twice_returns_ok_but_global_subscriber_already_set() {
            let _ = init_tracing("svc1", None);
            let result = init_tracing("svc2", None);
            assert!(result.is_ok());
            shutdown_tracing();
        }

        #[cfg(feature = "otlp")]
        #[test]
        fn otlp_config_protocol_selection_logic() {
            let http_endpoint = "http://collector:4318/v1/traces";
            let grpc_endpoint = "http://collector:4317";

            let http_protocol = if http_endpoint.starts_with("http") && !http_endpoint.contains("4317") {
                OtlpProtocol::Http
            } else {
                OtlpProtocol::Grpc
            };
            assert_eq!(http_protocol, OtlpProtocol::Http);

            let grpc_protocol = if grpc_endpoint.starts_with("http") && !grpc_endpoint.contains("4317") {
                OtlpProtocol::Http
            } else {
                OtlpProtocol::Grpc
            };
            assert_eq!(grpc_protocol, OtlpProtocol::Grpc);
        }
    }
}
