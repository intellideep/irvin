//! Process-wide runtime configuration.
//!
//! The values collected here are read once during engine startup and stay
//! fixed for the lifetime of the process. They cover the model download
//! source and deadline, the OpenTelemetry export target, and the log
//! verbosity and format. Session-scoped settings such as workspace paths
//! and per-session budgets are held separately by the engine configuration
//! and are not part of this structure.
//!
//! Every field can be provided through the builder, which is the preferred
//! path when the caller controls initialization, or through a matching
//! `IRVIN_*` environment variable, which is the preferred path for
//! containerized deployments where configuration lives outside the binary.

use serde::{Deserialize, Serialize};
use std::time::Duration;

/// Wire protocol used by the OpenTelemetry exporter to ship spans and
/// metrics to the collector. Both variants are serialized in snake case so
/// they can be set verbatim in configuration files and environment
/// variables.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum OtlpProtocol {
    /// gRPC over HTTP/2. This is the collector's native protocol and the
    /// default when no explicit choice is made.
    #[default]
    Grpc,
    /// HTTP with protobuf-encoded payloads. Preferred when the collector is
    /// fronted by a reverse proxy that terminates gRPC.
    Http,
}

/// Process-scoped runtime configuration. Read once at startup and applied
/// for the whole process. Session-scoped settings live in the engine
/// configuration instead.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeConfig {
    /// Base URL from which model artifacts are downloaded when they are
    /// not present on disk.
    pub models_url: String,
    /// When true, model artifacts are assumed to be present and no
    /// download is attempted. Useful for air-gapped or pre-baked images.
    pub skip_model_download: bool,
    /// Upper bound on how long a single model download may take before it
    /// is abandoned.
    pub model_download_timeout: Duration,
    /// Port on which the health and metrics server listens. A value of
    /// `None` disables the server entirely.
    pub telemetry_port: Option<u16>,
    /// OTLP collector endpoint. When `None`, traces are written to the
    /// local JSON logger and no network export is attempted.
    pub otlp_endpoint: Option<String>,
    /// Protocol used to talk to the OTLP collector.
    pub otlp_protocol: OtlpProtocol,
    /// `tracing` filter directive, for example `info` or `irvin=debug`.
    pub log_level: String,
    /// Format used by the local tracing subscriber. `pretty` is human
    /// readable and `json` is meant for log shippers.
    pub log_format: String,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            models_url: "https://pub-073275ee8dd54f4195f462262c416684.r2.dev".into(),
            skip_model_download: false,
            model_download_timeout: Duration::from_secs(600),
            telemetry_port: None,
            otlp_endpoint: None,
            otlp_protocol: OtlpProtocol::Grpc,
            log_level: "info".into(),
            log_format: "pretty".into(),
        }
    }
}

impl RuntimeConfig {
    /// Returns a builder pre-populated with the shipped defaults.
    #[must_use]
    pub fn builder() -> RuntimeConfigBuilder {
        RuntimeConfigBuilder::new()
    }

    /// Reads every recognized `IRVIN_*` environment variable and returns a
    /// configuration assembled from them. Variables that are absent, empty,
    /// or syntactically invalid are ignored and the corresponding default
    /// is kept, so a partially-populated environment produces a valid
    /// configuration rather than a failure.
    #[must_use]
    pub fn from_env() -> Self {
        Self::from_env_source(|name| std::env::var(name).ok())
    }

    /// Environment-injected variant used by the test suite. Production
    /// callers go through `from_env`, which supplies the process
    /// environment. Keeping the injection point private removes the race
    /// between tests that would otherwise mutate global state in parallel.
    fn from_env_source<F>(get_var: F) -> Self
    where
        F: Fn(&str) -> Option<String>,
    {
        let mut config = Self::default();

        if let Some(v) = get_var("IRVIN_MODELS_URL") {
            if !v.is_empty() {
                config.models_url = v;
            }
        }
        if let Some(v) = get_var("IRVIN_SKIP_MODEL_DOWNLOAD") {
            config.skip_model_download = parse_env_bool(&v, config.skip_model_download);
        }
        if let Some(v) = get_var("IRVIN_MODEL_DOWNLOAD_TIMEOUT_SECS") {
            if let Ok(secs) = v.parse::<u64>() {
                config.model_download_timeout = Duration::from_secs(secs);
            }
        }
        if let Some(v) = get_var("IRVIN_TELEMETRY_PORT") {
            if let Ok(port) = v.parse::<u16>() {
                config.telemetry_port = if port > 0 { Some(port) } else { None };
            }
        }
        if let Some(v) = get_var("IRVIN_OTLP_ENDPOINT") {
            if !v.is_empty() {
                config.otlp_endpoint = Some(v);
            }
        }
        if let Some(v) = get_var("IRVIN_OTLP_PROTOCOL") {
            config.otlp_protocol = match v.to_lowercase().as_str() {
                "http" => OtlpProtocol::Http,
                "grpc" => OtlpProtocol::Grpc,
                other => {
                    tracing::warn!(
                        value = %other,
                        "Unrecognized IRVIN_OTLP_PROTOCOL value, falling back to grpc"
                    );
                    OtlpProtocol::Grpc
                }
            };
        }
        if let Some(v) = get_var("IRVIN_LOG_LEVEL") {
            if !v.is_empty() {
                config.log_level = v;
            }
        }
        if let Some(v) = get_var("IRVIN_LOG_FORMAT") {
            if !v.is_empty() {
                config.log_format = v;
            }
        }

        config
    }

    /// Checks that the configuration is internally consistent. The only
    /// invariant enforced today is that the model download timeout is
    /// strictly positive, because a zero timeout would cause every
    /// download attempt to fail immediately.
    pub fn validate(&self) -> Result<(), String> {
        if self.model_download_timeout.as_secs() == 0 {
            return Err("model_download_timeout must be greater than 0".into());
        }
        Ok(())
    }

    /// Returns a configuration that will not attempt to download models.
    ///
    /// Suitable for tests, air-gapped environments, and CI runners without
    /// network access. It is equivalent to calling `builder()` with
    /// `skip_model_download(true)` and a valid default `model_download_timeout`.
    #[must_use]
    pub fn offline() -> Self {
        Self::builder()
            .skip_model_download(true)
            .build()
            .expect("offline RuntimeConfig must be valid")
    }
}

/// Parses a boolean environment variable using the same vocabulary as the
/// engine's own parser. Case is ignored and the accepted truthy forms are
/// `1`, `true`, `yes`, and `on`; the accepted falsy forms are `0`, `false`,
/// `no`, and `off`. Any other value leaves the caller's fallback in place,
/// which in practice means the previous default is preserved.
fn parse_env_bool(value: &str, fallback: bool) -> bool {
    match value.trim().to_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        _ => fallback,
    }
}

/// Builder for `RuntimeConfig`. Every setter returns `self` so calls can be
/// chained, and `build` runs validation before returning the configuration.
#[derive(Debug, Clone)]
pub struct RuntimeConfigBuilder {
    config: RuntimeConfig,
}

impl RuntimeConfigBuilder {
    /// Returns a builder pre-populated with the shipped defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: RuntimeConfig::default(),
        }
    }

    /// Overrides the base URL used to download model artifacts.
    #[must_use]
    pub fn models_url(mut self, url: impl Into<String>) -> Self {
        self.config.models_url = url.into();
        self
    }

    /// When set, disables model downloads entirely.
    #[must_use]
    pub fn skip_model_download(mut self, skip: bool) -> Self {
        self.config.skip_model_download = skip;
        self
    }

    /// Overrides the deadline for a single model download.
    #[must_use]
    pub fn model_download_timeout(mut self, timeout: Duration) -> Self {
        self.config.model_download_timeout = timeout;
        self
    }

    /// Sets the telemetry server port. A value of zero disables the server,
    /// which is represented internally as `None`.
    #[must_use]
    pub fn telemetry_port(mut self, port: u16) -> Self {
        self.config.telemetry_port = if port > 0 { Some(port) } else { None };
        self
    }

    /// Sets the OTLP collector endpoint.
    #[must_use]
    pub fn otlp_endpoint(mut self, endpoint: impl Into<String>) -> Self {
        self.config.otlp_endpoint = Some(endpoint.into());
        self
    }

    /// Sets the protocol used to talk to the OTLP collector.
    #[must_use]
    pub fn otlp_protocol(mut self, protocol: OtlpProtocol) -> Self {
        self.config.otlp_protocol = protocol;
        self
    }

    /// Sets the `tracing` filter directive.
    #[must_use]
    pub fn log_level(mut self, level: impl Into<String>) -> Self {
        self.config.log_level = level.into();
        self
    }

    /// Sets the format used by the local tracing subscriber.
    #[must_use]
    pub fn log_format(mut self, format: impl Into<String>) -> Self {
        self.config.log_format = format.into();
        self
    }

    /// Validates and returns the accumulated configuration.
    pub fn build(self) -> Result<RuntimeConfig, String> {
        self.config.validate()?;
        Ok(self.config)
    }
}

impl Default for RuntimeConfigBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// Builds a configuration by feeding the supplied key/value pairs
    /// through the same code path that `from_env` uses, without touching
    /// the process environment. Any variable not present in the map is
    /// treated as unset.
    fn from_pairs(pairs: &[(&str, &str)]) -> RuntimeConfig {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        RuntimeConfig::from_env_source(|name| map.get(name).cloned())
    }

    #[test]
    fn defaults_match_the_documented_values() {
        let config = RuntimeConfig::default();
        assert!(!config.skip_model_download);
        assert_eq!(config.telemetry_port, None);
        assert_eq!(config.otlp_endpoint, None);
        assert_eq!(config.otlp_protocol, OtlpProtocol::Grpc);
        assert_eq!(config.log_level, "info");
        assert_eq!(config.log_format, "pretty");
        assert_eq!(config.model_download_timeout, Duration::from_secs(600));
        assert!(!config.models_url.is_empty());
    }

    #[test]
    fn builder_overrides_only_the_fields_that_were_touched() {
        let config = RuntimeConfig::builder()
            .models_url("https://example.com/models")
            .skip_model_download(true)
            .telemetry_port(9090)
            .build()
            .expect("builder must accept well-formed input");
        assert_eq!(config.models_url, "https://example.com/models");
        assert!(config.skip_model_download);
        assert_eq!(config.telemetry_port, Some(9090));
        // Fields that were not touched keep their defaults.
        assert_eq!(config.log_level, "info");
        assert_eq!(config.otlp_protocol, OtlpProtocol::Grpc);
    }

    #[test]
    fn telemetry_port_zero_disables_the_server() {
        let config = RuntimeConfig::builder()
            .telemetry_port(0)
            .build()
            .expect("builder must accept zero port");
        assert_eq!(config.telemetry_port, None);
    }

    #[test]
    fn build_rejects_zero_model_download_timeout() {
        let result = RuntimeConfig::builder()
            .model_download_timeout(Duration::from_secs(0))
            .build();
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("model_download_timeout"));
    }

    #[test]
    fn otlp_protocol_default_is_grpc() {
        assert_eq!(OtlpProtocol::default(), OtlpProtocol::Grpc);
    }

    #[test]
    fn otlp_protocol_serializes_in_snake_case() {
        assert_eq!(
            serde_json::to_string(&OtlpProtocol::Grpc).unwrap(),
            "\"grpc\""
        );
        assert_eq!(
            serde_json::to_string(&OtlpProtocol::Http).unwrap(),
            "\"http\""
        );
        let back: OtlpProtocol = serde_json::from_str("\"http\"").unwrap();
        assert_eq!(back, OtlpProtocol::Http);
    }

    #[test]
    fn from_env_with_no_variables_returns_the_defaults() {
        let config = from_pairs(&[]);
        assert_eq!(config.models_url, RuntimeConfig::default().models_url);
        assert_eq!(config.log_level, "info");
        assert_eq!(config.telemetry_port, None);
    }

    #[test]
    fn from_env_reads_every_recognized_variable() {
        let config = from_pairs(&[
            ("IRVIN_MODELS_URL", "https://example.test/models"),
            ("IRVIN_SKIP_MODEL_DOWNLOAD", "true"),
            ("IRVIN_MODEL_DOWNLOAD_TIMEOUT_SECS", "120"),
            ("IRVIN_TELEMETRY_PORT", "9090"),
            ("IRVIN_OTLP_ENDPOINT", "http://otel.test:4317"),
            ("IRVIN_OTLP_PROTOCOL", "http"),
            ("IRVIN_LOG_LEVEL", "debug"),
            ("IRVIN_LOG_FORMAT", "json"),
        ]);
        assert_eq!(config.models_url, "https://example.test/models");
        assert!(config.skip_model_download);
        assert_eq!(config.model_download_timeout, Duration::from_secs(120));
        assert_eq!(config.telemetry_port, Some(9090));
        assert_eq!(config.otlp_endpoint.as_deref(), Some("http://otel.test:4317"));
        assert_eq!(config.otlp_protocol, OtlpProtocol::Http);
        assert_eq!(config.log_level, "debug");
        assert_eq!(config.log_format, "json");
    }

    #[test]
    fn empty_string_values_are_ignored_and_the_default_is_kept() {
        // Setting a variable to the empty string is a common way to clear
        // it in a shell profile. The parser must treat it as unset rather
        // than as a legitimate empty value.
        let config = from_pairs(&[
            ("IRVIN_MODELS_URL", ""),
            ("IRVIN_LOG_LEVEL", ""),
            ("IRVIN_LOG_FORMAT", ""),
            ("IRVIN_OTLP_ENDPOINT", ""),
        ]);
        let defaults = RuntimeConfig::default();
        assert_eq!(config.models_url, defaults.models_url);
        assert_eq!(config.log_level, defaults.log_level);
        assert_eq!(config.log_format, defaults.log_format);
        assert_eq!(config.otlp_endpoint, defaults.otlp_endpoint);
    }

    #[test]
    fn skip_model_download_accepts_the_documented_truthy_forms() {
        for value in ["true", "TRUE", "True", "1", "yes", "on"] {
            let config = from_pairs(&[("IRVIN_SKIP_MODEL_DOWNLOAD", value)]);
            assert!(
                config.skip_model_download,
                "value '{value}' should have enabled skip_model_download"
            );
        }
    }

    #[test]
    fn skip_model_download_accepts_the_documented_falsy_forms() {
        for value in ["false", "FALSE", "0", "no", "off"] {
            let config = from_pairs(&[("IRVIN_SKIP_MODEL_DOWNLOAD", value)]);
            assert!(
                !config.skip_model_download,
                "value '{value}' should have left skip_model_download disabled"
            );
        }
    }

    #[test]
    fn skip_model_download_ignores_unrecognized_values() {
        let config = from_pairs(&[("IRVIN_SKIP_MODEL_DOWNLOAD", "maybe")]);
        assert!(!config.skip_model_download);
    }

    #[test]
    fn telemetry_port_zero_is_treated_as_disabled() {
        let config = from_pairs(&[("IRVIN_TELEMETRY_PORT", "0")]);
        assert_eq!(config.telemetry_port, None);
    }

    #[test]
    fn telemetry_port_ignores_unparseable_values() {
        let config = from_pairs(&[("IRVIN_TELEMETRY_PORT", "not-a-port")]);
        assert_eq!(config.telemetry_port, None);
    }

    #[test]
    fn telemetry_port_ignores_out_of_range_values() {
        // 65536 is one past u16::MAX and must be rejected rather than
        // truncated to a valid-looking port.
        let config = from_pairs(&[("IRVIN_TELEMETRY_PORT", "65536")]);
        assert_eq!(config.telemetry_port, None);
    }

    #[test]
    fn model_download_timeout_ignores_unparseable_values() {
        let config = from_pairs(&[("IRVIN_MODEL_DOWNLOAD_TIMEOUT_SECS", "soon")]);
        assert_eq!(
            config.model_download_timeout,
            RuntimeConfig::default().model_download_timeout
        );
    }

    #[test]
    fn otlp_protocol_accepts_grpc_explicitly() {
        let config = from_pairs(&[("IRVIN_OTLP_PROTOCOL", "grpc")]);
        assert_eq!(config.otlp_protocol, OtlpProtocol::Grpc);
    }

    #[test]
    fn otlp_protocol_accepts_http_case_insensitively() {
        let config = from_pairs(&[("IRVIN_OTLP_PROTOCOL", "HTTP")]);
        assert_eq!(config.otlp_protocol, OtlpProtocol::Http);
    }

    #[test]
    fn otlp_protocol_falls_back_to_grpc_for_unknown_values() {
        let config = from_pairs(&[("IRVIN_OTLP_PROTOCOL", "weird")]);
        assert_eq!(config.otlp_protocol, OtlpProtocol::Grpc);
    }

    #[test]
    fn builder_default_is_equivalent_to_new() {
        let from_default = RuntimeConfigBuilder::default().build().unwrap();
        let from_new = RuntimeConfigBuilder::new().build().unwrap();
        assert_eq!(from_default.models_url, from_new.models_url);
        assert_eq!(from_default.log_level, from_new.log_level);
        assert_eq!(from_default.model_download_timeout, from_new.model_download_timeout);
    }

    #[test]
    fn runtime_config_round_trips_through_serde() {
        let original = RuntimeConfig::builder()
            .models_url("https://example.test")
            .skip_model_download(true)
            .telemetry_port(4321)
            .otlp_endpoint("http://collector.test:4317")
            .otlp_protocol(OtlpProtocol::Http)
            .log_level("warn")
            .log_format("json")
            .build()
            .unwrap();

        let encoded = serde_json::to_string(&original).unwrap();
        let decoded: RuntimeConfig = serde_json::from_str(&encoded).unwrap();

        assert_eq!(decoded.models_url, original.models_url);
        assert_eq!(decoded.skip_model_download, original.skip_model_download);
        assert_eq!(decoded.model_download_timeout, original.model_download_timeout);
        assert_eq!(decoded.telemetry_port, original.telemetry_port);
        assert_eq!(decoded.otlp_endpoint, original.otlp_endpoint);
        assert_eq!(decoded.otlp_protocol, original.otlp_protocol);
        assert_eq!(decoded.log_level, original.log_level);
        assert_eq!(decoded.log_format, original.log_format);
    }

    #[test]
    fn from_env_produces_a_valid_configuration_when_all_variables_are_set() {
        // Guards against a future field whose parser leaves the config in
        // a state that fails its own validation.
        let config = from_pairs(&[
            ("IRVIN_SKIP_MODEL_DOWNLOAD", "true"),
            ("IRVIN_MODEL_DOWNLOAD_TIMEOUT_SECS", "60"),
            ("IRVIN_TELEMETRY_PORT", "9090"),
        ]);
        config.validate().expect("environment-derived config must validate");
    }

    #[test]
    fn public_from_env_entry_point_runs_and_returns_a_valid_config() {
        // Calls the public entry point rather than the injected-source
        // variant so the closure that reads the process environment is
        // created and the function signature lines are exercised. The
        // assertions are intentionally loose because the process
        // environment may carry IRVIN_* variables from other tests
        // running in parallel.
        let config = RuntimeConfig::from_env();
        config
            .validate()
            .expect("whatever from_env produces must pass validation");
    }
}
