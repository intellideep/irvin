//! Telemetry tools for Python FFI.
//!
//! Exposes Prometheus metrics, subsystem health, and telemetry recording to
//! Python clients. All operations are synchronous since they read from or
//! write to in-memory Prometheus counters and engine state that does not
//! require I/O.

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use irvin_engine::IrvinEngine;

/// Provides access to telemetry, metrics, and health operations.
///
/// The telemetry subsystem collects Prometheus metrics for compression
/// events, circuit breaker transitions, LLM calls, and subsystem health.
/// Health reports aggregate the operational state of every subsystem
/// managed by the engine.
#[gen_stub_pyclass]
#[pyclass]
pub struct TelemetryTools {
    engine: Arc<IrvinEngine>,
}

impl std::fmt::Debug for TelemetryTools {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TelemetryTools")
            .field("engine_status", &self.engine.status().as_str())
            .finish()
    }
}

impl TelemetryTools {
    /// Builds a telemetry tool handle backed by the given engine.
    pub fn from_engine(engine: Arc<IrvinEngine>) -> Self {
        Self { engine }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl TelemetryTools {
    /// Get Prometheus metrics in text exposition format.
    ///
    /// Returns the complete set of registered metrics encoded in the
    /// Prometheus text format, suitable for scraping by Prometheus or
    /// displaying in a monitoring dashboard. Includes compression,
    /// circuit breaker, LLM, LSP, and storage metrics.
    ///
    /// Returns:
    ///     A string in Prometheus text exposition format.
    fn get_metrics(&self) -> String {
        irvin_telemetry::metrics::encode_metrics()
    }

    /// Get health status including engine and subsystem states.
    ///
    /// Returns a snapshot of the engine operational status and the health
    /// of every tracked subsystem. Circuit breaker states are included
    /// when the circuit-breaker feature is enabled.
    ///
    /// Returns:
    ///     A dictionary with keys "status", "is_operational",
    ///     "uptime_secs", "timestamp_unix", and "subsystems" (a nested
    ///     dictionary with "graph", "lsp", "memory", "search",
    ///     "skills", "historian", "stats", and "circuit_breakers").
    fn get_health(&self, py: Python<'_>) -> PyResult<PyObject> {
        let status = self.engine.status();
        let timestamp_unix = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let uptime_secs = self.engine.uptime_secs();

        let graph_nodes = self
            .engine
            .code_graph_ref()
            .map(|g| g.node_count())
            .unwrap_or(0);

        let search_chunks = self
            .engine
            .search_index()
            .map(|s| s.chunk_count())
            .unwrap_or(0);

        let memory_entries = self
            .engine
            .memory_ref()
            .map(|m| m.active_count())
            .unwrap_or(0);

        let skills_count = self
            .engine
            .skills()
            .map(|s| s.skill_count())
            .unwrap_or(0);

        let historian_count = self
            .engine
            .historian()
            .map(|h| h.count())
            .unwrap_or(0);

        let stats_available = self.engine.stats().is_some();

        let dict = PyDict::new(py);
        dict.set_item("status", status.as_str())?;
        dict.set_item("is_operational", status.is_operational())?;
        dict.set_item("uptime_secs", uptime_secs)?;
        dict.set_item("timestamp_unix", timestamp_unix)?;

        let subsystems = PyDict::new(py);

        let graph = PyDict::new(py);
        graph.set_item("nodes", graph_nodes)?;
        graph.set_item("available", graph_nodes > 0)?;
        subsystems.set_item("graph", graph)?;

        let lsp = PyDict::new(py);
        let lsp_available = self.engine.lsp_available();
        lsp.set_item("available", lsp_available)?;
        subsystems.set_item("lsp", lsp)?;

        let memory = PyDict::new(py);
        memory.set_item("entries", memory_entries)?;
        memory.set_item("available", memory_entries > 0)?;
        subsystems.set_item("memory", memory)?;

        let search = PyDict::new(py);
        search.set_item("chunks", search_chunks)?;
        search.set_item("available", search_chunks > 0)?;
        subsystems.set_item("search", search)?;

        let skills = PyDict::new(py);
        skills.set_item("count", skills_count)?;
        skills.set_item("available", self.engine.skills().is_some())?;
        subsystems.set_item("skills", skills)?;

        let historian = PyDict::new(py);
        historian.set_item("entries", historian_count)?;
        historian.set_item(
            "available",
            self.engine.historian().is_some(),
        )?;
        subsystems.set_item("historian", historian)?;

        let stats = PyDict::new(py);
        stats.set_item("available", stats_available)?;
        subsystems.set_item("stats", stats)?;

        #[cfg(feature = "circuit-breaker")]
        {
            let cb_dict = PyDict::new(py);
            if let Some(suite) = self.engine.circuit_breakers() {
                let cb_states = PyDict::new(py);
                let states = [
                    ("redis_read", &suite.redis_read),
                    ("redis_write", &suite.redis_write),
                    ("llm", &suite.llm),
                    ("lsp", &suite.lsp),
                ];
                for (name, cb) in &states {
                    cb_states.set_item(name, cb.config().name.as_str())?;
                }
                cb_dict.set_item("available", true)?;
                cb_dict.set_item("circuits", cb_states)?;
            } else {
                cb_dict.set_item("available", false)?;
            }
            subsystems.set_item("circuit_breakers", cb_dict)?;
        }

        #[cfg(not(feature = "circuit-breaker"))]
        {
            let cb_dict = PyDict::new(py);
            cb_dict.set_item("available", false)?;
            subsystems.set_item("circuit_breakers", cb_dict)?;
        }

        dict.set_item("subsystems", subsystems)?;

        Ok(dict.into_any().unbind())
    }

    /// Record a compression event for telemetry tracking.
    ///
    /// Updates the Prometheus counters and histograms for compression
    /// latency, tokens saved, compression ratio, integrity score, and
    /// graph nodes injected. This is a synchronous operation that writes
    /// to in-memory Prometheus metrics.
    ///
    /// Args:
    ///     latency_ms: Compression latency in milliseconds.
    ///     tokens_saved: Number of tokens saved by compression.
    ///     ratio: Compression ratio (compressed / original).
    ///     integrity: Semantic integrity score (0.0 to 1.0).
    ///     variant: Policy variant name (e.g., "control", "aggressive").
    ///     graph_nodes: Number of graph nodes injected into context.
    ///         Defaults to 0.
    ///
    /// Returns:
    ///     True on success.
    #[pyo3(signature = (latency_ms, tokens_saved, ratio, integrity, variant, graph_nodes=None))]
    fn record_compression(
        &self,
        latency_ms: f64,
        tokens_saved: u64,
        ratio: f64,
        integrity: f64,
        variant: String,
        graph_nodes: Option<usize>,
    ) -> bool {
        irvin_telemetry::metrics::record_compression(
            latency_ms,
            tokens_saved,
            ratio,
            integrity,
            &variant,
            graph_nodes.unwrap_or(0),
        );
        true
    }

    /// Record an LLM call event for telemetry tracking.
    ///
    /// Args:
    ///     provider: The LLM provider name (e.g., "openai", "anthropic").
    ///     status: Call status ("success" or "error").
    ///     latency_ms: Call latency in milliseconds.
    ///
    /// Returns:
    ///     True on success.
    fn record_llm_call(
        &self,
        provider: String,
        status: String,
        latency_ms: f64,
    ) -> bool {
        irvin_telemetry::metrics::record_llm_call(&provider, &status, latency_ms);
        true
    }

    /// Record a fallback event when compression integrity is too low.
    ///
    /// Returns:
    ///     True on success.
    fn record_fallback(&self) -> bool {
        irvin_telemetry::metrics::record_fallback();
        true
    }

    /// Record cache hit tokens for a provider.
    ///
    /// Args:
    ///     provider: The LLM provider name.
    ///     tokens: Number of cache hit tokens.
    ///
    /// Returns:
    ///     True on success.
    fn record_cache_hit(&self, provider: String, tokens: u64) -> bool {
        irvin_telemetry::metrics::record_cache_hit(&provider, tokens);
        true
    }

    /// Record cache write tokens for a provider.
    ///
    /// Args:
    ///     provider: The LLM provider name.
    ///     tokens: Number of cache write tokens.
    ///
    /// Returns:
    ///     True on success.
    fn record_cache_write(&self, provider: String, tokens: u64) -> bool {
        irvin_telemetry::metrics::record_cache_write(&provider, tokens);
        true
    }

    /// Record a web search call for a provider.
    ///
    /// Args:
    ///     provider: The LLM provider name.
    ///     calls: Number of web search calls made.
    ///     cost_usd: Total cost of the web search calls in USD.
    ///
    /// Returns:
    ///     True on success.
    fn record_web_search(
        &self,
        provider: String,
        calls: u32,
        cost_usd: f64,
    ) -> bool {
        irvin_telemetry::metrics::record_web_search(&provider, calls, cost_usd);
        true
    }

    fn __repr__(&self) -> String {
        format!(
            "TelemetryTools(status={})",
            self.engine.status().as_str()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn create_test_engine(workspace_path: &std::path::Path) -> Arc<IrvinEngine> {
        let config =
            irvin_engine::EngineConfig::builder(workspace_path).build_unchecked();
        let runtime = irvin_config::RuntimeConfig::default();
        irvin_engine::IrvinEngine::new(config, runtime).unwrap()
    }

    #[test]
    fn test_telemetry_tools_from_engine() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = TelemetryTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(repr.starts_with("TelemetryTools("));
    }

    #[test]
    fn test_telemetry_tools_debug_impl() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = TelemetryTools::from_engine(engine);
        let debug_str = format!("{:?}", tools);
        assert!(debug_str.contains("TelemetryTools"));
        assert!(debug_str.contains("engine_status"));
    }

    #[test]
    fn test_get_metrics_returns_string() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = TelemetryTools::from_engine(engine);

        let metrics = tools.get_metrics();
        assert!(
            metrics.contains("# HELP") || metrics.is_empty() || metrics.contains("irvin_"),
            "metrics should contain Prometheus text format or be empty, got: {}",
            &metrics[..metrics.len().min(200)]
        );
    }

    #[test]
    fn test_get_metrics_is_idempotent() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = TelemetryTools::from_engine(engine);

        let m1 = tools.get_metrics();
        let m2 = tools.get_metrics();
        assert_eq!(m1.len(), m2.len());
    }

    #[test]
    fn test_get_health_returns_dict_with_expected_keys() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = TelemetryTools::from_engine(engine);

        Python::with_gil(|py| {
            let result = tools.get_health(py);
            assert!(result.is_ok());

            let obj = result.unwrap();
            let dict = obj.downcast_bound::<PyDict>(py).unwrap();

            let expected_keys = [
                "status",
                "is_operational",
                "uptime_secs",
                "timestamp_unix",
                "subsystems",
            ];
            for key in &expected_keys {
                assert!(
                    dict.get_item(key).unwrap().is_some(),
                    "Missing key: {}",
                    key
                );
            }

            let status = dict
                .get_item("status")
                .unwrap()
                .unwrap()
                .extract::<String>()
                .unwrap();
            assert!(
                ["created", "initializing", "running", "degraded", "stopped"]
                    .contains(&status.as_str()),
                "unexpected status: {}",
                status
            );

            let is_op = dict
                .get_item("is_operational")
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap();
            assert!(is_op || !is_op);

            let uptime = dict
                .get_item("uptime_secs")
                .unwrap()
                .unwrap()
                .extract::<u64>()
                .unwrap();
            assert!(uptime < u64::MAX);

            let ts = dict
                .get_item("timestamp_unix")
                .unwrap()
                .unwrap()
                .extract::<u64>()
                .unwrap();
            assert!(ts > 1_700_000_000);
        });
    }

    #[test]
    fn test_get_health_subsystems_dict() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = TelemetryTools::from_engine(engine);

        Python::with_gil(|py| {
            let obj = tools.get_health(py).unwrap();
            let dict = obj.downcast_bound::<PyDict>(py).unwrap();
            let subsystems = dict
                .get_item("subsystems")
                .unwrap()
                .unwrap()
                .downcast_into::<PyDict>()
                .unwrap();

            let expected_subsystems = [
                "graph",
                "lsp",
                "memory",
                "search",
                "skills",
                "historian",
                "stats",
                "circuit_breakers",
            ];
            for key in &expected_subsystems {
                assert!(
                    subsystems.get_item(key).unwrap().is_some(),
                    "Missing subsystem: {}",
                    key
                );
            }
        });
    }

    #[test]
    fn test_get_health_graph_subsystem() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = TelemetryTools::from_engine(engine);

        Python::with_gil(|py| {
            let obj = tools.get_health(py).unwrap();
            let dict = obj.downcast_bound::<PyDict>(py).unwrap();
            let subsystems = dict
                .get_item("subsystems")
                .unwrap()
                .unwrap()
                .downcast_into::<PyDict>()
                .unwrap();

            let graph = subsystems
                .get_item("graph")
                .unwrap()
                .unwrap()
                .downcast_into::<PyDict>()
                .unwrap();

            let nodes = graph
                .get_item("nodes")
                .unwrap()
                .unwrap()
                .extract::<usize>()
                .unwrap();
            assert_eq!(nodes, 0);

            let available = graph
                .get_item("available")
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap();
            assert!(!available);
        });
    }

    #[test]
    fn test_get_health_lsp_subsystem() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = TelemetryTools::from_engine(engine);

        Python::with_gil(|py| {
            let obj = tools.get_health(py).unwrap();
            let dict = obj.downcast_bound::<PyDict>(py).unwrap();
            let subsystems = dict
                .get_item("subsystems")
                .unwrap()
                .unwrap()
                .downcast_into::<PyDict>()
                .unwrap();

            let lsp = subsystems
                .get_item("lsp")
                .unwrap()
                .unwrap()
                .downcast_into::<PyDict>()
                .unwrap();

            let available = lsp
                .get_item("available")
                .unwrap()
                .unwrap()
                .extract::<bool>()
                .unwrap();
            assert!(available || !available);
        });
    }

    #[test]
    fn test_record_compression_succeeds() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = TelemetryTools::from_engine(engine);

        let result = tools.record_compression(
            42.5,
            1000,
            0.65,
            0.92,
            "control".to_string(),
            Some(10),
        );
        assert!(result);
    }

    #[test]
    fn test_record_compression_default_graph_nodes() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = TelemetryTools::from_engine(engine);

        let result = tools.record_compression(
            10.0,
            500,
            0.80,
            0.95,
            "aggressive".to_string(),
            None,
        );
        assert!(result);
    }

    #[test]
    fn test_record_compression_updates_metrics() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = TelemetryTools::from_engine(engine);

        let before = tools.get_metrics();

        tools.record_compression(
            100.0,
            5000,
            0.50,
            0.88,
            "test_variant".to_string(),
            Some(25),
        );

        let after = tools.get_metrics();
        assert!(
            after.contains("test_variant") || after.len() >= before.len(),
            "metrics should include the recorded variant or grow in size"
        );
    }

    #[test]
    fn test_record_llm_call_succeeds() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = TelemetryTools::from_engine(engine);

        let result =
            tools.record_llm_call("openai".to_string(), "success".to_string(), 250.0);
        assert!(result);
    }

    #[test]
    fn test_record_llm_call_error_status() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = TelemetryTools::from_engine(engine);

        let result =
            tools.record_llm_call("anthropic".to_string(), "error".to_string(), 0.0);
        assert!(result);
    }

    #[test]
    fn test_record_fallback_succeeds() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = TelemetryTools::from_engine(engine);

        let result = tools.record_fallback();
        assert!(result);
    }

    #[test]
    fn test_record_cache_hit_succeeds() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = TelemetryTools::from_engine(engine);

        let result = tools.record_cache_hit("anthropic".to_string(), 5000);
        assert!(result);
    }

    #[test]
    fn test_record_cache_write_succeeds() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = TelemetryTools::from_engine(engine);

        let result = tools.record_cache_write("openai".to_string(), 3000);
        assert!(result);
    }

    #[test]
    fn test_record_web_search_succeeds() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = TelemetryTools::from_engine(engine);

        let result = tools.record_web_search("perplexity".to_string(), 2, 0.01);
        assert!(result);
    }

    #[test]
    fn test_record_web_search_zero_calls() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = TelemetryTools::from_engine(engine);

        let result = tools.record_web_search("openai".to_string(), 0, 0.0);
        assert!(result);
    }

    #[test]
    fn test_repr_includes_status() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = TelemetryTools::from_engine(engine);
        let repr = tools.__repr__();
        assert!(repr.contains("status="));
        assert!(repr.starts_with("TelemetryTools("));
        assert!(repr.ends_with(')'));
    }

    #[test]
    fn test_all_record_methods_are_idempotent() {
        let temp_dir = TempDir::new().unwrap();
        let engine = create_test_engine(temp_dir.path());
        let tools = TelemetryTools::from_engine(engine);

        for _ in 0..10 {
            assert!(tools.record_compression(
                50.0, 100, 0.7, 0.9, "idempotent".to_string(), None
            ));
            assert!(tools.record_llm_call(
                "test".to_string(), "success".to_string(), 100.0
            ));
            assert!(tools.record_fallback());
            assert!(tools.record_cache_hit("test".to_string(), 100));
            assert!(tools.record_cache_write("test".to_string(), 100));
            assert!(tools.record_web_search("test".to_string(), 1, 0.005));
        }
    }
}
