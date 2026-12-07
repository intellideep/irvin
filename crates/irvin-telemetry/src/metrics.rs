//! Prometheus metrics for Irvin SDK observability.
//!
//! This module owns every Prometheus metric emitted by the Irvin engine and
//! exposes a set of lock-free recording functions that any subsystem can call
//! from the hot path without measurable overhead. The metrics fall into four
//! families that together give a complete picture of a running engine: the
//! compression pipeline, the circuit breakers that protect the storage and
//! LLM layers, the LLM providers themselves, and the health of the auxiliary
//! subsystems such as LSP servers, the sandbox, the memory indexer, the code
//! graph and the search index. A smaller set of metrics tracks the risk
//! engine, the engram consolidation loop, the web-search and cache layers,
//! and the SQLite writer queue that backs the stats subsystem.
//!
//! Every metric is registered lazily through `once_cell::sync::Lazy` so the
//! first call that touches a given family pays the registration cost and
//! every subsequent call is a plain atomic operation on a Prometheus handle.
//! All recording functions accept plain values and string labels, never
//! Prometheus types, which keeps the call sites in the rest of the codebase
//! free of telemetry concerns. The `encode_metrics` function at the bottom
//! of the module is the single entry point used by the `/metrics` HTTP
//! handler to render the full metric set in the Prometheus text exposition
//! format.
//!
//! Thread safety is guaranteed by the Prometheus crate itself: counters,
//! gauges and histograms are internally sharded and safe to update from any
//! thread or async task. The functions in this module do not take locks of
//! their own, do not allocate on the hot path and are safe to call from
//! inside `spawn_blocking` tasks, from Tokio workers and from the
//! compression pipeline without any risk of contention beyond what
//! Prometheus already handles.

use once_cell::sync::Lazy;
use prometheus::{
    register_counter_vec, register_gauge_vec, register_histogram_vec, CounterVec, GaugeVec,
    HistogramVec,
};
use tracing::debug;

static COMPRESSION_REQUESTS: Lazy<CounterVec> = Lazy::new(|| {
    register_counter_vec!(
        "irvin_compression_requests_total",
        "Total number of compression requests processed",
        &["policy_variant"]
    )
    .expect("Failed to register irvin_compression_requests_total")
});

static COMPRESSION_LATENCY: Lazy<HistogramVec> = Lazy::new(|| {
    register_histogram_vec!(
        "irvin_compression_latency_ms",
        "Compression latency in milliseconds",
        &["policy_variant"],
        vec![
            1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0
        ]
    )
    .expect("Failed to register irvin_compression_latency_ms")
});

static TOKENS_SAVED: Lazy<CounterVec> = Lazy::new(|| {
    register_counter_vec!(
        "irvin_tokens_saved_total",
        "Total number of tokens saved by compression",
        &["policy_variant"]
    )
    .expect("Failed to register irvin_tokens_saved_total")
});

static COMPRESSION_RATIO: Lazy<HistogramVec> = Lazy::new(|| {
    register_histogram_vec!(
        "irvin_compression_ratio",
        "Compression ratio (compressed_tokens / original_tokens)",
        &["policy_variant"],
        vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    )
    .expect("Failed to register irvin_compression_ratio")
});

static INTEGRITY_SCORE: Lazy<HistogramVec> = Lazy::new(|| {
    register_histogram_vec!(
        "irvin_integrity_score",
        "Semantic integrity score after compression",
        &["policy_variant"],
        vec![0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 1.0]
    )
    .expect("Failed to register irvin_integrity_score")
});

static FALLBACKS: Lazy<CounterVec> = Lazy::new(|| {
    register_counter_vec!(
        "irvin_fallbacks_total",
        "Total number of fallback events triggered",
        &["reason"]
    )
    .expect("Failed to register irvin_fallbacks_total")
});

static GRAPH_NODES: Lazy<HistogramVec> = Lazy::new(|| {
    register_histogram_vec!(
        "irvin_graph_nodes_injected",
        "Number of graph nodes injected into context",
        &["policy_variant"],
        vec![0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    )
    .expect("Failed to register irvin_graph_nodes_injected")
});

static CB_TRANSITIONS: Lazy<CounterVec> = Lazy::new(|| {
    register_counter_vec!(
        "irvin_circuit_breaker_transitions_total",
        "Total state transitions per circuit breaker",
        &["circuit", "from_state", "to_state"]
    )
    .expect("Failed to register irvin_circuit_breaker_transitions_total")
});

static CB_STATE: Lazy<GaugeVec> = Lazy::new(|| {
    register_gauge_vec!(
        "irvin_circuit_breaker_state",
        "Current state (0=closed, 0.5=half_open, 1=open)",
        &["circuit"]
    )
    .expect("Failed to register irvin_circuit_breaker_state")
});

static LLM_CALLS: Lazy<CounterVec> = Lazy::new(|| {
    register_counter_vec!(
        "irvin_llm_calls_total",
        "Total LLM API calls",
        &["provider", "status"]
    )
    .expect("Failed to register irvin_llm_calls_total")
});

static LLM_LATENCY: Lazy<HistogramVec> = Lazy::new(|| {
    register_histogram_vec!(
        "irvin_llm_latency_ms",
        "LLM call latency in milliseconds",
        &["provider"],
        vec![100.0, 500.0, 1000.0, 2000.0, 5000.0, 10000.0, 30000.0]
    )
    .expect("Failed to register irvin_llm_latency_ms")
});

static LSP_HEALTH: Lazy<GaugeVec> = Lazy::new(|| {
    register_gauge_vec!(
        "irvin_lsp_health",
        "LSP server health status (0=unhealthy, 1=healthy)",
        &["language"]
    )
    .expect("Failed to register irvin_lsp_health")
});

static SANDBOX_HEALTH: Lazy<prometheus::Gauge> = Lazy::new(|| {
    prometheus::register_gauge!(
        "irvin_sandbox_available",
        "Sandbox availability (0=unavailable, 1=available)"
    )
    .expect("Failed to register irvin_sandbox_available")
});

static LLM_HEALTH: Lazy<prometheus::Gauge> = Lazy::new(|| {
    prometheus::register_gauge!(
        "irvin_llm_healthy",
        "LLM provider health (0=unhealthy, 1=healthy)"
    )
    .expect("Failed to register irvin_llm_healthy")
});

static MEMORY_ENTRIES: Lazy<prometheus::Gauge> = Lazy::new(|| {
    prometheus::register_gauge!(
        "irvin_memory_entries",
        "Number of entries in memory indexer"
    )
    .expect("Failed to register irvin_memory_entries")
});

static CODE_GRAPH_NODES: Lazy<prometheus::Gauge> = Lazy::new(|| {
    prometheus::register_gauge!(
        "irvin_code_graph_nodes",
        "Number of nodes in code graph"
    )
    .expect("Failed to register irvin_code_graph_nodes")
});

static SEARCH_INDEX_CHUNKS: Lazy<prometheus::Gauge> = Lazy::new(|| {
    prometheus::register_gauge!(
        "irvin_search_index_chunks",
        "Number of chunks in search index"
    )
    .expect("Failed to register irvin_search_index_chunks")
});

static RISK_ASSESSMENTS: Lazy<prometheus::CounterVec> = Lazy::new(|| {
    prometheus::register_counter_vec!(
        "irvin_risk_assessments_total",
        "Total number of risk assessments performed",
        &["tier"]
    )
    .expect("Failed to register irvin_risk_assessments_total")
});

static RISK_APPROVALS: Lazy<prometheus::CounterVec> = Lazy::new(|| {
    prometheus::register_counter_vec!(
        "irvin_risk_approvals_total",
        "Total number of risk approvals",
        &["channel"]
    )
    .expect("Failed to register irvin_risk_approvals_total")
});

static RISK_REJECTIONS: Lazy<prometheus::CounterVec> = Lazy::new(|| {
    prometheus::register_counter_vec!(
        "irvin_risk_rejections_total",
        "Total number of risk rejections",
        &["reason"]
    )
    .expect("Failed to register irvin_risk_rejections_total")
});

static BLAST_RADIUS: Lazy<prometheus::HistogramVec> = Lazy::new(|| {
    prometheus::register_histogram_vec!(
        "irvin_blast_radius",
        "Blast radius distribution",
        &["tier"],
        vec![1.0, 5.0, 10.0, 20.0, 50.0, 100.0]
    )
    .expect("Failed to register irvin_blast_radius")
});

static ENGRAM_LLM_SUMMARIES: Lazy<prometheus::CounterVec> = Lazy::new(|| {
    prometheus::register_counter_vec!(
        "irvin_engram_llm_summaries_total",
        "Total LLM-generated semantic summaries",
        &["status"]
    )
    .expect("Failed to register irvin_engram_llm_summaries_total")
});

static ENGRAM_SUMMARY_LATENCY: Lazy<prometheus::HistogramVec> = Lazy::new(|| {
    prometheus::register_histogram_vec!(
        "irvin_engram_summary_latency_ms",
        "LLM summary generation latency in milliseconds",
        &["status"],
        vec![50.0, 100.0, 500.0, 1000.0, 5000.0, 10000.0]
    )
    .expect("Failed to register irvin_engram_summary_latency_ms")
});

static WEB_SEARCH_CALLS: Lazy<prometheus::CounterVec> = Lazy::new(|| {
    prometheus::register_counter_vec!(
        "irvin_web_search_calls_total",
        "Total number of web search calls",
        &["provider"]
    )
    .expect("Failed to register irvin_web_search_calls_total")
});

static WEB_SEARCH_COST: Lazy<prometheus::CounterVec> = Lazy::new(|| {
    prometheus::register_counter_vec!(
        "irvin_web_search_cost_total",
        "Total cost of web search calls in USD",
        &["provider"]
    )
    .expect("Failed to register irvin_web_search_cost_total")
});

static CACHE_HIT_TOKENS: Lazy<prometheus::CounterVec> = Lazy::new(|| {
    prometheus::register_counter_vec!(
        "irvin_cache_hit_tokens_total",
        "Total tokens served from cache",
        &["provider"]
    )
    .expect("Failed to register irvin_cache_hit_tokens_total")
});

static CACHE_WRITE_TOKENS: Lazy<prometheus::CounterVec> = Lazy::new(|| {
    prometheus::register_counter_vec!(
        "irvin_cache_write_tokens_total",
        "Total tokens written to cache",
        &["provider"]
    )
    .expect("Failed to register irvin_cache_write_tokens_total")
});

static SQLITE_WRITER_QUEUE_DEPTH: Lazy<prometheus::IntGauge> = Lazy::new(|| {
    prometheus::register_int_gauge!(
        "irvin_sqlite_writer_queue_depth",
        "Current depth of the SQLite writer queue (pending writes)"
    )
    .expect("Failed to register irvin_sqlite_writer_queue_depth")
});

static SQLITE_READER_ACTIVE: Lazy<prometheus::IntGauge> = Lazy::new(|| {
    prometheus::register_int_gauge!(
        "irvin_sqlite_reader_active",
        "Number of active reader connections currently in use"
    )
    .expect("Failed to register irvin_sqlite_reader_active")
});

static STATS_BATCH_SIZE: Lazy<prometheus::Histogram> = Lazy::new(|| {
    prometheus::register_histogram!(
        "irvin_stats_batch_size",
        "Size of stats batches flushed to SQLite",
        vec![1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0]
    )
    .expect("Failed to register irvin_stats_batch_size")
});

static STATS_DROPPED_EVENTS: Lazy<prometheus::IntCounter> = Lazy::new(|| {
    prometheus::register_int_counter!(
        "irvin_stats_dropped_events",
        "Number of stats events dropped due to backpressure (channel full)"
    )
    .expect("Failed to register irvin_stats_dropped_events")
});

/// Record a risk assessment event, incrementing the assessment counter for
/// the given tier and observing the blast radius in the corresponding
/// histogram bucket.
pub fn record_risk_assessment(tier: &str, blast_radius: usize) {
    RISK_ASSESSMENTS.with_label_values(&[tier]).inc();
    BLAST_RADIUS
        .with_label_values(&[tier])
        .observe(blast_radius as f64);
}

/// Increment the risk approval counter for the given channel, which is
/// typically `interactive`, `auto` or `api`.
pub fn record_risk_approval(channel: &str) {
    RISK_APPROVALS.with_label_values(&[channel]).inc();
}

/// Increment the risk rejection counter for the given reason label.
pub fn record_risk_rejection(reason: &str) {
    RISK_REJECTIONS.with_label_values(&[reason]).inc();
}

/// Set the global LLM provider health gauge to `healthy`, where `1.0`
/// means the default provider is reachable and `0.0` means it is not.
pub fn record_llm_health(healthy: f64) {
    LLM_HEALTH.set(healthy);
}

/// Set the health gauge of the LSP server for `language` to `healthy`.
pub fn record_lsp_health(language: &str, healthy: f64) {
    LSP_HEALTH.with_label_values(&[language]).set(healthy);
}

/// Set the sandbox availability gauge to `available`, where `1.0` means
/// the kernel supports the required namespace and seccomp features.
pub fn record_sandbox_health(available: f64) {
    SANDBOX_HEALTH.set(available);
}

/// Set the memory indexer entry count gauge to `count`.
pub fn record_memory_entries(count: f64) {
    MEMORY_ENTRIES.set(count);
}

/// Set the code graph node count gauge to `count`.
pub fn record_code_graph_nodes(count: f64) {
    CODE_GRAPH_NODES.set(count);
}

/// Set the search index chunk count gauge to `count`.
pub fn record_search_index_chunks(count: f64) {
    SEARCH_INDEX_CHUNKS.set(count);
}

/// Set the current depth of the SQLite writer queue, reported by
/// `SqliteBackend` every time a write batch is queued or drained.
pub fn set_sqlite_writer_queue_depth(depth: i64) {
    SQLITE_WRITER_QUEUE_DEPTH.set(depth);
}

/// Set the number of active SQLite reader connections currently borrowed
/// from the reader pool.
pub fn set_sqlite_reader_active(count: i64) {
    SQLITE_READER_ACTIVE.set(count);
}

/// Observe the size of a stats batch that was just flushed to SQLite,
/// used by `UnifiedStatsManager` to track batch efficiency over time.
pub fn observe_stats_batch_size(size: usize) {
    STATS_BATCH_SIZE.observe(size as f64);
}

/// Increment the counter of stats events that were dropped because the
/// internal channel was full at the moment of the send.
pub fn increment_dropped_stats_events() {
    STATS_DROPPED_EVENTS.inc();
}

/// Record a complete compression event atomically across every metric in
/// the compression family. This is the primary telemetry entry point and
/// is called once per `CompressionPipeline::compress` invocation with the
/// latency in milliseconds, the number of tokens saved, the compression
/// ratio between zero and one, the semantic integrity score, the name of
/// the policy variant used for A/B routing, and the number of code graph
/// nodes that were injected into the ledger. The function is lock-free
/// and safe to call on the hot path.
pub fn record_compression(
    latency_ms: f64,
    tokens_saved: u64,
    ratio: f64,
    integrity: f64,
    policy_variant: &str,
    graph_nodes: usize,
) {
    let labels = [policy_variant];

    COMPRESSION_REQUESTS.with_label_values(&labels).inc();
    COMPRESSION_LATENCY
        .with_label_values(&labels)
        .observe(latency_ms);
    TOKENS_SAVED
        .with_label_values(&labels)
        .inc_by(tokens_saved as f64);
    COMPRESSION_RATIO.with_label_values(&labels).observe(ratio);
    INTEGRITY_SCORE.with_label_values(&labels).observe(integrity);
    GRAPH_NODES
        .with_label_values(&labels)
        .observe(graph_nodes as f64);

    debug!(
        "Recorded compression: latency={:.1}ms, saved={}, ratio={:.2}, integrity={:.3}, variant={}, graph={}",
        latency_ms, tokens_saved, ratio, integrity, policy_variant, graph_nodes
    );
}

/// Record a fallback event with the default `low_integrity` reason, which
/// is what the compression pipeline emits when the verifier returns a
/// score below the fallback threshold.
pub fn record_fallback() {
    record_fallback_with_reason("low_integrity");
}

/// Record a fallback event with a caller-supplied reason label such as
/// `timeout`, `error` or `low_integrity`. The reason is stored as a
/// Prometheus label so the operator can group fallbacks by cause.
pub fn record_fallback_with_reason(reason: &str) {
    FALLBACKS.with_label_values(&[reason]).inc();
    debug!("Recorded fallback: reason={}", reason);
}

/// Record a circuit breaker state transition, incrementing the counter
/// for the `(circuit, from, to)` label triple.
pub fn record_cb_transition(circuit: &str, from: &str, to: &str) {
    CB_TRANSITIONS
        .with_label_values(&[circuit, from, to])
        .inc();
    debug!(
        "Circuit breaker transition: {} from {} to {}",
        circuit, from, to
    );
}

/// Set the current state gauge of a circuit breaker. The value follows
/// the convention `0.0` for closed, `0.5` for half-open and `1.0` for
/// open so that a single Prometheus alert can fire when any breaker
/// crosses the half-open threshold.
pub fn set_cb_state(circuit: &str, value: f64) {
    CB_STATE.with_label_values(&[circuit]).set(value);
}

/// Record an LLM API call, incrementing the call counter for the
/// `(provider, status)` label pair and, when `latency_ms` is strictly
/// positive, observing the latency in the provider histogram.
pub fn record_llm_call(provider: &str, status: &str, latency_ms: f64) {
    LLM_CALLS.with_label_values(&[provider, status]).inc();
    if latency_ms > 0.0 {
        LLM_LATENCY.with_label_values(&[provider]).observe(latency_ms);
    }
    debug!(
        "LLM call: provider={}, status={}, latency={:.1}ms",
        provider, status, latency_ms
    );
}

/// Record a batch of web search calls for a given provider, incrementing
/// both the call counter and the USD cost counter by the supplied
/// amounts.
pub fn record_web_search(provider: &str, calls: u32, cost_usd: f64) {
    WEB_SEARCH_CALLS
        .with_label_values(&[provider])
        .inc_by(calls as f64);
    WEB_SEARCH_COST
        .with_label_values(&[provider])
        .inc_by(cost_usd);
    debug!(
        "Web search: provider={}, calls={}, cost=${:.4}",
        provider, calls, cost_usd
    );
}

/// Record the number of prompt tokens served from the provider cache
/// during a single LLM call.
pub fn record_cache_hit(provider: &str, tokens: u64) {
    CACHE_HIT_TOKENS
        .with_label_values(&[provider])
        .inc_by(tokens as f64);
    debug!("Cache hit: provider={}, tokens={}", provider, tokens);
}

/// Record the number of prompt tokens written into the provider cache
/// during a single LLM call.
pub fn record_cache_write(provider: &str, tokens: u64) {
    CACHE_WRITE_TOKENS
        .with_label_values(&[provider])
        .inc_by(tokens as f64);
    debug!("Cache write: provider={}, tokens={}", provider, tokens);
}

/// Record an engram semantic summary generation event, incrementing the
/// counter for the given status label and observing the wall-clock
/// latency in the corresponding histogram.
pub fn record_engram_summary(status: &str, latency: std::time::Duration) {
    let latency_ms = latency.as_millis() as f64;
    ENGRAM_LLM_SUMMARIES.with_label_values(&[status]).inc();
    ENGRAM_SUMMARY_LATENCY
        .with_label_values(&[status])
        .observe(latency_ms);
    debug!(
        "Engram summary: status={}, latency={:.1}ms",
        status, latency_ms
    );
}

/// Encode every registered metric in the Prometheus text exposition
/// format. This is the function called by the `/metrics` HTTP handler
/// exposed through `HealthServer`.
#[must_use]
pub fn encode_metrics() -> String {
    use prometheus::Encoder;
    let encoder = prometheus::TextEncoder::new();
    let metric_families = prometheus::gather();
    let mut buffer = Vec::new();
    encoder
        .encode(&metric_families, &mut buffer)
        .expect("Failed to encode metrics");
    String::from_utf8(buffer).expect("Metrics contain invalid UTF-8")
}

/// Reset every registered metric back to its initial state. This
/// function exists exclusively for the test suite and is gated behind
/// `#[cfg(test)]` so it cannot be accidentally called from production
/// code, where resetting a counter would silently corrupt the time
/// series stored by Prometheus.
#[cfg(test)]
pub fn reset_metrics() {
    COMPRESSION_REQUESTS.reset();
    COMPRESSION_LATENCY.reset();
    TOKENS_SAVED.reset();
    COMPRESSION_RATIO.reset();
    INTEGRITY_SCORE.reset();
    FALLBACKS.reset();
    GRAPH_NODES.reset();
    CB_TRANSITIONS.reset();
    CB_STATE.reset();
    LLM_CALLS.reset();
    LLM_LATENCY.reset();
    WEB_SEARCH_CALLS.reset();
    WEB_SEARCH_COST.reset();
    CACHE_HIT_TOKENS.reset();
    CACHE_WRITE_TOKENS.reset();
    ENGRAM_LLM_SUMMARIES.reset();
    ENGRAM_SUMMARY_LATENCY.reset();
    LSP_HEALTH.reset();
    RISK_ASSESSMENTS.reset();
    RISK_APPROVALS.reset();
    RISK_REJECTIONS.reset();
    BLAST_RADIUS.reset();
    SANDBOX_HEALTH.set(0.0);
    LLM_HEALTH.set(0.0);
    MEMORY_ENTRIES.set(0.0);
    CODE_GRAPH_NODES.set(0.0);
    SEARCH_INDEX_CHUNKS.set(0.0);
    SQLITE_WRITER_QUEUE_DEPTH.set(0);
    SQLITE_READER_ACTIVE.set(0);
    STATS_DROPPED_EVENTS.reset();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use irvin_core::traits::StorageMetricsSink;
    #[cfg(feature = "circuit-breaker")]
    use irvin_core::circuit_breaker::CircuitBreakerMetricsSink;

    fn setup() {
        reset_metrics();
    }

    #[test]
    fn record_compression_populates_all_six_metrics() {
        setup();
        record_compression(15.5, 1500, 0.65, 0.92, "control", 12);

        let output = encode_metrics();
        assert!(output.contains("irvin_compression_requests_total"));
        assert!(output.contains("irvin_compression_latency_ms"));
        assert!(output.contains("irvin_tokens_saved_total"));
        assert!(output.contains("irvin_compression_ratio"));
        assert!(output.contains("irvin_integrity_score"));
        assert!(output.contains("irvin_graph_nodes_injected"));
        assert!(output.contains("control"));
    }

    #[test]
    fn record_compression_accumulates_counter_across_calls() {
        setup();
        record_compression(10.0, 100, 0.5, 0.9, "variant_a", 5);
        record_compression(12.0, 200, 0.6, 0.95, "variant_a", 7);

        let output = encode_metrics();
        assert!(
            output.contains("variant_a"),
            "variant label must survive across calls"
        );
        // The tokens_saved counter must reflect the sum (300), not the last value.
        assert!(
            output.contains("300"),
            "counter must accumulate: output did not contain '300':\n{}",
            output
        );
    }

    #[test]
    fn record_fallback_uses_default_reason_label() {
        setup();
        record_fallback();
        let output = encode_metrics();
        assert!(output.contains("irvin_fallbacks_total"));
        assert!(output.contains("low_integrity"));
    }

    #[test]
    fn record_fallback_with_reason_stores_custom_label() {
        setup();
        record_fallback_with_reason("timeout");
        let output = encode_metrics();
        assert!(output.contains("timeout"));
    }

    #[test]
    fn encode_metrics_emits_help_and_type_headers() {
        setup();
        record_compression(10.0, 100, 0.5, 0.9, "test", 5);
        let output = encode_metrics();

        assert!(output.contains("# HELP"));
        assert!(output.contains("# TYPE"));
        assert!(output.contains("irvin_"));
    }

    #[test]
    fn multiple_policy_variants_coexist_in_output() {
        setup();
        record_compression(10.0, 100, 0.5, 0.9, "variant_a", 5);
        record_compression(12.0, 120, 0.6, 0.95, "variant_b", 7);

        let output = encode_metrics();
        assert!(output.contains("variant_a"));
        assert!(output.contains("variant_b"));
    }

    #[test]
    fn record_cb_transition_emits_three_label_counter() {
        setup();
        record_cb_transition("llm-openai", "closed", "open");
        let output = encode_metrics();
        assert!(output.contains("irvin_circuit_breaker_transitions_total"));
        assert!(output.contains("llm-openai"));
        assert!(output.contains("closed"));
        assert!(output.contains("open"));
    }

    #[test]
    fn set_cb_state_tracks_multiple_circuits_independently() {
        setup();
        set_cb_state("redis-read", 0.0);
        set_cb_state("llm-anthropic", 1.0);
        let output = encode_metrics();
        assert!(output.contains("irvin_circuit_breaker_state"));
        assert!(output.contains("redis-read"));
        assert!(output.contains("llm-anthropic"));
    }

    #[test]
    fn gauge_overwrite_replaces_previous_value() {
        setup();
        set_cb_state("redis-read", 0.0);
        set_cb_state("redis-read", 1.0);
        let output = encode_metrics();
        // The gauge line for redis-read must carry the value 1, not 0.
        let gauge_line = output
            .lines()
            .find(|l| l.contains("irvin_circuit_breaker_state") && l.contains("redis-read"))
            .expect("gauge line for redis-read must be present");
        assert!(
            gauge_line.ends_with(" 1"),
            "gauge must reflect the latest set value, got: {}",
            gauge_line
        );
    }

    #[test]
    fn record_llm_call_emits_counter_and_conditional_latency() {
        setup();
        record_llm_call("openai", "success", 1500.0);
        record_llm_call("anthropic", "error", 3000.0);
        record_llm_call("openai", "cb_open", 0.0);

        let output = encode_metrics();
        assert!(output.contains("irvin_llm_calls_total"));
        assert!(output.contains("irvin_llm_latency_ms"));
        assert!(output.contains("success"));
        assert!(output.contains("error"));
        assert!(output.contains("cb_open"));
    }

    #[test]
    fn record_llm_call_skips_latency_when_zero() {
        setup();
        record_llm_call("deepseek", "cb_open", 0.0);

        let output = encode_metrics();
        // The counter must exist but the latency histogram must not have
        // a deepseek observation yet.
        assert!(output.contains("irvin_llm_calls_total"));
        let latency_lines: Vec<&str> = output
            .lines()
            .filter(|l| l.starts_with("irvin_llm_latency_ms") && l.contains("deepseek"))
            .collect();
        assert!(
            latency_lines.is_empty(),
            "zero-latency calls must not produce histogram observations, got: {:?}",
            latency_lines
        );
    }

    #[test]
    fn record_risk_assessment_increments_counter_and_observes_blast_radius() {
        setup();
        record_risk_assessment("high", 42);
        record_risk_assessment("critical", 120);

        let output = encode_metrics();
        assert!(output.contains("irvin_risk_assessments_total"));
        assert!(output.contains("irvin_blast_radius"));
        assert!(output.contains("high"));
        assert!(output.contains("critical"));
    }

    #[test]
    fn record_risk_approval_and_rejection_use_distinct_counters() {
        setup();
        record_risk_approval("interactive");
        record_risk_approval("api");
        record_risk_rejection("policy_violation");
        record_risk_rejection("blast_radius");

        let output = encode_metrics();
        assert!(output.contains("irvin_risk_approvals_total"));
        assert!(output.contains("irvin_risk_rejections_total"));
        assert!(output.contains("interactive"));
        assert!(output.contains("api"));
        assert!(output.contains("policy_violation"));
        assert!(output.contains("blast_radius"));
    }

    #[test]
    fn health_gauges_are_independently_settable() {
        setup();
        record_llm_health(1.0);
        record_lsp_health("rust", 1.0);
        record_lsp_health("python", 0.0);
        record_sandbox_health(1.0);
        record_memory_entries(42.0);
        record_code_graph_nodes(128.0);
        record_search_index_chunks(256.0);

        let output = encode_metrics();
        assert!(output.contains("irvin_llm_healthy"));
        assert!(output.contains("irvin_lsp_health"));
        assert!(output.contains("irvin_sandbox_available"));
        assert!(output.contains("irvin_memory_entries"));
        assert!(output.contains("irvin_code_graph_nodes"));
        assert!(output.contains("irvin_search_index_chunks"));
        assert!(output.contains("rust"));
        assert!(output.contains("python"));
    }

    #[test]
    fn sqlite_metrics_expose_queue_depth_and_reader_count() {
        setup();
        set_sqlite_writer_queue_depth(7);
        set_sqlite_reader_active(3);
        observe_stats_batch_size(42);
        increment_dropped_stats_events();
        increment_dropped_stats_events();

        let output = encode_metrics();
        assert!(output.contains("irvin_sqlite_writer_queue_depth"));
        assert!(output.contains("irvin_sqlite_reader_active"));
        assert!(output.contains("irvin_stats_batch_size"));
        assert!(output.contains("irvin_stats_dropped_events"));

        let dropped_line = output
            .lines()
            .find(|l| l.starts_with("irvin_stats_dropped_events"))
            .expect("dropped counter must be present");
        assert!(
            dropped_line.ends_with(" 2"),
            "dropped counter must accumulate to 2, got: {}",
            dropped_line
        );
    }

    #[test]
    fn web_search_records_calls_and_cost_separately() {
        setup();
        record_web_search("openai", 3, 0.015);
        record_web_search("google", 1, 0.004);

        let output = encode_metrics();
        assert!(output.contains("irvin_web_search_calls_total"));
        assert!(output.contains("irvin_web_search_cost_total"));
        assert!(output.contains("openai"));
        assert!(output.contains("google"));
    }

    #[test]
    fn cache_metrics_track_hits_and_writes_independently() {
        setup();
        record_cache_hit("anthropic", 500);
        record_cache_write("anthropic", 1200);
        record_cache_hit("openai", 300);

        let output = encode_metrics();
        assert!(output.contains("irvin_cache_hit_tokens_total"));
        assert!(output.contains("irvin_cache_write_tokens_total"));
        assert!(output.contains("anthropic"));
        assert!(output.contains("openai"));
    }

    #[test]
    fn engram_summary_records_status_and_latency() {
        setup();
        record_engram_summary("success", std::time::Duration::from_millis(450));
        record_engram_summary("fallback", std::time::Duration::from_millis(1200));
        record_engram_summary("timeout", std::time::Duration::from_millis(10_000));

        let output = encode_metrics();
        assert!(output.contains("irvin_engram_llm_summaries_total"));
        assert!(output.contains("irvin_engram_summary_latency_ms"));
        assert!(output.contains("success"));
        assert!(output.contains("fallback"));
        assert!(output.contains("timeout"));
    }

    #[test]
    fn prometheus_storage_metrics_adapter_delegates_to_statics() {
        setup();
        let adapter = PrometheusStorageMetrics::new();
        use irvin_core::traits::StorageMetricsSink;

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
    fn prometheus_storage_metrics_default_matches_new() {
        let a = PrometheusStorageMetrics::new();
        let b = PrometheusStorageMetrics::default();
        assert_eq!(std::mem::size_of_val(&a), std::mem::size_of_val(&b));
    }

    #[cfg(feature = "circuit-breaker")]
    #[test]
    fn prometheus_cb_metrics_adapter_delegates_to_statics() {
        setup();
        let adapter = PrometheusCircuitBreakerMetrics;
        use irvin_core::circuit_breaker::CircuitBreakerMetricsSink;

        adapter.record_transition("redis-read", "closed", "open");
        adapter.set_state("redis-read", 1.0);

        let output = encode_metrics();
        assert!(output.contains("irvin_circuit_breaker_transitions_total"));
        assert!(output.contains("irvin_circuit_breaker_state"));
        assert!(output.contains("redis-read"));
    }

    #[test]
    fn histogram_observations_are_all_recorded() {
        setup();
        for i in 0..10 {
            record_compression(
                10.0 + i as f64,
                100,
                0.5,
                0.9,
                "histogram-test",
                5,
            );
        }
        let output = encode_metrics();
        // The request counter for this variant must be exactly 10.
        let counter_line = output
            .lines()
            .find(|l| {
                l.contains("irvin_compression_requests_total")
                    && l.contains("histogram-test")
            })
            .expect("counter line must be present");
        assert!(
            counter_line.ends_with(" 10"),
            "counter must accumulate all 10 observations, got: {}",
            counter_line
        );
    }

    #[test]
    fn reset_metrics_clears_counters_and_gauges() {
        record_compression(10.0, 100, 0.5, 0.9, "reset-test", 5);
        set_cb_state("reset-test", 1.0);
        record_llm_health(1.0);
        increment_dropped_stats_events();

        reset_metrics();

        let output = encode_metrics();
        let dropped_line = output
            .lines()
            .find(|l| l.starts_with("irvin_stats_dropped_events"))
            .expect("dropped counter must still be registered");
        assert!(
            dropped_line.ends_with(" 0"),
            "reset must zero the dropped counter, got: {}",
            dropped_line
        );
    }


    #[test]
    fn test_record_risk_metrics() {
        reset_metrics();
        record_risk_assessment("high", 50);
        record_risk_approval("slack");
        record_risk_rejection("policy_violation");
        let output = encode_metrics();
        assert!(output.contains("irvin_risk_assessments_total"));
        assert!(output.contains("irvin_risk_approvals_total"));
        assert!(output.contains("irvin_risk_rejections_total"));
        assert!(output.contains("irvin_blast_radius"));
    }

    #[test]
    fn test_record_health_metrics() {
        reset_metrics();
        record_llm_health(1.0);
        record_lsp_health("rust", 1.0);
        record_sandbox_health(1.0);
        let output = encode_metrics();
        assert!(output.contains("irvin_llm_healthy 1"));
        assert!(output.contains("irvin_lsp_health"));
        assert!(output.contains("irvin_sandbox_available 1"));
    }

    #[test]
    fn test_record_storage_metrics() {
        reset_metrics();
        record_memory_entries(100.0);
        record_code_graph_nodes(500.0);
        record_search_index_chunks(1000.0);
        let output = encode_metrics();
        assert!(output.contains("irvin_memory_entries 100"));
        assert!(output.contains("irvin_code_graph_nodes 500"));
        assert!(output.contains("irvin_search_index_chunks 1000"));
    }

    #[test]
    fn test_record_sqlite_metrics() {
        reset_metrics();
        set_sqlite_writer_queue_depth(10);
        set_sqlite_reader_active(5);
        observe_stats_batch_size(50);
        increment_dropped_stats_events();
        let output = encode_metrics();
        assert!(output.contains("irvin_sqlite_writer_queue_depth 10"));
        assert!(output.contains("irvin_sqlite_reader_active 5"));
        assert!(output.contains("irvin_stats_batch_size"));
        assert!(output.contains("irvin_stats_dropped_events"));
    }

    #[test]
    fn test_record_compression_and_fallback() {
        reset_metrics();
        record_compression(150.5, 200, 0.75, 0.95, "aggressive", 10);
        record_fallback();
        record_fallback_with_reason("timeout");
        let output = encode_metrics();
        assert!(output.contains("irvin_compression_requests_total"));
        assert!(output.contains("irvin_compression_latency_ms"));
        assert!(output.contains("irvin_tokens_saved_total"));
        assert!(output.contains("irvin_compression_ratio"));
        assert!(output.contains("irvin_integrity_score"));
        assert!(output.contains("irvin_graph_nodes_injected"));
        assert!(output.contains("irvin_fallbacks_total"));
    }

    #[test]
    fn test_record_cb_and_llm_metrics() {
        reset_metrics();
        record_cb_transition("llm_api", "closed", "open");
        set_cb_state("llm_api", 1.0);
        record_llm_call("openai", "success", 450.0);
        record_llm_call("openai", "error", 0.0); // latency 0 no debe registrar histograma
        let output = encode_metrics();
        assert!(output.contains("irvin_circuit_breaker_transitions_total"));
        assert!(output.contains("irvin_circuit_breaker_state"));
        assert!(output.contains("irvin_llm_calls_total"));
        assert!(output.contains("irvin_llm_latency_ms"));
    }

    #[test]
    fn test_record_web_and_cache_metrics() {
        reset_metrics();
        record_web_search("tavily", 5, 0.015);
        record_cache_hit("redis", 1500);
        record_cache_write("redis", 2000);
        let output = encode_metrics();
        assert!(output.contains("irvin_web_search_calls_total"));
        assert!(output.contains("irvin_web_search_cost_total"));
        assert!(output.contains("irvin_cache_hit_tokens_total"));
        assert!(output.contains("irvin_cache_write_tokens_total"));
    }

    #[test]
    fn test_record_engram_summary() {
        reset_metrics();
        record_engram_summary("success", Duration::from_millis(250));
        let output = encode_metrics();
        assert!(output.contains("irvin_engram_llm_summaries_total"));
        assert!(output.contains("irvin_engram_summary_latency_ms"));
    }

    #[test]
    fn test_prometheus_storage_metrics_sink() {
        reset_metrics();
        let sink = PrometheusStorageMetrics::new();
        let _default_sink = PrometheusStorageMetrics::default();
        sink.set_reader_active(10);
        sink.set_writer_queue_depth(20);
        sink.observe_batch_size(100);
        sink.increment_dropped_events();
        let output = encode_metrics();
        assert!(output.contains("irvin_sqlite_reader_active 10"));
        assert!(output.contains("irvin_sqlite_writer_queue_depth 20"));
    }

    #[cfg(feature = "circuit-breaker")]
    #[test]
    fn test_prometheus_cb_metrics_sink() {
        reset_metrics();
        let sink = PrometheusCircuitBreakerMetrics;
        sink.record_transition("test_cb", "closed", "half_open");
        sink.set_state("test_cb", 0.5);
        let output = encode_metrics();
        assert!(output.contains("irvin_circuit_breaker_transitions_total"));
        assert!(output.contains("irvin_circuit_breaker_state"));
    }

    #[cfg(test)]
    mod coverage_tests {
        use super::*;

        #[test]
        fn record_risk_functions_emit_metrics() {
            reset_metrics();
            record_risk_assessment("tier-1", 10);
            record_risk_approval("slack");
            record_risk_rejection("policy_violation");

            let output = encode_metrics();
            assert!(output.contains("irvin_risk_assessments_total"));
            assert!(output.contains("irvin_risk_approvals_total"));
            assert!(output.contains("irvin_risk_rejections_total"));
            assert!(output.contains("irvin_blast_radius"));
        }

        #[test]
        fn health_gauges_are_set_correctly() {
            record_llm_health(1.0);
            record_lsp_health("rust", 1.0);
            record_sandbox_health(0.0);
            record_memory_entries(42.0);
            record_code_graph_nodes(100.0);
            record_search_index_chunks(25.0);

            let output = encode_metrics();
            assert!(output.contains("irvin_llm_healthy 1"));
            assert!(output.contains("irvin_lsp_health"));
            assert!(output.contains("irvin_sandbox_available 0"));
            assert!(output.contains("irvin_memory_entries 42"));
            assert!(output.contains("irvin_code_graph_nodes 100"));
            assert!(output.contains("irvin_search_index_chunks 25"));
        }

        #[test]
        fn sqlite_and_stats_metrics_work() {
            set_sqlite_writer_queue_depth(5);
            set_sqlite_reader_active(3);
            observe_stats_batch_size(50);
            increment_dropped_stats_events();
            increment_dropped_stats_events();

            let output = encode_metrics();
            assert!(output.contains("irvin_sqlite_writer_queue_depth 5"));
            assert!(output.contains("irvin_sqlite_reader_active 3"));
            assert!(output.contains("irvin_stats_batch_size"));
            assert!(output.contains("irvin_stats_dropped_events 2"));
        }

        #[test]
        fn record_fallback_without_reason_uses_default() {
            reset_metrics();
            record_fallback();
            let output = encode_metrics();
            assert!(output.contains("irvin_fallbacks_total"));
            assert!(output.contains("low_integrity"));
        }

        #[test]
        fn record_engram_summary_emits_counter_and_histogram() {
            reset_metrics();
            record_engram_summary("success", std::time::Duration::from_millis(250));
            record_engram_summary("failure", std::time::Duration::from_millis(1000));

            let output = encode_metrics();
            assert!(output.contains("irvin_engram_llm_summaries_total"));
            assert!(output.contains("irvin_engram_summary_latency_ms"));
        }

        #[test]
        fn prometheus_storage_metrics_default_trait_works() {
            let sink: Box<dyn irvin_core::traits::StorageMetricsSink> =
                Box::new(PrometheusStorageMetrics::default());
            sink.set_reader_active(2);
            sink.set_writer_queue_depth(7);
            sink.observe_batch_size(10);
            sink.increment_dropped_events();
        }

        #[cfg(feature = "circuit-breaker")]
        #[test]
        fn prometheus_circuit_breaker_metrics_sink_works() {
            let sink = PrometheusCircuitBreakerMetrics;
            sink.record_transition("svc", "Closed", "Open");
            sink.set_state("svc", 1.0);

            let output = encode_metrics();
            assert!(output.contains("irvin_circuit_breaker_transitions_total"));
            assert!(output.contains("irvin_circuit_breaker_state"));
        }

        #[test]
        fn record_cache_operations_emit_counters() {
            reset_metrics();
            record_cache_hit("anthropic", 500);
            record_cache_write("anthropic", 1000);

            let output = encode_metrics();
            assert!(output.contains("irvin_cache_hit_tokens_total"));
            assert!(output.contains("irvin_cache_write_tokens_total"));
        }
    }

    #[cfg(test)]
    mod additional_metrics_tests {
        use super::*;
        use std::time::Duration;

        #[test]
        fn test_record_risk_assessment() {
            reset_metrics();
            record_risk_assessment("tier1", 15);
            let out = encode_metrics();
            assert!(out.contains("irvin_risk_assessments_total{tier=\"tier1\"} 1"));
            assert!(out.contains("irvin_blast_radius_bucket{tier=\"tier1\""));
        }

        #[test]
        fn test_record_risk_approval() {
            reset_metrics();
            record_risk_approval("slack");
            record_risk_approval("slack");
            let out = encode_metrics();
            assert!(out.contains("irvin_risk_approvals_total{channel=\"slack\"} 2"));
        }

        #[test]
        fn test_record_risk_rejection() {
            reset_metrics();
            record_risk_rejection("policy_violation");
            let out = encode_metrics();
            assert!(out.contains("irvin_risk_rejections_total{reason=\"policy_violation\"} 1"));
        }

        #[test]
        fn test_record_llm_health() {
            reset_metrics();
            record_llm_health(1.0);
            let out = encode_metrics();
            assert!(out.contains("irvin_llm_healthy 1"));
        }

        #[test]
        fn test_record_lsp_health() {
            reset_metrics();
            record_lsp_health("rust", 1.0);
            record_lsp_health("python", 0.0);
            let out = encode_metrics();
            assert!(out.contains("irvin_lsp_health{language=\"rust\"} 1"));
            assert!(out.contains("irvin_lsp_health{language=\"python\"} 0"));
        }

        #[test]
        fn test_record_sandbox_health() {
            reset_metrics();
            record_sandbox_health(1.0);
            let out = encode_metrics();
            assert!(out.contains("irvin_sandbox_available 1"));
        }

        #[test]
        fn test_record_memory_entries() {
            reset_metrics();
            record_memory_entries(42.0);
            let out = encode_metrics();
            assert!(out.contains("irvin_memory_entries 42"));
        }

        #[test]
        fn test_record_code_graph_nodes() {
            reset_metrics();
            record_code_graph_nodes(128.0);
            let out = encode_metrics();
            assert!(out.contains("irvin_code_graph_nodes 128"));
        }

        #[test]
        fn test_record_search_index_chunks() {
            reset_metrics();
            record_search_index_chunks(256.0);
            let out = encode_metrics();
            assert!(out.contains("irvin_search_index_chunks 256"));
        }

        #[test]
        fn test_sqlite_writer_queue_depth() {
            reset_metrics();
            set_sqlite_writer_queue_depth(7);
            let out = encode_metrics();
            assert!(out.contains("irvin_sqlite_writer_queue_depth 7"));
        }

        #[test]
        fn test_sqlite_reader_active() {
            reset_metrics();
            set_sqlite_reader_active(3);
            let out = encode_metrics();
            assert!(out.contains("irvin_sqlite_reader_active 3"));
        }

        #[test]
        fn test_observe_stats_batch_size() {
            reset_metrics();
            observe_stats_batch_size(50);
            let out = encode_metrics();
            assert!(out.contains("irvin_stats_batch_size_bucket"));
            assert!(out.contains("irvin_stats_batch_size_count 1"));
        }

        #[test]
        fn test_increment_dropped_stats_events() {
            reset_metrics();
            increment_dropped_stats_events();
            increment_dropped_stats_events();
            increment_dropped_stats_events();
            let out = encode_metrics();
            assert!(out.contains("irvin_stats_dropped_events 3"));
        }

        #[test]
        fn test_record_web_search() {
            reset_metrics();
            record_web_search("tavily", 5, 0.0125);
            let out = encode_metrics();
            assert!(out.contains("irvin_web_search_calls_total{provider=\"tavily\"} 5"));
            assert!(out.contains("irvin_web_search_cost_total{provider=\"tavily\"} 0.0125"));
        }

        #[test]
        fn test_record_cache_hit() {
            reset_metrics();
            record_cache_hit("anthropic", 1500);
            let out = encode_metrics();
            assert!(out.contains("irvin_cache_hit_tokens_total{provider=\"anthropic\"} 1500"));
        }

        #[test]
        fn test_record_cache_write() {
            reset_metrics();
            record_cache_write("openai", 2000);
            let out = encode_metrics();
            assert!(out.contains("irvin_cache_write_tokens_total{provider=\"openai\"} 2000"));
        }

        #[test]
        fn test_record_engram_summary() {
            reset_metrics();
            record_engram_summary("success", Duration::from_millis(250));
            let out = encode_metrics();
            assert!(out.contains("irvin_engram_llm_summaries_total{status=\"success\"} 1"));
            assert!(out.contains("irvin_engram_summary_latency_ms_count{status=\"success\"} 1"));
        }

        #[test]
        fn test_record_fallback_default_reason() {
            reset_metrics();
            record_fallback();
            let out = encode_metrics();
            assert!(out.contains("irvin_fallbacks_total{reason=\"low_integrity\"} 1"));
        }

        #[test]
        fn test_record_llm_call_zero_latency_skips_histogram() {
            reset_metrics();
            record_llm_call("anthropic", "error", 0.0);
            let out = encode_metrics();
            assert!(out.contains("irvin_llm_calls_total{provider=\"anthropic\",status=\"error\"} 1"));
            assert!(!out.contains("irvin_llm_latency_ms_count{provider=\"anthropic\"}"));
        }

        #[test]
        fn test_record_llm_call_with_latency() {
            reset_metrics();
            record_llm_call("openai", "success", 1250.5);
            let out = encode_metrics();
            assert!(out.contains("irvin_llm_calls_total{provider=\"openai\",status=\"success\"} 1"));
            assert!(out.contains("irvin_llm_latency_ms_count{provider=\"openai\"} 1"));
        }

        #[test]
        fn test_prometheus_storage_metrics_trait_impl() {
            reset_metrics();
            let sink = PrometheusStorageMetrics::new();
            use irvin_core::traits::StorageMetricsSink;
            sink.set_reader_active(4);
            sink.set_writer_queue_depth(10);
            sink.observe_batch_size(25);
            sink.increment_dropped_events();
            let out = encode_metrics();
            assert!(out.contains("irvin_sqlite_reader_active 4"));
            assert!(out.contains("irvin_sqlite_writer_queue_depth 10"));
            assert!(out.contains("irvin_stats_dropped_events"));
            assert!(
                out.contains("irvin_stats_batch_size_bucket"),
                "Histogram bucket should be present in the output"
            );
            assert!(
                out.contains("irvin_stats_batch_size_count"),
                "Histogram count should be present in the output"
            );
            assert!(
                out.contains("irvin_stats_batch_size_sum"),
                "Histogram sum should be present in the output"
            );
        }

        #[test]
        fn test_prometheus_storage_metrics_default() {
            let _sink = PrometheusStorageMetrics::default();
        }

        #[cfg(feature = "circuit-breaker")]
        #[test]
        fn test_prometheus_circuit_breaker_metrics_trait() {
            reset_metrics();
            let sink = PrometheusCircuitBreakerMetrics;
            use irvin_core::circuit_breaker::CircuitBreakerMetricsSink;
            sink.record_transition("test-circuit", "Closed", "Open");
            sink.set_state("test-circuit", 1.0);
            let out = encode_metrics();
            assert!(out.contains(
                "irvin_circuit_breaker_transitions_total{circuit=\"test-circuit\",from_state=\"Closed\",to_state=\"Open\"} 1"
            ));
            assert!(out.contains("irvin_circuit_breaker_state{circuit=\"test-circuit\"} 1"));
        }
    }
}

/// Prometheus-backed implementation of `StorageMetricsSink`.
///
/// This adapter bridges the dependency-inverted metrics interface defined
/// in `irvin_core::traits` to the concrete Prometheus metrics registered
/// in this module. The engine instantiates it once during storage resolution
/// and injects it via `SqliteBackend::with_metrics_sink` so that the
/// storage layer never depends directly on the Prometheus crate.
#[derive(Debug, Clone, Copy)]
pub struct PrometheusStorageMetrics;

impl PrometheusStorageMetrics {
    /// Build a new adapter. The struct is a zero-sized type so this is a
    /// no-op in practice and exists only for ergonomic parity with the
    /// other metric adapters in the crate.
    #[must_use]
    pub fn new() -> Self {
        Self
    }
}

impl Default for PrometheusStorageMetrics {
    fn default() -> Self {
        Self::new()
    }
}

impl irvin_core::traits::StorageMetricsSink for PrometheusStorageMetrics {
    fn set_reader_active(&self, count: i64) {
        set_sqlite_reader_active(count);
    }

    fn set_writer_queue_depth(&self, depth: i64) {
        set_sqlite_writer_queue_depth(depth);
    }

    fn observe_batch_size(&self, size: usize) {
        observe_stats_batch_size(size);
    }

    fn increment_dropped_events(&self) {
        increment_dropped_stats_events();
    }
}

/// Prometheus-backed implementation of `CircuitBreakerMetricsSink`.
///
/// Bridges the dependency-inverted circuit breaker metrics interface to
/// the Prometheus metrics registered in this module. The engine builds
/// one instance of this type and passes it into `CircuitBreakerSuite`
/// so the circuit breaker code stays free of any direct Prometheus
/// dependency.
#[cfg(feature = "circuit-breaker")]
#[derive(Debug, Clone, Copy)]
pub struct PrometheusCircuitBreakerMetrics;

#[cfg(feature = "circuit-breaker")]
impl irvin_core::circuit_breaker::CircuitBreakerMetricsSink for PrometheusCircuitBreakerMetrics {
    fn record_transition(&self, circuit: &str, from: &str, to: &str) {
        record_cb_transition(circuit, from, to);
    }

    fn set_state(&self, circuit: &str, value: f64) {
        set_cb_state(circuit, value);
    }
}
