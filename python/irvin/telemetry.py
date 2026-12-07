"""Telemetry API for Prometheus metrics, engine health, and operation recording."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ._json import safe_json_dict
from .exceptions import IrvinValidationError

if TYPE_CHECKING:
    from irvin.irvin_core import TelemetryTools


class TelemetryAPI:
    """Prometheus metrics collection and engine health monitoring.

    The telemetry subsystem exposes system-wide counters, histograms, and
    gauges in Prometheus text format through an HTTP endpoint. It also
    tracks per-operation metrics for compression pipeline runs, LLM
    provider calls, cache utilization, web search invocations, and
    integrity fallback events.

    All record methods are fire-and-forget: they update in-memory Prometheus
    counters atomically and return immediately. The get_metrics endpoint
    encodes the full registry snapshot on demand, suitable for scraping by
    Prometheus or compatible collectors.

    The health endpoint reports the operational status of every subsystem
    including the code graph, LSP pool, memory indexer, search index,
    skill synthesizer, historian, stats manager, and circuit breakers.
    """

    __slots__ = ("_telemetry",)

    def __init__(self, telemetry_tools: TelemetryTools) -> None:
        self._telemetry = telemetry_tools

    def get_metrics(self) -> dict[str, Any]:
        """Return the full Prometheus metrics snapshot as plain text.

        The returned dictionary contains a single prometheus_format key
        whose value is the encoded metrics payload ready for scraping.
        Includes compression request counters, latency histograms,
        token savings, integrity scores, fallback events, graph node
        injection counts, circuit breaker transitions, LLM call
        counters, and web search statistics.
        """
        metrics_text = self._telemetry.get_metrics()
        return {"prometheus_format": metrics_text}

    def get_health(self) -> dict[str, Any]:
        """Return the engine health status and subsystem availability.

        The returned dictionary contains a status field (running, degraded,
        or stopped), an is_operational boolean, the current uptime in
        seconds, a Unix timestamp, and a subsystems object with
        availability flags for graph, lsp, memory, search, skills,
        historian, stats, and circuit_breakers.
        """
        health_json = self._telemetry.get_health()
        return safe_json_dict(health_json, context="health payload")

    def record_compression(
        self,
        latency_ms: float,
        tokens_saved: int,
        ratio: float,
        integrity: float,
        variant: str,
        graph_nodes: int = 0,
    ) -> bool:
        """Record a compression pipeline operation for telemetry tracking.

        Each call increments the compression request counter for the given
        variant, observes the latency in the histogram, adds to the token
        savings counter, and records the compression ratio and integrity
        score in their respective histograms. When graph_nodes is greater
        than zero it is also observed in the graph injection histogram.

        The ratio parameter must be between zero and one inclusive,
        representing compressed tokens divided by original tokens. The
        integrity parameter must also be between zero and one. The
        tokens_saved parameter must be non-negative.
        """
        if not variant or not variant.strip():
            raise IrvinValidationError("variant cannot be empty")
        if latency_ms < 0:
            raise IrvinValidationError("latency_ms cannot be negative")
        if tokens_saved < 0:
            raise IrvinValidationError("tokens_saved cannot be negative")
        if not 0.0 <= ratio <= 1.0:
            raise IrvinValidationError("ratio must be between 0.0 and 1.0")
        if not 0.0 <= integrity <= 1.0:
            raise IrvinValidationError("integrity must be between 0.0 and 1.0")
        if graph_nodes < 0:
            raise IrvinValidationError("graph_nodes cannot be negative")
        return self._telemetry.record_compression(
            latency_ms, tokens_saved, ratio, integrity, variant, graph_nodes
        )

    def record_llm_call(
        self,
        provider: str,
        status: str,
        latency_ms: float,
    ) -> bool:
        """Record an LLM provider API call for telemetry tracking.

        Increments the LLM call counter for the given provider and status
        combination. The status should be one of success, error, or
        timeout. When latency_ms is greater than zero it is also observed
        in the per-provider latency histogram.
        """
        if not provider or not provider.strip():
            raise IrvinValidationError("provider cannot be empty")
        if not status or not status.strip():
            raise IrvinValidationError("status cannot be empty")
        if latency_ms < 0:
            raise IrvinValidationError("latency_ms cannot be negative")
        return self._telemetry.record_llm_call(provider, status, latency_ms)

    def record_fallback(self) -> bool:
        """Record an integrity fallback event.

        Increments the global fallback counter. A fallback is triggered
        when the compression pipeline produces an integrity score below
        the configured threshold and the system falls back to the
        uncompressed context.
        """
        return self._telemetry.record_fallback()

    def record_cache_hit(self, provider: str, tokens: int) -> bool:
        """Record prompt cache hit tokens for a provider.

        Increments the per-provider cache hit token counter. Cache hits
        reduce API costs because cached prompt prefixes are billed at a
        lower rate than fresh input tokens.
        """
        if not provider or not provider.strip():
            raise IrvinValidationError("provider cannot be empty")
        if tokens < 0:
            raise IrvinValidationError("tokens cannot be negative")
        return self._telemetry.record_cache_hit(provider, tokens)

    def record_cache_write(self, provider: str, tokens: int) -> bool:
        """Record prompt cache write tokens for a provider.

        Increments the per-provider cache write token counter. Cache
        writes occur when a new prompt prefix is stored for future
        reuse and may carry a small additional cost on some providers.
        """
        if not provider or not provider.strip():
            raise IrvinValidationError("provider cannot be empty")
        if tokens < 0:
            raise IrvinValidationError("tokens cannot be negative")
        return self._telemetry.record_cache_write(provider, tokens)

    def record_web_search(
        self,
        provider: str,
        calls: int,
        cost_usd: float,
    ) -> bool:
        """Record web search invocations and their cost for a provider.

        Increments the per-provider web search call counter by the
        specified amount and adds the cost to the cumulative web search
        cost counter. Both counters are exposed through the Prometheus
        metrics endpoint.
        """
        if not provider or not provider.strip():
            raise IrvinValidationError("provider cannot be empty")
        if calls < 0:
            raise IrvinValidationError("calls cannot be negative")
        if cost_usd < 0:
            raise IrvinValidationError("cost_usd cannot be negative")
        return self._telemetry.record_web_search(provider, calls, cost_usd)
