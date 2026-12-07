# Telemetry

The Telemetry API exposes Prometheus metrics, engine health snapshots, and fire-and-forget recorders for every major operation. It feeds your observability stack (Prometheus, Grafana, Datadog).

You use it to track compression pipeline efficiency, LLM provider latency, cache hit rates, and circuit breaker transitions in real time.

## Quickstart

Open a session, record an LLM call, and pull the Prometheus metrics snapshot.

```python
import asyncio
from irvin import irvin_session

async def main():
    async with irvin_session() as session:
        # 1. Record an LLM call for your dashboard 
        session.telemetry.record_llm_call(
            provider="openai",
            status="success",
            latency_ms=450.0
        )

        # 2. Pull the full Prometheus snapshot
        metrics = session.telemetry.get_metrics()
        print(metrics["prometheus_format"][:200])

asyncio.run(main())
```

Every record method updates in-memory Prometheus counters atomically and returns immediately. The `get_metrics` endpoint encodes the full registry snapshot on demand.

## Prometheus Metrics

Pull the complete set of registered counters, histograms, and gauges in Prometheus text exposition format. This is what your scraper hits.

```python
async with irvin_session() as session:
    metrics = session.telemetry.get_metrics()
    prometheus_text = metrics["prometheus_format"]
    
    # Write to a file or push to a gateway
    with open("metrics.prom", "w") as f:
        f.write(prometheus_text)
```

### Parameters

| Parameter | Type | Required | Purpose |
| :--- | :--- | :--- | :--- |
| None | | | This method takes no arguments. |

### Returns

A dictionary with a single `prometheus_format` key containing the encoded metrics payload. The payload includes:

- Compression request counters and latency histograms
- Token savings and integrity scores
- Fallback event counters
- Graph node injection counts
- Circuit breaker state transitions
- LLM call counters per provider
- Web search statistics

## Engine Health

Get a snapshot of the engine operational status and every tracked subsystem. Use this for liveness probes and readiness gates in Kubernetes.

```python
async with irvin_session() as session:
    health = session.telemetry.get_health()
    
    print(f"Status: {health['status']}")
    print(f"Operational: {health['is_operational']}")
    print(f"Uptime: {health['uptime_secs']}s")
    
    subsystems = health.get("subsystems", {})
    for name, available in subsystems.items():
        flag = "✅" if available else "❌"
        print(f"  {flag} {name}")
```

### Parameters

| Parameter | Type | Required | Purpose |
| :--- | :--- | :--- | :--- |
| None | | | This method takes no arguments. |

### Returns

A dictionary containing the full health snapshot:

| Field | Type | Purpose |
| :--- | :--- | :--- |
| `status` | `str` | Engine state: `running`, `degraded`, or `stopped`. |
| `is_operational` | `bool` | `True` when the engine can accept requests. |
| `uptime_secs` | `float` | Seconds since engine startup. |
| `timestamp_unix` | `int` | Unix timestamp of the health check. |
| `subsystems` | `dict` | Availability flags for `graph`, `lsp`, `memory`, `search`, `skills`, `historian`, `stats`, and `circuit_breakers`. |

## Recording Compression Events

Track every run of the ONNX compression pipeline. These counters power your cost-saving dashboards.

```python
async with irvin_session() as session:
    session.telemetry.record_compression(
        latency_ms=120.5,
        tokens_saved=4500,
        ratio=0.45,
        integrity=0.92,
        variant="aggressive",
        graph_nodes=12,
    )
```

### Parameters

| Parameter | Type | Required | Default | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `latency_ms` | `float` | Yes | — | Compression latency in milliseconds. Must be non-negative. |
| `tokens_saved` | `int` | Yes | — | Number of tokens eliminated. Must be non-negative. |
| `ratio` | `float` | Yes | — | Compression ratio (compressed / original). Must be between `0.0` and `1.0`. |
| `integrity` | `float` | Yes | — | Semantic integrity score from the verifier model. Must be between `0.0` and `1.0`. |
| `variant` | `str` | Yes | — | Policy variant name (e.g., `control`, `aggressive`). Must be non-empty. |
| `graph_nodes` | `int` | No | `0` | Number of code graph nodes injected into context. Must be non-negative. |

### Returns

`True` on success. Each call increments the compression request counter for the given variant, observes the latency in the histogram, adds to the token savings counter, and records the compression ratio and integrity score.

## Recording LLM Calls

Track every call to every LLM provider. These counters drive your cost and latency dashboards.

```python
async with irvin_session() as session:
    session.telemetry.record_llm_call(
        provider="anthropic",
        status="success",
        latency_ms=1200.0,
    )
```

### Parameters

| Parameter | Type | Required | Purpose |
| :--- | :--- | :--- | :--- |
| `provider` | `str` | Yes | The LLM provider name (e.g., `openai`, `anthropic`, `deepseek`). Must be non-empty. |
| `status` | `str` | Yes | Call outcome. One of `success`, `error`, or `timeout`. Must be non-empty. |
| `latency_ms` | `float` | Yes | Call latency in milliseconds. Must be non-negative. When greater than zero, also observed in the per-provider latency histogram. |

### Returns

`True` on success. Increments the LLM call counter for the given provider and status combination.

## Recording Cache Events

Track prompt cache hit and write tokens. Cache hits reduce API costs because cached prompt prefixes are billed at a lower rate.

```python
async with irvin_session() as session:
    session.telemetry.record_cache_hit(
        provider="openai",
        tokens=15000
    )
    
    # Cache write: new prompt prefix stored for future reuse
    session.telemetry.record_cache_write(
        provider="openai",
        tokens=8000
    )
```

### Parameters

| Parameter | Type | Required | Purpose |
| :--- | :--- | :--- | :--- |
| `provider` | `str` | Yes | The LLM provider name. Must be non-empty. |
| `tokens` | `int` | Yes | Number of cache hit or write tokens. Must be non-negative. |

### Returns

`True` on success. Increments the per-provider cache hit or write token counter.

## Recording Web Search Events

Track web search invocations and their cumulative cost per provider.

```python
async with irvin_session() as session:
    session.telemetry.record_web_search(
        provider="openai",
        calls=3,
        cost_usd=0.0125,
    )
```

### Parameters

| Parameter | Type | Required | Purpose |
| :--- | :--- | :--- | :--- |
| `provider` | `str` | Yes | The LLM provider name. Must be non-empty. |
| `calls` | `int` | Yes | Number of web search calls made. Must be non-negative. |
| `cost_usd` | `float` | Yes | Total cost of the web search calls in USD. Must be non-negative. |

### Returns

`True` on success. Increments the per-provider web search call counter and adds to the cumulative cost counter.

## Recording Fallback Events

A fallback is triggered when the compression pipeline produces an integrity score below the configured threshold and the system falls back to the uncompressed context.

```python
async with irvin_session() as session:
    session.telemetry.record_fallback()
```

### Parameters

| Parameter | Type | Required | Purpose |
| :--- | :--- | :--- | :--- |
| None | | | This method takes no arguments. |

### Returns

`True` on success. Increments the global fallback counter. Monitor this counter to detect when your compression pipeline is losing too much semantic signal.

## Common Errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `IrvinValidationError: variant cannot be empty` | Passed an empty string to `record_compression`. | Provide a meaningful variant name like `control` or `aggressive`. |
| `IrvinValidationError: ratio must be between 0.0 and 1.0` | Passed a ratio outside the valid range. | Clamp your ratio float between `0.0` and `1.0`. |
| `IrvinValidationError: integrity must be between 0.0 and 1.0` | Passed an integrity score outside the valid range. | Clamp your integrity float between `0.0` and `1.0`. |
| `IrvinValidationError: latency_ms cannot be negative` | Passed a negative latency value. | Use zero or a positive float for latency measurements. |
| `IrvinValidationError: tokens_saved cannot be negative` | Passed a negative token count. | Use zero or a positive integer. |
| `IrvinValidationError: graph_nodes cannot be negative` | Passed a negative node count. | Use zero or a positive integer. |
| `IrvinValidationError: provider cannot be empty` | Passed an empty string to any provider-scoped recorder. | Provide the actual provider name (e.g., `openai`, `anthropic`). |
| `IrvinValidationError: status cannot be empty` | Passed an empty string to `record_llm_call`. | Use one of `success`, `error`, or `timeout`. |
| `IrvinValidationError: tokens cannot be negative` | Passed a negative token count to cache recorders. | Use zero or a positive integer. |
| `IrvinValidationError: calls cannot be negative` | Passed a negative call count to `record_web_search`. | Use zero or a positive integer. |
| `IrvinValidationError: cost_usd cannot be negative` | Passed a negative cost to `record_web_search`. | Use zero or a positive float. |

## Full Reference

```python
class TelemetryAPI:
    def get_metrics(self) -> dict[str, Any]: ...
    
    def get_health(self) -> dict[str, Any]: ...
    
    def record_compression(
        self,
        latency_ms: float,
        tokens_saved: int,
        ratio: float,
        integrity: float,
        variant: str,
        graph_nodes: int = 0,
    ) -> bool: ...
    
    def record_llm_call(
        self,
        provider: str,
        status: str,
        latency_ms: float,
    ) -> bool: ...
    
    def record_fallback(self) -> bool: ...
    
    def record_cache_hit(
        self, 
        provider: str, 
        tokens: int
    ) -> bool: ...
    
    def record_cache_write(
        self, 
        provider: str, 
        tokens: int
    ) -> bool: ...
    
    def record_web_search(
        self,
        provider: str,
        calls: int,
        cost_usd: float,
    ) -> bool: ...
```

## Production Checklist

Before wiring the Telemetry API into your observability stack, verify these items:

* [ ] You scrape `get_metrics()` on a regular interval (15s-30s) with your Prometheus instance.
* [ ] You expose `get_health()` as the `/health` and `/ready` endpoints in your web framework for Kubernetes probes.
* [ ] You alert on the fallback counter spiking, which indicates your compression pipeline is losing semantic signal.
* [ ] You track cache hit rates (`record_cache_hit` / total input tokens) to optimize prompt caching efficiency.
* [ ] You record every LLM call immediately after the provider returns, regardless of success or failure, to keep latency histograms accurate.
* [ ] You monitor web search costs separately from LLM costs using the `record_web_search` counters.

## What to read next

* [Stats API](stats.md): Query the persisted SQLite statistics that complement these in-memory Prometheus metrics.
* [Session API](session.md): Understand how the `compress` method triggers the `record_compression` calls automatically.
* [Engine](engine.md): Deep dive into how subsystem availability flags feed into the `get_health` snapshot.
