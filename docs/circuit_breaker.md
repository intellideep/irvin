# Circuit Breakers

Circuit breakers protect critical subsystems from cascading failures. When a subsystem starts failing repeatedly, its circuit opens and rejects new requests immediately instead of waiting for timeouts. After a cooldown period, the circuit enters half-open state and probes for recovery.

Four circuits are monitored:

| Circuit | Protects |
| :--- | :--- |
| `redis_read` | Read operations against Redis |
| `redis_write` | Write operations against Redis |
| `llm` | Calls to the configured LLM provider |
| `lsp` | Language Server Protocol queries |

## Quickstart

Circuit breakers are monitored through the **Telemetry API**. Use `get_health()` to check the status of all subsystems including circuit breakers.

```python
import asyncio
from irvin import irvin_session

async def main():
    async with irvin_session() as session:
        # Get comprehensive health status
        health = session.telemetry.get_health()
        
        # Check if circuit breakers subsystem is available
        cb_available = health.get("subsystems", {}).get("circuit_breakers", False)
        
        if cb_available:
            print("✅ Circuit breakers are active and monitoring subsystems")
        else:
            print("⚠️ Circuit breakers subsystem is not initialized")
        
        # Check overall system health
        if health.get("is_operational"):
            print("✅ All systems operational")
        else:
            print("❌ System is degraded - check individual subsystems")

asyncio.run(main())
```

## Circuit States

| State | Meaning | Behavior |
| :--- | :--- | :--- |
| `closed` | Healthy | Requests flow normally. |
| `open` | Failing | Requests rejected immediately with `IrvinStorageError`, `IrvinProviderError`, or `IrvinLspError` depending on the circuit. |
| `half_open` | Probing | A limited number of requests are allowed through to test recovery. |

## Monitoring Circuit Breakers

Circuit breaker states are exposed through the health endpoint's `subsystems` object. Use this in your monitoring dashboards and alerting systems.

```python
async def monitor_circuits(session):
    """Check circuit breaker health and log status."""
    health = session.telemetry.get_health()
    
    subsystems = health.get("subsystems", {})
    cb_status = subsystems.get("circuit_breakers", False)
    
    print(f"Circuit Breakers Available: {cb_status}")
    print(f"System Operational: {health.get('is_operational', False)}")
    print(f"Status: {health.get('status', 'unknown')}")
    
    # Log all subsystem availability
    for subsystem, available in subsystems.items():
        emoji = "✅" if available else "❌"
        print(f"{emoji} {subsystem}: {'available' if available else 'unavailable'}")
    
    return cb_status
```

## Reacting to Open Circuits

When a circuit opens, your agent loops should back off and retry after the recovery timeout. The circuit breaker resets automatically when the underlying subsystem stabilizes.

```python
from irvin.exceptions import IrvinStorageError, IrvinProviderError
import asyncio

async def resilient_memory_index(session, content):
    """Index content with automatic retry on circuit open."""
    try:
        return await session.memory.index(content, priority="high")
    except IrvinStorageError as e:
        if "circuit open" in str(e).lower():
            # Redis circuit is open, wait and retry
            print("⏳ Circuit open, waiting 30 seconds before retry...")
            await asyncio.sleep(30)
            return await session.memory.index(content, priority="high")
        raise
```

## Integration with Stats API

Track circuit breaker transitions and degraded subsystem counts in your billing dashboard through the Stats API.

```python
async def track_circuit_events(session):
    """Monitor circuit breaker events through stats."""
    # Get aggregate counters
    fallbacks = await session.stats.get_aggregate("fallbacks_triggered")
    
    # Fallbacks often correlate with circuit breaker activations
    print(f"Total fallbacks triggered: {fallbacks}")
    
    # Get detailed LLM call history to detect provider circuit issues
    llm_calls = await session.stats.get_llm_calls(limit=10)
    
    for call in llm_calls:
        if not call.get("success"):
            print(f"❌ Failed LLM call: {call.get('provider')} - {call.get('duration_ms')}ms")
```

## Common Errors

| Error | Cause | Fix |
| :--- | :--- | :--- |
| `IrvinBaseError: Circuit breaker suite not initialized` | Engine started without circuit breakers enabled. | Ensure the `circuit-breaker` feature is compiled into the Rust extension. |
| `IrvinStorageError` during memory operations | `redis_read` or `redis_write` circuit is open. | Check Redis connectivity and wait for the recovery timeout. |
| `IrvinProviderError` during LLM calls | `llm` circuit is open after repeated provider failures. | Verify API keys and provider status, then retry with exponential backoff. |
| `subsystems` key missing from health response | Telemetry subsystem not initialized. | Check engine startup logs for initialization errors. |

## Full Reference

Circuit breakers are monitored through the Telemetry API:

```python
class TelemetryAPI:
    def get_health(self) -> dict[str, Any]:
        """Return engine health including circuit breaker status.
        
        Returns a dictionary with:
        - status: "running", "degraded", or "stopped"
        - is_operational: bool
        - uptime_secs: float
        - timestamp_unix: int
        - subsystems: dict with availability flags including:
          - circuit_breakers: bool
          - graph: bool
          - lsp: bool
          - memory: bool
          - search: bool
          - skills: bool
          - historian: bool
          - stats: bool
        """
        ...
```

## Production Checklist

* [ ] You monitor circuit states via `get_health()` in your health dashboard.
* [ ] You catch circuit-specific exceptions and implement backoff rather than crashing agent loops.
* [ ] You understand that `is_operational` returns `False` when any critical subsystem is degraded.
* [ ] You configure Redis with high availability when running swarms that depend on shared memory.
* [ ] You track fallback events through Stats API to correlate with circuit breaker activations.
* [ ] You push health metrics to Prometheus via Telemetry API for real-time alerting.

## What to read next

* **[Session API](session.md)**: Understand the context manager that exposes telemetry alongside every other infrastructure tool.
* **[Stats API](stats.md)**: Track circuit breaker transitions and degraded subsystem counts in your billing dashboard.
* **[Telemetry API](telemetry.md)**: Push live circuit states to Prometheus for real-time health dashboards and alerting.
